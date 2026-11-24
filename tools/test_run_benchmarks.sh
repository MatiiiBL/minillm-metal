#!/usr/bin/env bash
# Tests tools/run_benchmarks.sh's provenance checks without building or
# timing anything: a throwaway git repo holds a copy of the script, a fake
# build/release/CMakeCache.txt points MINILLM_DIR at a second throwaway repo,
# and `cmake` and the benchmark binary are stubs on PATH / in build/.
#
#   tools/test_run_benchmarks.sh [path/to/run_benchmarks.sh]
set -uo pipefail
script="${1:-$(dirname "$0")/run_benchmarks.sh}"
script="$(cd "$(dirname "$script")" && pwd)/$(basename "$script")"

tmp="$(mktemp -d -t run-benchmarks-test)"
trap 'rm -rf "$tmp"' EXIT
fails=0

git_quiet() { git -c user.name=test -c user.email=test@example.com "$@" >/dev/null 2>&1; }

# The fake minillm: a clean git repo.
mkdir -p "$tmp/minillm"
git_quiet -C "$tmp/minillm" init
echo "x" >"$tmp/minillm/file"
git_quiet -C "$tmp/minillm" add file
git_quiet -C "$tmp/minillm" commit -m init

# The fake repo: the script, a CMake cache, a stub benchmark; committed.
mkdir -p "$tmp/repo/tools" "$tmp/repo/build/release/bench" "$tmp/bin"
cp "$script" "$tmp/repo/tools/run_benchmarks.sh"
for f in merge_runs.py quiet_gate.sh watch_contention.sh; do cp "$(dirname "$script")/$f" "$tmp/repo/tools/$f"; done
printf 'MINILLM_DIR:PATH=%s\n' "$tmp/minillm" >"$tmp/repo/build/release/CMakeCache.txt"
printf '#!/bin/sh\nsleep "${STUB_SLEEP:-0}"\necho "META {\\"machine\\":\\"stub\\"}"\necho "BENCH {\\"name\\":\\"k\\",\\"value\\":1,\\"min\\":1,\\"max\\":1}"\necho "stub: WARNING: from the stub" >&2\n' \
  >"$tmp/repo/build/release/bench/mm_bench_kernels"
chmod +x "$tmp/repo/build/release/bench/mm_bench_kernels"
printf 'build/\nresults/\n' >"$tmp/repo/.gitignore"
git_quiet -C "$tmp/repo" init
git_quiet -C "$tmp/repo" add .
git_quiet -C "$tmp/repo" commit -m init
printf '#!/bin/sh\nexit 0\n' >"$tmp/bin/cmake"
chmod +x "$tmp/bin/cmake"

run() {  # run <expected status> <label> [env...]
  local want="$1" label="$2" out
  shift 2
  out="$(env PATH="$tmp/bin:$PATH" COOLDOWN_SECONDS=0 QUIET_GATE=0 "$@" bash "$tmp/repo/tools/run_benchmarks.sh" kernels 2>&1)"
  local got=$?
  if [[ $got -ne $want ]]; then
    echo "FAIL: $label: exit $got, want $want"
    echo "$out" | sed 's/^/    /'
    fails=$((fails + 1))
  else
    echo "ok:   $label"
  fi
  LAST_OUT="$out"
}

run 0 "both trees clean: runs"
grep -q "WARNING: from the stub" <<<"$LAST_OUT" || { echo "FAIL: a benchmark's WARNING is not repeated"; fails=$((fails + 1)); }
latest="$(ls -d "$tmp/repo/results/raw/"* | tail -1)"
[[ $(ls "$latest"/kernels.run*.out | wc -l) -eq 3 ]] || { echo "FAIL: not 3 runs by default"; fails=$((fails + 1)); }
grep -q '"runs":3' "$tmp/repo/results/kernels.jsonl" || { echo "FAIL: results/kernels.jsonl is not the 3 runs merged"; fails=$((fails + 1)); }
sleep 1  # a new UTC timestamp for the next raw directory
run 0 "RUNS=1: runs once" RUNS=1
latest="$(ls -d "$tmp/repo/results/raw/"* | tail -1)"
[[ $(ls "$latest"/kernels.run*.out | wc -l) -eq 1 ]] || { echo "FAIL: RUNS=1 did not run once"; fails=$((fails + 1)); }
grep -q '"program":"run_benchmarks".*"contended_samples":' "$latest/kernels.run1.out" ||
  { echo "FAIL: a run's output does not record what the watcher saw"; fails=$((fails + 1)); }
sleep 1
# Every other process counts as contention (limit -1) and the stub runs long
# enough to be sampled: the run is repeated, then kept with a WARNING.
run 0 "a contended run is repeated, then kept with a warning" RUNS=1 MAX_ATTEMPTS=2 WATCH_LIMIT=-1 STUB_SLEEP=9
latest="$(ls -d "$tmp/repo/results/raw/"* | tail -1)"
[[ -f "$latest/kernels.run1.contended1.out" ]] || { echo "FAIL: the contended attempt was not kept aside"; fails=$((fails + 1)); }
grep -q "still contended after 2 attempts" <<<"$LAST_OUT" || { echo "FAIL: no warning for a run still contended"; fails=$((fails + 1)); }

echo "dirty" >"$tmp/minillm/untracked"
run 1 "minillm has an untracked file: refuses"
grep -q "minillm" <<<"$LAST_OUT" || { echo "FAIL: the refusal does not name minillm"; fails=$((fails + 1)); }
run 0 "minillm dirty, ALLOW_DIRTY=1: runs" ALLOW_DIRTY=1
rm "$tmp/minillm/untracked"

echo "y" >>"$tmp/minillm/file"
run 1 "minillm has a modified file: refuses"
git_quiet -C "$tmp/minillm" checkout file

printf 'MINILLM_DIR:PATH=%s\n' "$tmp/not-a-repo" >"$tmp/repo/build/release/CMakeCache.txt"
mkdir -p "$tmp/not-a-repo"
run 1 "MINILLM_DIR is not a git checkout: refuses"
printf 'MINILLM_DIR:PATH=%s\n' "$tmp/minillm" >"$tmp/repo/build/release/CMakeCache.txt"

echo "z" >"$tmp/repo/new-file"
run 1 "this repo has an untracked file: refuses"
rm "$tmp/repo/new-file"

if [[ $fails -ne 0 ]]; then
  echo "$fails failure(s)"
  exit 1
fi
echo "all passed"
