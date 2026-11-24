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
printf 'MINILLM_DIR:PATH=%s\n' "$tmp/minillm" >"$tmp/repo/build/release/CMakeCache.txt"
printf '#!/bin/sh\necho "META {}"\necho "BENCH {}"\necho "stub: WARNING: from the stub" >&2\n' \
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
  out="$(env PATH="$tmp/bin:$PATH" COOLDOWN_SECONDS=0 "$@" bash "$tmp/repo/tools/run_benchmarks.sh" kernels 2>&1)"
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
