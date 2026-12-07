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
# The watcher, made deterministic: with STUB_CONTENDERS=N it reports N
# contended samples and waits for the benchmark, without sampling top (whose
# timing on a loaded or virtual machine decides how many samples fit in a
# run); without it, the real watcher runs. The real one is tested on its own
# at the end.
mv "$tmp/repo/tools/watch_contention.sh" "$tmp/repo/tools/watch_contention.real.sh"
cat >"$tmp/repo/tools/watch_contention.sh" <<'STUB'
#!/usr/bin/env bash
if [[ -z "${STUB_CONTENDERS:-}" ]]; then exec bash "$(dirname "$0")/watch_contention.real.sh" "$@"; fi
for ((i = 0; i < STUB_CONTENDERS; i++)); do echo "$(date +%s) stub_limit$2(99.0%)"; done
while kill -0 "$1" 2>/dev/null; do sleep 0.1; done
STUB
chmod +x "$tmp/repo/tools/watch_contention.sh"
printf 'MINILLM_DIR:PATH=%s\n' "$tmp/minillm" >"$tmp/repo/build/release/CMakeCache.txt"
printf '#!/bin/sh\nsleep "${STUB_SLEEP:-0}"\necho "META {\\"machine\\":\\"stub\\"}"\necho "BENCH {\\"name\\":\\"k\\",\\"value\\":1,\\"min\\":1,\\"max\\":1}"\necho "stub: WARNING: from the stub" >&2\n' \
  >"$tmp/repo/build/release/bench/mm_bench_kernels"
chmod +x "$tmp/repo/build/release/bench/mm_bench_kernels"
cat >"$tmp/repo/build/release/bench/mm_bench_model" <<'STUB'
#!/bin/sh
d=all
while [ $# -gt 0 ]; do
  [ "$1" = "--dtype" ] && d="$2" && shift
  shift
done
echo 'META {"machine":"stub"}'
echo "BENCH {\"name\":\"m.$d\",\"value\":1,\"min\":1,\"max\":1}"
STUB
chmod +x "$tmp/repo/build/release/bench/mm_bench_model"
printf 'build/\nresults/\n' >"$tmp/repo/.gitignore"
git_quiet -C "$tmp/repo" init
git_quiet -C "$tmp/repo" add .
git_quiet -C "$tmp/repo" commit -m init
printf '#!/bin/sh\nexit 0\n' >"$tmp/bin/cmake"
chmod +x "$tmp/bin/cmake"

BENCHES=kernels
run() {  # run <expected status> <label> [env...]; runs the benchmarks in $BENCHES
  local want="$1" label="$2" out
  shift 2
  out="$(env PATH="$tmp/bin:$PATH" COOLDOWN_SECONDS=0 QUIET_GATE=0 "$@" bash "$tmp/repo/tools/run_benchmarks.sh" $BENCHES 2>&1)"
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
grep -q '"kept_contended":false,"quiet_gate":false,"gate_thermal":[a-z]*,"watch_limit":25,"max_attempts":5,"cooldown_s":0' \
  "$latest/kernels.run1.out" || { echo "FAIL: a run's META does not record the gate and watcher settings"; fails=$((fails + 1)); }
sleep 1
# The watcher reports 3 contended samples per attempt: the run is repeated,
# then the script stops.
run 1 "a run still contended after MAX_ATTEMPTS stops the script" RUNS=1 MAX_ATTEMPTS=2 STUB_CONTENDERS=3
latest="$(ls -d "$tmp/repo/results/raw/"* | tail -1)"
[[ -f "$latest/kernels.run1.contended1.out" ]] || { echo "FAIL: the contended attempt was not kept aside"; fails=$((fails + 1)); }
grep -q "still contended after 2 attempts.*stopping" <<<"$LAST_OUT" || { echo "FAIL: no stop for a run still contended"; fails=$((fails + 1)); }
[[ ! -e "$latest/kernels.run1.out" && -f "$latest/kernels.run1.contended2.out" ]] ||
  { echo "FAIL: the last contended attempt was left under the normal name"; fails=$((fails + 1)); }
grep -q '"attempt":2,"contended_samples":[3-9][0-9]*,.*"kept_contended":false' "$latest/kernels.run1.contended2.out" 2>/dev/null ||
  { echo "FAIL: the last contended attempt has no run_benchmarks META"; fails=$((fails + 1)); }
ls "$latest"/*.contention >/dev/null 2>&1 && { echo "FAIL: a .contention file was left behind"; fails=$((fails + 1)); }
sleep 1
run 1 "QUIET_GATE=1 with a THERMAL_STATE_CMD that prints no state: refuses" QUIET_GATE=1 THERMAL_STATE_CMD=/nonexistent/mm_thermal_state
grep -q "does not print a thermal state" <<<"$LAST_OUT" || { echo "FAIL: a broken THERMAL_STATE_CMD is not reported"; fails=$((fails + 1)); }
sleep 1
run 0 "ALLOW_CONTENDED=1: a run still contended is kept, marked and merged" RUNS=1 MAX_ATTEMPTS=1 STUB_CONTENDERS=3 ALLOW_CONTENDED=1
latest="$(ls -d "$tmp/repo/results/raw/"* | tail -1)"
grep -q "WARNING: kernels run 1 still contended after 1 attempts" <<<"$LAST_OUT" || { echo "FAIL: no warning for a kept contended run"; fails=$((fails + 1)); }
grep -q '"kept_contended":true' "$latest/kernels.run1.out" || { echo "FAIL: the kept run is not marked"; fails=$((fails + 1)); }
grep -q '"kept_contended":\["' "$tmp/repo/results/kernels.jsonl" || { echo "FAIL: the merge does not list the kept run"; fails=$((fails + 1)); }
sleep 1
BENCHES=model
run 0 "model: one process per format, order rotated between runs"
BENCHES=kernels
latest="$(ls -d "$tmp/repo/results/raw/"* | tail -1)"
for d in bf16 q8_0 f32; do
  for r in 1 2 3; do
    grep -q "\"m.$d\"" "$latest/model.$d.run$r.out" 2>/dev/null || { echo "FAIL: no model.$d.run$r.out with --dtype $d"; fails=$((fails + 1)); }
  done
done
order() { grep -o '"unit":"model\.[a-z0-9_]*"' "$latest/model.run$1.out" | sed 's/.*model\.//; s/"//' | tr '\n' ' '; }
[[ "$(order 1)" == "bf16 q8_0 f32 " && "$(order 2)" == "q8_0 f32 bf16 " && "$(order 3)" == "f32 bf16 q8_0 " ]] ||
  { echo "FAIL: model formats not rotated: '$(order 1)' '$(order 2)' '$(order 3)'"; fails=$((fails + 1)); }
[[ $(grep -c '^BENCH' "$tmp/repo/results/model.jsonl") -eq 3 ]] || { echo "FAIL: results/model.jsonl does not hold the 3 formats"; fails=$((fails + 1)); }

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

# WATCH_LIMIT reaches the watcher (the stub names its contender after it).
sleep 1
run 0 "WATCH_LIMIT is passed to the watcher" RUNS=1 MAX_ATTEMPTS=1 STUB_CONTENDERS=3 ALLOW_CONTENDED=1 WATCH_LIMIT=7
latest="$(ls -d "$tmp/repo/results/raw/"* | tail -1)"
grep -q '"contenders":"[^"]*stub_limit7' "$latest/kernels.run1.out" && grep -q '"watch_limit":7' "$latest/kernels.run1.out" ||
  { echo "FAIL: WATCH_LIMIT=7 did not reach the watcher and the META"; fails=$((fails + 1)); }

# Two samples are not contention (the script's threshold is 3): kept as is.
sleep 1
run 0 "2 contended samples: the run is kept, not repeated" RUNS=1 MAX_ATTEMPTS=1 STUB_CONTENDERS=2
latest="$(ls -d "$tmp/repo/results/raw/"* | tail -1)"
grep -q '"attempt":1,"contended_samples":2,.*"kept_contended":false' "$latest/kernels.run1.out" ||
  { echo "FAIL: a run with 2 contended samples was not kept as attempt 1"; fails=$((fails + 1)); }

# The real watcher: with a limit of -1 every other process counts, so one top
# sample while a process lives yields a line; it exits when that process does.
sleep 6 & victim=$!
lines="$(bash "$(dirname "$script")/watch_contention.sh" "$victim" -1 | wc -l)"
wait "$victim"
if [[ $lines -ge 1 ]]; then echo "ok:   watch_contention.sh reports other processes and exits with its PID"
else echo "FAIL: watch_contention.sh at limit -1 reported nothing"; fails=$((fails + 1)); fi

if [[ $fails -ne 0 ]]; then
  echo "$fails failure(s)"
  exit 1
fi
echo "all passed"
