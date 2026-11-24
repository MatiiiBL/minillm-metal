#!/usr/bin/env bash
# Runs the three release benchmarks one after another, never concurrently,
# with a cool-down between them (the M4 MacBook Air is fanless), and keeps
# everything they print.
#
#   results/raw/<UTC timestamp>/<bench>.run<i>.out   each run's full output
#   results/<bench>.jsonl                            the runs merged (below)
#
# Each benchmark runs RUNS times (default 3), as separate processes, the runs
# interleaved (ceilings, kernels, model, ceilings, kernels, model, ...) so
# slow drift spreads over all of them. tools/merge_runs.py then keeps, for
# every measurement, the run whose median is the median over runs, with the
# extremes and every run's value: a small kernel's median can move by tens of
# percent from one process to the next (fresh allocations), while its samples
# within a run agree to a few percent, so a single run is not reproducible.
#
# Every run waits for tools/quiet_gate.sh first (an idle GPU, no process
# above 20% CPU, load under 3; QUIET_GATE=0 skips it), and runs under
# tools/watch_contention.sh, which records every ~2 s sample in which another
# process used more than 25% CPU. A run with 3 or more such samples is
# contended: its output is kept as <bench>.run<i>.contended<k>.out and the run
# is repeated, up to MAX_ATTEMPTS (default 3) times; a run still contended
# after that is kept with a WARNING. Either way each run's output ends with a
# META {"program":"run_benchmarks",...} line saying what the watcher saw.
# (Photos' mediaanalysisd, for one, pauses while the machine is busy and
# resumes minutes later, in the middle of a run.)
#
# Refuses to run unless both source trees are clean: this repo's and
# minillm's (MINILLM_DIR, which the CPU baseline is built from), because a
# number has to be traceable to two commits. ALLOW_DIRTY=1 overrides it for a
# scratch run. Every WARNING a benchmark prints (dirty tree, a run that ended
# throttled) is repeated on the terminal.
#
# Usage: tools/run_benchmarks.sh [ceilings|kernels|model ...]
set -euo pipefail
cd "$(dirname "$0")/.."

# check_clean <dir> <what>: refuses (exit 1) unless git says <dir> has no
# changes, untracked files included, or ALLOW_DIRTY=1.
check_clean() {
  local dir="$1" what="$2" status
  if ! status="$(git -C "$dir" status --porcelain 2>/dev/null)"; then
    status="(git status failed: not a git checkout?)"
  fi
  if [[ -n "$status" ]]; then
    if [[ "${ALLOW_DIRTY:-0}" == "1" ]]; then
      echo "run_benchmarks.sh: WARNING: $what ($dir) is not clean; ALLOW_DIRTY=1, so this is a scratch run" >&2
    else
      echo "run_benchmarks.sh: $what ($dir) is not clean; commit first (or ALLOW_DIRTY=1 for a scratch run):" >&2
      echo "$status" | head -10 >&2
      exit 1
    fi
  fi
}

check_clean . "this repo"
cmake --preset release >/dev/null
minillm_dir="$(sed -n 's/^MINILLM_DIR:[A-Z]*=//p' build/release/CMakeCache.txt)"
if [[ -z "$minillm_dir" ]]; then
  echo "run_benchmarks.sh: cannot find MINILLM_DIR in build/release/CMakeCache.txt" >&2
  exit 1
fi
check_clean "$minillm_dir" "minillm, the CPU baseline's source"
cmake --build --preset release

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
raw="results/raw/$stamp"
mkdir -p "$raw"
cooldown="${COOLDOWN_SECONDS:-60}"

runs="${RUNS:-3}"
benches=("$@")
[[ ${#benches[@]} -eq 0 ]] && benches=(ceilings kernels model)
for b in "${benches[@]}"; do
  case "$b" in
    ceilings | kernels | model) ;;
    *) echo "unknown benchmark '$b'" >&2; exit 1 ;;
  esac
done

first=1
for ((r = 1; r <= runs; r++)); do
  for b in "${benches[@]}"; do
    case "$b" in
      ceilings) bin=build/release/bench/mm_ceilings ;;
      kernels) bin=build/release/bench/mm_bench_kernels ;;
      model) bin=build/release/bench/mm_bench_model ;;
    esac
    out="$raw/$b.run$r.out"
    for ((attempt = 1; ; attempt++)); do
      if [[ $first -eq 0 ]]; then
        echo "run_benchmarks.sh: cooling down ${cooldown}s before $b (run $r of $runs)" >&2
        sleep "$cooldown"
      fi
      first=0
      if [[ "${QUIET_GATE:-1}" != "0" ]] && ! tools/quiet_gate.sh all "${GATE_TIMEOUT:-3600}" >&2; then
        echo "run_benchmarks.sh: the machine never got quiet; stopping" >&2
        exit 1
      fi
      echo "run_benchmarks.sh: $b run $r of $runs (attempt $attempt) -> $out" >&2
      "$bin" >"$out" 2>&1 &
      bench_pid=$!
      tools/watch_contention.sh "$bench_pid" "${WATCH_LIMIT:-25}" >"$out.contention" &
      watch_pid=$!
      status=0
      wait "$bench_pid" || status=$?
      wait "$watch_pid" || true
      if [[ $status -ne 0 ]]; then
        echo "run_benchmarks.sh: $bin exited with status $status; see $out" >&2
        exit 1
      fi
      samples=$(wc -l <"$out.contention" | tr -d ' ')
      seen=$(cut -d' ' -f2- "$out.contention" | tr ' ' '\n' | sed 's/(.*//' | sort | uniq -c | sort -rn |
             awk 'NF == 2 {printf "%s%s:%s", sep, $2, $1; sep=","}')
      printf 'META {"program":"run_benchmarks","run":%d,"attempt":%d,"contended_samples":%d,"contenders":"%s"}\n' \
        "$r" "$attempt" "$samples" "$seen" >>"$out"
      rm -f "$out.contention"
      grep -E 'WARNING' "$out" >&2 || true
      if [[ $samples -lt 3 ]]; then break; fi
      if [[ $attempt -ge ${MAX_ATTEMPTS:-3} ]]; then
        echo "run_benchmarks.sh: WARNING: $b run $r still contended after $attempt attempts ($seen); kept" >&2
        break
      fi
      echo "run_benchmarks.sh: $b run $r was contended ($samples samples: $seen); repeating it" >&2
      mv "$out" "$raw/$b.run$r.contended$attempt.out"
    done
  done
done
for b in "${benches[@]}"; do
  outs=()
  for ((r = 1; r <= runs; r++)); do outs+=("$raw/$b.run$r.out"); done
  python3 tools/merge_runs.py "results/$b.jsonl" "${outs[@]}"
done
echo "run_benchmarks.sh: done; raw output in $raw" >&2
