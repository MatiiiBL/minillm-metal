#!/usr/bin/env bash
# Runs the three release benchmarks one after another, never concurrently,
# with a cool-down between them (the M4 MacBook Air is fanless), and keeps
# everything they print.
#
#   results/raw/<UTC timestamp>/<bench>.out   full output (META, BENCH, table)
#   results/<bench>.jsonl                     META + BENCH lines of the latest run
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

benches=("$@")
[[ ${#benches[@]} -eq 0 ]] && benches=(ceilings kernels model)

first=1
for b in "${benches[@]}"; do
  case "$b" in
    ceilings) bin=build/release/bench/mm_ceilings ;;
    kernels) bin=build/release/bench/mm_bench_kernels ;;
    model) bin=build/release/bench/mm_bench_model ;;
    *) echo "unknown benchmark '$b'" >&2; exit 1 ;;
  esac
  if [[ $first -eq 0 ]]; then
    echo "run_benchmarks.sh: cooling down ${cooldown}s before $b" >&2
    sleep "$cooldown"
  fi
  first=0
  echo "run_benchmarks.sh: $b -> $raw/$b.out" >&2
  "$bin" >"$raw/$b.out" 2>&1
  grep -E '^(META|BENCH) ' "$raw/$b.out" >"results/$b.jsonl"
  grep -E 'WARNING' "$raw/$b.out" >&2 || true
done
echo "run_benchmarks.sh: done; raw output in $raw" >&2
