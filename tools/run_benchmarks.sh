#!/usr/bin/env bash
# Runs the three release benchmarks one after another, never concurrently,
# with a cool-down between them (the M4 MacBook Air is fanless), and keeps
# everything they print.
#
#   results/raw/<UTC timestamp>/<bench>.out   full output (META, BENCH, table)
#   results/<bench>.jsonl                     META + BENCH lines of the latest run
#
# Refuses to run from a dirty tree unless ALLOW_DIRTY=1: a number has to be
# traceable to a commit. Usage: tools/run_benchmarks.sh [ceilings|kernels|model ...]
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -n "$(git status --porcelain)" && "${ALLOW_DIRTY:-0}" != "1" ]]; then
  echo "run_benchmarks.sh: the tree is dirty; commit first (or ALLOW_DIRTY=1 for a scratch run)" >&2
  exit 1
fi

cmake --preset release >/dev/null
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
done
echo "run_benchmarks.sh: done; raw output in $raw" >&2
