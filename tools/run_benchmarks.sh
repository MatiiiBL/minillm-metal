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
# slow drift spreads over all of them. The model benchmark runs as one
# process per weight format (mm_bench_model --dtype), in an order that
# rotates from run to run (bf16 q8_0 f32, then q8_0 f32 bf16, then f32 bf16
# q8_0), each after its own cool-down and gate: in one 4-minute process the
# formats measured last met a CPU slowed by heat, by up to 40%, while the GPU
# lost a few percent (docs/benchmarks.md). A run's three outputs are then
# joined into model.run<i>.out. tools/merge_runs.py then keeps, for
# every measurement, the run whose median is the median over runs, with the
# extremes and every run's value: a small kernel's median can move by tens of
# percent from one process to the next (fresh allocations), while its samples
# within a run agree to a few percent, so a single run is not reproducible.
#
# Every run waits for tools/quiet_gate.sh first (an idle GPU, no process
# above 20% CPU, load under 3, thermal state nominal; QUIET_GATE=0 skips it),
# and runs under tools/watch_contention.sh, which records every ~2 s sample in
# which another process used more than 25% CPU. A run with 3 or more such
# samples is contended: its output is kept as <unit>.run<i>.contended<k>.out
# and the run is repeated, up to MAX_ATTEMPTS (default 5) times. A run still
# contended after that stops the script, unless ALLOW_CONTENDED=1, which keeps
# it with a WARNING and "kept_contended":true (tools/merge_runs.py refuses
# such runs unless given --allow-contended, which ALLOW_CONTENDED=1 passes).
# Each run's output ends with a META {"program":"run_benchmarks",...} line:
# what the watcher saw, and the gate and watcher settings it ran under.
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
# A relative THERMAL_STATE_CMD is the caller's, so resolve it before the cd.
if [[ -n "${THERMAL_STATE_CMD:-}" && "$THERMAL_STATE_CMD" == */* && "$THERMAL_STATE_CMD" != /* ]]; then
  THERMAL_STATE_CMD="$PWD/$THERMAL_STATE_CMD"
  export THERMAL_STATE_CMD
fi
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
max_attempts="${MAX_ATTEMPTS:-5}"
watch_limit="${WATCH_LIMIT:-25}"
quiet_gate="${QUIET_GATE:-1}"
if [[ -z "${THERMAL_STATE_CMD+x}" && -x build/release/bench/mm_thermal_state ]]; then
  export THERMAL_STATE_CMD=build/release/bench/mm_thermal_state
fi
gate_thermal=false
if [[ "$quiet_gate" != "0" ]]; then
  if [[ -n "${THERMAL_STATE_CMD:-}" ]]; then
    if ! "$THERMAL_STATE_CMD" 2>/dev/null | grep -qxE 'nominal|fair|serious|critical'; then
      echo "run_benchmarks.sh: THERMAL_STATE_CMD ($THERMAL_STATE_CMD) does not print a thermal state" >&2
      exit 1
    fi
    gate_thermal=true
  else
    echo "run_benchmarks.sh: WARNING: no mm_thermal_state; the gate will not wait for a cool machine" >&2
  fi
fi

runs="${RUNS:-3}"
benches=("$@")
[[ ${#benches[@]} -eq 0 ]] && benches=(ceilings kernels model)
for b in "${benches[@]}"; do
  case "$b" in
    ceilings | kernels | model) ;;
    *) echo "unknown benchmark '$b'" >&2; exit 1 ;;
  esac
done

dtypes=(bf16 q8_0 f32)
first=1
for ((r = 1; r <= runs; r++)); do
  units=()
  for b in "${benches[@]}"; do
    if [[ "$b" == model ]]; then
      for ((i = 0; i < ${#dtypes[@]}; i++)); do units+=("model.${dtypes[(i + r - 1) % ${#dtypes[@]}]}"); done
    else
      units+=("$b")
    fi
  done
  for unit in "${units[@]}"; do
    args=()
    case "$unit" in
      ceilings) bin=build/release/bench/mm_ceilings ;;
      kernels) bin=build/release/bench/mm_bench_kernels ;;
      model.*) bin=build/release/bench/mm_bench_model; args=(--dtype "${unit#model.}") ;;
    esac
    out="$raw/$unit.run$r.out"
    for ((attempt = 1; ; attempt++)); do
      if [[ $first -eq 0 ]]; then
        echo "run_benchmarks.sh: cooling down ${cooldown}s before $unit (run $r of $runs)" >&2
        sleep "$cooldown"
      fi
      first=0
      if [[ "$quiet_gate" != "0" ]] && ! tools/quiet_gate.sh all "${GATE_TIMEOUT:-3600}" >&2; then
        echo "run_benchmarks.sh: the machine never got quiet; stopping" >&2
        exit 1
      fi
      echo "run_benchmarks.sh: $unit run $r of $runs (attempt $attempt) -> $out" >&2
      "$bin" ${args[@]+"${args[@]}"} >"$out" 2>&1 &
      bench_pid=$!
      tools/watch_contention.sh "$bench_pid" "$watch_limit" >"$out.contention" &
      watch_pid=$!
      status=0
      wait "$bench_pid" || status=$?
      wait "$watch_pid" || true
      if [[ $status -ne 0 ]]; then
        echo "run_benchmarks.sh: $bin exited with status $status; see $out" >&2
        exit 1
      fi
      samples=$(wc -l <"$out.contention" | tr -d ' ')
      seen=$(cut -d' ' -f2- "$out.contention" | tr ' ' '\n' | sed 's/([0-9.]*%)$//' | sort | uniq -c | sort -rn |
             awk 'NF == 2 {printf "%s%s:%s", sep, $2, $1; sep=","}')
      contended=false
      [[ $samples -ge 3 ]] && contended=true
      kept=false
      [[ $contended == true && $attempt -ge $max_attempts && "${ALLOW_CONTENDED:-0}" == "1" ]] && kept=true
      printf 'META {"program":"run_benchmarks","unit":"%s","run":%d,"attempt":%d,"contended_samples":%d,"contenders":"%s","kept_contended":%s,"quiet_gate":%s,"gate_thermal":%s,"watch_limit":%s,"max_attempts":%d,"cooldown_s":%s}\n' \
        "$unit" "$r" "$attempt" "$samples" "$seen" "$kept" "$([[ $quiet_gate != 0 ]] && echo true || echo false)" \
        "$gate_thermal" "$watch_limit" "$max_attempts" "$cooldown" >>"$out"
      rm -f "$out.contention"
      grep -E 'WARNING' "$out" >&2 || true
      if [[ $contended == false ]]; then break; fi
      if [[ $attempt -ge $max_attempts && $kept == false ]]; then
        mv "$out" "$raw/$unit.run$r.contended$attempt.out"
        echo "run_benchmarks.sh: $unit run $r still contended after $attempt attempts ($seen); stopping" \
          "(ALLOW_CONTENDED=1 keeps such a run); see $raw/$unit.run$r.contended$attempt.out" >&2
        exit 1
      fi
      if [[ $kept == true ]]; then
        echo "run_benchmarks.sh: WARNING: $unit run $r still contended after $attempt attempts ($seen); kept (ALLOW_CONTENDED=1)" >&2
        break
      fi
      echo "run_benchmarks.sh: $unit run $r was contended ($samples samples: $seen); repeating it" >&2
      mv "$out" "$raw/$unit.run$r.contended$attempt.out"
    done
  done
  for b in "${benches[@]}"; do  # one run's three model processes, in the order they ran
    if [[ "$b" == model ]]; then
      : >"$raw/model.run$r.out"
      for unit in "${units[@]}"; do
        [[ "$unit" == model.* ]] && cat "$raw/$unit.run$r.out" >>"$raw/model.run$r.out"
      done
    fi
  done
done
merge_flags=()
[[ "${ALLOW_CONTENDED:-0}" == "1" ]] && merge_flags=(--allow-contended)
for b in "${benches[@]}"; do
  outs=()
  for ((r = 1; r <= runs; r++)); do outs+=("$raw/$b.run$r.out"); done
  python3 tools/merge_runs.py ${merge_flags[@]+"${merge_flags[@]}"} "results/$b.jsonl" "${outs[@]}"
done
echo "run_benchmarks.sh: done; raw output in $raw" >&2
