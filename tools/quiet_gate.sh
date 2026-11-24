#!/usr/bin/env bash
# Waits until the machine is quiet enough to time, then exits 0 (1 after the
# deadline). Usage: quiet_gate.sh MODE [DEADLINE_SECONDS]
#   gpu: GPU-only measurements. The GPU idle (IORegistry "Device Utilization
#        %" <= 5 in at least 9 of 10 one-second samples) and no process above
#        150% CPU (top's instantaneous figure, not ps's lifetime average).
#   all: CPU rows too. The GPU idle as above, no process above 20% CPU, and a
#        1-minute load average under 3.
# In both modes, if THERMAL_STATE_CMD names a program that prints the thermal
# state (build/release/bench/mm_thermal_state), it must print "nominal": this
# MacBook Air is fanless, and after a few minutes of load minillm's CPU engine
# runs up to 40% slower (docs/benchmarks.md).
# Three passing checks in a row are needed. Reports why it waits every 5 min.
mode=${1:-all}
deadline=$(( $(date +%s) + ${2:-3600} ))
cpu_limit=20
[[ "$mode" == "gpu" ]] && cpu_limit=150
ok=0
last_report=0
while (( $(date +%s) < deadline )); do
  busy_gpu=0
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    u=$(ioreg -r -d 1 -w 0 -c IOAccelerator 2>/dev/null | grep -o '"Device Utilization %"=[0-9]*' | head -1 | cut -d= -f2)
    (( ${u:-0} > 5 )) && busy_gpu=$((busy_gpu + 1))
    sleep 1
  done
  busy=$(top -l 2 -n 15 -o cpu -stats command,cpu 2>/dev/null | awk -v lim="$cpu_limit" '
    /^COMMAND/ {block++; next}
    block == 2 && NF >= 2 && $NF + 0 > lim && $1 != "top" && $1 != "kernel_task" {printf "%s(%s%%) ", $1, $NF}')
  load=$(sysctl -n vm.loadavg | awk '{print $2}')
  load_ok=1
  [[ "$mode" == "all" ]] && ! awk -v l="$load" 'BEGIN{exit !(l < 3)}' && load_ok=0
  thermal=nominal
  [[ -n "${THERMAL_STATE_CMD:-}" ]] && thermal=$("$THERMAL_STATE_CMD" 2>/dev/null || echo unknown)
  [[ "$thermal" != "nominal" ]] && busy="${busy}thermal=$thermal "
  if (( busy_gpu <= 1 )) && [[ -z "$busy" ]] && (( load_ok )); then
    ok=$((ok + 1))
    if (( ok >= 3 )); then echo "QUIET ($mode) load=$load thermal=$thermal"; exit 0; fi
  else
    ok=0
    now=$(date +%s)
    if (( now - last_report >= 300 )); then echo "busy ($mode): gpu_busy_samples=$busy_gpu load=$load $busy"; last_report=$now; fi
  fi
done
echo "TIMEOUT ($mode): load=$load $busy"
exit 1
