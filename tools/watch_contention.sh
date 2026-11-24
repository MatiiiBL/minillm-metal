#!/usr/bin/env bash
# Watches the machine while a benchmark runs: every ~2 s, top's instantaneous
# per-process CPU (not ps's lifetime average), and one line on stdout for each
# sample in which another process used more than LIMIT % CPU (default 25):
#   <unix time> <command>(<cpu>%) ...
# The benchmark itself (process PID), top and kernel_task are not counted;
# any other process is, another worktree's mm_* benchmark included. Exits
# when process PID does.
#
# Usage: tools/watch_contention.sh PID [LIMIT]
pid="$1"
limit="${2:-25}"
while kill -0 "$pid" 2>/dev/null; do
  # Columns: PID, COMMAND (may contain spaces), %CPU.
  line=$(top -l 2 -s 2 -n 10 -o cpu -stats pid,command,cpu 2>/dev/null | awk -v lim="$limit" -v self="$pid" '
    /^PID/ {block++; next}
    block == 2 && NF >= 3 && $NF + 0 > lim && $1 != self {
      cmd = $2; for (i = 3; i < NF; i++) cmd = cmd "_" $i
      if (cmd != "top" && cmd != "kernel_task") printf "%s(%s%%) ", cmd, $NF }')
  [[ -n "$line" ]] && echo "$(date +%s) $line"
done
exit 0
