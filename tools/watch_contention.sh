#!/usr/bin/env bash
# Watches the machine while a benchmark runs: every ~2 s, top's instantaneous
# per-process CPU (not ps's lifetime average), and one line on stdout for each
# sample in which another process used more than LIMIT % CPU (default 25):
#   <unix time> <command>(<cpu>%) ...
# The benchmark binaries themselves (mm_*), top and kernel_task are not
# counted. Exits when process PID does.
#
# Usage: tools/watch_contention.sh PID [LIMIT]
pid="$1"
limit="${2:-25}"
while kill -0 "$pid" 2>/dev/null; do
  line=$(top -l 2 -s 2 -n 10 -o cpu -stats command,cpu 2>/dev/null | awk -v lim="$limit" '
    /^COMMAND/ {block++; next}
    block == 2 && NF >= 2 && $NF + 0 > lim && $1 !~ /^mm_/ && $1 != "top" && $1 != "kernel_task" {
      printf "%s(%s%%) ", $1, $NF }')
  [[ -n "$line" ]] && echo "$(date +%s) $line"
done
exit 0
