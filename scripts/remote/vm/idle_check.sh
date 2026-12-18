#!/bin/bash
# Run every 5 minutes by the mastermind-idle timer. Powers the VM off once it has been idle for the
# mastermind-idle-minutes metadata (default 30; 0 turns this off). Idle means no run, no SSH connection, and no build,
# profiler or debugger running.
. /opt/mastermind/common.sh

limit="$(md mastermind-idle-minutes || echo 30)"
[ "$limit" -gt 0 ] 2> /dev/null || exit 0

state=/run/mastermind-idle-minutes  # /run is cleared at boot
if systemctl is-active --quiet mastermind-run ||
  pgrep -x 'mastermind|cmake|make|ninja|nvcc|cicc|ptxas|cc1plus|ncu|nsys|compute-sanitizer|cuda-gdb' > /dev/null ||
  [ -n "$(ss -Htn state established '( sport = :22 )')" ]; then
  echo 0 > "$state"
  exit 0
fi

idle=$(($(cat "$state" 2> /dev/null || echo 0) + 5))
echo "$idle" > "$state"
if [ "$idle" -ge "$limit" ]; then
  logger -t mastermind-idle "Idle for $idle minutes, powering off"
  poweroff
fi
