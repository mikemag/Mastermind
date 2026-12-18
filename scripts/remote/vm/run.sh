#!/bin/bash
# Plays a run to the end, as root under the mastermind-run unit that startup.sh starts; mastermind itself runs as the
# VM's user. A run that ends by itself is marked DONE or FAILED, its results go to the bucket, and the VM powers off.
# A run stopped by a shutdown, a preemption, or systemctl stop is left unmarked, so the next boot resumes it.
set -uo pipefail
. /opt/mastermind/common.sh

run="$1"
dir="$MM_RUNS/$run"
gs="$MM_BUCKET/runs/$run"
cd "$dir" || exit 1

stopping=0
trap 'stopping=1' TERM INT

# A new results file for every boot. Mastermind truncates an existing file of the same name, and with
# shouldSkipCompletedGames it reads every mastermind_run_stats_* file here to skip the games already played.
tag="$(date +%Y%m%d_%H%M%S)_$(hostname -s)"
echo "=== $(date -Is) starting run $run, stats tag $tag" >> mastermind_log.txt
chown "$MM_USER:$MM_USER" mastermind_log.txt

runuser -u "$MM_USER" -- env MASTERMIND_STATS_TAG="$tag" ./mastermind >> mastermind_log.txt 2>&1 &
wait $!
status=$?

if [ $stopping = 1 ] || [ "$(systemctl is-system-running)" = stopping ]; then
  echo "=== $(date -Is) stopped with status $status; the next boot resumes it" >> mastermind_log.txt
  exit 0
fi

if [ $status = 0 ]; then
  touch DONE
else
  echo "$status" > FAILED
fi
echo "=== $(date -Is) finished with status $status, powering off" >> mastermind_log.txt
upload_results "$dir" "$gs"
poweroff
