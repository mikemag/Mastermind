#!/bin/bash
# Runs as root whenever the VM stops, through the instance's shutdown-script metadata: copies the current run's results
# to the bucket. A spot preemption gives this about 30 seconds.
. /opt/mastermind/common.sh

run="$(md mastermind-run)" || exit 0
if [ -d "$MM_RUNS/$run" ]; then
  upload_results "$MM_RUNS/$run" "$MM_BUCKET/runs/$run"
fi
