#!/bin/bash
# Runs as root at every boot (through the instance's startup-script metadata) and from vm.sh run. Starts the run named
# by the mastermind-run metadata, unless it already finished or is already going. The first time a VM sees a run, it
# fetches the run's inputs and any results so far from the bucket; after that a boot resumes it from its own folder.
set -uo pipefail
. /opt/mastermind/common.sh

# Keep the GPU initialized between processes, so each run doesn't pay to bring it up from cold. VMs without a GPU have
# none to keep.
nvidia-smi -pm 1 > /dev/null 2>&1

run="$(md mastermind-run)" || { echo "mastermind: no run set"; exit 0; }
dir="$MM_RUNS/$run"
gs="$MM_BUCKET/runs/$run"

if systemctl is-active --quiet mastermind-run; then
  echo "mastermind: a run is already going"
  exit 0
fi

# A run folder belongs to the VM that made it. One from anywhere else came with the disk image, so the bucket is newer.
id="$(instance_id)"
if [ -d "$dir" ] && [ "$(cat "$dir/.inputs" 2> /dev/null)" != "$id" ]; then
  echo "mastermind: $dir came from another VM; fetching run $run from the bucket instead"
  rm -rf "$dir"
fi

if [ ! -d "$dir" ]; then
  install -d -o "$MM_USER" -g "$MM_USER" "$MM_RUNS" "$dir"
  "$GCLOUD" storage cp "$gs/input/*" "$dir/" || { echo "mastermind: can't fetch inputs from $gs/input"; exit 1; }
  # Results, log, and DONE or FAILED from another VM, if this run moved here, so it carries on instead of starting over.
  "$GCLOUD" storage cp "$gs/results/*" "$dir/" 2> /dev/null
  chmod +x "$dir/mastermind"
  chown "$MM_USER:$MM_USER" "$dir"/*
  echo "$id" > "$dir/.inputs"
else
  # In case the shutdown script didn't get to copy them before a preemption.
  upload_results "$dir" "$gs"
fi

if [ -e "$dir/DONE" ] || [ -e "$dir/FAILED" ]; then
  echo "mastermind: run $run already finished"
  exit 0
fi

systemctl reset-failed mastermind-run 2> /dev/null
systemd-run --unit=mastermind-run /opt/mastermind/run.sh "$run"
echo "mastermind: started run $run"
