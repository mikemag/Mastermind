# Shared by the Mastermind VM scripts in /opt/mastermind. Sourced, not run.

# An instance metadata attribute, failing when it isn't set.
md() {
  curl -sf -H 'Metadata-Flavor: Google' \
    "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"
}

instance_id() {
  curl -sf -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/id
}

GCLOUD="$(command -v gcloud || echo /snap/bin/gcloud)"
MM_USER="$(md mastermind-user || echo mike)"
MM_BUCKET="$(md mastermind-bucket || echo gs://mikemag-compute-bucket/mastermind)"
MM_RUNS="/home/$MM_USER/runs"

# Copies files to a gs:// folder with curl and the VM's own token. Not gcloud: it's a snap on Ubuntu's GCE images, and
# snaps can be gone by the time the shutdown script runs. curl also starts in no time, which matters in the 30 seconds
# a preemption allows.
gcs_upload() {
  local folder="$1" bucket prefix token f name
  shift
  bucket="${folder#gs://}"
  prefix="${bucket#*/}"
  bucket="${bucket%%/*}"
  token="$(curl -sf -H 'Metadata-Flavor: Google' \
    http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token |
    python3 -c 'import json, sys; print(json.load(sys.stdin)["access_token"])')" || return 1
  for f in "$@"; do
    name="$(python3 -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1], safe=""))' \
      "$prefix/$(basename "$f")")"
    curl -sf -X POST -H "Authorization: Bearer $token" -H 'Content-Type: application/octet-stream' \
      --data-binary @"$f" "https://storage.googleapis.com/upload/storage/v1/b/$bucket/o?uploadType=media&name=$name" \
      > /dev/null || echo "mastermind: couldn't upload $f to $folder"
  done
}

# Copies a run's results, log and DONE or FAILED marker to the bucket.
upload_results() {
  local dir="$1" gs="$2" files
  shopt -s nullglob
  files=("$dir"/mastermind_run_stats_*.json "$dir"/mastermind_log.txt "$dir"/DONE "$dir"/FAILED)
  shopt -u nullglob
  if [ ${#files[@]} -gt 0 ]; then
    gcs_upload "$gs/results" "${files[@]}"
  fi
}
