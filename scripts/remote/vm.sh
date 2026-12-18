#!/bin/bash
# Controls the Mastermind L4 spot VM on GCE from the Mac, and any other Mastermind VM: MASTERMIND_VM names another
# (default pegasus), and MASTERMIND_VM_MACHINE gives the machine type to create it with (default g2-standard-4). A VM
# without a GPU, like MASTERMIND_VM=bulls-and-cows MASTERMIND_VM_MACHINE=e2-standard-4, builds but can't run games.
#
# The VM runs Ubuntu 26.04 with the same toolchain as the container (install_toolchain.sh) plus Ubuntu's
# nvidia-driver-620-open, like mooncake. Runs are driven by instance metadata, so most of this works with the VM off:
#   1. Build an x86 binary:  scripts/remote/container.sh build --x86
#   2. Upload it as a run:   scripts/remote/vm.sh push <run>
#   3. Start the run:        scripts/remote/vm.sh run <run>
# At every boot the VM resumes the run named in its mastermind-run metadata, until that run completes. After a spot
# preemption the VM is stopped, not deleted: start it again (the Google Cloud phone app works) and the run picks up
# where it left off, as long as the binary was built with shouldSkipCompletedGames = true. When the run completes, or
# fails, the VM copies its results to the bucket and powers off. With no run going it powers off after 30 idle minutes.
#
# The VM is named for its zone, like pegasus-us-east1-c, and there's one at a time; vm.sh finds it wherever it is.
# L4s often run out in a zone, spot ones especially. vm.sh move recreates the VM in another zone from the mastermind
# image, which has the driver, toolkit and scripts installed, so a move takes a few minutes. A moved VM resumes its run
# from the results in the bucket. vm.sh zones shows the capacity advisor's odds of getting a spot L4 in each zone right
# now, but they change by the minute, so move tries zones in that order until one has an L4.
#
# Usage: vm.sh create [--fresh] [zone...]   create the VM (spot, 25 GB disk) in the first of these zones with room
#                                (default: $MASTERMIND_VM_ZONE, else every US L4 zone, best odds first), from the
#                                mastermind image if there is one; with --fresh or without one, from plain Ubuntu 26.04
#        vm.sh setup             install the toolchain, driver and VM scripts; re-run to update the scripts
#        vm.sh image             save the VM's disk as the newest mastermind image, which serves VMs with and without
#                                an L4. Rebuild it on a --fresh VM, so it carries nothing from runs
#        vm.sh zones             each US L4 zone's odds of a spot L4 now, latest preemption rate, and spot price
#        vm.sh move [zone...]    recreate the VM in the first of these zones with an L4 (default: every other US L4
#                                zone, best odds first), from the image, carrying its machine type, run, pricing and
#                                idle limit over. Its own zone rebuilds it from the newest image
#        vm.sh start | stop | status | delete
#        vm.sh standard | spot   switch to on-demand pricing when spot L4s are out, and back (VM stopped)
#        vm.sh ssh [command]
#        vm.sh push <run> [binary]   upload a binary (default build-linux-amd64/mastermind) and its inputs
#        vm.sh run <run>         make <run> the VM's run and start it (starts the VM if it's off)
#        vm.sh norun             clear the run, so the VM boots without running anything
#        vm.sh idle <minutes>    idle minutes before power-off; 0 turns it off
#        vm.sh log <run>         tail a run's log
#        vm.sh results <run> [dir]   download a run's results (default ./<run>)
#
# Only touches this VM and gs://mikemag-compute-bucket/mastermind/ in monkeycam-web-app. Leave the rest of that project
# (its Cloud Run services are prod) alone.
set -euo pipefail
# All in braces so bash reads the whole script before running any of it: a long setup or move then survives the
# script changing underneath it.
{

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT=monkeycam-web-app
BASE="${MASTERMIND_VM:-pegasus}"
ZONE="${MASTERMIND_VM_ZONE:-}"  # found from the VM when not set
VM=""                           # $BASE-$ZONE, once the zone is known
MACHINE_TYPE="${MASTERMIND_VM_MACHINE:-g2-standard-4}"
IMAGE_FAMILY=mastermind
DISK_SIZE=25GB  # 17 GB used after setup
BUCKET=gs://mikemag-compute-bucket/mastermind
RUNS="$BUCKET/runs"
# The key the SSH agent holds (the one mooncake uses). gcloud's own google_compute_engine key has a passphrase, which
# non-interactive commands can't answer.
SSH_KEY="${MASTERMIND_VM_SSH_KEY:-$HOME/.ssh/id_ed25519_mike}"

g() { gcloud --project="$PROJECT" "$@"; }
gi() { g compute instances "$1" "$VM" --zone="$ZONE" "${@:2}"; }
vm_status() { gi describe --format='value(status)'; }
vm_ssh() { g compute ssh "$VM" --zone="$ZONE" --ssh-key-file="$SSH_KEY" -- "$@"; }

# The $BASE VMs, as "name zone" lines: $BASE-<zone>, or plain $BASE from before VMs were named for their zones.
list_vms() {
  g compute instances list --format='value(name,zone.basename())' < /dev/null |
    awk -v base="$BASE" -v zone="$ZONE" '($1 == base "-" $2 || $1 == base) && (zone == "" || $2 == zone)'
}

# Sets VM and ZONE to the one $BASE VM (in $ZONE, if set).
find_vm() {
  local found
  found="$(list_vms)"
  case "$found" in
    "") echo "There's no $BASE VM${ZONE:+ in $ZONE}. Make one with: vm.sh create" >&2; exit 1 ;;
    *$'\n'*) echo "There are $BASE VMs in more than one zone: set MASTERMIND_VM_ZONE to pick one." >&2; exit 1 ;;
  esac
  read -r VM ZONE <<< "$found"
}

need_run() {
  if [ -z "${1:-}" ]; then
    echo "Name the run." >&2
    exit 1
  fi
  case "$1" in
    *[!A-Za-z0-9._-]*) echo "Run names use only letters, digits, '.', '_' and '-'." >&2; exit 1 ;;
  esac
}

wait_for_ssh() {
  for _ in $(seq 30); do
    if vm_ssh true 2> /dev/null; then return 0; fi
    sleep 10
  done
  echo "No SSH to $VM after 5 minutes." >&2
  exit 1
}

have_image() { g compute images describe-from-family "$IMAGE_FAMILY" > /dev/null 2>&1; }

# Creates the VM in $ZONE from our image if there is one and FRESH isn't set, else from plain Ubuntu: spot unless given STANDARD, with any
# extra metadata given (",key=value..."). Spot with termination action STOP keeps the disk on preemption.
# block-project-ssh-keys keeps gcloud's SSH key on this instance instead of in the project's metadata. storage-rw is
# for the results bucket; the VM gets no other access to the project.
create_vm() {
  local image=(--image-family=ubuntu-2604-lts-amd64 --image-project=ubuntu-os-cloud)
  local pricing=(--provisioning-model=SPOT --instance-termination-action=STOP)
  [ -z "${FRESH:-}" ] && have_image && image=(--image-family="$IMAGE_FAMILY" --image-project="$PROJECT")
  [ "${1:-SPOT}" = STANDARD ] && pricing=(--provisioning-model=STANDARD)
  g compute instances create "$VM" --zone="$ZONE" \
    --machine-type="$MACHINE_TYPE" "${pricing[@]}" --maintenance-policy=TERMINATE \
    "${image[@]}" --boot-disk-size="$DISK_SIZE" --boot-disk-type=pd-balanced \
    --scopes=storage-rw,logging-write,monitoring-write \
    --metadata=block-project-ssh-keys=true,mastermind-bucket="$BUCKET",mastermind-user="$USER${2:-}" \
    --metadata-from-file=startup-script="$HERE/vm/startup_hook.sh",shutdown-script="$HERE/vm/shutdown_hook.sh"
}

# Creates the VM in zone $1 as $BASE-$1, setting ZONE and VM, with create_vm's pricing and metadata ($2 and $3). Says
# why when it can't.
try_create() {
  local err
  ZONE="$1"
  VM="$BASE-$1"
  if err="$(create_vm "${2:-}" "${3:-}" 2>&1 > /dev/null)"; then
    return 0
  elif grep -q -E 'EXHAUSTED|stockout|does not have enough resources' <<< "$err"; then
    echo "$1: no room"
  else
    echo "$1: $(grep -m1 -E 'ERROR|message:' <<< "$err" | sed 's/^ERROR: ([^)]*) //' | cut -c1-200)"
  fi
  return 1
}

# The US zones with L4s, each with the capacity advisor's odds of getting a spot one now ("-" when it has none to
# offer), best first.
zone_odds() {
  g compute accelerator-types list --format='value(name,zone.basename())' < /dev/null 2> /dev/null |
    awk '$1 == "nvidia-l4" && $2 ~ /^us-/ { print $2 }' | sort | while read -r z; do
    odds="$(g beta compute advice capacity --region="${z%-*}" --zones="$z" --provisioning-model=SPOT --size=1 \
      --instance-selection-machine-types="$MACHINE_TYPE" --target-distribution-shape=any-single-zone \
      --format='value(recommendations[0].scores.obtainability)' < /dev/null 2> /dev/null || true)"
    echo "$z ${odds:--}"
  done | sort -k2,2r -s
}

# Copies the VM scripts over and installs them: everything with "full", only the scripts with "scripts".
install_scripts() {
  wait_for_ssh
  g compute scp --zone="$ZONE" --ssh-key-file="$SSH_KEY" --recurse "$HERE/install_toolchain.sh" "$HERE/vm" "$VM":/tmp/
  vm_ssh "sudo bash /tmp/vm/setup.sh $1"
  gi add-metadata \
    --metadata-from-file=startup-script="$HERE/vm/startup_hook.sh",shutdown-script="$HERE/vm/shutdown_hook.sh"
}

cmd="${1:-}"
shift || true

if [ -z "$ZONE" ]; then
  case "$cmd" in
    create | push | results | zones | "") ;;
    *) find_vm ;;
  esac
fi

case "$cmd" in
  create)
    if [ -n "$(ZONE="" list_vms)" ]; then
      echo "There's already a $BASE VM: $(ZONE="" list_vms | tr '\n' ' ')To put it in another zone: vm.sh move" >&2
      exit 1
    fi
    if [ "${1:-}" = --fresh ]; then
      FRESH=1
      shift
    fi
    if [ $# -gt 0 ]; then
      zones="$*"
    elif [ -n "$ZONE" ]; then
      zones="$ZONE"
    else
      zones="$(zone_odds | awk '{ print $1 }')"
    fi
    created=""
    for z in $zones; do
      if try_create "$z"; then
        created="$z"
        break
      fi
    done
    if [ -z "$created" ]; then
      echo "No room for $BASE in $(echo $zones | tr ' ' ','). Try again later." >&2
      exit 1
    fi
    if [ -z "${FRESH:-}" ] && have_image; then
      install_scripts scripts
      echo "Created $VM from the $IMAGE_FAMILY image."
    else
      echo "Created $VM from plain Ubuntu. Next: vm.sh setup, then vm.sh image"
    fi
    ;;
  setup)
    install_scripts full
    ;;
  image)
    # From the running disk, so the VM needn't stop (a restart can hit a stockout). Flushed first; run folders on it
    # are ignored by any other VM, which fetches its runs from the bucket.
    # Without the apt cache and with free blocks trimmed, the image is smaller and cheaper to keep.
    [ "$(vm_status)" = RUNNING ] && vm_ssh "sudo apt-get clean && sudo fstrim / && sync"
    name="$IMAGE_FAMILY-$(date +%Y%m%d-%H%M%S)"
    disk="$(gi describe --format='value(disks[0].source.basename())')"
    g compute images create "$name" --family="$IMAGE_FAMILY" --source-disk="$disk" --source-disk-zone="$ZONE" --force
    old="$(g compute images list --filter="family=$IMAGE_FAMILY" --sort-by=~creationTimestamp --format='value(name)' |
      tail -n +3)"
    for i in $old; do g compute images delete "$i" --quiet; done  # keep the newest two
    ;;
  zones)
    # The advisor's odds, then the latest spot preemption rate and price from the last few weeks.
    zone_odds | while read -r z odds; do
      hist="$(g beta compute advice capacity-history --zone="$z" --provisioning-model=SPOT \
        --machine-type="$MACHINE_TYPE" --types=PREEMPTION,PRICE --format=json < /dev/null 2> /dev/null |
        python3 -c 'import json, sys
d = json.load(sys.stdin)
p = (d.get("preemptionHistory") or [{}])[-1].get("preemptionRate", 0)
c = (d.get("priceHistory") or [{}])[-1].get("listPrice", {})
print(round(float(p), 2), round(int(c.get("units", 0)) + c.get("nanos", 0) / 1e9, 3))' 2> /dev/null || true)"
      printf '%-15s odds %-5s preemption %-5s $/hr %s\n' "$z" "$odds" ${hist:-- -}
    done
    ;;
  move)
    have_image || { echo "Make the image first: vm.sh image" >&2; exit 1; }
    from="$ZONE"
    if [ $# -gt 0 ]; then
      zones="$*"
    else
      zones="$(zone_odds | awk -v from="$from" '$1 != from { print $1 }')"
    fi
    md="$(gi describe --format=json | python3 -c 'import json, sys
d = json.load(sys.stdin)
m = {i["key"]: i["value"] for i in d.get("metadata", {}).get("items", [])}
print(d["machineType"].split("/")[-1], d["scheduling"].get("provisioningModel", "STANDARD"),
      m.get("mastermind-run", "-"), m.get("mastermind-idle-minutes", "-"))')"
    read -r MACHINE_TYPE pricing run idle <<< "$md"
    [ "$run" = - ] && run=""
    [ "$idle" = - ] && idle=""
    # Stopping runs the shutdown script, which copies the run's results to the bucket for the new VM to pick up.
    [ "$(vm_status)" = TERMINATED ] || gi stop
    old="$VM"
    kept="$old"  # the old VM, until it's deleted
    moved=""
    for z in $zones; do
      if [ "$BASE-$z" = "$kept" ]; then
        # Its own zone, to rebuild it from the newest image: the new VM gets the same name, so the old one goes first.
        # The stop above put its run's results in the bucket.
        g compute instances delete "$kept" --zone="$from" --quiet
        kept=""
      fi
      if try_create "$z" "$pricing" "${idle:+,mastermind-idle-minutes=$idle}"; then
        moved="$z"
        break
      fi
    done
    if [ -z "$moved" ] && [ -n "$kept" ]; then
      echo "No L4 in $(echo $zones | tr ' ' ','). $old stays, stopped, in $from." >&2
      exit 1
    elif [ -z "$moved" ]; then
      echo "No L4 in $(echo $zones | tr ' ' ','), and $old is gone. Try again later with: vm.sh create, then" \
        "vm.sh run ${run:-<run>}. Its run is safe in the bucket." >&2
      exit 1
    fi
    [ -z "$kept" ] || g compute instances delete "$kept" --zone="$from" --quiet
    install_scripts scripts
    if [ -n "$run" ]; then
      gi add-metadata --metadata=mastermind-run="$run"
      vm_ssh "sudo /opt/mastermind/startup.sh"
    fi
    echo "Moved $old in $from to $VM.${run:+ Run $run carries on there.}"
    ;;
  start)
    gi start
    ;;
  stop)
    gi stop
    ;;
  standard)
    gi set-scheduling --provisioning-model=STANDARD --no-preemptible --clear-instance-termination-action
    ;;
  spot)
    gi set-scheduling --provisioning-model=SPOT --instance-termination-action=STOP
    ;;
  delete)
    read -r -p "Delete $VM and its disk, with any results not yet in the bucket? [y/N] " yes
    [ "$yes" = y ] && gi delete
    ;;
  status)
    gi describe --format='table(name,status,machineType.basename(),scheduling.provisioningModel,lastStartTimestamp)'
    echo "Run: $(gi describe --format='value(metadata.items.mastermind-run)')"
    if [ "$(vm_status)" = RUNNING ]; then
      vm_ssh 'nvidia-smi --query-gpu=name,pstate,power.draw,utilization.gpu,memory.used --format=csv,noheader;
              systemctl status --no-pager --lines=0 mastermind-run 2>/dev/null | head -3 || true'
    fi
    ;;
  ssh)
    vm_ssh "$@"
    ;;
  push)
    need_run "${1:-}"
    run="$1"
    top="$(git rev-parse --show-toplevel)"
    bin="${2:-$top/build-linux-amd64/mastermind}"
    if ! file "$bin" | grep -q 'ELF 64-bit.*x86-64'; then
      echo "$bin isn't an x86-64 Linux binary. Build one with: container.sh build --x86" >&2
      exit 1
    fi
    if ! grep -q -a 'Skipping completed run' "$bin"; then
      echo "Warning: $bin was built with shouldSkipCompletedGames = false, so after a preemption it replays completed games."
    fi
    if g storage ls "$RUNS/$run/input/" > /dev/null 2>&1; then
      echo "Run $run already exists in the bucket. Runs don't change once pushed: pick a new name." >&2
      exit 1
    fi
    g storage cp "$bin" "$top/valid_solutions.json" "$top/ACReduced.json" "$RUNS/$run/input/"
    echo "Pushed $run. Start it with: vm.sh run $run"
    ;;
  run)
    need_run "${1:-}"
    run="$1"
    g storage ls "$RUNS/$run/input/mastermind" > /dev/null || { echo "Push $run first." >&2; exit 1; }
    gi add-metadata --metadata=mastermind-run="$run"
    if [ "$(vm_status)" = RUNNING ]; then
      vm_ssh "sudo /opt/mastermind/startup.sh"
    else
      gi start
    fi
    echo "Run $run is starting. Results go to $RUNS/$run/results/"
    ;;
  norun)
    gi remove-metadata --keys=mastermind-run
    ;;
  idle)
    gi add-metadata --metadata=mastermind-idle-minutes="${1:?minutes}"
    ;;
  log)
    need_run "${1:-}"
    if [ "$(vm_status)" = RUNNING ]; then
      vm_ssh "tail -n 40 ~/runs/$1/mastermind_log.txt"
    else
      g storage cat "$RUNS/$1/results/mastermind_log.txt" | tail -n 40
    fi
    ;;
  results)
    need_run "${1:-}"
    dir="${2:-$1}"
    mkdir -p "$dir"
    g storage cp "$RUNS/$1/results/*" "$dir/"
    ls -l "$dir"
    ;;
  *)
    sed -n '2,36p' "$0"
    exit 1
    ;;
esac
exit
}
