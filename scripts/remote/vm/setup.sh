#!/bin/bash
# Sets up the Mastermind GCE VM: the same toolchain as the container and mooncake, the same NVIDIA driver branch as
# mooncake, and the scripts that run games at boot and power the VM off when idle. Run as root by vm.sh setup, from
# the folder it copies over. Safe to re-run, which is how the scripts get updated. With "scripts", only installs the
# scripts, for a VM made from the mastermind-l4 image, which has the rest.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

here="$(cd "$(dirname "$0")" && pwd)"

if [ "${1:-full}" = full ]; then
  bash "$here/../install_toolchain.sh"
fi

# Ubuntu's prebuilt, signed open kernel modules for the 620 branch, like mooncake, but headless: what
# "ubuntu-drivers install --gpgpu nvidia:620-open" picks on an L4 VM, named here so a VM without a GPU gets the same and
# its disk can be the image for both. The flavour package (gcp) follows kernel updates.
if ! dpkg -l 'nvidia-utils-620' 2> /dev/null | grep -q '^ii'; then
  flavour="$(uname -r | sed -E 's/^[0-9.]+-[0-9]+-//')"
  apt-get -o DPkg::Lock::Timeout=600 install -y --no-install-recommends nvidia-headless-no-dkms-620-open \
    "linux-modules-nvidia-620-open-$(uname -r)" "linux-modules-nvidia-620-open-$flavour" nvidia-utils-620
fi

install -d /opt/mastermind
install -m 644 "$here/common.sh" /opt/mastermind/
install -m 755 "$here/startup.sh" "$here/run.sh" "$here/shutdown.sh" "$here/idle_check.sh" /opt/mastermind/

cat > /etc/systemd/system/mastermind-idle.service << 'EOF'
[Unit]
Description=Power off the Mastermind VM once it has been idle a while

[Service]
Type=oneshot
ExecStart=/opt/mastermind/idle_check.sh
EOF
cat > /etc/systemd/system/mastermind-idle.timer << 'EOF'
[Unit]
Description=Check every 5 minutes whether the Mastermind VM is idle

[Timer]
OnBootSec=5min
OnUnitActiveSec=5min

[Install]
WantedBy=timers.target
EOF
systemctl daemon-reload
systemctl enable --now mastermind-idle.timer

. /opt/mastermind/common.sh
install -d -o "$MM_USER" -g "$MM_USER" "$MM_RUNS"

# The same disk serves VMs without a GPU, for builds: the driver just never loads there.
if nvidia-smi > /dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
  echo "Setup done."
elif grep -q -s 0x10de /sys/bus/pci/devices/*/vendor; then
  echo "Setup done. Rebooting to load the NVIDIA driver."
  systemctl reboot
else
  echo "Setup done. This VM has no GPU, so it builds but can't run games."
fi
