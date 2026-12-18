#!/bin/bash
# Installs the Mastermind build toolchain on Ubuntu 26.04, the same one mooncake uses: CUDA 13.5.1 from NVIDIA's
# ubuntu2604 repo (toolkit only, never NVIDIA's driver packages), gcc 15.2, cmake 4.2.3, and libcpuid. Works on amd64
# (the GCE VM) and arm64 (the Docker container on the Mac). Run as root.
#
# Usage: install_toolchain.sh [full|compiler]
#   full      the whole CUDA toolkit, with Nsight and the math libraries (default; mooncake and the VM)
#   compiler  only nvcc, the CUDA runtime with Thrust and CUB, cuobjdump and nvdisasm: everything Mastermind builds
#             with, and the same nvcc, so the same SASS. For the containers, which have no GPU to profile with, and
#             where the full toolkit is 13 GB per image.
set -euo pipefail

case "${1:-full}" in
  full) CUDA_PACKAGES=(cuda-toolkit-13-5=13.5.1-1) ;;
  compiler) CUDA_PACKAGES=(cuda-compiler-13-5=13.5.1-1 cuda-cudart-dev-13-5 cuda-nvdisasm-13-5) ;;
  *) echo "Usage: $0 [full|compiler]" >&2; exit 1 ;;
esac

export DEBIAN_FRONTEND=noninteractive

case "$(dpkg --print-architecture)" in
  amd64) NVIDIA_ARCH=x86_64 ;;
  arm64) NVIDIA_ARCH=sbsa ;;
  *) echo "Unsupported architecture $(dpkg --print-architecture)" >&2; exit 1 ;;
esac

apt-get -o DPkg::Lock::Timeout=600 update
apt-get -o DPkg::Lock::Timeout=600 install -y --no-install-recommends \
  build-essential cmake git ca-certificates curl gnupg \
  libcpuid-dev python3 python3-sortedcontainers less procps file

# NVIDIA's repo also carries drivers. The driver comes from Ubuntu's archive (nvidia-driver-620-open) on real machines,
# and from the host in containers, so never take any driver piece from NVIDIA's repo.
cat > /etc/apt/preferences.d/cuda-repo-no-drivers <<'EOF'
Package: nvidia-* libnvidia-* xserver-xorg-video-nvidia* libxnvctrl* dkms *-dkms
Pin: origin developer.download.nvidia.com
Pin-Priority: -1
EOF

curl -fsSL -o /tmp/cuda-keyring.deb \
  "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/${NVIDIA_ARCH}/cuda-keyring_1.1-1_all.deb"
dpkg -i /tmp/cuda-keyring.deb
rm /tmp/cuda-keyring.deb
apt-get -o DPkg::Lock::Timeout=600 update
apt-get -o DPkg::Lock::Timeout=600 install -y --no-install-recommends "${CUDA_PACKAGES[@]}"

echo 'export PATH=/usr/local/cuda/bin:$PATH' > /etc/profile.d/cuda.sh
# And for commands run over ssh, which skip the profile: sshd takes PATH from /etc/environment.
if [ -f /etc/environment ] && ! grep -q /usr/local/cuda/bin /etc/environment; then
  sed -i 's|^PATH="|PATH="/usr/local/cuda/bin:|' /etc/environment
fi

# Checkouts are often owned by another user (bind mounts in the container, scp'd trees on the VM).
git config --system --add safe.directory '*'

/usr/local/cuda/bin/nvcc --version | tail -2
gcc --version | head -1
cmake --version | head -1
