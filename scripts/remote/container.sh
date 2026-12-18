#!/bin/bash
# Runs the Mastermind Linux toolchain (Ubuntu 26.04, CUDA 13.5.1, gcc 15.2) in Docker on the Mac.
#
# Two images come from the same Dockerfile:
#   arm64  native and fast, for everyday builds and for reading PTX and SASS. This is the default.
#   amd64  x86_64 under Rosetta, slower, only to build binaries that ship to the GCE VM (pass --x86).
# Neither has a GPU. NVIDIA's toolkit can't cross-compile from arm64 to x86_64, hence the second image.
#
# Usage: container.sh image [arm64|amd64|all]    build the image(s)
#        container.sh build [--x86] [cmake args]   configure and build this checkout into build-linux-<arch>/
#        container.sh shell [--x86]                interactive shell in this checkout
#        container.sh run   [--x86] cmd args...    run a command in this checkout
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE=mastermind-dev

cmd="${1:-}"
shift || true

arch=arm64
if [ "${1:-}" = "--x86" ]; then
  arch=amd64
  shift
fi

build_image() {
  local a="$1"
  docker build --platform "linux/$a" -t "$IMAGE:$a" "$HERE"
}

# Mount the checkout at the same path as on the Mac, plus the main repo's .git when this is a worktree, so git (and
# CMake's branch and commit info) work inside the container.
docker_run() {
  local top common tty=()
  top="$(git -C "$PWD" rev-parse --show-toplevel)"
  common="$(cd "$top" && cd "$(git rev-parse --git-common-dir)" && pwd)"
  local mounts=(-v "$top:$top")
  case "$common" in
    "$top"/*) ;;
    *) mounts+=(-v "$common:$common") ;;
  esac
  local workdir="$PWD"
  case "$workdir" in
    "$top" | "$top"/*) ;;
    *) workdir="$top" ;;
  esac
  [ -t 0 ] && [ -t 1 ] && tty=(-t)
  if ! docker image inspect "$IMAGE:$arch" > /dev/null 2>&1; then
    build_image "$arch"
  fi
  docker run --rm -i ${tty[@]+"${tty[@]}"} --platform "linux/$arch" "${mounts[@]}" -w "$workdir" \
    --hostname "mastermind-dev-$arch" "$IMAGE:$arch" "$@"
}

case "$cmd" in
  image)
    case "${1:-arm64}" in
      all) build_image arm64; build_image amd64 ;;
      arm64 | amd64) build_image "$1" ;;
      *) echo "Unknown image '$1'" >&2; exit 1 ;;
    esac
    ;;
  build)
    top="$(git rev-parse --show-toplevel)"
    dir="$top/build-linux-$arch"
    docker_run bash -c "cmake -S '$top' -B '$dir' $* && cmake --build '$dir' -j"
    echo "Built $dir/mastermind"
    ;;
  shell)
    docker_run bash -l
    ;;
  run)
    docker_run "$@"
    ;;
  *)
    sed -n '2,13p' "$0"
    exit 1
    ;;
esac
