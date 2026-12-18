# Remote development: a Linux container on the Mac, and an L4 VM on GCE

Both use the same toolchain as mooncake: Ubuntu 26.04, CUDA 13.5.1 from NVIDIA's repo, gcc 15.2, cmake 4.2.3, all
installed by [install_toolchain.sh](install_toolchain.sh).

## The container: builds, PTX and SASS on the Mac

[container.sh](container.sh) runs the toolchain in Docker, with this checkout mounted at the same path. There is no
GPU, so the binary runs its unit tests and then stops.

```bash
scripts/remote/container.sh build            # native arm64, into build-linux-arm64/
scripts/remote/container.sh shell            # a shell in the checkout
scripts/remote/container.sh run cuobjdump -sass build-linux-arm64/mastermind
scripts/remote/container.sh build --x86      # x86_64 under Rosetta, into build-linux-amd64/, to run on the VM
```

The arm64 image is the everyday one. The amd64 image is about 1.8x slower under Rosetta, and only builds binaries for
the VM, since NVIDIA's toolkit can't cross-compile from arm64 to x86_64. SASS depends only on the CUDA version and the
target, so the two images show the same SASS. Under Rosetta, `-march=native` gets AVX2 but no AVX-512, so x86 binaries
run on the VM and on mooncake.

The images hold only the compiler parts of the toolkit (`install_toolchain.sh compiler`: nvcc, the runtime, Thrust and
CUB, cuobjdump and nvdisasm), about 1.9 GB each instead of 13 GB, since there's no GPU to profile. They add gdb and
ninja, for CLion. The VM and mooncake get the whole toolkit. Docker Desktop gives containers 8 GB of memory and a 60 GB
disk by default; raise them in Docker Desktop's settings if a big build runs out.

### In CLion

Use the image as a CLion Docker toolchain. CLion stays native on the Mac, and runs CMake, gcc, nvcc and gdb in the
container. Code insight then uses the container's headers and nvcc's settings, so CUDA code gets completion and
navigation, and the CUDA branches of `#if` blocks are live.

1. Build the image: `scripts/remote/container.sh image` (and `image amd64` for the x86 one).
2. In Settings, Build, Execution, Deployment, Toolchains, add a Docker toolchain with image `mastermind-dev:arm64`.
   In its Container settings, bind `/Users/mike/dev` to the same path in the container. CLion otherwise mounts the
   project under /tmp, where a worktree's `.git` can't reach the main checkout, and paths in errors don't match the
   Mac. CLion should find cmake, gcc, g++ and gdb in the container.
3. In Settings, Build, Execution, Deployment, CMake, add a profile that uses that toolchain, such as "Release Linux
   CUDA". Keep it separate from container.sh's build-linux-* folders, which use a different generator. Keep the Mac
   profile too, for CPU builds on the Mac.
4. Pick the profile in the toolbar. Its CMake output should say `Looking for a CUDA compiler -
   /usr/local/cuda/bin/nvcc`. CLion runs the container with the Mac's PATH, which hides nvcc, so the image sets
   `CUDACXX` for CMake; without it the build quietly leaves CUDA out.

For binaries for the VM, add a second toolchain with `mastermind-dev:amd64` (runs under Rosetta) and a profile for it,
then push its binary with `vm.sh push <run> <build folder>/mastermind`. Running or debugging from CLion happens in the
container: host code debugs with gdb, but there's no GPU, so the binary stops after its tests. CLion's CUDA code
insight is clang-based, and clang may not know everything in CUDA 13.5, so trust the build over the occasional red
underline in device code.

## The VM: pegasus

pegasus is a spot g2-standard-4 with one L4 (sm_89, like the 4090) in project monkeycam-web-app. It moves between
zones as L4s come and go, and is named for the zone it's in, like `pegasus-us-east4-a`, because instance names must be
unique across the project's zones. [vm.sh](vm.sh) finds it wherever it is, and its header lists every command. A run
goes like this:

```bash
scripts/remote/container.sh build --x86     # with shouldSkipCompletedGames = true in main.cpp
scripts/remote/vm.sh push es-6p15c          # uploads the binary and its inputs under the run's name
scripts/remote/vm.sh run es-6p15c           # sets the VM's run, and starts the VM if it's off
scripts/remote/vm.sh log es-6p15c
scripts/remote/vm.sh results es-6p15c       # downloads the results when it's done
```

- At every boot the VM resumes the run named in its `mastermind-run` metadata, until that run is done. A spot
  preemption stops the VM and keeps its disk. Start it again, from the Google Cloud phone app if you like, and the run
  carries on, losing only the game in progress. Each boot writes a new `mastermind_run_stats_<time>_<vm>.json`,
  because mastermind truncates an existing file of the same name.
- When the run finishes, the VM copies the results and log to
  `gs://mikemag-compute-bucket/mastermind/runs/<run>/results/` and powers off. It also copies them whenever it stops.
- `vm.sh norun` clears the run, so the VM boots without running anything. With no run going, the VM powers off after
  30 idle minutes (no SSH connection, build, or profiler); `vm.sh idle <minutes>` changes that, and 0 turns it off.
- Runs don't change once pushed. To try another binary, push it under a new name.
- The L4 has 58 SMs, about 300 GB/s and a 72 W cap, against 128 SMs and about 1 TB/s on the 4090. Its times are for
  comparing builds on the same VM, not for the 4090 tables.

### When there are no L4s

L4s run out often. Setting pegasus up hit stockouts all afternoon: at one point no US zone had a spot L4 at all, and
at another only us-west4-a did. When the VM won't start:

- Try again in a few minutes. Or `vm.sh standard` to start it at the higher on-demand price, and `vm.sh spot` once
  it's stopped again.
- `vm.sh move` moves it to another zone. It stops the VM, which copies the run's results to the bucket, then tries
  every other US zone with L4s, best odds first, until one gives it an L4. The new VM boots from the `mastermind`
  image, so it only needs the VM scripts copied over, and takes up the run from the bucket. `vm.sh move us-east4-a
  us-east4-c` tries only those zones. If no zone has an L4, pegasus stays where it was. Once it moves, the old VM and
  its disk are deleted. Moving to its own zone rebuilds it from the newest image, but that deletes the old VM first,
  and if the zone then has no L4, there's no pegasus until `vm.sh create` finds room (the run is safe in the bucket).
- `vm.sh zones` shows the odds the capacity advisor gives each zone, with its latest spot preemption rate and price.
  The odds change by the minute: in one afternoon us-east4 went from the best odds to none, and us-west1-b from
  stocked out to the best. us-west4 is dearer, and us-east4 cheaper, than the rest.

### Setting up

The VM's scripts are in [vm/](vm/) and get installed in /opt/mastermind. `vm.sh create` makes pegasus from the newest
`mastermind` image in the first zone with room, best odds first, on a 25 GB disk (13 GB used, 11 GB free), and copies
the scripts over. Re-run `vm.sh setup` after changing the scripts.

The image has the full toolchain, Ubuntu's nvidia-driver-620-open and the scripts, and serves VMs with or without a GPU:
without one, the driver never loads, and the VM builds but can't run games. Images are global, so one serves every
zone. To rebuild it, after a toolchain change, make a cheap VM with no GPU from plain Ubuntu, set it up, image it and
delete it:

```bash
export MASTERMIND_VM=bulls-and-cows MASTERMIND_VM_MACHINE=e2-standard-4
scripts/remote/vm.sh create --fresh    # from plain Ubuntu 26.04
scripts/remote/vm.sh setup             # about 10 minutes
scripts/remote/vm.sh image             # keeps the newest two
scripts/remote/vm.sh delete
```

The same two variables make a no-GPU x86 build VM from the image, if Rosetta goes away or the amd64 container is too
slow: `vm.sh create`, then `vm.sh ssh` to build there.

### What it costs

- The L4 VM costs about $0.42 an hour on spot ($0.37 in us-east4), and nothing while it's stopped.
- Its own 25 GB boot disk costs about $2.50 a month, whether the VM is running or stopped. VMs don't share disks:
  each VM's disk is a copy of the image.
- The image is about 6 GiB compressed. At $0.05 per GiB-month that's about $0.30 a month, or $0.60 for the two
  `vm.sh image` keeps, if it's billed on its compressed size, and $1.25 each if on its 25 GB disk size. Images are
  global, and making a disk from one in any zone costs nothing.
- An e2-standard-4 spot VM, for building, costs a few cents an hour.

monkeycam-web-app also runs a website's production Cloud Run services. These scripts only touch pegasus and the
bucket folder above, and pegasus can only read and write storage, so leave the rest of the project alone.
