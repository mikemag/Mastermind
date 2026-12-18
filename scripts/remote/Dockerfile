# Mastermind Linux build container: Ubuntu 26.04, CUDA 13.5.1, gcc 15.2, cmake 4.2.3, the same toolchain as mooncake
# and the GCE VM, less the parts that need a GPU (see install_toolchain.sh). It compiles everything and shows PTX and
# SASS, but has no GPU.
# Build and use it with scripts/remote/container.sh, or as a CLion Docker toolchain (see README.md).
FROM ubuntu:26.04

COPY install_toolchain.sh /tmp/
RUN /tmp/install_toolchain.sh compiler && rm /tmp/install_toolchain.sh && \
    apt-get -o DPkg::Lock::Timeout=600 install -y --no-install-recommends gdb ninja-build && \
    rm -rf /var/lib/apt/lists/*

ENV PATH=/usr/local/cuda/bin:${PATH}
# CLion runs its Docker toolchains with the Mac's PATH, which hides nvcc, and CMake then quietly builds without CUDA.
# CMake looks at CUDACXX first.
ENV CUDACXX=/usr/local/cuda/bin/nvcc
