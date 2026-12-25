#!/usr/bin/env bash
# Build the benchmark and the MX3 integration check from the same fresh PTX.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(realpath -m "${1:?Specify a build directory}")
mkdir -p "$out"
export CUDA_HOME=${CUDA_HOME:-/opt/cuda} CUDA_CC=${CUDA_CC:-89}
export CC=${CC:-gcc-15} CXX=${CXX:-g++-15}
export NVCC_CCBIN="$(command -v "$CC")"
export CGO_ENABLED=1 GOFLAGS=-buildvcs=false
export CGO_CFLAGS="${CGO_CFLAGS:-} -I$CUDA_HOME/include"
export CGO_LDFLAGS="${CGO_LDFLAGS:-} -L$CUDA_HOME/lib64"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# Include local edits, never reuse tracked PTX wrappers or copy simulation data.
tar --exclude='*_wrapper.go' --exclude='*.ptx' --exclude='*.tmp' --exclude='cuda2go' \
    -cf - go.mod cmd cuda data draw dump engine freetype gui httpfs internal mag oommf \
    script svgo timer util grainxl/benchmark/gpu.go | tar -xf - -C "$work"
cd "$work"
{
    go version
    "$CC" --version
    "$CUDA_HOME/bin/nvcc" --version
    echo "CUDA_CC=$CUDA_CC NVCC_CCBIN=$NVCC_CCBIN"
    sha256sum cuda/{conv_stray.go,stray.h,stray*.cu} cuda/cu/memory.go internal/straycache/cache.go engine/ext_stray.go grainxl/benchmark/gpu.go
} > "$out/build.txt"
make -C cuda -j2 wrappers NVCC_COMPATIBILITY_FLAGS=-std=c++17
go build -o "$out/stray-gpu" ./grainxl/benchmark
go build -o "$out/mumax3-xl" ./cmd/mumax3
