#!/usr/bin/env bash
# Build-only CUDA toolchain in a temporary directory on a Linux x86_64 CPU runner.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export CUDA_HOME="$work/cuda"
mkdir -p "$CUDA_HOME"
base=https://developer.download.nvidia.com/compute/cuda/redist
curl -fsSL --retry 3 "$base/redistrib_12.6.3.json" -o "$work/manifest.json"
for component in cuda_cccl cuda_cudart cuda_nvcc libcufft libcurand; do
    echo "Fetching $component"
    path=$(jq -er --arg name "$component" '.[$name]["linux-x86_64"].relative_path' "$work/manifest.json")
    sha=$(jq -er --arg name "$component" '.[$name]["linux-x86_64"].sha256' "$work/manifest.json")
    curl -fsSL --retry 3 "$base/$path" -o "$work/archive.tar.xz"
    echo "$sha  $work/archive.tar.xz" | sha256sum --check
    tar -xf "$work/archive.tar.xz" --strip-components=1 -C "$CUDA_HOME"
done

# Use the CUDA driver stub for linking and loading the parser only.
# No driver functions are invoked by the parser tests.
lib="$CUDA_HOME/lib"
test -f "$lib/stubs/libcuda.so"
ln -sf libcuda.so "$lib/stubs/libcuda.so.1"
export CGO_ENABLED=1 CGO_CFLAGS="-I$CUDA_HOME/include"
export CGO_LDFLAGS="-L$lib -L$lib/stubs"
export LD_LIBRARY_PATH="$lib:$lib/stubs:${LD_LIBRARY_PATH:-}"
"$CUDA_HOME/bin/nvcc" --version
make -j2 cudakernels CUDA_CC=86
go build -o "$work/mumax3-xl" ./cmd/mumax3
test -x "$work/mumax3-xl"
go test -vet=off -count=1 -v -run '^TestGrainXLScripts$' ./engine
