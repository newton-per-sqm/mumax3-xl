#!/usr/bin/env bash
# Build in a dedicated local MuMax3 source checkout. Keep the system binary intact.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "$here/.." && pwd)
cd "$here"
go version
export CGO_ENABLED=1
if [[ -z "${CUDA_HOME:-}" ]]; then
    CUDA_HOME=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
fi
export CUDA_HOME
test -x "$CUDA_HOME/bin/nvcc"
export CGO_CFLAGS="${CGO_CFLAGS:-} -I$CUDA_HOME/include"
export CGO_LDFLAGS="${CGO_LDFLAGS:-} -L$CUDA_HOME/lib64"
if [[ -z "${CUDA_CC:-}" ]]; then
    CUDA_CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sed -n '1s/\.//p')
fi
[[ "$CUDA_CC" =~ ^[0-9]+$ ]] || { echo "Set CUDA_CC manually (e.g. 86)." >&2; exit 1; }
export CUDA_CC
cd "$src"
go test ./internal/grainxl
bits=${1:-8}
output="$here/mumax3-xl"
if [[ "$bits" != 8 ]]; then output="$output-r$bits"; fi
bash grainxl/region-build.sh "$bits" "$output"
echo "Built $output"
