#!/usr/bin/env bash
# Build each profile in a separate tree. A stale PTX wrapper compiled for a
# different region width would read the wrong device addresses.
set -euo pipefail
bits=${1:-8}
case "$bits" in
    8) width=8 ;;
    10|12) width=16 ;;
    *) echo "Expected region bits 8, 10 or 12" >&2; exit 2 ;;
esac
out=$(realpath -m "${2:?Output path required}")
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# Include local source changes, excluding binaries and generated kernels.
tar --exclude=.git --exclude='./validation-results' \
    --exclude='*.out' --exclude='*.ptx' --exclude='*.tmp' \
    --exclude='*_wrapper.go' --exclude='cuda2go' --exclude='mumax3-xl*' \
    --exclude='*.so' --exclude='__pycache__' -cf - . | tar -xf - -C "$work"
cd "$work"
if [[ $bits != 8 ]]; then
    cat > cuda/regionid.go <<GO
package cuda

const RegionBits = $bits

type RegionID = uint$width
GO
    cat > cuda/regionid.h <<HEADER
#pragma once
#include <stdint.h>
typedef uint${width}_t region_t;
HEADER
fi

export CGO_ENABLED=1
echo "Material regions: $((1 << bits)), storage: $width bits per cell"
make -j2 cudakernels CUDA_CC="${CUDA_CC:?Specify CUDA_CC, e.g. 86}"
go build -o "$out" ./cmd/mumax3
test -x "$out"
if [[ ${3:-} == test ]]; then
    EXPECT_REGION_BITS="$bits" go test -vet=off -count=1 -v -run '^TestGrainXL' ./engine
fi
