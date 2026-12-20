#!/usr/bin/env bash
# Reproduce the ordering in which the shorter target starts after the
# longer target has produced its PTX but before cuda2go has read it.
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -r cuda go.mod util "$work/"
cd "$work/cuda"
cc=${CUDA_CC:?Set CUDA_CC to one compute capability}
[[ $cc =~ ^[0-9]+$ ]]
make -B topologicalcharge-lattice_wrapper.go
test -s "topologicalcharge-lattice_${cc}.ptx"
make -B topologicalcharge_wrapper.go
test -s "topologicalcharge_${cc}.ptx"
test -s "topologicalcharge-lattice_${cc}.ptx"
