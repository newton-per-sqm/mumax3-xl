#!/usr/bin/env bash
# Build the actual Dec 23 revision and the working tree from separate sources.
set -euo pipefail
out=$(realpath -m "${1:?Specify a new build directory}")
cd "$(dirname "$0")/../.."
base=458ccfd19d38147871bf272f662ca892865038ea
export CC=${CC:-gcc-15} CXX=${CXX:-g++-15}
git cat-file -e "$base^{commit}"
mkdir "$out"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
go test -count=1 ./internal/straycache
make -C grainxl -B cpu
git archive "$base" | tar -xf - -C "$work"
"$work/grainxl/benchmark/build.sh" "$out/base"
grainxl/benchmark/build.sh "$out/candidate"
echo "$base" > "$out/base/revision"
git rev-parse HEAD > "$out/candidate/revision"
