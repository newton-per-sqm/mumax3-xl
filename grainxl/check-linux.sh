#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
make test
tmp=$(mktemp -d)
echo "Test output: $tmp"
cp tests/*.mx3 "$tmp/"
cd "$tmp"
"$here/mumax3-xl" -test
"$here/mumax3-xl" -http="" check_grains.mx3
"$here/mumax3-xl" -http="" check_exchange.mx3
python3 "$here/tests/check_plane.py" "$tmp/check_grains.out"
