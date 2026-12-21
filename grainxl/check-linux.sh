#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
case "${1:-8}" in
    8) exe="$here/mumax3-xl" ;;
    10|12) exe="$here/mumax3-xl-r$1" ;;
    *) echo "Expected region bits 8, 10 or 12" >&2; exit 2 ;;
esac
make test
tmp=$(mktemp -d)
echo "Test output: $tmp"
cp tests/*.mx3 "$tmp/"
cd "$tmp"
"$exe" -test
"$exe" -http="" check_regions.mx3
"$exe" -http="" check_grains.mx3
"$exe" -http="" check_exchange.mx3
"$exe" -http="" check_stray.mx3
python3 "$here/tests/check_plane.py" "$tmp/check_grains.out"
python3 "$here/tests/check_stray.py" "$tmp/check_stray.out"
