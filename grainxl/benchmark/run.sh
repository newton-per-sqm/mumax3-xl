#!/usr/bin/env bash
# Full Manjaro / RTX 4070 benchmark. All paths are relative to the caller.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out="$here/results/$(date -u +%Y%m%dT%H%M%SZ)"
cpu=()
gpu=()
cpu_only=0
while (( $# )); do
    case "$1" in
        --out) out=${2:?Missing output directory}; shift ;;
        --quick) cpu+=(--quick) ;;
        --cpu-only) cpu_only=1 ;;
        --cpu-repeats) cpu+=(--repeats "${2:?Missing count}"); shift ;;
        --gpu-repeats) gpu+=(--repeats "${2:?Missing count}"); shift ;;
        --reserve-mib) gpu+=(--reserve-mib "${2:?Missing reserve}"); shift ;;
        --help|-h)
            echo "Usage: $0 [--quick] [--cpu-only] [--out NEW_DIR] [--cpu-repeats N] [--gpu-repeats N] [--reserve-mib N]"
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done
if [[ -e "$out" ]]; then echo "Output path already exists: $out" >&2; exit 2; fi
export CC=${CC:-gcc-15} CXX=${CXX:-g++-15}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONOPTIMIZE=0
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export MPLCONFIGDIR="$work/matplotlib"
echo "Results: $out"
python3 -c 'import numpy, scipy.fft, matplotlib'
make -B -C "$here/.." cpu
python3 -m unittest discover -s "$here" -v
if (( !cpu_only )); then
    nvidia-smi -L
    "$here/build.sh" "$work" >"$work/build.log" 2>&1 || { tail -40 "$work/build.log" >&2; exit 1; }
fi
python3 "$here/cpu.py" "$out" "${cpu[@]}"
status=0
if (( !cpu_only )); then
    python3 "$here/gpu.py" "$out" "$work" "${gpu[@]}" || status=$?
    if (( status )) && [[ ! -s "$out/gpu.json" ]]; then
        echo "GPU run failed. CPU results retained in $out" >&2
        exit "$status"
    fi
fi
python3 "$here/plot.py" "$out"
exit "$status"
