#!/usr/bin/env python3
"""Run the MX3 regression and compare five CUDA plane modes to a CPU run."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
MODES = ("B", "G", "joint", "split", "separate")
TOL = 3e-6  # Same global peak convention as grainxl/tests/check_stray.py.
MIB = 1 << 20


def snapshot(reserve_mib):
    def smi(query):
        return subprocess.check_output(
            ["nvidia-smi", query, "--format=csv,noheader,nounits"], text=True).splitlines()

    devices = smi("--query-gpu=name,driver_version,memory.total,memory.free,temperature.gpu")
    if len(devices) != 1:
        raise RuntimeError("Run on a single GPU so that CUDA and memory samples match")
    name, driver, total, free, temp = map(str.strip, devices[0].split(","))
    # Leave additional room for the context and the largest fixed case.
    if int(free) < reserve_mib + 2048:
        raise RuntimeError(f"Only {free} MiB free, need {reserve_mib + 2048} MiB to start")
    apps = smi("--query-compute-apps=process_name")
    for app in apps:
        if app != "/usr/bin/kwin_wayland" and "--type=gpu-process" not in app:
            raise RuntimeError("Another CUDA compute process is active")
    return dict(name=name, driver=driver, total_mib=int(total), free_mib=int(free),
                temperature_C=int(temp), desktop_clients=len(apps))


def errors(got, expected):
    if got.shape != expected.shape or not np.isfinite(got).all() or not np.isfinite(expected).all():
        raise ValueError("Malformed or nonfinite plane")
    delta = got.astype(float) - expected
    peak = float(np.abs(expected).max())
    if not peak:
        raise ValueError("Zero reference scale")
    maximum = float(np.abs(delta).max())
    return dict(max_abs=maximum, peak=peak, max_over_peak=maximum / peak,
                relative_l2=float(np.linalg.norm(delta.ravel()) / np.linalg.norm(expected.ravel())),
                component_max_abs=np.abs(delta).max(axis=(-2, -1)).tolist())


def load_planes(path, mesh, mode):
    nx, ny, _ = mesh
    a = np.fromfile(path, dtype="<f4").reshape({"B": 1, "G": 3}.get(mode, 4), 3, ny, nx)
    planes = {}
    if mode != "G":
        planes["B"] = a[0]
    if mode != "B":
        planes["G"] = a[-3:].swapaxes(0, 1)  # [field, derivative axis, y, x]
    return planes


def validate(planes, reference):
    stats = {key: errors(value, reference[key]) for key, value in planes.items()}
    checks = [v["max_over_peak"] for v in stats.values()]
    if "G" in planes:
        g = planes["G"].astype(float)
        scale = stats["G"]["peak"]
        stats["trace_over_peak"] = float(np.abs(g.trace()).max() / scale)
        stats["curl_over_peak"] = float(np.abs(g - g.swapaxes(0, 1)).max() / scale)
        checks.extend([stats["trace_over_peak"], stats["curl_over_peak"]])
    stats["passed"] = max(checks) <= TOL
    return stats


def integration(build, out):
    with tempfile.TemporaryDirectory() as work, (out / "mx3.log").open("w") as log:
        source = HERE.parent / "tests" / "check_stray.mx3"
        shutil.copy(source, work)
        for cmd in ([build / "mumax3-xl", "-http=", source.name],
                    [sys.executable, source.with_suffix(".py"), "check_stray.out"]):
            subprocess.run(cmd, check=True, cwd=work, stdout=log, stderr=subprocess.STDOUT)


def measure(args, folder, case, ref, mode, env=None):
    before = snapshot(args.reserve_mib)
    request = dict(case, mode=mode, warmups=args.warmups, repeats=args.repeats,
                   reserve=args.reserve_mib * MIB)
    if env is None:
        env = os.environ.copy()
    env.setdefault("MUMAX3_STRAY_RESERVE_MIB", str(args.reserve_mib))
    raw = subprocess.check_output([args.build.resolve() / "stray-gpu"], cwd=folder,
                                  input=json.dumps(request), text=True, env=env)
    result = json.loads(raw)
    result["before"] = before
    path = folder / "planes.f32"
    planes = load_planes(path, case["mesh"], mode)
    path.unlink()
    result["accuracy"] = validate(planes, ref)
    return result, planes


def recheck(args, cpu):
    """Test between-process variation with each mode in each position twice."""
    modes = ["joint", "split", "separate"]
    with (args.out / "recheck.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["mesh", "trial", "position", "mode", "compute_ms", "upload_ms",
                         "total_ms", "B_error", "G_error", "sha256"])
        for name in args.recheck:
            case = cpu["cases"][name]
            folder = args.out / name
            ref = {key: np.load(folder / f"{key}.npy") for key in ("B", "G")}
            for trial in range(6):
                for position, mode in enumerate(modes):
                    result, _ = measure(args, folder, case, ref, mode)
                    stats = result["accuracy"]
                    if not stats["passed"]:
                        raise ValueError(f"{name}/{mode}: numerical validation failed")
                    times = [1000 * median(s[k] for s in result["samples"])
                             for k in ("compute_s", "upload_s", "total_s")]
                    writer.writerow([name, trial+1, position+1, mode, *times,
                                     stats["B"]["max_over_peak"], stats["G"]["max_over_peak"],
                                     result["sha256"]])
                    print(f"{name} trial {trial+1} {mode:8} {times[0]:.4f} ms", flush=True)
                modes = modes[1:] + modes[:1]
                f.flush()


def run(args):
    out, build = args.out, args.build.resolve()
    cpu = json.loads((out / "cpu.json").read_text())
    if list(cpu["cases"]) != ["x".join(map(str, mesh)) for mesh in cpu["meshes"]]:
        raise ValueError("Incomplete CPU run")
    if args.recheck:
        return recheck(args, cpu)
    report = dict(started_utc=datetime.now(timezone.utc).isoformat(),
                  warmups=args.warmups, repeats=args.repeats, reserve_mib=args.reserve_mib,
                  tolerance=TOL, modes=MODES, cases={})
    if (out / "gpu.json").exists():
        raise FileExistsError("Use a new directory for each GPU run")
    shutil.copy(build / "build.txt", out)
    snapshot(args.reserve_mib)
    integration(build, out)
    report["mx3"] = "PASS"
    print("MX3 point and plane regression PASS", flush=True)
    failed = False
    for name, case in cpu["cases"].items():
        folder = out / name
        with (folder / "m.f32").open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != case["sha256"]:
            raise ValueError(f"{name}: mismatched M_full")
        ref = {key: np.load(folder / f"{key}.npy") for key in ("B", "G")}
        results = report["cases"][name] = {}
        for mode in MODES:
            result, planes = measure(args, folder, case, ref, mode)
            results[mode] = result
            check = result["accuracy"]
            if mode == "joint":
                joint = planes
            elif mode in ("split", "separate"):
                result["vs_joint"] = validate(planes, joint)
            passed = check["passed"] and result.get("vs_joint", {}).get("passed", True)
            failed |= not passed
            elapsed = median(s["compute_s"] for s in result["samples"])
            print(f"{name} {mode:8} {elapsed*1000:.4f} ms  "
                  f"{'PASS' if passed else 'FAIL'}  process {result['process_mib']} MiB",
                  flush=True)
            (out / "gpu.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--reserve-mib", type=int, default=4096)
    parser.add_argument("--recheck", nargs="+", metavar="MESH",
                        help="repeat joint/split/separate in rotating order on existing inputs")
    args = parser.parse_args()
    if min(args.warmups, args.repeats, args.reserve_mib) < 1:
        parser.error("warmups, repeats and reserve must be positive")
    sys.exit(run(args))
