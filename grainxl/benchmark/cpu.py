#!/usr/bin/env python3
"""Measure the repository CPU field and the benchmark-only CPU tensor."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import grainxl as gx
from reference import gradient

ROOT = Path(__file__).resolve().parents[2]
# B only, median of three, grainxl/VALIDATION_RTX4070.md (2026-12-20).
HISTORICAL_S = {(128, 128, 8): 0.204, (256, 256, 16): 1.738,
                (512, 512, 16): 5.947, (1024, 1024, 16): 27.686}
SMALL = (7, 5, 3)
SEED = 23


def magnetization(mesh):
    """Contiguous Float32 M_full[component,z,y,x], with vacuum and partial fill."""
    nx, ny, nz = mesh
    rng = np.random.Generator(np.random.PCG64(SEED))
    m = rng.standard_normal((3, nz, ny, nx), dtype=np.float32)
    m *= np.float32(1.4e6) / np.sqrt(np.sum(m*m, axis=0))
    m[:, :, ::11, ::7] = 0
    m[:, :, 1::11, 1::7] *= 0.5
    return m


def measure(folder, mesh, warmups, repeats):
    cell, gap = ((2e-9, 3e-9, 4e-9), -7e-9) if mesh == SMALL else ((2e-9,)*3, 50e-9)
    m = magnetization(mesh)
    m.tofile(folder / "m.f32")
    case = dict(mesh=mesh, cell_m=cell, gap_m=gap, sha256=hashlib.sha256(m).hexdigest(),
                historical_B_s=HISTORICAL_S.get(mesh), cpu_s=[])
    for run in range(warmups + repeats):
        t0 = time.perf_counter()
        b = gx.plane(m, cell, gap)
        t1 = time.perf_counter()
        g = gradient(m, cell, gap)
        t2 = time.perf_counter()
        if not (np.isfinite(b).all() and np.isfinite(g).all()):
            raise ValueError(f"{mesh}: nonfinite CPU reference")
        print(f"{mesh} CPU {'warmup' if run < warmups else 'sample'} "
              f"B {t1-t0:.6f} s, G {t2-t1:.6f} s", flush=True)
        if run >= warmups:
            case["cpu_s"].append(dict(B=t1-t0, G=t2-t1, joint=t2-t0))
    np.save(folder / "B.npy", b)
    np.save(folder / "G.npy", g)
    if mesh == SMALL:
        # Independent direct sums and a fourth-order centred stencil, including
        # physical z below the mesh. Keep this outside the FFT measurements.
        sys.path.insert(0, str(ROOT / "grainxl/tests"))
        from check_stray import gradient as direct_gradient

        nx, ny, nz = mesh
        ref = np.empty_like(g)
        for y, x in np.ndindex(ny, nx):
            point = [(x - (nx-1)/2)*cell[0], (y - (ny-1)/2)*cell[1],
                     gap + np.sign(gap)*nz*cell[2]/2]
            ref[:, :, y, x] = direct_gradient(m, cell, point, abs(gap)*0.001)
        error = float(np.max(np.abs(g-ref)) / np.max(np.abs(ref)))
        case["direct_G_max_over_peak"] = error
        if not error <= 1e-7:
            raise ValueError(f"CPU gradient failed direct field check: {error}")
    return case


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.warmups, args.repeats) < 1:
        parser.error("warmups and repeats must be positive")
    meshes = [SMALL, (128, 128, 8)] if args.quick else [
        SMALL, (128, 128, 1), (128, 128, 8), (128, 128, 16), *list(HISTORICAL_S)[1:]]
    args.out.mkdir(parents=True, exist_ok=False)
    info = dict(started_utc=datetime.now(timezone.utc).isoformat(),
                commit=command("git", "rev-parse", "HEAD"),
                cxx=command(os.getenv("CXX", "g++"), "--version").splitlines()[0],
                sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (ROOT / "internal/grainxl/core.cpp", ROOT / "grainxl/grainxl.py",
                                   Path(__file__).resolve(),
                                   Path(__file__).resolve().with_name("reference.py"))},
                meshes=meshes,
                cpu=next(s.split(":")[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                         if s.startswith("model name")),
                system=platform.platform(), os=platform.freedesktop_os_release()["PRETTY_NAME"],
                python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                seed=SEED, warmups=args.warmups, repeats=args.repeats, cases={})
    for mesh in meshes:
        name = "x".join(map(str, mesh))
        folder = args.out / name
        folder.mkdir()
        info["cases"][name] = measure(folder, mesh, args.warmups, args.repeats)
        (args.out / "cpu.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
