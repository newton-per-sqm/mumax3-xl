#!/usr/bin/env python3
"""Compare the Dec 23 binary with cache policies on matched CPU inputs."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from statistics import median

import numpy as np

import cpu
import gpu

# Same sizes, cells, signed gaps, seed and input hashes as the published run.
CASES = json.loads((gpu.HERE / "rtx4070/cpu.json").read_text())["cases"]
POLICIES = {
    "base": ("64", "layer"),  # Unmodified revision built by build-cache.sh
    "off": ("0", "layer"),
    "layer64": ("64", "layer"),
    "field64": ("64", "field"),
    "gradient64": ("64", "gradient"),
    "field1024": ("1024", "field"),
    "auto": ("auto", "field"),
}


def inputs(folder, name, source):
    case = CASES[name]
    if source:
        for filename in ("m.f32", "B.npy", "G.npy"):
            (folder / filename).symlink_to((source / name / filename).resolve(strict=True))
    else:
        cpu.measure(folder, tuple(case["mesh"]), 0, 1)
    with (folder / "m.f32").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != case["sha256"]:
            raise ValueError(f"{name}: input differs from December 23")
    return {key: np.load(folder / f"{key}.npy") for key in ("B", "G")}


def compare(args, folder, name, ref, mode, policy, trial):
    limit, order = POLICIES[policy]
    variant = "base" if policy == "base" else "candidate"
    worker = argparse.Namespace(**vars(args))
    worker.build = args.build / variant
    env = dict(os.environ, MUMAX3_STRAY_CACHE_MIB=limit, MUMAX3_STRAY_CACHE_ORDER=order,
               MUMAX3_STRAY_RESERVE_MIB=str(args.reserve_mib))
    result, planes = gpu.measure(worker, folder, CASES[name], ref, mode, env)
    digest = hashlib.sha256()
    for key in sorted(planes):
        digest.update(np.ascontiguousarray(planes[key]))
    stats = result["accuracy"]
    cache = result.get("cache", {})
    first = result.get("first_cache", {})
    samples = [s["compute_s"] * 1000 for s in result["samples"]]
    row = dict(mesh=name, mode=mode, trial=trial, policy=policy,
               first_ms=result["first"]["compute_s"]*1000, median_ms=median(samples),
               q1_ms=np.percentile(samples, 25), q3_ms=np.percentile(samples, 75),
               total_ms=median(s["total_s"] for s in result["samples"])*1000,
               process_MiB=result["process_mib"], min_free_MiB=min(result["free_bytes"])/gpu.MIB,
               cache_MiB=None, fields=cache.get("Fields"), gradients=cache.get("Gradients"),
               warm_hits=None, warm_misses=None, allocation_failures=cache.get("AllocationFailures"),
               B_error=stats.get("B", {}).get("max_over_peak"),
               G_error=stats.get("G", {}).get("max_over_peak"), output_sha256=digest.hexdigest())
    if variant == "candidate":
        n = args.warmups + args.repeats - 1
        row.update(cache_MiB=cache["Bytes"]/gpu.MIB,
                   warm_hits=(cache["Hits"]-first["Hits"])/n,
                   warm_misses=(cache["Misses"]-first["Misses"])/n)
        nx, ny, nz = CASES[name]["mesh"]
        spectra = cache["Fields"] + cache["Gradients"]
        expected = nz * dict(B=6, G=9, joint=15, split=15, separate=24)[mode]
        cap = 4096 if limit == "auto" else int(limit)
        # A partial cache must actually retain the preferred kernels. The
        # three independent columns use one extra distinct derivative (zzz).
        fields = 0 if mode == "G" else 6*nz
        gradients = 0 if mode == "B" else (10 if mode == "separate" else 9)*nz
        if (cache["Hits"] + cache["Misses"] != expected * (n+1)
                or spectra > cache["Capacity"] or cache["Bytes"] != spectra*16*(nx+1)*ny
                or cache["Fields"] > fields or cache["Gradients"] > gradients
                or (order == "field" and cache["Fields"] != min(fields, spectra))
                or (order == "gradient" and cache["Gradients"] != min(gradients, spectra))
                or cache["Bytes"] > cap*gpu.MIB):
            raise ValueError(f"Inconsistent cache statistics: {cache}")
    return row, result


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    for variant in ("base", "candidate"):
        shutil.copy(args.build / variant / "build.txt", out / f"{variant}.txt")
    gpu.snapshot(args.reserve_mib)
    gpu.integration(args.build.resolve() / "candidate", out)
    print("MX3 point, gap, source and mesh checks PASS", flush=True)
    failed = False
    writer = None
    with (out / "samples.jsonl").open("w") as log, (out / "comparison.csv").open("w") as csvfile:
        for name in args.meshes:
            with tempfile.TemporaryDirectory() as work:
                folder = Path(work)
                ref = inputs(folder, name, args.inputs)
                for mode in args.modes:
                    baseline = None
                    for trial in range(args.trials):
                        # Each timing block has an independent process and cache.
                        offset = trial % len(args.policies)
                        for policy in args.policies[offset:] + args.policies[:offset]:
                            row, raw = compare(args, folder, name, ref, mode, policy, trial+1)
                            if baseline is None:  # First trial starts with the original binary.
                                baseline = row["output_sha256"]
                            ok = raw["accuracy"]["passed"] and row["output_sha256"] == baseline
                            failed |= not ok
                            row["status"] = "PASS" if ok else "FAIL"
                            if writer is None:
                                writer = csv.DictWriter(csvfile, fieldnames=row, lineterminator="\n")
                                writer.writeheader()
                            writer.writerow(row)
                            csvfile.flush()
                            print(json.dumps(dict(**row, raw=raw), allow_nan=False), file=log, flush=True)
                            print(f"{name} {mode} #{trial+1} {policy}: {row['median_ms']:.4f} ms "
                                  f"{row['process_MiB']} MiB  {row['status']}", flush=True)
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--inputs", type=Path, help="Reuse a full CPU run including its arrays")
    parser.add_argument("--meshes", nargs="+", choices=CASES, default=["256x256x16"])
    parser.add_argument("--modes", nargs="+", choices=gpu.MODES, default=["joint", "split"])
    parser.add_argument("--policies", nargs="+", choices=POLICIES,
                        default=["base", "off", "layer64", "field64", "gradient64", "auto"])
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--reserve-mib", type=int, default=4096)
    args = parser.parse_args()
    if args.policies[0] != "base" or min(args.trials, args.repeats, args.warmups, args.reserve_mib) < 1:
        parser.error("put base first and use positive counts and reserve")
    raise SystemExit(run(args))
