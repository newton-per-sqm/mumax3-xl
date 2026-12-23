#!/usr/bin/env python3
"""Regenerate tables and figures from measured JSON, without CUDA or raw arrays."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def timings(samples, key):
    values = np.array([s[key] for s in samples]) * 1000
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"Invalid timing for {key}")
    return np.percentile(values, [25, 50, 75])


def summarize(cpu, gpu):
    if len(cpu["cases"]) != len(cpu["meshes"]):
        raise ValueError("Incomplete CPU run")
    if gpu is not None:
        if (gpu.get("mx3") != "PASS" or gpu["cases"].keys() != cpu["cases"].keys()
                or any(set(results) != set(gpu["modes"]) for results in gpu["cases"].values())):
            raise ValueError("Incomplete GPU run")
    rows, details = [], []
    for name, case in cpu["cases"].items():
        if len(case["cpu_s"]) != cpu["repeats"]:
            raise ValueError(f"{name}: missing CPU samples")
        hist = case["historical_B_s"]
        row = dict(mesh=name, cells=int(np.prod(case["mesh"])), gap_nm=case["gap_m"]*1e9,
                   historical_B_ms=hist*1000 if hist else None)
        for key in ("B", "G", "joint"):
            q1, ms, q3 = timings(case["cpu_s"], key)
            row[f"cpu_{key}_ms"] = ms
            row[f"cpu_{key}_iqr_ms"] = q3-q1
        row["status"] = "SKIPPED"
        rows.append(row)
        if gpu is None:
            continue

        row["status"] = "PASS"
        for mode in gpu["modes"]:
            run = gpu["cases"][name][mode]
            if run["sha256"] != case["sha256"] or len(run["samples"]) != gpu["repeats"]:
                raise ValueError(f"{name}/{mode}: M_full or sample count mismatch")
            q1, ms, q3 = timings(run["samples"], "compute_s")
            total = timings(run["samples"], "total_s")[1]
            free = np.asarray(run["free_bytes"]) / 2**20
            check = run["accuracy"]
            ok = check["passed"] and run.get("vs_joint", {}).get("passed", True)
            if not ok:
                row["status"] = "FAIL"
            detail = dict(mesh=name, mode=mode, status="PASS" if ok else "FAIL",
                          compute_ms=ms, q1_ms=q1, q3_ms=q3, total_ms=total,
                          upload_ms=timings(run["samples"], "upload_s")[1],
                          download_ms=timings(run["samples"], "download_s")[1],
                          first_compute_ms=run["first"]["compute_s"]*1000,
                          plan_ms=run["plan_s"]*1000, process_MiB=run["process_mib"],
                          sampled_delta_MiB=free[0]-free.min(), min_free_MiB=free.min(),
                          trace_over_peak=check.get("trace_over_peak"),
                          curl_over_peak=check.get("curl_over_peak"))
            for key in ("B", "G"):
                for metric in ("max_abs", "max_over_peak", "relative_l2"):
                    detail[f"{key}_{metric}"] = check.get(key, {}).get(metric)
            details.append(detail)
            row[f"gpu_{mode}_ms"] = ms
            if mode in ("B", "G", "joint"):
                row[f"{mode}_speedup"] = row[f"cpu_{mode}_ms"] / ms
                row[f"{mode}_speedup_with_copies"] = row[f"cpu_{mode}_ms"] / total
            if mode == "joint":
                row.update(joint_total_ms=total, process_MiB=run["process_mib"],
                           sampled_delta_MiB=detail["sampled_delta_MiB"],
                           B_error=check["B"]["max_over_peak"], G_error=check["G"]["max_over_peak"],
                           Mcells_s=row["cells"] / (1000*ms))
        for mode in ("split", "separate"):
            row[f"{mode}_over_joint"] = row[f"gpu_{mode}_ms"] / row["gpu_joint_ms"]
    return rows, details


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_rechecks(ax, path, data, cpu, blue, orange):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for i, mesh in enumerate(data):
        name = mesh["mesh"]
        trials = {}
        for r in rows:
            if r["mesh"] != name:
                continue
            if r["sha256"] != cpu["cases"][name]["sha256"]:
                raise ValueError(f"{name}: mismatched recheck input")
            trials.setdefault(r["trial"], {})[r["mode"]] = float(r["compute_ms"])
        if not trials:
            continue
        if len(trials) != 6 or any(len(t) != 3 for t in trials.values()):
            raise ValueError(f"{name}: incomplete recheck")
        for mode, color, offset in [("separate", blue, -.08), ("split", orange, .08)]:
            ratios = [t[mode] / t["joint"] for t in trials.values()]
            ax.scatter(np.full(len(ratios), i+offset), ratios, s=24, facecolor="white",
                       edgecolor=color, zorder=4)


def plot(out, cpu, gpu, rows):
    # The odd, anisotropic below-plane regression is not a scaling case.
    data = [r for r in rows if r["gap_nm"] > 0]
    x = np.arange(len(data))
    labels = [r["mesh"].replace("x", "×") for r in data]
    blue, orange, teal, purple = "#2457A6", "#C34D18", "#00776D", "#7948A0"
    ink = "#162D42"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "svg.fonttype": "none", "svg.hashsalt": "grainxl-stray",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#BBC9D5", "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "axes.titlepad": 11,
                         "legend.frameon": False, "legend.fontsize": 9})
    fig, axes = plt.subplots(3 if gpu else 1, 2, figsize=(14, 12 if gpu else 5), squeeze=False)
    fig.subplots_adjust(left=.077, right=.98, bottom=.08 if gpu else .16,
                        top=.89 if gpu else .75, hspace=.58, wspace=.23)
    fig.text(.04, .957 if gpu else .92, "GrainXL    /    External field and gradient planes",
             weight="bold", fontsize=18)
    device = next(iter(gpu["cases"].values()))["joint"]["before"]["name"] if gpu else "GPU skipped"
    subtitle = f"{cpu['cpu']}    •    {device}    •    {cpu['commit'][:10]}    •    +50 nm, 2 nm cells"
    fig.text(.04, .932 if gpu else .85, subtitle, color="#506578", fontsize=11)
    if any(row["status"] == "FAIL" for row in rows):
        fig.text(.97, .957, "Numerical validation FAILED", color="#AE251B", ha="right", weight="bold")

    def panel(ax, title, unit, log=False):
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_xlim(-.4, len(data)-.6)
        ax.grid(axis="y", alpha=.28)
        ax.set_axisbelow(True)
        if log and (gpu or len(data) > 1):
            ax.set_yscale("log")

    def line(ax, key, label, color, marker="o", style="-"):
        y = np.array([r[key] for r in data], dtype=float)
        if np.isfinite(y).any():
            ax.plot(x, y, marker=marker, ls=style, label=label, color=color, lw=2, ms=6)

    a, b = axes[0]
    panel(a, "Field B", "Median time [ms]", True)
    line(a, "cpu_B_ms", "CPU FFT", blue)
    line(a, "historical_B_ms", "CPU, 20 Dec", orange, "x", "none")
    panel(b, "Gradient tensor G", "Median time [ms]", True)
    line(b, "cpu_G_ms", "CPU reference", blue)
    if gpu:
        line(a, "gpu_B_ms", "CUDA", teal, "s")
        line(b, "gpu_G_ms", "CUDA", teal, "s")
        c, d, e, f = axes[1:].flat
        panel(c, "CPU time divided by CUDA time", "Speedup [×]", True)
        line(c, "B_speedup", "B", blue)
        line(c, "G_speedup", "G", orange, "s")
        line(c, "joint_speedup", "B + G", teal, "D")
        line(c, "joint_speedup_with_copies", "B + G incl. copies", purple, "^", "--")
        panel(d, "Shared FFTs for B + G", "Time divided by joint time [×]")
        line(d, "separate_over_joint", "Four calls", blue)
        line(d, "split_over_joint", "Two calls, same symmetry", orange, "s")
        d.axhline(1, color=ink, linestyle=":", lw=1)
        if (out / "recheck.csv").exists():
            plot_rechecks(d, out / "recheck.csv", data, cpu, blue, orange)
            d.margins(y=.16)
        panel(e, "VRAM for B + G", "Memory [MiB]")
        line(e, "process_MiB", "Process snapshot", blue)
        line(e, "sampled_delta_MiB", "Device increase after context init", teal, "s")
        e.set_ylim(bottom=0)
        panel(f, "Joint call against CPU", "Max. error / reference peak", True)
        line(f, "B_error", "B", blue)
        line(f, "G_error", "G", orange, "s")
        f.axhline(gpu["tolerance"], color=ink, ls=":", lw=1, label="Limit")
        f.set_ylim(top=max(f.get_ylim()[1], 3*gpu["tolerance"]))
    for ax in axes.flat:
        ax.legend(ncol=2, loc="best")
    footer = f"Medians of {cpu['repeats']} CPU samples"
    if gpu:
        footer += f" and {gpu['repeats']} CUDA samples. Times exclude transfers unless indicated."
        if (out / "recheck.csv").exists():
            footer += "    •    Open circles show repeat trials in fresh processes."
    fig.text(.04, .022 if gpu else .04, footer, color="#506578")
    fig.savefig(out / "benchmark.png", dpi=165)
    fig.savefig(out / "benchmark.svg", metadata={"Date": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    cpu = json.loads((out / "cpu.json").read_text())
    path = out / "gpu.json"
    gpu = json.loads(path.read_text()) if path.exists() else None
    rows, details = summarize(cpu, gpu)
    write_csv(out / "summary.csv", rows)
    if details:
        write_csv(out / "modes.csv", details)
    plot(out, cpu, gpu, rows)
    print(f"Results: {out.resolve()}")
    if any(row["status"] == "FAIL" for row in rows):
        raise SystemExit("Numerical validation failed. See modes.csv.")


if __name__ == "__main__":
    main()
