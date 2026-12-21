"""Optional cross-check of a built GrainXL executable against OOMMF Boxsi."""

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

NX, NY, NZ = 24, 16, 2
CELL = (3e-9, 3e-9, 2.5e-9)
VOLUME = NX * NY * NZ * np.prod(CELL)
MU0 = 4e-7 * np.pi
MS, A, SCALE = 1.44e6, 30e-12, 0.65
CASES = {"uniaxial": 16, "cubic": 300}


def materials(case):
    rng = np.random.default_rng(10073)
    for i in range(1, CASES[case] + 1):
        k = (650000 if case == "uniaxial" else 48000) * (1 + (i % 5 - 2) / 20)
        u, v = rng.normal(size=(2, 3))
        yield i, k, u, v


def vector(v, sep=" "):
    return sep.join(map(str, v))


def mx3(case, field, accuracy):
    generator = "MakeGrainsXL" if case == "uniaxial" else "Make3DGrainsXL"
    lines = [f"""SetGridSize({NX},{NY},{NZ})
SetCellSize({vector(CELL, ',')})
Msat = {MS}
Aex = {A}
B_ext = vector({field},0,0)
DemagAccuracy = {accuracy}
OutputFormat = OVF2_BINARY
ext_{generator}({CASES[case]},73)
SaveAs(ext_GrainID(),"ids")
for iz:=0; iz<{NZ}; iz++ {{
  for iy:=0; iy<{NY}; iy++ {{
    for ix:=0; ix<{NX}; ix++ {{
      m.SetCell(ix,iy,iz,vector(1,0.5*sin(0.43*ix+0.35*iz),0.4*cos(0.51*iy-0.7*iz)))
    }}
  }}
}}
SaveAs(m,"start")"""]
    for i, k, u, v in materials(case):
        first = f"vector({vector(u, ',')})"
        if case == "uniaxial":
            lines.append(f"ext_SetGrainU({i},{k},{first})")
        else:
            lines.append(f"ext_SetGrainC({i},{k},{first},vector({vector(v, ',')}))")
    lines.append(f"""SaveAs(B_custom,"ani")
Fprintln("energy.txt",E_custom)
ext_GrainExchange({SCALE})
SaveAs(B_custom,"custom")
SaveAs(B_exch,"exchange")
SaveAs(B_demag,"demag")
Fprintln("energy.txt",E_exch,E_custom,E_total)
MinimizeWallClockTime = 30
MinimizerStop = 1e-6
ExpectB("minimum",Minimize(),true)
SaveAs(m,"end")
SaveAs(B_eff,"effective")
Fprintln("energy.txt",E_total)
""")
    return "\n".join(lines)


def mif(case, ids, field):
    # Only labels and initial spins come from MuMax. Build the material
    # tables independently, including an orthonormal cubic frame.
    regions, pairs, ks, axes, second = [], [], [], [], []
    for i, k, u, v in materials(case):
        name = f"g{i}"
        regions.append(name)
        pairs.append(f"{name} {name} {A}")
        ks.append(f"{name} {k}")
        u /= np.linalg.norm(u)
        w = np.cross(np.cross(u, v), u)
        axes.append(f"{name} {{{vector(u)}}}")
        second.append(f"{name} {{{vector(w/np.linalg.norm(w))}}}")
    anis = "UniaxialAnisotropy" if case == "uniaxial" else "CubicAnisotropy"
    directions = "axis :u" if case == "uniaxial" else "axis1 :u\n axis2 :v"
    return f"""# MIF 2.1
set ids {{{vector(ids)}}}
proc grain {{x y z}} {{
    global ids
    return [lindex $ids [expr {{int($x*{NX})+{NX}*(int($y*{NY})+{NY}*int($z*{NZ}))}}]]
}}
Specify Oxs_ScriptAtlas:atlas {{
 xrange {{0 {NX*CELL[0]}}}
 yrange {{0 {NY*CELL[1]}}}
 zrange {{0 {NZ*CELL[2]}}}
 regions {{{' '.join(regions)}}}
 script_args relpt
 script grain
}}
Specify Oxs_RectangularMesh:mesh {{
 cellsize {{{vector(CELL)}}}
 atlas :atlas
}}
Specify Oxs_AtlasScalarField:k {{
 atlas :atlas
 values {{{' '.join(ks)}}}
}}
Specify Oxs_AtlasVectorField:u {{
 atlas :atlas
 values {{{' '.join(axes)}}}
}}
Specify Oxs_AtlasVectorField:v {{
 atlas :atlas
 values {{{' '.join(second)}}}
}}
Specify Oxs_{anis} {{
 K1 :k
 {directions}
}}
Specify Oxs_Exchange6Ngbr {{
 atlas :atlas
 default_A {A*SCALE}
 A {{{' '.join(pairs)}}}
}}
Specify Oxs_Demag {{}}
Specify Oxs_FixedZeeman {{
 field {{{field/MU0} 0 0}}
}}
Specify Oxs_CGEvolve {{}}
Specify Oxs_MinDriver {{
 evolver Oxs_CGEvolve
 mesh :mesh
 Ms {MS}
 m0 {{ Oxs_FileVectorField {{
  atlas :atlas
  file gx.out/start.ovf
  norm 1
 }} }}
 stopping_mxHxm 0.1
 stage_iteration_limit 5000
 checkpoint_interval -1
}}
Destination archive mmArchive
Schedule Oxs_{anis}::Field archive Step 10000
Schedule Oxs_Exchange6Ngbr::Field archive Step 10000
Schedule Oxs_Demag::Field archive Step 10000
Schedule Oxs_MinDriver::Spin archive Step 10000
Schedule Oxs_MinDriver::Spin archive Stage 1
Schedule DataTable archive Step 10000
Schedule DataTable archive Stage 1
"""


def ovf(path, components=3):
    with path.open("rb") as f:
        header = {}
        for line in f:
            key, _, value = line.decode().lstrip("# ").partition(":")
            header[key.lower()] = value.strip()
            if value.strip().startswith("Data Binary"):
                break
        if (
            [int(header[c + "nodes"]) for c in "xyz"] != [NX, NY, NZ]
            or int(header["valuedim"]) != components
            or not np.allclose(
                [float(header[c + "stepsize"]) for c in "xyz"], CELL, rtol=1e-8, atol=0
            )
        ):
            raise ValueError(f"Unexpected mesh in {path}")
        width = int(header["begin"].split()[-1])
        data = np.fromfile(f, dtype=f"<f{width}", count=1 + NX * NY * NZ * components)
        if data[0] != {4: 1234567, 8: 123456789012345}[width]:
            raise ValueError(f"Bad OVF check value in {path}")
        return data[1:].astype(float).reshape(NX * NY * NZ, components)


def run(directory, command, log):
    with (directory / log).open("w") as out:
        subprocess.run(
            command, cwd=directory, stdout=out, stderr=subprocess.STDOUT, timeout=90, check=True
        )


def check_centers(case, ids):
    """Reconstruct the seed order, then search all centers without the k-d tree."""
    import grainxl

    dim = 2 if case == "uniaxial" else 3
    shape = (NZ, NY, NX)
    count = NX * NY * (1 if dim == 2 else NZ)
    full = grainxl.grains(np.ones(shape), CELL, count, 73, dim=dim)
    # Integer distances in units of 0.5 nm keep ties exact on this mesh.
    steps = np.rint(np.array(CELL) / 0.5e-9).astype(int)
    xyz = (np.indices(shape)[::-1].reshape(3, -1).T * steps)[:, :dim]
    centers = xyz[np.unique(full, return_index=True)[1][: CASES[case]]]
    distances = ((xyz[:, None] - centers) ** 2).sum(axis=2)
    nearest = distances.min(axis=1)
    assigned = distances[np.arange(len(ids)), ids.astype(int) - 1]
    np.testing.assert_array_equal(assigned, nearest)
    ties = np.count_nonzero((distances == nearest[:, None]).sum(axis=1) > 1)
    print(f"Nearest center: {len(ids)} cells, {ties} ties  PASS")


def simulate(case, folder, exe, oommf, field, accuracy, verify_centers):
    folder.mkdir()
    (folder / "gx.mx3").write_text(mx3(case, field, accuracy))
    run(folder, [exe, "-http=", "gx.mx3"], "gx.log")
    ids = ovf(folder / "gx.out/ids.ovf", 1).ravel()
    if not np.array_equal(np.unique(ids), np.arange(1, CASES[case] + 1)):
        raise ValueError("Grain ID range or coverage")
    if np.array_equal(*ids.reshape(NZ, -1)) != (case == "uniaxial"):
        raise ValueError("Unexpected through-thickness grain structure")
    if verify_centers:
        check_centers(case, ids)
    (folder / "ref.mif").write_text(mif(case, ids.astype(int), field))
    run(
        folder,
        [
            "tclsh",
            oommf,
            "boxsi",
            "-threads",
            "2",
            "-tk",
            "0",
            "-exitondone",
            "1",
            "-kill",
            "all",
            "-nologfile",
            "ref.mif",
        ],
        "ref.log",
    )


def compare(case, folder):
    def gx(name):
        return ovf(folder / "gx.out" / (name + ".ovf"))

    def field(name):
        (path,) = folder.glob(f"ref-*{name}*Field*.ohf")
        return MU0 * ovf(path)

    def peak(v):
        return np.linalg.norm(v, axis=1).max()

    start, end = sorted(folder.glob("ref-*Spin*.omf"))
    table = (folder / "ref.odt").read_text().splitlines()
    (cols,) = [line.split(":", 1)[1] for line in table if line.startswith("# Columns:")]
    keys = [k.strip("{}") for k in re.findall(r"{[^}]+}|\S+", cols)]
    initial, final = [
        dict(zip(keys, map(float, line.split()), strict=True))
        for line in table
        if line.strip() and not line.startswith("#")
    ]
    ea, ex, custom, et, ef = np.loadtxt((folder / "gx.out/energy.txt").read_text().split())
    # OOMMF uses K(1-(u.m)^2) for positive Ku, MuMax uses -K(u.m)^2.
    ids = ovf(folder / "gx.out/ids.ovf", 1).astype(int).ravel()
    offset = 0
    if case == "uniaxial":
        values = np.array([0] + [k for _, k, _, _ in materials(case)])
        offset = values[ids].mean() * VOLUME
    ani = gx("ani")
    unscaled = gx("exchange")
    exchange = unscaled + gx("custom") - ani
    ref_exchange = field("Exchange6Ngbr")
    print(f"Without boundary correction: {peak(unscaled-ref_exchange):.6g} T peak difference")
    m = gx("end")
    delta = m - ovf(end)
    anis = "UniaxialAnisotropy" if case == "uniaxial" else "CubicAnisotropy"
    total = "Oxs_CGEvolve::Total energy"
    checks = [
        ("start m", peak(gx("start") - ovf(start)), 2e-7),
        ("anisotropy T", peak(ani - field(anis)), 2e-6),
        ("exchange T", peak(exchange - ref_exchange), 1e-5),
        ("anisotropy J/m3", abs(ea + offset - initial[f"Oxs_{anis}::Energy"]) / VOLUME, 1),
        ("exchange J/m3", abs(ex + custom - ea - initial["Oxs_Exchange6Ngbr::Energy"]) / VOLUME, 2),
        ("demag T", peak(gx("demag") - field("Demag")), 2e-3),
        ("start total J/m3", abs(et + offset - initial[total]) / VOLUME, 1000),
        ("end total J/m3", abs(ef + offset - final[total]) / VOLUME, 1000),
        ("end m RMS", np.sqrt(np.mean(np.sum(delta**2, axis=1))), 5e-4),
        ("end m peak", peak(delta), 2e-3),
        ("GX residual T", peak(np.cross(m, gx("effective"))), 5e-5),
        ("OOMMF residual A/m", final["Oxs_CGEvolve::Max mxHxm"], 0.1),
    ]
    for name, value, limit in checks:
        status = "PASS" if 0 <= value <= limit else "FAIL"
        print(f"{case:10} {name:20} {value:11.5g} <= {limit:g}  {status}")
    return all(0 <= v <= limit for _, v, limit in checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oommf", type=Path, help="Path to oommf.tcl")
    parser.add_argument(
        "--check-centers",
        action="store_true",
        help="Also test nearest centers (requires make -C grainxl cpu)",
    )
    parser.add_argument(
        "--exe", type=Path, default=Path(__file__).resolve().parents[1] / "mumax3-xl"
    )
    parser.add_argument(
        "--accuracy", type=int, nargs="+", default=[12], help="MuMax DemagAccuracy values"
    )
    args = parser.parse_args()
    if args.check_centers:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    root = Path(tempfile.mkdtemp(prefix="gx-check-"))
    print(f"Inputs and logs in {root}", flush=True)
    passed = True
    for accuracy in args.accuracy:
        for field in (1.5, 0.1):
            for case in CASES:
                directory = root / f"{case}-{field}T-a{accuracy}"
                print(directory.name, flush=True)
                simulate(
                    case,
                    directory,
                    args.exe.resolve(),
                    args.oommf.resolve(),
                    field,
                    accuracy,
                    args.check_centers,
                )
                passed &= compare(case, directory)
    raise SystemExit(0 if passed else 1)
