"""CPU utilities for MuMax3 GrainXL. Build libgrainxl.so first (make cpu)."""
import argparse
import ctypes as ct
from pathlib import Path
import numpy as np

lib = ct.CDLL(str(Path(__file__).resolve().with_name("libgrainxl.so")))
F = np.ctypeslib.ndpointer(np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))
D = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
U = np.ctypeslib.ndpointer(np.uint32, flags=("C_CONTIGUOUS", "ALIGNED"))
mesh = [ct.c_int]*3 + [ct.c_double]*3
lib.gx_grains.argtypes = mesh + [F, ct.c_int, ct.c_int, ct.c_uint64, U]
lib.gx_plane.argtypes = mesh + [F]*3 + [ct.c_double] + [F]*3
lib.gx_point.argtypes = mesh + [F]*3 + [ct.c_double]*3 + [D]


def check(status):
    if status:
        raise ValueError({1: "Invalid mesh, data or observer position",
                          2: "Too few active cells/columns",
                          3: "Core allocation failed"}[status])


def grid(shape, cell):
    if len(shape) != 3 or len(cell) != 3 or min(shape) < 1 or max(shape) > 2**31-1:
        raise ValueError("Expected 3D grid and (dx,dy,dz)")
    return (*shape[::-1], *cell)


def grains(fill, cell, count, seed=1, dim=2):
    """fill and returned IDs have shape (nz,ny,nx). ID 0 means vacuum."""
    fill = np.require(fill, dtype=np.float32, requirements=["C", "A"])
    out = np.empty(fill.shape, dtype=np.uint32)
    if not 1 <= count <= 2**24 or dim not in (2, 3):
        raise ValueError("Invalid number of grains or dimension")
    check(lib.gx_grains(*grid(fill.shape, cell), fill, dim, count, seed, out))
    return out


def source(m, cell):
    m = np.require(m, dtype=np.float32, requirements=["C", "A"])
    if m.ndim != 4 or m.shape[0] != 3:
        raise ValueError("M must have shape (3,nz,ny,nx) in A/m")
    return (*grid(m.shape[1:], cell), *m)


def plane(m, cell, gap):
    """Signed distance from top (+) or bottom (-) mesh face, in m."""
    args = source(m, cell)
    out = np.empty((3, args[1], args[0]), np.float32)
    check(lib.gx_plane(*args, gap, *out))
    return out


def point(m, cell, xyz):
    """External point relative to mesh center. Returns B in tesla."""
    if len(xyz) != 3:
        raise ValueError("Expected three coordinates")
    out = np.empty(3)
    check(lib.gx_point(*source(m, cell), *xyz, out))
    return out


def read_mfull(path):
    """Single-segment MuMax3 OVF2 (text or binary 4), physical magnetization."""
    return read_vector(path, "A/m")


def read_vector(path, unit):
    """Read an OVF2 vector with the specified unit, returning (3,z,y,x) and cell."""
    with open(path, "rb") as f:
        if f.readline().strip() != b"# OOMMF OVF 2.0":
            raise ValueError("Expected OVF2")
        fields = {}
        for raw in f:
            k, _, v = raw.decode().lstrip("# ").partition(":")
            fields[k.strip().lower()] = v.strip()
            if k.strip().lower() == "begin" and v.strip().lower().startswith("data "):
                break
        if (fields.get("segment count") != "1" or fields.get("valuedim") != "3"
                or fields.get("meshunit") != "m" or fields.get("meshtype") != "rectangular"
                or fields.get("valueunits", "").split() != [unit]*3):
            raise ValueError(f"Expected a standard MuMax3 OVF2 vector in {unit}")
        nx, ny, nz = (int(fields[c+"nodes"]) for c in "xyz")
        cell = tuple(float(fields[c+"stepsize"]) for c in "xyz")
        n = 3*nx*ny*nz
        if min(nx, ny, nz) < 1 or n > 3*(2**31-1):
            raise ValueError("Invalid OVF dimensions")
        if fields["begin"].lower() == "data binary 4":
            if f.read(4) != np.array([1234567.], dtype="<f4").tobytes():
                raise ValueError("Bad OVF control number")
            values = np.frombuffer(f.read(n*4), dtype="<f4")
        elif fields["begin"].lower() == "data text":
            values = np.loadtxt(f, dtype=np.float32, comments="#").ravel()
        else:
            raise ValueError("Unsupported OVF encoding")
        if values.size != n:
            raise ValueError("Truncated or malformed OVF")
        return values.reshape(nz, ny, nx, 3).transpose(3, 0, 1, 2).copy(), cell


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ovf")
    parser.add_argument("csv")
    obs = parser.add_mutually_exclusive_group(required=True)
    obs.add_argument("--gap-nm", type=float)
    obs.add_argument("--point-nm", nargs=3, type=float, metavar=("X","Y","Z"))
    args = parser.parse_args()
    m, cell = read_mfull(args.ovf)
    if args.point_nm is not None:
        xyz = np.array(args.point_nm)*1e-9
        rows = np.array([[*xyz, *point(m, cell, xyz)]])
    else:
        gap = args.gap_nm*1e-9
        b = plane(m, cell, gap)
        _, nz, ny, nx = m.shape
        y, x = np.indices((ny, nx))
        z = gap + np.sign(gap)*nz*cell[2]/2
        rows = np.stack([(x-(nx-1)/2)*cell[0], (y-(ny-1)/2)*cell[1],
                         np.full_like(x, z, dtype=float), *b], axis=-1).reshape(-1, 6)
    with open(args.csv, "x") as f:
        np.savetxt(f, rows, delimiter=",", header="x_m,y_m,z_m,Bx_T,By_T,Bz_T", comments="")


if __name__ == "__main__":
    main()
