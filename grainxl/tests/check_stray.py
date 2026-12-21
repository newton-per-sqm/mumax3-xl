"""Check CUDA tensor components against independent CPU field samples."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import grainxl as gx


def gradient(m, cell, point, step):
    # Fourth-order centered stencil in physical coordinates, including z.
    def column(delta):
        return sum(
            weight * gx.point(m, cell, point + offset * delta)
            for offset, weight in [(-2, 1), (-1, -8), (1, 8), (2, -1)]
        ) / (12 * step)

    return np.stack([column(delta) for delta in np.eye(3) * step], axis=-1)


def compare(got, expected, tolerance):
    assert np.isfinite(got).all()
    scale = np.max(np.abs(expected))
    error = np.max(np.abs(got - expected))
    assert error <= tolerance * scale, (error, scale, tolerance)
    return error / scale


def check_plane(folder, name, gap, source):
    m, cell = gx.read_mfull(folder / (source + ".ovf"))
    _, nz, ny, nx = m.shape
    z = gap + np.sign(gap) * nz * cell[2] / 2

    def load(stem, unit):
        value, spacing = gx.read_vector(folder / (stem + ".ovf"), unit)
        assert spacing == cell and value.shape == (3, 1, ny, nx)
        return value[:, 0].transpose(1, 2, 0).astype(float)

    field = load(name + "_B", "T")
    grad = np.stack([load(name + "_dBd" + c, "T/m") for c in "xyz"], axis=-1)
    reference = np.empty_like(grad)
    for row, col in np.ndindex(ny, nx):
        p = [(col - (nx - 1) / 2) * cell[0], (row - (ny - 1) / 2) * cell[1], z]
        reference[row, col] = gradient(m, cell, p, abs(gap) * 0.001)
    b_error = compare(field, gx.plane(m, cell, gap).transpose(1, 2, 0), 3e-6)
    g_error = compare(grad, reference, 3e-6)
    print(f"{name}: max errors relative to peak B={b_error:.3g}, G={g_error:.3g}")
    if name == "below":
        separate = np.stack([load("d" + c, "T/m") for c in "xyz"], axis=-1)
        compare(separate, reference, 3e-6)
        compare(separate, separate.swapaxes(-1, -2), 3e-6)
        assert np.max(np.abs(np.trace(separate, axis1=-1, axis2=-2))) < 3e-6 * np.max(abs(separate))


def check_points(folder):
    m, cell = gx.read_mfull(folder / "Mfull.ovf")
    samples = np.loadtxt([s.strip("[]") for s in (folder / "points.txt").read_text().splitlines()])
    pts = np.array([[2, -3, -13], [20, 1, 0], [0, 0, 2000], [7, 7.5, 10]]) * 1e-9
    compare(samples[0], gx.point(m, cell, pts[0]), 1e-10)
    for idx, p in enumerate(pts):
        compare(
            samples[1 + idx :: len(pts)].T, gradient(m, cell, p, np.linalg.norm(p) * 0.0005), 1e-7
        )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    check_plane(root, "below", -7e-9, "Mfull")
    check_plane(root, "above", 1e-9, "Mfull")
    check_plane(root, "updated", 1e-9, "Mnew")
    check_plane(root, "far", -2e-6, "Msingle")
    check_points(root)
