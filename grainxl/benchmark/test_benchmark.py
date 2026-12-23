"""Small CPU-only regressions. Build the CPU library first."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import cpu
from gpu import load_planes, validate
from reference import gradient


class BenchmarkTests(unittest.TestCase):
    def test_baseline(self):
        report = (cpu.ROOT / "grainxl/VALIDATION_RTX4070.md").read_text()
        for mesh, seconds in cpu.HISTORICAL_S.items():
            self.assertIn(" × ".join(map(str, mesh)), report)
            self.assertIn(str(seconds), report.split("CPU FFT plane calculation took")[1].split(" s ")[0])

    def test_analytical_tensor(self):
        # Also test the upper surface and both sides of the far-field switch.
        cell = np.array([2e-9, 3e-9, 4e-9])
        m = cpu.magnetization(cpu.SMALL)
        np.testing.assert_array_equal(m, cpu.magnetization(cpu.SMALL))
        for gap in (1e-9, -7e-9, 2e-6):
            with self.subTest(gap=gap):
                g = gradient(m, cell, gap)
                p = np.array([2*cell[0], -cell[1], gap + np.sign(gap)*1.5*cell[2]])
                h = abs(gap)*0.001
                direct = np.empty((3, 3))
                for j, delta in enumerate(h*np.eye(3)):
                    direct[:, j] = sum(
                        c * cpu.gx.point(m, cell, p + i*delta)
                        for i, c in [(-2, 1), (-1, -8), (1, 8), (2, -1)]
                    ) / (12*h)
                error = np.max(abs(g[:, :, 1, 5] - direct)) / np.max(abs(direct))
                self.assertLess(error, 1e-7)

    def test_plane_layout_and_errors(self):
        values = np.arange(4*3*5*7, dtype="<f4").reshape(4, 3, 5, 7)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "planes.f32"
            values.tofile(path)
            planes = load_planes(path, cpu.SMALL, "joint")
        np.testing.assert_array_equal(planes["B"], values[0])
        np.testing.assert_array_equal(planes["G"][1, 2], values[3, 1])
        # A nonphysical tensor must fail even against a matching reference.
        self.assertFalse(validate(planes, planes)["passed"])
        self.assertFalse(validate({"B": -values[0]}, planes)["passed"])
        values[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate({"B": values[0]}, planes)


if __name__ == "__main__":
    unittest.main()
