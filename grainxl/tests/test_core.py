import tempfile
import unittest
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import grainxl as gx


class Tests(unittest.TestCase):
    def test_many(self):
        fill = np.ones((3, 256, 512), np.float32)
        fill[:, 0] = 0
        fill[1, 10] = 0
        a = gx.grains(fill, (1, 2, 1), 70000, 899)
        assert_array_equal(np.unique(a), np.arange(70001))
        assert_array_equal(a[0], a[2])
        assert_array_equal(a == 0, fill == 0)
        assert_array_equal(a, gx.grains(fill, (1, 2, 1), 70000, 899))

    def test_3d(self):
        fill = np.ones((8, 24, 16))
        fill[:, :2] = 0
        a = gx.grains(fill, (2, 1, 3), 1024, dim=3)
        assert_array_equal(np.unique(a), np.arange(1025))
        self.assertFalse(np.array_equal(a[1], a[2]))
        with self.assertRaises(ValueError):
            gx.grains(fill, (2, 1, 3), 1024, dim=2)

    def test_metric(self):
        # Recover seeds by extending a partial Fisher-Yates draw to all sites.
        fill = np.ones((4, 9, 17))
        cell = (3, 1, 4)
        ids = gx.grains(fill, cell, 41, dim=3)
        full = gx.grains(fill, cell, fill.size, dim=3)
        xyz = np.indices(fill.shape)[::-1].reshape(3, -1).T * cell
        seeds = xyz[np.argsort(full.ravel())[:41]]
        brute = ((xyz[:, None]-seeds)**2).sum(axis=2).argmin(axis=1)+1
        assert_array_equal(ids.ravel(), brute)

    def test_fft(self):
        rng = np.random.default_rng(42)
        cell = np.array([2., 3., 1.7])*1e-9
        for nx, ny, nz in [(7, 5, 3), (1, 4, 1), (6, 1, 1), (1, 1, 1)]:
            m = rng.normal(size=(3, nz, ny, nx))*8e5
            for gap in (1e-10, -5e-9):
                b = gx.plane(m, cell, gap)
                for j, i in np.ndindex(ny, nx):
                    xyz = [(i-(nx-1)/2)*cell[0], (j-(ny-1)/2)*cell[1],
                           gap+np.sign(gap)*nz*cell[2]/2]
                    assert_allclose(b[:, j, i], gx.point(m, cell, xyz),
                                    rtol=2e-6, atol=1e-10)

    def test_independent_quadrature(self):
        # Gauss-Legendre integration of the dipole volume density.
        t, w = np.polynomial.legendre.leggauss(22)
        cell = np.array([5., 7., 4.])*1e-9
        sites = np.stack(np.meshgrid(t, t, t), axis=-1)*cell/2
        weight = np.prod(np.meshgrid(w, w, w), axis=0)*np.prod(cell)/8
        for xyz in ([3.5, 2., 7.], [-8., 1., -2.], [2.5, 3.5, -9.], [0., 0., 7.]):
            p = np.array(xyz)*1e-9
            r = p-sites
            d = np.linalg.norm(r, axis=-1)
            for vec in np.eye(3)*8e5:
                dip = 3*r*((r@vec)/d**5)[...,None]-vec/d[...,None]**3
                ref = 1e-7*(dip*weight[..., None]).sum(axis=(0, 1, 2))
                actual = gx.point(vec[:,None,None,None], cell, p)
                assert_allclose(actual, ref, rtol=1e-9, atol=1e-13)

    def test_far_field(self):
        m = np.array([3e5, -4e5, 6e5])
        cell = (2e-9, 3e-9, 1e-9)
        p = np.array([1e-3, 5e-4, -7e-4])
        d = np.linalg.norm(p)
        ref = 1e-7*np.prod(cell)*(3*p*(m@p)/d**5 - m/d**3)
        assert_allclose(gx.point(m[:,None,None,None],cell,p),ref,rtol=1e-10)

    def test_uniform_prism(self):
        m = np.ones((3, 3, 5, 7))*np.array([6e5, -2e5, 1e5])[:,None,None,None]
        c = np.array([2., 3., 1.7])*1e-9
        p = [1e-9, 2e-9, 9e-9]
        assert_allclose(gx.point(m, c, p), gx.point(m[:, :1, :1, :1], c*[7,5,3], p),
                        rtol=1e-11, atol=1e-14)
        with self.assertRaises(ValueError):
            gx.point(m, c, [0.,0.,0.])
        with self.assertRaises(ValueError):
            gx.plane(m, c, 0.)

    def test_ovf(self):
        header = """# OOMMF OVF 2.0
# Segment count: 1
# Begin: Segment
# Begin: Header
# meshtype: rectangular
# meshunit: m
# valuedim: 3
# valueunits: A/m A/m A/m
# xnodes: 2
# ynodes: 1
# znodes: 1
# xstepsize: 1e-9
# ystepsize: 2e-9
# zstepsize: 3e-9
# End: Header
# Begin: Data """
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"m.ovf"
            for body in (b"Text\n1 2 3\n4 5 6\n", b"Binary 4\n"+np.array(
                    [1234567., 1, 2, 3, 4, 5, 6], dtype="<f4").tobytes()):
                path.write_bytes(header.encode()+body+b"# End: Data\n")
                m, c = gx.read_mfull(path)
                assert_array_equal(m[:,0,0], [[1,4],[2,5],[3,6]])
                self.assertEqual(c, (1e-9,2e-9,3e-9))
                path.write_bytes(header.replace("A/m","1").encode()+body)
                with self.assertRaises(ValueError):
                    gx.read_mfull(path)
