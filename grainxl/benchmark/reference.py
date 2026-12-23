"""Double precision CPU tensor reference for exterior, cell-centred xy planes."""

from itertools import combinations_with_replacement, permutations

import numpy as np
from scipy.fft import irfft2, rfft2


def kernels(nx, ny, cell, z):
    """Third derivatives of the cuboid potential on the positive lag quadrant.

    For uuv, differentiate the uv primitive asinh(w / hypot(u,v)) in u.
    The xyz primitive is 1/r. Sum over z faces, then difference adjacent
    corners in x and y. Half-cell offsets avoid singularities on this grid.
    """
    dx, dy, dz = cell
    x = (np.arange(nx + 1) - 0.5) * dx
    y = (np.arange(ny + 1)[:, None] - 0.5) * dy
    ends = [(x, y, z + s * dz / 2) for s in (-1, 1)]
    inv_r = [1 / np.sqrt(x*x + y*y + h*h) for _, _, h in ends]

    def corners(a, b):
        return 1e-7 * np.diff(np.diff(b - a, axis=0), axis=1)

    yield (0, 1, 2), corners(*inv_r)
    for i, j, k in permutations(range(3)):
        # Add s*u/(u²+v²) to -u*w/(r*(u²+v²)). This term cancels between
        # the two w faces. Rationalize before differencing so a large |w|
        # cannot hide a tiny change in w/r. The quadrant has x,y >= -d/2.
        s = -1 if k == 2 and z < 0 else 1

        def primitive(p, inv):
            return s * p[i] * inv * inv / (1 + s * p[k] * inv)

        yield (i, i, j), corners(*(primitive(p, r) for p, r in zip(ends, inv_r)))


def gradient(m, cell, gap):
    """Return G[field, axis, y, x] in T/m. Independently accumulate all diagonals."""
    _, nz, ny, nx = m.shape
    shape = 2 * ny, 2 * nx
    pairs = list(combinations_with_replacement(range(3), 2))
    sums = np.zeros((len(pairs), 2 * ny, nx + 1), dtype=np.complex128)
    kernel = np.zeros(shape)
    for layer in range(nz):
        z = gap + (nz - layer - 0.5 if gap > 0 else -layer - 0.5) * cell[2]
        src = rfft2(m[:, layer].astype(float), s=shape, workers=1)
        for indices, quadrant in kernels(nx, ny, cell, z):
            # Parity of each derivative sets the sign of the mirrored lag.
            kernel[:ny, :nx] = quadrant
            kernel[:ny, nx+1:] = (-1)**indices.count(0) * quadrant[:, :0:-1]
            kernel[ny+1:] = (-1)**indices.count(1) * kernel[ny-1:0:-1]
            spectrum = rfft2(kernel, workers=1)
            for i, j, k in sorted(set(permutations(indices))):
                if i <= j:
                    sums[pairs.index((i, j))] += spectrum * src[k]
            # In vacuum vvv = -uuv - wwv. Accumulate the two terms
            # directly, without deriving Gzz from the computed Gxx and Gyy.
            if indices[0] == indices[1]:
                v = indices[2]
                sums[pairs.index((v, v))] -= spectrum * src[v]

    out = np.empty((3, 3, ny, nx))
    for (i, j), values in zip(pairs, sums):
        out[i, j] = out[j, i] = irfft2(values, s=shape, workers=1)[:ny, :nx]
    return out
