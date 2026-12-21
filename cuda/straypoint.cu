#include "stray.h"

// One block sum per output component and group of source cells.
// Keep the full reduction in double precision for symmetry points.
extern "C" __global__ void
strayPoint(double* partial, float* mx, float* my, float* mz,
           int nx, int ny, int nz, double dx, double dy, double dz,
           double x, double y, double z, int axis) {
    __shared__ double sums[256];
    int i = blockIdx.y, t = threadIdx.x;
    double value = 0;
    for (long long idx = blockIdx.x*blockDim.x + t; idx < nx*ny*nz;
         idx += gridDim.x*blockDim.x) {
        double rx = x - (idx%nx - (nx-1)*0.5)*dx;
        double ry = y - (idx/nx%ny - (ny-1)*0.5)*dy;
        double rz = z - (idx/(nx*ny) - (nz-1)*0.5)*dz;
        double m[3] = {mx[idx], my[idx], mz[idx]};
        for (int j = 0; j < 3; j++) {
            if (m[j] != 0)
                value += m[j]*strayCell(rx, ry, rz, dx, dy, dz, i, j, axis);
        }
    }
    sums[t] = value;
    __syncthreads();
    for (int stride = blockDim.x/2; stride > 0; stride /= 2) {
        if (t < stride) sums[t] += sums[t+stride];
        __syncthreads();
    }
    if (t == 0) partial[i*gridDim.x + blockIdx.x] = sums[0];
}
