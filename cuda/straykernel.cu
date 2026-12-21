#include "stray.h"

// Embed the signed lags of a linear convolution into a 2Nx by 2Ny array.
extern "C" __global__ void
strayKernel(float* dst, int nx, int ny, double dx, double dy, double dz,
            double z, int i, int j, int k) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= 2*nx || y >= 2*ny) return;
    int idx = y*2*nx + x;
    if (x == nx || y == ny) {
        dst[idx] = 0;
        return;
    }
    if (x > nx) x -= 2*nx;
    if (y > ny) y -= 2*ny;
    // cuFFT's inverse is unnormalized.
    dst[idx] = strayCell(x*dx, y*dy, z, dx, dy, dz, i, j, k)/(4.0*nx*ny);
}
