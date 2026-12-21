// Extract and pad one layer of M_full, which already includes Msat and fill.
extern "C" __global__ void
strayPad(float* dst, float* src, int nx, int ny, int layer) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= 2*nx || y >= 2*ny) return;
    dst[y*2*nx+x] = x < nx && y < ny ? src[(layer*ny+y)*nx+x] : 0;
}
