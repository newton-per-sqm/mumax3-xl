// The external observation plane breaks z inversion symmetry, so both
// real and imaginary parts of the kernel spectrum are needed.
extern "C" __global__ void
strayMul(float* dst, float* kernel, float* src, int count) {
    int idx = (blockIdx.y*gridDim.x + blockIdx.x)*blockDim.x + threadIdx.x;
    if (idx >= count) return;
    int p = 2*idx;
    float re = kernel[p], im = kernel[p+1];
    dst[p]   += re*src[p] - im*src[p+1];
    dst[p+1] += re*src[p+1] + im*src[p];
}
