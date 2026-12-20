package cuda

// Default profile. grainxl/region-build.sh generates matching Go and CUDA
// definitions for the wider profiles in an isolated build directory.
const RegionBits = 8

type RegionID = uint8
