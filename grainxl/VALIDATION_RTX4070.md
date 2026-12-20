# RTX 4070 validation — 2026-12-20

## Scope and environment

Validated source commit: `17ea26e5d6f4ff764ce3f063692b2b2834988969`.
Original fork base: `c7fd1c75bb2b93d12f6298d574b2fad69ede2848`.
Upstream reference: `mumax/3@6d9d4a07bee7ca8501697b28af8a8e9e6014478f`.

- Manjaro 27.0, Linux 6.18.55-1-MANJARO, Ryzen 7 7800X3D, 93 GiB RAM.
- GeForce RTX 4070, compute capability 8.9, 12,282 MiB VRAM.
- NVIDIA driver 615.71.09, CUDA Toolkit 13.4.3 (nvcc 13.4.92), GCC/G++ 15.3, C++17, Go 1.27.4, Python 3.14.10, NumPy 2.5.4.
- All binaries linked to the real NVIDIA CUDA driver. The upstream source was built with an external compatibility header that supplies the optional NULL context parameter for CUDA 13.

## Defects reproduced and corrected

| Defect | Correction and regression coverage |
|---|---|
| CUDA 13 changed the signature of `cuCtxCreate`. | Use a version-dependent C helper with a NULL context parameter for CUDA 13 and the original signature for older versions. The context test verifies the current context and device while holding the OS thread. |
| Parallel builds could delete another kernel's PTX file. | Limit cleanup to the kernel basename followed by an underscore and a compute capability. `tests/check_ptx.sh` reproduces the conflicting build order and verifies both files survive. |
| Invalid material IDs could trigger a Go slice-index panic in parameter access. | Validate region bounds before the table access. Regression tests cover scalar, time-dependent and read operations while preserving the existing uniform-set sentinel. |
| `Relax()` could report convergence after the wall-clock timeout or before the requested torque threshold was reached. | Check the time limit in the relaxation loops and require the requested convergence criterion. The integration regression expects false with a deliberately short time limit. This also fixes behavior inherited from upstream. |

Temporary source copies required `GOFLAGS=-buildvcs=false` with the installed Go toolchain.

## Validation results

All three profiles (8, 10 and 12 bits) compiled and passed their integration checks, including the CUDA self-test, eight Python unit tests, Go/cgo tests, and 28 MX3 assertions per profile. The final GPU regression suite recorded 334 passing status checks and 790 passing numerical comparisons. Historical failures were reproduced before correction. Twelve Compute Sanitizer memcheck runs exited successfully with zero reported errors. No NVIDIA Xid, GPU reset or reported memory error was observed.

| Test | Result |
|---|---|
| Material regions | PASS. Tested boundary IDs through 4095 where supported, region assignment, scalar/vector parameters, masking, exchange, DMI, window shifting, OVF round trip and invalid IDs. High IDs produced identical fields to equivalent compact IDs. |
| GrainXL | PASS. Exact grain counts of 256, 1024, 4096, 16384, 65536 and 100000 in 2D and 3D. All 60 combinations with exchange scales 0, 0.25, 0.5, 0.85 and 1 passed independent energy and field comparisons. Conventional regions were compared for 16 and 256 grains. Maximum independent field discrepancy was 0.75 µT. Local numerical energy derivatives agreed with tangential GPU fields within 0.80 µT across the 60 cases. |
| Upstream | PASS. Two deterministic cases on 32 × 16 × 1 and 32 × 16 × 2 meshes with 2 nm cells. At initialization, after 20 and 40 steps and after relaxation, exported magnetization and effective-field arrays matched exactly. Maximum absolute energy difference was 3.20e-26 J and maximum relative error was 1.11e-7 across the successful comparisons. The relaxation comparison used MaxErr = 1e-8 and a 100 µT torque threshold. |
| Stray field | PASS. 216 cases with three cuboid aspect ratios, four magnetization directions, and nine distances from 1 to 1000 nm on either side. Maximum vector error against independent surface-charge integration was 3.17e-13 T for direct summation, 1.39e-8 T for FFT and 5.57e-11 T for Magpylib 6.3.0. The normalized divergence and curl residuals for point fields were below 6.1e-8. These calculations used the CPU stray-field core. |
| Co model | 20 GrainXL minimizations and three fixed-grain-geometry control runs converged. The study generated 46 field and gradient maps at 50 and 100 nm. The model was an isolated 1000 × 300 × 100 nm cuboid with Ms = 1.4 MA/m, A = 30 pJ/m, Ku = 450 kJ/m³, 0.5 T applied along x, grain diameters of 5–50 nm and cell sizes of 2.5, 2 and 1.667 nm. For fixed 20 nm grain geometry, the finest two meshes differed in local ESR frequency by up to 16.93 MHz at 50 nm. Physical device validation remains open. |

## GPU benchmark

Heun solver, 1 fs fixed step, demagnetization enabled, homogeneous material, GrainXL terms disabled. Median of three timed blocks following three warm-up steps. VRAM is the sampled increase in device usage relative to the process start.

| Mesh | Upstream (ms/step) | XL 8-bit | XL 10-bit | XL 12-bit | XL 12-bit VRAM increase (MiB) |
|---|---:|---:|---:|---:|---:|
| 128 × 128 × 8 | 0.487 | 0.488 | 0.488 | 0.494 | 246 |
| 256 × 256 × 16 | 5.916 | 5.915 | 5.919 | 5.924 | 480 |
| 512 × 512 × 16 | 31.447 | 31.444 | 31.487 | 31.496 | 1242 |
| 1024 × 1024 × 16 | 140.412 | 140.406 | 140.629 | 140.613 | 4314 |

All 16 GPU benchmark combinations passed. At the largest mesh, upstream and 8/10/12-bit XL used an additional 4264/4264/4284/4314 MiB respectively. Minimum free VRAM was 5867 MiB. The largest mesh achieved 119.30–119.50 million cell updates per second. These are desktop-GPU measurements with sampled memory peaks. Active GrainXL terms can increase the runtime and memory requirements.

The CPU FFT plane calculation took 0.204, 1.738, 5.947 and 27.686 s (median of three repetitions) on the four ascending meshes.

## Reproducing the integration checks

From the repository root, using the local CUDA 13.4 installation and GCC 15 toolchain used for this validation:

```bash
export CUDA_CC=89 CUDA_HOME=/opt/cuda NVCC_CCBIN=/usr/bin/gcc-15
export CC=gcc-15 CXX=g++-15
export GOFLAGS=-buildvcs=false
export MAKEFLAGS='NVCC_COMPATIBILITY_FLAGS=-std=c++17'
for bits in 8 10 12; do
    bash grainxl/build-linux.sh "$bits"
    bash grainxl/check-linux.sh "$bits"
done
bash grainxl/tests/check_ptx.sh
```

The extensive validation logs, raw OVF/NPZ fields, and compiled executables are retained locally. This summary records the measured results. The tested implementation is suitable for deterministic scientific studies within the verified scope. Experimental Co-device data, other GPU models, larger meshes and sanitizer runs on large production simulations were outside the completed test set. The documented GrainXL restrictions on geometry, boundaries and static material parameters still apply.
