# Stray field and gradient benchmark

[RTX 4070 measurements and plots](rtx4070/README.md) · [Per-mode timings and errors](rtx4070/modes.csv)

This benchmark measures one exterior xy plane in the implementation introduced by
`292220bf` on 21 December 2026. It exercises the production
[CUDA convolution](../../cuda/conv_stray.go) with the same physical magnetization as the CPU.
An [MX3 regression](../tests/check_stray.mx3) also exercises point queries, plane exports,
changes of magnetization and mesh, and the engine's signed-gap convention.

## Run on Manjaro and an RTX 4070

From the repository root, use a checkout with Git, Bash, Make, tar, Go, GCC/G++ 15,
Python 3.11+ with NumPy, SciPy and Matplotlib, and a working NVIDIA driver, CUDA toolkit
and cuFFT. The default target is one visible RTX 4070, compute capability 8.9.
The scripts install nothing. The CPU build refreshes the ignored `grainxl/libgrainxl.so`.
CUDA wrappers, the Go worker and MuMax³ are built in temporary directories from the
current source with the 8-bit profile. The tracked wrappers and system binary stay intact.

```bash
export CUDA_HOME=/opt/cuda CUDA_CC=89 CC=gcc-15 CXX=g++-15
grainxl/benchmark/run.sh --quick
grainxl/benchmark/run.sh
```

Each invocation creates a new UTC-stamped directory under `grainxl/benchmark/results/`.
Use `--out PATH` for another **new** directory. Allow about 400 MiB for the full input
and reference arrays plus temporary build space. The full suite uses seven meshes.
`--quick` selects the small regression and 128 × 128 × 8.
`--cpu-repeats N` and `--gpu-repeats N` change the sample counts.
For a CPU-only check or replot, use

```bash
grainxl/benchmark/run.sh --cpu-only --quick
python3 -m unittest discover -s grainxl/benchmark -v
python3 grainxl/benchmark/plot.py PATH_TO_RUN
```

The unit tests need the CPU library from the run or `make -C grainxl cpu`.
Replotting only needs the measured JSON, NumPy and Matplotlib.
A CPU-only run marks CUDA as SKIPPED and omits CUDA series. The default run fails
on build, driver, integration, data or numerical errors. Keep the desktop idle.
The runner checks for other compute processes before each mode, allowing KWin
and browser GPU processes. It requires the reserve (default 4096 MiB, configurable
with `--reserve-mib`) plus 2048 MiB free before starting and checks the reserve
at synchronized sampling points. These checks cannot prevent other applications
from allocating memory between samples.

To check variation across processes after a full run, set `run` to its output
directory, including the input and reference arrays. The optional test rotates
the order of joint, split and separate over six trials so each runs twice in
each position. It writes a new `recheck.csv` with medians and validation errors.
Replotting adds the individual ratios as open circles.

```bash
run=PATH_TO_RUN
build=$(mktemp -d)
grainxl/benchmark/build.sh "$build"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 grainxl/benchmark/gpu.py \
    "$run" "$build" --recheck 128x128x16 256x256x16
python3 grainxl/benchmark/plot.py "$run"
```

## What is compared

The [20 December validation](../VALIDATION_RTX4070.md) gives three-repeat median CPU
**field-only** times of 0.204, 1.738, 5.947 and 27.686 s for 128² × 8, 256² × 16,
512² × 16 and 1024² × 16. They are historical markers. The report does not specify
the original magnetization or observation height. Its GPU Heun solver timings
measure a different workload. All speedups here use fresh, matched measurements.

* With 2 nm cubic cells and a +50 nm gap from the **upper mesh face**, the four
  meshes reproduce the historical sizes. Adding 128² × 1 and 128² × 16 separates
  depth scaling at fixed area from lateral scaling at 16 layers. The odd 7 × 5 × 3
  control uses 2 × 3 × 4 nm cells and a −7 nm gap from the lower face.
* Each mesh starts with NumPy PCG64 seed 23, three Float32 Gaussian components per
  cell normalized to 1.4 MA/m, and a fixed pattern of empty and half-filled cells.
  This synthetic `M_full` already includes saturation and fill. The CPU reads this
  array directly. Each GPU process reads the same little-endian Float32 bytes in
  component, z, y, x order. SHA-256 must match before upload and after copying the
  device input back following the final call. There is no relaxation or re-normalization.
* **B** in T uses the existing single-threaded [gx_plane](../../internal/grainxl/core.cpp)
  through `grainxl.plane`, with double precision FFTs and Float32 output.
* **G** in T/m uses a [benchmark-only CPU reference](reference.py). The production
  CPU library supplies B only. The reference differences analytical cuboid corner
  primitives, mirrors signed lags by parity and convolves each layer with single-worker
  SciPy real FFTs in Float64. It accumulates all three diagonal entries separately.
  The CPU B + G time covers both consecutive calls. CPU timings include their
  allocations and kernel construction. These ratios compare these specific programs
  and precisions, and cannot be generalized to hardware alone.
* CUDA generates kernels in Float64, switches to Gaussian quadrature beyond 256
  cell lengths and uses Float32 cuFFT on 2Nx × 2Ny arrays. The CPU tensor reference
  uses cuboid expressions throughout. The CPU and GPU both return
  Gᵢⱼ = ∂Bᵢ/∂xⱼ in global coordinates. The benchmark excludes solver steps,
  material preparation, file I/O and MX3 launch overhead.

## Shared transforms

[The engine](../../engine/ext_stray.go) passes the field and the three derivative
columns to one `StrayConvolution.Exec` for `ext_SaveStrayPlaneWithGrad`. The worker
calls that same code with preallocated outputs. Counts below follow the loops in
`Exec` and exclude forward transforms of kernel spectra.

| Mode | Calls on one plan | Source FFTs per layer | Inverse FFTs per plane |
|---|---|---:|---:|
| B | B | 3 | 3 |
| G | All derivative columns together | 3 | 5 |
| joint | B and G together | 3 | 8 |
| split | B, then all of G | 6 | 8 |
| separate | B, then each column individually | 12 | 12 |

`split / joint` compares identical symmetry reductions and kernel sets, so it
primarily tests sharing source FFTs. It also includes dispatch and buffer reuse.
`separate / joint` measures the practical benefit including reduced kernel work
and the two vacuum identities Gᵢⱼ = Gⱼᵢ and Gzz = −Gxx − Gyy. The separate calls
compute every column directly. Ratios above one favour the joint call.

The [23 December baseline](rtx4070/README.md) limited the single-height spectrum
cache to 64 MiB per convolution. The current [adaptive cache](CACHE.md) can retain
more spectra and prioritizes field kernels when space is limited. One spectrum
occupies 8 × (Nx + 1) × 2Ny bytes. A joint call uses 6 distinct field and 9 distinct
gradient spectra per layer. With 64 MiB, at 128² × 16 all 240 fit. At 256² × 16 only 63 fit
and at 1024² × 16 only 3 fit. Uncached kernels are regenerated on every iteration.
This changes the cost of scaling even at fixed layer count.

## Measurement and validation

* One discarded CPU warm-up precedes three samples. Each CUDA mode starts in a
  fresh process, creates its own plans and discards three warm-ups before nine
  samples. The first call with an empty spectrum cache and plan creation have
  separate timings. No claim is made about a cold driver JIT cache.
* Monotonic wall clocks surround CPU calls and synchronized CUDA operations.
  Each repetition uploads the whole source, measures one group of calls between
  stream synchronizations, then downloads all requested planes. `total_ms` spans
  all three phases with preallocated buffers. Ratios use medians of actual samples.
  The combined total is timed directly. Quartiles describe run-to-run spread.
* VRAM includes two different observations. `process_MiB` is the PID-specific
  `nvidia-smi` reading with plans, context, arrays, cache and buffer pool still
  resident after the samples. Unsupported readings stay blank. `sampled_delta_MiB`
  is the largest drop in device free memory from just after CUDA initialization,
  sampled after allocation and each iteration with `cu.MemGetInfo`. Desktop activity
  can affect it. Neither metric guarantees a transient peak.
* All pixels and components of the final result of every mode are compared to CPU.
  Absolute errors, relative L2 norms and max absolute error divided by the global
  reference peak are recorded separately for B and G. No division by individual
  near-zero pixels is needed. The peak-normalized limit 3 × 10⁻⁶ comes from the
  [existing Float32 plane regression](../tests/check_stray.py). The same limit
  applies to normalized trace and antisymmetry and to split and separate results
  versus joint. In the joint path the identities are enforced by construction.
  The separate path and fourth-order finite differences of direct CPU sums give
  independent checks. All 35 points of the small CPU control must agree with
  these differences to 10⁻⁷ of the peak, following the direct gradient test.
* `cpu.json`, `gpu.json`, `build.txt` and `mx3.log` retain samples, hashes, environment
  and integration results. `summary.csv` provides mesh-level medians and ratios,
  `modes.csv` per-mode details, and `benchmark.png` and `benchmark.svg` the charts.
  The odd control is excluded from scaling plots. `Mcells_s` counts millions of source
  cells per second for one joint plane. No physical device validation is implied.
