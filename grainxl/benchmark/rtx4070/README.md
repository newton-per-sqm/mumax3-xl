# RTX 4070 plane measurements · 23 December 2026

**All 35 mesh/mode comparisons passed.** On 1024 × 1024 × 16 the full gradient
took **1.009 s on CUDA** and **5.884 s on the CPU reference**. A joint B + G
call took **1.559 s**, compared with **2.595 s** for four separate calls.
Keeping the same tensor symmetry reduction in both paths reduced the apparent
benefit of sharing source transforms to **1.005×** on that mesh.

[Method and commands](../README.md) · [Summary](summary.csv) · [All modes](modes.csv) · [Repeated trials](recheck.csv)

![Measured CPU and CUDA times, ratios, VRAM and peak-normalized error](benchmark.svg)

## Timing and scaling

One plane at +50 nm above a 2 nm cubic mesh, with identical Float32 physical
magnetization checked by SHA-256. Times below are medians after warm-up, in ms.
The CPU field uses the repository FFT core. G uses the single-worker Float64
SciPy reference developed for this benchmark. The CUDA columns exclude transfers.
The CPU B + G numerator is the measured time of two consecutive CPU calculations.

| Mesh | CPU B | CUDA B | CPU G | CUDA G | G speedup | CUDA B + G | B + G speedup | Process MiB, joint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128² × 1 | 28.677 | 0.068 | 4.774 | 0.102 | 46.80× | 0.145 | 230.32× | 174 |
| 128² × 8 | 192.605 | 0.342 | 27.678 | 0.424 | 65.33× | 0.580 | 379.55× | 206 |
| 128² × 16 | 386.216 | 0.592 | 53.109 | 0.806 | 65.89× | 3.639 | 120.59× | 240 |
| 256² × 16 | 1611.245 | 22.857 | 208.147 | 28.867 | 7.21× | 84.089 | 21.64× | 330 |
| 512² × 16 | 5512.702 | 135.863 | 1022.359 | 218.029 | 4.69× | 377.488 | 17.34× | 390 |
| 1024² × 16 | 24384.266 | 533.552 | 5883.567 | 1008.701 | 5.83× | 1559.413 | 19.43× | 690 |

* The four overlapping CPU B medians were 5.6–11.9% below the [historical medians](../../VALIDATION_RTX4070.md).
  Differences in the original workload are unknown, so this does not establish a code improvement.
* At fixed 128² area, increasing depth from 8 to 16 layers increased G time by
  1.90× on CUDA. At 16 layers the spectrum cache fits the entire joint working
  set at 128². It fits only 63 of 240 spectra at 256². Rebuilding uncached
  kernels limits the benefit of warm-up. On 512² and 1024², joint throughput
  was 11.11 and 10.76 million source cells/s. The first joint call at 128² × 8
  took 16.442 ms versus 0.580 ms warm. At 1024² × 16 it took 1572.987 ms
  versus 1559.413 ms warm, excluding plan creation in both cases.
* On the largest mesh, including upload and download increases G to 1.024 s
  (5.75×) and B + G to 1.573 s (19.26×). The joint process held 690 MiB,
  including its context. Device usage rose by 536 MiB after context initialization.
  The minimum sampled free VRAM was 8841 MiB. Short-lived peaks may be missed.

## What the shared call saves

At 128² × 8 the four-call to joint ratio was 2.09×. At 512² × 16 and
1024² × 16 it was 1.64× and 1.66×. The two-call control, which also exploits
symmetry, was within 0.5% of joint on both large meshes. Much of the observed
saving versus four calls therefore comes from work avoided by processing all
three derivative columns together. At 1024² × 16 that speed came with higher
process memory, 690 MiB joint versus 600 MiB separate.

Two cases warranted six additional trials each, rotating the order of the three
modes in fresh processes. All 36 additional CPU comparisons passed. The main
table retains the original measurements.

* At **128² × 16**, the joint median within a process varied from 1.161 to
  4.189 ms across trials. The four-call to joint ratio ranged from 0.63× to
  2.37×. The ranking is unstable. Slower joint trials also had slower uploads.
  The run did not measure clock frequencies, so the cause remains unresolved.
* At **256² × 16**, split consistently won. Its six medians ranged from 73.34
  to 73.36 ms versus 84.32 to 84.53 ms joint. One difference in the code is
  cache order. Split fills the first 63 slots with field kernels. Joint
  interleaves field and gradient kernels by layer. This run does not isolate
  the cost of each type of cache miss.

## Numerical checks and provenance

Across all meshes, including the odd anisotropic grid below the sample, maximum
absolute error divided by the corresponding CPU peak was **8.25 × 10⁻⁷ for B**
and **7.82 × 10⁻⁷ for G**, below 3 × 10⁻⁶. The largest absolute discrepancies
were 7.45 × 10⁻⁹ T and 1.60 T/m. The maximum normalized trace residual was
2.99 × 10⁻⁷. The 35-point direct CPU field stencil agreed with the analytical
CPU tensor within 1.21 × 10⁻¹¹ of the reference peak. MX3 point and plane
regressions passed. Only plane calls were timed.

Source `72a633b96216b71d2c19ed88196a60edcae0981f`, Manjaro Linux 6.18.55,
Ryzen 7 7800X3D, GeForce RTX 4070 with 12282 MiB, driver 615.71.09,
CUDA 13.4.92, compute capability 8.9, GCC/G++ 15.3, Go 1.27.4,
Python 3.14.10, NumPy 2.5.4 and SciPy 1.18.1. Desktop GPU clients were present.
The CPU process was interrupted on the largest mesh. That mesh was rerun in full
with unchanged sources and settings. The GPU stage ran separately.

[CPU samples](cpu.json), [CUDA samples](gpu.json) and [build hashes](build.txt)
are retained without binaries or field arrays. To regenerate the plots and tables
from the repository root without a GPU, run

```bash
out=$(mktemp -d)
cp grainxl/benchmark/rtx4070/{cpu.json,gpu.json,recheck.csv} "$out/"
python3 grainxl/benchmark/plot.py "$out"
```
