# Stray-plane spectrum cache

[December 23 reference](rtx4070/README.md) · [Convolution](../../cuda/conv_stray.go) · [Cache policy](../../internal/straycache/cache.go)

## RTX 4070 measurements · 25 December 2026

The [original report](rtx4070/README.md) found that at 256² × 16 the two
symmetry-preserving calls (`split`) beat the combined field and gradient
(`joint`). The 64 MiB limit made the order of the first 63 distinct kernels
important. **At the same 64 MiB ceiling, prioritizing field kernels reduced
warm joint time by 13.8%** compared with layer order. Increasing capacity to
fit all 240 spectra eliminated kernel regeneration after warm-up.

[All 170 process measurements](cache-rtx4070.csv) include 60 fresh runs of
the original binary and 110 of the patch. Ratios below use the original
binary rebuilt from `458ccfd1` in the same suite. Its convolution, CUDA kernels,
engine and worker hashes match the [December 23 build](rtx4070/build.txt).
The historical timings are context only.

### Cost of cache misses

Median of three process medians in ms at 256² × 16 (`priority`). The counts
refer to the joint call. Each policy starts in a fresh process. Only the original
binary lacks counters. Both paths use the same tensor symmetry reduction.

| Policy | Resident B / G | Warm hits / misses | Joint ms | Split ms | Joint process MiB |
|---|---:|---:|---:|---:|---:|
| Original | — | — | 84.444 | 73.248 | 330 |
| Off | 0 / 0 | 0 / 240 | 114.622 | 115.100 | 204 |
| Layer, 64 MiB | 27 / 36 | 63 / 177 | 84.521 | 73.305 | 268 |
| Field, 64 MiB | 63 / 0 | 63 / 177 | 72.833 | 73.294 | 268 |
| Gradient, 64 MiB | 0 / 63 | 63 / 177 | 93.349 | 93.830 | 268 |
| Auto | 96 / 144 | 240 / 0 | 2.208 | 2.654 | 446 |

The three 64 MiB variants isolate occupancy at equal hit counts and memory.
The lower process usage relative to the original includes the change to grouped
allocations. At 512² and 1024² the 64 MiB cap retains only 15 and 3 spectra.
All three orders were within 0.3% on each of those two meshes. At 1024² the
gradient priority was marginally faster. The field preference is a choice for
partial caches based on the 256² result.

### Repeated joint evaluations at fixed height

Warm synchronized compute times exclude transfers and plan construction.
Process memory includes the context, plans, buffers and cached spectra.
The last two rows use one process per policy in `large`. Each process
contributes five timed repetitions. The first row uses `priority` as above.

| Mesh | Original ms | Auto ms | Original / auto | Auto payload MiB | Process MiB, original → auto |
|---|---:|---:|---:|---:|---:|
| 256² × 16 | 84.444 | 2.208 | 38.24× | 240.94 | 330 → 446 |
| 512² × 16 | 377.401 | 8.007 | 47.13× | 961.88 | 390 → 1268 |
| 1024² × 16 | 1555.484 | 64.205 | 24.23× | 3843.75 | 690 → 4508 |

* **Cold cost.** At 1024² × 16 the first joint call took 1572.820 ms original
  and 1577.568 ms auto. With transfers the warm medians were 1570.283 and
  77.884 ms. The speedup applies to reuse. Changing the height invalidates it.
* **Intermediate limit.** A 1024 MiB ceiling fit the full 512² set (8.003 ms).
  At 1024² it retained 63 spectra (1232.826 ms, 1654 MiB process).
* **Larger reserve.** Raising the reserve from 4096 to 7680 MiB on the 1024²
  mesh reduced auto capacity from 240 to 117 slots on the first call and
  116 on subsequent calls. The refill after shrinking reduced the average
  post-first hit count to 96.67. The warm median was 915.802 ms versus
  1559.426 ms original in `reserve`. Process memory was 2508 MiB with
  1857.81 MiB of payload. Minimum sampled free memory was 7797.81 MiB.
* **Shared transforms.** In `controls` on 1024² × 16, warm auto took 64.272 ms
  joint, 71.179 ms split and 120.012 ms for four calls. The latter also
  computes a tenth distinct derivative per layer, leaving one miss per
  evaluation at the 4096 MiB ceiling.
* **Small meshes.** At 128² × 16 the joint set already fit. Across six trials
  (`small`) joint medians were 1.338 ms original and 1.332 ms auto. Four-call
  medians rose from 2.843 to 4.146 ms with substantial variation between
  processes (2.724–5.818 and 2.517–5.763 ms). There is no consistent small-grid
  speedup. GPU clocks were not controlled.

### Validation and limits

* **PASS** on Manjaro Linux 6.18.55, GeForce RTX 4070 (12282 MiB), driver
  615.71.09, CUDA 13.4.92, target 89, GCC/G++ 15.3 and Go 1.27.4. The
  desktop was active. Minimum sampled free memory across all runs was
  5657.81 MiB. Short-lived peaks can escape sampling.
* **PASS** for all 170 rows. Every patched final output matched the original
  byte for byte in the same mode. The `controls` suite covers all seven
  meshes and five modes. All seven regenerated CPU inputs and reference
  arrays matched the December 23 data. Largest errors divided by the CPU
  peak were 8.25 × 10⁻⁷ for B and 7.82 × 10⁻⁷ for G. The maximum normalized
  trace residual was 2.99 × 10⁻⁷. The 3 × 10⁻⁶ tolerance is unchanged.
* **PASS** for the MX3 regression and CUDA Compute Sanitizer memcheck on that
  regression and a 128² × 8 joint worker with a 4 MiB cap. The latter replaced
  nine slots and produced the same output as the baseline. Both checks
  reported zero memory errors. Sanitized timings are excluded.
* **SKIPPED** for deliberate GPU OOM, competing CUDA workloads, large-grid
  sanitizer runs and other GPU models. Allocation failure and changing free
  memory are covered by CPU tests. No optional allocation failed during the
  measured GPU runs.

## Settings

Read once when creating a stray convolution. Set these environment variables
before launching MuMax³ or the benchmark worker. The existing MX3 commands are
unchanged.

| Variable | Default | Other settings |
|---|---|---|
| `MUMAX3_STRAY_CACHE_MIB` | `auto` (4096 MiB ceiling) | Unsigned whole MiB. `0` streams every spectrum. `64` bounds payload as in the original implementation. |
| `MUMAX3_STRAY_CACHE_ORDER` | `field` | `layer` keeps the first distinct keys as before. `gradient` gives derivative kernels priority. |
| `MUMAX3_STRAY_RESERVE_MIB` | 4096 MiB or half the device, whichever is smaller | Unsigned whole MiB, can increase the reserve. |

For a single export, a height sweep or a simulation needing memory later,
consider `MUMAX3_STRAY_CACHE_MIB=0` or `64`. A full cache mainly saves work on
**repeated evaluations at a fixed gap**, including changes to magnetization.
A signed gap change or a mesh reset releases the previous spectra. The cache
never stores transformed magnetization. Point queries are unaffected.

## Budget and admission

The legacy 64 MiB ceiling and first-come order coupled caching to the traversal
order. At 256² × 16 the joint call kept 27 field and 36 gradient spectra, while
split kept 63 field spectra. Both missed 177 of the 240 kernels on a warm
evaluation. Misses have different costs. For example, [stray.h](../../cuda/stray.h)
uses atan and asinh for near-field kernels and simpler rational expressions for
many derivatives. The far-field path uses quadrature for both. The new policy
changes which spectra survive without changing operation order, precision, kernel
normalization, FFT plans, scratch layout or tensor reconstruction.

* A preferred miss may overwrite the last admitted lower-priority spectrum.
  All reads and overwrites use stream 0. Equal-priority misses stream when full,
  avoiding a cyclic eviction pattern during repeated sweeps. A gradient-only
  request can use every slot. Across changing output selections, priority is
  retained until the gap changes or memory pressure clears the cache.
* A spectrum occupies `16 × (Nx + 1) × Ny` bytes. After the required FFT work
  buffers have been allocated, let A be device free memory plus this convolution's
  reclaimable payload, limited to device total. The budget in bytes is
  `max(0, min(ceiling, A/2, A − reserve − 128 MiB))`. The cushion covers some
  allocation rounding. The slot count rounds down and is also bounded by
  distinct requested kernel types times Nz. Explicit ceilings obey the same guard.
* Growth uses contiguous device blocks of at most 256 MiB or one spectrum if
  larger. Only each allocation's base pointer is freed. On a drop below the
  resident size, blocks are released and repopulated within the new budget.
  Growth, partial caches and caches over 64 MiB recheck device memory on every
  evaluation. A smaller fully resident cache rechecks at least every 32 calls.
* If an optional allocation returns CUDA out-of-memory, already allocated slots
  remain usable. Other misses use the existing scratch spectrum. Growth may be
  retried on the next call. Other errors and required-buffer failures propagate.
  The reserve is checked at sampling points. Concurrent clients, later solver
  allocations and driver overhead can still consume that memory.

## Reproduce on a single RTX 4070

Use the [Manjaro dependencies](README.md) and a checkout containing commit
`458ccfd19d38147871bf272f662ca892865038ea`. The build extracts that revision
locally with `git archive`, compiles it independently of the working tree, and
rebuilds PTX for both binaries. No checkout or network operation is involved.
Run from the repository root. Choose a new output directory for each run.

```bash
export CUDA_HOME=/opt/cuda CUDA_CC=89 CC=gcc-15 CXX=g++-15
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONOPTIMIZE=0
work=$(mktemp -d)
grainxl/benchmark/build-cache.sh "$work/build"
compare=grainxl/benchmark/cache_compare.py

# Main comparison, 256² × 16, joint and split, rotating the order
python3 "$compare" "$work/build" "$work/priority" --trials 3

# Lateral scaling and the intermediate 1 GiB ceiling
python3 "$compare" "$work/build" "$work/large" \
    --meshes 512x512x16 1024x1024x16 --modes joint \
    --policies base off layer64 field64 gradient64 field1024 auto

# Matched numerical checks across all meshes and output selections
python3 "$compare" "$work/build" "$work/controls" \
    --meshes 7x5x3 128x128x1 128x128x8 128x128x16 256x256x16 512x512x16 1024x1024x16 \
    --modes B G joint split separate --policies base auto --warmups 1 --repeats 3

# Independent trials on a mesh where the original joint cache already fits
python3 "$compare" "$work/build" "$work/small" --meshes 128x128x16 \
    --modes joint separate --policies base auto --trials 6

# Check the adaptive ceiling. This suite requires 9728 MiB free before launch.
python3 "$compare" "$work/build" "$work/reserve" --meshes 1024x1024x16 \
    --modes joint --policies base auto --reserve-mib 7680

# Short occupancy and correctness regression with freshly generated CPU arrays
python3 "$compare" "$work/build" "$work/regression" --meshes 7x5x3 256x256x16 \
    --modes joint separate --warmups 1 --repeats 2
```

With a previous full benchmark, append `--inputs PATH_TO_RUN` to reuse its
`m.f32`, `B.npy` and `G.npy`. Otherwise the script regenerates the CPU arrays once
per mesh in a temporary directory. In both paths the source SHA-256 must match
the published case and the device readback. The independent CPU reference
checks every output component of the last repetition at the original 3 × 10⁻⁶
peak-normalized limit. The comparison also requires a byte-identical result to
the freshly built baseline in the same mode. Any mismatch fails the run.

`comparison.csv` records the first call, warm median and quartiles, transfers
included in `total_ms`, process VRAM, minimum sampled free memory, occupancy,
hits and misses per evaluation after the first, and numerical checks.
`samples.jsonl` contains raw samples, GPU identity, memory snapshots and
per-component errors. Baseline counters are blank because that binary has no
instrumentation. The [combined CSV](cache-rtx4070.csv) adds the output directory
name as `suite`, warm-up and repetition counts, and the reserve in MiB. All
suites except `regression` reused the December 23 arrays via `--inputs`.
Each process starts with an empty cache. By default the first
two calls are warm-ups and five are timed. Timing excludes compilation, plans,
source and output copies unless noted. See [measurement conventions](README.md).
The separate MX3 regression checks points, both signs of the gap, magnetization
updates and mesh changes. It must pass before any performance rows are recorded.

On CPU-only systems run `go test -count=1 ./internal/straycache`. This exercises
the budget, admission, priority replacement, cleanup, simulated pressure and
allocation failure without loading CUDA. GPU comparisons then remain **SKIPPED**.
