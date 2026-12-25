# MuMax³ XL – GrainXL

GrainXL adds scripting commands to MuMax³ on Linux and includes a standalone stray field calculator. It targets
[MuMax³ 3.12, Commit 6d9d4a0](https://github.com/mumax/3/tree/6d9d4a07bee7ca8501697b28af8a8e9e6014478f).
The default build supports 256 material regions. Optional builds support 1,024 or 4,096 regions.

[GitHub Actions](https://github.com/newton-per-sqm/mumax3-xl/actions/workflows/grainxl.yml) tests the CPU core and Go/cgo bindings. The workflow builds all three profiles with CUDA 12.6 for compute capability 8.6, checks region indices and compiles five MX3 scripts. The default workflow links against a CUDA driver stub. Run the numerical simulation tests separately on an NVIDIA GPU.

## 1. Calculate stray fields with an existing MuMax³ installation

In your simulation script, export the physical magnetization after relaxation or at the time of interest.

```go
OutputFormat = OVF2_BINARY
SaveAs(m_full,"Mfull")
```

Run these commands from `grainxl/` on Linux with a C++17 compiler, Make, Python 3.10 or later and NumPy.

```bash
make test
python3 grainxl.py probe.out/Mfull.ovf unten.csv --gap-nm -50
python3 grainxl.py probe.out/Mfull.ovf punkt.csv --point-nm 0 0 -62
```

The CSV contains x, y and z in meters relative to the mesh center and Bx, By and Bz in tesla. The calculator will not overwrite existing CSV files. It accepts single-segment rectangular MuMax³ OVF2 files in Text or Binary 4 format. Supply magnetization in A/m. Normalized magnetization `m` alone omits both `Msat` and the cell fill fraction. **Use only for isolated samples.** OVF files do not reliably record periodic boundary conditions.

## 2. Build MuMax³ with GrainXL

On Linux, set up a working MuMax³ build environment with an NVIDIA GPU, a compatible CUDA Toolkit including `nvcc`, GCC/G++, Go 1.22.4 or later with cgo, Git, Make, Python and NumPy. See the [upstream build instructions](https://github.com/mumax/3/blob/6d9d4a07bee7ca8501697b28af8a8e9e6014478f/README.md). Run the following commands from `grainxl/`.

```bash
bash build-linux.sh
bash check-linux.sh
./mumax3-xl -http="" examples/micromagnet.mx3
```

The build script detects `CUDA_HOME` from `nvcc` and `CUDA_CC` from the first GPU. You can override both variables, for example with `CUDA_HOME=/opt/cuda` and `CUDA_CC=86` for compute capability 8.6. The extension is already integrated into `engine/` and `internal/grainxl/`. The script places the executable next to itself. The build compiles the CUDA kernels for external fields and gradients.

### Material regions

Choose the region ID width at build time. All three executables can coexist. Run the commands below from `grainxl/`.

| Profile | Build | GPU test | Executable | IDs | Region map per cell | One pairwise coupling table |
|---|---|---|---|---|---:|---:|
| 8-bit | `bash build-linux.sh` | `bash check-linux.sh` | `mumax3-xl` | 0–255 | 1 byte | 128.5 KiB |
| 10-bit | `bash build-linux.sh 10` | `bash check-linux.sh 10` | `mumax3-xl-r10` | 0–1,023 | 2 bytes | 2.002 MiB |
| 12-bit | `bash build-linux.sh 12` | `bash check-linux.sh 12` | `mumax3-xl-r12` | 0–4,095 | 2 bytes | 32.008 MiB |

Start with 10 bits if you need more than 256 material regions. Both larger profiles store IDs as `uint16` and check their range before indexing. The build generates CUDA kernels and Go wrappers in a temporary source copy, leaving the original source tree configured for 8 bits. `NREGION` reports the number of regions supported by the running executable.

```go
// Example for the 10-bit or 12-bit executable
SetGridSize(128,128,1)
SetCellSize(2e-9,2e-9,2e-9)
DefRegion(700, Circle(100e-9))
Msat = 800e3
Msat.SetRegion(700, 1.4e6)
Print(NREGION)
```

**Memory use.** For N material regions, each symmetric Float32 coupling table occupies 4 × N × (N + 1) / 2 bytes. Typically, one table is active for `Aex`. DMI adds a second table. Other tables may remain on the GPU as needed. The host stores three arrays per coupling. Across all three couplings, these arrays total about 18 MiB at 10 bits and 288 MiB at 12 bits. The time to recompute the tables also grows quadratically. Each uploaded table for a scalar parameter component requires 4 × N bytes.

For a 1,024 × 1,024 × 16 mesh, the region map occupies 16 MiB by default and 32 MiB at 10 or 12 bits. With one exchange table, the 10-bit and 12-bit profiles use about 17.88 MiB and 47.88 MiB more than the default, respectively. These estimates exclude magnetization, FFTs, the solver, GrainXL maps, temporary copies and other fields. The default profile is sufficient if you only need many grains with different crystal axes. Selecting a larger profile does not automatically turn a GrainXL ID into a material region.

## 3. Grains and material parameters

```go
SetGridSize(256,128,6)
SetCellSize(2e-9,2e-9,4e-9)
Msat = 1.4e6
Aex = 20e-12
ext_MakeGrainsXL(4096,12345)
for i:=1; i<=4096; i++ {
    ext_SetGrainU(i,5e4,vector(randNorm(),randNorm(),randNorm()))
}
ext_GrainExchange(0.85)
SaveAs(ext_GrainID(),"grainID")
```

| Command | Effect |
| --- | --- |
| `ext_MakeGrainsXL(n,seed)` | Places exactly n Voronoi centers in active xy columns. IDs extend along z. |
| `ext_Make3DGrainsXL(n,seed)` | Places exactly n centers in active volume cells. |
| `ext_SetGrainU(id,Ku1,u)` | Sets uniaxial anisotropy in J/m³ and normalizes the axis. |
| `ext_SetGrainC(id,Kc1,u,v)` | Sets first-order cubic anisotropy in J/m³ and orthogonalizes the second axis. |
| `ext_GrainExchange(s)` | Multiplies the existing coupling across grain boundaries by s. Omit this call to leave it unchanged. |
| `ext_GrainID()`, `ext_GrainKu()`, `ext_GrainKc()` | Returns output fields for `Save` or `SaveAs`. |
| `ext_GrainAxis()`, `ext_GrainAxis2()` | Returns the first axis or the second cubic axis, respectively. Each is physically meaningful only for the corresponding anisotropy. |

Grain IDs run from 1 to n, with 0 reserved for vacuum. A separate `uint32` map keeps grain IDs independent of material regions. The upper limit of 2²⁴ ensures exact Float32 export. Available memory and the number of active columns or cells further limit n. For a 512 × 256 nm² sample with 4,096 grains, the mean grain area is 32 nm², equivalent to a circle about 6.38 nm in diameter. For a target diameter d and area A, start with n ≈ 4 A / (π d²). The random centers determine the size distribution.

The generator samples cell centers without replacement and uses a k-d tree to find the nearest center in physical coordinates. It uses Euclidean distance even across gaps, so a grain may have disconnected parts. The seed controls only the tessellation. Random axes use the separate MuMax³ random number generator. Boundary statistics differ from those of the existing infinite Voronoi generator.

The most recent U or C assignment replaces any previous assignment for that grain. Unassigned grains have zero additional anisotropy. Standard parameters such as `Msat`, `Aex` and `alpha` remain region-based. GrainXL contributes to `B_custom` and `Edens_custom`, which enter `B_eff` and the total energy, respectively. Existing `Ku1` and `Kc1` terms are additive. Leave both at zero for grain anisotropy alone. `RemoveCustomFields` and `RemoveCustomEnergies` also remove the GrainXL contributions.

GrainXL uploads static parameter maps to the GPU before the first field evaluation and after changes. Anisotropy uses the existing CUDA kernels and energy factors of −1/2 for uniaxial and −1/4 for cubic anisotropy. The optional exchange correction stores up to six directional neighbor maps and adds the following field contribution per bond.

```text
ΔB_i = 2 (s − 1) A_ij (m_j − m_i) / (Ms_i h_ij²).
```

Here, A_ij is the bond strength already calculated by MuMax³. The energy follows from −M·ΔB/2. Memory use grows linearly with the numbers of cells and grains. Several additional GPU operations per time step can slow down simulations.

**Limitations.** Use open boundaries. Define the geometry, material regions and mesh before generating grains and keep them fixed. Call the generator once per simulation. Moving windows are unsupported. Optional exchange scaling requires binary geometry, positive `Msat`, no DMI and time-independent parameters. Call `ext_GrainExchange` once after defining all materials and couplings. The coupling maps remain fixed afterward. GrainXL may miss subsequent changes.

## 4. Calculate stray fields in a script

```go
SaveAs(ext_StrayPlane(-50e-9),"B_below_50nm")
SaveAs(ext_StrayPlane(50e-9),"B_above_50nm")
Print(ext_StrayPoint(0,0,-62e-9))
```

The plane lies at z = sign(gap) · (Nz dz / 2 + |gap|). Measure the gap from the outer surface of the **computational mesh**, including any vacuum inside the mesh. Observation points align with cell centers in x and y. The OVF contains one layer with the source mesh cell dimensions. The standard OVF header omits the actual z position. Record the gap in the filename or use CSV output for explicit coordinates relative to the mesh center. Use distinct filenames for different heights.

`ext_StrayPoint` takes all three coordinates in meters relative to the mesh center. The point must lie strictly outside the mesh bounding box. For example, to evaluate the field 50 nm below a 24 nm thick micromagnet that fills the mesh, use z = −62 nm.

The calculation uses the current `m_full`, including geometric fill fractions. It returns only the B field in tesla generated by this magnetization. It excludes `B_ext`, has no feedback on the simulation and is independent of `EnableDemag` and `NoDemagSpins`. Each cell has uniform magnetization. For partially filled cells, the source strength scales with the fill fraction over the entire cuboid. GrainXL evaluates the field at points, whereas `B_demag` averages over target cells.

For individual points, the standalone CPU calculator directly sums the cuboid field tensor contributions. For full planes, it convolves each source layer using a 2D FFT with zero padding to at least (2 Nx − 1) × (2 Ny − 1). Analytical integration of the dipole field yields six independent tensor components. When separation along any coordinate exceeds 256 times the longest cell edge, the calculation uses 2 × 2 × 2 Gaussian quadrature to reduce cancellation. The FFT uses double precision and the output plane uses Float32. Allow about 112 bytes per padded pixel plus 48 bytes per original xy pixel and storage for the source data. Use `ext_StrayPoint` for a few observation points in an MX3 script.

### CUDA gradients

```go
// Export the field and the full gradient tensor 150 nm below the mesh.
ext_SaveStrayPlaneWithGrad(-150e-9, "probe")
// Save one column or query a point for a mesh 20 nm thick.
SaveAs(ext_StrayGradPlane(-150e-9, 2), "vertical")
Print(ext_StrayGradPoint(0, 0, -160e-9, 1))
```

The combined command writes `probe_B` in T and `probe_dBdx`, `probe_dBdy` and `probe_dBdz` in T/m using the selected output format. Each derivative vector gives one column of the tensor Gᵢⱼ = ∂Bᵢ/∂xⱼ. For a single column, the final argument selects the global axis (0 for x, 1 for y, 2 for z). Positive z points up on both sides of the mesh. Multiply by 10⁻⁶ to convert T/m to mT/nm.

The MX3 commands evaluate the cuboid field and its analytical derivatives in Float64 on the GPU. At large distances they use the same quadrature rule as the CPU calculator. Point queries sum contributions directly on the GPU and transfer block sums to the host for the final Float64 reduction. Plane queries use a zero-padded 2 Nx × 2 Ny Float32 cuFFT convolution per layer with complex kernel spectra.

The combined export shares the three forward transforms of the magnetization per layer and uses eight inverse transforms for the field and five independent gradients. In current-free vacuum, Gᵢⱼ = Gⱼᵢ and Gzz = −Gxx − Gyy determine the remaining entries. A single-column query evaluates each requested component directly.

For 1,024 × 1,024 pixels the combined calculation uses about 208 MiB of temporary FFT buffers, 48 MiB for the four output planes and additional space for `m_full` and the cuFFT plans. The adaptive spectrum cache can retain **up to 4 GiB** by default. With 16 layers a fully cached joint call uses 3,843.75 MiB of spectra. This mainly benefits repeated evaluations at the same gap. Changing the gap or mesh clears the cache. Saving the planes copies them to the host.

Set `MUMAX3_STRAY_CACHE_MIB=64` to cap cached spectra at 64 MiB or `MUMAX3_STRAY_CACHE_MIB=0` to stream every kernel, for example on one-off exports or before memory-intensive solver steps. [Cache policy, reserve and comparison tests](benchmark/CACHE.md).

The [CPU/GPU plane benchmark](benchmark/README.md) compares matched `M_full` arrays, checks every tensor entry and measures the effect of sharing transforms. Run `grainxl/benchmark/run.sh --quick` from the repository root on Manjaro with an RTX 4070. Omit `--quick` for the full scaling study and automatic plots.

## 5. Tests

- `make test` covers 70,000 IDs, 3D grains, a brute-force comparison for unequal cell dimensions, direct summation versus FFT above and below the sample, independent Gauss–Legendre volume integration, the far field, cuboid subdivision and OVF2 input.
- `bash build-linux.sh` runs a GPU-free Go/cgo test before the CUDA build.
- `bash check-linux.sh` also runs four MX3 integration tests and checks the saved plane. A uniformly magnetized 64 × 32 × 2 nm³ cuboid with Mz = 800 kA/m must produce Bz ≈ 30.873009 mT at a point 10 nm directly above the center of its top face. Another test checks cubic anisotropy and verifies that both exchange energy and exchange field vanish for s = 0 when each cell forms its own grain. The region test uses `NREGION−1` and checks readback, region selection, `Msat`, pairwise interactions and region map shifts.

## 6. GPU tests

For local testing, use a trusted checkout on a Linux machine with an NVIDIA GPU and the tools listed above. Run these commands from the repository root.

```bash
bash grainxl/build-linux.sh
bash grainxl/check-linux.sh
```

The second command checks CUDA initialization, runs `check_regions.mx3`, `check_grains.mx3`, `check_exchange.mx3` and `check_stray.mx3`, and compares the exported stray field plane with direct CPU summation at four points. The gradient test compares all nine tensor entries above and below a multilayer sample with fourth-order finite differences of direct CPU field sums. It also checks the far field, points beside the mesh and along extended cell edges, and changes to the mesh, gap and magnetization. This short GPU test excludes the 4,096-grain example.

[MuMax3 XL NVIDIA](../.github/workflows/grainxl-nvidia.yml) is a separate manual GitHub Actions workflow. Only the account owner can run it on `master`. It requires a dedicated Linux x64 runner with the full local build environment and the labels `self-hosted`, `linux`, `x64` and `grainxl-nvidia`. Once the runner is available, go to **Actions → MuMax3 XL NVIDIA → Run workflow**, select a profile and start the run. Queuing a job does not provision a GPU.

**Security.** GitHub [warns against using self-hosted runners for public repositories](https://docs.github.com/en/actions/reference/security/secure-use#hardening-for-self-hosted-runners). Do not register your personal desktop as a runner for the public fork. This workflow’s restrictions do not protect against other workflows. On your own hardware, test locally or use a separate private copy under a personal account with an isolated, ephemeral runner that cannot access personal data, internal networks or persistent keys.
