package cuda

import (
	"math"
	"unsafe"

	"github.com/mumax/3/cuda/cu"
	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
)

// StrayConvolution evaluates a point-sampled, external xy plane. Plans and
// kernel spectra can be reused across changes of magnetization.
type StrayConvolution struct {
	size, padded, spectrum [3]int
	cell                   [3]float64
	forward                fft3DR2CPlan
	inverse                fft3DC2RPlan
	gap                    float64
	kernels                map[strayKey]*data.Slice
}

type strayKey struct {
	layer, i, j, k int
}

func NewStrayConvolution(mesh *data.Mesh) *StrayConvolution {
	n := mesh.Size()
	pad := [3]int{2 * n[X], 2 * n[Y], 1}
	spectrum := fftR2COutputSizeFloats(pad)
	util.Argument(prod(spectrum) <= math.MaxInt32 && prod(n) <= math.MaxInt32)
	return &StrayConvolution{
		size: n, padded: pad, spectrum: spectrum, cell: mesh.CellSize(),
		forward: newFFT3DR2C(pad[X], pad[Y], 1),
		inverse: newFFT3DC2R(pad[X], pad[Y], 1),
		kernels: make(map[strayKey]*data.Slice),
	}
}

func (c *StrayConvolution) clearKernels() {
	for _, kernel := range c.kernels {
		kernel.Free()
	}
	clear(c.kernels)
}

func (c *StrayConvolution) Free() {
	if c == nil {
		return
	}
	c.clearKernels()
	c.forward.Free()
	c.inverse.Free()
	cudaCtx.SetCurrent()
}

// Mixed derivatives commute. Sort the two field indices, or all three
// gradient indices, so each distinct kernel needs only one forward FFT.
func kernelIndices(i, j, k int) strayKey {
	if i > j {
		i, j = j, i
	}
	if k >= 0 && k < j {
		j, k = k, j
		if i > j {
			i, j = j, i
		}
	}
	return strayKey{i: i, j: j, k: k}
}

func (c *StrayConvolution) kernel(key strayKey, real, scratch *data.Slice) *data.Slice {
	if cached := c.kernels[key]; cached != nil {
		return cached
	}

	n, d := c.size, c.cell
	z := c.gap - (float64(key.layer)+0.5)*d[Z]
	if c.gap > 0 {
		z = c.gap + (float64(n[Z]-key.layer)-0.5)*d[Z]
	}
	cfg := &config{Grid: cu.Dim3{X: divUp(2*n[X], 16), Y: divUp(2*n[Y], 8), Z: 1},
		Block: cu.Dim3{X: 16, Y: 8, Z: 1}}
	k_strayKernel_async(real.DevPtr(0), n[X], n[Y], d[X], d[Y], d[Z], z, key.i, key.j, key.k, cfg)
	// Keep a bounded cache for a single height. Large meshes stream the
	// remaining kernels through the same scratch spectrum.
	const cacheBytes = 64 << 20
	output := scratch
	if (len(c.kernels)+1)*scratch.Len()*4 <= cacheBytes {
		output = NewSlice(1, c.spectrum)
		c.kernels[key] = output
	}
	c.forward.ExecAsync(real, output)
	return output
}

// Exec computes any one of B, dB/dx, dB/dy, dB/dz or all four at once.
// m is M_full in A/m. A negative gap is measured from the lower mesh face.
func (c *StrayConvolution) Exec(m *data.Slice, gap float64, dst [4]*data.Slice) {
	util.Argument(m.Size() == c.size && m.NComp() == 3 && gap != 0 && !math.IsNaN(gap) && !math.IsInf(gap, 0))
	if gap != c.gap {
		c.clearKernels()
		c.gap = gap
	}
	n := c.size
	plane := [3]int{n[X], n[Y], 1}
	// Group products before streaming layers. Keep the order deterministic
	// even when the kernel spectra do not fit in the cache.
	type product struct{ src, dst int }
	var outputs []*data.Slice
	var keys []strayKey
	products := make(map[strayKey][]product)
	full := dst[1] != nil && dst[2] != nil && dst[3] != nil
	for index, field := range dst {
		if field == nil {
			continue
		}
		util.Argument(field.Size() == plane && field.NComp() == 3)
		axis := index - 1
		for i := 0; i < 3; i++ {
			if full && (i < axis || (i == Z && axis == Z)) {
				continue
			}
			for j := 0; j < 3; j++ {
				key := kernelIndices(i, j, axis)
				if products[key] == nil {
					keys = append(keys, key)
				}
				products[key] = append(products[key], product{j, len(outputs)})
			}
			outputs = append(outputs, field.Comp(i))
		}
	}
	real := Buffer(1, c.padded)
	defer Recycle(real)
	scratch := Buffer(1, c.spectrum)
	defer Recycle(scratch)
	src := Buffer(3, c.spectrum)
	defer Recycle(src)
	sums := Buffer(len(outputs), c.spectrum)
	defer Recycle(sums)
	Zero(sums)
	count := scratch.Len() / 2
	for layer := 0; layer < n[Z]; layer++ {
		for j := 0; j < 3; j++ {
			k_strayPad_async(real.DevPtr(0), m.DevPtr(j), n[X], n[Y], layer, make3DConf(c.padded))
			c.forward.ExecAsync(real, src.Comp(j))
		}
		for _, key := range keys {
			terms := products[key]
			key.layer = layer
			kernel := c.kernel(key, real, scratch)
			for _, term := range terms {
				k_strayMul_async(sums.DevPtr(term.dst), kernel.DevPtr(0), src.DevPtr(term.src), count, make1DConf(count))
			}
		}
	}
	for index, out := range outputs {
		c.inverse.ExecAsync(sums.Comp(index), real)
		copyUnPad(out, real, plane, c.padded)
	}
	if full {
		// Curl-free and divergence-free in vacuum.
		for axis := 1; axis < 3; axis++ {
			for i := 0; i < axis; i++ {
				to := cu.DevicePtr(uintptr(dst[axis+1].DevPtr(i)))
				from := cu.DevicePtr(uintptr(dst[i+1].DevPtr(axis)))
				cu.MemcpyDtoDAsync(to, from, int64(prod(plane))*cu.SIZEOF_FLOAT32, stream0)
			}
		}
		Madd2(dst[3].Comp(Z), dst[1].Comp(X), dst[2].Comp(Y), -1, -1)
	}
}

// StrayPoint sums cell contributions on the device. Only the small array
// of FP64 block sums returns to the host. axis=-1 selects the field.
func StrayPoint(m *data.Slice, d [3]float64, p data.Vector, axis int) data.Vector {
	n := m.Size()
	util.Argument(m.NComp() == 3 && m.Len() <= math.MaxInt32 && axis >= -1 && axis <= 2)
	blocks := min(256, divUp(m.Len(), 256))
	cfg := &config{Grid: cu.Dim3{X: blocks, Y: 3, Z: 1}, Block: cu.Dim3{X: 256, Y: 1, Z: 1}}
	partial := make([]float64, 3*blocks)
	bytes := int64(len(partial) * 8)
	buf := MemAlloc(bytes)
	defer memFree(buf)
	k_strayPoint_async(buf, m.DevPtr(X), m.DevPtr(Y), m.DevPtr(Z), n[X], n[Y], n[Z],
		d[X], d[Y], d[Z], p[X], p[Y], p[Z], axis, cfg)
	MemCpyDtoH(unsafe.Pointer(&partial[0]), buf, bytes)
	var result data.Vector
	for i, value := range partial {
		result[i/blocks] += value
	}
	return result
}
