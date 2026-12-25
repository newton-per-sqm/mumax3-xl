// Measure one mode in an isolated process so that FFT caches and the
// cuda.Buffer pool cannot leak between comparisons.
package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"time"

	"github.com/mumax/3/cuda"
	"github.com/mumax/3/cuda/cu"
	"github.com/mumax/3/data"
)

type request struct {
	Mesh             [3]int
	Cell             [3]float64 `json:"cell_m"`
	Gap              float64    `json:"gap_m"`
	Mode             string
	Warmups, Repeats int
	Reserve          int64
	SHA256           string
}

type sample struct {
	Upload   float64 `json:"upload_s"`
	Compute  float64 `json:"compute_s"`
	Download float64 `json:"download_s"`
	Total    float64 `json:"total_s"`
}

type result struct {
	FirstCache cuda.StrayCacheStats `json:"first_cache"`
	Cache      cuda.StrayCacheStats `json:"cache"`
	Device     string               `json:"device"`
	PTX        int                  `json:"ptx_cc"`
	Plan       float64              `json:"plan_s"`
	First      sample               `json:"first"`
	Samples    []sample             `json:"samples"`
	Free       []int64              `json:"free_bytes"`
	Process    *int                 `json:"process_mib"`
	SHA256     string               `json:"sha256"`
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}

// Snapshot with the buffers, cache, plans and context still alive. Some
// driver configurations do not expose per-process usage.
func processMemory() *int {
	out, err := exec.Command("nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
		"--format=csv,noheader,nounits").Output()
	if err == nil {
		for _, line := range strings.Split(string(out), "\n") {
			pid, value, ok := strings.Cut(line, ",")
			if ok && pid == strconv.Itoa(os.Getpid()) {
				if mib, err := strconv.Atoi(strings.TrimSpace(value)); err == nil {
					return &mib
				}
			}
		}
	}
	return nil
}

// Each inner list specifies the outputs of a single StrayConvolution.Exec.
// G and split use the same symmetry reduction as joint.
var modes = map[string][][]int{
	"B":        {{0}},
	"G":        {{1, 2, 3}},
	"joint":    {{0, 1, 2, 3}},
	"split":    {{0}, {1, 2, 3}},
	"separate": {{0}, {1}, {2}, {3}},
}

func main() {
	var req request
	check(json.NewDecoder(os.Stdin).Decode(&req))
	groups := modes[req.Mode]
	if groups == nil || req.Warmups < 1 || req.Repeats < 1 {
		log.Fatal("invalid mode or repetition count")
	}
	n, d := req.Mesh, req.Cell
	host := data.NewSlice(3, n)
	input, err := os.Open("m.f32")
	check(err)
	for _, component := range host.Host() {
		check(binary.Read(input, binary.LittleEndian, component))
	}
	check(input.Close())

	cuda.Init(0)
	r := result{Device: cuda.GPUInfo, PTX: cuda.UseCC}
	snapshot := func() {
		free, _ := cu.MemGetInfo()
		r.Free = append(r.Free, free)
		if free < req.Reserve {
			log.Fatal("VRAM reserve reached")
		}
	}
	snapshot()
	mesh := data.NewMesh(n[0], n[1], n[2], d[0], d[1], d[2])
	start := time.Now()
	conv := cuda.NewStrayConvolution(mesh)
	defer conv.Free()
	cuda.Sync()
	r.Plan = time.Since(start).Seconds()
	m := cuda.NewSlice(3, n)
	defer m.Free()
	plane := [3]int{n[0], n[1], 1}
	var dst, out [4]*data.Slice
	calls := make([][4]*data.Slice, len(groups))
	for i, group := range groups {
		for _, j := range group {
			dst[j] = cuda.NewSlice(3, plane)
			defer dst[j].Free()
			out[j] = data.NewSlice(3, plane)
			calls[i][j] = dst[j]
		}
	}
	cuda.Sync()
	snapshot()
	for i := 0; i < req.Warmups+req.Repeats; i++ {
		cuda.Sync()
		t0 := time.Now()
		data.Copy(m, host)
		cuda.Sync()
		t1 := time.Now()
		for _, planes := range calls {
			conv.Exec(m, req.Gap, planes)
		}
		cuda.Sync()
		t2 := time.Now()
		for j, field := range dst {
			if field != nil {
				data.Copy(out[j], field)
			}
		}
		cuda.Sync()
		t3 := time.Now()
		s := sample{t1.Sub(t0).Seconds(), t2.Sub(t1).Seconds(), t3.Sub(t2).Seconds(), t3.Sub(t0).Seconds()}
		if i == 0 {
			r.First = s
			r.FirstCache = conv.CacheStats()
		}
		if i >= req.Warmups {
			r.Samples = append(r.Samples, s)
		}
		snapshot()
	}
	r.Cache = conv.CacheStats()
	r.Process = processMemory()
	// Verify the actual device input, independently of the Python file hash.
	h := sha256.New()
	data.Copy(host, m)
	for _, component := range host.Host() {
		check(binary.Write(h, binary.LittleEndian, component))
	}
	r.SHA256 = fmt.Sprintf("%x", h.Sum(nil))
	if r.SHA256 != req.SHA256 {
		log.Fatal("M_full changed during transfer or evaluation")
	}
	f, err := os.Create("planes.f32")
	check(err)
	for _, field := range out {
		if field != nil {
			for _, component := range field.Host() {
				check(binary.Write(f, binary.LittleEndian, component))
			}
		}
	}
	check(f.Close())
	check(json.NewEncoder(os.Stdout).Encode(r))
}
