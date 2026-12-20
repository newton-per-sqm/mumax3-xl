package grainxl

/*
#cgo CXXFLAGS: -std=c++17 -O3
#cgo LDFLAGS: -lstdc++
#include "core.h"
*/
import "C"

import (
    "fmt"
    "unsafe"
)

// Every array passed to C contains plain numbers only. C retains no pointers.
type Grid struct {
    N [3]int
    D [3]float64
}

func (g Grid) length() int {
    n := 1
    for _, v := range g.N {
        if v < 1 || v > 2147483647/n { panic("GrainXL: bad grid size") }
        n *= v
    }
    return n
}

func ptr(a []float32, n int) *C.float {
    if len(a) != n { panic("GrainXL: inconsistent component length") }
    return (*C.float)(unsafe.Pointer(&a[0]))
}

func check(code C.int) {
    switch code {
    case 0:
        return
    case 1:
        panic("GrainXL: invalid mesh, data, gap or external position")
    case 2:
        panic("GrainXL: more grains than active cells or columns")
    case 3:
        panic("GrainXL: memory allocation failed")
    default:
        panic(fmt.Sprintf("GrainXL: status %d", code))
    }
}

func (g Grid) Grains(fill []float32, dim, count, seed int) []uint32 {
    n, d, length := g.N, g.D, g.length()
    if count < 1 || count > 1<<24 { panic("GrainXL: count must be 1..16777216") }
    ids := make([]uint32, length)
    check(C.gx_grains(C.int(n[0]), C.int(n[1]), C.int(n[2]),
        C.double(d[0]), C.double(d[1]), C.double(d[2]), ptr(fill, length),
        C.int(dim), C.int(count), C.uint64_t(seed),
        (*C.uint32_t)(unsafe.Pointer(&ids[0]))))
    return ids
}

func (g Grid) Plane(m [][]float32, gap float64, b [][]float32) {
    n, d, length := g.N, g.D, g.length()
    area := n[0]*n[1]
    check(C.gx_plane(C.int(n[0]), C.int(n[1]), C.int(n[2]),
        C.double(d[0]), C.double(d[1]), C.double(d[2]),
        ptr(m[0],length), ptr(m[1],length), ptr(m[2],length), C.double(gap),
        ptr(b[0],area), ptr(b[1],area), ptr(b[2],area)))
}

func (g Grid) Point(m [][]float32, x, y, z float64) [3]float64 {
    n, d, length := g.N, g.D, g.length()
    var b [3]float64
    check(C.gx_point(C.int(n[0]), C.int(n[1]), C.int(n[2]),
        C.double(d[0]), C.double(d[1]), C.double(d[2]),
        ptr(m[0],length), ptr(m[1],length), ptr(m[2],length),
        C.double(x), C.double(y), C.double(z), (*C.double)(unsafe.Pointer(&b[0]))))
    return b
}
