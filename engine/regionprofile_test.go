package engine

import (
	"os"
	"strconv"
	"testing"
	"unsafe"

	"github.com/mumax/3/cuda"
)

func TestGrainXLRegionProfile(t *testing.T) {
	bits := cuda.RegionBits
	if want := os.Getenv("EXPECT_REGION_BITS"); want != "" && want != strconv.Itoa(bits) {
		t.Fatalf("built %d bits, want %s", bits, want)
	}
	size := unsafe.Sizeof(regionID(0))
	if (bits == 8 && size != 1) || (bits != 8 && size != 2) {
		t.Fatalf("unexpected storage width %d", size)
	}
	last := NREGION - 1
	ids := make([]regionID, NREGION)
	for i := range ids {
		ids[i] = checkedRegion(i)
	}
	grid := reshapeRegions(ids, [3]int{16, NREGION / 16, 1})
	for i := range ids {
		if int(grid[0][i/16][i%16]) != i {
			t.Fatalf("ID %d truncated", i)
		}
	}
	if symmidx(last, last) != len(lex2.lut)-1 || symmidx(last, 1) != symmidx(1, last) {
		t.Fatal("bad upper limit for exchange index")
	}
	if len(lex2.lut) != NREGION*(NREGION+1)/2 {
		t.Fatal("incorrect exchange table size")
	}
	// A real region-wise parameter and exchange table, without GPU access.
	Msat.Set(8e5)
	Aex.Set(1e-11)
	defer Msat.Set(0)
	defer Aex.Set(0)
	Msat.SetRegionValueGo(last, 1e6)
	if Msat.GetRegion(last) != 1e6 || Msat.GetRegion(last-1) != 8e5 || (last > 255 && Msat.GetRegion(255) != 8e5) {
		t.Fatal("material alias")
	}
	lex2.setScale(0, last, 0)
	defer lex2.setScale(0, last, 1)
	lex2.update()
	if lex2.lut[symmidx(0, last)] != 0 || lex2.lut[symmidx(0, 1)] <= 0 {
		t.Fatal("exchange pair alias")
	}
	t.Logf("%d regions, %d bytes/cell, %d bytes per coupling table", NREGION, size, len(lex2.lut)*4)
}

func TestGrainXLRejectOutOfRange(t *testing.T) {
	for _, id := range []int{-1, NREGION, 65536} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("accepted invalid region %d", id)
				}
			}()
			checkedRegion(id)
		}()
	}
}

func TestGrainXLParameterBounds(t *testing.T) {
	for _, id := range []int{-2, NREGION, 65536} {
		for _, fn := range []func(){
			func() { Msat.SetRegionValueGo(id, 1) },
			func() { Msat.GetRegion(id) },
			func() { AnisU.SetRegionFn(id, func() [3]float64 { return [3]float64{1} }) },
		} {
			func() {
				defer func() {
					if _, ok := recover().(UserErr); !ok {
						t.Errorf("expected a material index error for %d", id)
					}
				}()
				fn()
			}()
		}
	}
}
