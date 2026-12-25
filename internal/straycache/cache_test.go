package straycache

import (
	"testing"

	"github.com/mumax/3/data"
)

func block(n int) []*data.Slice {
	v := make([]*data.Slice, n)
	for i := range v {
		v[i] = data.NewSlice(1, [3]int{1, 1, 1})
	}
	return v
}

func TestCapacity(t *testing.T) {
	for _, tt := range []struct {
		n     int
		limit string
		want  int
	}{{128, "64", 254}, {256, "64", 63}, {512, "64", 15}, {1024, "64", 3}, {1024, "0", 0}, {1024, "auto", 255}, {1024, "16", 0}} {
		c := New(16*int64(tt.n+1)*int64(tt.n), tt.limit, "", "")
		if got := c.capacity(9<<30, 12<<30); got != tt.want {
			t.Errorf("%d, %s MiB: got %d, want %d", tt.n, tt.limit, got, tt.want)
		}
	}
}

func TestAdmission(t *testing.T) {
	for _, tt := range []struct {
		order  string
		fields int
	}{
		{"layer", 27}, {"field", 63}, {"gradient", 0}, {"", 63},
	} {
		c := New(16*257*256, "64", tt.order, "")
		keys := make([]Key, 15)
		for i := range keys {
			keys[i].I = i
			if i < 6 {
				keys[i].K = -1
			}
		}
		c.Prepare(9<<30, 12<<30, keys, 16, block)
		for pass := 0; pass < 2; pass++ {
			// Six field spectra followed by nine gradient spectra per layer.
			for layer := 0; layer < 16; layer++ {
				for i := 0; i < 15; i++ {
					k := 0
					if i < 6 {
						k = -1
					}
					c.Acquire(Key{Layer: layer, I: i, K: k})
				}
			}
			s := c.Stats()
			if s.Fields != tt.fields || s.Gradients != 63-tt.fields || s.Hits != int64(pass*63) || s.Misses != int64(240+pass*177) {
				t.Errorf("order=%q pass=%d: %+v", tt.order, pass, s)
			}
		}
		c.Clear()
		if c.Stats().Bytes != 0 || len(c.slots) > 0 {
			t.Fatal(c.Stats())
		}
	}
}

func TestPressureAndRelease(t *testing.T) {
	c := New(16*mib, "auto", "field", "")
	g, b := Key{K: 1}, Key{K: -1}
	keys := []Key{g, b}
	c.Prepare(4256*mib, 12<<30, keys, 1, block)
	base, _ := c.Acquire(g)
	interior, _ := c.Acquire(b)
	// Adding the cache back to free must preserve the allocation.
	c.Prepare(4224*mib, 12<<30, keys, 1, block)
	if v, hit := c.Acquire(b); !hit || v != interior {
		t.Fatal("cache oscillated")
	}
	c.Prepare(4208*mib, 12<<30, keys, 1, block)
	if base.Len() != 0 || interior.Len() != 1 || c.Stats().Capacity != 1 {
		t.Fatal(c.Stats())
	}
	if _, hit := c.Acquire(b); hit {
		t.Fatal("stale hit after shrinking")
	}
	if got, _ := c.Acquire(g); got != nil {
		t.Fatal("must stream")
	}
	c.Prepare(3000*mib, 12<<30, keys, 1, block)
	if c.Stats().Bytes != 0 {
		t.Fatal("allocation leaked under pressure")
	}
	c.Prepare(9<<30, 12<<30, keys, 1, block)
	if _, hit := c.Acquire(g); hit {
		t.Fatal("stale hit")
	}
	c.Clear()
	c.Clear()
	c.Prepare(9<<30, 12<<30, []Key{g}, 1, block)
	if _, hit := c.Acquire(g); hit || c.Stats().Capacity != 1 {
		t.Fatal("stale entries after gap change")
	}
}

func TestAllocationFailure(t *testing.T) {
	c := New(16*mib, "auto", "field", "")
	keys := []Key{{}}
	failSecond := func(n int) []*data.Slice {
		if n == 16 {
			return block(n)
		}
		return nil
	}
	c.Prepare(9<<30, 12<<30, keys, 20, failSecond)
	for i := 0; i < 20; i++ {
		v, hit := c.Acquire(Key{Layer: i})
		if hit || (v == nil) != (i >= 16) {
			t.Fatal(i)
		}
	}
	if c.Stats().AllocationFailures != 1 {
		t.Fatal(c.Stats())
	}
	c.Prepare(9<<30, 12<<30, keys, 20, block)
	if v, hit := c.Acquire(Key{Layer: 16}); v == nil || hit {
		t.Fatal("next Exec should retry")
	}
}

func TestChangingOutputs(t *testing.T) {
	c := New(mib, "2", "", "")
	g1, g2, b := Key{K: 0}, Key{K: 1}, Key{K: -1}
	// A derivative-only request may fill the entire cache.
	c.Prepare(9<<30, 12<<30, []Key{g1, g2}, 1, block)
	first, _ := c.Acquire(g1)
	second, _ := c.Acquire(g2)
	if first == nil || second == nil || first == second {
		t.Fatal("expected two distinct derivative slots")
	}
	// A later field request replaces the last derivative, leaving the
	// first intact. A repeated derivative scan must not evict the field.
	c.Prepare(9<<30, 12<<30, []Key{b}, 1, block)
	if slot, hit := c.Acquire(b); hit || slot != second {
		t.Fatal("incorrect victim")
	}
	if slot, hit := c.Acquire(g1); !hit || slot != first {
		t.Fatal("lost retained derivative")
	}
	if slot, hit := c.Acquire(g2); hit || slot != nil {
		t.Fatal("stale derivative or unintended eviction")
	}
	if slot, hit := c.Acquire(b); !hit || slot != second || c.Stats().Replacements != 1 {
		t.Fatal(c.Stats())
	}
}

func TestLimits(t *testing.T) {
	c := New(mib, "auto", "layer", "6144")
	if c.capacity(6144*mib, 12<<30) != 0 {
		t.Fatal("ignored explicit reserve")
	}
	c = New(mib, "auto", "layer", "")
	if c.capacity(2<<30, 2<<30) != 896 {
		t.Fatal(c.Stats())
	}
	if c.capacity(7<<30, 8<<30) != 2944 {
		t.Fatal(c.Stats())
	}
	if c.capacity(9<<30, 12<<30) != 4096 {
		t.Fatal(c.Stats())
	}
	for _, input := range [][3]string{{"-1", "", ""}, {"9x", "", ""}, {"4294967296", "", ""}, {"", "random", ""}, {"", "", "-1"}} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("accepted %v", input)
				}
			}()
			New(mib, input[0], input[1], input[2])
		}()
	}
}

func TestWarmReuse(t *testing.T) {
	c := New(mib, "", "", "")
	keys := []Key{{K: -1}}
	if !c.NeedsCheck(keys, 1) {
		t.Fatal("missing initial check")
	}
	c.Prepare(9<<30, 12<<30, keys, 1, block)
	for i := 0; i < 31; i++ {
		if c.NeedsCheck(keys, 1) {
			t.Fatal("driver query for small resident set")
		}
	}
	if !c.NeedsCheck(keys, 1) {
		t.Fatal("missed periodic check")
	}
	c.Prepare(9<<30, 12<<30, keys, 1, block)
	if !c.NeedsCheck([]Key{{K: 1}}, 1) {
		t.Fatal("unchecked growth")
	}
	c.Clear()
	if !c.NeedsCheck(keys, 1) {
		t.Fatal("missed gap change")
	}
	c.Prepare(9<<30, 12<<30, keys, 65, block)
	if !c.NeedsCheck(keys, 65) {
		t.Fatal("missed large cache check")
	}
	if New(mib, "0", "", "").NeedsCheck(keys, 1) {
		t.Fatal("disabled cache requested memory")
	}
}
