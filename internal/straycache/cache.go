// Package straycache manages the optional, single-height FFT spectra. It has
// no driver dependency so capacity and replacement can be tested on a CPU.
package straycache

import (
	"fmt"
	"strconv"

	"github.com/mumax/3/data"
)

const mib int64 = 1 << 20

// Key identifies a canonical field (K < 0) or gradient kernel on one layer.
type Key struct{ Layer, I, J, K int }

type Stats struct {
	Capacity, Fields, Gradients                    int
	Bytes                                          int64
	Hits, Misses, Replacements, AllocationFailures int64
}

// Cache is owned by a single convolution on one CUDA stream.
type Cache struct {
	entryBytes, limit, reserve int64
	order                      string
	slots                      map[Key]*data.Slice
	low                        []Key
	seen                       map[Key]bool
	storage, bases             []*data.Slice
	reuses                     int
	stats                      Stats
}

// New parses the configuration once per plan. Explicit limits are also
// subject to the live memory guard, including the legacy 64 MiB setting.
func New(entryBytes int64, limit, order, reserve string) *Cache {
	if entryBytes <= 0 {
		panic("invalid spectrum size")
	}
	c := &Cache{entryBytes: entryBytes, slots: make(map[Key]*data.Slice), seen: make(map[Key]bool)}
	c.limit = 4096 * mib
	if limit != "" && limit != "auto" {
		c.limit = parseMiB("MUMAX3_STRAY_CACHE_MIB", limit)
	}
	if reserve != "" {
		c.reserve = parseMiB("MUMAX3_STRAY_RESERVE_MIB", reserve)
	}
	if order == "" {
		order = "field"
	}
	switch order {
	case "layer", "field", "gradient":
		c.order = order
	default:
		panic("MUMAX3_STRAY_CACHE_ORDER must be layer, field or gradient")
	}
	return c
}

func parseMiB(name, value string) int64 {
	n, err := strconv.ParseUint(value, 10, 32)
	if err != nil {
		panic(fmt.Sprintf("%s: invalid MiB value %q", name, value))
	}
	return int64(n) * mib
}

// capacity runs after allocating mandatory work buffers. Count our own
// resident spectra as reclaimable, otherwise successive calls oscillate.
func (c *Cache) capacity(free, total int64) int {
	available := min(total, free+int64(len(c.storage))*c.entryBytes)
	reserve := max(c.reserve, min(4096*mib, total/2))
	budget := max(int64(0), min(c.limit, available/2, available-reserve-128*mib))
	return int(budget / c.entryBytes)
}

// NeedsCheck avoids an expensive driver query on small, fully resident calls.
// Always recheck before growth, on large caches and at least every 32 calls.
func (c *Cache) NeedsCheck(keys []Key, layers int) bool {
	if c.limit == 0 {
		return false
	}
	if c.reuses >= 31 || len(c.storage) != len(c.seen)*layers || c.Stats().Bytes > 64*mib {
		return true
	}
	for _, k := range keys {
		if !c.seen[k] {
			return true
		}
	}
	c.reuses++
	return false
}

// Prepare reserves at most one slot per distinct kernel and layer requested
// at this gap. Chunking reduces driver allocation rounding. Only the first
// view of each chunk owns memory. On pressure, release whole chunks before
// repopulating, never an interior pointer.
func (c *Cache) Prepare(free, total int64, keys []Key, layers int, alloc func(int) []*data.Slice) {
	c.reuses = 0
	limit := c.capacity(free, total)
	if limit < len(c.storage) {
		c.Clear()
	}
	for _, key := range keys {
		c.seen[key] = true
	}
	target := min(limit, len(c.seen)*layers)
	for len(c.storage) < target {
		count := min(target-len(c.storage), max(1, int(256*mib/c.entryBytes)))
		block := alloc(count)
		if block == nil {
			// Stream misses through scratch and retry growth next call.
			c.stats.AllocationFailures++
			break
		}
		c.bases = append(c.bases, block[0])
		c.storage = append(c.storage, block...)
	}
}

// Acquire returns a hit, a slot to fill or nil to stream through scratch.
// Repurposing a slot is safe because all uses are ordered on stream 0.
func (c *Cache) Acquire(key Key) (*data.Slice, bool) {
	if slot := c.slots[key]; slot != nil {
		c.stats.Hits++
		return slot, true
	}
	c.stats.Misses++
	high := (c.order == "field" && key.K < 0) || (c.order == "gradient" && key.K >= 0)
	var slot *data.Slice
	if len(c.slots) < len(c.storage) {
		slot = c.storage[len(c.slots)]
	} else if high && len(c.low) != 0 {
		// Never cycle equal-priority entries during a scan larger than
		// the budget. Replace the most recent low-priority entry first.
		last := len(c.low) - 1
		victim := c.low[last]
		c.low = c.low[:last]
		slot = c.slots[victim]
		delete(c.slots, victim)
		if victim.K < 0 {
			c.stats.Fields--
		}
		c.stats.Replacements++
	}
	if slot != nil {
		c.slots[key] = slot
		if !high {
			c.low = append(c.low, key)
		}
		if key.K < 0 {
			c.stats.Fields++
		}
	}
	return slot, false
}

// Clear releases all device allocations but retains cumulative counters.
func (c *Cache) Clear() {
	for _, base := range c.bases {
		base.Free()
	}
	c.storage, c.bases, c.low = nil, nil, nil
	clear(c.slots)
	clear(c.seen)
	c.stats.Fields = 0
	c.reuses = 0
}

func (c *Cache) Stats() Stats {
	s := c.stats
	s.Gradients = len(c.slots) - s.Fields
	s.Capacity = len(c.storage)
	s.Bytes = int64(s.Capacity) * c.entryBytes
	return s
}
