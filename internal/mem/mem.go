// Package mem recycles large scratch buffers between calls.
package mem

import (
	"math"
	"math/bits"
	"sync"
)

// Pool hands out slices of T. Buffers are kept in sync.Pools by size, sixteen
// for each power of two, so the garbage collector frees what is not used again.
type Pool[T any] struct {
	classes [16 * 28]sync.Pool
	heads   sync.Pool // spare slice headers, so that Put does not allocate
}

// Smaller slices are not worth keeping.
const smallest = 16

// class is the largest class whose size is at most n.
func class(n int) int {
	l := bits.Len32(uint32(n)) - 5
	return 16*l + n>>l&15
}

func size(class int) int { return (16 + class&15) << (class >> 4) }

// Get returns a slice of n values that may hold data from an earlier use.
func (p *Pool[T]) Get(n int) []T {
	if n < smallest || n > math.MaxInt32 {
		return make([]T, n)
	}
	c := class(n)
	if size(c) < n {
		c++
	}
	if c >= len(p.classes) {
		return make([]T, n)
	}
	// Take something up to half as big again before making a new one.
	for i := c; i < min(c+9, len(p.classes)); i++ {
		if h, _ := p.classes[i].Get().(*[]T); h != nil {
			s := *h
			*h = nil
			p.heads.Put(h)
			return s[:n]
		}
	}
	return make([]T, n, size(c))
}

// Zeroed is Get with all values cleared.
func (p *Pool[T]) Zeroed(n int) []T {
	s := p.Get(n)
	clear(s)
	return s
}

// Put takes back a slice that nothing refers to any more. It is fine if the
// slice does not come from Get.
func (p *Pool[T]) Put(s []T) {
	if cap(s) < smallest || cap(s) > math.MaxInt32 {
		return
	}
	h, _ := p.heads.Get().(*[]T)
	if h == nil {
		h = new([]T)
	}
	*h = s[:0]
	p.classes[class(cap(s))].Put(h)
}

// Pools shared by all the codecs. Only types without pointers belong here.
var (
	Bytes   Pool[byte]
	Int8    Pool[int8]
	Int16   Pool[int16]
	Uint16  Pool[uint16]
	Int32   Pool[int32]
	Uint32  Pool[uint32]
	Uint64  Pool[uint64]
	Float32 Pool[float32]
)
