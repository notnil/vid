package h265

import "math/bits"

// bitWriter writes the headers.
type bitWriter struct {
	b    []byte
	free int // bits of the last byte that are not used
}

func (w *bitWriter) bits(v uint32, n int) {
	for n--; n >= 0; n-- {
		if w.free == 0 {
			w.b = append(w.b, 0)
			w.free = 8
		}
		w.free--
		w.b[len(w.b)-1] |= byte(v>>uint(n)&1) << uint(w.free)
	}
}

func (w *bitWriter) flags(v ...bool) {
	for _, f := range v {
		w.bits(b2u(f), 1)
	}
}

func (w *bitWriter) ue(v ...int) {
	for _, x := range v {
		n := bits.Len(uint(x + 1))
		w.bits(0, n-1)
		w.bits(uint32(x+1), n)
	}
}

func (w *bitWriter) se(v int) {
	if v > 0 {
		w.ue(2*v - 1)
	} else {
		w.ue(-2 * v)
	}
}

// end writes the bit that ends a header and fills up the byte.
func (w *bitWriter) end() []byte {
	w.bits(1, 1)
	w.free = 0
	return w.b
}

// appendEscaped inserts a 3 before any byte up to 3 that follows two zeros in
// b.
func appendEscaped(out, b []byte) []byte {
	zeros, from := 0, 0
	for i, c := range b {
		if zeros == 2 && c <= 3 {
			out = append(out, b[from:i]...)
			out = append(out, 3)
			from, zeros = i, 0
		}
		if c == 0 {
			zeros++
		} else {
			zeros = 0
		}
	}
	return append(out, b[from:]...)
}

// recorder collects bins and follows the contexts. The arithmetic coder takes
// the bins later, once the parameters of the filters are known, which come
// first in the stream.
type recorder struct {
	ctx  contexts
	bins []uint32
}

// Kinds of entries among the bins, on top of the value.
const (
	binRaw   = 1 << 31 // the number of bits is in bits 16 to 20
	binEnd   = 1 << 30
	binDelta = 1 << 29 // the next difference of quantization parameters
)

func (r *recorder) bin(ctx int, v uint32) {
	s := r.ctx[ctx]
	r.ctx[ctx] = nextState[s&127][(uint32(s)^v)&1]
	r.bins = append(r.bins, uint32(ctx)<<1|v)
}

// raw records n bits, at most 32, that are as likely set as not.
func (r *recorder) raw(v uint32, n int) {
	if n > 16 {
		r.raw(v>>16, n-16)
		v, n = v&0xFFFF, 16
	}
	if n > 0 {
		r.bins = append(r.bins, binRaw|uint32(n)<<16|v)
	}
}

func (r *recorder) terminate(end bool) { r.bins = append(r.bins, binEnd|b2u(end)) }

// coder is the arithmetic encoder. low holds pend settled bits, which a carry
// can still change, on top of ten that are in use.
type coder struct {
	low  uint64
	rng  uint32
	pend int
	out  []byte
	ctx  contexts
}

func (c *coder) start() {
	c.low, c.rng, c.pend = 0, 510, -1 // the first bit is always zero and left out
}

// play codes what was recorded and returns the differences that are left.
func (c *coder) play(bins []uint32, deltas []int8) []int8 {
	for _, b := range bins {
		switch {
		case b&binRaw != 0:
			c.raw(b&0xFFFF, int(b>>16&31))
		case b&binEnd != 0:
			c.terminate(b&1 != 0)
		case b&binDelta != 0:
			c.delta(int(deltas[0]))
			deltas = deltas[1:]
		default:
			c.bin(int(b>>1), b&1)
		}
	}
	return deltas
}

func (c *coder) bin(ctx int, v uint32) {
	s := c.ctx[ctx]
	miss := (uint32(s) ^ v) & 1
	c.ctx[ctx] = nextState[s&127][miss]
	lps := uint32(rangeLPS[s>>1&63][c.rng>>6&3])
	rng := c.rng - lps
	if miss != 0 {
		c.low += uint64(rng)
		rng = lps
	}
	c.shift(rng, bits.LeadingZeros32(rng)-23)
}

func (c *coder) shift(rng uint32, n int) {
	c.rng = rng << (uint(n) & 31)
	c.low <<= uint(n) & 31
	if c.pend += n; c.pend >= 32 {
		c.settle()
	}
}

func (c *coder) settle() {
	c.pend -= 32
	c.put(c.low>>(uint(10+c.pend)&63), 4)
	c.low &= 1<<(uint(10+c.pend)&63) - 1
}

// put appends the low n bytes of v. The bit above them is a carry.
func (c *coder) put(v uint64, n int) {
	if v>>(8*n) != 0 {
		for i := len(c.out) - 1; ; i-- {
			c.out[i]++
			if c.out[i] != 0 {
				break
			}
		}
	}
	for n--; n >= 0; n-- {
		c.out = append(c.out, byte(v>>(8*n)))
	}
}

func (c *coder) raw(v uint32, n int) {
	c.low <<= uint(n) & 31
	c.low += uint64(c.rng) * uint64(v)
	if c.pend += n; c.pend >= 32 {
		c.settle()
	}
}

func (c *coder) terminate(end bool) {
	c.rng -= 2
	if !end {
		c.shift(c.rng, bits.LeadingZeros32(c.rng)-23)
		return
	}
	c.low += uint64(c.rng)
	c.shift(2, 7)
	// Two more bits and the one that marks the end.
	n := c.pend + 3
	v := c.low>>7 | 1
	pad := -n & 7
	c.put(v<<pad, (n+pad)>>3)
}
