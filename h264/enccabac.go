package h264

import (
	"math"
	"math/bits"
)

// binEncoder is the arithmetic encoder of clause 9.3.4.2. In counting mode it
// only adds up how many bits it would write.
type binEncoder struct {
	low     uint64
	rng     uint32
	queue   int32 // bits in low that are ready, minus eight
	pending int   // bytes of 0xFF that a carry may still change
	out     []byte
	first   bool // the first byte has not been written

	counting bool
	cost     uint32 // in units of 1/256 bit

	state [1024]uint8 // as in the decoder
}

// binCost has the cost of a symbol: index is the state xor the symbol, so that
// even entries are for the likely one.
var binCost = func() (t [128]uint16) {
	for s := range 64 {
		p := 0.5 * math.Pow(0.01875/0.5, float64(s)/63)
		t[2*s] = uint16(math.Round(-256 * math.Log2(1-p)))
		t[2*s+1] = uint16(math.Round(-256 * math.Log2(p)))
	}
	return t
}()

// start begins a slice. Out is what comes before it.
func (e *binEncoder) start(out []byte) {
	e.low, e.rng, e.queue, e.pending, e.out = 0, 510, -9, 0, out
	e.first = true
	e.counting = false
}

func (e *binEncoder) bit(ctx int, b int) {
	p := &e.state[ctx&1023]
	s := *p & 127
	if e.counting {
		e.cost += uint32(binCost[(s^uint8(b))&127])
		if s&1 == uint8(b) {
			*p = afterMPS[s]
		} else {
			*p = afterLPS[s]
		}
		return
	}
	r := uint32(lpsRange[s][e.rng>>6&3])
	e.rng -= r
	if s&1 == uint8(b) {
		*p = afterMPS[s]
		if e.rng >= 256 {
			return
		}
		e.rng <<= 1
		e.low <<= 1
		e.queue++
	} else {
		e.low += uint64(e.rng)
		*p = afterLPS[s]
		n := bits.LeadingZeros32(r) - 23
		e.rng = r << (n & 31)
		e.low <<= n & 63
		e.queue += int32(n)
	}
	if e.queue >= 0 {
		e.put()
	}
}

// put writes the byte on top of low.
func (e *binEncoder) put() {
	v := e.low >> (uint(e.queue+10) & 63)
	e.low &= 1<<(uint(e.queue+10)&63) - 1
	e.queue -= 8
	if v&0xFF == 0xFF && v < 256 {
		e.pending++
		return
	}
	carry := byte(v >> 8)
	if !e.first {
		e.out[len(e.out)-1] += carry
	}
	for ; e.pending > 0; e.pending-- {
		e.out = append(e.out, carry-1)
	}
	e.out = append(e.out, byte(v))
	e.first = false
}

func (e *binEncoder) bypass(b int) {
	if e.counting {
		e.cost += 256
		return
	}
	e.low <<= 1
	if b != 0 {
		e.low += uint64(e.rng)
	}
	if e.queue++; e.queue >= 0 {
		e.put()
	}
}

// bypassBits writes the lowest n bits of v.
func (e *binEncoder) bypassBits(v uint32, n int) {
	if e.counting {
		e.cost += uint32(n) << 8
		return
	}
	for n--; n >= 0; n-- {
		e.bypass(int(v >> n & 1))
	}
}

// end writes end_of_slice_flag. After a set flag it completes the data, with
// the stop bit.
func (e *binEncoder) end(last bool) {
	if e.counting {
		return
	}
	e.rng -= 2
	if !last {
		if e.rng < 256 {
			e.rng <<= 1
			e.low <<= 1
			if e.queue++; e.queue >= 0 {
				e.put()
			}
		}
		return
	}
	e.low += uint64(e.rng)
	e.low <<= 7
	if e.queue += 7; e.queue >= 0 {
		e.put()
	}
	// Three bits of low are left to write. The last is the stop bit, and
	// zeros fill the byte.
	e.low = (e.low&^0x7F | 1<<7) << 3
	if e.queue += 3; e.queue >= 0 {
		e.put()
	}
	if e.queue > -8 {
		e.low <<= uint(-e.queue) & 63
		e.queue = 0
		e.put()
	}
	for ; e.pending > 0; e.pending-- {
		e.out = append(e.out, 0xFF)
	}
}

// residual writes the coefficients of a block, which are in the order of the
// scan. There must be one that is not zero.
func (e *binEncoder) residual(level []int16, cat int) {
	n := len(level)
	last := n - 1
	for level[last] == 0 {
		last--
	}
	sig, lastAt := int(sigOffset[0][cat]), int(lastOffset[0][cat])
	wide := cat == 5
	for i := 0; i < n-1; i++ {
		si, li := i, i
		if wide {
			si, li = int(sigOffset8x8[0][i%63]), int(lastOffset8x8[i%63])
		} else if cat == 3 {
			si = min(i, 2)
			li = si
		}
		if level[i] == 0 {
			e.bit(sig+si, 0)
			continue
		}
		e.bit(sig+si, 1)
		if i == last {
			e.bit(lastAt+li, 1)
			break
		}
		e.bit(lastAt+li, 0)
	}
	base := int(levelOffset[cat])
	ones, large, most := 1, 0, 4
	if cat == 3 {
		most = 3
	}
	for i := last; i >= 0; i-- {
		v := int(level[i])
		if v == 0 {
			continue
		}
		a := max(v, -v)
		if a == 1 {
			e.bit(base+ones, 0)
			if ones > 0 && ones < 4 {
				ones++
			}
		} else {
			e.bit(base+ones, 1)
			ctx := base + 5 + min(large, most)
			for range min(a, 15) - 2 {
				e.bit(ctx, 1)
			}
			if a < 15 {
				e.bit(ctx, 0)
			} else {
				e.escape(uint32(a-15), 0)
			}
			ones = 0
			large++
		}
		e.bypass(int(uint16(v) >> 15))
	}
}

// escape writes the end of a large number: ones that make the suffix longer,
// starting at k bits, then the suffix.
func (e *binEncoder) escape(v uint32, k int) {
	for v >= 1<<k {
		e.bypass(1)
		v -= 1 << k
		k++
	}
	e.bypass(0)
	e.bypassBits(v, k)
}
