package h264

import (
	"encoding/binary"
	"math/bits"
)

// cabac is the arithmetic decoder of clause 9.3. Value holds the offset of the
// standard with extra bits below it; count says how many.
type cabac struct {
	value uint64
	rng   uint32
	count int32
	data  []byte
	pos   int
	state [1024]uint8 // twice the state index, plus the likely symbol
}

// next combines the range of the less probable symbol with the state after
// each symbol: lps[state][range bits], then the transitions.
var (
	lpsRange [128][4]uint8
	afterMPS [128]uint8
	afterLPS [128]uint8
)

func init() {
	for s := range 64 {
		for m := range 2 {
			i := 2*s + m
			lpsRange[i] = rangeLPS[s]
			afterMPS[i] = uint8(2*min(s+1, 62) + m)
			if s == 63 {
				afterMPS[i] = uint8(i)
			}
			t := m
			if s == 0 {
				t = 1 - m
			}
			afterLPS[i] = uint8(2*int(nextLPS[s]) + t)
		}
	}
}

func (c *cabac) init(data []byte) {
	c.data, c.pos = data, 0
	c.rng = 510
	c.value, c.count = 0, -9
	c.refill()
}

func (c *cabac) contexts(table, qp int) {
	t := &contextInit[table]
	qp = min(max(qp, 0), 51)
	for i := range c.state {
		v := min(max(int(t[2*i])*qp>>4+int(t[2*i+1]), 1), 126)
		if v <= 63 {
			c.state[i] = uint8(63-v) << 1
		} else {
			c.state[i] = uint8(v-64)<<1 | 1
		}
	}
}

func (c *cabac) refill() {
	if c.pos+4 <= len(c.data) {
		c.value = c.value<<32 | uint64(binary.BigEndian.Uint32(c.data[c.pos:]))
	} else {
		var v uint64
		for k := range 4 {
			v <<= 8
			if c.pos+k < len(c.data) {
				v |= uint64(c.data[c.pos+k])
			}
		}
		c.value = c.value<<32 | v
	}
	c.pos += 4
	c.count += 32
}

// over reports if much more was read than there is.
func (c *cabac) over() bool { return c.pos > len(c.data)+12 }

func (c *cabac) bit(ctx int) int {
	p := &c.state[ctx&1023]
	s := *p & 127
	r := uint32(lpsRange[s][c.rng>>6&3])
	m := c.rng - r
	if c.count < 8 {
		c.refill()
	}
	scaled := uint64(m) << (c.count & 63)
	if c.value < scaled {
		*p = afterMPS[s]
		n := (m >> 8) ^ 1
		c.rng = m << (n & 1)
		c.count -= int32(n)
		return int(s & 1)
	}
	c.value -= scaled
	*p = afterLPS[s]
	n := int32(bits.LeadingZeros32(r)) - 23
	c.rng = r << (n & 31)
	c.count -= n
	return int(s&1) ^ 1
}

func (c *cabac) bypass() int {
	if c.count < 8 {
		c.refill()
	}
	c.count--
	scaled := uint64(c.rng) << (c.count & 63)
	if c.value >= scaled {
		c.value -= scaled
		return 1
	}
	return 0
}

// end decodes end_of_slice_flag and the like.
func (c *cabac) end() bool {
	if c.count < 8 {
		c.refill()
	}
	c.rng -= 2
	if c.value >= uint64(c.rng)<<(c.count&63) {
		return true
	}
	n := (c.rng >> 8) ^ 1
	c.rng <<= n & 1
	c.count -= int32(n)
	return false
}

// raw returns the position of the byte after the terminating bin, where the
// samples of an I_PCM macroblock start.
func (c *cabac) raw() int {
	// Of the nine bits of the offset, the encoder wrote two after the bin and
	// the shift by seven that follows it.
	return c.pos - int(c.count)/8
}

// residual decodes the coefficients of one block. Coefficients go to
// out[scan[i]], scaled by quant if it is not nil, with 1<<shift as the unit.
// The first coefficient is number first of the scan. It returns their count.
func (c *cabac) residual(out []int32, scan []uint8, quant []int32, shift uint, field, cat int) int {
	value, rng, count := c.value, c.rng, c.count
	data, pos := c.data, c.pos
	state := &c.state
	n := len(scan)
	sig, last := int(sigOffset[field&1][cat]), int(lastOffset[field&1][cat])
	var where [64]uint8
	found := 0
	wide := cat == 5 || cat == 9 || cat == 13
	sig8 := &sigOffset8x8[field&1]

	i := 0
	for ; i < n-1; i++ {
		si, li := i, i
		if wide {
			si, li = int(sig8[i%63]), int(lastOffset8x8[i%63])
		} else if cat == 3 {
			si = min(i/(n>>2), 2)
			li = si
		}
		// Two decisions at most: at most 14 bits.
		if count < 16 {
			c.value, c.pos, c.count = value, pos, count
			c.refill()
			value, pos, count = c.value, c.pos, c.count
		}
		p := &state[(sig+si)&1023]
		s := *p & 127
		r := uint32(lpsRange[s][rng>>6&3])
		rng -= r
		scaled := uint64(rng) << (count & 63)
		var bit uint8
		if value < scaled {
			*p = afterMPS[s]
			k := (rng >> 8) ^ 1
			rng <<= k & 1
			count -= int32(k)
			bit = s & 1
		} else {
			value -= scaled
			*p = afterLPS[s]
			k := int32(bits.LeadingZeros32(r)) - 23
			rng = r << (k & 31)
			count -= k
			bit = s&1 ^ 1
		}
		if bit == 0 {
			continue
		}
		where[found&63] = uint8(i)
		found++
		p = &state[(last+li)&1023]
		s = *p & 127
		r = uint32(lpsRange[s][rng>>6&3])
		rng -= r
		scaled = uint64(rng) << (count & 63)
		if value < scaled {
			*p = afterMPS[s]
			k := (rng >> 8) ^ 1
			rng <<= k & 1
			count -= int32(k)
			bit = s & 1
		} else {
			value -= scaled
			*p = afterLPS[s]
			k := int32(bits.LeadingZeros32(r)) - 23
			rng = r << (k & 31)
			count -= k
			bit = s&1 ^ 1
		}
		if bit != 0 {
			break
		}
	}
	if i == n-1 {
		where[found&63] = uint8(i)
		found++
	}
	c.value, c.rng, c.count, c.data, c.pos = value, rng, count, data, pos

	base := int(levelOffset[cat])
	ones, large := 1, 0 // ones is the context of the first bin
	most := 4
	if cat == 3 {
		most = 3
	}
	for k := found - 1; k >= 0; k-- {
		at := int(scan[where[k&63]])
		level := int32(1)
		if c.bit(base+ones) != 0 {
			ctx := base + 5 + min(large, most)
			level = 2
			for level < 15 && c.bit(ctx) != 0 {
				level++
			}
			if level == 15 {
				e := 0
				for e < 24 && c.bypass() != 0 {
					level += 1 << e
					e++
				}
				for e > 0 {
					e--
					level += int32(c.bypass() << e)
				}
			}
			ones = 0
			large++
		} else if ones > 0 && ones < 4 {
			ones++
		}
		if c.bypass() != 0 {
			level = -level
		}
		if quant != nil {
			level = (level*quant[at] + 1<<(shift-1)) >> shift
		}
		out[at] = level
	}
	return found
}
