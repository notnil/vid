package av1

import (
	"encoding/binary"
	"math/bits"
)

// symDecoder is the AV1 arithmetic decoder. dif holds the inverted window
// with its top 16 bits aligned to rng.
type symDecoder struct {
	dif  uint64
	rng  uint32
	cnt  int32 // valid bits below the top 16
	keep bool  // leave the distributions alone
	data []byte
}

func (s *symDecoder) init(data []byte, disableUpdate bool) {
	*s = symDecoder{rng: 0x8000, cnt: -15, keep: disableUpdate, data: data}
	s.refill()
}

func (s *symDecoder) refill() {
	c := 40 - int(s.cnt) // shift of the next byte
	if len(s.data) >= 8 {
		n := c>>3 + 1
		v := ^binary.BigEndian.Uint64(s.data) >> (64 - 8*n)
		s.dif |= v << (c - 8*(n-1))
		s.data = s.data[n:]
		s.cnt += int32(8 * n)
		return
	}
	for c >= 0 {
		b := byte(0xff)
		if len(s.data) > 0 {
			b = ^s.data[0]
			s.data = s.data[1:]
		}
		s.dif |= uint64(b) << c
		c -= 8
		s.cnt += 8
	}
}

func (s *symDecoder) norm(dif uint64, rng uint32) {
	d := bits.LeadingZeros32(rng << 16)
	s.dif = dif << (d & 63)
	s.rng = rng << (d & 31)
	if s.cnt -= int32(d); s.cnt < 0 {
		s.refill()
	}
}

// split decodes a bit that is 1 for the lower v of the range. There are no
// branches on the bit, as most would be hard to predict.
func (s *symDecoder) split(v uint32) uint32 {
	vw := uint64(v) << 48
	dif, b := bits.Sub64(s.dif, vw, 0)
	dif += vw & -b
	rng := s.rng - v
	rng ^= (rng ^ v) & -uint32(b)
	d := bits.LeadingZeros32(rng << 16)
	s.dif = dif << (d & 63)
	s.rng = rng << (d & 31)
	if s.cnt -= int32(d); s.cnt < 0 {
		s.refill()
	}
	return uint32(b)
}

// bit decodes an equiprobable bit.
func (s *symDecoder) bit() uint32 { return s.split(s.rng>>8<<7 + 4) }

func (s *symDecoder) boolP(f uint32) uint32 { return s.split((s.rng>>8)*(f>>6)>>1 + 4) }

func (s *symDecoder) bool(cdf *[2]uint16) uint32 {
	p, n := uint32(cdf[0]), uint32(cdf[1])
	b := s.boolP(p)
	if !s.keep {
		// The probability moves towards 32768 or 0.
		rate := (4 + n>>4) & 31
		one := -b
		cdf[0] = uint16(p + (((p^one)+b+32768&one)>>rate ^ ^one) - ^one)
		cdf[1] = uint16(n + (n-32)>>31)
	}
	return b
}

// symbol decodes one of n+1 symbols.
func (s *symDecoder) symbol(cdf []uint16, n int) int {
	if n > 3 && hasAVX2 {
		return s.symbolVector(cdf, n)
	}
	return s.symbolScalar(cdf, n)
}

func (s *symDecoder) symbolScalar(cdf []uint16, n int) int {
	cdf = cdf[:n+1]
	c := uint32(s.dif >> 48)
	r := s.rng >> 8
	u, v := s.rng, uint32(0)
	val := 0
	for i, p := range cdf {
		v = r*uint32(p>>6)>>1 + 4*uint32(n-i)
		if c >= v {
			val = i
			break
		}
		u = v
	}
	s.norm(s.dif-uint64(v)<<48, u-v)
	if !s.keep {
		count := cdf[n]
		rate := 4 + count>>4
		if n > 2 {
			rate++
		}
		for i := range cdf[:n] {
			if i < val {
				cdf[i] += (32768 - cdf[i]) >> (rate & 15)
			} else {
				cdf[i] -= cdf[i] >> (rate & 15)
			}
		}
		if count < 32 {
			count++
		}
		cdf[n] = count
	}
	return val
}

// symbol4 decodes one of four symbols.
func (s *symDecoder) symbol4(cdf *[4]uint16) int {
	c := uint32(s.dif >> 48)
	r := s.rng >> 8
	p0, p1, p2 := uint32(cdf[0]), uint32(cdf[1]), uint32(cdf[2])
	v0 := r*(p0>>6)>>1 + 12
	v1 := r*(p1>>6)>>1 + 8
	v2 := r*(p2>>6)>>1 + 4
	n := uint32(cdf[3])
	rate := 5 + n>>4
	if s.keep {
		rate = 31
	} else if n < 32 {
		cdf[3]++
	}
	var val int
	var u, v uint32
	switch {
	case c >= v0:
		u, v = s.rng, v0
		p0 -= p0 >> rate
		p1 -= p1 >> rate
		p2 -= p2 >> rate
	case c >= v1:
		val, u, v = 1, v0, v1
		p0 += (32768 - p0) >> rate
		p1 -= p1 >> rate
		p2 -= p2 >> rate
	case c >= v2:
		val, u, v = 2, v1, v2
		p0 += (32768 - p0) >> rate
		p1 += (32768 - p1) >> rate
		p2 -= p2 >> rate
	default:
		val, u, v = 3, v2, 0
		p0 += (32768 - p0) >> rate
		p1 += (32768 - p1) >> rate
		p2 += (32768 - p2) >> rate
	}
	cdf[0], cdf[1], cdf[2] = uint16(p0), uint16(p1), uint16(p2)
	s.norm(s.dif-uint64(v)<<48, u-v)
	return val
}

// symbol3 decodes one of three symbols.
func (s *symDecoder) symbol3(cdf *[4]uint16) int { return s.symbolScalar(cdf[:], 2) }

// high decodes the part of a coefficient level from 3 up to 15.
func (s *symDecoder) high(cdf *[4]uint16) int {
	tok := 3
	for range 4 {
		v := s.symbol4(cdf)
		tok += v
		if v < 3 {
			break
		}
	}
	return tok
}

func (s *symDecoder) bits(n int) int {
	v := 0
	for ; n > 0; n-- {
		v = v<<1 | int(s.bit())
	}
	return v
}

// uniform decodes a value below n with a truncated binary code.
func (s *symDecoder) uniform(n int) int {
	l := bits.Len(uint(n))
	m := 1<<l - n
	v := s.bits(l - 1)
	if v < m {
		return v
	}
	return v<<1 - m + int(s.bit())
}

func invRecenter(r, v int) int {
	switch {
	case v > r<<1:
		return v
	case v&1 == 0:
		return v>>1 + r
	}
	return r - (v+1)>>1
}

// subexp decodes a value below n that is probably near ref.
func (s *symDecoder) subexp(ref, n, k int) int {
	a := 0
	if s.bit() != 0 {
		if s.bit() != 0 {
			k += int(s.bit()) + 1
		}
		a = 1 << k
	}
	v := s.bits(k) + a
	if ref*2 <= n {
		return invRecenter(ref, v)
	}
	return n - 1 - invRecenter(n-1-ref, v)
}

func (s *symDecoder) golomb() int {
	n := 0
	for s.bit() == 0 {
		if n++; n == 32 {
			break
		}
	}
	v := 1
	for ; n > 0; n-- {
		v = v<<1 | int(s.bit())
	}
	return v - 1
}
