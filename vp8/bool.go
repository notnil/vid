package vp8

import (
	"encoding/binary"
	"math/bits"
)

// boolReader is the arithmetic decoder of section 7. The bits being compared
// are at the top of value, of which count bits have been read from src.
type boolReader struct {
	src   []byte
	p     int
	value uint64
	rng   uint32
	count int
}

func (b *boolReader) init(src []byte) {
	*b = boolReader{src: src, rng: 255}
}

// fill leaves at least 57 bits in value. Past the end of the input the decoder
// sees zeros.
func (b *boolReader) fill() {
	if b.p+8 <= len(b.src) {
		b.value |= binary.BigEndian.Uint64(b.src[b.p:]) >> (b.count & 63)
		n := (64 - b.count) >> 3
		b.p += n
		b.count += 8 * n
		return
	}
	for b.count <= 56 {
		if b.p < len(b.src) {
			b.value |= uint64(b.src[b.p]) << (56 - b.count)
		}
		b.p++
		b.count += 8
	}
}

// over reports whether more was consumed than there is.
func (b *boolReader) over() bool { return 8*b.p-b.count > 8*len(b.src)+16 }

// shifts holds the leading zeros of a byte.
var shifts = func() (t [256]uint8) {
	for i := range t {
		t[i] = uint8(bits.LeadingZeros8(uint8(i)))
	}
	return
}()

// step decodes one bit. It is kept small enough to be inlined.
func step(value uint64, rng uint32, count int, prob uint8) (uint64, uint32, int, bool) {
	split := 1 + (rng-1)*uint32(prob)>>8
	bit := value >= uint64(split)<<56
	if bit {
		value -= uint64(split) << 56
		split = rng - split
	}
	s := shifts[uint8(split)]
	return value << (s & 63), split << (s & 31), count - int(s), bit
}

func normalize(value uint64, rng uint32, count int) (uint64, uint32, int) {
	s := shifts[uint8(rng)]
	return value << (s & 63), rng << (s & 31), count - int(s)
}

func (b *boolReader) bit(prob uint8) (v bool) {
	if b.count < 8 {
		b.fill()
	}
	b.value, b.rng, b.count, v = step(b.value, b.rng, b.count, prob)
	return v
}

func (b *boolReader) uint(n int) int {
	v := 0
	for range n {
		v <<= 1
		if b.bit(128) {
			v |= 1
		}
	}
	return v
}

func (b *boolReader) flag() bool { return b.bit(128) }

// signed reads an optional value of n bits and a sign.
func (b *boolReader) signed(n int) int {
	if !b.flag() {
		return 0
	}
	v := b.uint(n)
	if b.flag() {
		return -v
	}
	return v
}
