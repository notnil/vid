// Package arith has the arithmetic decoder that VP8 and VP9 share.
package arith

import (
	"encoding/binary"
	"math/bits"
)

// Reader is the arithmetic decoder of RFC 6386, section 7. The bits being
// compared are at the top of Value, of which Count bits have been read from
// Src. The fields are there for loops that keep them in local variables.
type Reader struct {
	Src   []byte
	Pos   int
	Value uint64
	Range uint32
	Count int
}

// Init starts reading.
func (b *Reader) Init(src []byte) {
	*b = Reader{Src: src, Range: 255}
}

// Fill leaves at least 57 bits in value. Past the end of the input the decoder
// sees zeros.
func (b *Reader) Fill() {
	if b.Count > 56 {
		// With 64 bits the shift below would be by zero.
		return
	}
	if b.Pos+8 <= len(b.Src) {
		b.Value |= binary.BigEndian.Uint64(b.Src[b.Pos:]) >> (b.Count & 63)
		n := (64 - b.Count) >> 3
		b.Pos += n
		b.Count += 8 * n
		return
	}
	for b.Count <= 56 {
		if b.Pos < len(b.Src) {
			b.Value |= uint64(b.Src[b.Pos]) << (56 - b.Count)
		}
		b.Pos++
		b.Count += 8
	}
}

// Over reports whether more was consumed than there is.
func (b *Reader) Over() bool { return 8*b.Pos-b.Count > 8*len(b.Src)+16 }

// shifts holds the leading zeros of a byte.
var shifts = func() (t [256]uint8) {
	for i := range t {
		t[i] = uint8(bits.LeadingZeros8(uint8(i)))
	}
	return
}()

// Step decodes one bit. It is kept small enough to be inlined.
func Step(value uint64, rng uint32, count int, prob uint8) (uint64, uint32, int, bool) {
	split := 1 + (rng-1)*uint32(prob)>>8
	bit := value >= uint64(split)<<56
	if bit {
		value -= uint64(split) << 56
		split = rng - split
	}
	s := shifts[uint8(split)]
	return value << (s & 63), split << (s & 31), count - int(s), bit
}

// Normalize moves the state on after a decision by hand.
func Normalize(value uint64, rng uint32, count int) (uint64, uint32, int) {
	s := shifts[uint8(rng)]
	return value << (s & 63), rng << (s & 31), count - int(s)
}

// Bit decodes a bit that is zero with a probability of prob/256.
func (b *Reader) Bit(prob uint8) (v bool) {
	if b.Count < 8 {
		b.Fill()
	}
	b.Value, b.Range, b.Count, v = Step(b.Value, b.Range, b.Count, prob)
	return v
}

// Uint reads n bits, the highest first.
func (b *Reader) Uint(n int) int {
	v := 0
	for range n {
		v <<= 1
		if b.Bit(128) {
			v |= 1
		}
	}
	return v
}

// Flag reads one bit.
func (b *Reader) Flag() bool { return b.Bit(128) }

// Signed reads an optional value of n bits and a sign.
func (b *Reader) Signed(n int) int {
	if !b.Flag() {
		return 0
	}
	v := b.Uint(n)
	if b.Flag() {
		return -v
	}
	return v
}
