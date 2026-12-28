package h265

import (
	"bytes"
	"encoding/binary"
)

// unescape appends the payload of a NAL unit without its emulation prevention
// bytes to dst.
func unescape(dst, b []byte) []byte {
	for {
		i := bytes.Index(b, []byte{0, 0, 3})
		if i < 0 {
			return append(dst, b...)
		}
		dst = append(dst, b[:i+2]...)
		b = b[i+3:]
	}
}

// bitReader reads headers. Past the end it returns zeros and sets over.
type bitReader struct {
	b    []byte
	pos  int
	over bool
}

func (r *bitReader) bit() bool { return r.bits(1) != 0 }

func (r *bitReader) bits(n int) int {
	if n > 32 || r.pos+n > 8*len(r.b) {
		r.over = true
		r.pos = 8 * len(r.b)
		return 0
	}
	if n == 0 {
		return 0
	}
	var w [8]byte
	copy(w[:], r.b[r.pos>>3:])
	v := binary.BigEndian.Uint64(w[:]) << uint(r.pos&7) >> uint(64-n)
	r.pos += n
	return int(v)
}

func (r *bitReader) skip(n int) {
	r.pos += n
	if r.pos > 8*len(r.b) {
		r.over = true
		r.pos = 8 * len(r.b)
	}
}

// ue reads an unsigned Exp-Golomb code. Codes that need more than 32 bits
// count as running over.
func (r *bitReader) ue() int {
	n := 0
	for !r.bit() {
		n++
		if n > 31 || r.over {
			r.over = true
			return 0
		}
	}
	return 1<<n - 1 + r.bits(n)
}

func (r *bitReader) se() int {
	v := r.ue()
	if v&1 != 0 {
		return (v + 1) >> 1
	}
	return -(v >> 1)
}

// upTo reads a ue that must not exceed limit.
func (r *bitReader) upTo(limit int) int {
	v := r.ue()
	if v > limit {
		r.over = true
		return 0
	}
	return v
}

// within reads an se that must lie in [lo, hi].
func (r *bitReader) within(lo, hi int) int {
	v := r.se()
	if v < lo || v > hi {
		r.over = true
		return 0
	}
	return v
}

func b2u(v bool) uint32 {
	if v {
		return 1
	}
	return 0
}
