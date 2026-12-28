package h264

import (
	"bytes"
	"encoding/binary"
	"math/bits"
)

// bitReader reads the payload of a NAL unit without emulation prevention
// bytes. Reads past the end give zeros, which over reports.
type bitReader struct {
	data []byte
	pos  int // in bits
}

// peek returns the next 32 bits.
func (r *bitReader) peek() uint32 {
	i := r.pos >> 3
	if i+8 <= len(r.data) {
		return uint32(binary.BigEndian.Uint64(r.data[i:]) << (r.pos & 7) >> 32)
	}
	var v uint64
	for k := range 8 {
		v <<= 8
		if i+k < len(r.data) {
			v |= uint64(r.data[i+k])
		}
	}
	return uint32(v << (r.pos & 7) >> 32)
}

// bits reads up to 32 bits.
func (r *bitReader) bits(n int) uint32 {
	v := uint32(uint64(r.peek()) >> (32 - n))
	r.pos += n
	return v
}

func (r *bitReader) flag() bool { return r.bits(1) != 0 }

// ue reads an unsigned Exp-Golomb code. Codes of more than 32 bits, which no
// syntax element needs, give the largest value.
func (r *bitReader) ue() uint32 {
	v := r.peek()
	if n := bits.LeadingZeros32(v); n < 16 {
		r.pos += 2*n + 1
		return v>>(31-2*n) - 1
	} else if n < 32 {
		r.pos += n
		return uint32(uint64(r.bits(n+1)) - 1)
	}
	r.pos += 65
	return 1<<32 - 1
}

func (r *bitReader) se() int32 {
	v := r.ue()
	if v&1 != 0 {
		return int32(v>>1) + 1
	}
	return -int32(v >> 1)
}

func (r *bitReader) over() bool { return r.pos > 8*len(r.data) }

// more reports if there is data before the trailing bits.
func (r *bitReader) more() bool {
	n := len(r.data)
	for n > 0 && r.data[n-1] == 0 {
		n--
	}
	return n > 0 && r.pos < 8*n-1-bits.TrailingZeros8(r.data[n-1])
}

// unescape appends the payload of a NAL unit without the emulation prevention
// bytes to dst.
func unescape(dst, src []byte) []byte {
	for {
		i := bytes.Index(src, []byte{0, 0, 3})
		if i < 0 {
			return append(dst, src...)
		}
		dst = append(dst, src[:i+2]...)
		src = src[i+3:]
	}
}

// nextNAL splits the first NAL unit off a byte stream with start codes. It
// returns nil at the end.
func nextNAL(b []byte) (nal, rest []byte) {
	i := bytes.Index(b, []byte{0, 0, 1})
	if i < 0 {
		return nil, nil
	}
	b = b[i+3:]
	n, from := len(b), 0
	for {
		j := bytes.Index(b[from:], []byte{0, 0})
		if j < 0 {
			break
		}
		j += from
		k := j + 2
		for k < len(b) && b[k] == 0 {
			k++
		}
		if k == len(b) || b[k] == 1 {
			n = j
			break
		}
		from = k
	}
	return b[:n:n], b[n:]
}
