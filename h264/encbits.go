package h264

import "math/bits"

// bitWriter writes the headers.
type bitWriter struct {
	b    []byte
	v    uint64
	free int // bits of the last byte that are not used
}

func (w *bitWriter) bits(v uint32, n int) {
	for n > 0 {
		if w.free == 0 {
			w.b = append(w.b, 0)
			w.free = 8
		}
		k := min(n, w.free)
		w.free -= k
		n -= k
		w.b[len(w.b)-1] |= byte(v>>n&(1<<k-1)) << w.free
	}
}

func (w *bitWriter) flag(v bool) {
	if v {
		w.bits(1, 1)
	} else {
		w.bits(0, 1)
	}
}

func (w *bitWriter) ue(v int) {
	n := bits.Len32(uint32(v + 1))
	w.bits(0, n-1)
	w.bits(uint32(v+1), n)
}

func (w *bitWriter) se(v int) {
	if v > 0 {
		w.ue(2*v - 1)
	} else {
		w.ue(-2 * v)
	}
}

// end writes the stop bit.
func (w *bitWriter) end() {
	w.bits(1, 1)
	w.free = 0
}

// appendEscaped appends a NAL unit with emulation prevention.
func appendEscaped(dst, src []byte) []byte {
	zeros, from := 0, 0
	for i, v := range src {
		if zeros >= 2 && v <= 3 {
			dst = append(append(dst, src[from:i]...), 3)
			from, zeros = i, 0
		}
		if v == 0 {
			zeros++
		} else {
			zeros = 0
		}
	}
	return append(dst, src[from:]...)
}
