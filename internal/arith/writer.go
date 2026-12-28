package arith

import "math/bits"

// Writer is the arithmetic encoder that matches Reader.
type Writer struct {
	rng   uint32 // the range minus one
	value uint32
	run   int // pending bytes of 0xFF, which a carry may still change
	nb    int
	Buf   []byte // the output so far
}

// Reset starts a new output in the memory of the last one.
func (w *Writer) Reset() { *w = Writer{rng: 254, nb: -8, Buf: w.Buf[:0]} }

// Bit writes a decision that is false with a probability of prob/256, and
// returns it.
func (w *Writer) Bit(b bool, prob uint8) bool {
	split := w.rng * uint32(prob) >> 8
	if b {
		w.value += split + 1
		w.rng -= split + 1
	} else {
		w.rng = split
	}
	if w.rng < 127 {
		s := bits.LeadingZeros8(uint8(w.rng + 1))
		w.rng = (w.rng+1)<<s - 1
		w.value <<= s
		w.nb += s
		if w.nb > 0 {
			w.flush()
		}
	}
	return b
}

func (w *Writer) flush() {
	s := 8 + w.nb
	v := w.value >> s
	w.value -= v << s
	w.nb -= 8
	if v&0xFF == 0xFF {
		w.run++
		return
	}
	carry := v&0x100 != 0
	if carry && len(w.Buf) > 0 {
		w.Buf[len(w.Buf)-1]++
	}
	fill := byte(0xFF)
	if carry {
		fill = 0
	}
	for ; w.run > 0; w.run-- {
		w.Buf = append(w.Buf, fill)
	}
	w.Buf = append(w.Buf, byte(v))
}

// Uint writes a value of n bits, the highest first.
func (w *Writer) Uint(v, n int) {
	for n--; n >= 0; n-- {
		w.Bit(v>>n&1 == 1, 128)
	}
}

// Flag writes one bit.
func (w *Writer) Flag(b bool) bool { return w.Bit(b, 128) }

// Signed writes an optional value of n bits and a sign.
func (w *Writer) Signed(v, n int) {
	if w.Flag(v != 0) {
		w.Uint(max(v, -v), n)
		w.Flag(v < 0)
	}
}

// Finish writes what is left and returns the output.
func (w *Writer) Finish() []byte {
	w.Uint(0, 9-w.nb)
	w.nb = 0
	w.flush()
	return w.Buf
}
