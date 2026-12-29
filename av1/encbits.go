package av1

import (
	"encoding/binary"
	"math/bits"
	"unsafe"
)

// bitWriter writes headers.
type bitWriter struct {
	b []byte
	n int
}

func (w *bitWriter) uint(v, n int) {
	for n--; n >= 0; n-- {
		if w.n&7 == 0 {
			w.b = append(w.b, 0)
		}
		w.b[len(w.b)-1] |= byte(v>>n&1) << (7 - w.n&7)
		w.n++
	}
}

func (w *bitWriter) flag(b bool) bool {
	w.uint(b2i(b), 1)
	return b
}

// signed writes a value that is often zero.
func (w *bitWriter) delta(v, n int) {
	if w.flag(v != 0) {
		w.uint(v&(1<<n-1), n)
	}
}

// finish adds the bit that ends some units, and zeros up to a whole byte.
func (w *bitWriter) finish() {
	w.uint(1, 1)
	w.n = (w.n + 7) &^ 7
}

// appendUnit adds an OBU.
func appendUnit(out []byte, typ int, data ...[]byte) []byte {
	n := 0
	for _, d := range data {
		n += len(d)
	}
	out = append(out, byte(typ<<3|2))
	out = binary.AppendUvarint(out, uint64(n))
	for _, d := range data {
		out = append(out, d...)
	}
	return out
}

// symEncoder is the AV1 arithmetic encoder. Bytes can still change while a carry
// is possible, which put resolves at once.
type symEncoder struct {
	low uint64
	rng uint32
	cnt int32
	out []byte
}

func (e *symEncoder) reset() { *e = symEncoder{rng: 0x8000, cnt: -9, out: e.out[:0]} }

// put appends a byte that may have a carry above it.
func (e *symEncoder) put(v uint32) {
	if v > 0xFF {
		for i := len(e.out) - 1; i >= 0; i-- {
			e.out[i]++
			if e.out[i] != 0 {
				break
			}
		}
	}
	e.out = append(e.out, byte(v))
}

func (e *symEncoder) norm(low uint64, rng uint32) {
	d := int32(bits.LeadingZeros16(uint16(rng)))
	e.low = low << (d & 63)
	e.rng = rng << (d & 31)
	e.cnt += d
	for e.cnt >= 0 {
		// The window holds 25+cnt bits.
		c := uint(e.cnt+16) & 63
		e.put(uint32(e.low >> c))
		e.low &= 1<<c - 1
		e.cnt -= 8
	}
}

func (e *symEncoder) finish() []byte {
	const m = 0x3fff
	v := (e.low+m)&^m | (m + 1)
	for s := e.cnt + 10; s > 0; s -= 8 {
		c := uint(s+6) & 63
		e.put(uint32(v >> c))
		v &= 1<<c - 1
	}
	return e.out
}

func (e *symEncoder) bool(p uint32, v bool) {
	s := (e.rng>>8)*(p>>6)>>1 + 4
	if v {
		e.norm(e.low+uint64(e.rng-s), s)
	} else {
		e.norm(e.low, e.rng-s)
	}
}

func (e *symEncoder) bits(v uint32, n int) {
	for n--; n >= 0; n-- {
		e.bool(1<<14, v>>n&1 != 0)
	}
}

// symbol encodes one of n+1 symbols.
func (e *symEncoder) symbol(cdf []uint16, n, val int) {
	r := e.rng >> 8
	u, v := e.rng, uint32(0)
	if val > 0 {
		u = r*uint32(cdf[val-1]>>6)>>1 + 4*uint32(n-val+1)
	}
	if val < n {
		v = r*uint32(cdf[val]>>6)>>1 + 4*uint32(n-val)
	}
	e.norm(e.low+uint64(e.rng-u), u-v)
}

// adapt moves a distribution of n+1 symbols towards one of them.
func adapt(cdf []uint16, n, val int) {
	if n == 3 {
		c := (*[4]uint16)(cdf)
		q := adapt4(uint64(c[0])|uint64(c[1])<<16|uint64(c[2])<<32|uint64(c[3])<<48, val)
		c[0], c[1], c[2], c[3] = uint16(q), uint16(q>>16), uint16(q>>32), uint16(q>>48)
		return
	}
	cdf = cdf[:n+1]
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
		cdf[n]++
	}
}

// A tape records symbols, so that they can be written once the filters are
// known, and with the state that the symbols before them leave. An entry has
// the symbol in the lowest four bits, one less than the number of symbols in
// the next four, the kind in two more, and above that the distribution by its
// place in cdfs.
type tape []uint32

const (
	tapeSymbol = iota << 8
	tapeBits   // the value is above the kind, the number of bits where that of symbols is
	tapeSplit  // whether to split at the edge of the picture; for the number see edgeP
	tapeMark   // something that is chosen later goes here
	tapeKinds  = 3 << 8
	tapeShift  = 10
)

// Marks.
const (
	markFilter = iota
	markRestore
)

const cdfValues = int(unsafe.Sizeof(cdfs{}) / 2)

func (c *cdfs) values() *[cdfValues]uint16 { return (*[cdfValues]uint16)(unsafe.Pointer(c)) }

// taper records symbols and adapts the distributions at once.
type taper struct {
	tape
	cdf *cdfs
}

func (t *taper) symbol(cdf []uint16, n, val int) {
	at := (uintptr(unsafe.Pointer(&cdf[0])) - uintptr(unsafe.Pointer(t.cdf))) / 2
	t.tape = append(t.tape, uint32(at)<<tapeShift|uint32(n&15)<<4|uint32(val&15))
	adapt(cdf, n, val)
}

func (t *taper) bool(cdf *[2]uint16, v bool) { t.symbol(cdf[:], 1, b2i(v)) }

func (t *taper) bits(v, n int) {
	for n > 15 {
		n -= 15
		t.tape = append(t.tape, uint32(v>>n&0x7fff)<<tapeShift|tapeBits|15<<4)
	}
	if n > 0 {
		t.tape = append(t.tape, uint32(v&(1<<n-1))<<tapeShift|tapeBits|uint32(n)<<4)
	}
}

func (t *taper) golomb(v int) {
	v++
	n := bits.Len(uint(v)) - 1
	t.bits(0, n)
	t.bits(v, n+1)
}

func (t *taper) mark(kind, at int) {
	t.tape = append(t.tape, uint32(at)<<tapeShift|tapeMark|uint32(kind))
}

// edgeP returns the probability of a split where only one half of a region of
// the given level is in the picture.
func edgeP(cdf []uint16, fitsH bool, bl int) (p uint32) {
	if fitsH {
		p = uint32(cdf[partitionV-1]) - uint32(cdf[partitionTTopSplit]) + uint32(cdf[partitionTLeftSplit-1])
		if bl != bl128x128 {
			p += uint32(cdf[partitionV4-1]) - uint32(cdf[partitionTRightSplit])
		}
		return p
	}
	p = uint32(cdf[partitionH-1]) - uint32(cdf[partitionH]) +
		uint32(cdf[partitionSplit-1]) - uint32(cdf[partitionTLeftSplit])
	if bl != bl128x128 {
		p += uint32(cdf[partitionH4-1]) - uint32(cdf[partitionH4])
	}
	return p
}

func (t *taper) split(cdf *[16]uint16, fitsH bool, bl int, v bool) {
	at := (uintptr(unsafe.Pointer(cdf)) - uintptr(unsafe.Pointer(t.cdf))) / 2
	t.tape = append(t.tape, uint32(at)<<tapeShift|tapeSplit|uint32(bl<<1|b2i(fitsH))<<4|uint32(b2i(v)))
}

// play writes the symbols of a tape. fill writes what belongs to marks.
func (e *symEncoder) play(t tape, c *cdfs, fill func(kind, at int)) {
	all := c.values()
	for _, v := range t {
		at, n, val := int(v>>tapeShift), int(v>>4&15), int(v&15)
		switch v & tapeKinds {
		case tapeSymbol:
			cdf := all[at : at+n+1]
			e.symbol(cdf, n, val)
			adapt(cdf, n, val)
		case tapeBits:
			e.bits(uint32(at), n)
		case tapeSplit:
			e.bool(edgeP(all[at:at+16], n&1 != 0, n>>1), val != 0)
		default:
			fill(val, at)
		}
	}
}

// uniform writes a value below n with a truncated binary code.
func (e *symEncoder) uniform(v, n int) {
	l := bits.Len(uint(n))
	m := 1<<l - n
	if v < m {
		e.bits(uint32(v), l-1)
		return
	}
	e.bits(uint32((v+m)>>1), l-1)
	e.bits(uint32((v+m)&1), 1)
}

func recenter(r, v int) int {
	switch {
	case v > 2*r:
		return v
	case v >= r:
		return (v - r) << 1
	}
	return (r-v)<<1 - 1
}

// subexp is the counterpart of that of the decoder.
func (e *symEncoder) subexp(v, ref, n, k int) {
	if 2*ref <= n {
		v = recenter(ref, v)
	} else {
		v = recenter(n-1-ref, n-1-v)
	}
	if v < 1<<k {
		e.bits(0, 1)
		e.bits(uint32(v), k)
		return
	}
	e.bits(1, 1)
	switch {
	case v < 2<<k:
		e.bits(0, 1)
		e.bits(uint32(v-1<<k), k)
	case v < 4<<k:
		e.bits(2, 2)
		e.bits(uint32(v-2<<k), k+1)
	default:
		e.bits(3, 2)
		e.bits(uint32(v-4<<k), k+2)
	}
}
