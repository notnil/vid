package vp8

import (
	"fmt"

	"github.com/notnil/vid"
	"github.com/notnil/vid/internal/arith"
)

func broken(format string, args ...any) error {
	return &vid.FormatError{Format: "vp8", Reason: fmt.Sprintf(format, args...)}
}

// Reference pictures.
const (
	refIntra = iota
	refLast
	refGolden
	refAlt
)

// probs are the probabilities that carry over from frame to frame.
type probs struct {
	tokens  tokenProbs
	vectors vectorProbs
	y       [4]uint8
	uv      [3]uint8
}

// segments are the settings by segment.
type segments struct {
	on, update bool
	relative   bool
	quant      [4]int
	filter     [4]int
	probs      [3]uint8
}

// header has what the decoding of a picture needs from its header, and what
// carries over from the one before.
type header struct {
	key, show bool
	bilinear  bool
	whole     bool // vectors for chroma have no fraction

	seg    segments
	probs  probs
	quants [4]quant

	simple    bool
	level     int
	sharpness int
	useDelta  bool
	refDelta  [4]int
	modeDelta [4]int
	filters   [4][4][4]filterParam // by segment, reference and kind of mode

	refresh [4]bool // by reference
	copies  [4]int  // the reference to copy to one that is not refreshed
	flip    [4]bool // vectors to this reference have the opposite sign

	useSkip   bool
	skipProb  uint8
	interProb uint8
	otherProb uint8 // of references that are not the last picture
	altProb   uint8
}

type quant struct{ y1, y2, uv [2]int32 }

type filterParam struct {
	limit, ilimit, hev uint8 // limit is 0 when the filter is off
	inner              bool
}

// info is the start of a frame, before the first partition.
type info struct {
	key, show bool
	version   int
	first     int // size of the first partition
	w, h      int // of key frames
	size      int
}

func parseInfo(b []byte) (f info, err error) {
	if len(b) < 3 {
		return f, broken("frame is too short")
	}
	f = info{key: b[0]&1 == 0, version: int(b[0] >> 1 & 7), show: b[0]&0x10 != 0,
		first: int(b[0])>>5 | int(b[1])<<3 | int(b[2])<<11, size: 3}
	if f.version > 3 {
		return f, broken("version %d", f.version)
	}
	if !f.key {
		return f, nil
	}
	if len(b) < 10 {
		return f, broken("frame is too short")
	}
	if b[3] != 0x9D || b[4] != 0x01 || b[5] != 0x2A {
		return f, broken("bad start code")
	}
	f.w, f.h = int(b[6])|int(b[7]&0x3F)<<8, int(b[8])|int(b[9]&0x3F)<<8
	if f.w == 0 || f.h == 0 {
		return f, broken("empty picture")
	}
	f.size = 10
	return f, nil
}

// parse reads the header of a frame and finds its partitions. b is what
// follows the start. It returns the probabilities for the next frame.
func (h *header) parse(f *info, b []byte, first *arith.Reader, parts *[8]arith.Reader) (count int, next *probs, damaged bool, err error) {
	h.key, h.show = f.key, f.show
	h.bilinear, h.whole = f.version > 0, f.version == 3
	n := min(f.first, len(b))
	damaged = n < f.first
	first.Init(b[:n])
	b = b[n:]
	r := first
	if h.key {
		r.Flag() // color space
		r.Flag() // whether samples can be out of range
		h.seg = segments{relative: true}
		h.refDelta, h.modeDelta, h.flip = [4]int{}, [4]int{}, [4]bool{}
		h.probs = probs{tokens: defaultProbs, vectors: defaultVectors, y: defaultYModes, uv: defaultUVModes}
	}
	s := &h.seg
	s.update = false
	if s.on = r.Flag(); s.on {
		s.update = r.Flag()
		if r.Flag() {
			s.relative = !r.Flag()
			for i := range s.quant {
				s.quant[i] = r.Signed(7)
			}
			for i := range s.filter {
				s.filter[i] = r.Signed(6)
			}
		}
		if s.update {
			for i := range s.probs {
				s.probs[i] = 255
				if r.Flag() {
					s.probs[i] = uint8(r.Uint(8))
				}
			}
		}
	}
	h.simple = r.Flag()
	h.level = r.Uint(6)
	h.sharpness = r.Uint(3)
	if h.useDelta = r.Flag(); h.useDelta && r.Flag() {
		for _, t := range [2]*[4]int{&h.refDelta, &h.modeDelta} {
			for i := range t {
				if r.Flag() {
					t[i] = r.Uint(6)
					if r.Flag() {
						t[i] = -t[i]
					}
				}
			}
		}
	}
	h.filterParams()

	count = 1 << r.Uint(2)
	sizes := 3 * (count - 1)
	if len(b) < sizes {
		return 0, nil, true, broken("partitions are missing")
	}
	data := b[sizes:]
	for i := range count {
		n := len(data)
		if i < count-1 {
			if n = int(b[3*i]) | int(b[3*i+1])<<8 | int(b[3*i+2])<<16; n > len(data) {
				n, damaged = len(data), true
			}
		}
		parts[i].Init(data[:n])
		data = data[n:]
	}

	base := r.Uint(7)
	y1dc, y2dc, y2ac, uvdc, uvac := r.Signed(4), r.Signed(4), r.Signed(4), r.Signed(4), r.Signed(4)
	for i := range h.quants {
		q := base
		if s.on {
			q = s.quant[i]
			if s.relative {
				q += base
			}
		}
		h.quants[i] = newQuant(min(max(q, 0), 127), y1dc, y2dc, y2ac, uvdc, uvac)
	}

	h.refresh, h.copies = [4]bool{refLast: true, refGolden: true, refAlt: true}, [4]int{}
	if !h.key {
		h.refresh[refGolden], h.refresh[refAlt] = r.Flag(), r.Flag()
		if !h.refresh[refGolden] {
			h.copies[refGolden] = [4]int{0, refLast, refAlt, 0}[r.Uint(2)]
		}
		if !h.refresh[refAlt] {
			h.copies[refAlt] = [4]int{0, refLast, refGolden, 0}[r.Uint(2)]
		}
		h.flip[refGolden], h.flip[refAlt] = r.Flag(), r.Flag()
	}
	if !r.Flag() {
		// The changes that follow are for this frame alone.
		p := h.probs
		next = &p
	}
	if !h.key {
		h.refresh[refLast] = r.Flag()
	}
	for i := range h.probs.tokens {
		for j := range h.probs.tokens[i] {
			for k := range h.probs.tokens[i][j] {
				for l := range h.probs.tokens[i][j][k] {
					if r.Bit(updateProbs[i][j][k][l]) {
						h.probs.tokens[i][j][k][l] = uint8(r.Uint(8))
					}
				}
			}
		}
	}
	h.skipProb = 0
	if h.useSkip = r.Flag(); h.useSkip {
		h.skipProb = uint8(r.Uint(8))
	}
	if !h.key {
		h.interProb, h.otherProb, h.altProb = uint8(r.Uint(8)), uint8(r.Uint(8)), uint8(r.Uint(8))
		if r.Flag() {
			for i := range h.probs.y {
				h.probs.y[i] = uint8(r.Uint(8))
			}
		}
		if r.Flag() {
			for i := range h.probs.uv {
				h.probs.uv[i] = uint8(r.Uint(8))
			}
		}
		for i := range h.probs.vectors {
			for j := range h.probs.vectors[i] {
				if r.Bit(updateVectors[i][j]) {
					h.probs.vectors[i][j] = uint8(max(r.Uint(7)<<1, 1))
				}
			}
		}
	}
	if r.Over() {
		return 0, nil, true, broken("header is cut off")
	}
	return count, next, damaged, nil
}

func newQuant(q, y1dc, y2dc, y2ac, uvdc, uvac int) quant {
	at := func(t *[128]uint16, i, hi int) int32 { return int32(t[min(max(i, 0), hi)]) }
	return quant{
		y1: [2]int32{at(&dcSteps, q+y1dc, 127), at(&acSteps, q, 127)},
		y2: [2]int32{2 * at(&dcSteps, q+y2dc, 127), max(8, at(&acSteps, q+y2ac, 127)*155/100)},
		// The chroma step stops at 132, the value at index 117.
		uv: [2]int32{at(&dcSteps, q+uvdc, 117), at(&acSteps, q+uvac, 127)},
	}
}

// Kinds of modes for the strength of the loop filter. Intra modes use the
// first two.
const (
	kindBlocks = iota // a mode or vector for each block
	kindZero
	kindMotion
	kindSplit
)

// filterParams works out the strength of the loop filter for all kinds of
// macroblocks.
func (h *header) filterParams() {
	for s := range h.filters {
		base := h.level
		if h.seg.on {
			base = h.seg.filter[s]
			if h.seg.relative {
				base += h.level
			}
			base = min(max(base, 0), 63)
		}
		for ref := range h.filters[s] {
			for kind := range h.filters[s][ref] {
				level := base
				if h.useDelta {
					level += h.refDelta[ref]
					if ref != refIntra || kind == kindBlocks {
						level += h.modeDelta[kind]
					}
				}
				f := newFilterParam(level, h.sharpness, h.key)
				f.inner = kind == kindSplit || ref == refIntra && kind == kindBlocks
				h.filters[s][ref][kind] = f
			}
		}
	}
}

func newFilterParam(level, sharpness int, key bool) (f filterParam) {
	level = min(level, 63)
	if level <= 0 {
		return f
	}
	il := level
	if sharpness > 0 {
		il >>= 1
		if sharpness > 4 {
			il >>= 1
		}
		il = min(il, 9-sharpness)
	}
	il = max(il, 1)
	f.ilimit = uint8(il)
	f.limit = uint8(2*level + il)
	switch {
	case level >= 40:
		f.hev = 2
	case level >= 15:
		f.hev = 1
	}
	if !key && level >= 20 {
		f.hev++
	}
	return f
}
