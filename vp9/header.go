package vp9

import (
	"fmt"

	"github.com/notnil/vid"
)

func broken(reason string) error { return &vid.FormatError{Format: "vp9", Reason: reason} }

func unsupported(what string) error { return fmt.Errorf("vp9: %s: %w", what, vid.ErrUnsupported) }

// bitReader reads the first header. Past the end it returns zeros.
type bitReader struct {
	b   []byte
	pos int
}

func (r *bitReader) flag() bool { return r.uint(1) != 0 }

func (r *bitReader) uint(n int) (v int) {
	for range n {
		v <<= 1
		if i := r.pos >> 3; i < len(r.b) {
			v |= int(r.b[i]>>(7-r.pos&7)) & 1
		}
		r.pos++
	}
	return v
}

// signed reads a value of n bits and a sign.
func (r *bitReader) signed(n int) int {
	v := r.uint(n)
	if r.flag() {
		return -v
	}
	return v
}

// format is how samples are stored.
type format struct {
	depth    int
	ssx, ssy int // chroma is smaller by these shifts
}

// References of a block.
const (
	refNone  = -1
	refIntra = 0
	refLast  = 1
	refGold  = 2
	refAlt   = 3
)

const switchable = 4 // each block has its own interpolation filter

const maxSegments = 8

// Features of segments.
const (
	segQuant = iota
	segLevel
	segRef
	segSkip
	nFeatures
)

type segmentation struct {
	on, update, temporal, absolute bool

	tree   [7]uint8
	pred   [3]uint8
	mask   [maxSegments]uint8
	values [maxSegments][nFeatures]int16
}

func (s *segmentation) has(seg uint8, feature int) bool {
	return s.on && s.mask[seg&7]>>feature&1 != 0
}

type loopFilter struct {
	level, sharpness int
	useDelta         bool
	refDelta         [4]int
	modeDelta        [2]int
}

// header is the uncompressed header of a frame.
type header struct {
	key       bool
	intraOnly bool
	show      bool
	resilient bool
	reset     int
	refresh   int    // a bit for each slot
	refs      [3]int // slots
	bias      [4]bool
	fine      bool // motion vectors of an eighth of a sample
	filter    uint8
	keep      bool // the probabilities
	parallel  bool // they do not depend on what the frame contains
	context   int

	quant    int
	deltas   [3]int // of luma DC, chroma DC and chroma AC
	lossless bool

	logCols, logRows int
	size             int // of the compressed header
	start            int // where it begins

	w, h int
	format
	loop loopFilter
	seg  segmentation
}

func (h *header) intra() bool { return h.key || h.intraOnly }

func readFormat(r *bitReader, profile int) (f format, err error) {
	f.depth = 8
	if profile >= 2 {
		f.depth = 10
		if r.flag() {
			f.depth = 12
		}
	}
	const rgb = 7
	if space := r.uint(3); space != rgb {
		r.flag() // the range of values
		f.ssx, f.ssy = 1, 1
		if profile&1 != 0 {
			f.ssx, f.ssy = r.uint(1), r.uint(1)
			if f.ssx+f.ssy == 2 || r.flag() {
				return f, broken("bad subsampling")
			}
		}
		return f, nil
	}
	if profile&1 == 0 || r.flag() {
		return f, broken("RGB in a profile without it")
	}
	return f, nil
}

func (l *loopFilter) read(r *bitReader) {
	l.level = r.uint(6)
	l.sharpness = r.uint(3)
	l.useDelta = r.flag()
	if !l.useDelta || !r.flag() {
		return
	}
	for i := range l.refDelta {
		if r.flag() {
			l.refDelta[i] = r.signed(6)
		}
	}
	for i := range l.modeDelta {
		if r.flag() {
			l.modeDelta[i] = r.signed(6)
		}
	}
}

func (s *segmentation) read(r *bitReader) {
	s.update = false
	s.on = r.flag()
	if !s.on {
		return
	}
	prob := func(there bool) uint8 {
		if there && r.flag() {
			return uint8(r.uint(8))
		}
		return 255
	}
	if s.update = r.flag(); s.update {
		for i := range s.tree {
			s.tree[i] = prob(true)
		}
		s.temporal = r.flag()
		for i := range s.pred {
			s.pred[i] = prob(s.temporal)
		}
	}
	if !r.flag() {
		return
	}
	s.absolute = r.flag()
	s.mask, s.values = [maxSegments]uint8{}, [maxSegments][nFeatures]int16{}
	for i := range s.mask {
		for f := range nFeatures {
			if !r.flag() {
				continue
			}
			s.mask[i] |= 1 << f
			v := min(r.uint([nFeatures]int{8, 6, 2, 0}[f]), [nFeatures]int{255, 63, 3, 0}[f])
			if f <= segLevel && r.flag() {
				v = -v
			}
			s.values[i][f] = int16(v)
		}
	}
}

// index returns the quantizer of a segment.
func (h *header) index(seg int) int {
	if !h.seg.has(uint8(seg), segQuant) {
		return h.quant
	}
	v := int(h.seg.values[seg][segQuant])
	if !h.seg.absolute {
		v += h.quant
	}
	return min(max(v, 0), 255)
}

// steps returns the quantizer steps of a segment, for luma and chroma.
func (h *header) steps(seg int) (s [2][2]int32) {
	dc := [3]*[256]int16{&dcSteps8, &dcSteps10, &dcSteps12}[(h.depth-8)/2]
	ac := [3]*[256]int16{&acSteps8, &acSteps10, &acSteps12}[(h.depth-8)/2]
	q := h.index(seg)
	at := func(delta int) int { return min(max(q+delta, 0), 255) }
	return [2][2]int32{{int32(dc[at(h.deltas[0])]), int32(ac[q])}, {int32(dc[at(h.deltas[1])]), int32(ac[at(h.deltas[2])])}}
}

// levels returns the strengths of the loop filter for blocks of a segment, by
// reference and by whether they move.
func (h *header) levels(seg int) (out [4][2]uint8) {
	l := &h.loop
	level := l.level
	if h.seg.has(uint8(seg), segLevel) {
		level = int(h.seg.values[seg][segLevel])
		if !h.seg.absolute {
			level += l.level
		}
		level = min(max(level, 0), 63)
	}
	for ref := range out {
		for moves := range out[ref] {
			v := level
			if l.useDelta {
				d := l.refDelta[ref]
				if ref > refIntra {
					d += l.modeDelta[moves]
				}
				v = min(max(v+d<<(l.level>>5), 0), 63)
			}
			out[ref][moves] = uint8(v)
		}
	}
	return out
}

// tileStart returns the first unit of 8 samples of a row or column of tiles.
func tileStart(i, units, log int) int {
	return min(i*((units+7)>>3)>>log<<3, units)
}

// splitSuperframe calls fn for the frames of a packet.
func splitSuperframe(b []byte, fn func(b []byte, last bool) error) error {
	if len(b) == 0 {
		return broken("an empty packet")
	}
	mark := b[len(b)-1]
	if mark&0xE0 == 0xC0 {
		n, size := int(mark&7)+1, int(mark>>3&3)+1
		total := 2 + n*size
		if len(b) < total || b[len(b)-total] != mark {
			return broken("bad index of a superframe")
		}
		index := b[len(b)-total+1:]
		b = b[:len(b)-total]
		for i := range n {
			v := 0
			for j := range size {
				v |= int(index[i*size+j]) << (8 * j)
			}
			if v < 0 || v > len(b) {
				return broken("a frame is larger than its superframe")
			}
			if v > 0 {
				if err := fn(b[:v], i == n-1); err != nil {
					return err
				}
			}
			b = b[v:]
		}
		return nil
	}
	return fn(b, true)
}
