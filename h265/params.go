package h265

import (
	"fmt"
	"image"
	"time"

	"github.com/notnil/vid"
)

func broken(reason string) error { return &vid.FormatError{Format: "h265", Reason: reason} }

func unsupported(what string) error { return fmt.Errorf("h265: %s: %w", what, vid.ErrUnsupported) }

// scalingList holds the quantization matrices by transform size and matrix
// index, with the lists of the larger sizes at eight by eight.
type scalingList struct {
	list [4][6][64]uint8
	dc   [4][6]uint8
}

// matrices are the scaling factors of every transform size and matrix index
// in raster order.
type matrices [4][6][]uint8

// refSet is a short term reference picture set: the distances in output order
// to pictures that are kept.
type refSet struct {
	before, count int // earlier pictures come first, the closest at the front
	delta         [16]int32
	used          [16]bool // by the current picture, or else by later ones
}

// sps is a sequence parameter set.
type sps struct {
	chroma     int // 0 monochrome, 1 4:2:0, 2 4:2:2, 3 4:4:4
	separate   bool
	subX, subY int // log2 of the chroma subsampling
	w, h       int
	crop       image.Rectangle // in luma samples
	depth      [2]int          // of luma and chroma samples
	pocBits    int

	// The decoded picture buffer that the stream needs.
	buffering, reorder, latency int

	minCb, ctb, minTb, maxTb int    // log2 sizes
	maxDepth                 [2]int // of the transform tree, for inter and intra
	ctbW, ctbH               int    // picture size in coding tree blocks

	lists *matrices // nil for flat scaling
	amp   bool
	sao   bool

	pcm            bool
	pcmDepth       [2]int
	pcmMin, pcmMax int
	pcmNoFilter    bool

	refSets  []refSet
	longTerm bool
	longPOC  []int
	longUsed []bool
	temporal bool

	strongSmoothing bool

	// Range extensions.
	skipRotation, skipContext, implicitRdpcm, explicitRdpcm bool
	extended, noSmoothing, highPrecision                    bool
	riceAdaptation, bypassAlign                             bool

	timing time.Duration // of a frame, or zero
}

// pps is a picture parameter set.
type pps struct {
	sps *sps

	dependentSlices, outputFlag, signHiding  bool
	extraBits                                int
	cabacInit                                bool
	refs                                     [2]int
	initQP                                   int
	constrainedIntra                         bool
	transformSkip                            bool
	maxSkip                                  int // log2 size
	cuDelta                                  bool
	deltaDepth                               int
	qpOffset                                 [3]int
	sliceQPOffsets, bypass, tiles, wavefront bool
	weighted, biWeighted                     bool
	colBd, rowBd                             []int // tile boundaries in coding tree blocks
	acrossTiles, acrossSlices                bool
	deblockOverride, noDeblock               bool
	beta, tc                                 int // offsets
	lists                                    *matrices
	listChanges                              bool
	mergeLevel                               int
	headerExtension                          bool

	crossComponent bool
	chromaOffsets  bool
	chromaDepth    int
	chromaOffset   [][3]int
	saoShift       [2]int
	toTile, toRast []int32 // coding tree block address conversions
	tileOf         []int32 // tile of a raster address
}

// arrayType is the chroma format as far as decoding is concerned.
func (s *sps) arrayType() int {
	if s.separate {
		return 0
	}
	return s.chroma
}

func (r *bitReader) profile(subLayers int) {
	r.skip(88) // profile and constraint flags
	r.skip(8)
	if subLayers == 0 {
		return
	}
	n := 0
	for range subLayers {
		if r.bit() {
			n += 88
		}
		if r.bit() {
			n += 8
		}
	}
	r.skip(2 * (8 - subLayers))
	r.skip(n)
}

// parseSPS returns a sequence parameter set and its number.
func parseSPS(b []byte) (int, *sps, error) {
	r := &bitReader{b: b}
	s := &sps{}
	r.bits(4)
	layers := r.bits(3)
	r.bit()
	r.profile(layers)
	id := r.upTo(15)
	s.chroma = r.upTo(3)
	if s.chroma == 3 {
		s.separate = r.bit()
	}
	if s.chroma == 1 || s.chroma == 2 {
		s.subX = 1
	}
	if s.chroma == 1 {
		s.subY = 1
	}
	s.w, s.h = r.upTo(1<<16), r.upTo(1<<16)
	s.crop = image.Rect(0, 0, s.w, s.h)
	if r.bit() {
		s.crop.Min.X = r.upTo(s.w) << s.subX
		s.crop.Max.X -= r.upTo(s.w) << s.subX
		s.crop.Min.Y = r.upTo(s.h) << s.subY
		s.crop.Max.Y -= r.upTo(s.h) << s.subY
	}
	if s.crop.Min.X >= s.crop.Max.X || s.crop.Min.Y >= s.crop.Max.Y {
		return 0, nil, broken("picture size")
	}
	if int64(s.w)*int64(s.h) > 1<<28 {
		return 0, nil, unsupported("pictures of more than 268 million samples")
	}
	s.depth[0], s.depth[1] = 8+r.upTo(8), 8+r.upTo(8)
	if s.arrayType() == 0 {
		s.depth[1] = s.depth[0]
	}
	s.pocBits = 4 + r.upTo(12)
	first := layers
	if r.bit() {
		first = 0
	}
	for ; first <= layers; first++ {
		s.buffering, s.reorder, s.latency = 1+r.upTo(15), r.upTo(15), r.ue()
		if s.latency > 0 {
			s.latency += s.reorder - 1
		}
	}
	s.minCb = 3 + r.upTo(3)
	s.ctb = s.minCb + r.upTo(3)
	s.minTb = 2 + r.upTo(3)
	s.maxTb = s.minTb + r.upTo(3)
	s.maxDepth[0], s.maxDepth[1] = r.upTo(4), r.upTo(4)
	if r.over || s.ctb < 4 || s.ctb > 6 || s.minTb >= s.minCb || s.maxTb > min(s.ctb, 5) ||
		(s.w|s.h)&(1<<s.minCb-1) != 0 {
		return 0, nil, broken("sequence parameter set")
	}
	s.ctbW, s.ctbH = (s.w+1<<s.ctb-1)>>s.ctb, (s.h+1<<s.ctb-1)>>s.ctb
	if r.bit() {
		l := defaultLists()
		if r.bit() {
			l.parse(r, s.chroma)
		}
		s.lists = l.expand()
	}
	s.amp = r.bit()
	s.sao = r.bit()
	if s.pcm = r.bit(); s.pcm {
		s.pcmDepth = [2]int{1 + r.bits(4), 1 + r.bits(4)}
		s.pcmMin = 3 + r.upTo(2)
		s.pcmMax = s.pcmMin + r.upTo(2)
		s.pcmNoFilter = r.bit()
		if s.pcmDepth[0] > s.depth[0] || s.pcmDepth[1] > s.depth[1] && s.arrayType() != 0 || s.pcmMax > min(s.ctb, 5) {
			return 0, nil, broken("sequence parameter set")
		}
	}
	n := r.upTo(64)
	for i := range n {
		s.refSets = append(s.refSets, r.refSet(i, n, s.refSets))
		if r.over {
			return 0, nil, broken("reference picture sets")
		}
	}
	if s.longTerm = r.bit(); s.longTerm {
		for range r.upTo(32) {
			s.longPOC = append(s.longPOC, r.bits(s.pocBits))
			s.longUsed = append(s.longUsed, r.bit())
		}
	}
	s.temporal = r.bit()
	s.strongSmoothing = r.bit()
	if r.bit() {
		s.usability(r, layers)
	}
	if r.bit() {
		ranged, other := r.bit(), r.bits(3)
		r.bits(4)
		if other&1 != 0 {
			return 0, nil, unsupported("screen content coding")
		}
		if ranged {
			s.skipRotation, s.skipContext = r.bit(), r.bit()
			s.implicitRdpcm, s.explicitRdpcm = r.bit(), r.bit()
			s.extended, s.noSmoothing = r.bit(), r.bit()
			s.highPrecision = r.bit()
			s.riceAdaptation, s.bypassAlign = r.bit(), r.bit()
		}
	}
	if r.over {
		return 0, nil, broken("sequence parameter set")
	}
	return id, s, nil
}

// refSet reads short term reference picture set i. The one in a slice header
// follows the count sets of the sequence.
func (r *bitReader) refSet(i, count int, sets []refSet) (s refSet) {
	if i > 0 && r.bit() {
		back := 1
		if i == count {
			back += r.ue()
		}
		if back > i {
			r.over = true
			return s
		}
		negative := r.bit()
		shift := int32(r.upTo(1<<15-1) + 1)
		if negative {
			shift = -shift
		}
		from := &sets[i-back]
		var used, keep [17]bool
		for j := range from.count + 1 {
			used[j] = r.bit()
			keep[j] = used[j] || r.bit()
		}
		add := func(j int, d int32) {
			if keep[j] && s.count < 16 {
				s.delta[s.count], s.used[s.count] = d, used[j]
				s.count++
			}
		}
		for j := from.count - 1; j >= from.before; j-- {
			if d := from.delta[j] + shift; d < 0 {
				add(j, d)
			}
		}
		if shift < 0 {
			add(from.count, shift)
		}
		for j := range from.before {
			if d := from.delta[j] + shift; d < 0 {
				add(j, d)
			}
		}
		s.before = s.count
		for j := from.before - 1; j >= 0; j-- {
			if d := from.delta[j] + shift; d > 0 {
				add(j, d)
			}
		}
		if shift > 0 {
			add(from.count, shift)
		}
		for j := from.before; j < from.count; j++ {
			if d := from.delta[j] + shift; d > 0 {
				add(j, d)
			}
		}
		return s
	}
	s.before = r.upTo(16)
	s.count = s.before + r.upTo(16-s.before)
	d := int32(0)
	for j := range s.count {
		if j == s.before {
			d = 0
		}
		step := int32(r.upTo(1<<15-1) + 1)
		if j < s.before {
			step = -step
		}
		d += step
		s.delta[j], s.used[j] = d, r.bit()
	}
	return s
}

// usability reads the video usability information for the frame rate.
func (s *sps) usability(r *bitReader, layers int) {
	if r.bit() && r.bits(8) == 255 {
		r.bits(32)
	}
	if r.bit() {
		r.bit()
	}
	if r.bit() {
		r.bits(4)
		if r.bit() {
			r.bits(24)
		}
	}
	if r.bit() {
		r.ue()
		r.ue()
	}
	r.bits(3)
	if r.bit() { // default display window
		for range 4 {
			r.ue()
		}
	}
	if r.bit() {
		unit, scale := r.bits(32), r.bits(32)
		if unit > 0 && scale > 0 && unit/scale < 60 {
			s.timing = time.Duration(float64(unit) / float64(scale) * float64(time.Second))
		}
		if r.bit() {
			r.ue()
		}
		if r.bit() {
			r.hrd(layers)
		}
	}
	if r.bit() {
		r.bits(3)
		for range 5 {
			r.ue()
		}
	}
}

// hrd skips the parameters of the hypothetical reference decoder.
func (r *bitReader) hrd(layers int) {
	nal, vcl, sub := r.bit(), r.bit(), false
	if nal || vcl {
		if sub = r.bit(); sub {
			r.skip(19)
		}
		r.skip(8)
		if sub {
			r.skip(4)
		}
		r.skip(15)
	}
	for range layers + 1 {
		fixed, low, n := r.bit(), false, 1
		if !fixed {
			fixed = r.bit()
		}
		if fixed {
			r.ue()
		} else {
			low = r.bit()
		}
		if !low {
			n += r.upTo(31)
		}
		for _, on := range [2]bool{nal, vcl} {
			if !on {
				continue
			}
			for range n {
				r.ue()
				r.ue()
				if sub {
					r.ue()
					r.ue()
				}
				r.bit()
			}
		}
	}
}

func parsePPS(b []byte, seqs *[16]*sps) (*pps, error) {
	r := &bitReader{b: b}
	p := &pps{}
	r.upTo(63)
	s := seqs[r.upTo(15)]
	p.sps = s
	if s == nil || r.over {
		return nil, broken("picture parameter set without its sequence")
	}
	p.dependentSlices, p.outputFlag = r.bit(), r.bit()
	p.extraBits = r.bits(3)
	p.signHiding = r.bit()
	p.cabacInit = r.bit()
	p.refs = [2]int{1 + r.upTo(14), 1 + r.upTo(14)}
	p.initQP = 26 + r.within(-(26+6*(s.depth[0]-8)), 25)
	p.constrainedIntra = r.bit()
	p.transformSkip = r.bit()
	p.maxSkip = 2
	if p.cuDelta = r.bit(); p.cuDelta {
		p.deltaDepth = r.upTo(s.ctb - s.minCb)
	}
	p.qpOffset[1], p.qpOffset[2] = r.within(-12, 12), r.within(-12, 12)
	p.sliceQPOffsets = r.bit()
	p.weighted, p.biWeighted = r.bit(), r.bit()
	p.bypass, p.tiles, p.wavefront = r.bit(), r.bit(), r.bit()
	p.colBd, p.rowBd = []int{0, s.ctbW}, []int{0, s.ctbH}
	p.acrossTiles = true
	if p.tiles {
		cols, rows := 1+r.upTo(min(s.ctbW, 64)-1), 1+r.upTo(min(s.ctbH, 64)-1)
		uniform := r.bit()
		p.colBd, p.rowBd = r.bounds(cols, s.ctbW, uniform), r.bounds(rows, s.ctbH, uniform)
		p.acrossTiles = r.bit()
		if r.over {
			return nil, broken("tiles")
		}
	}
	p.acrossSlices = r.bit()
	if r.bit() {
		p.deblockOverride, p.noDeblock = r.bit(), r.bit()
		if !p.noDeblock {
			p.beta, p.tc = 2*r.within(-6, 6), 2*r.within(-6, 6)
		}
	}
	p.lists = s.lists
	if r.bit() {
		l := defaultLists()
		l.parse(r, s.chroma)
		if s.lists != nil {
			p.lists = l.expand()
		}
	}
	p.listChanges = r.bit()
	p.mergeLevel = 2 + r.upTo(s.ctb-2)
	p.headerExtension = r.bit()
	if r.bit() {
		ranged, other := r.bit(), r.bits(3)
		r.bits(4)
		if other&1 != 0 {
			return nil, unsupported("screen content coding")
		}
		if ranged {
			if p.transformSkip {
				p.maxSkip = 2 + r.upTo(3)
			}
			p.crossComponent = r.bit() && s.arrayType() == 3
			if p.chromaOffsets = r.bit(); p.chromaOffsets {
				p.chromaDepth = r.upTo(s.ctb - s.minCb)
				for range 1 + r.upTo(5) {
					p.chromaOffset = append(p.chromaOffset, [3]int{0, r.within(-12, 12), r.within(-12, 12)})
				}
			}
			p.saoShift = [2]int{r.upTo(max(s.depth[0]-10, 0)), r.upTo(max(s.depth[1]-10, 0))}
		}
	}
	if r.over {
		return nil, broken("picture parameter set")
	}
	p.scan()
	return p, nil
}

// bounds reads the widths or heights of n tiles that cover size blocks.
func (r *bitReader) bounds(n, size int, uniform bool) []int {
	b := make([]int, n+1)
	for i := 1; i < n; i++ {
		if uniform {
			b[i] = i * size / n
		} else if b[i] = b[i-1] + 1 + r.upTo(size); b[i] >= size {
			r.over = true
			b[i] = size
		}
	}
	b[n] = size
	return b
}

// scan works out the order that tiles put the coding tree blocks in.
func (p *pps) scan() {
	s := p.sps
	n := s.ctbW * s.ctbH
	p.toTile, p.toRast, p.tileOf = make([]int32, n), make([]int32, n), make([]int32, n)
	ts, tile := 0, 0
	for j := range len(p.rowBd) - 1 {
		for i := range len(p.colBd) - 1 {
			for y := p.rowBd[j]; y < p.rowBd[j+1]; y++ {
				for x := p.colBd[i]; x < p.colBd[i+1]; x++ {
					rs := y*s.ctbW + x
					p.toTile[rs], p.toRast[ts], p.tileOf[rs] = int32(ts), int32(rs), int32(tile)
					ts++
				}
			}
			tile++
		}
	}
}

func defaultLists() *scalingList {
	l := &scalingList{}
	for size := range l.list {
		for m := range l.list[size] {
			l.dc[size][m] = 16
			for i := range l.list[size][m] {
				l.list[size][m][i] = 16
			}
			if size > 0 {
				l.list[size][m] = defaultMatrix[m/3]
			}
		}
	}
	return l
}

func (l *scalingList) parse(r *bitReader, chroma int) {
	base := *defaultLists()
	for size := range l.list {
		step := 1
		if size == 3 {
			step = 3
		}
		for m := 0; m < 6; m += step {
			if !r.bit() {
				if d := r.ue() * step; d > m || d < 0 {
					r.over = true
				} else if d == 0 {
					l.list[size][m], l.dc[size][m] = base.list[size][m], 16
				} else {
					l.list[size][m], l.dc[size][m] = l.list[size][m-d], l.dc[size][m-d]
				}
				continue
			}
			next := 8
			if size > 1 {
				next += r.within(-7, 247)
				l.dc[size][m] = uint8(next)
			}
			lg := 3
			if size == 0 {
				lg = 2
			}
			for _, pos := range scans[scanDiag][lg] {
				next += r.within(-128, 127)
				l.list[size][m][int(pos>>4)<<lg+int(pos&15)] = uint8(next)
			}
			if r.over {
				return
			}
		}
	}
	if chroma == 3 {
		for _, m := range [4]int{1, 2, 4, 5} {
			l.list[3][m], l.dc[3][m] = l.list[2][m], l.dc[2][m]
		}
	}
}

func (l *scalingList) expand() *matrices {
	out := &matrices{}
	for size := range out {
		lg := size + 2
		for m := range out[size] {
			f := make([]uint8, 1<<(2*lg))
			if size == 0 {
				copy(f, l.list[0][m][:])
			} else {
				for i := range f {
					y, x := i>>lg, i&(1<<lg-1)
					f[i] = l.list[size][m][y>>(lg-3)<<3+x>>(lg-3)]
				}
				if size > 1 {
					f[0] = l.dc[size][m]
				}
			}
			out[size][m] = f
		}
	}
	return out
}
