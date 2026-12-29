package av1

import (
	"fmt"
	"math/bits"
	"slices"

	"github.com/notnil/vid"
)

func broken(reason string) error { return &vid.FormatError{Format: "av1", Reason: reason} }

func unsupported(what string) error { return fmt.Errorf("av1: %s: %w", what, vid.ErrUnsupported) }

var (
	errInvalid = broken("invalid data")
	errShort   = broken("unexpected end of data")
	errMissing = broken("a reference is missing")
)

type bitReader struct {
	data []byte
	pos  int
	err  bool
}

func (r *bitReader) bit() int {
	i := r.pos >> 3
	if i >= len(r.data) {
		r.err = true
		return 0
	}
	v := r.data[i] >> (7 - r.pos&7) & 1
	r.pos++
	return int(v)
}

func (r *bitReader) flag() bool { return r.bit() != 0 }

func (r *bitReader) bits(n int) int {
	v := 0
	for ; n > 0; n-- {
		v = v<<1 | r.bit()
	}
	return v
}

// signed reads an n-bit two's complement value.
func (r *bitReader) signed(n int) int {
	v := r.bits(n)
	return v - v>>(n-1)<<n
}

func (r *bitReader) uniform(n int) int {
	l := bits.Len(uint(n))
	m := 1<<l - n
	v := r.bits(l - 1)
	if v < m {
		return v
	}
	return v<<1 - m + r.bit()
}

func (r *bitReader) align() { r.pos = (r.pos + 7) &^ 7 }

const adaptive = 2

type seqHeader struct {
	profile        int
	still, reduced bool
	decoderModel   bool
	equalInterval  bool
	removalLen     int
	presentLen     int
	opIdc          []int
	opModel        []bool
	wBits, hBits   int
	maxW, maxH     int
	frameIDs       bool
	deltaIDLen     int
	idLen          int
	sb128          bool
	filterIntra    bool
	intraEdge      bool
	interIntra     bool
	masked         bool
	warped         bool
	dualFilter     bool
	orderHint      bool
	jointComp      bool
	refMVs         bool
	screenContent  int
	intMV          int
	orderHintBits  int
	superRes       bool
	cdef           bool
	restoration    bool
	bitDepth       int
	mono           bool
	pri, trc, mtrx int
	fullRange      bool
	subX, subY     int
	separateUV     bool
	filmGrain      bool
}

func (h *seqHeader) layout() int {
	switch {
	case h.mono:
		return layout400
	case h.subY != 0:
		return layout420
	case h.subX != 0:
		return layout422
	}
	return layout444
}

func parseSeqHeader(data []byte) (*seqHeader, error) {
	r := &bitReader{data: data}
	h := new(seqHeader)
	h.profile = r.bits(3)
	if h.profile > 2 {
		return nil, errInvalid
	}
	h.still = r.flag()
	h.reduced = r.flag()
	if h.reduced {
		r.bits(5)
		h.opIdc, h.opModel = []int{0}, []bool{false}
	} else {
		delayLen := 0
		if r.flag() { // timing info
			r.bits(32)
			r.bits(32)
			if h.equalInterval = r.flag(); h.equalInterval {
				n := 0
				for !r.flag() && n < 32 && !r.err {
					n++
				}
				r.bits(n)
			}
			if h.decoderModel = r.flag(); h.decoderModel {
				delayLen = r.bits(5) + 1
				r.bits(32)
				h.removalLen = r.bits(5) + 1
				h.presentLen = r.bits(5) + 1
			}
		}
		display := r.flag()
		n := r.bits(5) + 1
		for range n {
			h.opIdc = append(h.opIdc, r.bits(12))
			if r.bits(5) > 7 {
				r.bit()
			}
			model := h.decoderModel && r.flag()
			if model {
				r.bits(delayLen)
				r.bits(delayLen)
				r.bit()
			}
			h.opModel = append(h.opModel, model)
			if display && r.flag() {
				r.bits(4)
			}
		}
	}
	h.wBits = r.bits(4) + 1
	h.hBits = r.bits(4) + 1
	h.maxW = r.bits(h.wBits) + 1
	h.maxH = r.bits(h.hBits) + 1
	if !h.reduced {
		if h.frameIDs = r.flag(); h.frameIDs {
			h.deltaIDLen = r.bits(4) + 2
			h.idLen = r.bits(3) + h.deltaIDLen + 1
		}
	}
	h.sb128 = r.flag()
	h.filterIntra = r.flag()
	h.intraEdge = r.flag()
	h.screenContent, h.intMV = adaptive, adaptive
	if !h.reduced {
		h.interIntra, h.masked, h.warped, h.dualFilter = r.flag(), r.flag(), r.flag(), r.flag()
		if h.orderHint = r.flag(); h.orderHint {
			h.jointComp, h.refMVs = r.flag(), r.flag()
		}
		if !r.flag() {
			h.screenContent = r.bit()
		}
		if h.screenContent != 0 {
			if !r.flag() {
				h.intMV = r.bit()
			}
		}
		if h.orderHint {
			h.orderHintBits = r.bits(3) + 1
		}
	}
	h.superRes = r.flag()
	h.cdef = r.flag()
	h.restoration = r.flag()

	h.bitDepth = 8
	if r.flag() {
		h.bitDepth = 10
		if h.profile == 2 && r.flag() {
			h.bitDepth = 12
		}
	}
	h.mono = h.profile != 1 && r.flag()
	h.pri, h.trc, h.mtrx = 2, 2, 2
	if r.flag() {
		h.pri, h.trc, h.mtrx = r.bits(8), r.bits(8), r.bits(8)
	}
	h.subX, h.subY = 1, 1
	switch {
	case h.mono:
		h.fullRange = r.flag()
	case h.pri == 1 && h.trc == 13 && h.mtrx == 0:
		h.subX, h.subY = 0, 0
		h.fullRange = true
		if h.profile == 0 || h.profile == 2 && h.bitDepth != 12 {
			return nil, errInvalid
		}
	default:
		h.fullRange = r.flag()
		switch {
		case h.profile == 1:
			h.subX, h.subY = 0, 0
		case h.profile == 2 && h.bitDepth == 12:
			h.subX = r.bit()
			h.subY = 0
			if h.subX != 0 {
				h.subY = r.bit()
			}
		case h.profile == 2:
			h.subY = 0
		}
		if h.subX&h.subY != 0 {
			r.bits(2)
		}
	}
	if !h.mono {
		h.separateUV = r.flag()
	}
	h.filmGrain = r.flag()
	if r.err {
		return nil, errShort
	}
	return h, nil
}

// distance returns how far b is after a in the order of output.
func (h *seqHeader) distance(a, b int) int {
	if h.orderHintBits == 0 {
		return 0
	}
	m := 1 << (h.orderHintBits - 1)
	d := a - b
	return d&(m-1) - d&m
}

type segment struct {
	deltaQ int
	lf     [4]int
	ref    int8 // -1 if it is not fixed
	skip   bool
	global bool // motion is that of the whole picture
}

const (
	frameKey = iota
	frameInter
	frameIntra
	frameSwitch
)

const noPrimary = 7

type frameHeader struct {
	typ           int
	intra         bool // no references
	show          bool
	resilient     bool
	id            int
	hint          int // position in the order of output
	refresh       int
	primary       int // the reference whose state this frame continues
	w, h          int // coded size
	upW           int // width after super-resolution
	denom         int
	noCDFUpdate   bool
	saveCDF       bool
	screenContent bool
	intrabc       bool

	refs         [7]int
	intMV        bool
	fineMV       bool
	filter       int
	switchMotion bool
	refMVs       bool
	compound     bool
	skipMode     bool
	skipRefs     [2]int8
	warped       bool
	global       [7]warp

	tileCols, tileRows int
	log2Cols, log2Rows int
	colStart, rowStart []int // in superblocks, with the end appended
	contextTile        int
	tileSizeBytes      int

	qidx  int
	qd    [3][2]int // per plane: DC and AC offsets
	useQM bool
	qm    [3]int

	segEnabled  bool
	segUpdate   bool
	segTemporal bool
	segPreskip  bool
	segLast     int
	seg         [maxSegments]segment
	segQ        [maxSegments]int
	lossless    [maxSegments]bool
	allLossless bool

	deltaQ, deltaLF, deltaLFMulti bool
	deltaQRes, deltaLFRes         int

	lfLevel   [4]int // luma vertical, luma horizontal, U, V
	sharpness int
	lfDelta   bool
	refDelta  [8]int // level offsets by reference, intra first
	modeDelta [2]int

	cdefDamping int
	cdefBits    int
	cdefY       [8]int
	cdefUV      [8]int

	lrType [3]int
	lrUnit [3]int // log2 of the unit size

	txSwitchable bool
	reducedTx    bool

	grain *filmGrain
}

type filmGrain struct {
	seed       uint32
	y          [][2]int
	uv         [2][][2]int
	fromLuma   bool
	scaleShift int
	lag        int
	arY        [24]int
	arUV       [2][25]int
	arShift    int
	grainShift int
	mult       [2]int
	lumaMult   [2]int
	offset     [2]int
	overlap    bool
	clip       bool
}

var defaultRefDelta = [8]int{1, 0, 0, 0, -1, 0, -1, -1}

// parseHeader reads the header of a frame. If it only asks to show an earlier
// picture again, its number is returned instead.
func (d *Decoder) parseHeader(r *bitReader, tid, sid int) (*frameHeader, int, error) {
	s := d.seq
	h := &frameHeader{show: true, resilient: true, intra: true, primary: noPrimary}
	showable := false
	if !s.reduced {
		if r.flag() {
			n := r.bits(3)
			if s.decoderModel && !s.equalInterval {
				r.bits(s.presentLen)
			}
			if s.frameIDs {
				id := r.bits(s.idLen)
				if p := d.refs[n]; p == nil || p.h.id != id {
					return nil, 0, broken("a picture to show is missing")
				}
			}
			if r.err {
				return nil, 0, errShort
			}
			return nil, n, nil
		}
		h.typ = r.bits(2)
		h.intra = h.typ == frameKey || h.typ == frameIntra
		if h.show = r.flag(); h.show {
			if s.decoderModel && !s.equalInterval {
				r.bits(s.presentLen)
			}
			showable = h.typ != frameKey
		} else {
			showable = r.flag()
		}
		h.resilient = h.typ == frameKey && h.show || h.typ == frameSwitch || r.flag()
	}
	h.noCDFUpdate = r.flag()
	if s.screenContent == adaptive {
		h.screenContent = r.flag()
	} else {
		h.screenContent = s.screenContent != 0
	}
	if h.screenContent {
		if s.intMV == adaptive {
			h.intMV = r.flag()
		} else {
			h.intMV = s.intMV != 0
		}
	}
	if h.intra {
		h.intMV = true
	}
	if s.frameIDs {
		h.id = r.bits(s.idLen)
	}
	sizeOverride := h.typ == frameSwitch || !s.reduced && r.flag()
	h.hint = r.bits(s.orderHintBits)
	if !h.resilient && !h.intra {
		h.primary = r.bits(3)
	}
	if s.decoderModel && r.flag() {
		for i, idc := range s.opIdc {
			if s.opModel[i] && (idc == 0 || idc>>tid&1 != 0 && idc>>(sid+8)&1 != 0) {
				r.bits(s.removalLen)
			}
		}
	}
	h.refresh = 0xff
	if h.typ != frameSwitch && !(h.typ == frameKey && h.show) {
		h.refresh = r.bits(8)
	}
	if (!h.intra || h.refresh != 0xff) && h.resilient && s.orderHint {
		r.bits(8 * s.orderHintBits)
	}
	if h.intra {
		h.parseSize(r, s, sizeOverride)
		if h.screenContent && h.w == h.upW {
			h.intrabc = r.flag()
		}
	} else if err := d.parseRefs(r, h, sizeOverride); err != nil {
		return nil, 0, err
	}
	if !s.reduced && !h.noCDFUpdate {
		h.saveCDF = !r.flag()
	}
	var prev *frameHeader // the state to continue
	if h.primary != noPrimary {
		prev = d.refs[h.refs[h.primary]].h
	}
	if err := h.parseTiles(r, s); err != nil {
		return nil, 0, err
	}
	h.parseQuant(r, s)
	h.parseSegments(r, prev)
	if h.qidx != 0 {
		if h.deltaQ = r.flag(); h.deltaQ {
			h.deltaQRes = r.bits(2)
			if !h.intrabc {
				if h.deltaLF = r.flag(); h.deltaLF {
					h.deltaLFRes = r.bits(2)
					h.deltaLFMulti = r.flag()
				}
			}
		}
	}
	noDelta := h.qd == [3][2]int{}
	h.allLossless = true
	for i := range h.segQ {
		h.segQ[i] = h.qidx
		if h.segEnabled {
			h.segQ[i] = clip(h.qidx+h.seg[i].deltaQ, 0, 255)
		}
		h.lossless[i] = h.segQ[i] == 0 && noDelta
		h.allLossless = h.allLossless && h.lossless[i]
	}
	h.parseFilters(r, s, prev)
	h.txSwitchable = !h.allLossless && r.flag()
	if !h.intra {
		h.compound = r.flag()
		var hints [7]int
		for i, n := range h.refs {
			hints[i] = d.refs[n].h.hint
		}
		if h.pairSkipRefs(s, &hints) {
			h.skipMode = r.flag()
		}
		h.warped = !h.resilient && s.warped && r.flag()
	}
	h.reducedTx = r.flag()
	for i := range h.global {
		h.global[i].m = identity
	}
	if !h.intra {
		h.parseGlobal(r, prev)
	}
	if s.filmGrain && (h.show || showable) {
		if err := d.parseGrain(r, h); err != nil {
			return nil, 0, err
		}
	}
	if r.err {
		return nil, 0, errShort
	}
	return h, -1, nil
}

func (h *frameHeader) parseSize(r *bitReader, s *seqHeader, override bool) {
	h.upW, h.h = s.maxW, s.maxH
	if override {
		h.upW = r.bits(s.wBits) + 1
		h.h = r.bits(s.hBits) + 1
	}
	h.parseSuperRes(r, s)
	if r.flag() { // the size to show it at
		r.bits(32)
	}
}

func (h *frameHeader) parseSuperRes(r *bitReader, s *seqHeader) {
	h.w, h.denom = h.upW, 8
	if s.superRes && r.flag() {
		h.denom = 9 + r.bits(3)
		h.w = max((h.upW*8+h.denom/2)/h.denom, min(16, h.upW))
	}
}

// parseRefs reads the part of the header that only frames with references have.
func (d *Decoder) parseRefs(r *bitReader, h *frameHeader, sizeOverride bool) error {
	s := d.seq
	short := s.orderHint && r.flag()
	if short {
		last, gold := r.bits(3), r.bits(3)
		for _, p := range d.refs {
			if p == nil {
				return errMissing
			}
		}
		d.inferRefs(h, last, gold)
	}
	for i := range h.refs {
		if !short {
			h.refs[i] = r.bits(3)
		}
		p := d.refs[h.refs[i]]
		if p == nil {
			return errMissing
		}
		if p.format != s.format() {
			return broken("a reference has another format")
		}
		if s.frameIDs {
			mask := 1<<s.idLen - 1
			if id := (h.id - r.bits(s.deltaIDLen) - 1) & mask; id != p.h.id {
				return errMissing
			}
		}
	}
	found := false
	if sizeOverride && !h.resilient {
		for _, n := range h.refs {
			if found = r.flag(); found {
				h.upW, h.h = d.refs[n].w, d.refs[n].h.h
				h.parseSuperRes(r, s)
				break
			}
		}
	}
	if !found {
		h.parseSize(r, s, sizeOverride)
	}
	for _, n := range h.refs {
		if p := d.refs[n]; 2*h.w < p.w || 2*h.h < p.h.h || h.w > 16*p.w || h.h > 16*p.h.h {
			return broken("the size differs too much from the references")
		}
	}
	h.fineMV = !h.intMV && r.flag()
	h.filter = filterSwitchable
	if !r.flag() {
		h.filter = r.bits(2)
	}
	h.switchMotion = r.flag()
	h.refMVs = !h.resilient && s.refMVs && r.flag()
	return nil
}

// inferRefs chooses the references that the header leaves out, by their
// position in the order of output.
func (d *Decoder) inferRefs(h *frameHeader, last, gold int) {
	const used = -1 << 20
	var dist [8]int
	oldest := 0
	for i, p := range d.refs {
		dist[i] = d.seq.distance(p.h.hint, h.hint)
		if dist[i] < dist[oldest] {
			oldest = i
		}
	}
	for i := range h.refs {
		h.refs[i] = -1
	}
	take := func(ref, n int) {
		if n >= 0 {
			h.refs[ref] = n
			dist[n] = used
		}
	}
	take(0, last)
	take(3, gold)
	// The last one in the future, then the nearest two there.
	best := -1
	for i, v := range dist {
		if v >= 0 && (best < 0 || v >= dist[best]) {
			best = i
		}
	}
	take(6, best)
	for ref := 4; ref < 6; ref++ {
		best = -1
		for i, v := range dist {
			if v >= 0 && (best < 0 || v < dist[best]) {
				best = i
			}
		}
		take(ref, best)
	}
	// The rest come from the past, the nearest first.
	for ref, n := range h.refs {
		if n >= 0 {
			continue
		}
		best = -1
		for i, v := range dist {
			if v < 0 && v != used && (best < 0 || v >= dist[best]) {
				best = i
			}
		}
		take(ref, best)
		if best < 0 {
			h.refs[ref] = oldest
		}
	}
}

// pairSkipRefs finds the references of blocks in skip mode: the nearest on
// either side, or the two nearest in the past. hints are the positions of the
// references.
func (h *frameHeader) pairSkipRefs(s *seqHeader, hints *[7]int) bool {
	if !h.compound || !s.orderHint {
		return false
	}
	before, after, before2 := -1, -1, -1
	for i := range h.refs {
		switch v := s.distance(hints[i], h.hint); {
		case v > 0:
			if after < 0 || s.distance(hints[i], hints[after]) < 0 {
				after = i
			}
		case v < 0:
			if before < 0 || s.distance(hints[i], hints[before]) > 0 {
				before = i
			}
		}
	}
	if before < 0 {
		return false
	}
	if after < 0 {
		for i := range h.refs {
			if s.distance(hints[i], hints[before]) < 0 && (before2 < 0 || s.distance(hints[i], hints[before2]) > 0) {
				before2 = i
			}
		}
		if after = before2; after < 0 {
			return false
		}
	}
	h.skipRefs = [2]int8{int8(min(before, after)), int8(max(before, after))}
	return true
}

// parseGlobal reads how the whole picture moves relative to each reference.
func (h *frameHeader) parseGlobal(r *bitReader, prev *frameHeader) {
	for i := range h.global {
		g := &h.global[i]
		switch {
		case !r.flag():
			continue
		case r.flag():
			g.typ = warpRotate
		case r.flag():
			g.typ = warpMove
		default:
			g.typ = warpAffine
		}
		from := identity
		if prev != nil {
			from = prev.global[i].m
		}
		m := &g.m
		bits, shift := 12, 10
		if g.typ >= warpRotate {
			m[2] = 1<<16 + 2*r.subexp((from[2]-1<<16)>>1, 12)
			m[3] = 2 * r.subexp(from[3]>>1, 12)
		} else {
			bits, shift = 9, 13
			if !h.fineMV {
				bits, shift = 8, 14
			}
		}
		if g.typ == warpAffine {
			m[4] = 2 * r.subexp(from[4]>>1, 12)
			m[5] = 1<<16 + 2*r.subexp((from[5]-1<<16)>>1, 12)
		} else {
			m[4], m[5] = -m[3], m[2]
		}
		m[0] = r.subexp(from[0]>>shift, bits) << shift
		m[1] = r.subexp(from[1]>>shift, bits) << shift
	}
}

// subexp reads a signed value of n bits that is probably near ref.
func (r *bitReader) subexp(ref int32, n int) int32 {
	limit, at := 2<<n, int(ref)+1<<n
	v, b := 0, 3
	for i := 0; ; i++ {
		if i > 1 {
			b++
		}
		if limit < v+3<<b {
			v += r.uniform(limit - v + 1)
			break
		}
		if !r.flag() {
			v += r.bits(b)
			break
		}
		v += 1 << b
	}
	if at*2 <= limit {
		v = invRecenter(at, v)
	} else {
		v = limit - invRecenter(limit-at, v)
	}
	return int32(v - 1<<n)
}

func tileLog2(size, target int) int {
	k := 0
	for size<<k < target {
		k++
	}
	return k
}

func (h *frameHeader) parseTiles(r *bitReader, s *seqHeader) error {
	shift := 6 + b2i(s.sb128)
	sbw := (h.w + 1<<shift - 1) >> shift
	sbh := (h.h + 1<<shift - 1) >> shift
	maxW := 4096 >> shift
	maxArea := 4096 * 2304 >> (2 * shift)
	minCols := tileLog2(maxW, sbw)
	maxCols := tileLog2(1, min(sbw, 64))
	maxRows := tileLog2(1, min(sbh, 64))
	minTiles := max(tileLog2(maxArea, sbw*sbh), minCols)
	if r.flag() {
		h.log2Cols = minCols
		for h.log2Cols < maxCols && r.flag() {
			h.log2Cols++
		}
		w := 1 + (sbw-1)>>h.log2Cols
		for x := 0; x < sbw; x += w {
			h.colStart = append(h.colStart, x)
		}
		h.log2Rows = max(minTiles-h.log2Cols, 0)
		for h.log2Rows < maxRows && r.flag() {
			h.log2Rows++
		}
		n := 1 + (sbh-1)>>h.log2Rows
		for y := 0; y < sbh; y += n {
			h.rowStart = append(h.rowStart, y)
		}
	} else {
		widest := 0
		for x := 0; x < sbw; {
			if len(h.colStart) == 64 {
				return errInvalid
			}
			n := 1
			if lim := min(sbw-x, maxW); lim > 1 {
				n = 1 + r.uniform(lim)
			}
			h.colStart = append(h.colStart, x)
			x += n
			widest = max(widest, n)
		}
		h.log2Cols = tileLog2(1, len(h.colStart))
		area := sbw * sbh
		if minTiles != 0 {
			area >>= minTiles + 1
		}
		maxH := max(area/widest, 1)
		for y := 0; y < sbh; {
			if len(h.rowStart) == 64 {
				return errInvalid
			}
			n := 1
			if lim := min(sbh-y, maxH); lim > 1 {
				n = 1 + r.uniform(lim)
			}
			h.rowStart = append(h.rowStart, y)
			y += n
		}
		h.log2Rows = tileLog2(1, len(h.rowStart))
	}
	h.tileCols, h.tileRows = len(h.colStart), len(h.rowStart)
	if h.tileCols > 64 || h.tileRows > 64 {
		return errInvalid
	}
	h.colStart = append(h.colStart, sbw)
	h.rowStart = append(h.rowStart, sbh)
	if h.log2Cols+h.log2Rows > 0 {
		if h.contextTile = r.bits(h.log2Cols + h.log2Rows); h.contextTile >= h.tileCols*h.tileRows {
			return errInvalid
		}
		h.tileSizeBytes = r.bits(2) + 1
	}
	return nil
}

func (h *frameHeader) parseQuant(r *bitReader, s *seqHeader) {
	delta := func() int {
		if r.flag() {
			return r.signed(7)
		}
		return 0
	}
	h.qidx = r.bits(8)
	h.qd[0][0] = delta()
	if !s.mono {
		diff := s.separateUV && r.flag()
		h.qd[1][0] = delta()
		h.qd[1][1] = delta()
		h.qd[2] = h.qd[1]
		if diff {
			h.qd[2][0] = delta()
			h.qd[2][1] = delta()
		}
	}
	if h.useQM = r.flag(); h.useQM {
		h.qm[0] = r.bits(4)
		h.qm[1] = r.bits(4)
		h.qm[2] = h.qm[1]
		if s.separateUV {
			h.qm[2] = r.bits(4)
		}
	}
}

func (h *frameHeader) parseSegments(r *bitReader, prev *frameHeader) {
	for i := range h.seg {
		h.seg[i].ref = -1
	}
	if h.segEnabled = r.flag(); !h.segEnabled {
		return
	}
	h.segUpdate = true
	if prev != nil {
		if h.segUpdate = r.flag(); h.segUpdate {
			h.segTemporal = r.flag()
		}
		if !r.flag() {
			h.seg, h.segLast, h.segPreskip = prev.seg, prev.segLast, prev.segPreskip
			return
		}
	}
	for i := range h.seg {
		g := &h.seg[i]
		if r.flag() {
			g.deltaQ = r.signed(9)
			h.segLast = i
		}
		for j := range g.lf {
			if r.flag() {
				g.lf[j] = r.signed(7)
				h.segLast = i
			}
		}
		if r.flag() {
			g.ref = int8(r.bits(3))
			h.segLast, h.segPreskip = i, true
		}
		if g.skip = r.flag(); g.skip {
			h.segLast, h.segPreskip = i, true
		}
		if g.global = r.flag(); g.global {
			h.segLast, h.segPreskip = i, true
		}
	}
}

func (h *frameHeader) parseFilters(r *bitReader, s *seqHeader, prev *frameHeader) {
	h.lfDelta, h.refDelta = true, defaultRefDelta
	if !h.allLossless && !h.intrabc {
		h.lfLevel[0] = r.bits(6)
		h.lfLevel[1] = r.bits(6)
		if !s.mono && h.lfLevel[0]|h.lfLevel[1] != 0 {
			h.lfLevel[2] = r.bits(6)
			h.lfLevel[3] = r.bits(6)
		}
		h.sharpness = r.bits(3)
		if prev != nil {
			h.refDelta, h.modeDelta = prev.refDelta, prev.modeDelta
		}
		if h.lfDelta = r.flag(); h.lfDelta && r.flag() {
			for i := range h.refDelta {
				if r.flag() {
					h.refDelta[i] = r.signed(7)
				}
			}
			for i := range h.modeDelta {
				if r.flag() {
					h.modeDelta[i] = r.signed(7)
				}
			}
		}
		if s.cdef {
			h.cdefDamping = r.bits(2) + 3
			h.cdefBits = r.bits(2)
			for i := range 1 << h.cdefBits {
				h.cdefY[i] = r.bits(6)
				if !s.mono {
					h.cdefUV[i] = r.bits(6)
				}
			}
		}
	}
	if h.allLossless && h.w == h.upW || !s.restoration || h.intrabc {
		return
	}
	any, chroma := false, false
	for p := range 3 {
		if p > 0 && s.mono {
			break
		}
		h.lrType[p] = r.bits(2)
		any = any || h.lrType[p] != 0
		chroma = chroma || p > 0 && h.lrType[p] != 0
	}
	if !any {
		return
	}
	u := 6
	if s.sb128 {
		u = 7 + r.bit()
	} else if r.flag() {
		u = 7 + r.bit()
	}
	h.lrUnit = [3]int{u, u, u}
	if chroma && s.subX&s.subY != 0 && r.flag() {
		h.lrUnit[1]--
		h.lrUnit[2]--
	}
}

func (d *Decoder) parseGrain(r *bitReader, h *frameHeader) error {
	s := d.seq
	if !r.flag() {
		return nil
	}
	g := &filmGrain{seed: uint32(r.bits(16))}
	if h.typ == frameInter && !r.flag() { // as in another picture, but for the seed
		n := r.bits(3)
		if !slices.Contains(h.refs[:], n) {
			return errInvalid
		}
		if from := d.refs[n].h.grain; from != nil {
			seed := g.seed
			*g = *from
			g.seed = seed
			h.grain = g
		}
		return nil
	}
	points := func(limit int) ([][2]int, bool) {
		n := r.bits(4)
		if n > limit {
			return nil, false
		}
		p := make([][2]int, n)
		for i := range p {
			p[i] = [2]int{r.bits(8), r.bits(8)}
			if i > 0 && p[i][0] <= p[i-1][0] {
				return nil, false
			}
		}
		return p, true
	}
	var ok bool
	if g.y, ok = points(14); !ok {
		return errInvalid
	}
	g.fromLuma = !s.mono && r.flag()
	if !s.mono && !g.fromLuma && (s.subX&s.subY == 0 || len(g.y) > 0) {
		for i := range g.uv {
			if g.uv[i], ok = points(10); !ok {
				return errInvalid
			}
		}
	}
	if s.subX&s.subY != 0 && (len(g.uv[0]) == 0) != (len(g.uv[1]) == 0) {
		return errInvalid
	}
	g.scaleShift = r.bits(2) + 8
	g.lag = r.bits(2)
	n := 2 * g.lag * (g.lag + 1)
	if len(g.y) > 0 {
		for i := range n {
			g.arY[i] = r.bits(8) - 128
		}
	}
	for p := range g.uv {
		if len(g.uv[p]) > 0 || g.fromLuma {
			for i := range n + b2i(len(g.y) > 0) {
				g.arUV[p][i] = r.bits(8) - 128
			}
		}
	}
	g.arShift = r.bits(2) + 6
	g.grainShift = r.bits(2)
	for p := range g.uv {
		if len(g.uv[p]) > 0 {
			g.mult[p] = r.bits(8) - 128
			g.lumaMult[p] = r.bits(8) - 128
			g.offset[p] = r.bits(9) - 256
		}
	}
	g.overlap = r.flag()
	g.clip = r.flag()
	if len(g.y) > 0 || len(g.uv[0]) > 0 || len(g.uv[1]) > 0 || g.clip && g.fromLuma {
		h.grain = g
	}
	return nil
}
