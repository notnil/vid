package av1

// Edge availability flags. Bits 0 to 2 say that samples above and to the right
// have been decoded for 4:4:4, 4:2:2 and 4:2:0 planes, bits 3 to 5 the same
// for samples to the left and below.
const (
	hasTR444 = 1 << iota
	hasTR422
	hasTR420
	hasBL444
	hasBL422
	hasBL420

	hasTR = hasTR444 | hasTR422 | hasTR420
	hasBL = hasBL444 | hasBL422 | hasBL420
)

// block is a parsed coding block as reconstruction needs it.
type block struct {
	bx, by           uint16 // position in units of four samples
	bs               uint8
	yMode, uvMode    uint8
	yAngle, uvAngle  int8
	cfl              [2]int8
	pal              [2]uint8 // palette sizes of luma and chroma
	edges            uint8
	tx, uvtx         uint8
	smoothY, smoothC bool // a neighbour uses a smooth mode
	skip, inter      bool
	chroma           bool
	mv               [2]mv
	split            [2]uint16 // transform partitions of an inter block

	// The rest is for blocks that are predicted from other pictures.
	ref             [2]int8 // -1 for none
	mode            uint8   // from modeNearest, or from pairModes
	join            uint8
	wedge, maskSign uint8
	blend           uint8
	blendMode       uint8 // the intra prediction to blend with
	motion          uint8
	filter          [2]uint8 // vertical and horizontal
	skipMode        bool

	lossless bool
	level    [4]uint8 // of deblocking, if it varies
}

// output is what the parser produces for a tile.
type output struct {
	blocks []block
	tx     []txBlock
	coef   []coef
	colors []uint16
	index  []uint8
	warps  []warp // of blocks with motionWarped
	rows   []int  // the number of blocks at the start of each row of superblocks
}

func (o *output) reset() {
	o.blocks, o.tx, o.coef = o.blocks[:0], o.tx[:0], o.coef[:0]
	o.colors, o.index, o.warps, o.rows = o.colors[:0], o.index[:0], o.warps[:0], o.rows[:0]
}

// edgeState is what blocks remember of a neighbour, one entry for each four
// samples along the edge.
type edgeState struct {
	mode, uvMode []uint8
	skip         []uint8
	intra        []uint8
	palY, palUV  []uint8
	txIntra, tx  []int8
	part         []uint8 // in units of eight samples
	lcoef        []uint8
	ccoef        [2][]uint8
	colors       [2][][8]uint16

	// These are only for frames with references.
	skipMode []uint8
	segPred  []uint8
	join     []uint8
	ref      [2][]int8 // -1 for none
	filter   [2][]uint8
}

func newEdgeState(n int) *edgeState {
	b := make([]uint8, 15*n)
	cut := func() []uint8 { s := b[:n:n]; b = b[n:]; return s }
	i := make([]int8, 4*n)
	e := &edgeState{
		mode: cut(), uvMode: cut(), skip: cut(), intra: cut(), palY: cut(), palUV: cut(),
		part: cut(), lcoef: cut(), ccoef: [2][]uint8{cut(), cut()},
		skipMode: cut(), segPred: cut(), join: cut(), filter: [2][]uint8{cut(), cut()},
		txIntra: i[:n:n], tx: i[n : 2*n : 2*n], ref: [2][]int8{i[2*n : 3*n : 3*n], i[3*n:]},
	}
	return e
}

// start prepares for a tile, or a row of one.
func (e *edgeState) start(h *frameHeader) {
	if h.screenContent && e.colors[0] == nil {
		n := len(e.mode)
		e.colors = [2][][8]uint16{make([][8]uint16, n), make([][8]uint16, n)}
	}
	clear(e.mode)
	clear(e.uvMode)
	clear(e.skip)
	fill(e.intra, uint8(b2i(h.intra)))
	clear(e.palY)
	clear(e.palUV)
	clear(e.part)
	fill(e.txIntra, -1)
	fill(e.tx, tx64x64)
	fill(e.lcoef, 0x40)
	fill(e.ccoef[0], 0x40)
	fill(e.ccoef[1], 0x40)
	if !h.intra {
		clear(e.skipMode)
		clear(e.segPred)
		clear(e.join)
		for k := range 2 {
			fill(e.ref[k], -1)
			fill(e.filter[k], 3)
		}
	}
}

type lrParams struct {
	typ  uint8 // restoreNone, restoreWiener or restoreSgrproj
	set  uint8 // self-guided parameter set
	v, h [3]int8
	w    [2]int8
}

// tile parses one tile.
type tile struct {
	d              *job
	sym            symDecoder
	cdf            cdfs
	x0, x1, y0, y1 int // bounds in units of four samples
	bx, by         int
	above, left    *edgeState
	stack          mvStack
	out            output
	broken         bool
	scratch        coefScratch

	seg    int
	qidx   int
	dq     [maxSegments][3][2]uint16
	lf     [4]int                      // level deltas
	lvl    [maxSegments][8][2][4]uint8 // by reference, and if the block moves on its own
	cdefIx [4]int8
	lr     [3]lrParams

	colors  [3][8]uint16
	txTypes [32 * 32]uint8
	index   [64 * 64]uint8
}

func (t *tile) setQ(q int) {
	t.qidx = q
	h := t.d.h
	hbd := (t.d.s.bitDepth - 8) / 2
	for i := range t.dq {
		y := q
		if h.segEnabled {
			y = clip(q+h.seg[i].deltaQ, 0, 255)
		}
		for p := range 3 {
			t.dq[i][p][0] = dqTbl[hbd][clip(y+h.qd[p][0], 0, 255)][0]
			t.dq[i][p][1] = dqTbl[hbd][clip(y+h.qd[p][1], 0, 255)][1]
		}
	}
}

// setLevels works out the deblocking levels of each kind of block.
func (t *tile) setLevels() {
	h := t.d.h
	for i := range t.lvl {
		for j := range 4 {
			v := clip(clip(h.lfLevel[j]+t.lf[j], 0, 63)+h.seg[i].lf[j], 0, 63)
			if j >= 2 && h.lfLevel[j] == 0 {
				v = 0
			}
			for r := range 8 {
				for k := range 2 {
					x := v
					if h.lfDelta && (j < 2 || h.lfLevel[j] != 0) {
						delta := h.refDelta[r]
						if r > 0 {
							delta += h.modeDelta[k]
						}
						x = clip(v+delta<<(v>>5), 0, 63)
					}
					t.lvl[i][r][k][j] = uint8(x)
				}
			}
		}
	}
}

func (t *tile) setGrid(r *refBlock, w4, h4 int) {
	d := t.d
	for y := range h4 {
		fill(d.grid[(t.by+y)*d.bw+t.bx:][:w4], *r)
	}
}

// parseRow parses the superblock row that starts at line by4.
func (t *tile) parseRow(by4 int) bool {
	d := t.d
	t.out.rows = append(t.out.rows, len(t.out.blocks))
	t.left.start(d.h)
	t.by = by4
	bl := 1 - b2i(d.s.sb128)
	for x := t.x0; x < t.x1; x += d.sbStep {
		t.bx = x
		t.cdefIx = [4]int8{-1, -1, -1, -1}
		if d.restore {
			t.readRestoration()
		}
		if !t.superblock(bl, hasTR) {
			return false
		}
		if d.cdefIdx != nil {
			for i, v := range t.cdefIx {
				cx, cy := x>>4+i&1, by4>>4+i>>1
				if (d.s.sb128 || i == 0) && cx < d.w64 && cy < d.h64 {
					d.cdefIdx[cy*d.w64+cx] = v
				}
			}
		}
	}
	return true
}

// superblock parses a square region of the given level. edges tells which
// samples around the region are available.
func (t *tile) superblock(bl int, edges uint8) bool {
	d := t.d
	hsz := 16 >> bl
	fitsH, fitsV := d.bw > t.bx+hsz, d.bh > t.by+hsz
	tr, bot := edges&hasTR, edges&hasBL
	kids := [4]uint8{hasTR | hasBL, tr, hasTR | bot, 0}
	if !fitsH && !fitsV {
		return t.superblock(bl+1, kids[0])
	}
	i, j := (t.bx-t.x0)>>1, (t.by&31)>>1
	ctx := t.above.part[i]>>(4-bl)&1 | t.left.part[j]>>(4-bl)&1<<1
	cdf := &t.cdf.m.partition[bl][ctx]
	bp := partitionSplit
	switch {
	case fitsH && fitsV:
		bp = t.sym.symbol(cdf[:], int(partitionTypeCount[bl]))
	case fitsH:
		p := uint32(cdf[partitionV-1]) - uint32(cdf[partitionTTopSplit]) + uint32(cdf[partitionTLeftSplit-1])
		if bl != bl128x128 {
			p += uint32(cdf[partitionV4-1]) - uint32(cdf[partitionTRightSplit])
		}
		if t.sym.boolP(p) == 0 {
			bp = partitionH
		}
	default:
		p := uint32(cdf[partitionH-1]) - uint32(cdf[partitionH]) +
			uint32(cdf[partitionSplit-1]) - uint32(cdf[partitionTLeftSplit])
		if bl != bl128x128 {
			p += uint32(cdf[partitionH4-1]) - uint32(cdf[partitionH4])
		}
		if t.sym.boolP(p) == 0 {
			bp = partitionV
		}
	}
	if d.sx == 1 && d.sy == 0 {
		switch bp {
		case partitionV, partitionV4, partitionTLeftSplit, partitionTRightSplit:
			return false
		}
	}
	b0, b1 := int(blockSizes[bl][bp][0]), int(blockSizes[bl][bp][1])
	h0, h1 := edges|hasBL, bot
	v0, v1 := edges|hasTR, tr
	if bl == bl8x8 {
		h1 = edges & (hasBL | hasTR420)
		v1 = edges & (hasTR | hasBL420 | hasBL422)
	}
	x, y := t.bx, t.by
	at := func(dx, dy, bs int, e uint8) bool {
		t.bx, t.by = x+dx, y+dy
		return t.block(bs, e)
	}
	ok := true
	switch bp {
	case partitionNone:
		ok = at(0, 0, b0, edges)
	case partitionH:
		ok = at(0, 0, b0, h0) && (!fitsV || at(0, hsz, b0, h1))
	case partitionV:
		ok = at(0, 0, b0, v0) && (!fitsH || at(hsz, 0, b0, v1))
	case partitionSplit:
		if bl == bl8x8 {
			ok = at(0, 0, bs4x4, hasTR|hasBL) &&
				at(1, 0, bs4x4, tr|hasBL422) &&
				at(0, 1, bs4x4, edges|hasTR444) &&
				at(1, 1, bs4x4, edges&(hasTR420|hasBL420|hasBL422))
			break
		}
		for k, e := range kids {
			if k&1 != 0 && !fitsH || k&2 != 0 && !fitsV {
				continue
			}
			t.bx, t.by = x+k&1*hsz, y+k>>1*hsz
			if ok = t.superblock(bl+1, e); !ok {
				break
			}
		}
	case partitionTTopSplit:
		ok = at(0, 0, b0, hasTR|hasBL) && at(hsz, 0, b0, v1) && at(0, hsz, b1, h1)
	case partitionTBottomSplit:
		ok = at(0, 0, b0, h0) && at(0, hsz, b1, v0) && at(hsz, hsz, b1, 0)
	case partitionTLeftSplit:
		ok = at(0, 0, b0, hasTR|hasBL) && at(0, hsz, b0, h1) && at(hsz, 0, b1, v1)
	case partitionTRightSplit:
		ok = at(0, 0, b0, v0) && at(hsz, 0, b1, h0) && at(hsz, hsz, b1, 0)
	case partitionH4:
		mid := uint8(hasBL)
		if bl == bl16x16 {
			mid |= edges & hasTR420
		}
		q := hsz >> 1
		ok = at(0, 0, b0, h0) && at(0, q, b0, mid) && at(0, 2*q, b0, hasBL) &&
			(y+3*q >= d.bh || at(0, 3*q, b0, h1))
	case partitionV4:
		mid := uint8(hasTR)
		if bl == bl16x16 {
			mid |= edges & (hasBL420 | hasBL422)
		}
		q := hsz >> 1
		ok = at(0, 0, b0, v0) && at(q, 0, b0, mid) && at(2*q, 0, b0, hasTR) &&
			(x+3*q >= d.bw || at(3*q, 0, b0, v1))
	}
	t.bx, t.by = x, y
	if !ok {
		return false
	}
	if bp != partitionSplit || bl == bl8x8 {
		fill(t.above.part[i:i+max(hsz, 1)], alPartCtx[0][bl][bp])
		fill(t.left.part[j:j+max(hsz, 1)], alPartCtx[1][bl][bp])
	}
	return true
}

// lastSegmentID returns the segment that the area of a block had in the frame
// before.
func (t *tile) lastSegmentID(w4, h4 int) int {
	d := t.d
	if d.lastSegs == nil {
		return 0
	}
	v := uint8(maxSegments - 1)
	for y := range h4 {
		for _, s := range d.lastSegs[(t.by+y)*d.bw+t.bx:][:w4] {
			v = min(v, s)
		}
	}
	return int(v)
}

// segmentGuess returns the segment that neighbors suggest, and the context for
// another one.
func (t *tile) segmentGuess() (pred, ctx int) {
	m, st := t.d.segs, t.d.bw
	o := t.by*st + t.bx
	hasL, hasA := t.bx > t.x0, t.by > t.y0
	switch {
	case hasL && hasA:
		l, a, al := m[o-1], m[o-st], m[o-st-1]
		switch {
		case l == a && al == l:
			ctx = 2
		case l == a || al == l || a == al:
			ctx = 1
		}
		pred = int(l)
		if a == al {
			pred = int(a)
		}
	case hasL:
		pred = int(m[o-1])
	case hasA:
		pred = int(m[o-st])
	}
	return pred, ctx
}

// segmentID reads the segment of the block at the current position.
func (t *tile) segmentID(skipped bool) int {
	pred, ctx := t.segmentGuess()
	if skipped {
		return pred
	}
	last := t.d.h.segLast
	id := unfoldSegment(t.sym.symbol(t.cdf.m.segID[ctx][:], maxSegments-1), pred, last+1)
	if id < 0 || id > last {
		return 0
	}
	return id
}

// unfoldSegment undoes the mapping of segment numbers by distance from ref.
func unfoldSegment(diff, ref, n int) int {
	near := func() int {
		if diff&1 != 0 {
			return ref + (diff+1)>>1
		}
		return ref - diff>>1
	}
	switch {
	case ref == 0:
		return diff
	case ref >= n-1:
		return n - diff - 1
	case 2*ref < n:
		if diff <= 2*ref {
			return near()
		}
		return diff
	case diff <= 2*(n-ref-1):
		return near()
	}
	return n - diff - 1
}

// delta reads a signed quantizer or filter level step.
func (t *tile) delta(cdf *[4]uint16, res int) int {
	v := t.sym.symbol4(cdf)
	if v == 3 {
		n := 1 + t.sym.bits(3)
		v = t.sym.bits(n) + 1 + 1<<n
	}
	if v != 0 && t.sym.bit() != 0 {
		v = -v
	}
	return v << res
}

func (t *tile) block(bs int, edges uint8) bool {
	d, h, s := t.d, t.d.h, &t.sym
	m := &t.cdf.m
	dim := &blockDimensions[bs]
	bw4, bh4 := int(dim[0]), int(dim[1])
	w4, h4 := min(bw4, d.bw-t.bx), min(bh4, d.bh-t.by)
	ax, ly := t.bx-t.x0, t.by&31
	a, l := t.above, t.left
	b := block{bx: uint16(t.bx), by: uint16(t.by), bs: uint8(bs), edges: edges}
	b.chroma = !d.s.mono && (bw4 > d.sx || t.bx&1 != 0) && (bh4 > d.sy || t.by&1 != 0)

	t.seg = 0
	segPred := uint8(0)
	early := h.segEnabled && (h.segPreskip || !h.segUpdate)
	readSegment := func() {
		switch {
		case !h.segUpdate:
			t.seg = t.lastSegmentID(w4, h4)
			return
		case h.segTemporal && (early || !b.skip):
			segPred = uint8(s.bool(&t.cdf.mi.segPred[a.segPred[ax]+l.segPred[ly]]))
		}
		if segPred != 0 {
			t.seg = t.lastSegmentID(w4, h4)
		} else {
			t.seg = t.segmentID(!early && b.skip)
		}
		for y := range h4 {
			fill(d.segs[(t.by+y)*d.bw+t.bx:][:w4], uint8(t.seg))
		}
	}
	free := true // the segment does not decide about the references
	if early {
		readSegment()
		g := &h.seg[t.seg]
		free = g.ref < 0 && !g.global && !g.skip
	}
	if h.skipMode && free && min(bw4, bh4) > 1 {
		b.skipMode = s.bool(&t.cdf.mi.skipMode[a.skipMode[ax]+l.skipMode[ly]]) != 0
	}
	if b.skipMode || early && h.seg[t.seg].skip {
		b.skip = true
	} else {
		b.skip = s.bool(&m.skip[a.skip[ax]+l.skip[ly]]) != 0
	}
	if h.segEnabled && !early {
		readSegment()
	}
	if !b.skip {
		i := 0
		if d.s.sb128 {
			i = t.bx&16>>4 + t.by&16>>3
		}
		if t.cdefIx[i] < 0 {
			v := int8(s.bits(h.cdefBits))
			t.cdefIx[i] = v
			if bw4 > 16 {
				t.cdefIx[i+1] = v
			}
			if bh4 > 16 {
				t.cdefIx[i+2] = v
			}
			if bw4 > 16 && bh4 > 16 {
				t.cdefIx[i+3] = v
			}
		}
	}
	if h.deltaQ && (t.bx|t.by)&(d.sbStep-1) == 0 && (bw4 != d.sbStep || bh4 != d.sbStep || !b.skip) {
		if v := t.delta(&m.deltaQ, h.deltaQRes); v != 0 {
			t.setQ(clip(t.qidx+v, 1, 255))
		}
		if h.deltaLF {
			if h.deltaLFMulti {
				n := 4
				if d.s.mono {
					n = 2
				}
				for i := range n {
					t.lf[i] = clip(t.lf[i]+t.delta(&m.deltaLf[i+1], h.deltaLFRes), -63, 63)
				}
			} else {
				v := clip(t.lf[0]+t.delta(&m.deltaLf[0], h.deltaLFRes), -63, 63)
				t.lf = [4]int{v, v, v, v}
			}
			t.setLevels()
		}
	}

	switch {
	case !h.intra:
		b.inter = b.skipMode
		n := t.lookAround()
		if !b.inter {
			if g := &h.seg[t.seg]; h.segEnabled && (g.ref >= 0 || g.global) {
				b.inter = g.ref != 0
			} else {
				b.inter = s.bool(&t.cdf.mi.intra[n.intra()]) != 0
			}
		}
		if b.inter {
			t.interBlock(&b, w4, h4, &n)
		} else {
			t.intraBlock(&b, w4, h4)
		}
		fill(a.segPred[ax:ax+bw4], segPred)
		fill(l.segPred[ly:ly+bh4], segPred)
	case h.intrabc && s.bool(&t.cdf.intrabc) != 0:
		b.inter = true
		if !t.copyBlock(&b, w4, h4) {
			return false
		}
	default:
		t.intraBlock(&b, w4, h4)
	}
	t.note(&b)
	return true
}

// note tells later blocks what they need to know about one of either kind.
func (t *tile) note(b *block) {
	dim := &blockDimensions[b.bs]
	bw4, bh4 := int(dim[0]), int(dim[1])
	ax, ly := t.bx-t.x0, t.by&31
	a, l := t.above, t.left
	fill(a.skip[ax:ax+bw4], uint8(b2i(b.skip)))
	fill(l.skip[ly:ly+bh4], uint8(b2i(b.skip)))
	fill(a.intra[ax:ax+bw4], uint8(b2i(!b.inter)))
	fill(l.intra[ly:ly+bh4], uint8(b2i(!b.inter)))
	if !t.d.h.intra {
		fill(a.skipMode[ax:ax+bw4], uint8(b2i(b.skipMode)))
		fill(l.skipMode[ly:ly+bh4], uint8(b2i(b.skipMode)))
	}
}

// noteIntra tells later blocks what they need to know about an intra block.
func (t *tile) noteIntra(b *block) {
	d, h := t.d, t.d.h
	dim := &blockDimensions[b.bs]
	bw4, bh4 := int(dim[0]), int(dim[1])
	w4, h4 := min(bw4, d.bw-t.bx), min(bh4, d.bh-t.by)
	ax, ly := t.bx-t.x0, t.by&31
	a, l := t.above, t.left
	mode := b.yMode
	if mode == filterPred {
		mode = dcPred
	}
	td := &txDims[b.tx]
	fill(a.txIntra[ax:ax+bw4], int8(td.lw))
	fill(l.txIntra[ly:ly+bh4], int8(td.lh))
	fill(a.tx[ax:ax+bw4], int8(td.lw))
	fill(l.tx[ly:ly+bh4], int8(td.lh))
	fill(a.mode[ax:ax+bw4], mode)
	fill(l.mode[ly:ly+bh4], mode)
	if b.chroma {
		cx, cy := ax>>d.sx, ly>>d.sy
		fill(a.uvMode[cx:cx+(bw4+d.sx)>>d.sx], b.uvMode)
		fill(l.uvMode[cy:cy+(bh4+d.sy)>>d.sy], b.uvMode)
	}
	if !h.intra {
		for k := range 2 {
			fill(a.ref[k][ax:ax+bw4], -1)
			fill(l.ref[k][ly:ly+bh4], -1)
			fill(a.filter[k][ax:ax+bw4], 3)
			fill(l.filter[k][ly:ly+bh4], 3)
		}
		fill(a.join[ax:ax+bw4], joinNone)
		fill(l.join[ly:ly+bh4], joinNone)
	}
	if !h.intra || h.intrabc {
		t.setGrid(&refBlock{mv: [2]mv{noMV}, ref: [2]int8{0, -1}, bs: b.bs}, w4, h4)
	}
}

func isSmooth(m uint8) bool { return m >= smoothPred && m <= smoothHPred }

func (t *tile) intraBlock(b *block, w4, h4 int) {
	d, h, s := t.d, t.d.h, &t.sym
	m := &t.cdf.m
	bs := int(b.bs)
	dim := &blockDimensions[bs]
	bw4, bh4 := int(dim[0]), int(dim[1])
	ax, ly := t.bx-t.x0, t.by&31
	cx, cy := ax>>d.sx, ly>>d.sy
	cw4, ch4 := (bw4+d.sx)>>d.sx, (bh4+d.sy)>>d.sy
	a, l := t.above, t.left

	modes := &t.cdf.mi.yMode[sizeGroup[bs]]
	if h.intra {
		modes = &t.cdf.kfym[intraModeContext[a.mode[ax]]][intraModeContext[l.mode[ly]]]
	}
	mode := s.symbol(modes[:], nIntraPredModes-1)
	b.yMode = uint8(mode)
	angled := dim[2]+dim[3] >= 2
	if angled && mode >= vertPred && mode <= vertLeftPred {
		b.yAngle = int8(s.symbol(m.angleDelta[mode-vertPred][:], 6) - 3)
	}
	b.smoothY = a.intra[ax] != 0 && isSmooth(a.mode[ax]) || l.intra[ly] != 0 && isSmooth(l.mode[ly])
	if b.chroma {
		cfl := max(bw4, bh4) <= 8
		if h.lossless[t.seg] {
			cfl = cw4 == 1 && ch4 == 1
		}
		uv := s.symbol(m.uvMode[b2i(cfl)][mode][:], nUvIntraPredModes-2+b2i(cfl))
		b.uvMode = uint8(uv)
		if uv == cflPred {
			sign := s.symbol(m.cflSign[:], 7) + 1
			su, sv := sign/3, sign%3
			alpha := func(this, other int) int8 {
				if this == 0 {
					return 0
				}
				v := int8(s.symbol(m.cflAlpha[b2i(this == 2)*3+other][:], 15) + 1)
				if this == 1 {
					return -v
				}
				return v
			}
			b.cfl[0] = alpha(su, sv)
			b.cfl[1] = alpha(sv, su)
		} else if angled && uv >= vertPred && uv <= vertLeftPred {
			b.uvAngle = int8(s.symbol(m.angleDelta[uv-vertPred][:], 6) - 3)
		}
		b.smoothC = isSmooth(a.uvMode[cx]) || isSmooth(l.uvMode[cy])
	}

	if h.screenContent && max(bw4, bh4) <= 16 && bw4+bh4 >= 4 {
		sz := int(dim[2]+dim[3]) - 2
		if mode == dcPred {
			c := b2i(a.palY[ax] > 0) + b2i(l.palY[ly] > 0)
			if s.bool(&m.palY[sz][c]) != 0 {
				t.palette(b, 0, sz, ax, ly)
			}
		}
		if b.chroma && b.uvMode == dcPred {
			if s.bool(&m.palUv[b2i(b.pal[0] > 0)]) != 0 {
				t.palette(b, 1, sz, ax, ly)
			}
		}
	}
	if mode == dcPred && b.pal[0] == 0 && max(bw4, bh4) <= 8 && d.s.filterIntra &&
		s.bool(&m.useFilterIntra[bs]) != 0 {
		b.yMode = filterPred
		b.yAngle = int8(s.symbol(m.filterIntra[:], 4))
	}
	for p, n := range b.pal {
		if n == 0 {
			continue
		}
		if p == 0 {
			t.out.colors = append(t.out.colors, t.colors[0][:n]...)
			t.paletteIndex(0, int(n), bw4*4, bh4*4, w4*4, h4*4)
		} else {
			t.out.colors = append(t.out.colors, t.colors[1][:n]...)
			t.out.colors = append(t.out.colors, t.colors[2][:n]...)
			t.paletteIndex(1, int(n), cw4*4, ch4*4, (w4+d.sx)>>d.sx*4, (h4+d.sy)>>d.sy*4)
		}
	}

	if !h.lossless[t.seg] {
		b.tx = maxTxfmSizeForBs[bs][0]
		b.uvtx = maxTxfmSizeForBs[bs][d.layout]
		if td := &txDims[b.tx]; h.txSwitchable && td.max > tx4x4 {
			c := b2i(l.txIntra[ly] >= int8(td.lh)) + b2i(a.txIntra[ax] >= int8(td.lw))
			for n := s.symbol(m.txsz[td.max-1][c][:], min(int(td.max), 2)); n > 0; n-- {
				b.tx = txDims[b.tx].sub
			}
		}
	}

	b.level = t.lvl[t.seg][0][0]
	t.out.blocks = append(t.out.blocks, *b)
	t.residual(b, w4, h4)
	t.noteIntra(b)
	if h.screenContent {
		fill(a.palY[ax:ax+bw4], b.pal[0])
		fill(l.palY[ly:ly+bh4], b.pal[0])
		fill(a.palUV[ax:ax+bw4], b.pal[1])
		fill(l.palUV[ly:ly+bh4], b.pal[1])
		for p, n := range b.pal {
			if n > 0 {
				fill(a.colors[p][ax:ax+bw4], t.colors[p])
				fill(l.colors[p][ly:ly+bh4], t.colors[p])
			}
		}
	}
}

// residual parses the coefficients of an intra block in coding order.
func (t *tile) residual(b *block, w4, h4 int) {
	d := t.d
	dim := &blockDimensions[b.bs]
	bw4, bh4 := int(dim[0]), int(dim[1])
	ax, ly := t.bx-t.x0, t.by&31
	cx, cy := ax>>d.sx, ly>>d.sy
	a, l := t.above, t.left
	if b.skip {
		fill(a.lcoef[ax:ax+bw4], 0x40)
		fill(l.lcoef[ly:ly+bh4], 0x40)
		if b.chroma {
			for p := range 2 {
				fill(a.ccoef[p][cx:cx+(bw4+d.sx)>>d.sx], 0x40)
				fill(l.ccoef[p][cy:cy+(bh4+d.sy)>>d.sy], 0x40)
			}
		}
		return
	}
	td, ud := &txDims[b.tx], &txDims[b.uvtx]
	tw, th, uw, uh := int(td.w), int(td.h), int(ud.w), int(ud.h)
	cw4, ch4 := (w4+d.sx)>>d.sx, (h4+d.sy)>>d.sy
	for y0 := 0; y0 < h4; y0 += 16 {
		for x0 := 0; x0 < w4; x0 += 16 {
			for y := y0; y < min(h4, y0+16); y += th {
				for x := x0; x < min(w4, x0+16); x += tw {
					ca, cl := a.lcoef[ax+x:], l.lcoef[ly+y:]
					_, v := t.coefs(b, int(b.tx), 0, 0, ca, cl)
					fill(ca[:min(tw, w4-x)], v)
					fill(cl[:min(th, h4-y)], v)
				}
			}
			if !b.chroma {
				continue
			}
			for p := range 2 {
				for y := y0 >> d.sy; y < min(ch4, (y0+16)>>d.sy); y += uh {
					for x := x0 >> d.sx; x < min(cw4, (x0+16)>>d.sx); x += uw {
						ca, cl := a.ccoef[p][cx+x:], l.ccoef[p][cy+y:]
						_, v := t.coefs(b, int(b.uvtx), 1+p, 0, ca, cl)
						fill(ca[:min(uw, cw4-x)], v)
						fill(cl[:min(uh, ch4-y)], v)
					}
				}
			}
		}
	}
}

// mark notes what the filters need to know of a block.
func (d *job) mark(b *block) {
	dim := &blockDimensions[b.bs]
	bx, by := int(b.bx), int(b.by)
	w4, h4 := min(int(dim[0]), d.bw-bx), min(int(dim[1]), d.bh-by)
	if d.coded != nil && !b.skip {
		for y := by >> 1; y < (by+h4+1)>>1; y++ {
			fill(d.coded[y*d.bw>>1+bx>>1:][:(w4+bx&1+1)>>1], true)
		}
	}
	if d.lf[0] == nil {
		return
	}
	if b.inter {
		d.markInter(b, w4, h4, b.lossless)
	} else {
		d.markEdges(b, w4, h4)
	}
	if d.lvl != nil {
		for y := range h4 {
			fill(d.lvl[(by+y)*d.bw+bx:][:w4], b.level)
		}
	}
}

// markEdges records transform sizes for deblocking.
func (d *job) markEdges(b *block, w4, h4 int) {
	bx, by := int(b.bx), int(b.by)
	markTransforms(d.lf[0][by*d.bw+bx:], d.bw, w4, h4, int(b.tx))
	if b.chroma {
		d.markChroma(b, int(b.uvtx))
	}
}

// markInter does the same for an inter block. If it has no coefficients, the
// transforms inside do not count.
func (d *job) markInter(b *block, w4, h4 int, lossless bool) {
	m := d.lf[0][int(b.by)*d.bw+int(b.bx):]
	tx, uvtx := int(b.tx), int(b.uvtx)
	if lossless {
		tx, uvtx = tx4x4, tx4x4
	}
	if b.skip {
		markBlock(m, d.bw, w4, h4, tx)
	} else {
		td := &txDims[tx]
		tw, th := int(td.w), int(td.h)
		for y := 0; y < h4; y += th {
			for x := 0; x < w4; x += tw {
				d.eachTransform(b, tx, 0, x, y, x/tw, y/th, func(tx, x, y int) {
					td := &txDims[tx]
					markBlock(m[y*d.bw+x:], d.bw, min(int(td.w), w4-x), min(int(td.h), h4-y), tx)
				})
			}
		}
	}
	if b.chroma {
		d.markChroma(b, uvtx)
	}
}

func (d *job) markChroma(b *block, tx int) {
	x, y := int(b.bx)>>d.sx, int(b.by)>>d.sy
	w, h := d.bw>>d.sx, d.bh>>d.sy
	dim := &blockDimensions[b.bs]
	cw := min((int(dim[0])+d.sx)>>d.sx, w-x)
	ch := min((int(dim[1])+d.sy)>>d.sy, h-y)
	m := d.lf[1][y*w+x:]
	if b.inter && b.skip {
		markBlock(m, w, cw, ch, tx)
	} else {
		markTransforms(m, w, cw, ch, tx)
	}
}

// markBlock marks an area that has transform edges only at its border.
func markBlock(m []uint8, stride, w, h, tx int) {
	td := &txDims[tx]
	v := td.lw | td.lh<<3
	for y := range h {
		r := m[y*stride:][:w]
		if y == 0 {
			fill(r, v|0x80)
		} else {
			fill(r, v)
		}
		r[0] |= 0x40
	}
}

func markTransforms(m []uint8, stride, w, h, tx int) {
	td := &txDims[tx]
	v := td.lw | td.lh<<3
	tw, th := int(td.w)-1, int(td.h)-1
	for y := range h {
		r := m[y*stride:][:w]
		e := v
		if y&th == 0 {
			e |= 0x80
		}
		for x := range r {
			if x&tw == 0 {
				r[x] = e | 0x40
			} else {
				r[x] = e
			}
		}
	}
}

// palette reads the colours of plane p, and of V as well for chroma.
func (t *tile) palette(b *block, p, sz, ax, ly int) {
	s := &t.sym
	n := s.symbol(t.cdf.m.palSz[p][sz][:], 6) + 2
	b.pal[p] = uint8(n)
	al, ll := t.above.palY, t.left.palY
	if p > 0 {
		al, ll = t.above.palUV, t.left.palUV
	}
	left := t.left.colors[p][ly][:ll[ly]]
	var above []uint16
	if ly&15 != 0 {
		above = t.above.colors[p][ax][:al[ax]]
	}
	var cache [16]uint16
	nc := 0
	for len(left)+len(above) > 0 {
		var v uint16
		if len(above) == 0 || len(left) > 0 && left[0] < above[0] {
			v, left = left[0], left[1:]
		} else {
			v, above = above[0], above[1:]
		}
		if nc == 0 || cache[nc-1] != v {
			cache[nc] = v
			nc++
		}
	}
	var used [8]uint16
	nu := 0
	for i := 0; i < nc && nu < n; i++ {
		if s.bit() != 0 {
			used[nu] = cache[i]
			nu++
		}
	}
	bd := t.d.s.bitDepth
	limit := 1<<bd - 1
	pal := &t.colors[p]
	var fresh [8]uint16
	if nu < n {
		first := b2i(p == 0)
		v := s.bits(bd)
		fresh[nu] = uint16(v)
		if nu+1 < n {
			bits := bd - 3 + s.bits(2)
			for i := nu + 1; i < n; i++ {
				v = min(v+s.bits(bits)+first, limit)
				fresh[i] = uint16(v)
				if v+first >= limit {
					fill(fresh[i+1:n], uint16(limit))
					break
				}
				bits = min(bits, 1+log2(uint32(limit-v-first)))
			}
		}
	}
	i, j := 0, nu
	for k := range n {
		if i < nu && (j >= n || used[i] <= fresh[j]) {
			pal[k] = used[i]
			i++
		} else {
			pal[k] = fresh[j]
			j++
		}
	}
	if p == 0 {
		return
	}
	pal = &t.colors[2]
	if s.bit() == 0 {
		for i := range n {
			pal[i] = uint16(s.bits(bd))
		}
		return
	}
	bits := bd - 4 + s.bits(2)
	v := s.bits(bd)
	pal[0] = uint16(v)
	for i := 1; i < n; i++ {
		dv := s.bits(bits)
		if dv != 0 && s.bit() != 0 {
			dv = -dv
		}
		v = (v + dv) & limit
		pal[i] = uint16(v)
	}
}

// paletteIndex reads the colour map of a bw by bh block, of which w by h lies
// inside the picture, along diagonals.
func (t *tile) paletteIndex(p, n, bw, bh, w, h int) {
	s := &t.sym
	m := t.index[:bw*bh]
	cdf := &t.cdf.m.colorMap[p][n-2]
	m[0] = uint8(s.uniform(n))
	for i := 1; i < w+h-1; i++ {
		for x := min(i, w-1); x >= max(0, i-h+1); x-- {
			o := (i-x)*bw + x
			var order [8]uint8
			k, c := 1, 0
			switch {
			case x == 0:
				order[0] = m[o-bw]
			case x == i:
				order[0] = m[o-1]
			default:
				l, a, al := m[o-1], m[o-bw], m[o-bw-1]
				switch {
				case a == l && a == al:
					c = 4
					order[0] = a
				case a == l:
					c, k = 3, 2
					order[0], order[1] = a, al
				case a == al:
					c, k = 2, 2
					order[0], order[1] = al, l
				case l == al:
					c, k = 2, 2
					order[0], order[1] = al, a
				default:
					c, k = 1, 3
					order[0], order[1], order[2] = min(a, l), max(a, l), al
				}
			}
			v := s.symbol(cdf[c][:], n-1)
			if v < k {
				m[o] = order[v]
				continue
			}
			// The rest follow in numerical order.
			v -= k
			for q := uint8(0); q < 8; q++ {
				if q == order[0] || k > 1 && q == order[1] || k > 2 && q == order[2] {
					continue
				}
				if v == 0 {
					m[o] = q
					break
				}
				v--
			}
		}
	}
	for y := range h {
		if w < bw {
			fill(m[y*bw+w:(y+1)*bw], m[y*bw+w-1])
		}
	}
	for y := h; y < bh; y++ {
		copy(m[y*bw:(y+1)*bw], m[(h-1)*bw:])
	}
	t.out.index = append(t.out.index, m...)
}

func (t *tile) readRestoration() {
	d, h := t.d, t.d.h
	for p := range 3 {
		if h.lrType[p] == restoreNone {
			continue
		}
		sx, sy := 0, 0
		if p > 0 {
			sx, sy = d.sx, d.sy
		}
		g := &d.lr[p]
		u := h.lrUnit[p]
		// Units whose origin lies in this superblock.
		y0 := (t.by*4>>sy + 1<<u - 1) >> u
		y1 := ((t.by+d.sbStep)*4>>sy + 1<<u - 1) >> u
		num, den := 8, 8
		if h.w != h.upW {
			num = h.denom
		}
		r := den<<u - 1
		x0 := (t.bx*4*num>>sx + r) >> (u + 3)
		x1 := ((t.bx+d.sbStep)*4*num>>sx + r) >> (u + 3)
		for y := y0; y < min(y1, g.rows); y++ {
			for x := x0; x < min(x1, g.cols); x++ {
				t.restorationUnit(&g.units[y*g.cols+x], p)
			}
		}
	}
}

func (t *tile) restorationUnit(u *lrParams, p int) {
	s, m := &t.sym, &t.cdf.m
	typ := t.d.h.lrType[p]
	switch typ {
	case restoreSwitchable:
		typ = s.symbol(m.restoreSwitchable[:], 2)
		if typ > 0 {
			typ++
		}
	case restoreWiener:
		if s.bool(&m.restoreWiener) == 0 {
			typ = restoreNone
		}
	default:
		if s.bool(&m.restoreSgrproj) == 0 {
			typ = restoreNone
		}
	}
	u.typ = uint8(typ)
	ref := &t.lr[p]
	switch typ {
	case restoreWiener:
		for _, f := range []*[3]int8{&ref.v, &ref.h} {
			if p == 0 {
				f[0] = int8(s.subexp(int(f[0])+5, 16, 1) - 5)
			}
			f[1] = int8(s.subexp(int(f[1])+23, 32, 2) - 23)
			f[2] = int8(s.subexp(int(f[2])+17, 64, 3) - 17)
		}
		u.v, u.h = ref.v, ref.h
		if p > 0 {
			u.v[0], u.h[0] = 0, 0
		}
	case restoreSgrproj:
		set := s.bits(4)
		u.set = uint8(set)
		if sgrParams[set][0] != 0 {
			ref.w[0] = int8(s.subexp(int(ref.w[0])+96, 128, 4) - 96)
		} else {
			ref.w[0] = 0
		}
		if sgrParams[set][1] != 0 {
			ref.w[1] = int8(s.subexp(int(ref.w[1])+32, 128, 4) - 32)
		} else {
			ref.w[1] = int8(clip(128-int(ref.w[0]), -32, 95))
		}
		u.w = ref.w
	}
}
