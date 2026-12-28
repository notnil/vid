package h265

// Flags of each 4x4 block.
const (
	edgeTxV = 1 << iota // a transform block begins at the left
	edgeTxH             // or at the top
	edgeMvV             // the same for prediction blocks
	edgeMvH
	noFilter // samples that the loop filters leave alone
	isIntra
	hasCoefs // in the luma transform block
)

const (
	modePlanar = 0
	modeDC     = 1
	modeHor    = 10
	modeVer    = 26
)

// motion is how a block is predicted: a reference and a vector for each list.
type motion struct {
	mv  [2]mv
	ref [2]int8 // -1 if the list is not in use
}

// worker decodes one picture after another.
type worker struct {
	arith
	*picture
	s     *slice
	pps   *pps
	rec   reconstructor
	rec8  *recon[uint8]
	rec16 *recon[uint16]

	// Maps of the picture.
	owner  []*header // by coding tree block in raster order
	sao    []saoParams
	mode   []uint8 // luma prediction mode of each 4x4 block
	flags  []uint8 // of each 4x4 block
	motion []motion
	depths []uint8 // coding quadtree depth of each 8x8 block, and skipped
	qps    []int8  // of each 8x8 block
	w4, w8 int

	rice [4]uint8 // statistics of the coefficient sizes

	// Contexts at the end of the last slice segment and after the second
	// block of a row.
	ended, second         contexts
	endedRice, secondRice [4]uint8

	ctbX, ctbY int  // position of the coding tree block in samples
	left, up   bool // whether the neighboring coding tree blocks can be used
	upLeft     bool
	upRight    bool

	lumaQP     int // of the current coding unit
	predQP     int
	lastQP     int // of the coding unit before
	deltaCoded bool
	adjCoded   bool
	adj        [3]int
	bypassed   bool // the coding unit skips transform and quantization
	intra      bool
	cuX, cuY   int
	cuLog      int
	part       int
	chromaMode [4]uint8
	derived    [4]bool // the chroma mode is that of luma

	reached int // coding tree blocks that are done, in tile order
	rows    int // rows that have been filtered
	damage  bool
	coefs   [32 * 32]int32
	block   residual
	luma    [32 * 32]int32 // luma residual for cross component prediction
	inputs  lanesBuf
	merged  [5]motion
	unit    motion // of the current prediction unit
	noOwner header
}

const skipped = 0x80 // in depths

// decode decodes a picture.
func (w *worker) decode(p *picture) {
	s := p.sps
	w.picture, w.pps = p, p.slices[0].pps
	w.maps(s)
	if s.deep() {
		if w.rec16 == nil {
			w.rec16 = new(recon[uint16])
		}
		w.rec = w.rec16
	} else {
		if w.rec8 == nil {
			w.rec8 = new(recon[uint8])
		}
		w.rec = w.rec8
	}
	w.rec.start(w)
	w.reached, w.rows, w.damage = 0, 0, false
	w.bypassed, w.deltaCoded, w.adjCoded, w.adj = false, false, false, [3]int{}
	n := s.ctbW * s.ctbH
	for i, sl := range p.slices {
		sl.end = n
		if i+1 < len(p.slices) {
			sl.end = p.slices[i+1].addr
		}
		w.conceal(sl.header, sl.addr)
		if !w.slice(sl) {
			w.damage = true
			clear(w.coefs[:])
			w.conceal(sl.header, sl.end)
		}
	}
	w.conceal(p.slices[0].header, n)
	if w.damage {
		p.damaged.Store(true)
	}
	for i, r := range p.refs {
		r.release()
		p.refs[i] = nil
	}
	p.slices, p.refs = nil, nil
	clear(w.owner)
	w.arith.data = nil
	w.picture, w.pps, w.s = nil, nil, nil
	p.finish()
	close(p.done)
	p.release()
}

func resize[T any](s []T, n int) []T {
	if cap(s) < n {
		return make([]T, n)
	}
	s = s[:n]
	clear(s)
	return s
}

// maps makes room for what is noted of each block.
func (w *worker) maps(s *sps) {
	w.w4, w.w8 = (s.w+3)>>2, (s.w+7)>>3
	h4, h8 := (s.h+3)>>2, (s.h+7)>>3
	w.owner = resize(w.owner, s.ctbW*s.ctbH)
	w.sao = resize(w.sao, s.ctbW*s.ctbH)
	w.mode, w.flags = resize(w.mode, w.w4*h4), resize(w.flags, w.w4*h4)
	w.depths, w.qps = resize(w.depths, w.w8*h8), resize(w.qps, w.w8*h8)
	if n := w.w4 * h4; cap(w.motion) < n {
		w.motion = make([]motion, n)
	} else {
		w.motion = w.motion[:n]
	}
}

// conceal fills in the coding tree blocks up to an address in tile order.
func (w *worker) conceal(h *header, to int) {
	for ; w.reached < to; w.finished() {
		w.damage = true
		w.noOwner = header{sps: h.sps, pps: h.pps, start: w.reached, kind: sliceI, noDeblock: true}
		rs := int(w.pps.toRast[w.reached])
		w.owner[rs] = &w.noOwner
		x, y := rs%w.sps.ctbW<<w.sps.ctb, rs/w.sps.ctbW<<w.sps.ctb
		cw, ch := min(1<<w.sps.ctb, w.sps.w-x), min(1<<w.sps.ctb, w.sps.h-y)
		fill(w.flags, w.w4, x>>2, y>>2, cw>>2, ch>>2, isIntra)
		fill(w.mode, w.w4, x>>2, y>>2, cw>>2, ch>>2, modeDC)
		fill(w.depths, w.w8, x>>3, y>>3, cw>>3, ch>>3, 0)
		fill(w.qps, w.w8, x>>3, y>>3, cw>>3, ch>>3, int8(h.qp))
		w.sao[rs] = saoParams{}
		var ref *picture
		if len(w.refs) > 0 {
			ref = w.refs[0]
			ref.wait(min(y+ch, w.sps.h-8))
		}
		w.rec.conceal(w, ref, x, y, cw, ch)
	}
}

// finished counts a coding tree block. It filters the rows that are complete.
func (w *worker) finished() {
	p, s := w.pps, w.sps
	rs := int(p.toRast[w.reached])
	w.rec.keepLine(w, rs%s.ctbW, rs/s.ctbW)
	w.reached++
	if (rs+1)%s.ctbW != 0 {
		return
	}
	// The tiles to the left are done by now, if there are any.
	row := rs/s.ctbW + 1
	for ; w.rows < row; w.rows++ {
		w.keepMotion(w.rows)
		w.rec.filter(w, w.rows)
		if w.rows+1 < s.ctbH {
			w.advance((w.rows+1)<<s.ctb - 8)
		}
	}
}

// keepMotion stores what later pictures need of the motion in a row of coding
// tree blocks.
func (w *worker) keepMotion(row int) {
	s := w.sps
	w16 := (s.w + 15) >> 4
	for y := row << s.ctb >> 4; y < min((row+1)<<s.ctb, s.h+15)>>4; y++ {
		out := w.picture.motion[y*w16:][:w16]
		from, flags := w.motion[4*y*w.w4:], w.flags[4*y*w.w4:]
		for x := range out {
			k := &out[x]
			k.lists, k.long = 0, 0
			if flags[4*x]&isIntra != 0 {
				continue
			}
			m := &from[4*x]
			h := w.owner[y<<4>>s.ctb*s.ctbW+x<<4>>s.ctb]
			k.mv = m.mv
			for l, r := range m.ref {
				if r >= 0 {
					k.lists |= 1 << l
					k.poc[l] = h.pocs[l][r&15]
					if h.longTerm[l][r&15] {
						k.long |= 1 << l
					}
				}
			}
		}
	}
}

// slice decodes a slice segment.
func (w *worker) slice(sl *slice) bool {
	h, p, s := sl.header, w.pps, w.sps
	w.s = sl
	w.start(sl.data, 0)
	kind := 0
	if h.kind != sliceI {
		kind = 1
		if (h.kind == sliceB) != h.cabacInit {
			kind = 2
		}
	}
	if !sl.dependent {
		w.lumaQP, w.lastQP = h.qp, h.qp
		w.adj = [3]int{}
	}
	for ts := sl.addr; ts < sl.end; ts++ {
		rs := int(p.toRast[ts])
		x, y := rs%s.ctbW, rs/s.ctbW
		w.owner[rs] = h
		newTile := ts == 0 || p.tileOf[rs] != p.tileOf[p.toRast[ts-1]]
		newRow := p.wavefront && (x == 0 || p.tileOf[rs] != p.tileOf[rs-1])
		if ts > sl.addr && (newTile && p.tiles || newRow) {
			// The next substream begins at a whole byte.
			if !w.terminate() {
				return false
			}
			w.start(sl.data, w.bytePos())
		}
		switch {
		case newTile:
			w.ctx.init(kind, h.qp)
			w.rice = [4]uint8{}
			w.lumaQP, w.lastQP = h.qp, h.qp
		case newRow:
			w.lumaQP, w.lastQP = h.qp, h.qp
			// The contexts carry on from the second block of the row above.
			if y > 0 && x+1 < s.ctbW && w.same(rs, rs-s.ctbW+1) {
				w.ctx, w.rice = w.second, w.secondRice
			} else {
				w.ctx.init(kind, h.qp)
				w.rice = [4]uint8{}
			}
		case ts == sl.addr && sl.dependent:
			w.ctx, w.rice = w.ended, w.endedRice
		case ts == sl.addr:
			w.ctx.init(kind, h.qp)
			w.rice = [4]uint8{}
		}
		if !w.treeBlock(rs, x, y) || w.overrun() {
			return false
		}
		if p.wavefront && x > 0 && p.tileOf[rs] == p.tileOf[rs-1] && (x == 1 || p.tileOf[rs] != p.tileOf[rs-2]) {
			w.second, w.secondRice = w.ctx, w.rice
		}
		end := w.terminate()
		w.finished()
		if end {
			w.ended, w.endedRice = w.ctx, w.rice
			return ts+1 == sl.end
		}
	}
	return false
}

// same reports whether two coding tree blocks, given by raster address, belong
// to the same slice and tile. The second one may not have been decoded.
func (w *worker) same(a, b int) bool {
	return w.owner[a] == w.owner[b] && w.pps.tileOf[a] == w.pps.tileOf[b]
}

func (w *worker) treeBlock(rs, x, y int) bool {
	s := w.sps
	w.ctbX, w.ctbY = x<<s.ctb, y<<s.ctb
	w.left = x > 0 && w.same(rs, rs-1)
	w.up = y > 0 && w.same(rs, rs-s.ctbW)
	w.upLeft = x > 0 && y > 0 && w.same(rs, rs-s.ctbW-1)
	w.upRight = y > 0 && x+1 < s.ctbW && w.same(rs, rs-s.ctbW+1)
	if w.s.saoOn[0] || w.s.saoOn[1] {
		w.readSao(rs)
	}
	return w.quadtree(w.ctbX, w.ctbY, s.ctb, 0)
}

// usable reports whether the 4x4 block at luma position (nx, ny) has been
// decoded before the one at (x, y) and may be used to predict it.
func (w *worker) usable(x, y, nx, ny int) bool {
	s := w.sps
	size := 1 << s.ctb
	if nx < 0 || ny < 0 || nx >= s.w || ny >= s.h {
		return false
	}
	dx, dy := nx-w.ctbX, ny-w.ctbY
	switch {
	case dy >= size:
		return false
	case dy < 0:
		if dx < 0 {
			return w.upLeft
		}
		if dx >= size {
			return w.upRight
		}
		return w.up
	case dx < 0:
		return w.left
	case dx >= size:
		return false
	}
	return zorder[dy>>2&15][dx>>2&15] < zorder[(y-w.ctbY)>>2&15][(x-w.ctbX)>>2&15]
}

// zorder numbers the 4x4 blocks of a coding tree block.
var zorder = func() (t [16][16]uint8) {
	for y := range 16 {
		for x := range 16 {
			for b := range 4 {
				t[y][x] |= uint8(x>>b&1<<(2*b) | y>>b&1<<(2*b+1))
			}
		}
	}
	return t
}()

func (w *worker) quadtree(x, y, lg, depth int) bool {
	s, p := w.sps, w.pps
	size := 1 << lg
	split := lg > s.minCb
	if split && x+size <= s.w && y+size <= s.h {
		ctx := ctxSplit
		at := y>>3*w.w8 + x>>3
		if (x > w.ctbX || w.left) && int(w.depths[at-1]&^skipped) > depth {
			ctx++
		}
		if (y > w.ctbY || w.up) && int(w.depths[at-w.w8]&^skipped) > depth {
			ctx++
		}
		split = w.bin(ctx) != 0
	}
	if p.cuDelta && lg >= s.ctb-p.deltaDepth {
		w.deltaCoded = false
		a, b := w.lastQP, w.lastQP
		at := y>>3*w.w8 + x>>3
		if x > w.ctbX {
			a = int(w.qps[at-1])
		}
		if y > w.ctbY {
			b = int(w.qps[at-w.w8])
		}
		w.predQP = (a + b + 1) >> 1
		w.lumaQP = w.predQP
	}
	if w.s.chromaAdj && lg >= s.ctb-p.chromaDepth {
		w.adjCoded = false
	}
	if !split {
		return w.codingUnit(x, y, lg, depth)
	}
	half := size >> 1
	for i := range 4 {
		cx, cy := x+i&1*half, y+i>>1*half
		if cx < s.w && cy < s.h && !w.quadtree(cx, cy, lg-1, depth+1) {
			return false
		}
	}
	return true
}

func fill[T any](p []T, stride, x, y, w, h int, v T) {
	for j := range h {
		row := p[(y+j)*stride+x:][:w]
		for i := range row {
			row[i] = v
		}
	}
}

// Ways to divide a coding unit for prediction.
const (
	part2Nx2N = iota
	part2NxN
	partNx2N
	partNxN
	part2NxnU
	part2NxnD
	partnLx2N
	partnRx2N
)

func (w *worker) codingUnit(x, y, lg, depth int) bool {
	s, p := w.sps, w.pps
	size := 1 << lg
	w.cuX, w.cuY, w.cuLog = x, y, lg
	w.bypassed = p.bypass && w.bin(ctxBypass) != 0
	w.intra, w.part = true, part2Nx2N
	mark := uint8(0)
	if w.bypassed {
		mark = noFilter
	}
	at8 := y>>3*w.w8 + x>>3
	inter := w.s.kind != sliceI
	if inter {
		ctx := ctxSkip
		if (x > w.ctbX || w.left) && w.depths[at8-1]&skipped != 0 {
			ctx++
		}
		if (y > w.ctbY || w.up) && w.depths[at8-w.w8]&skipped != 0 {
			ctx++
		}
		if w.bin(ctx) != 0 {
			w.intra = false
			if mark != 0 {
				fill(w.flags, w.w4, x>>2, y>>2, size>>2, size>>2, mark)
			}
			fill(w.mode, w.w4, x>>2, y>>2, size>>2, size>>2, modeDC)
			fill(w.depths, w.w8, x>>3, y>>3, size>>3, size>>3, uint8(depth)|skipped)
			fill(w.qps, w.w8, x>>3, y>>3, size>>3, size>>3, int8(w.lumaQP))
			w.edge(x, y, size, size, edgeTxV|edgeTxH)
			ok := w.predictionUnit(x, y, size, size, 0, true)
			w.lastQP = w.lumaQP
			return ok
		}
		w.intra = w.bin(ctxPredMode) != 0
	}
	fill(w.depths, w.w8, x>>3, y>>3, size>>3, size>>3, uint8(depth))
	if !w.intra || lg == s.minCb {
		w.part = w.partMode(lg)
	}
	ok := true
	if w.intra {
		mark |= isIntra
		raw := w.part == part2Nx2N && s.pcm && lg >= s.pcmMin && lg <= s.pcmMax && w.terminate()
		if raw && s.pcmNoFilter {
			mark |= noFilter
		}
		fill(w.flags, w.w4, x>>2, y>>2, size>>2, size>>2, mark)
		if raw {
			fill(w.mode, w.w4, x>>2, y>>2, size>>2, size>>2, modeDC)
			w.edge(x, y, size, size, edgeTxV|edgeTxH)
			ok = w.raw(x, y, lg)
		} else {
			w.modes(x, y, lg, w.part == partNxN)
			ok = w.transformTree(x, y, x, y, lg, 0, 0, [2]uint8{3, 3})
		}
	} else {
		if mark != 0 {
			fill(w.flags, w.w4, x>>2, y>>2, size>>2, size>>2, mark)
		}
		fill(w.mode, w.w4, x>>2, y>>2, size>>2, size>>2, modeDC)
		w.edge(x, y, size, size, edgeTxV|edgeTxH)
		merged := false
		half, quarter := size/2, size/4
		switch w.part {
		case part2Nx2N:
			merged = w.bin(ctxMergeFlag) != 0
			ok = w.predictionUnit(x, y, size, size, 0, merged)
		case part2NxN:
			ok = w.pair(x, y, size, half, 0, half)
		case partNx2N:
			ok = w.pair(x, y, half, size, half, 0)
		case part2NxnU:
			ok = w.pair(x, y, size, quarter, 0, quarter)
		case part2NxnD:
			ok = w.pair(x, y, size, size-quarter, 0, size-quarter)
		case partnLx2N:
			ok = w.pair(x, y, quarter, size, quarter, 0)
		case partnRx2N:
			ok = w.pair(x, y, size-quarter, size, size-quarter, 0)
		default:
			for i := range 4 {
				px, py := x+i&1*half, y+i>>1*half
				w.edge(px, py, half, half, edgeMvV|edgeMvH)
				ok = ok && w.predictionUnit(px, py, half, half, i, w.bin(ctxMergeFlag) != 0)
			}
		}
		if ok && (merged || w.bin(ctxRootCbf) != 0) {
			ok = w.transformTree(x, y, x, y, lg, 0, 0, [2]uint8{3, 3})
		}
	}
	fill(w.qps, w.w8, x>>3, y>>3, size>>3, size>>3, int8(w.lumaQP))
	w.lastQP = w.lumaQP
	return ok
}

// pair predicts a coding unit in two parts. The first has the given size, and
// the second lies at dx, dy from it.
func (w *worker) pair(x, y, pw, ph, dx, dy int) bool {
	size := 1 << w.cuLog
	if !w.predictionUnit(x, y, pw, ph, 0, w.bin(ctxMergeFlag) != 0) {
		return false
	}
	w.edge(x+dx, y+dy, size-dx, size-dy, edgeMvV|edgeMvH)
	return w.predictionUnit(x+dx, y+dy, size-dx, size-dy, 1, w.bin(ctxMergeFlag) != 0)
}

func (w *worker) partMode(lg int) int {
	if w.bin(ctxPart) != 0 {
		return part2Nx2N
	}
	if w.intra {
		return partNxN
	}
	s := w.sps
	flat := w.bin(ctxPart+1) != 0
	switch {
	case lg == s.minCb:
		if flat {
			return part2NxN
		}
		if lg == 3 || w.bin(ctxPart+2) != 0 {
			return partNx2N
		}
		return partNxN
	case !s.amp || w.bin(ctxPart+3) != 0:
		if flat {
			return part2NxN
		}
		return partNx2N
	}
	v := int(w.bypass())
	if flat {
		return part2NxnU + v
	}
	return partnLx2N + v
}

// modes reads the intra prediction modes of a coding unit.
func (w *worker) modes(x, y, lg int, split bool) {
	parts, size := 1, 1<<lg
	if split {
		parts, size = 4, size>>1
	}
	var given [4]bool
	for i := range parts {
		given[i] = w.bin(ctxPrevIntra) != 0
	}
	var luma [4]int
	for i := range parts {
		px, py := x+i&1*size, y+i>>1*size
		at := py>>2*w.w4 + px>>2
		a, b := modeDC, modeDC
		if px > w.ctbX || w.left {
			a = int(w.mode[at-1])
		}
		if py > w.ctbY { // the row above does not count
			b = int(w.mode[at-w.w4])
		}
		cand := candidates(a, b)
		m := 0
		if given[i] {
			if w.bypass() != 0 {
				m = 1 + int(w.bypass())
			}
			m = cand[m]
		} else {
			m = unlisted(cand, int(w.bypassBits(5)))
		}
		luma[i] = m
		fill(w.mode, w.w4, px>>2, py>>2, size>>2, size>>2, uint8(m))
	}
	kind := w.sps.arrayType()
	if kind == 0 {
		return
	}
	if kind != 3 {
		parts = 1
	}
	for i := range parts {
		m := luma[i]
		if w.derived[i] = w.bin(ctxChroma) == 0; !w.derived[i] {
			if c := chromaModes[w.bypassBits(2)]; c == m {
				m = 34
			} else {
				m = c
			}
		}
		if kind == 2 {
			m = int(mode422[m])
		}
		w.chromaMode[i] = uint8(m)
	}
	if parts == 1 {
		for i := 1; i < 4; i++ {
			w.chromaMode[i], w.derived[i] = w.chromaMode[0], w.derived[0]
		}
	}
}

var chromaModes = [4]int{modePlanar, modeVer, modeHor, modeDC}

// candidates are the likely modes of a block between neighbors with modes a
// and b.
func candidates(a, b int) [3]int {
	if a == b {
		if a < 2 {
			return [3]int{modePlanar, modeDC, modeVer}
		}
		return [3]int{a, 2 + (a+29)&31, 2 + (a-1)&31}
	}
	switch {
	case a != modePlanar && b != modePlanar:
		return [3]int{a, b, modePlanar}
	case a != modeDC && b != modeDC:
		return [3]int{a, b, modeDC}
	}
	return [3]int{a, b, modeVer}
}

// unlisted returns mode number i of those that are not candidates.
func unlisted(c [3]int, i int) int {
	if c[0] > c[1] {
		c[0], c[1] = c[1], c[0]
	}
	if c[0] > c[2] {
		c[0], c[2] = c[2], c[0]
	}
	if c[1] > c[2] {
		c[1], c[2] = c[2], c[1]
	}
	for _, v := range c {
		if i >= v {
			i++
		}
	}
	return i
}

// raw reads a coding unit of plain samples.
func (w *worker) raw(x, y, lg int) bool {
	at := w.bytePos()
	if at >= len(w.data) {
		return false
	}
	r := bitReader{b: w.data[at:]}
	w.rec.raw(w, &r, x, y, lg)
	w.start(w.data, at+(r.pos+7)>>3)
	return !r.over
}

// edge marks the left and top of a block for the deblocking filter.
func (w *worker) edge(x, y, bw, bh int, marks uint8) {
	if w.s.noDeblock {
		return
	}
	at := y>>2*w.w4 + x>>2
	ctb, across := w.sps.ctb, w.sps.ctbW
	if x&7 == 0 && x > 0 && (x > w.ctbX || w.crossing(y>>ctb*across+x>>ctb, -1)) {
		v := marks & (edgeTxV | edgeMvV)
		for i := range bh >> 2 {
			w.flags[at+i*w.w4] |= v
		}
	}
	if y&7 == 0 && y > 0 && (y > w.ctbY || w.crossing(y>>ctb*across+x>>ctb, -across)) {
		v := marks & (edgeTxH | edgeMvH)
		row := w.flags[at:][:bw>>2]
		for i := range row {
			row[i] |= v
		}
	}
}

// crossing reports whether the filters work across the edge between the coding
// tree block at rs and the one at rs+d.
func (w *worker) crossing(rs, d int) bool {
	a, b := w.owner[rs], w.owner[rs+d]
	if a != b {
		// The later of the two slices decides.
		late := a
		if b.start > a.start {
			late = b
		}
		if !late.across {
			return false
		}
	}
	return w.pps.acrossTiles || w.pps.tileOf[rs] == w.pps.tileOf[rs+d]
}

// transformTree decodes the residual quadtree below (x, y). The bits of cbf
// tell which chroma blocks of the parent have coefficients.
func (w *worker) transformTree(x, y, bx, by, lg, depth, idx int, cbf [2]uint8) bool {
	s := w.sps
	split := false
	var forced bool
	limit := 0
	if w.intra {
		limit = s.maxDepth[1]
		if w.part == partNxN {
			limit++
			forced = depth == 0
		}
	} else {
		limit = s.maxDepth[0]
		forced = limit == 0 && w.part != part2Nx2N && depth == 0
	}
	switch {
	case lg > s.maxTb:
		split = true
	case lg > s.minTb && depth < limit && !(w.intra && forced):
		split = w.bin(ctxSplitTx+5-lg) != 0
	default:
		split = forced && lg > s.minTb
	}
	kind := s.arrayType()
	if kind == 0 {
		cbf = [2]uint8{}
	} else if lg > 2 || kind == 3 {
		for c := range cbf {
			if cbf[c] == 0 {
				continue
			}
			v := uint8(w.bin(ctxCbfChroma + depth))
			if kind == 2 && (!split || lg == 3) {
				v |= uint8(w.bin(ctxCbfChroma+depth)) << 1
			}
			cbf[c] = v
		}
	}
	if split {
		half := 1 << (lg - 1)
		for i := range 4 {
			if !w.transformTree(x+i&1*half, y+i>>1*half, x, y, lg-1, depth+1, i, cbf) {
				return false
			}
		}
		return true
	}
	chroma := cbf[0]|cbf[1] != 0
	luma := true
	if w.intra || depth != 0 || chroma {
		ctx := ctxCbfLuma
		if depth == 0 {
			ctx++
		}
		luma = w.bin(ctx) != 0
	}
	if luma || chroma {
		if w.pps.cuDelta && !w.deltaCoded {
			w.deltaQP()
		}
		if chroma && w.s.chromaAdj && !w.bypassed && !w.adjCoded {
			w.adjCoded = true
			w.adj = [3]int{}
			if w.bin(ctxChromaAdj) != 0 {
				i := 0
				for i < len(w.pps.chromaOffset)-1 && w.bin(ctxChromaAdjIdx) != 0 {
					i++
				}
				w.adj = w.pps.chromaOffset[i]
			}
		}
	}
	size := 1 << lg
	w.edge(x, y, size, size, edgeTxV|edgeTxH)
	if luma {
		for j := range size >> 2 {
			row := w.flags[(y>>2+j)*w.w4+x>>2:][:size>>2]
			for i := range row {
				row[i] |= hasCoefs
			}
		}
	}
	if w.intra || luma {
		w.reconstruct(x, y, lg, 0, int(w.mode[y>>2*w.w4+x>>2]), luma, 0)
	}
	if kind == 0 {
		return true
	}
	part := 0
	if kind == 3 {
		if w.intra && w.part == partNxN {
			// The quarter of the coding unit that the block lies in.
			half := 1 << (s.minCb - 1)
			part = x&half>>(s.minCb-1) | y&half>>(s.minCb-1)<<1
		}
	} else if lg == 2 {
		if idx != 3 {
			return true
		}
		x, y = bx, by
	} else {
		lg--
	}
	if !w.intra && !chroma && !w.pps.crossComponent {
		return true
	}
	mode := int(w.chromaMode[part])
	x, y = x>>s.subX, y>>s.subY
	for c := 1; c <= 2; c++ {
		scale := 0
		if w.pps.crossComponent && luma && (!w.intra || w.derived[part]) {
			scale = w.crossScale(c - 1)
		}
		w.reconstruct(x, y, lg, c, mode, cbf[c-1]&1 != 0, scale)
		if kind == 2 {
			w.reconstruct(x, y+1<<lg, lg, c, mode, cbf[c-1]&2 != 0, 0)
		}
	}
	return true
}

func (w *worker) crossScale(c int) int {
	n := 0
	for n < 4 && w.bin(ctxResScale+4*c+n) != 0 {
		n++
	}
	if n == 0 {
		return 0
	}
	if w.bin(ctxResSign+c) != 0 {
		return -1 << (n - 1)
	}
	return 1 << (n - 1)
}

func (w *worker) deltaQP() {
	w.deltaCoded = true
	n := 0
	for n < 5 && w.bin(ctxQPDelta+min(n, 1)) != 0 {
		n++
	}
	if n == 5 {
		k := 0
		for k < 6 && w.bypass() != 0 {
			k++
		}
		n += 1<<k - 1 + int(w.bypassBits(k))
	}
	if n != 0 && w.bypass() != 0 {
		n = -n
	}
	off := 6 * (w.sps.depth[0] - 8)
	m := 52 + off
	w.lumaQP = ((w.predQP+n+m+off)%m+m)%m - off
}
