package h264

// Kinds of macroblocks, as a bit set.
const (
	mbI4 = 1 << iota
	mbI8
	mbI16
	mbPCM
	mbInter
	mbSkip
	mbDirect // B_Skip and B_Direct_16x16
	mbT8     // 8x8 transform
	mbField

	mbIntra = mbI4 | mbI8 | mbI16 | mbPCM
)

// mbInfo is what the neighbors of a macroblock need to know about it. Arrays
// of eight hold the bottom row of 4x4 blocks, then the right column.
type mbInfo struct {
	kind   uint16
	nz     uint16 // luma blocks with coefficients, in raster order
	qp     int8
	qpc    [2]int8
	cbp    uint8 // four bits for luma, two for chroma
	dc     uint8 // planes with coded DC coefficients
	chroma uint8 // intra chroma mode
	direct uint8 // 8x8 blocks with direct prediction
	modes  [8]int8
	counts [3][8]uint8 // coefficients per block
	mvd    [2][8][2]uint8
}

// Neighborhood caches are 8 blocks wide. The current macroblock starts at the
// second row and fifth column, after its left neighbors. The size is rounded up
// so that indexes can be masked.
const cacheSize = 64

func at(x, y int) int { return y*8 + x + 12 }

// place names a row of 4x4 blocks of a macroblock.
type place struct {
	mb  int32 // or -1
	row int8
}

const notThere = -2 // reference index of blocks that do not exist

// zorder maps 4x4 blocks in raster order to their order in the stream, which
// is its own inverse.
var zorder = [16]uint8{0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15}

// worker decodes the macroblocks of one picture at a time.
type worker struct {
	cabac cabac
	r     bitReader
	mbw   int
	mbh   int

	pic   *picture
	s     *slice
	owner []uint16 // number of the slice that a macroblock belongs to, or zero
	mbs   []mbInfo
	all   []*slice // by number

	total   int  // addresses of the frame or field
	reached int  // everything before this address is decoded
	rows    int  // that are complete, after deblocking
	inOrder bool // slices follow each other from top to bottom

	// The current macroblock.
	mbx, mby int
	xy       int
	field    bool // a field macroblock, or in a field
	mbaff    bool
	kind     uint16
	qp       int
	qpc      [2]int
	lastDQP  bool
	nextSkip int // of the bottom macroblock in a pair: 0, 1, or -1 if unknown
	bypass   bool

	// Neighbors.
	a, b, c, d int // macroblocks or -1; a is the first on the left
	left       [4]place
	leftC      [4]place // for 8 rows of chroma
	pairs      uint8    // left neighbors of the other kind: 1 frame, 2 field

	counts [3][cacheSize]uint8
	modes  [cacheSize]int8
	refs   [2][cacheSize]int8
	mvs    [2][cacheSize]mv
	mvds   [2][cacheSize][2]uint8
	direct [cacheSize]bool

	// Prediction.
	modeC   int
	mode16  int
	shape   int // of inter partitions
	sub     [4]uint8
	subPred [4]uint8 // lists in use, 1 and 2
	subDir  [4]bool
	cbp     int

	// Residual, transposed. Bits of coded are blocks in stream order that
	// have more than the DC coefficient.
	coefs  [3 * 256]int32
	coded  [3]uint16
	intact bool // the slice failed, but its last macroblock is complete
	dirty  bool

	implicit bool
	rec      reconstructor
	rec8     *recon[uint8]
	rec16    *recon[uint16]
	damage   bool
}

// Partitions of inter macroblocks.
const (
	shape16x16 = iota
	shape16x8
	shape8x16
	shape8x8
)

// neighborRows finds what is left of the rows y of a macroblock h rows high
// in frames that mix pairs of frame and field macroblocks (table 6-4).
func (w *worker) mixedLeft(y, h int) (mb, yM int) {
	pair := w.xy - w.mby&1*w.mbw - 1
	low := w.mby & 1
	other := w.mbs[pair].kind&mbField != 0
	switch {
	case other == w.field:
		return pair + low*w.mbw, y
	case !w.field: // a frame macroblock next to fields
		return pair + y&1*w.mbw, (y + low*h) >> 1
	}
	y = 2*y + low
	if y < h {
		return pair, y
	}
	return pair + w.mbw, y - h
}

// findNeighbors sets the addresses of the neighbors for the current position
// and field mode.
func (w *worker) findNeighbors() {
	n := uint16(w.s.number)
	own := func(ok bool, mb int) int {
		if ok && w.owner[mb] == n {
			return mb
		}
		return -1
	}
	inX, inC := w.mbx > 0, w.mbx < w.mbw-1
	w.pairs = 0
	if !w.mbaff {
		up := w.mbw
		first := w.mby == 0
		if w.s.field {
			up *= 2
			first = w.mby < 2
		}
		w.a = own(inX, w.xy-1)
		w.b, w.c, w.d = -1, -1, -1
		if !first {
			w.b = own(true, w.xy-up)
			w.c = own(inC, w.xy-up+1)
			w.d = own(inX, w.xy-up-1)
		}
		for i := range 4 {
			w.left[i] = place{int32(w.a), int8(i)}
			w.leftC[i] = w.left[i]
		}
		return
	}
	low := w.mby & 1
	pair := w.xy - low*w.mbw
	above := pair - 2*w.mbw
	first := w.mby < 2
	// up picks the macroblock above from a pair.
	up := func(ok bool, p int) int {
		if own(ok, p) < 0 {
			return -1
		}
		if w.field && low == 0 && w.mbs[p].kind&mbField != 0 {
			return p
		}
		return p + w.mbw
	}
	w.a = own(inX, pair-1)
	if !w.field && low == 1 {
		w.b = w.xy - w.mbw
		w.c = -1
		w.d = w.a // only good for the samples and as a flag; see diagonal
	} else {
		w.b = up(!first, above)
		w.c = up(!first && inC, above+1)
		w.d = up(!first && inX, above-1)
	}
	if w.a < 0 {
		for i := range 4 {
			w.left[i] = place{-1, 0}
		}
		w.leftC = w.left
		return
	}
	if other := w.mbs[w.a].kind&mbField != 0; other != w.field {
		w.pairs = 1
		if other {
			w.pairs = 2
		}
	}
	for i := range 4 {
		mb, y := w.mixedLeft(4*i, 16)
		w.left[i] = place{int32(mb), int8(y >> 2)}
		mb, y = w.mixedLeft(4*i&7, 8)
		w.leftC[i] = place{int32(mb), int8(y >> 2)}
	}
	w.a = int(w.left[0].mb)
}

// loadCounts fills the cache of coefficient counts.
func (w *worker) loadCounts() {
	intra := w.kind&mbIntra != 0
	missing := uint8(64) // for CAVLC: not available
	if w.s.pps.cabac {
		missing = 0
		if intra {
			missing = 1
		}
	}
	// Data partitioning hides the coefficients of inter macroblocks.
	hide := intra && w.s.pps.constrained && w.s.partitioned
	bh := 4
	for p := range 3 {
		c := &w.counts[p]
		left := &w.left
		if p > 0 {
			cw, ch := chromaSize(w.s.sps)
			if cw == 0 {
				break
			}
			bh = ch / 4
			if ch == 8 {
				left = &w.leftC
			}
		}
		if w.b < 0 {
			for x := range 4 {
				c[at(x, -1)] = missing
			}
		} else {
			t := &w.mbs[w.b]
			if hide && t.kind&mbIntra == 0 {
				*(*[4]uint8)(c[at(0, -1):]) = [4]uint8{}
			} else {
				*(*[4]uint8)(c[at(0, -1):]) = *(*[4]uint8)(t.counts[p][:])
			}
		}
		for y := range bh {
			l := left[y]
			v := missing
			if l.mb >= 0 {
				t := &w.mbs[l.mb]
				v = t.counts[p][4+l.row&3]
				if hide && t.kind&mbIntra == 0 {
					v = 0
				}
			}
			c[at(-1, y)] = v
			*(*[4]uint8)(c[at(0, y):]) = [4]uint8{}
		}
	}
}

func (w *worker) storeCounts(m *mbInfo) {
	bw, bh := 4, 4
	for p := range 3 {
		if p > 0 {
			cw, ch := chromaSize(w.s.sps)
			if cw == 0 {
				return
			}
			bw, bh = cw/4, ch/4
		}
		c := &w.counts[p]
		*(*[4]uint8)(m.counts[p][:]) = *(*[4]uint8)(c[at(0, bh-1):])
		for y := range bh {
			m.counts[p][4+y] = c[at(bw-1, y)]
		}
	}
}

// loadModes fills the cache of intra prediction modes. Modes are -1 where
// there is no block, and 2 (DC) where a block has none.
func (w *worker) loadModes() {
	get := func(mb, i int) int8 {
		if mb < 0 {
			return -1
		}
		switch k := w.mbs[mb].kind; {
		case k&(mbI4|mbI8) != 0:
			return w.mbs[mb].modes[i]
		case k&mbInter != 0 && w.s.pps.constrained:
			return -1
		}
		return 2
	}
	for i := range 4 {
		w.modes[at(i, -1)] = get(w.b, i)
		w.modes[at(-1, i)] = get(int(w.left[i].mb), 4+int(w.left[i].row))
	}
}

// loadMotion fills the caches of vectors and references.
func (w *worker) loadMotion() {
	p := w.pic
	for l := range w.s.kindLists() {
		refs, mvs := &w.refs[l], &w.mvs[l]
		for y := range 4 {
			refs[at(4, y)] = notThere
		}
		get := func(i, mb, x, y int) {
			if mb < 0 {
				refs[i], mvs[i] = notThere, mv{}
				return
			}
			r := p.refIdx[l][4*mb+y>>1<<1+x>>1]
			v := mv{}
			if r >= 0 {
				v = p.mvs[l][16*mb+4*y+x]
				if w.mbaff {
					r, v = w.adapt(mb, r, v)
				}
			}
			refs[i], mvs[i] = r, v
		}
		if w.b >= 0 && !w.mbaff {
			r := p.refIdx[l][4*w.b+2:][:2]
			refs[at(0, -1)], refs[at(1, -1)], refs[at(2, -1)], refs[at(3, -1)] = r[0], r[0], r[1], r[1]
			*(*[4]mv)(mvs[at(0, -1):]) = *(*[4]mv)(p.mvs[l][16*w.b+12:])
			// Vectors of unused references read as zero.
			if r[0] < 0 {
				mvs[at(0, -1)], mvs[at(1, -1)] = mv{}, mv{}
			}
			if r[1] < 0 {
				mvs[at(2, -1)], mvs[at(3, -1)] = mv{}, mv{}
			}
		} else {
			for x := range 4 {
				get(at(x, -1), w.b, x, 3)
			}
		}
		get(at(4, -1), w.c, 0, 3)
		get(at(-1, -1), w.d, 3, 3)
		for y := range 4 {
			get(at(-1, y), int(w.left[y].mb), 3, int(w.left[y].row))
		}
		if !w.s.pps.cabac {
			continue
		}
		ds := &w.mvds[l]
		getD := func(i, mb, k int) {
			v := [2]uint8{}
			if mb >= 0 {
				v = w.mbs[mb].mvd[l][k]
				if w.mbaff {
					if f := w.mbs[mb].kind&mbField != 0; f && !w.field {
						v[1] = uint8(min(2*int(v[1]), 255))
					} else if !f && w.field {
						v[1] /= 2
					}
				}
			}
			ds[i] = v
		}
		for i := range 4 {
			getD(at(i, -1), w.b, i)
			getD(at(-1, i), int(w.left[i].mb), 4+int(w.left[i].row))
		}
	}
	if w.s.pps.cabac {
		for i := range 4 {
			w.direct[at(i, -1)] = w.b >= 0 && w.mbs[w.b].direct>>(2+i>>1)&1 != 0
			l := w.left[i]
			w.direct[at(-1, i)] = l.mb >= 0 && w.mbs[l.mb].direct>>(uint(l.row)>>1<<1+1)&1 != 0
		}
	}
}

// adapt converts motion of a macroblock to the field mode of the current one.
func (w *worker) adapt(mb int, r int8, v mv) (int8, mv) {
	if f := w.mbs[mb].kind&mbField != 0; f && !w.field {
		return r >> 1, mv{v.x, v.y * 2}
	} else if !f && w.field {
		return r << 1, mv{v.x, v.y / 2}
	}
	return r, v
}

// diagonal returns the neighbor D of the block at x, y where the caches do not
// have it: left of a macroblock whose left neighbors have the other mode.
func (w *worker) diagonal(l, y int) (int8, mv) {
	mb, yM := w.mixedLeft(4*y-1, 16)
	r := w.pic.refIdx[l][4*mb+yM>>3<<1+1]
	if r < 0 {
		return r, mv{}
	}
	return w.adapt(mb, r, w.pic.mvs[l][16*mb+yM>>2<<2+3])
}

// predict returns the motion vector prediction for the partition at x, y that
// is n blocks wide (clause 8.4.1.3).
func (w *worker) predict(l, x, y, n int, r int8) mv {
	refs, mvs := &w.refs[l], &w.mvs[l]
	i := at(x, y)
	ra, rb := refs[(i-1)&63], refs[(i-8)&63]
	ma, mb := mvs[(i-1)&63], mvs[(i-8)&63]
	// The block up and to the right exists if it comes earlier in the stream.
	rc, mc := int8(notThere), mv{}
	if y == 0 {
		rc, mc = refs[(i-8+n)&63], mvs[(i-8+n)&63]
	} else if x+n < 4 && zorder[(4*y-4+x+n)&15] < zorder[(4*y+x)&15] {
		rc, mc = refs[(i-8+n)&63], mvs[(i-8+n)&63]
	}
	if rc == notThere {
		if x == 0 && w.pairs != 0 && (y > 0 || w.mby&1 == 1 && !w.field) {
			rc, mc = w.diagonal(l, y)
		} else {
			rc, mc = refs[(i-9)&63], mvs[(i-9)&63]
		}
	}
	same := 0
	var only mv
	if ra == r {
		same++
		only = ma
	}
	if rb == r {
		same++
		only = mb
	}
	if rc == r {
		same++
		only = mc
	}
	if same == 1 {
		return only
	}
	if same == 0 && rb == notThere && rc == notThere && ra != notThere {
		return ma
	}
	return mv{median(ma.x, mb.x, mc.x), median(ma.y, mb.y, mc.y)}
}

func median(a, b, c int16) int16 { return max(min(a, b), min(max(a, b), c)) }

// predictPart is predict with the rules for 16x8 and 8x16 partitions.
func (w *worker) predictPart(l, part int, r int8) mv {
	refs, mvs := &w.refs[l], &w.mvs[l]
	switch {
	case w.shape == shape16x8 && part == 0:
		if i := at(0, -1); refs[i] == r {
			return mvs[i]
		}
		return w.predict(l, 0, 0, 4, r)
	case w.shape == shape16x8:
		if i := at(-1, 2); refs[i] == r {
			return mvs[i]
		}
		return w.predict(l, 0, 2, 4, r)
	case part == 0:
		if i := at(-1, 0); refs[i] == r {
			return mvs[i]
		}
		return w.predict(l, 0, 0, 2, r)
	}
	i := at(4, -1)
	if refs[i] == notThere {
		i = at(1, -1)
	}
	if refs[i] == r {
		return mvs[i]
	}
	return w.predict(l, 2, 0, 2, r)
}

func (w *worker) fillMV(l, x, y, bw, bh int, v mv) {
	m := &w.mvs[l]
	for j := range bh {
		row := m[at(x, y+j):][:bw]
		for i := range row {
			row[i] = v
		}
	}
}

func (w *worker) fillRef(l, x, y, bw, bh int, r int8) {
	m := &w.refs[l]
	for j := range bh {
		row := m[at(x, y+j):][:bw]
		for i := range row {
			row[i] = r
		}
	}
}

// storeMotion copies the motion of the macroblock to the picture.
func (w *worker) storeMotion() {
	p := w.pic
	for l := range 2 {
		ri := (*[4]int8)(p.refIdx[l][4*w.xy:])
		id := (*[4]int32)(p.refIDs[l][4*w.xy:])
		if l >= w.s.kindLists() || w.kind&mbIntra != 0 {
			*ri = [4]int8{-1, -1, -1, -1}
			*id = [4]int32{-1, -1, -1, -1}
			continue
		}
		used := false
		for i := range 4 {
			r := w.refs[l][at(i&1*2, i&2)]
			if r < 0 {
				ri[i], id[i] = -1, -1
				continue
			}
			used = true
			ri[i] = r
			id[i] = w.refID(l, int(r))
		}
		if used {
			m := (*[16]mv)(p.mvs[l][16*w.xy:])
			for y := range 4 {
				*(*[4]mv)(m[4*y:]) = *(*[4]mv)(w.mvs[l][at(0, y):])
			}
		}
	}
}

// refID identifies the picture or field that a reference index stands for.
func (w *worker) refID(l, r int) int32 {
	if w.mbaff && w.field {
		return w.s.lists[l][r>>1&31].pic.id<<2 | int32(w.parity(r))
	}
	return w.s.lists[l][r&31].id()
}

// parity is the field that an index refers to in a field macroblock of a
// frame: even ones have that of the macroblock.
func (w *worker) parity(r int) uint8 {
	if (r^w.mby)&1 == 0 {
		return top
	}
	return bottom
}
