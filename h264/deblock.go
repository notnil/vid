package h264

// strengths has the filter strength of the edges of a macroblock: vertical
// edges, then horizontal ones, with a byte for each 4 samples.
type strengths [2][4]uint32

// everywhere repeats a strength for all parts of an edge.
const everywhere = 0x01010101

// spread turns four bits into four bytes.
func spread(v uint32) uint32 { return v * 0x00204081 & everywhere }

// deblock filters a row of macroblocks, or a row of pairs.
func (c *recon[T]) deblock(w *worker, row int) {
	n := 1
	if w.mbaff {
		n = 2
	}
	for x := range w.mbw {
		for i := range n {
			w.mbx, w.mby = x, row+i
			w.xy = w.mby*w.mbw + x
			own := w.owner[w.xy]
			if own == 0 || own == lostOwner {
				continue
			}
			s := w.all[own-1]
			if s.noFilter == 1 {
				continue
			}
			w.s = s
			w.field = w.mbs[w.xy].kind&mbField != 0
			c.deblockMB(w)
		}
	}
}

// filterable reports if the edge to a neighbor is filtered.
func (w *worker) filterable(mb int) bool {
	o := w.owner[mb]
	return o != 0 && o != lostOwner && (w.s.noFilter == 0 || o == w.owner[w.xy])
}

func (c *recon[T]) deblockMB(w *worker) {
	m := &w.mbs[w.xy]
	left, up := -1, -1
	mixed := false // the pairs on the left and here differ
	if w.mbx > 0 && w.filterable(w.xy-1) {
		left = w.xy - 1
		mixed = w.mbaff && w.mbs[left].kind&mbField != m.kind&mbField
	}
	low := w.mby & 1
	twice := false // a frame macroblock below a pair of fields
	switch {
	case w.s.field:
		if w.mby > 1 && w.filterable(w.xy-2*w.mbw) {
			up = w.xy - 2*w.mbw
		}
	case !w.mbaff || !w.field && low == 1:
		if w.mby > 0 && w.filterable(w.xy-w.mbw) {
			up = w.xy - w.mbw
		}
	default:
		if above := w.xy - low*w.mbw - w.mbw; above >= 0 && w.filterable(above) {
			up = above // the lower one of the pair
			if w.mbs[above].kind&mbField != 0 {
				if !w.field {
					twice = true
				} else if low == 0 {
					up -= w.mbw
				}
			}
		}
	}
	var bs strengths
	w.strength(&bs, m, left, up, mixed, twice)

	if bs == (strengths{}) && !mixed && !twice {
		return
	}
	planes := 1
	if c.ch > 0 {
		planes = 3
	}
	// Both chroma planes together where their quantizers agree.
	same := func(mb int) bool { return mb < 0 || w.mbs[mb].qpc[0] == w.mbs[mb].qpc[1] }
	pair := c.cw == 8 && c.ch == 8 && !mixed && !twice && m.qpc[0] == m.qpc[1] && same(left) && same(up)
	if pair {
		planes = 2
	}
	for p := range planes {
		o, stride := c.origin(w, p)
		px := c.p[p]
		var second []T
		chroma := p > 0
		if chroma && pair {
			second = c.p[2]
		}
		qp := int(m.qp)
		of := func(mb int) int { return int(w.mbs[mb].qp) }
		bw, bh := 16, 16
		if chroma {
			qp = int(m.qpc[p-1])
			of = func(mb int) int { return int(w.mbs[mb].qpc[p-1]) }
			bw, bh = c.cw, c.ch
		}
		small := chroma && bw != 16
		skip := m.kind&mbT8 != 0 && !small
		if left >= 0 {
			if mixed {
				c.mixedEdge(w, p, o, stride, small, qp, of)
			} else if bs[0][0] != 0 {
				c.edges(w, px, second, o, 1, stride, bh, bs[0][0], (qp+of(left)+1)>>1, p, small)
			}
		}
		for e := 1; e < bw/4; e++ {
			if b := bs[0][e*4*4/bw&3]; b != 0 && (!skip || e&1 == 0) {
				c.edges(w, px, second, o+4*e, 1, stride, bh, b, qp, p, small)
			}
		}
		if up >= 0 {
			if twice {
				// Each field of the pair above is filtered with the lines of
				// the same parity below the edge.
				for f := range 2 {
					q := (qp + of(up-w.mbw+f*w.mbw) + 1) >> 1
					if b := w.topStrength(m, up-w.mbw+f*w.mbw); b != 0 {
						c.edges(w, px, second, o+f*stride, 2*stride, 1, bw, b, q, p, small)
					}
				}
			} else if bs[1][0] != 0 {
				c.edges(w, px, second, o, stride, 1, bw, bs[1][0], (qp+of(up)+1)>>1, p, small)
			}
		}
		for e := 1; e < bh/4; e++ {
			if b := bs[1][e*4*4/bh&3]; b != 0 && (!skip || e&1 == 0) {
				c.edges(w, px, second, o+4*e*stride, stride, 1, bw, b, qp, p, small)
			}
		}
	}
}

// limitTable has the limits by strength, negative for none.
var limitTable = func() (t [52][4]int8) {
	for i := range t {
		r := &tc0Table[i]
		t[i] = [4]int8{-1, int8(r[0]), int8(r[1]), int8(r[2])}
	}
	return
}()

// edges filters n lines along one edge, also in a second plane if there is one.
func (c *recon[T]) edges(w *worker, px, second []T, at, across, along, n int, bs uint32, qp, p int, small bool) {
	a := min(max(qp+w.s.alpha, 0), 51)
	b := min(max(qp+w.s.beta, 0), 51)
	depth := uint(c.depth[min(p, 1)] - 8)
	alpha, beta := int32(alphaTable[a])<<depth, int32(betaTable[b])<<depth
	if alpha == 0 || beta == 0 {
		return
	}
	if bs&0xFF == 4 {
		if second != nil {
			c.chromaPair(px, second, at, across, along, alpha, beta, nil, c.top[1])
		} else if small {
			c.strongChroma(px, at, across, along, n, alpha, beta)
		} else {
			c.strongLuma(px, at, across, along, n, alpha, beta)
		}
		return
	}
	tc := &c.limits
	row := &limitTable[a]
	for i := range tc {
		tc[i] = int32(row[bs&3]) << depth
		bs >>= 8
	}
	top := c.top[min(p, 1)]
	if second != nil {
		c.chromaPair(px, second, at, across, along, alpha, beta, tc, top)
	} else if small {
		c.edgeChroma(px, at, across, along, n/4, alpha, beta, tc, top)
	} else {
		c.edgeLuma(px, at, across, along, n/4, alpha, beta, tc, top)
	}
}

// strength fills in bs (clause 8.7.2.1), which is zero.
func (w *worker) strength(bs *strengths, m *mbInfo, left, up int, mixed, twice bool) {
	if m.kind&mbIntra != 0 {
		const inner = 3 * everywhere
		*bs = strengths{{4 * everywhere, inner, inner, inner}, {inner, inner, inner, inner}}
		if !w.field && (up < 0 || w.mbs[up].kind&mbField == 0) {
			bs[1][0] = 4 * everywhere
		}
		return
	}
	nz := uint32(m.nz)
	if left >= 0 && !mixed {
		l := &w.mbs[left]
		if l.kind&mbIntra != 0 {
			bs[0][0] = 4 * everywhere
		} else {
			coded := column(nz | uint32(l.nz)>>3)
			bs[0][0] = 2 * coded
			for y := range 4 {
				if coded>>(8*y)&1 == 0 && w.moved(w.xy, 4*y, left, 4*y+3) {
					bs[0][0] |= 1 << (8 * y)
				}
			}
		}
	}
	if up >= 0 && !twice {
		bs[1][0] = w.topStrength(m, up)
	}
	flat := m.kind&mbSkip != 0 && m.kind&mbDirect == 0 || w.still()
	if flat && nz == 0 {
		return
	}
	across, down := nz|nz<<1, nz|nz<<4
	for e := 1; e < 4; e++ {
		bs[0][e] = 2 * column(across>>e)
		bs[1][e] = 2 * spread(down>>(4*e)&15)
	}
	if flat {
		return
	}
	// With the large transform only the edges in the middle count, for chroma
	// too.
	step := 1
	if m.kind&mbT8 != 0 {
		step = 2
	}
	for e := step; e < 4; e += step {
		for i := range 4 {
			if a := 4*i + e; across>>a&1 == 0 && w.moved(w.xy, a, w.xy, a-1) {
				bs[0][e] |= 1 << (8 * i)
			}
			if a := 4*e + i; down>>a&1 == 0 && w.moved(w.xy, a, w.xy, a-4) {
				bs[1][e] |= 1 << (8 * i)
			}
		}
	}
}

// column takes bits 0, 4, 8 and 12 and turns them into bytes.
func column(v uint32) uint32 { return v&1 | v&0x10<<4 | v&0x100<<8 | v&0x1000<<12 }

// still reports if all blocks of the macroblock have the same motion.
func (w *worker) still() bool {
	p := w.pic
	for l := range 2 {
		id := (*[4]int32)(p.refIDs[l][4*w.xy:])
		if id[0] != id[1] || id[0] != id[2] || id[0] != id[3] {
			return false
		}
		if id[0] < 0 {
			continue
		}
		v := (*[16]mv)(p.mvs[l][16*w.xy:])
		row := [4]mv{v[0], v[0], v[0], v[0]}
		if *(*[4]mv)(v[0:]) != row || *(*[4]mv)(v[4:]) != row || *(*[4]mv)(v[8:]) != row || *(*[4]mv)(v[12:]) != row {
			return false
		}
	}
	return true
}

// topStrength is the strength of the edge to the macroblock above.
func (w *worker) topStrength(m *mbInfo, up int) uint32 {
	u := &w.mbs[up]
	if (m.kind|u.kind)&mbIntra != 0 {
		if (m.kind|u.kind)&mbField != 0 {
			return 3 * everywhere
		}
		return 4 * everywhere
	}
	coded := uint32(m.nz|u.nz>>12) & 15
	b := 2 * spread(coded)
	mixed := (m.kind^u.kind)&mbField != 0
	for x := range 4 {
		if coded>>x&1 == 0 && (mixed || w.moved(w.xy, x, up, 12+x)) {
			b |= 1 << (8 * x)
		}
	}
	return b
}

// moved reports if the motion of two blocks differs enough to filter between
// them.
func (w *worker) moved(ma, a, mb, b int) bool {
	p := w.pic
	ra, rb := 4*ma+a>>3<<1+a>>1&1, 4*mb+b>>3<<1+b>>1&1
	a0, a1 := p.refIDs[0][ra], p.refIDs[1][ra]
	b0, b1 := p.refIDs[0][rb], p.refIDs[1][rb]
	if !(a0 == b0 && a1 == b1 || a0 == b1 && a1 == b0) {
		return true
	}
	limit := int32(4)
	if w.field {
		limit = 2
	}
	a, b = 16*ma+a, 16*mb+b
	far := func(l int, i int, k int, j int) bool {
		v, u := p.mvs[l][i], p.mvs[k][j]
		return uint32(int32(v.x)-int32(u.x)+3) > 6 || abs(int32(v.y)-int32(u.y)) >= limit
	}
	// Vectors count only where there is a reference.
	straight := a0 >= 0 && a0 == b0 && far(0, a, 0, b) || a1 >= 0 && a1 == b1 && far(1, a, 1, b)
	if a0 == b0 && a1 == b1 {
		if a0 != a1 {
			return straight
		}
		return straight && (far(0, a, 1, b) || far(1, a, 0, b))
	}
	return a0 >= 0 && far(0, a, 1, b) || a1 >= 0 && far(1, a, 0, b)
}

// mixedEdge filters the left edge of a macroblock whose neighbors have the
// other field mode, line by line.
func (c *recon[T]) mixedEdge(w *worker, p, o, stride int, small bool, qp int, of func(int) int) {
	m := &w.mbs[w.xy]
	h := 16
	if small {
		h = c.ch
	}
	for y := range h {
		mb, _ := w.mixedLeft(y, h)
		// The line of luma that decides about this one.
		line := y
		if h == 8 {
			if w.field {
				line = 2 * y
			} else {
				line = y>>1<<2 + y&1
			}
		}
		_, yM := w.mixedLeft(line, 16)
		l := &w.mbs[mb]
		b := uint8(1)
		if (m.kind|l.kind)&mbIntra != 0 {
			b = 4
		} else if (m.nz>>(line>>2*4)|l.nz>>(yM>>2*4+3))&1 != 0 {
			b = 2
		}
		c.lineEdge(w, c.p[p], o+y*stride, b, (qp+of(mb)+1)>>1, p, small)
	}
}

func (c *recon[T]) lineEdge(w *worker, px []T, at int, b uint8, qp, p int, small bool) {
	n := 4
	if b == 4 {
		n = 1
	}
	c.edges(w, px, nil, at, 1, 0, n, uint32(b), qp, p, small)
}
