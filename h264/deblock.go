package h264

// strengths has the filter strength of the edges of a macroblock: vertical
// edges, then horizontal ones, for each 4 samples.
type strengths [2][4][4]uint8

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

	planes := 1
	if c.ch > 0 {
		planes = 3
	}
	for p := range planes {
		o, stride := c.origin(w, p)
		px := c.p[p]
		chroma := p > 0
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
			} else {
				c.edges(w, px, o, 1, stride, bh, &bs[0][0], (qp+of(left)+1)>>1, p, small)
			}
		}
		for e := 1; e < bw/4; e++ {
			if skip && e&1 != 0 {
				continue
			}
			c.edges(w, px, o+4*e, 1, stride, bh, &bs[0][e*4*4/bw], qp, p, small)
		}
		if up >= 0 {
			if twice {
				// Each field of the pair above is filtered with the lines of
				// the same parity below the edge.
				for f := range 2 {
					q := (qp + of(up-w.mbw+f*w.mbw) + 1) >> 1
					var b [4]uint8
					w.topStrength(&b, m, up-w.mbw+f*w.mbw, true)
					c.edges(w, px, o+f*stride, 2*stride, 1, bw, &b, q, p, small)
				}
			} else {
				c.edges(w, px, o, stride, 1, bw, &bs[1][0], (qp+of(up)+1)>>1, p, small)
			}
		}
		for e := 1; e < bh/4; e++ {
			if skip && e&1 != 0 {
				continue
			}
			c.edges(w, px, o+4*e*stride, stride, 1, bw, &bs[1][e*4*4/bh], qp, p, small)
		}
	}
}

// edges filters n lines along one edge.
func (c *recon[T]) edges(w *worker, px []T, at, across, along, n int, bs *[4]uint8, qp, p int, small bool) {
	if *bs == [4]uint8{} {
		return
	}
	a := min(max(qp+w.s.alpha, 0), 51)
	b := min(max(qp+w.s.beta, 0), 51)
	depth := uint(c.depth[min(p, 1)] - 8)
	alpha, beta := int32(alphaTable[a])<<depth, int32(betaTable[b])<<depth
	if alpha == 0 || beta == 0 {
		return
	}
	if bs[0] == 4 {
		if small {
			c.strongChroma(px, at, across, along, n, alpha, beta)
		} else {
			c.strongLuma(px, at, across, along, n, alpha, beta)
		}
		return
	}
	var tc [4]int32
	for i, s := range bs {
		tc[i] = -1
		if s > 0 {
			tc[i] = int32(tc0Table[a][(s-1)&3%3]) << depth
		}
	}
	top := c.top[min(p, 1)]
	if small {
		c.edgeChroma(px, at, across, along, n/4, alpha, beta, &tc, top)
	} else {
		c.edgeLuma(px, at, across, along, n/4, alpha, beta, &tc, top)
	}
}

// strength fills in bs (clause 8.7.2.1).
func (w *worker) strength(bs *strengths, m *mbInfo, left, up int, mixed, twice bool) {
	if m.kind&mbIntra != 0 {
		inner := [4]uint8{3, 3, 3, 3}
		*bs = strengths{{inner, inner, inner, inner}, {inner, inner, inner, inner}}
		bs[0][0] = [4]uint8{4, 4, 4, 4}
		if !w.field && (up < 0 || w.mbs[up].kind&mbField == 0) {
			bs[1][0] = [4]uint8{4, 4, 4, 4}
		}
		return
	}
	nz := m.nz
	if left >= 0 && !mixed {
		l := &w.mbs[left]
		if l.kind&mbIntra != 0 {
			bs[0][0] = [4]uint8{4, 4, 4, 4}
		} else {
			for y := range 4 {
				if (nz>>(4*y)|l.nz>>(4*y+3))&1 != 0 {
					bs[0][0][y] = 2
				} else if w.moved(w.xy, 4*y, left, 4*y+3) {
					bs[0][0][y] = 1
				}
			}
		}
	}
	if up >= 0 && !twice {
		w.topStrength(&bs[1][0], m, up, false)
	}
	flat := m.kind&mbSkip != 0 && m.kind&mbDirect == 0 || w.still()
	if flat && nz == 0 {
		return
	}
	for e := 1; e < 4; e++ {
		for i := range 4 {
			a := 4*i + e
			if (nz>>a|nz>>(a-1))&1 != 0 {
				bs[0][e][i] = 2
			} else if !flat && w.moved(w.xy, a, w.xy, a-1) {
				bs[0][e][i] = 1
			}
			a = 4*e + i
			if (nz>>a|nz>>(a-4))&1 != 0 {
				bs[1][e][i] = 2
			} else if !flat && w.moved(w.xy, a, w.xy, a-4) {
				bs[1][e][i] = 1
			}
		}
	}
}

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
func (w *worker) topStrength(b *[4]uint8, m *mbInfo, up int, twice bool) {
	u := &w.mbs[up]
	fields := (m.kind|u.kind)&mbField != 0
	if (m.kind|u.kind)&mbIntra != 0 {
		v := uint8(4)
		if fields {
			v = 3
		}
		*b = [4]uint8{v, v, v, v}
		return
	}
	mixed := (m.kind^u.kind)&mbField != 0
	for x := range 4 {
		b[x] = 0
		if (m.nz>>x|u.nz>>(12+x))&1 != 0 {
			b[x] = 2
		} else if mixed || w.moved(w.xy, x, up, 12+x) {
			b[x] = 1
		}
	}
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
	bs := [4]uint8{b}
	if b == 4 {
		c.edges(w, px, at, 1, 0, 1, &bs, qp, p, small)
		return
	}
	c.edges(w, px, at, 1, 0, 4, &bs, qp, p, small)
}
