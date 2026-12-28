package h264

// choice is how to code a macroblock.
type choice struct {
	kind   uint16
	shape  int
	lists  [4]uint8 // in use by the 8x8 blocks, 1 and 2
	refs   [2][4]int8
	mvs    [2][4]mv
	direct int // 8x8 blocks with direct prediction

	modes  [16]int8 // of 4x4 blocks in raster order
	mode16 int
	modeC  int

	qp    int
	cbp   int
	nz    uint16 // luma blocks with coefficients, in raster order
	nzC   uint8  // blocks of Cb, then of Cr
	dc    uint8  // planes with DC coefficients
	level *levels
}

// levels has the quantized coefficients in the order of the scan: 4x4 or 8x8
// blocks of luma in the order of the stream, blocks of both chroma planes, and
// the DC coefficients.
type levels struct {
	luma   [256]int16
	chroma [2][64]int16
	dc     [16]int16
	dcC    [2][4]int16
}

// inferred derives the motion of direct blocks.
type inferred struct {
	lists [4]uint8
	refs  [2]int8
	mvs   [2][4]mv
	ok    bool
}

// setDirect puts the motion of direct prediction for block i in the caches.
func (w *worker) setDirect(d *inferred, i int) {
	x, y := i&1*2, i&2
	for l := range 2 {
		w.fillRef(l, x, y, 2, 2, d.refs[l])
		w.fillMV(l, x, y, 2, 2, d.mvs[l][i])
	}
}

// setSkip puts the motion of a skipped macroblock in the caches.
func (w *worker) setSkip(c *choice, d *inferred) {
	if w.s.kind == sliceB {
		for i := range 4 {
			w.setDirect(d, i)
		}
		return
	}
	w.fillRef(0, 0, 0, 4, 4, 0)
	w.fillMV(0, 0, 0, 4, 4, c.mvs[0][0])
}

func (w *worker) skipContext() int {
	ctx := 11
	if w.s.kind == sliceB {
		ctx = 24
	}
	if w.a >= 0 && w.mbs[w.a].kind&mbSkip == 0 {
		ctx++
	}
	if w.b >= 0 && w.mbs[w.b].kind&mbSkip == 0 {
		ctx++
	}
	return ctx
}

func flag(b bool) int {
	if b {
		return 1
	}
	return 0
}

// writeMacroblock writes a macroblock that is not skipped. The caches of
// motion, modes and counts must have the neighbors; the function adds the
// macroblock to them. It returns the quantizer that is in effect after it.
func (w *worker) writeMacroblock(e *binEncoder, c *choice, d *inferred, m *mbInfo) int {
	s := w.s
	w.kind = c.kind
	*m = mbInfo{kind: c.kind, cbp: uint8(c.cbp), dc: c.dc, nz: c.nz}
	eight := s.pps.transform8x8
	if s.kind != sliceI {
		e.bit(w.skipContext(), 0)
	}
	if c.kind&mbIntra != 0 {
		w.writeIntraType(e, c)
		if c.kind&(mbI4|mbI8) != 0 {
			if eight {
				w.writeTransform(e, c.kind&mbT8 != 0)
			}
			w.writeModes(e, c, m)
		}
		w.writeChromaMode(e, c.modeC)
		m.chroma = uint8(c.modeC)
		eight = false
	} else {
		w.writeInter(e, c, d, m)
	}
	if c.kind&mbI16 == 0 {
		w.writeCBP(e, c.cbp)
		if eight && c.cbp&15 != 0 {
			w.writeTransform(e, c.kind&mbT8 != 0)
		}
	}
	if c.cbp == 0 && c.kind&mbI16 == 0 {
		w.lastDQP = false
		return w.qp
	}
	delta := c.qp - w.qp
	if delta > 25 {
		delta -= 52
	} else if delta < -26 {
		delta += 52
	}
	ctx := 60 + flag(w.lastDQP)
	v := 2*delta - 1
	if delta <= 0 {
		v = -2 * delta
	}
	for ; v > 0; v-- {
		e.bit(ctx, 1)
		ctx = 62 + (ctx-60)>>1
	}
	e.bit(ctx, 0)
	w.lastDQP = delta != 0
	w.writeResidual(e, c, m)
	return c.qp
}

func (w *worker) writeIntraType(e *binEncoder, c *choice) {
	ctx, first := 17, false
	switch w.s.kind {
	case sliceI:
		ctx, first = 3, true
	case sliceP:
		e.bit(14, 1)
	case sliceB:
		w.writeTypeB(e, 13)
		ctx = 32
	}
	big := flag(c.kind&mbI16 != 0)
	k := 0
	if first {
		inc := 0
		if w.a >= 0 && w.mbs[w.a].kind&(mbI4|mbI8) == 0 {
			inc++
		}
		if w.b >= 0 && w.mbs[w.b].kind&(mbI4|mbI8) == 0 {
			inc++
		}
		e.bit(ctx+inc, big)
		ctx += 2
		k = 1
	} else {
		e.bit(ctx, big)
	}
	if big == 0 {
		return
	}
	e.end(false) // not I_PCM
	e.bit(ctx+1, flag(c.cbp&15 != 0))
	chroma := c.cbp >> 4
	e.bit(ctx+2, flag(chroma != 0))
	if chroma != 0 {
		e.bit(ctx+2+k, chroma>>1)
	}
	e.bit(ctx+3+k, c.mode16>>1)
	e.bit(ctx+3+2*k, c.mode16&1)
}

// writeTypeB writes the bins of a type of B macroblock: what typeB returns, -1
// for direct prediction, or 13 before intra types.
func (w *worker) writeTypeB(e *binEncoder, bins int) {
	ctx := 27
	if w.a >= 0 && w.mbs[w.a].kind&mbDirect == 0 {
		ctx++
	}
	if w.b >= 0 && w.mbs[w.b].kind&mbDirect == 0 {
		ctx++
	}
	if bins < 0 {
		e.bit(ctx, 0)
		return
	}
	e.bit(ctx, 1)
	if bins >= 64 { // one of the types with a list for all
		e.bit(30, 0)
		e.bit(32, bins&1)
		return
	}
	e.bit(30, 1)
	n := 4
	v := bins
	if bins >= 32 { // five bins
		n = 5
		v = bins - 32
	}
	e.bit(31, v>>(n-1)&1)
	for i := n - 2; i >= 0; i-- {
		e.bit(32, v>>i&1)
	}
}

// typeB returns what writeTypeB takes for a type from 1 to 22.
func typeB(t int) int {
	switch {
	case t <= 2:
		return 64 + t - 1
	case t <= 10:
		return t - 3
	case t == 11:
		return 14
	case t == 22:
		return 15
	}
	return 32 + t + 4 // four bins from 8 to 12, then the last
}

// numberB maps shape and lists to the type of a B macroblock.
var numberB = func() (n [3][4][4]uint8) {
	for t := 1; t < 22; t++ {
		n[typesB[t][0]][typesB[t][1]][typesB[t][2]] = uint8(t)
	}
	return n
}()

func (w *worker) writeInter(e *binEncoder, c *choice, d *inferred, m *mbInfo) {
	s := w.s
	lists := s.kindLists()
	for l := range lists {
		for y := range 4 {
			*(*[4][2]uint8)(w.mvds[l][at(0, y):]) = [4][2]uint8{}
		}
	}
	for y := range 4 {
		*(*[4]bool)(w.direct[at(0, y):]) = [4]bool{}
	}
	if s.kind == sliceP {
		e.bit(14, 0)
		switch c.shape {
		case shape16x16, shape8x8:
			e.bit(15, 0)
			e.bit(16, flag(c.shape == shape8x8))
		default:
			e.bit(15, 1)
			e.bit(17, flag(c.shape == shape16x8))
		}
	} else if c.kind&mbDirect != 0 {
		w.writeTypeB(e, -1)
		m.direct = 15
		for i := range 4 {
			w.setDirect(d, i)
		}
		return
	} else if c.shape == shape8x8 {
		w.writeTypeB(e, typeB(22))
	} else {
		second := 0
		switch c.shape {
		case shape16x8:
			second = int(c.lists[2])
		case shape8x16:
			second = int(c.lists[1])
		}
		w.writeTypeB(e, typeB(int(numberB[c.shape][c.lists[0]][second])))
	}
	if c.shape == shape8x8 {
		for i := range 4 {
			if s.kind == sliceP {
				e.bit(21, 1)
				continue
			}
			if c.direct>>i&1 != 0 {
				e.bit(36, 0)
				w.setDirect(d, i)
				x, y := i&1*2, i&2
				w.direct[at(x, y)], w.direct[at(x+1, y)] = true, true
				w.direct[at(x, y+1)], w.direct[at(x+1, y+1)] = true, true
				continue
			}
			e.bit(36, 1)
			if c.lists[i] < 3 {
				e.bit(37, 0)
				e.bit(39, int(c.lists[i]-1))
			} else {
				e.bit(37, 1)
				e.bit(38, 0)
				e.bit(39, 0)
				e.bit(39, 0)
			}
		}
		m.direct = uint8(c.direct)
	}
	parts, bw, bh := 1, 4, 4
	switch c.shape {
	case shape16x8:
		parts, bh = 2, 2
	case shape8x16:
		parts, bw = 2, 2
	case shape8x8:
		parts, bw, bh = 4, 2, 2
	}
	// block is the first 8x8 block of a partition.
	block := func(i int) int {
		if c.shape == shape16x8 {
			return 2 * i
		}
		return i
	}
	for l := range lists {
		for i := range parts {
			b := block(i)
			if c.direct>>b&1 != 0 {
				continue
			}
			x, y := b&1*2, b&2
			r := int8(-1)
			if c.lists[b]>>l&1 != 0 {
				r = c.refs[l][b]
				if s.refs[l] > 1 {
					w.writeRef(e, l, x, y, int(r))
				}
			}
			w.fillRef(l, x, y, bw, bh, r)
		}
	}
	for l := range lists {
		for i := range parts {
			b := block(i)
			if c.direct>>b&1 != 0 {
				continue
			}
			x, y := b&1*2, b&2
			if c.lists[b]>>l&1 == 0 {
				w.fillMV(l, x, y, bw, bh, mv{})
				continue
			}
			var pred mv
			switch c.shape {
			case shape16x16, shape8x8:
				pred = w.predict(l, x, y, bw, c.refs[l][b])
			default:
				w.shape = c.shape
				pred = w.predictPart(l, i, c.refs[l][b])
			}
			w.writeMV(e, l, x, y, bw, bh, c.mvs[l][b], pred)
		}
	}
	for l := range lists {
		d := &w.mvds[l]
		*(*[4][2]uint8)(m.mvd[l][:]) = *(*[4][2]uint8)(d[at(0, 3):])
		for y := range 4 {
			m.mvd[l][4+y] = d[at(3, y)]
		}
	}
}

func (w *worker) writeRef(e *binEncoder, l, x, y, r int) {
	i := at(x, y)
	ctx := 0
	if w.refs[l][i-1] > 0 && !w.direct[i-1] {
		ctx++
	}
	if w.refs[l][i-8] > 0 && !w.direct[i-8] {
		ctx += 2
	}
	for ; r > 0; r-- {
		e.bit(54+ctx, 1)
		ctx = ctx>>2 + 4
	}
	e.bit(54+ctx, 0)
}

func (w *worker) writeMV(e *binEncoder, l, x, y, bw, bh int, v, pred mv) {
	ds := &w.mvds[l]
	i := at(x, y)
	a, b := ds[i-1], ds[i-8]
	dx, dy := int(v.x-pred.x), int(v.y-pred.y)
	e.difference(40, int(a[0])+int(b[0]), dx)
	e.difference(47, int(a[1])+int(b[1]), dy)
	k := [2]uint8{uint8(min(abs32(dx), 255)), uint8(min(abs32(dy), 255))}
	for j := range bh {
		for i := range bw {
			ds[at(x+i, y+j)] = k
		}
	}
	w.fillMV(l, x, y, bw, bh, v)
}

// difference writes a component of a vector.
func (e *binEncoder) difference(ctx, sum, d int) {
	inc := flag(sum > 2) + flag(sum > 32)
	if d == 0 {
		e.bit(ctx+inc, 0)
		return
	}
	e.bit(ctx+inc, 1)
	v := abs32(d)
	k := 3
	for range min(v, 9) - 1 {
		e.bit(ctx+k, 1)
		k = min(k+1, 6)
	}
	if v < 9 {
		e.bit(ctx+k, 0)
	} else {
		e.escape(uint32(v-9), 3)
	}
	e.bypass(flag(d < 0))
}

func (w *worker) writeTransform(e *binEncoder, eight bool) {
	ctx := 399
	if w.a >= 0 && w.mbs[w.a].kind&mbT8 != 0 {
		ctx++
	}
	if w.b >= 0 && w.mbs[w.b].kind&mbT8 != 0 {
		ctx++
	}
	e.bit(ctx, flag(eight))
}

func (w *worker) writeModes(e *binEncoder, c *choice, m *mbInfo) {
	n := 1
	if c.kind&mbI8 != 0 {
		n = 2
	}
	for i := 0; i < 16; i += n * n {
		z := int(zorder[i])
		k := at(z&3, z>>2)
		mode := c.modes[z]
		pred := min(w.modes[k-1], w.modes[k-8])
		if pred < 0 {
			pred = 2
		}
		if mode == pred {
			e.bit(68, 1)
		} else {
			e.bit(68, 0)
			rem := int(mode)
			if mode > pred {
				rem--
			}
			e.bit(69, rem&1)
			e.bit(69, rem>>1&1)
			e.bit(69, rem>>2)
		}
		w.modes[k] = mode
		if n == 2 {
			w.modes[k+1], w.modes[k+8], w.modes[k+9] = mode, mode, mode
		}
	}
	for i := range 4 {
		m.modes[i] = w.modes[at(i, 3)]
		m.modes[4+i] = w.modes[at(3, i)]
	}
}

func (w *worker) writeChromaMode(e *binEncoder, mode int) {
	ctx := 64
	if w.a >= 0 && w.mbs[w.a].chroma != 0 {
		ctx++
	}
	if w.b >= 0 && w.mbs[w.b].chroma != 0 {
		ctx++
	}
	e.bit(ctx, flag(mode > 0))
	if mode > 0 {
		e.bit(67, flag(mode > 1))
		if mode > 1 {
			e.bit(67, flag(mode > 2))
		}
	}
}

func (w *worker) writeCBP(e *binEncoder, cbp int) {
	left, above := 0, 0 // blocks without coefficients
	leftC, aboveC := 0, 0
	if w.a >= 0 {
		v := int(w.mbs[w.a].cbp)
		left = ^v>>1&1 | ^v>>3&1<<1
		leftC = v >> 4
	}
	if w.b >= 0 {
		v := int(w.mbs[w.b].cbp)
		above = ^v >> 2 & 3
		aboveC = v >> 4
	}
	b0, b1, b2, b3 := cbp&1, cbp>>1&1, cbp>>2&1, cbp>>3&1
	e.bit(73+left&1+2*(above&1), b0)
	e.bit(73+1-b0+2*(above>>1), b1)
	e.bit(73+left>>1+2*(1-b0), b2)
	e.bit(73+1-b2+2*(1-b1), b3)
	e.bit(77+flag(leftC != 0)+2*flag(aboveC != 0), flag(cbp>>4 != 0))
	if cbp>>4 != 0 {
		e.bit(81+leftC>>1+aboveC>>1<<1, cbp>>5)
	}
}

// writeDC writes the DC coefficients of plane p.
func (w *worker) writeDC(e *binEncoder, c *choice, cat, p int, level []int16) {
	inc := 0
	missing := c.kind&mbIntra != 0
	if w.a < 0 && missing || w.a >= 0 && w.mbs[w.a].dc>>p&1 != 0 {
		inc++
	}
	if w.b < 0 && missing || w.b >= 0 && w.mbs[w.b].dc>>p&1 != 0 {
		inc += 2
	}
	coded := c.dc >> p & 1
	e.bit(codedOffset[cat]+inc, int(coded))
	if coded != 0 {
		e.residual(level, cat)
	}
}

// writeBlock writes the coefficients of the block at place k of the cache.
func (w *worker) writeBlock(e *binEncoder, p, k, cat int, coded bool, level []int16) {
	n := &w.counts[p]
	inc := flag(n[k-1] != 0) + 2*flag(n[k-8] != 0)
	e.bit(codedOffset[cat]+inc, flag(coded))
	n[k] = uint8(flag(coded))
	if coded {
		e.residual(level, cat)
	}
}

func (w *worker) writeResidual(e *binEncoder, c *choice, m *mbInfo) {
	w.loadCounts()
	v := c.level
	switch {
	case c.kind&mbI16 != 0:
		w.writeDC(e, c, 0, 0, v.dc[:])
		if c.cbp&15 != 0 {
			for i := range 16 {
				z := int(zorder[i])
				w.writeBlock(e, 0, at(z&3, z>>2), 1, c.nz>>z&1 != 0, v.luma[16*i+1:][:15])
			}
		}
	case c.kind&mbT8 != 0:
		for b := range 4 {
			if c.cbp>>b&1 != 0 {
				e.residual(v.luma[64*b:][:64], 5)
				k := at(b&1*2, b&2)
				n := &w.counts[0]
				n[k], n[k+1], n[k+8], n[k+9] = 1, 1, 1, 1
			}
		}
	default:
		for i := range 16 {
			if c.cbp>>(i>>2)&1 != 0 {
				z := int(zorder[i])
				w.writeBlock(e, 0, at(z&3, z>>2), 2, c.nz>>z&1 != 0, v.luma[16*i:][:16])
			}
		}
	}
	if c.cbp>>4 != 0 {
		w.writeDC(e, c, 3, 1, v.dcC[0][:])
		w.writeDC(e, c, 3, 2, v.dcC[1][:])
	}
	if c.cbp>>4 == 2 {
		for i := range 8 {
			w.writeBlock(e, 1+i>>2, at(i&1, i>>1&1), 4, c.nzC>>i&1 != 0, v.chroma[i>>2][16*(i&3)+1:][:15])
		}
	}
	w.storeCounts(m)
}
