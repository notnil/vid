package av1

// Modes of inter prediction. Vectors come from the first candidates, from
// later ones, from the motion of the whole picture, or are in the stream.
const (
	modeNearest = iota
	modeNear
	modeGlobal
	modeNew
)

// Pairs of modes, in the order of the stream.
const (
	pairGlobal = 6
	pairNew    = 7
)

var pairModes = [8][2]uint8{
	{modeNearest, modeNearest}, {modeNear, modeNear}, {modeNearest, modeNew}, {modeNew, modeNearest},
	{modeNear, modeNew}, {modeNew, modeNear}, {modeGlobal, modeGlobal}, {modeNew, modeNew},
}

// How the predictions from two references are joined.
const (
	joinNone     = iota
	joinDistance // weights that depend on the distance in time
	joinAverage
	joinDifference // a mask made of the difference
	joinWedge
)

const (
	motionSimple = iota
	motionOverlapped
	motionWarped
)

// Subpel filters.
const (
	filterRegular = iota
	filterSmooth
	filterSharp
	filterBilinear
	filterSwitchable
)

// Ways to blend inter and intra prediction.
const (
	blendNone = iota
	blendSmooth
	blendWedge
)

// Block sizes that can use wedges, and those that can blend with intra
// prediction.
const (
	wedgeSizes = 1<<bs32x32 | 1<<bs32x16 | 1<<bs32x8 | 1<<bs16x32 | 1<<bs16x16 | 1<<bs16x8 |
		1<<bs8x32 | 1<<bs8x16 | 1<<bs8x8
	blendSizes = 1<<bs32x32 | 1<<bs32x16 | 1<<bs16x32 | 1<<bs16x16 | 1<<bs16x8 | 1<<bs8x16 | 1<<bs8x8
)

// around has the state of the blocks above and to the left.
type around struct {
	a, l   *edgeState
	x, y   int
	top    bool
	left   bool
	counts [7]int8 // how often each reference is used
}

func (t *tile) lookAround() (n around) {
	n = around{a: t.above, l: t.left, x: t.bx - t.x0, y: t.by & 31, top: t.by > t.y0, left: t.bx > t.x0}
	count := func(e *edgeState, i int) {
		if r := e.ref[0][i]; r >= 0 {
			n.counts[r]++
		}
		if r := e.ref[1][i]; r >= 0 {
			n.counts[r]++
		}
	}
	if n.top {
		count(n.a, n.x)
	}
	if n.left {
		count(n.l, n.y)
	}
	return
}

func compare(a, b int8) int {
	switch {
	case a == b:
		return 1
	case a < b:
		return 0
	}
	return 2
}

func (n *around) intra() int {
	switch {
	case n.top && n.left:
		c := int(n.l.intra[n.y] + n.a.intra[n.x])
		return c + c>>1
	case n.left:
		return int(n.l.intra[n.y]) * 2
	case n.top:
		return int(n.a.intra[n.x]) * 2
	}
	return 0
}

// pair returns the context for whether there are two references.
func (n *around) pair() int {
	one := func(e *edgeState, i int) int {
		if e.join[i] != joinNone {
			return 3
		}
		return b2i(e.ref[0][i] >= 4)
	}
	switch {
	case n.top && n.left:
		a, l := one(n.a, n.x), one(n.l, n.y)
		// Intra blocks count as references in the future next to pairs.
		back := func(e *edgeState, i int) int { return 2 + b2i(uint8(e.ref[0][i]) >= 4) }
		switch {
		case a == 3 && l == 3:
			return 4
		case a == 3:
			return back(n.l, n.y)
		case l == 3:
			return back(n.a, n.x)
		}
		return a ^ l
	case n.top:
		return one(n.a, n.x)
	case n.left:
		return one(n.l, n.y)
	}
	return 1
}

// direction returns the context for whether a pair looks both ways.
func (n *around) direction() int {
	same := func(e *edgeState, i int) bool { return (e.ref[0][i] < 4) == (e.ref[1][i] < 4) }
	a, l, x, y := n.a, n.l, n.x, n.y
	if !n.top && !n.left {
		return 2
	}
	if n.top != n.left {
		if !n.top {
			a, x = l, y
		}
		if a.intra[x] != 0 || a.join[x] == joinNone {
			return 2
		}
		return 4 * b2i(same(a, x))
	}
	if a.intra[x] != 0 {
		a, l, x, y = l, a, y, x
	}
	if a.intra[x] != 0 {
		return 2
	}
	if l.intra[y] != 0 {
		if a.join[x] == joinNone {
			return 2
		}
		return 1 + 2*b2i(same(a, x))
	}
	ra, rl := a.ref[0][x], l.ref[0][y]
	pa, pl := a.join[x] != joinNone, l.join[y] != joinNone
	switch {
	case !pa && !pl:
		return 1 + 2*b2i((ra >= 4) == (rl >= 4))
	case !pa || !pl:
		if pl {
			a, x = l, y
		}
		if !same(a, x) {
			return 1
		}
		return 3 + b2i((ra >= 4) == (rl >= 4))
	}
	switch sa, sl := same(a, x), same(l, y); {
	case !sa && !sl:
		return 0
	case !sa || !sl:
		return 2
	}
	return 3 + b2i((ra == 4) == (rl == 4))
}

func (n *around) filter(pair bool, dir int, ref int8) int {
	get := func(e *edgeState, i int) int {
		if e.ref[0][i] == ref || e.ref[1][i] == ref {
			return int(e.filter[dir][i])
		}
		return 3
	}
	c := 4 * b2i(pair)
	switch a, l := get(n.a, n.x), get(n.l, n.y); {
	case a == l:
		return c + a
	case a == 3:
		return c + l
	case l == 3:
		return c + a
	}
	return c + 3
}

// The contexts of the tree that a reference is found with.
func (n *around) backward() int {
	c := &n.counts
	return compare(c[0]+c[1]+c[2]+c[3], c[4]+c[5]+c[6])
}
func (n *around) lastOrGold() int {
	return compare(n.counts[0]+n.counts[1], n.counts[2]+n.counts[3])
}
func (n *around) lastOrLast2() int { return compare(n.counts[0], n.counts[1]) }
func (n *around) last3OrGold() int { return compare(n.counts[2], n.counts[3]) }
func (n *around) alt() int         { return compare(n.counts[4]+n.counts[5], n.counts[6]) }
func (n *around) backOrAlt2() int  { return compare(n.counts[4], n.counts[5]) }
func (n *around) lastPair() int {
	return compare(n.counts[1], n.counts[2]+n.counts[3])
}

func (t *tile) singleRef(n *around) int8 {
	s, c := &t.sym, &t.cdf.mi.ref
	if s.bool(&c[0][n.backward()]) != 0 {
		if s.bool(&c[1][n.alt()]) != 0 {
			return 6
		}
		return 4 + int8(s.bool(&c[5][n.backOrAlt2()]))
	}
	if s.bool(&c[2][n.lastOrGold()]) != 0 {
		return 2 + int8(s.bool(&c[4][n.last3OrGold()]))
	}
	return int8(s.bool(&c[3][n.lastOrLast2()]))
}

func (t *tile) pairRefs(n *around) (r [2]int8) {
	s, m := &t.sym, &t.cdf.mi
	if s.bool(&m.compDir[n.direction()]) == 0 {
		if s.bool(&m.compUniRef[0][n.backward()]) != 0 {
			return [2]int8{4, 6}
		}
		r[1] = 1 + int8(s.bool(&m.compUniRef[1][n.lastPair()]))
		if r[1] == 2 {
			r[1] += int8(s.bool(&m.compUniRef[2][n.last3OrGold()]))
		}
		return r
	}
	if s.bool(&m.compFwdRef[0][n.lastOrGold()]) != 0 {
		r[0] = 2 + int8(s.bool(&m.compFwdRef[2][n.last3OrGold()]))
	} else {
		r[0] = int8(s.bool(&m.compFwdRef[1][n.lastOrLast2()]))
	}
	if s.bool(&m.compBwdRef[0][n.alt()]) != 0 {
		r[1] = 6
	} else {
		r[1] = 4 + int8(s.bool(&m.compBwdRef[1][n.backOrAlt2()]))
	}
	return r
}

// candidate reads which of n vectors to use, starting at from.
func (t *tile) candidate(from, n int) int {
	i := from
	for i < from+2 && n > i+1 {
		if t.sym.bool(&t.cdf.mi.drlBit[t.stack.furtherContext(i)]) == 0 {
			break
		}
		i++
	}
	return i
}

// furtherContext is the context for whether to go on from the i-th candidate.
func (s *mvStack) furtherContext(i int) int {
	if s.c[i].weight >= 640 {
		return b2i(s.c[i+1].weight < 640)
	}
	return 2 * b2i(s.c[i+1].weight < 640)
}

// averageContext is the context for whether both pictures of a pair count the
// same.
func (t *tile) averageContext(ref [2]int8, n *around) int {
	d := t.d
	one := func(e *edgeState, i int) int { return b2i(e.join[i] >= joinAverage || e.ref[0][i] == 6) }
	dist := func(r int8) int { return abs(d.s.distance(d.p.refHints[r], d.h.hint)) }
	return 3*b2i(dist(ref[0]) == dist(ref[1])) + one(n.a, n.x) + one(n.l, n.y)
}

// readJoin reads how to join the predictions of a pair.
func (t *tile) readJoin(b *block, n *around) {
	d, s, m := t.d, &t.sym, &t.cdf.mi
	masked := false
	if d.s.masked {
		one := func(e *edgeState, i int) int {
			switch {
			case e.join[i] >= joinDifference:
				return 1
			case e.ref[0][i] == 6:
				return 3
			}
			return 0
		}
		masked = s.bool(&m.maskComp[min(one(n.a, n.x)+one(n.l, n.y), 5)]) != 0
	}
	if !masked {
		b.join = joinAverage
		if d.s.jointComp {
			b.join = joinDistance + uint8(s.bool(&m.jntComp[t.averageContext(b.ref, n)]))
		}
		return
	}
	b.join = joinDifference
	if wedgeSizes>>b.bs&1 != 0 {
		c := wedgeContext[b.bs]
		if s.bool(&m.wedgeComp[c]) == 0 {
			b.join = joinWedge
			b.wedge = uint8(s.symbol(m.wedgeIdx[c][:], 15))
		}
	}
	b.maskSign = uint8(s.bit())
}

func (t *tile) readBlend(b *block) {
	s, m := &t.sym, &t.cdf.mi
	g := sizeGroup[b.bs]
	if !t.d.s.interIntra || blendSizes>>b.bs&1 == 0 || s.bool(&m.interintra[g]) == 0 {
		return
	}
	b.blendMode = [4]uint8{dcPred, vertPred, horPred, smoothPred}[s.symbol(m.interintraMode[g][:], 3)]
	b.blend = blendSmooth
	c := wedgeContext[b.bs]
	if s.bool(&m.interintraWedge[c]) != 0 {
		b.blend = blendWedge
		b.wedge = uint8(s.symbol(m.wedgeIdx[c][:], 15))
	}
}

// interBlock parses a block that is predicted from other pictures.
func (t *tile) interBlock(b *block, w4, h4 int, n *around) {
	d, h, s := t.d, t.d.h, &t.sym
	m := &t.cdf.mi
	bs := int(b.bs)
	dim := &blockDimensions[bs]
	bw4, bh4 := int(dim[0]), int(dim[1])
	small := min(bw4, bh4) == 1
	var g *segment
	if h.segEnabled {
		g = &h.seg[t.seg]
	}
	precision := b2i(h.fineMV) - b2i(h.intMV)

	pair := b.skipMode
	if !pair && (g == nil || g.ref < 0 && !g.global && !g.skip) && h.compound && !small {
		pair = s.bool(&m.comp[n.pair()]) != 0
	}
	var fractions bool // the block can have its own filters
	switch {
	case b.skipMode:
		b.ref = h.skipRefs
		b.join = joinAverage
		t.findMVs([2]int8{b.ref[0] + 1, b.ref[1] + 1}, bs, b.edges)
		b.mv = t.stack.c[0].mv
		h.round(&b.mv[0])
		h.round(&b.mv[1])
	case pair:
		b.ref = t.pairRefs(n)
		count, ctx := t.findMVs([2]int8{b.ref[0] + 1, b.ref[1] + 1}, bs, b.edges)
		b.mode = uint8(s.symbol(m.compInterMode[ctx][:], 7))
		modes := &pairModes[b.mode]
		i := 0
		if b.mode == pairNew {
			i = t.candidate(0, count)
		} else if modes[0] == modeNear || modes[1] == modeNear {
			i = t.candidate(1, count)
		}
		fractions = small || b.mode != pairGlobal
		for k := range 2 {
			b.mv[k] = t.stack.c[i].mv[k]
			switch modes[k] {
			case modeNearest, modeNear:
				h.round(&b.mv[k])
			case modeGlobal:
				fractions = fractions || h.global[b.ref[k]].typ == warpMove
				b.mv[k] = d.globalMV(b.ref[k]+1, t.bx, t.by, bw4, bh4)
			case modeNew:
				t.readMV(&b.mv[k], precision)
			}
		}
		t.readJoin(b, n)
	default:
		global := false
		switch {
		case g != nil && g.ref > 0:
			b.ref[0] = g.ref - 1
			global = g.global || g.skip
		case g != nil && (g.global || g.skip):
			b.ref[0] = 0
			global = true
		default:
			b.ref[0] = t.singleRef(n)
		}
		b.ref[1] = -1
		count, ctx := t.findMVs([2]int8{b.ref[0] + 1, -1}, bs, b.edges)
		fractions = true
		switch {
		case !global && s.bool(&m.newmvMode[ctx&7]) == 0:
			b.mode = modeNew
			b.mv[0] = t.stack.c[t.candidate(0, count)].mv[0]
			if count <= 1 {
				h.round(&b.mv[0])
			}
			t.readMV(&b.mv[0], precision)
		case global || s.bool(&m.globalmvMode[ctx>>3&1]) == 0:
			b.mode = modeGlobal
			b.mv[0] = d.globalMV(b.ref[0]+1, t.bx, t.by, bw4, bh4)
			fractions = small || h.global[b.ref[0]].typ == warpMove
		default:
			i := 0
			b.mode = modeNearest
			if s.bool(&m.refmvMode[ctx>>4]) != 0 {
				b.mode = modeNear
				i = t.candidate(1, count)
			}
			b.mv[0] = t.stack.c[i].mv[0]
			if i < 2 {
				h.round(&b.mv[0])
			}
		}
		t.readBlend(b)
		t.readMotion(b, n)
		fractions = fractions && b.motion != motionWarped
	}

	switch {
	case h.filter != filterSwitchable:
		b.filter = [2]uint8{uint8(h.filter), uint8(h.filter)}
	case fractions:
		b.filter[0] = uint8(s.symbol3(&m.filter[0][n.filter(pair, 0, b.ref[0])]))
		b.filter[1] = b.filter[0]
		if d.s.dualFilter {
			b.filter[1] = uint8(s.symbol3(&m.filter[1][n.filter(pair, 1, b.ref[0])]))
		}
	}

	t.splitTransforms(b)
	t.out.blocks = append(t.out.blocks, *b)
	t.interResidual(b, w4, h4)

	t.noteInter(b)
	if d.lf[0] != nil {
		d.markInter(b, w4, h4, h.lossless[t.seg])
		if d.lvl != nil {
			t.setLevel(&t.lvl[t.seg][b.ref[0]+1][b2i(!b.global())], w4, h4)
		}
	}
}

// global reports if the motion of a block is that of the whole picture.
func (b *block) global() bool {
	if b.join != joinNone {
		return b.mode == pairGlobal && !b.skipMode
	}
	return b.mode == modeGlobal
}

// noteInter tells later blocks what they need to know about one that is
// predicted from other pictures.
func (t *tile) noteInter(b *block) {
	d := t.d
	dim := &blockDimensions[b.bs]
	bw4, bh4 := int(dim[0]), int(dim[1])
	w4, h4 := min(bw4, d.bw-t.bx), min(bh4, d.bh-t.by)
	ax, ly := t.bx-t.x0, t.by&31
	r := refBlock{mv: b.mv, ref: [2]int8{b.ref[0] + 1, b.ref[1] + 1}, bs: b.bs}
	isNew := b.mode == modeNew
	if b.join != joinNone {
		isNew = !b.skipMode && 1<<b.mode&0xbc != 0
	} else {
		r.ref[1] = -1 + int8(b2i(b.blend != blendNone))
	}
	r.flags = b.filter[0]<<refFilterShift | b.filter[1]<<(refFilterShift+2)
	if b.global() && min(bw4, bh4) > 1 {
		r.flags |= refGlobal
	}
	if isNew {
		r.flags |= refNew
	}
	t.setGrid(&r, w4, h4)
	for i, e := range [2]*edgeState{t.above, t.left} {
		o, size := ax, bw4
		if i == 1 {
			o, size = ly, bh4
		}
		fill(e.join[o:o+size], b.join)
		for k := range 2 {
			fill(e.ref[k][o:o+size], b.ref[k])
			fill(e.filter[k][o:o+size], b.filter[k])
		}
	}
	t.markCopied(b)
}

// motionKinds tells which kinds of motion a block with one reference can have
// besides the simple one: 0 for none, 1 for overlapped, 2 for warped as well.
func (t *tile) motionKinds(b *block, n *around) (int, neighborhood) {
	h, d := t.d.h, t.d
	dim := &blockDimensions[b.bs]
	bw4, bh4 := int(dim[0]), int(dim[1])
	if !h.switchMotion || b.blend != blendNone || min(bw4, bh4) < 2 ||
		!h.intMV && b.mode == modeGlobal && h.global[b.ref[0]].typ > warpMove {
		return 0, neighborhood{}
	}
	w4, h4 := min(bw4, d.bw-t.bx), min(bh4, d.bh-t.by)
	overlaps := func(e *edgeState, o, size int) bool {
		for i := 1; i < size; i += 2 {
			if e.intra[o+i] == 0 {
				return true
			}
		}
		return false
	}
	if !(n.left && overlaps(n.l, n.y, h4)) && !(n.top && overlaps(n.a, n.x, w4)) {
		return 0, neighborhood{}
	}
	near := t.findSameRef(bw4, bh4, w4, h4, b.edges, b.ref[0])
	if h.intMV || !h.warped || near.empty() || d.scales[b.ref[0]].on {
		return 1, near
	}
	return 2, near
}

// readMotion reads if vectors of neighbors play a part in the prediction.
func (t *tile) readMotion(b *block, n *around) {
	switch kinds, near := t.motionKinds(b, n); kinds {
	case 1:
		b.motion = uint8(t.sym.bool(&t.cdf.mi.obmc[b.bs]))
	case 2:
		if b.motion = uint8(t.sym.symbol3(&t.cdf.mi.motionMode[b.bs])); b.motion == motionWarped {
			dim := &blockDimensions[b.bs]
			t.out.warps = append(t.out.warps, t.localWarp(int(dim[0]), int(dim[1]), &near, b.mv[0]))
		}
	}
}
