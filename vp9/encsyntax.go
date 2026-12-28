package vp9

// choice is how to code a block.
type choice struct {
	block
	at   int32 // of its coefficients in encWorker.levels
	pred [2]mv // what its vectors are relative to

}

// unitStep is a step of the order of coefficients for the encoder, which
// stores them column by column without gaps.
type unitStep struct {
	pos  uint16
	a, b uint16 // what the context depends on
	band uint8
	out  uint16 // the position for the decoder
}

var unitOrders = func() (t [4][4][]unitStep) {
	for tx := range t {
		pack := func(p uint16) uint16 { return p/lineLen<<(2+tx) | p%lineLen }
		for kind := range t[tx] {
			for _, s := range orders[tx][kind] {
				t[tx][kind] = append(t[tx][kind], unitStep{pack(s.pos), pack(s.a), pack(s.b), uint8(s.band), s.pos})
			}
		}
	}
	return t
}()

// around has what the contexts depend on above and to the left, besides the
// blocks themselves.
type around struct {
	above     *[3][]uint8 // whether 4 samples have coefficients, for the width of the picture
	left      [3][16]uint8
	partAbove []uint8
	partLeft  [8]uint8
}

func (a *around) startTile() {
	a.left, a.partLeft = [3][16]uint8{}, [8]uint8{}
}

// setPartition notes the size of a block.
func (a *around) setPartition(y, x, level int, size uint8) {
	for i := range 1 << level {
		a.partAbove[x+i] = partAbove[size]
		a.partLeft[(y+i)&7] = partLeft[size]
	}
}

func (a *around) partition(y, x, level int) int {
	return 2*(int(a.partLeft[y&7])>>level&1) + int(a.partAbove[x])>>level&1 + 4*level
}

// clear notes that a block has no coefficients.
func (a *around) clear(b *block) {
	w, h := int(unitsWide[b.size])*2, int(unitsHigh[b.size])*2
	x, y := 2*int(b.x), 2*int(b.y)&15
	clear(a.above[0][x : x+w])
	clear(a.left[0][y : y+h])
	for c := 1; c < 3; c++ {
		clear(a.above[c][x/2 : (x+w)/2])
		clear(a.left[c][y/2 : (y+h)/2])
	}
}

// writeSquare records the symbols of a square of blocks.
func (x *encWorker) writeSquare(y, col, level int) {
	j := x.tile.job
	if y >= j.rows || col >= j.cols {
		return
	}
	half := 1 << level >> 1
	below, right := y+half < j.rows, col+half < j.cols
	size := j.blocks[j.grid[y*j.cols+col]].size
	part := partSplit
	for i, s := range partSizes[level] {
		if s == size {
			part = i
		}
	}
	ctx := x.written.partition(y, col, level)
	p := &j.probs.partitions[ctx]
	put := func(b bool, i int) { x.taper.bit(b, &p[i]) }
	if j.h.intra() {
		put = func(b bool, i int) { x.taper.fixed(b, keyPartitions[ctx][i]) }
	}
	switch {
	case below && right:
		c := &partitionCodes[part]
		for i := range c.n {
			put(c.bits[i], int(c.nodes[i]))
		}
	case right:
		put(part == partSplit, 1)
	case below:
		put(part == partSplit, 2)
	}
	x.taper.n.partitions[ctx][part]++
	switch {
	case half == 0 || part == partNone:
		x.writeBlock(y, col)
	case part == partHorizontal:
		x.writeBlock(y, col)
		if below {
			x.writeBlock(y+half, col)
		}
	case part == partVertical:
		x.writeBlock(y, col)
		if right {
			x.writeBlock(y, col+half)
		}
	default:
		x.writeSquare(y, col, level-1)
		x.writeSquare(y, col+half, level-1)
		x.writeSquare(y+half, col, level-1)
		x.writeSquare(y+half, col+half, level-1)
		return
	}
	x.written.setPartition(y, col, level, size)
}

func (x *encWorker) writeBlock(y, col int) {
	t, w := &x.tile, &x.taper
	j := t.job
	k := &x.choices[y&7][col&7]
	b := &j.blocks[y*j.cols+col]
	t.place(b, y, col, b.size)
	h := &j.h
	if s := &h.seg; s.on {
		if !h.intra() && s.temporal {
			ctx := t.guessContext()
			b.guessed = b.seg == t.guessSegment()
			w.put(b.guessed, segmentProb+len(s.tree)+ctx)
			x.guesses[ctx][b2i(b.guessed)]++
		}
		if !b.guessed {
			w.tree(&segmentCodes[b.seg], segmentProb)
			x.segments[b.seg]++
		}
		t.setSegment(b.seg)
	}
	ctx := t.skipContext()
	w.bit(b.skip, &j.probs.skip[ctx])
	w.n.skip[ctx][b2i(b.skip)]++
	if h.intra() {
		x.writeTx(b)
		x.writeKeyModes(b)
	} else {
		ctx := t.interContext()
		w.bit(b.inter(), &j.probs.inter[ctx])
		w.n.inter[ctx][b2i(b.inter())]++
		if !b.skip || !b.inter() {
			x.writeTx(b)
		}
		if b.inter() {
			x.writeMotion(k, b)
		} else {
			x.writeModes(b)
		}
	}
	if m := j.motion; m != nil {
		for v := range t.h {
			row := m[(y+v)*j.cols+col:][:t.w]
			for u := range row {
				row[u] = b.motion
			}
		}
	}
	if b.skip {
		x.written.clear(b)
	} else {
		x.writeCoeffs(b, x.levels[k.at:])
	}
}

// writeTx records the size of the transforms.
func (x *encWorker) writeTx(b *block) {
	j, w := x.tile.job, &x.taper
	most := sizeGroup[b.size]
	if j.tx != txSelect || b.size < block8x8 {
		return
	}
	ctx := x.tile.txContext(most)
	var p []uint8
	switch most {
	case tx8:
		p = j.probs.tx8[ctx:][:1]
		w.n.tx8[ctx][b.tx]++
	case tx16:
		p = j.probs.tx16[ctx][:]
		w.n.tx16[ctx][b.tx]++
	default:
		p = j.probs.tx32[ctx][:]
		w.n.tx32[ctx][b.tx]++
	}
	for i := range p {
		if !w.bit(int(b.tx) > i, &p[i]) {
			break
		}
	}
}

func (x *encWorker) writeKeyModes(b *block) {
	t, w := &x.tile, &x.taper
	if b.size >= block8x8 {
		w.fixedTree(&modeCodes[b.mode], keyModes[modeOf(t.above, 2)][modeOf(t.left, 1)][:])
	} else {
		m := &b.modes
		wide, high := b2i(b.size == block8x4), b2i(b.size == block4x8)
		for y := 0; y < 2; y += 1 + high {
			for u := 0; u < 2; u += 1 + wide {
				above, left := modeOf(t.above, 2+u), modeOf(t.left, 2*y+1)
				if y > 0 {
					above = m[u]
				}
				if u > 0 {
					left = m[2*y]
				}
				w.fixedTree(&modeCodes[m[2*y+u]], keyModes[above][left][:])
			}
		}
	}
	w.fixedTree(&modeCodes[b.uv], keyChromaModes[b.mode][:])
}

func (x *encWorker) writeModes(b *block) {
	j, w := x.tile.job, &x.taper
	put := func(group, m uint8) {
		w.tree(&modeCodes[m], w.index(&j.probs.modes[group][0]))
		w.n.modes[group][m]++
	}
	if b.size >= block8x8 {
		put(sizeGroup[b.size], b.mode)
	} else {
		for y := 0; y < 2; y += 1 + b2i(b.size == block4x8) {
			for u := 0; u < 2; u += 1 + b2i(b.size == block8x4) {
				put(0, b.modes[2*y+u])
			}
		}
	}
	w.tree(&modeCodes[b.uv], w.index(&j.probs.chroma[b.mode][0]))
	w.n.chroma[b.mode][b.uv]++
}

func (x *encWorker) writeMotion(k *choice, b *block) {
	t, w := &x.tile, &x.taper
	j := t.job
	n := 1 + b2i(b.compound())
	if j.refMode == refSelect {
		ctx := t.compoundContext()
		w.bit(n == 2, &j.probs.compound[ctx])
		w.n.compound[ctx][n-1]++
	}
	if n == 2 {
		ctx := t.compoundRefContext()
		other := b.ref[b2i(j.h.bias[j.fixedRef])^1]
		bit := other == j.otherRefs[1]
		w.bit(bit, &j.probs.compoundRef[ctx])
		w.n.compoundRef[ctx][b2i(bit)]++
	} else {
		ctx := t.singleContext()
		first := b.ref[0] != refLast
		w.bit(first, &j.probs.single[ctx][0])
		w.n.single[ctx][0][b2i(first)]++
		if first {
			ctx := t.goldContext()
			second := b.ref[0] == refAlt
			w.bit(second, &j.probs.single[ctx][1])
			w.n.single[ctx][1][b2i(second)]++
		}
	}
	ctx := t.modeContext()
	mode := func(m uint8) {
		w.tree(&interCodes[m-nearestMV], w.index(&j.probs.interModes[ctx][0]))
		w.n.interModes[ctx][m-nearestMV]++
	}
	if b.size >= block8x8 {
		mode(b.mode)
	}
	if j.h.filter == switchable {
		ctx := t.filterContext()
		w.tree(&filterCodes[b.filter], w.index(&j.probs.filters[ctx][0]))
		w.n.filters[ctx][b.filter]++
	}
	if b.size >= block8x8 {
		if b.mode == newMV {
			for r := range n {
				x.writeVector(b.mv[r], k.pred[r])
			}
		}
		return
	}
	for y := 0; y < 2; y += 1 + b2i(b.size == block4x8) {
		for u := 0; u < 2; u += 1 + b2i(b.size == block8x4) {
			i := 2*y + u
			mode(b.modes[i])
			if b.modes[i] == newMV {
				for r := range n {
					x.writeVector(b.mvs[i][r], k.pred[r])
				}
			}
		}
	}
}

func (x *encWorker) writeVector(v, pred mv) {
	j, w := x.tile.job, &x.taper
	d := [2]int{int(v.y) - int(pred.y), int(v.x) - int(pred.x)}
	joint := 2*b2i(d[0] != 0) + b2i(d[1] != 0)
	w.tree(&jointCodes[joint], w.index(&j.probs.joints[0]))
	w.n.joints[joint]++
	fine := j.h.fine && small(pred)
	for i, v := range d {
		if v == 0 {
			continue
		}
		p, n := &j.probs.mv[i], &w.n.mv[i]
		w.bit(v < 0, &p.sign)
		class, whole, part, eighth := splitVector(max(v, -v))
		w.tree(&classCodes[class], w.index(&p.classes[0]))
		n.sign[b2i(v < 0)]++
		n.classes[class]++
		if class == 0 {
			w.bit(whole != 0, &p.low)
			w.tree(&fractionCodes[part], w.index(&p.lowPart[whole][0]))
			n.low[whole]++
			n.lowPart[whole][part]++
			if fine {
				w.bit(eighth != 0, &p.lowEight)
			}
			n.lowEight[eighth]++
			continue
		}
		for i := range class {
			bit := whole >> i & 1
			w.bit(bit != 0, &p.bits[i])
			n.bits[i][bit]++
		}
		w.tree(&fractionCodes[part], w.index(&p.part[0]))
		n.part[part]++
		if fine {
			w.bit(eighth != 0, &p.eighth)
		}
		n.eighth[eighth]++
	}
}

// eachTransform calls fn for the transforms of a block in the order of the
// stream, with the component and the position in units of 4 samples.
func (x *encWorker) eachTransform(b *block, fn func(c, tx, y, col, w, h int)) {
	for c := range 3 {
		s, tx := 0, int(b.tx)
		if c > 0 {
			s, tx = 1, int(b.utx)
		}
		w, h := x.tile.job.visible(b, s, s)
		for y := 0; y < h; y += 1 << tx {
			for u := 0; u < w; u += 1 << tx {
				fn(c, tx, y, u, w, h)
			}
		}
	}
}

// kindOf returns the kind of a transform of luma.
func (b *block) kindOf(c, tx, y, x int) int {
	if c > 0 || tx == tx32 || b.inter() {
		return dctDct
	}
	if b.size < block8x8 {
		return int(modeTransform[b.modes[2*y+x]])
	}
	return int(modeTransform[b.mode])
}

func (x *encWorker) writeCoeffs(b *block, levels []int16) {
	a := &x.written
	inter := b2i(b.inter())
	x.eachTransform(b, func(c, tx, y, u, w, h int) {
		s := min(c, 1)
		above, left := a.above[c][2*int(b.x)>>s:], a.left[c][2*int(b.y)&15>>s:]
		ctx := someSet(above[u:], tx) + someSet(left[y:], tx)
		n := int(levels[0])
		x.taper.coeffs(levels[1:1+n], tx, s, inter, ctx, unitOrders[tx][b.kindOf(c, tx, y, u)])
		levels = levels[1+n:]
		setNZ(above[u:], tx, w-u, uint8(b2i(n > 0)))
		setNZ(left[y:], tx, h-y, uint8(b2i(n > 0)))
	})
}

// coeffs records the coefficients of a transform, which are in their order up
// to the last one that is not zero.
func (t *taper) coeffs(levels []int16, tx, plane, inter, ctx int, order []unitStep) {
	set := (tx*2+plane)*2 + inter
	counts := &t.n.tokens[tx][plane][inter]
	base := t.index(&t.base.tokens[tx][plane][inter][0][0][0])
	cache := &t.cache
	most := 16 << (2 * tx)
	out := t.tape
	put := func(b bool, index int) { out = append(out, uint16(index)<<1|uint16(b2i(b))) }
	check := true
	for i := range most + 1 {
		if i == most {
			break
		}
		o := &order[i]
		if i > 0 {
			ctx = int(1+cache[o.a&1023]+cache[o.b&1023]) >> 1
		}
		at := int(o.band)*6 + ctx
		p := base + 3*at
		n := &counts[o.band%6][ctx%6]
		if check {
			n[4]++
			put(i < len(levels), p)
			if i >= len(levels) {
				n[3]++
				break
			}
		}
		v := int32(levels[i])
		if v == 0 {
			put(false, p+1)
			n[0]++
			cache[o.pos&1023] = 0
			check = false
			continue
		}
		check = true
		neg := v < 0
		v = max(v, -v)
		put(true, p+1)
		put(v > 1, p+2)
		c := classOf(v)
		cache[o.pos&1023] = levelOf[c]
		if v == 1 {
			n[1]++
		} else {
			n[2]++
			at += set * 36
			tail := &t.tails[at]
			q := paretoProb + 8*at
			more := func(b bool, k int) bool {
				tail[k][b2i(b)]++
				put(b, q+k)
				return b
			}
			if !more(c >= 5, 0) {
				if more(c >= 3, 1) {
					more(c >= 4, 2)
				}
			} else if !more(c >= 7, 3) {
				more(c >= 6, 4)
			} else if !more(c >= 9, 5) {
				more(c >= 8, 6)
			} else {
				more(c >= 10, 7)
			}
			e := v - classStart[c]
			for k, p := range extraProbs[c] {
				put(e>>(len(extraProbs[c])-1-k)&1 != 0, fixedProb|int(p))
			}
		}
		put(neg, fixedProb|128)
	}
	t.tape = out
}
