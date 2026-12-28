package vp9

import "math"

// Sizes of blocks, by width and height.
const (
	block4x4 = iota
	block4x8
	block8x4
	block8x8
	block8x16
	block16x8
	block16x16
	block16x32
	block32x16
	block32x32
	block32x64
	block64x32
	block64x64
	blockInvalid
)

const (
	partNone = iota
	partHorizontal
	partVertical
	partSplit
)

const (
	dcPred = iota
	vPred
	hPred
	d45Pred
	d135Pred
	d117Pred
	d153Pred
	d207Pred
	d63Pred
	tmPred
	nearestMV
	nearMV
	zeroMV
	newMV
)

const noFilter = 3 // for the context of blocks without motion

var (
	unitsWide = [13]uint8{1, 1, 1, 1, 1, 2, 2, 2, 4, 4, 4, 8, 8} // of 8 samples
	unitsHigh = [13]uint8{1, 1, 1, 1, 2, 1, 2, 4, 2, 4, 8, 4, 8}
	sizeGroup = [13]uint8{0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3} // the largest transform, too

	partAbove = [13]uint8{15, 15, 14, 14, 14, 12, 12, 12, 8, 8, 8, 0, 0}
	partLeft  = [13]uint8{15, 14, 15, 14, 12, 14, 12, 8, 12, 8, 0, 8, 0}

	// partSizes are the sizes of the parts of blocks of 64, 32, 16 and 8.
	partSizes = [4][4]uint8{
		{block8x8, block8x4, block4x8, block4x4},
		{block16x16, block16x8, block8x16, block8x8},
		{block32x32, block32x16, block16x32, block16x16},
		{block64x64, block64x32, block32x64, block32x32},
	}
)

type mv struct{ y, x int16 }

// motion is what later blocks and the next picture want to know about how a
// unit of 8x8 samples moves.
type motion struct {
	mv  [2]mv
	ref [2]int8
}

type block struct {
	size    uint8
	mode    uint8
	uv      uint8
	tx, utx uint8
	skip    bool // it has no coefficients, or turned out to have none
	coded   bool // the stream has coefficients for it
	seg     uint8
	guessed bool // the segment is that of the picture before
	filter  uint8
	y, x    uint16 // in units of 8 samples
	motion
	modes [4]uint8 // of the 4x4 blocks if it is smaller than 8x8
	mvs   [4][2]mv
}

func (b *block) inter() bool    { return b.ref[0] > refIntra }
func (b *block) compound() bool { return b.ref[1] > refIntra }

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}

// partition reads how a square is divided. Its size is 8<<level.
func (t *tile) partition(y, x, level int) {
	j := t.job
	if y >= j.rows || x >= j.cols {
		return
	}
	half := 1 << level >> 1
	below, right := y+half < j.rows, x+half < j.cols
	above, left := int(j.partAbove[x])>>level&1, int(t.partLeft[y&7])>>level&1
	ctx := 2*left + above + 4*level
	p := &j.probs.partitions[ctx]
	if j.h.intra() {
		p = &keyPartitions[ctx]
	}
	part := partSplit
	switch {
	case t.broken:
		if below && right {
			part = partNone
		}
	case below && right:
		part = readTree(&t.r, partitionTree, p[:])
	case right:
		if !t.r.Bit(p[1]) {
			part = partHorizontal
		}
	case below:
		if !t.r.Bit(p[2]) {
			part = partVertical
		}
	}
	t.n.partitions[ctx][part]++
	size := partSizes[level][part]
	switch {
	case half == 0:
		t.block(y, x, size)
	case part == partNone:
		t.block(y, x, size)
	case part == partHorizontal:
		t.block(y, x, size)
		if below {
			t.block(y+half, x, size)
		}
	case part == partVertical:
		t.block(y, x, size)
		if right {
			t.block(y, x+half, size)
		}
	default:
		t.partition(y, x, level-1)
		t.partition(y, x+half, level-1)
		t.partition(y+half, x, level-1)
		t.partition(y+half, x+half, level-1)
		return
	}
	for i := range 1 << level {
		j.partAbove[x+i] = partAbove[size]
		t.partLeft[(y+i)&7] = partLeft[size]
	}
}

// place makes b the current block.
func (t *tile) place(b *block, y, x int, size uint8) {
	j := t.job
	at := y*j.cols + x
	b.size, b.y, b.x = size, uint16(y), uint16(x)
	bw, bh := int(unitsWide[size]), int(unitsHigh[size])
	t.b = b
	t.y, t.x = y, x
	t.w, t.h = min(bw, j.cols-x), min(bh, j.rows-y)
	t.above, t.left = nil, nil
	if y > 0 {
		t.above = &j.blocks[j.grid[at-j.cols]]
	}
	if x > t.x0 {
		t.left = &j.blocks[j.grid[at-1]]
	}
	t.top, t.bottom = -64*y, 64*(j.rows-bh-y)
	t.start, t.end = -64*x, 64*(j.cols-bw-x)
}

// block reads the modes and coefficients of a block.
func (t *tile) block(y, x int, size uint8) {
	j := t.job
	at := y*j.cols + x
	b := &j.blocks[at]
	t.place(b, y, x, size)
	b.guessed, b.filter = false, noFilter
	b.motion = motion{ref: [2]int8{refIntra, refNone}}
	if !t.broken && t.r.Over() {
		t.broken = true
	}
	switch {
	case t.broken:
		b.seg, b.skip, b.tx, b.mode, b.uv = 0, true, 0, dcPred, dcPred
		b.modes = [4]uint8{}
		if !j.h.intra() && size >= block8x8 {
			b.mode, b.ref[0] = zeroMV, refLast
		}
		t.setSegment(0)
	case j.h.intra():
		t.keyModes()
	default:
		t.interModes()
	}
	for v := range t.h {
		row := j.grid[at+v*j.cols:][:t.w]
		for u := range row {
			row[u] = uint32(at)
		}
	}
	if j.motion != nil {
		for v := range t.h {
			row := j.motion[at+v*j.cols:][:t.w]
			for u := range row {
				row[u] = b.motion
			}
		}
	}
	b.utx = j.chromaTx(b)
	t.order = append(t.order, uint32(at))
	b.coded = !b.skip
	if b.skip {
		t.clearContext(b)
	} else {
		t.residual(b)
	}
}

// chromaTx returns the size of the transforms for chroma.
func (j *job) chromaTx(b *block) uint8 {
	if b.size < block8x8 {
		return tx4
	}
	w, h := unitsWide[b.size]*2>>j.h.ssx, unitsHigh[b.size]*2>>j.h.ssy // of 4 samples
	most := uint8(0)
	for w = min(w, h); w > 1 && most < tx32; w >>= 1 {
		most++
	}
	return min(b.tx, most)
}

// keyModes reads the modes of a block in a picture without references.
func (t *tile) keyModes() {
	j, b := t.job, t.b
	b.seg = 0
	if s := &j.h.seg; s.on {
		if s.update {
			b.seg = uint8(readTree(&t.r, segmentTree, s.tree[:]))
			t.setSegment(b.seg)
		} else {
			t.copySegments()
		}
	}
	b.skip = t.readSkip()
	b.tx = t.readTx(true)
	above := func(i int) uint8 { return modeOf(t.above, i+2) }
	left := func(i int) uint8 { return modeOf(t.left, i+1) }
	read := func(a, l uint8) uint8 { return uint8(readTree(&t.r, modeTree, keyModes[a][l][:])) }
	if b.size >= block8x8 {
		b.mode = read(above(0), left(0))
	} else {
		m := &b.modes
		m[0] = read(above(0), left(0))
		if b.size == block8x4 {
			m[1] = m[0]
		} else {
			m[1] = read(above(1), m[0])
		}
		if b.size == block4x8 {
			m[2], m[3] = m[0], m[1]
		} else {
			m[2] = read(m[0], left(2))
			if b.size == block8x4 {
				m[3] = m[2]
			} else {
				m[3] = read(m[1], m[2])
			}
		}
		b.mode = m[3]
	}
	b.uv = uint8(readTree(&t.r, modeTree, keyChromaModes[b.mode][:]))
}

// modeOf returns the mode of a neighbor, of 4x4 samples of it if that is how
// it is divided.
func modeOf(b *block, i int) uint8 {
	switch {
	case b == nil || b.inter():
		return dcPred
	case b.size < block8x8:
		return b.modes[i]
	}
	return b.mode
}

// interModes reads the modes of a block in a picture with references.
func (t *tile) interModes() {
	j, b := t.job, t.b
	h := &j.h
	t.readSegment()
	b.skip = t.readSkip()
	inter := false
	if h.seg.has(b.seg, segRef) {
		inter = h.seg.values[b.seg][segRef] != refIntra
	} else {
		ctx := t.interContext()
		inter = t.r.Bit(j.probs.inter[ctx])
		t.n.inter[ctx][b2i(inter)]++
	}
	b.tx = t.readTx(!b.skip || !inter)
	if inter {
		t.readMotion()
		return
	}
	read := func(group uint8) uint8 {
		m := readTree(&t.r, modeTree, j.probs.modes[group][:])
		t.n.modes[group][m]++
		return uint8(m)
	}
	if b.size >= block8x8 {
		b.mode = read(sizeGroup[b.size])
	} else {
		m := &b.modes
		m[0] = read(0)
		m[1] = m[0]
		if b.size != block8x4 {
			m[1] = read(0)
		}
		m[2], m[3] = m[0], m[1]
		if b.size != block4x8 {
			m[2] = read(0)
			m[3] = m[2]
			if b.size == block4x4 {
				m[3] = read(0)
			}
		}
		b.mode = m[3]
	}
	m := readTree(&t.r, modeTree, j.probs.chroma[b.mode][:])
	t.n.chroma[b.mode][m]++
	b.uv = uint8(m)
}

func (t *tile) readSegment() {
	j, b := t.job, t.b
	s := &j.h.seg
	b.seg = 0
	if !s.on {
		return
	}
	guess := t.guessSegment()
	if !s.update {
		t.copySegments()
		b.seg = guess
		return
	}
	if s.temporal {
		b.guessed = t.r.Bit(s.pred[t.guessContext()])
	}
	if b.guessed {
		b.seg = guess
	} else {
		b.seg = uint8(readTree(&t.r, segmentTree, s.tree[:]))
	}
	t.setSegment(b.seg)
}

// guessSegment returns the segment that the last picture suggests.
func (t *tile) guessSegment() uint8 {
	j := t.job
	if j.lastSegs == nil {
		return 0
	}
	guess := uint8(math.MaxUint8)
	for v := range t.h {
		for _, s := range j.lastSegs.of[(t.y+v)*j.cols+t.x:][:t.w] {
			guess = min(guess, s)
		}
	}
	return guess
}

func (t *tile) guessContext() int {
	return b2i(t.above != nil && t.above.guessed) + b2i(t.left != nil && t.left.guessed)
}

func (t *tile) setSegment(seg uint8) {
	j := t.job
	if j.segs == nil {
		return
	}
	for v := range t.h {
		row := j.segs.of[(t.y+v)*j.cols+t.x:][:t.w]
		for u := range row {
			row[u] = seg
		}
	}
}

func (t *tile) copySegments() {
	j := t.job
	if j.lastSegs == nil {
		t.setSegment(0)
		return
	}
	for v := range t.h {
		at := (t.y+v)*j.cols + t.x
		copy(j.segs.of[at:][:t.w], j.lastSegs.of[at:])
	}
}

func (t *tile) readSkip() bool {
	j := t.job
	if j.h.seg.has(t.b.seg, segSkip) {
		return true
	}
	ctx := t.skipContext()
	skip := t.r.Bit(j.probs.skip[ctx])
	t.n.skip[ctx][b2i(skip)]++
	return skip
}

func (t *tile) skipContext() int {
	return b2i(t.above != nil && t.above.skip) + b2i(t.left != nil && t.left.skip)
}

func (t *tile) readTx(choice bool) uint8 {
	j := t.job
	most := sizeGroup[t.b.size]
	if !choice || j.tx != txSelect || t.b.size < block8x8 {
		return min(most, uint8(min(j.tx, tx32)))
	}
	ctx := t.txContext(most)
	var p []uint8
	var n []uint32
	switch most {
	case tx8:
		p, n = j.probs.tx8[ctx:][:1], t.n.tx8[ctx][:]
	case tx16:
		p, n = j.probs.tx16[ctx][:], t.n.tx16[ctx][:]
	default:
		p, n = j.probs.tx32[ctx][:], t.n.tx32[ctx][:]
	}
	tx := 0
	for tx < len(p) && t.r.Bit(p[tx]) {
		tx++
	}
	n[tx]++
	return uint8(tx)
}

func (t *tile) txContext(most uint8) int {
	a, l := most, most
	if t.above != nil && !t.above.skip {
		a = t.above.tx
	}
	if t.left != nil && !t.left.skip {
		l = t.left.tx
	}
	if t.left == nil {
		l = a
	}
	if t.above == nil {
		a = l
	}
	return b2i(a+l > most)
}

func (t *tile) interContext() int {
	a, l := t.above, t.left
	switch {
	case a != nil && l != nil:
		if !a.inter() && !l.inter() {
			return 3
		}
		return b2i(!a.inter() || !l.inter())
	case a != nil:
		return 2 * b2i(!a.inter())
	case l != nil:
		return 2 * b2i(!l.inter())
	}
	return 0
}
