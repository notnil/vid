package h265

import "math/bits"

// unit is a coding unit as the encoder decided on it.
type unit struct {
	lg    uint8
	qp    int8
	intra bool
	skip  bool
	part  uint8 // how it is divided for prediction
	split bool  // into four transforms

	luma   [4]uint8 // intra modes
	chroma uint8    // code of the chroma mode
	preds  [2]predicted

	tx [3][4]txBlock
}

// predicted is a part of a unit that comes from other pictures.
type predicted struct {
	motion
	merge  int8 // number of the candidate that it copies, or -1
	second [2]bool
	diff   [2]mv
}

// txBlock tells where the levels of a transform block are.
type txBlock struct {
	at   int32
	n    int16 // up to and with the last one that is not zero
	skip bool  // no transform
}

// derivedMode is the code of the chroma mode that follows luma. The other
// codes are indices of chromaModes.
const derivedMode = 4

func chromaOf(code, luma uint8) int {
	if code == derivedMode {
		return int(luma)
	}
	if m := chromaModes[code&3]; m != int(luma) {
		return m
	}
	return 34
}

// parts returns the size of the first part of a unit, and the place of the
// second one if there is any.
func (u *unit) parts() (w, h, dx, dy int) {
	size := 1 << u.lg
	switch u.part {
	case part2NxN:
		return size, size / 2, 0, size / 2
	case partNx2N:
		return size / 2, size, size / 2, 0
	}
	return size, size, 0, 0
}

// placed is a unit in the picture, with what decides about its quantization
// parameter: the decoder's differs from the target if there is no residual.
type placed struct {
	x, y  uint16
	lg    uint8
	qp    int8
	delta bool // the unit has a difference in the stream
}

// quantState follows the quantization parameter like the decoder does.
type quantState struct {
	last int // of the unit before
	pred int
	cur  int
}

// settleQuantizers finds the quantization parameters of a row of coding tree
// blocks, and the differences to write. The first ones depend on the end of
// the row before, so this has to wait until after the search.
func (x *encWorker) settleQuantizers(units []placed) {
	q := &x.quant
	x.deltas = x.deltas[:0]
	mask := 1<<x.sps.ctb - 1
	for _, u := range units {
		px, py := int(u.x), int(u.y)
		at := py>>3*x.w8 + px>>3
		if (px|py)&15 == 0 {
			a, b := q.last, q.last
			if px&mask > 0 {
				a = int(x.qps[at-1])
			}
			if py&mask > 0 {
				b = int(x.qps[at-x.w8])
			}
			q.pred = (a + b + 1) >> 1
			q.cur = q.pred
		}
		if u.delta {
			q.cur = int(u.qp)
			x.deltas = append(x.deltas, int8(q.cur-q.pred))
		}
		size := 1 << u.lg >> 3
		fill(x.qps, x.w8, px>>3, py>>3, size, size, int8(q.cur))
		q.last = q.cur
	}
}

func (x *encWorker) splitContext(px, py, depth int) int {
	ctx := ctxSplit
	at := py>>3*x.w8 + px>>3
	if (px > x.ctbX || x.left) && int(x.depths[at-1]&^skipped) > depth {
		ctx++
	}
	if (py > x.ctbY || x.up) && int(x.depths[at-x.w8]&^skipped) > depth {
		ctx++
	}
	return ctx
}

func (x *encWorker) skipContext(px, py int) int {
	ctx := ctxSkip
	at := py>>3*x.w8 + px>>3
	if (px > x.ctbX || x.left) && x.depths[at-1]&skipped != 0 {
		ctx++
	}
	if (py > x.ctbY || x.up) && x.depths[at-x.w8]&skipped != 0 {
		ctx++
	}
	return ctx
}

// writeTree writes the units of a square.
func (x *encWorker) writeTree(px, py, lg, depth int) {
	size := 1 << lg
	split := int(x.units[x.next].lg) < lg
	if lg > 3 {
		if px+size <= x.sps.w && py+size <= x.sps.h {
			x.rec1.bin(x.splitContext(px, py, depth), b2u(split))
		}
		x.delta = deltaOpen
	}
	if !split {
		u := &x.units[x.next]
		x.writeUnit(px, py, u)
		x.placed = append(x.placed, placed{x: uint16(px), y: uint16(py), lg: u.lg, qp: u.qp, delta: x.delta == deltaNow})
		if x.delta == deltaNow {
			x.delta = deltaDone
		}
		x.next++
		return
	}
	half := size >> 1
	for i := range 4 {
		cx, cy := px+i&1*half, py+i>>1*half
		if cx < x.sps.w && cy < x.sps.h {
			x.writeTree(cx, cy, lg-1, depth+1)
		}
	}
}

func (x *encWorker) writeUnit(px, py int, u *unit) {
	r := &x.rec1
	lg := int(u.lg)
	size := 1 << lg
	x.edge(px, py, size, size, edgeTxV|edgeTxH)
	if x.s.kind != sliceI {
		r.bin(x.skipContext(px, py), b2u(u.skip))
		if u.skip {
			x.writeMerge(int(u.preds[0].merge))
			return
		}
		r.bin(ctxPredMode, b2u(u.intra))
	}
	if !u.intra || lg == 3 {
		r.bin(ctxPart, b2u(u.part == part2Nx2N))
		if u.part != part2Nx2N && !u.intra {
			r.bin(ctxPart+1, b2u(u.part == part2NxN))
		}
	}
	if u.intra {
		x.writeModes(px, py, u)
	} else {
		pw, ph, dx, dy := u.parts()
		x.writeMotion(&u.preds[0], pw, ph, lg)
		if dx+dy > 0 {
			x.edge(px+dx, py+dy, pw, ph, edgeMvV|edgeMvH)
			x.writeMotion(&u.preds[1], pw, ph, lg)
		}
		if u.part != part2Nx2N || u.preds[0].merge < 0 {
			any := u.coded()
			r.bin(ctxRootCbf, b2u(any))
			if !any {
				return
			}
		}
	}
	x.writeTransforms(px, py, u)
}

// coded reports if a unit has any coefficients.
func (u *unit) coded() bool {
	for c := range u.tx {
		for i := range u.tx[c] {
			if u.tx[c][i].n > 0 {
				return true
			}
		}
	}
	return false
}

func (x *encWorker) writeMerge(idx int) {
	most := x.s.merge - 1
	for i := range min(idx+1, most) {
		v := b2u(i < idx)
		if i == 0 {
			x.rec1.bin(ctxMergeIdx, v)
		} else {
			x.rec1.raw(v, 1)
		}
	}
}

func (x *encWorker) writeMotion(p *predicted, pw, ph, lg int) {
	r := &x.rec1
	r.bin(ctxMergeFlag, b2u(p.merge >= 0))
	if p.merge >= 0 {
		x.writeMerge(int(p.merge))
		return
	}
	if x.s.kind == sliceB {
		both := p.ref[0] >= 0 && p.ref[1] >= 0
		if pw+ph != 12 {
			r.bin(ctxInterPred+x.sps.ctb-lg, b2u(both))
		}
		if !both {
			r.bin(ctxInterPred+4, b2u(p.ref[1] >= 0))
		}
	}
	for l, ref := range p.ref {
		if ref < 0 {
			continue
		}
		most := x.s.refs[l] - 1
		for i := range min(int(ref)+1, most) {
			v := b2u(i < int(ref))
			if i < 2 {
				r.bin(ctxRefIdx+i, v)
			} else {
				r.raw(v, 1)
			}
		}
		x.writeDifference(p.diff[l])
		r.bin(ctxPredictor, b2u(p.second[l]))
	}
}

func (x *encWorker) writeDifference(d mv) {
	r := &x.rec1
	a := [2]int{int(max(d.x, -d.x)), int(max(d.y, -d.y))}
	for _, v := range a {
		r.bin(ctxDiffer0, b2u(v > 0))
	}
	for _, v := range a {
		if v > 0 {
			r.bin(ctxDiffer1, b2u(v > 1))
		}
	}
	for i, v := range a {
		if v == 0 {
			continue
		}
		if v > 1 {
			// An exponential code with two values in the first class.
			k := bits.Len(uint(v)) - 1
			r.raw(1<<k-2, k)
			r.raw(uint32(v-1<<k), k)
		}
		r.raw(b2u([2]int16{d.x, d.y}[i] < 0), 1)
	}
}

// likely returns the candidates for the luma mode of a block.
func (x *encWorker) likely(px, py int) [3]int {
	a, b := modeDC, modeDC
	at := py>>2*x.w4 + px>>2
	if px > x.ctbX || x.left {
		a = int(x.mode[at-1])
	}
	if py > x.ctbY {
		b = int(x.mode[at-x.w4])
	}
	return candidates(a, b)
}

func (x *encWorker) writeModes(px, py int, u *unit) {
	r := &x.rec1
	parts, size := 1, 1<<u.lg
	if u.part == partNxN {
		parts, size = 4, size>>1
	}
	var place [4]int // among the candidates, or -1
	var cand [4][3]int
	for i := range parts {
		cand[i] = x.likely(px+i&1*size, py+i>>1*size)
		place[i] = -1
		for k, m := range cand[i] {
			if m == int(u.luma[i]) {
				place[i] = k
			}
		}
		r.bin(ctxPrevIntra, b2u(place[i] >= 0))
	}
	for i := range parts {
		switch place[i] {
		case -1:
			m := int(u.luma[i])
			for _, c := range cand[i] {
				if c < int(u.luma[i]) {
					m--
				}
			}
			r.raw(uint32(m), 5)
		case 0:
			r.raw(0, 1)
		default:
			r.raw(uint32(1+place[i]), 2)
		}
	}
	r.bin(ctxChroma, b2u(u.chroma != derivedMode))
	if u.chroma != derivedMode {
		r.raw(uint32(u.chroma), 2)
	}
}

// canSplit reports if a flag tells whether the transform of a unit is split.
func (x *encWorker) canSplit(u *unit) bool {
	return u.lg < 6 && x.sps.maxDepth[b2u(u.intra)] > 0 && !(u.intra && u.part == partNxN)
}

func (x *encWorker) writeTransforms(px, py int, u *unit) {
	r := &x.rec1
	lg := int(u.lg)
	if x.canSplit(u) {
		r.bin(ctxSplitTx+5-lg, b2u(u.split))
	}
	var cbf [3]bool
	for c := 1; c < 3; c++ {
		for i := range u.tx[c] {
			cbf[c] = cbf[c] || u.tx[c][i].n > 0
		}
		r.bin(ctxCbfChroma, b2u(cbf[c]))
	}
	chroma := cbf[1] || cbf[2]
	if !u.split {
		luma := u.tx[0][0].n > 0
		if u.intra || chroma {
			r.bin(ctxCbfLuma+1, b2u(luma))
		}
		x.deltaQP(luma || chroma)
		x.writeBlocks(px, py, u, 0, lg, true)
		return
	}
	lg--
	for i := range 4 {
		coded := chroma
		if lg > 2 {
			coded = false
			for c := 1; c < 3; c++ {
				if cbf[c] {
					v := u.tx[c][i].n > 0
					r.bin(ctxCbfChroma+1, b2u(v))
					coded = coded || v
				}
			}
		}
		luma := u.tx[0][i].n > 0
		r.bin(ctxCbfLuma, b2u(luma))
		x.deltaQP(luma || coded)
		tx, ty := px+i&1<<lg, py+i>>1<<lg
		x.edge(tx, ty, 1<<lg, 1<<lg, edgeTxV|edgeTxH)
		x.writeBlocks(tx, ty, u, i, lg, lg > 2 || i == 3)
	}
}

// Whether a group of units has its quantization parameter in the stream.
const (
	deltaOpen = iota
	deltaNow  // it comes with the current unit
	deltaDone
)

// deltaQP leaves a place for the quantization parameter along with the first
// coefficients of a group.
func (x *encWorker) deltaQP(coded bool) {
	if coded && x.delta == deltaOpen {
		x.delta = deltaNow
		x.rec1.bins = append(x.rec1.bins, binDelta)
	}
}

// delta codes a difference of quantization parameters.
func (c *coder) delta(d int) {
	n := max(d, -d)
	for i := range min(n+1, 5) {
		c.bin(ctxQPDelta+min(i, 1), b2u(i < n))
	}
	if n >= 5 {
		v := n - 5 + 1
		k := bits.Len(uint(v)) - 1
		c.raw(1<<(k+1)-2, k+1)
		c.raw(uint32(v-1<<k), k)
	}
	if n > 0 {
		c.raw(b2u(d < 0), 1)
	}
}

// writeBlocks writes the coefficients of transform i of a unit.
func (x *encWorker) writeBlocks(px, py int, u *unit, i, lg int, chroma bool) {
	part := 0
	if u.part == partNxN {
		part = i
	}
	if t := &u.tx[0][i]; t.n > 0 {
		n := 1 << lg >> 2
		for j := range n {
			row := x.flags[(py>>2+j)*x.w4+px>>2:][:n]
			for k := range row {
				row[k] |= hasCoefs
			}
		}
		x.writeCoefs(x.levels[t.at:][:t.n], lg, 0, int(u.luma[part]), t.skip)
	}
	if !chroma {
		return
	}
	if lg > 2 {
		lg--
	} else {
		i = 0 // one block for all four of luma
	}
	mode := chromaOf(u.chroma, u.luma[0])
	for c := 1; c < 3; c++ {
		if t := &u.tx[c][i]; t.n > 0 {
			x.writeCoefs(x.levels[t.at:][:t.n], lg, c, mode, t.skip)
		}
	}
}

// lastOf splits a coordinate of the last coefficient into a prefix and the
// suffix with its length.
func lastOf(v int) (prefix, suffix, n int) {
	if v < 4 {
		return v, 0, 0
	}
	l := bits.Len(uint(v)) - 1
	n = l - 1
	return 2*l + v>>n&1, v & (1<<n - 1), n
}

// remaining writes the part of a level that the flags do not cover.
func (x *encWorker) remaining(v, rice int) {
	r := &x.rec1
	n := v >> rice
	if n < 4 {
		r.raw(1<<(n+1)-2, n+1)
		r.raw(uint32(v&(1<<rice-1)), rice)
		return
	}
	k := bits.Len(uint(n-2)) - 1
	n = k + 3
	v -= (1<<k + 2) << rice
	r.raw(1<<(n+1)-2, n+1)
	r.raw(uint32(v), k+rice)
}

// scanOf returns the order of the coefficients. Only intra blocks have orders
// that depend on the mode.
func (x *encWorker) scanOf(intra bool, lg, c, mode int) int {
	if !intra {
		return scanDiag
	}
	return x.sps.scanFor(lg, c, mode)
}

// writeCoefs writes the levels of a transform block, which are in scan order
// and end with one that is not zero.
func (x *encWorker) writeCoefs(lv []int16, lg, c, mode int, skip bool) {
	r := &x.rec1
	ch := min(c, 1)
	if x.pps.transformSkip && lg == 2 {
		r.bin(ctxSkipTx+ch, b2u(skip))
	}
	scan := x.scanOf(x.units[x.next].intra, lg, c, mode)
	groups, inner := scans[scan][lg-2], (*[16]uint8)(scans[scan][2])
	end := len(lv) - 1
	last, first := end>>4, end&15
	lx := int(groups[last]&15)<<2 + int(inner[first]&15)
	ly := int(groups[last]>>4)<<2 + int(inner[first]>>4)
	if scan == scanVer {
		lx, ly = ly, lx
	}
	px, sx, nx := lastOf(lx)
	py, sy, ny := lastOf(ly)
	offset, shift := lastContext(lg, c)
	for k, n := range [2]int{px, py} {
		base := [2]int{ctxLastX, ctxLastY}[k] + offset
		for i := range n {
			r.bin(base+i>>shift, 1)
		}
		if n < 2*lg-1 {
			r.bin(base+n>>shift, 0)
		}
	}
	r.raw(uint32(sx), nx)
	r.raw(uint32(sy), ny)

	groupBase, g1Base, g2Base := ctxGroup+2*ch, ctxGreater1+16*ch, ctxGreater2+4*ch
	var coded [9][9]uint8
	carry := 1
	for i := last; i >= 0; i-- {
		gx, gy := int(groups[i]&15), int(groups[i]>>4)
		near := coded[gy][gx+1] | coded[gy+1][gx]<<1
		group := lv[16*i : min(16*i+16, len(lv))]
		k := len(group) - 1
		var at [16]uint8
		n := 0
		for j := k; j >= 0; j-- {
			if group[j] != 0 {
				at[n&15] = uint8(j)
				n++
			}
		}
		infer := false
		if i < last && i > 0 {
			r.bin(groupBase+int(b2u(near != 0)), b2u(n > 0))
			if n == 0 {
				continue
			}
			infer = true
		}
		coded[gy][gx] = 1
		if i == last {
			k--
		}
		base, tab := sigContexts(scan, lg, c, i, int(near), false)
		for ; k > 0; k-- {
			r.bin(base+int(tab[k]), b2u(group[k] != 0))
		}
		if k == 0 && !(infer && at[0] == 0) {
			ctx := base + int(tab[0])
			if i == 0 {
				ctx = ctxSig + 27*ch
			}
			r.bin(ctx, b2u(group[0] != 0))
		}
		if n == 0 {
			continue
		}
		set := 0
		if i > 0 && c == 0 {
			set = 2
		}
		if i != last && carry == 0 {
			set++
		}
		carry = 1
		big := -1
		var sign uint32
		for j := range n {
			v := int(group[at[j]])
			sign <<= 1
			if v < 0 {
				sign |= 1
				v = -v
			}
			if j >= 8 {
				continue
			}
			r.bin(g1Base+4*set+carry, b2u(v > 1))
			if v > 1 {
				carry = 0
				if big < 0 {
					big = j
				}
			} else if carry > 0 && carry < 3 {
				carry++
			}
		}
		if big >= 0 {
			v := group[at[big]]
			r.bin(g2Base+set, b2u(max(v, -v) > 2))
		}
		if int(at[0])-int(at[n-1]) > 3 { // the parity tells the last sign
			r.raw(sign>>1, n-1)
		} else {
			r.raw(sign, n)
		}
		rice := 0
		for j := range n {
			v := int(group[at[j]])
			v = max(v, -v)
			most := 1
			if j < 8 {
				most = 2
				if j == big {
					most = 3
				}
			}
			if v < most {
				continue
			}
			x.remaining(v-most, rice)
			if v > 3<<rice && rice < 4 {
				rice++
			}
		}
	}
}

// writeSao writes the sample adaptive offsets of a coding tree block, as the
// first thing in it.
func (x *encWorker) writeSao(col, row int) {
	c := &x.code
	rs := row*x.sps.ctbW + col
	p := &x.sao[rs]
	for i, ok := range [2]bool{col > 0, row > 0} {
		if ok {
			same := *p == x.sao[rs-[2]int{1, x.sps.ctbW}[i]]
			c.bin(ctxSaoMerge, b2u(same))
			if same {
				return
			}
		}
	}
	for i := range p {
		s := &p[i]
		if i < 2 {
			c.bin(ctxSaoType, b2u(s.kind != saoOff))
			if s.kind != saoOff {
				c.raw(uint32(s.kind-saoBand), 1)
			}
		}
		if s.kind == saoOff {
			continue
		}
		for _, v := range s.offset {
			v := int(max(v, -v))
			for range v {
				c.raw(1, 1)
			}
			if v < mostOffset {
				c.raw(0, 1)
			}
		}
		if s.kind == saoBand {
			for _, v := range s.offset {
				if v != 0 {
					c.raw(b2u(v < 0), 1)
				}
			}
			c.raw(uint32(s.class), 5)
		} else if i != 2 {
			c.raw(uint32(s.class), 2)
		}
	}
}

// mostOffset is the largest sample adaptive offset for samples of eight bits.
const mostOffset = 7
