package av1

import "math/bits"

// choice is how to code a block.
type choice struct {
	block
	at      int32 // of its coefficients in encWorker.levels
	seg     uint8
	further uint8 // which of the candidates for vectors it uses
}

// part is a block within a region: its offset, size and edge flags.
type part struct{ x, y, bs, edges uint8 }

// splitRegion lists the blocks of a partition, but for a split into regions.
func splitRegion(out []part, bl, bp int, edges uint8) []part {
	h := uint8(16 >> bl)
	tr, bot := edges&hasTR, edges&hasBL
	b0, b1 := blockSizes[bl][bp][0], blockSizes[bl][bp][1]
	h0, h1 := edges|hasBL, bot
	v0, v1 := edges|hasTR, tr
	if bl == bl8x8 {
		h1 = edges & (hasBL | hasTR420)
		v1 = edges & (hasTR | hasBL420 | hasBL422)
	}
	switch bp {
	case partitionNone:
		return append(out, part{0, 0, b0, edges})
	case partitionH:
		return append(out, part{0, 0, b0, h0}, part{0, h, b0, h1})
	case partitionV:
		return append(out, part{0, 0, b0, v0}, part{h, 0, b0, v1})
	case partitionSplit:
		return append(out, part{0, 0, bs4x4, hasTR | hasBL}, part{1, 0, bs4x4, tr | hasBL422},
			part{0, 1, bs4x4, edges | hasTR444}, part{1, 1, bs4x4, edges & (hasTR420 | hasBL420 | hasBL422)})
	case partitionTTopSplit:
		return append(out, part{0, 0, b0, hasTR | hasBL}, part{h, 0, b0, v1}, part{0, h, b1, h1})
	case partitionTBottomSplit:
		return append(out, part{0, 0, b0, h0}, part{0, h, b1, v0}, part{h, h, b1, 0})
	case partitionTLeftSplit:
		return append(out, part{0, 0, b0, hasTR | hasBL}, part{0, h, b0, h1}, part{h, 0, b1, v1})
	case partitionTRightSplit:
		return append(out, part{0, 0, b0, v0}, part{h, 0, b1, h0}, part{h, h, b1, 0})
	case partitionH4:
		mid := uint8(hasBL)
		if bl == bl16x16 {
			mid |= edges & hasTR420
		}
		return append(out, part{0, 0, b0, h0}, part{0, h / 2, b0, mid}, part{0, h, b0, hasBL}, part{0, h * 3 / 2, b0, h1})
	case partitionV4:
		mid := uint8(hasTR)
		if bl == bl16x16 {
			mid |= edges & (hasBL420 | hasBL422)
		}
		return append(out, part{0, 0, b0, v0}, part{h / 2, 0, b0, mid}, part{h, 0, b0, hasTR}, part{h * 3 / 2, 0, b0, v1})
	}
	return out
}

// partAt returns where the partition of a region in the current superblock is
// kept.
func (x *encWorker) partAt(bl, bx, by int) *uint8 {
	return &x.parts[bl][(by&15)>>1<<3|(bx&15)>>1]
}

func (t *tile) partContext(bl int) int {
	return int(t.above.part[(t.bx-t.x0)>>1]>>(4-bl)&1 | t.left.part[(t.by&31)>>1]>>(4-bl)&1<<1)
}

func (t *tile) notePart(bl, bp int) {
	i, j, n := (t.bx-t.x0)>>1, (t.by&31)>>1, 16>>bl
	fill(t.above.part[i:i+n], alPartCtx[0][bl][bp])
	fill(t.left.part[j:j+n], alPartCtx[1][bl][bp])
}

// writeRegion records the symbols of a square region.
func (x *encWorker) writeRegion(bl int, edges uint8) {
	t, d := &x.tile, x.tile.d
	hsz := 16 >> bl
	fitsH, fitsV := d.bw > t.bx+hsz, d.bh > t.by+hsz
	kids := [4]uint8{hasTR | hasBL, edges & hasTR, hasTR | edges&hasBL, 0}
	if !fitsH && !fitsV {
		x.writeRegion(bl+1, kids[0])
		return
	}
	cdf := &t.cdf.m.partition[bl][t.partContext(bl)]
	bp := int(*x.partAt(bl, t.bx, t.by))
	if fitsH && fitsV {
		x.taper.symbol(cdf[:], int(partitionTypeCount[bl]), bp)
	} else {
		x.taper.split(cdf, fitsH, bl, bp == partitionSplit)
	}
	bx, by := t.bx, t.by
	if bp == partitionSplit && bl != bl8x8 {
		for k, e := range kids {
			if k&1 != 0 && !fitsH || k&2 != 0 && !fitsV {
				continue
			}
			t.bx, t.by = bx+k&1*hsz, by+k>>1*hsz
			x.writeRegion(bl+1, e)
		}
		t.bx, t.by = bx, by
		return
	}
	var parts [4]part
	for _, p := range splitRegion(parts[:0], bl, bp, edges) {
		if t.bx, t.by = bx+int(p.x), by+int(p.y); t.bx < d.bw && t.by < d.bh {
			x.writeBlock(&x.choices[t.by&15][t.bx&15])
		}
	}
	t.bx, t.by = bx, by
	t.notePart(bl, bp)
}

// foldSegment[pred][s] is how segment s is coded.
var foldSegment = func() (t [maxSegments][maxSegments]uint8) {
	for p := range t {
		for i := range maxSegments {
			t[p][unfoldSegment(i, p, maxSegments)] = uint8(i)
		}
	}
	return t
}()

func (t *tile) setSegments(v uint8, w4, h4 int) {
	for y := range h4 {
		fill(t.d.segs[(t.by+y)*t.d.bw+t.bx:][:w4], v)
	}
}

// writeBlock records the symbols of a block, and what later blocks and the
// filters need of it.
func (x *encWorker) writeBlock(k *choice) {
	t, w := &x.tile, &x.taper
	d, h, b := t.d, t.d.h, &k.block
	m := &t.cdf.m
	dim := &blockDimensions[b.bs]
	bw4, bh4 := int(dim[0]), int(dim[1])
	w4, h4 := min(bw4, d.bw-t.bx), min(bh4, d.bh-t.by)
	ax, ly := t.bx-t.x0, t.by&31
	a, l := t.above, t.left
	if h.skipMode && min(bw4, bh4) > 1 {
		w.bool(&t.cdf.mi.skipMode[a.skipMode[ax]+l.skipMode[ly]], b.skipMode)
	}
	if !b.skipMode {
		w.bool(&m.skip[a.skip[ax]+l.skip[ly]], b.skip)
	}
	if h.segEnabled {
		pred, ctx := t.segmentGuess()
		if b.skip {
			t.seg = pred
		} else {
			t.seg = int(k.seg)
			w.symbol(t.cdf.m.segID[ctx][:], maxSegments-1, int(foldSegment[pred][t.seg]))
		}
		t.setSegments(uint8(t.seg), w4, h4)
	}
	if !b.skip {
		if x.unmarked {
			w.mark(markFilter, t.by>>4*d.w64+t.bx>>4)
			x.unmarked = false
		}
		for y := t.by >> 1; y < (t.by+h4+1)>>1; y++ {
			fill(d.coded[y*d.bw>>1+t.bx>>1:][:(w4+t.bx&1+1)>>1], true)
		}
	}
	if !h.intra {
		n := t.lookAround()
		if !b.skipMode {
			w.bool(&t.cdf.mi.intra[n.intra()], b.inter)
		}
		if b.inter {
			x.writeInter(k, &n)
		} else {
			x.writeIntra(b)
		}
	} else {
		x.writeIntra(b)
	}
	if b.inter {
		x.writeSplits(b)
	}
	x.writeResidual(k, w4, h4)
	if b.inter {
		t.noteInter(b)
		d.markInter(b, w4, h4, false)
	} else {
		d.markEdges(b, w4, h4)
		t.noteIntra(b)
	}
	t.note(b)
}

// signOf codes a sign as chroma from luma does.
func signOf(v int8) int {
	switch {
	case v == 0:
		return 0
	case v < 0:
		return 1
	}
	return 2
}

func (x *encWorker) writeIntra(b *block) {
	t, w := &x.tile, &x.taper
	d, h, m := t.d, t.d.h, &t.cdf.m
	dim := &blockDimensions[b.bs]
	ax, ly := t.bx-t.x0, t.by&31
	a, l := t.above, t.left
	mode := int(b.yMode)
	if mode == filterPred {
		mode = dcPred
	}
	modes := &t.cdf.mi.yMode[sizeGroup[b.bs]]
	if h.intra {
		modes = &t.cdf.kfym[intraModeContext[a.mode[ax]]][intraModeContext[l.mode[ly]]]
	}
	w.symbol(modes[:], nIntraPredModes-1, mode)
	angled := dim[2]+dim[3] >= 2
	if angled && mode >= vertPred && mode <= vertLeftPred {
		w.symbol(m.angleDelta[mode-vertPred][:], 6, int(b.yAngle)+3)
	}
	if b.chroma {
		cfl := max(dim[0], dim[1]) <= 8
		uv := int(b.uvMode)
		w.symbol(m.uvMode[b2i(cfl)][mode][:], nUvIntraPredModes-2+b2i(cfl), uv)
		if uv == cflPred {
			u, v := signOf(b.cfl[0]), signOf(b.cfl[1])
			w.symbol(m.cflSign[:], 7, u*3+v-1)
			if u != 0 {
				w.symbol(m.cflAlpha[b2i(u == 2)*3+v][:], 15, abs(int(b.cfl[0]))-1)
			}
			if v != 0 {
				w.symbol(m.cflAlpha[b2i(v == 2)*3+u][:], 15, abs(int(b.cfl[1]))-1)
			}
		} else if angled && uv >= vertPred && uv <= vertLeftPred {
			w.symbol(m.angleDelta[uv-vertPred][:], 6, int(b.uvAngle)+3)
		}
	}
	if mode == dcPred && max(dim[0], dim[1]) <= 8 && d.s.filterIntra {
		w.bool(&m.useFilterIntra[b.bs], b.yMode == filterPred)
		if b.yMode == filterPred {
			w.symbol(m.filterIntra[:], 4, int(b.yAngle))
		}
	}
	big := int(maxTxfmSizeForBs[b.bs][0])
	if td := &txDims[big]; h.txSwitchable && td.max > tx4x4 {
		n := 0
		for tx := big; tx != int(b.tx); tx = int(txDims[tx].sub) {
			n++
		}
		w.symbol(m.txsz[td.max-1][t.sizeContext(td)][:], min(int(td.max), 2), n)
	}
}

func (t *tile) sizeContext(td *txInfo) int {
	return b2i(t.left.txIntra[t.by&31] >= int8(td.lh)) + b2i(t.above.txIntra[t.bx-t.x0] >= int8(td.lw))
}

// writeFurther records which of n candidates a block uses.
func (x *encWorker) writeFurther(from, n, at int) {
	t := &x.tile
	for i := from; i < from+2 && n > i+1; i++ {
		x.taper.bool(&t.cdf.mi.drlBit[t.stack.furtherContext(i)], at > i)
		if at == i {
			break
		}
	}
}

func (x *encWorker) writeRefs(b *block, n *around) {
	w, m := &x.taper, &x.tile.cdf.mi
	r := b.ref
	if r[1] < 0 {
		c := &m.ref
		if w.bool(&c[0][n.backward()], r[0] >= 4); r[0] >= 4 {
			if w.bool(&c[1][n.alt()], r[0] == 6); r[0] < 6 {
				w.bool(&c[5][n.backOrAlt2()], r[0] == 5)
			}
			return
		}
		if w.bool(&c[2][n.lastOrGold()], r[0] >= 2); r[0] >= 2 {
			w.bool(&c[4][n.last3OrGold()], r[0] == 3)
		} else {
			w.bool(&c[3][n.lastOrLast2()], r[0] == 1)
		}
		return
	}
	both := r[0] < 4 && r[1] >= 4
	w.bool(&m.compDir[n.direction()], both)
	if !both {
		if w.bool(&m.compUniRef[0][n.backward()], r[0] >= 4); r[0] >= 4 {
			return
		}
		if w.bool(&m.compUniRef[1][n.lastPair()], r[1] > 1); r[1] > 1 {
			w.bool(&m.compUniRef[2][n.last3OrGold()], r[1] == 3)
		}
		return
	}
	if w.bool(&m.compFwdRef[0][n.lastOrGold()], r[0] >= 2); r[0] >= 2 {
		w.bool(&m.compFwdRef[2][n.last3OrGold()], r[0] == 3)
	} else {
		w.bool(&m.compFwdRef[1][n.lastOrLast2()], r[0] == 1)
	}
	if w.bool(&m.compBwdRef[0][n.alt()], r[1] == 6); r[1] < 6 {
		w.bool(&m.compBwdRef[1][n.backOrAlt2()], r[1] == 5)
	}
}

func (x *encWorker) writeInter(k *choice, n *around) {
	t, w, b := &x.tile, &x.taper, &k.block
	h, m := t.d.h, &t.cdf.mi
	if b.skipMode {
		return
	}
	dim := &blockDimensions[b.bs]
	small := min(dim[0], dim[1]) == 1
	pair := b.join != joinNone
	if h.compound && !small {
		w.bool(&m.comp[n.pair()], pair)
	}
	x.writeRefs(b, n)
	var fractions bool
	if pair {
		count, ctx := t.findMVs([2]int8{b.ref[0] + 1, b.ref[1] + 1}, int(b.bs), b.edges)
		w.symbol(m.compInterMode[ctx][:], 7, int(b.mode))
		modes := &pairModes[b.mode]
		if b.mode == pairNew {
			x.writeFurther(0, count, int(k.further))
		} else if modes[0] == modeNear || modes[1] == modeNear {
			x.writeFurther(1, count, int(k.further))
		}
		fractions = b.mode != pairGlobal
		for i := range 2 {
			if modes[i] == modeNew {
				x.writeMV(b.mv[i], t.stack.c[k.further&7].mv[i])
			}
		}
		if t.d.s.jointComp {
			w.bool(&m.jntComp[t.averageContext(b.ref, n)], b.join == joinAverage)
		}
	} else {
		count, ctx := t.findMVs([2]int8{b.ref[0] + 1, -1}, int(b.bs), b.edges)
		fractions = true
		if w.bool(&m.newmvMode[ctx&7], b.mode != modeNew); b.mode == modeNew {
			x.writeFurther(0, count, int(k.further))
			pred := t.stack.c[k.further&7].mv[0]
			if count <= 1 {
				h.round(&pred)
			}
			x.writeMV(b.mv[0], pred)
		} else if w.bool(&m.globalmvMode[ctx>>3&1], b.mode != modeGlobal); b.mode == modeGlobal {
			fractions = small
		} else if w.bool(&m.refmvMode[ctx>>4], b.mode == modeNear); b.mode == modeNear {
			x.writeFurther(1, count, int(k.further))
		}
		x.writeMotion(b, n)
		fractions = fractions && b.motion != motionWarped
	}
	if h.filter == filterSwitchable && fractions {
		w.symbol(m.filter[0][n.filter(pair, 0, b.ref[0])][:], 2, int(b.filter[0]))
	}
}

func (x *encWorker) writeMotion(b *block, n *around) {
	t := &x.tile
	switch kinds, _ := t.motionKinds(b, n); kinds {
	case 1:
		x.taper.bool(&t.cdf.mi.obmc[b.bs], b.motion != motionSimple)
	case 2:
		x.taper.symbol(t.cdf.mi.motionMode[b.bs][:], 2, int(b.motion))
	}
}

func (x *encWorker) writeMV(v, pred mv) {
	t, w := &x.tile, &x.taper
	dy, dx := int(v.y)-int(pred.y), int(v.x)-int(pred.x)
	w.symbol(t.cdf.mvJoint[:], 3, 2*b2i(dy != 0)+b2i(dx != 0))
	for i, v := range [2]int{dy, dx} {
		if v == 0 {
			continue
		}
		c := &t.cdf.mvComp[i]
		w.bool(&c.sign, v < 0)
		v = abs(v) - 1
		up, fp, hp := v>>3, v>>1&3, v&1
		cl := 0
		fraction, fine := &c.classNFp, &c.classNHp
		if up > 1 {
			cl = bits.Len(uint(up)) - 1
		}
		w.symbol(c.classes[:], 10, cl)
		if cl == 0 {
			w.bool(&c.class0, up != 0)
			fraction, fine = &c.class0Fp[up], &c.class0Hp
		} else {
			for k := range cl {
				w.bool(&c.classN[k], up>>k&1 != 0)
			}
		}
		w.symbol(fraction[:], 3, fp)
		if t.d.h.fineMV {
			w.bool(fine, hp != 0)
		}
	}
}

// writeSplits is the counterpart of splitTransforms.
func (x *encWorker) writeSplits(b *block) { x.splits(b, true) }

// noteSplits only tells later blocks about the transforms.
func (x *encWorker) noteSplits(b *block) { x.splits(b, false) }

func (x *encWorker) splits(b *block, record bool) {
	t, h := &x.tile, x.tile.d.h
	dim := &blockDimensions[b.bs]
	bw4, bh4 := int(dim[0]), int(dim[1])
	ax, ly := t.bx-t.x0, t.by&31
	switch {
	case !b.skip && b.tx == tx4x4:
		fill(t.above.tx[ax:ax+bw4], tx4x4)
		fill(t.left.tx[ly:ly+bh4], tx4x4)
	case !h.txSwitchable || b.skip:
		fill(t.above.tx[ax:ax+bw4], int8(dim[2]))
		fill(t.left.tx[ly:ly+bh4], int8(dim[3]))
	default:
		td := &txDims[b.tx]
		for y := 0; y < bh4; y += int(td.h) {
			for u := 0; u < bw4; u += int(td.w) {
				x.splitAt(b, int(b.tx), 0, u, y, u/int(td.w), y/int(td.h), record)
			}
		}
	}
}

func (x *encWorker) splitAt(b *block, tx, depth, u, y, xo, yo int, record bool) {
	t := &x.tile
	td := &txDims[tx]
	ax, ly := t.bx-t.x0+u, t.by&31+y
	split := b.split[min(depth, 1)]&(1<<(yo*4+xo)) != 0 && depth < 2
	if record && depth < 2 && tx > tx4x4 {
		cat := 2*(tx64x64-int(td.max)) - depth
		c := b2i(t.above.tx[ax] < int8(td.lw)) + b2i(t.left.tx[ly] < int8(td.lh))
		x.taper.bool(&t.cdf.m.txpart[cat][c], split)
	}
	if split && td.max > tx8x8 {
		sub := &txDims[td.sub]
		sw, sh := int(sub.w), int(sub.h)
		for j := 0; j <= b2i(td.h >= td.w); j++ {
			for i := 0; i <= b2i(td.w >= td.h); i++ {
				if t.bx+u+i*sw < t.d.bw && t.by+y+j*sh < t.d.bh || i+j == 0 {
					x.splitAt(b, int(td.sub), depth+1, u+i*sw, y+j*sh, 2*xo+i, 2*yo+j, record)
				}
			}
		}
		return
	}
	lw, lh := int8(td.lw), int8(td.lh)
	if split {
		lw, lh = tx4x4, tx4x4
	}
	fill(t.above.tx[ax:ax+int(td.w)], lw)
	fill(t.left.tx[ly:ly+int(td.h)], lh)
}

// eachIntra is eachCopied for blocks that are predicted from around them, which
// have no more than 64 samples a side here.
func (d *job) eachIntra(b *block, w4, h4 int, fn func(tx, plane, x, y int)) {
	for p := range 1 + 2*b2i(b.chroma) {
		w, h, tx := w4, h4, int(b.tx)
		if p > 0 {
			w, h, tx = (w4+1)>>1, (h4+1)>>1, int(b.uvtx)
		}
		td := &txDims[tx]
		for y := 0; y < h; y += int(td.h) {
			for x := 0; x < w; x += int(td.w) {
				fn(tx, p, x, y)
			}
		}
	}
}

// contextsAt returns what the coefficient coder looks at above and to the left
// of a transform, and how much of it lies in the picture.
func (t *tile) contextsAt(tx, p, x, y, w4, h4 int) (a, l []uint8, w, h int) {
	td := &txDims[tx]
	ax, ly := t.bx-t.x0, t.by&31
	if p == 0 {
		return t.above.lcoef[ax+x:], t.left.lcoef[ly+y:], min(int(td.w), w4-x), min(int(td.h), h4-y)
	}
	return t.above.ccoef[p-1][ax>>1+x:], t.left.ccoef[p-1][ly>>1+y:], min(int(td.w), (w4+1)>>1-x), min(int(td.h), (h4+1)>>1-y)
}

// clearContexts notes that a block has no coefficients.
func (t *tile) clearContexts(b *block) {
	dim := &blockDimensions[b.bs]
	bw4, bh4 := int(dim[0]), int(dim[1])
	ax, ly := t.bx-t.x0, t.by&31
	fill(t.above.lcoef[ax:ax+bw4], 0x40)
	fill(t.left.lcoef[ly:ly+bh4], 0x40)
	if b.chroma {
		for p := range 2 {
			fill(t.above.ccoef[p][ax>>1:ax>>1+(bw4+1)>>1], 0x40)
			fill(t.left.ccoef[p][ly>>1:ly>>1+(bh4+1)>>1], 0x40)
		}
	}
}

func (x *encWorker) writeResidual(k *choice, w4, h4 int) {
	t, b := &x.tile, &k.block
	if b.skip {
		t.clearContexts(b)
		return
	}
	levels := x.levels[k.at:]
	each := t.d.eachIntra
	if b.inter {
		each = t.d.eachCopied
	}
	each(b, w4, h4, func(tx, p, u, y int) {
		n := int(levels[0])
		a, l, w, h := t.contextsAt(tx, p, u, y, w4, h4)
		v := x.writeCoefs(b, tx, p, int(levels[1]), levels[2:2+n], a, l)
		fill(a[:w], v)
		fill(l[:h], v)
		levels = levels[2+n:]
	})
}

// typeIndex inverts txTypesPerSet for its four sets.
var typeIndex = func() (t [4][nTxTypes]uint8) {
	for i, s := range [4][2]int{{0, 5}, {5, 7}, {12, 12}, {24, 16}} {
		for k := range s[1] {
			t[i][txTypesPerSet[s[0]+k]] = uint8(k)
		}
	}
	return
}()

func (x *encWorker) writeType(d *txInfo, b *block, typ int) {
	w, m := &x.taper, &x.tile.cdf.m
	if int(d.max)+b2i(!b.inter) >= tx64x64 {
		return
	}
	if !b.inter {
		mode := b.yMode
		if mode == filterPred {
			mode = filterModeToYMode[b.yAngle]
		}
		if d.min == tx16x16 {
			w.symbol(m.txtpIntra2[d.min][mode][:], 4, int(typeIndex[0][typ]))
		} else {
			w.symbol(m.txtpIntra1[d.min][mode][:], 6, int(typeIndex[1][typ]))
		}
		return
	}
	switch {
	case d.max == tx32x32:
		w.bool(&m.txtpInter3[d.min], typ == dctDct)
	case d.min == tx16x16:
		w.symbol(m.txtpInter2[:], 11, int(typeIndex[2][typ]))
	default:
		w.symbol(m.txtpInter1[d.min][:], 15, int(typeIndex[3][typ]))
	}
}

func (x *encWorker) writeCoefs(b *block, tx, plane, typ int, lv []int16, a, l []uint8) uint8 {
	d := &txDims[tx]
	s, c := &x.taper, &x.tile.cdf.coef
	ch := b2i(plane > 0)
	s.bool(&c.skip[d.ctx][skipContext(d, int(b.bs), a, l, plane > 0, 1, 1)], len(lv) == 0)
	if len(lv) == 0 {
		return 0x40
	}
	if plane == 0 {
		x.writeType(d, b, typ)
	}
	lw, lh := min(int(d.lw), 3), min(int(d.lh), 3)
	size := lw + lh
	eob := len(lv) - 1
	bin := eob
	if eob > 1 {
		bin = bits.Len(uint(eob))
	}
	s.symbol(eobCDF(c, size, ch, 0), size+4, bin)
	if eob > 1 {
		n := bin - 2
		s.bool(&c.eobHiBit[d.ctx][ch][n], eob>>n&1 != 0)
		s.bits(eob&(1<<n-1), n)
	}

	lo, hi := &c.baseTok[d.ctx][ch], &c.brTok[min(d.ctx, 3)][ch]
	shift := lh + 2
	stride := 1 << shift
	mask := stride - 1
	scan, off := scans[tx], loCtxOff[tx]
	w := x.quant.levels[:]
	clear(w[:min(len(scan)+2*stride+2, len(w))])
	for i := eob; i >= 0; i-- {
		rc := int(scan[i])
		tok := min(abs(int(lv[i])), 15)
		p := w[rc : rc+2*stride+1]
		mag := uint(p[1]) + uint(p[stride]) + uint(p[stride+1])
		base := min(tok, 3)
		switch {
		case i == eob:
			ctx := 0
			if i > 0 {
				ctx = 1 + b2i(eob > 2<<size) + b2i(eob > 4<<size)
			}
			s.symbol(c.eobBaseTok[d.ctx][ch][ctx][:], 2, base-1)
		case i > 0:
			s.symbol(lo[uint(off[i])+min((mag+uint(p[2])+uint(p[2*stride])+64)>>7, 4)][:], 3, base)
		default:
			s.symbol(lo[0][:], 3, base)
		}
		if tok >= 3 {
			mag = min((mag&63+1)>>1, 6)
			if i > 0 {
				if rc>>shift|rc&mask > 1 {
					mag += 14
				} else {
					mag += 7
				}
			}
			for t, k := tok-3, 0; k < 4; k++ {
				s.symbol(hi[mag][:], 3, min(t, 3))
				if t < 3 {
					break
				}
				t -= 3
			}
		}
		w[rc] = uint8(tok + base<<6)
	}
	for i, v := range lv {
		if v == 0 {
			continue
		}
		if i == 0 {
			s.bool(&c.dcSign[ch][dcSignContext(d, a, l)], v < 0)
		} else {
			s.bits(b2i(v < 0), 1)
		}
		if u := abs(int(v)); u >= 15 {
			s.golomb(u - 15)
		}
	}
	return levelContext(lv)
}
