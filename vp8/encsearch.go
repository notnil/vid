package vp8

import (
	"math"

	"github.com/notnil/vid/internal/look"
	"github.com/notnil/vid/internal/pel"
)

// tuning is what the effort selects.
type tuning struct {
	span    int  // steps of the search for motion
	half    int  // steps at half samples
	quarter int  // and at quarters
	settle  int  // vectors for which the true cost is found
	modes   int  // modes of small blocks for which it is
	split   int  // 0 for no division, 1 for parts of 8x8, 2 for 4x4
	trellis bool // choose levels by a search
	filter  bool // search for the strength of the loop filter
	ahead   int
	once    bool // only search the reference that looks best without a vector
}

// encWorker searches rows of macroblocks.
type encWorker struct {
	worker
	e     *Encoder
	k     *pel.Kernels
	tune  *tuning
	price *prices
	sc    *scaling

	leftNZ [9]uint8
	leftM  [4]uint8

	srcY  [256 + 32]uint8
	srcC  [128 + 32]uint8 // U in the left and V in the right half of each row
	view  [256]uint8
	alt   workspace // for chroma, and for tries
	left  [2][9]uint8
	coefs [mbCoeffs]int16

	trials [2]trial
	chroma part // of the best intra mode
	uv     uint8
	uvBits int
	starts []mv
	band   []uint8
	preds  [nPred + 2][16]uint8
	from   [3]mv // where the search for a part begins
	seen   counts
}

// part is the chroma of a macroblock, once it is coded.
type part struct {
	pred  [128 + 16]uint8
	lev   [2 * stripLen]int16
	ends  [8]uint8
	bits  int
	dist  float32
	plain float32 // error without coefficients
	t, l  [4]uint8
}

// trial is one way to code a macroblock.
type trial struct {
	mb     macroblock
	pred   [256 + 16]uint8 // of luma, or the result if it is done
	done   bool
	lev    [4 * stripLen]int16
	dc     [stripLen]int16
	ends   [17]uint8 // positions after the last levels, the second level at the end
	chroma part
	t, l   [9]uint8
	score  float32
	any    bool // there are levels
}

// macroblock finds the way to code one, and does it.
func (x *encWorker) macroblock(mx, my int) {
	f := x.e.pic
	x.load(mx, my)
	at := my*f.mbw + mx
	x.sc = f.scales[f.segs[at]]
	row, above := f.row(my), f.row(my-1)
	best, next := &x.trials[0], &x.trials[1]
	best.score = math.MaxFloat32
	keep := func() {
		if next.score < best.score {
			best, next = next, best
		}
	}
	x.uv = 255
	var satd int32 = math.MaxInt32 // of the best prediction from other pictures
	if !f.h.key {
		satd = x.interModes(mx, my, &above[mx+1], &row[mx], &above[mx], &best, &next)
	}
	x.intraModes(mx, my, satd, &best, &next, keep)
	x.commit(mx, my, best)
	mb := &row[mx+1]
	*mb = best.mb
	mb.seg = f.segs[at]
}

// load copies the source and what is around the macroblock.
func (x *encWorker) load(mx, my int) {
	f := x.e.pic
	src := f.src
	ys, cs := 16*f.mbw, 8*f.mbw
	for j := range 16 {
		*(*[16]uint8)(x.srcY[16*j:]) = *(*[16]uint8)(src.Y[(16*my+j)*ys+16*mx:])
	}
	for j := range 8 {
		*(*[8]uint8)(x.srcC[16*j:]) = *(*[8]uint8)(src.U[(8*my+j)*cs+8*mx:])
		*(*[8]uint8)(x.srcC[16*j+8:]) = *(*[8]uint8)(src.V[(8*my+j)*cs+8*mx:])
	}
	p := f.cur
	b, a := &x.space, &x.alt
	stride := p.stride[0]
	luma := p.pix[0]
	o := 16*my*stride + 16*mx
	if my > 0 {
		*(*[16]uint8)(b[1:]) = *(*[16]uint8)(luma[o-stride:])
		right := [4]uint8(luma[o-stride+16:])
		if mx == f.mbw-1 {
			v := luma[o-stride+15]
			right = [4]uint8{v, v, v, v}
		}
		for j := range 4 {
			copy(b[4*j*bps+17:], right[:])
		}
	} else {
		for i := range 16 {
			b[1+i] = 127
		}
		for j := range 4 {
			copy(b[4*j*bps+17:], "\x7f\x7f\x7f\x7f")
		}
	}
	corner := func(p []uint8, o, stride int) uint8 {
		switch {
		case my == 0:
			return 127
		case mx == 0:
			return 129
		}
		return p[o-stride-1]
	}
	b[0] = corner(luma, o, stride)
	for j := range 16 {
		v := uint8(129)
		if mx > 0 {
			v = luma[o+j*stride-1]
		}
		b[origin+j*bps-1] = v
	}
	stride = p.stride[1]
	o = 8*my*stride + 8*mx
	for c := range 2 {
		q := p.pix[1+c]
		if my > 0 {
			*(*[8]uint8)(a[1+8*c:]) = *(*[8]uint8)(q[o-stride:])
		} else {
			copy(a[1+8*c:], "\x7f\x7f\x7f\x7f\x7f\x7f\x7f\x7f")
		}
		l := &x.left[c]
		l[0] = corner(q, o, stride)
		for j := range 8 {
			l[1+j] = 129
			if mx > 0 {
				l[1+j] = q[o+j*stride-1]
			}
		}
	}
}

// codeChroma codes the prediction in p.
func (x *encWorker) codeChroma(mx int, p *part) {
	top, left := &x.e.pic.topNZ[mx], &x.leftNZ
	p.t, p.l = [4]uint8(top[4:]), [4]uint8(left[4:])
	p.bits, p.dist = 0, 0
	for j := range 2 {
		c, lev := (*[stripLen]int16)(x.coefs[(4+j)*stripLen:]), (*[stripLen]int16)(p.lev[j*stripLen:])
		forwardStrip(x.srcC[64*j:], 16, p.pred[64*j:], 16, c)
		for i := range 4 {
			t, l := &p.t[i], &p.l[i&2+j]
			p.dist += energy(c[4*i:], 0)
			end, bits, gain := x.quantize(c[4*i:], lev[4*i:], &x.sc.uv, planeUV, int(*t+*l), 0)
			p.bits += bits
			p.dist += gain
			p.ends[4*j+i] = uint8(end)
			*t, *l = b2u(end > 0), b2u(end > 0)
		}
	}
}

func b2u(b bool) uint8 {
	if b {
		return 1
	}
	return 0
}

// finish codes the luma of a prediction and works out the score. bits is the
// cost of the mode. It gives up if the score gets worse than the limit.
func (x *encWorker) finish(mx int, t *trial, bits int, limit float32) {
	t.done = false
	t.score = math.MaxFloat32
	lambda := x.sc.lambda
	t.t, t.l = x.e.pic.topNZ[mx], x.leftNZ
	h := &x.e.pic.h
	modeBits := bits
	bits += cost0(h.skipProb)
	dist, plain := float32(0), float32(0)
	first, plane := 0, planeY
	for j := range 4 {
		forwardStrip(x.srcY[64*j:], 16, t.pred[64*j:], 16, (*[stripLen]int16)(x.coefs[j*stripLen:]))
	}
	any := false
	if !t.mb.split {
		var dc [stripLen]int16
		forwardWHT(&x.coefs, &dc)
		dist = energy(dc[:], 0) / 4
		plain = dist
		end, b, gain := x.quantize(dc[:], t.dc[:], &x.sc.y2, planeY2, int(t.t[8]+t.l[8]), 0)
		bits += b
		dist += gain
		t.ends[16] = uint8(end)
		any = end > 0
		t.t[8], t.l[8] = b2u(any), b2u(any)
		first, plane = 1, planeYNoDC
	}
	for j := range 4 {
		for i := range 4 {
			k := j*stripLen + 4*i
			e := energy(x.coefs[k:], first)
			end, b, gain := x.quantize(x.coefs[k:], t.lev[k:], &x.sc.y1, plane, int(t.t[i]+t.l[j]), first)
			bits += b
			plain += e
			dist += e + gain
			t.ends[4*j+i] = uint8(end)
			nz := b2u(end > first)
			any = any || nz == 1
			t.t[i], t.l[j] = nz, nz
		}
		if dist+lambda*float32(bits) >= limit && plain+lambda*float32(modeBits) >= limit {
			return
		}
	}
	c := &t.chroma
	if t.mb.ref == refIntra {
		*c = x.chroma
	} else {
		x.codeChroma(mx, c)
	}
	*(*[4]uint8)(t.t[4:]), *(*[4]uint8)(t.l[4:]) = c.t, c.l
	for _, e := range c.ends {
		any = any || e > 0
	}
	bits += c.bits
	dist += c.dist
	t.any = any
	t.score = dist + lambda*float32(bits)
	// Without coefficients the macroblock is only a flag.
	for j := range 2 {
		s := (*[stripLen]int16)(x.coefs[(4+j)*stripLen:])
		if t.mb.ref == refIntra {
			break
		}
		for i := range 4 {
			plain += energy(s[4*i:], 0)
		}
	}
	if t.mb.ref == refIntra {
		plain += c.plain
	}
	if s := plain + lambda*float32(modeBits+cost1(h.skipProb)); !any || s < t.score {
		t.score = s
		t.any = false
	}
}

// commit makes the result of a trial part of the picture and records its
// levels.
func (x *encWorker) commit(mx, my int, t *trial) {
	f := x.e.pic
	p := f.cur
	top, left := &f.topNZ[mx], &x.leftNZ
	mb := &t.mb
	whole := mb.y != predB && !mb.split
	mb.skip = !t.any
	mb.nz = 0
	c := &x.coefs
	tape := &f.rows[my].tokens
	if t.any {
		first, plane := 0, planeY
		clear(c[:])
		if whole {
			end := int(t.ends[16])
			tape.block(t.dc[:], planeY2, int(top[8]+left[8]), 0, end)
			nz := b2u(end > 0)
			if end > 0 {
				var dc [stripLen]int16
				for n, k := range scan[:end] {
					dc[k] = int16(int32(t.dc[k]) * x.sc.y2.step[min(n, 1)])
				}
				inverseWHT(&dc, c, end > 1)
				mb.nz = 0xFFFF
			}
			top[8], left[8] = nz, nz
			first, plane = 1, planeYNoDC
		}
		for i := range 16 {
			k := i>>2*stripLen + i&3*4
			end := int(t.ends[i])
			a, l := &top[i&3], &left[i>>2]
			tape.block(t.lev[k:], plane, int(*a+*l), first, end)
			for n := first; n < end; n++ {
				at := k + int(scan[n&15])
				c[at] = int16(int32(t.lev[at]) * x.sc.y1.step[min(n, 1)])
			}
			nz := b2u(end > first)
			*a, *l = nz, nz
			mb.nz |= uint32(nz) << i
		}
		for ch := range 2 {
			for i := range 4 {
				k := i>>1*stripLen + 8*ch + i&1*4
				j := i>>1*4 + 2*ch + i&1
				end := int(t.chroma.ends[j])
				a, l := &top[4+2*ch+i&1], &left[4+2*ch+i>>1]
				tape.block(t.chroma.lev[k:], planeUV, int(*a+*l), 0, end)
				for n := range end {
					at := k + int(scan[n&15])
					c[4*stripLen+at] = int16(int32(t.chroma.lev[at]) * x.sc.uv.step[min(n, 1)])
				}
				nz := b2u(end > 0)
				*a, *l = nz, nz
				mb.nz |= uint32(nz) << (16 + j)
			}
		}
	} else {
		a, l := top[8], left[8]
		*top, *left = [9]uint8{}, [9]uint8{}
		if !whole {
			top[8], left[8] = a, l
		}
	}
	stride := p.stride[0]
	luma := p.pix[0][16*my*stride+16*mx:]
	if t.done && !t.any {
		// Small blocks were predicted from ones with levels, but there are
		// none. This only happens if none of them has any.
		mb.nz = 0
	}
	if !t.done {
		for j := range 4 {
			if mb.nz>>(4*j)&15 != 0 {
				inverseStrip(t.pred[:], 64*j, 16, (*[stripLen]int16)(c[j*stripLen:]))
			}
		}
	}
	for j := range 16 {
		*(*[16]uint8)(luma[j*stride:]) = *(*[16]uint8)(t.pred[16*j:])
	}
	for j := range 2 {
		if mb.nz>>(16+4*j)&15 != 0 {
			inverseStrip(t.chroma.pred[:], 64*j, 16, (*[stripLen]int16)(c[(4+j)*stripLen:]))
		}
	}
	stride = p.stride[1]
	o := 8*my*stride + 8*mx
	for j := range 8 {
		r := (*[16]uint8)(t.chroma.pred[16*j:])
		*(*[8]uint8)(p.pix[1][o+j*stride:]) = *(*[8]uint8)(r[:])
		*(*[8]uint8)(p.pix[2][o+j*stride:]) = *(*[8]uint8)(r[8:])
	}
	if f.h.key {
		m := &f.topM[mx]
		if mb.y == predB {
			*m = [4]uint8(mb.modes[12:])
			x.leftM = [4]uint8{mb.modes[3], mb.modes[7], mb.modes[11], mb.modes[15]}
		} else {
			*m = [4]uint8{mb.y, mb.y, mb.y, mb.y}
			x.leftM = *m
		}
	}
}

// candidate is a way to predict from another picture.
type candidate struct {
	mb   macroblock
	bits int
	cost int32
}

// interModes tries predictions from other pictures and returns the lowest
// cost in sums of differences.
func (x *encWorker) interModes(mx, my int, above, left, corner *macroblock, best, next **trial) int32 {
	f := x.e.pic
	h := &f.h
	b := area{16 * mx, 16 * my, 16, 16}
	edge := boundsAt(mx, my, f.mbw, f.mbh)
	var list [12]candidate
	n := 0
	add := func(c candidate) {
		i := n
		if n < len(list) {
			n++
		} else {
			i--
			if list[i].cost <= c.cost {
				return
			}
		}
		for ; i > 0 && list[i-1].cost > c.cost; i-- {
			list[i] = list[i-1]
		}
		list[i] = c
	}
	base := cost1(h.interProb)
	low := int32(math.MaxInt32)
	for ref := refLast; ref <= refAlt; ref++ {
		r := f.refs[ref]
		if r == nil {
			continue
		}
		near, votes := nearby(above, left, corner, uint8(ref), &h.flip)
		p := [4]uint8{motionProbs[votes[0]][0], motionProbs[votes[1]][1], motionProbs[votes[2]][2], motionProbs[votes[3]][3]}
		bits := base
		if ref == refLast {
			bits += cost0(h.otherProb)
		} else {
			bits += cost1(h.otherProb) + costOf(ref == refAlt, h.altProb)
		}
		try := func(v mv, bits int) int32 {
			c := x.compare(r, b, v) + x.worth(bits)
			add(candidate{mb: macroblock{y: predDC, ref: uint8(ref), mv: v}, bits: bits, cost: c})
			low = min(low, c)
			return c
		}
		try(mv{}, bits+cost0(p[0]))
		bits += cost1(p[0])
		v1, v2 := edge.clamp(near[1]), edge.clamp(near[2])
		if v1 != (mv{}) {
			try(v1, bits+cost0(p[1]))
		}
		bits += cost1(p[1])
		if v2 != (mv{}) && v2 != v1 {
			try(v2, bits+cost0(p[2]))
		}
		bits += cost1(p[2])
		if ref != refLast && x.tune.once && list[0].mb.ref != uint8(ref) {
			continue
		}
		pred := edge.clamp(near[0])
		starts := append(x.starts[:0], mv{}, v1, v2)
		for _, m := range [3]*macroblock{above, left, corner} {
			if m.ref != refIntra && m.ref != uint8(ref) && f.refs[m.ref] != nil {
				starts = append(starts, m.mv)
			}
		}
		// The motion over all frames in between.
		s, at := x.e.series, x.e.at
		to := at - (f.src.Number - r.number)
		if r.number > f.src.Number {
			to = len(s) - 1
		}
		if to >= -1 {
			v := look.Path(s, at, to, mx, my)
			starts = append(starts, mv{v.X, v.Y})
			if to == at-1 {
				hints := f.src.Hints(0, 1)
				k := my*f.mbw + mx
				if hints != nil && mx+1 < f.mbw {
					starts = append(starts, mv{hints[k+1].X, hints[k+1].Y})
				}
				if hints != nil && my+1 < f.mbh {
					starts = append(starts, mv{hints[k+f.mbw].X, hints[k+f.mbw].Y})
				}
			}
		}
		x.starts = starts
		v, cost := x.search(r, b, pred, starts, x.tune.span)
		if v != (mv{}) && v != v1 && v != v2 {
			bits := bits + cost0(p[3])
			cost += x.worth(bits)
			add(candidate{mb: macroblock{y: predDC, ref: uint8(ref), mv: v}, bits: bits + x.price.of(v, pred), cost: cost})
			low = min(low, cost)
		}
		if x.tune.split > 0 && (ref == refLast || uint8(ref) == list[0].mb.ref) {
			x.divide(b, r, uint8(ref), above, left, pred, list[0].mb.mv, bits+cost1(p[3]), add)
			low = min(low, list[0].cost)
		}
	}
	for i := range min(n, x.tune.settle) {
		c := &list[i]
		if i > 0 && c.cost > low+low/4 {
			break
		}
		t := *next
		t.mb = c.mb
		x.inter(mx, my, &t.mb, t.pred[:], 16, t.chroma.pred[:], 16)
		x.finish(mx, t, c.bits, (*best).score)
		if t.score < (*best).score {
			*best, *next = *next, *best
		}
	}
	return low
}

// Costs of the ways to divide a macroblock.
var partCosts = [4]int{
	cost1(110) + cost1(111) + cost0(150),
	cost1(110) + cost1(111) + cost1(150),
	cost1(110) + cost0(111),
	cost0(110),
}

// partArea returns the place of a part of a macroblock.
func partArea(b area, part, i int) area {
	k := int(splitFirst[part][i])
	b.x += k & 3 * 4
	b.y += k >> 2 * 4
	b.w, b.h = [4]int{16, 8, 8, 4}[part], [4]int{8, 16, 8, 4}[part]
	return b
}

// divide tries vectors for parts of a macroblock.
func (x *encWorker) divide(b area, r *surface, ref uint8, above, left *macroblock, pred, start mv, bits int, add func(candidate)) {
	var quarter [4]mv
	try := func(part int, starts func(i int) []mv) {
		c := candidate{mb: macroblock{y: predDC, ref: ref, split: true, part: uint8(part)}, bits: bits + partCosts[part]}
		for i, k := range splitFirst[part] {
			l, a := partNeighbors(&c.mb, above, left, int(k))
			p := &partProbs[partContext(l, a)]
			at := partArea(b, part, i)
			best, low, cheap := mv{}, int32(math.MaxInt32), 0
			for j, v := range [3]mv{l, a, {}} {
				if x.limitMV(at, v) != v {
					continue
				}
				b := cost0(p[0])
				if j > 0 {
					b = cost1(p[0]) + cost0(p[1])
				}
				if j > 1 {
					b = cost1(p[0]) + cost1(p[1]) + cost0(p[2])
				}
				if s := x.compare(r, at, v) + x.worth(b); s < low {
					best, low, cheap = v, s, b
				}
			}
			b := cost1(p[0]) + cost1(p[1]) + cost1(p[2])
			from := starts(i)
			var v mv
			var s int32
			if part == 3 {
				v, s = x.refine(r, at, from[0], pred, 1, 1)
			} else {
				v, s = x.search(r, at, pred, from, 2)
			}
			if s += x.worth(b); s < low {
				best, low, cheap = v, s, b+x.price.of(v, pred)
			}
			c.cost += low
			c.bits += cheap
			for j, q := range splits[part] {
				if int(q) == i {
					c.mb.mvs[j] = best
				}
			}
		}
		c.mb.mv = c.mb.mvs[15]
		c.cost += x.worth(bits + partCosts[part])
		if part == 2 {
			quarter = [4]mv{c.mb.mvs[0], c.mb.mvs[2], c.mb.mvs[8], c.mb.mvs[10]}
		}
		add(c)
	}
	from := &x.from
	try(2, func(int) []mv { from[0] = start; return from[:1] })
	try(0, func(i int) []mv { *from = [3]mv{start, quarter[2*i], quarter[2*i+1]}; return from[:] })
	try(1, func(i int) []mv { *from = [3]mv{start, quarter[i], quarter[i+2]}; return from[:] })
	if x.tune.split > 1 {
		try(3, func(i int) []mv { from[0] = quarter[i>>3*2+i>>1&1]; return from[:1] })
	}
}

// partNeighbors returns the vectors to the left of a block and above it.
func partNeighbors(mb, above, left *macroblock, k int) (l, a mv) {
	if k&3 > 0 {
		l = mb.mvs[k-1]
	} else {
		l = left.vector(k + 3)
	}
	if k > 3 {
		a = mb.mvs[k-4]
	} else {
		a = above.vector(k + 12)
	}
	return l, a
}

// Costs of the intra modes in key frames.
var keyCosts16 = [4]int{
	predDC: cost0(156) + cost0(163),
	predVE: cost0(156) + cost1(163),
	predHE: cost1(156) + cost0(128),
	predTM: cost1(156) + cost1(128),
}

func (x *encWorker) lumaCost(m uint8) int {
	f := x.e.pic
	if f.h.key {
		if m == predB {
			return cost0(145)
		}
		return cost1(145) + keyCosts16[m]
	}
	p := &f.h.probs.y
	c := cost0(f.h.interProb)
	switch m {
	case predDC:
		return c + cost0(p[0])
	case predVE:
		return c + cost1(p[0]) + cost0(p[1]) + cost0(p[2])
	case predHE:
		return c + cost1(p[0]) + cost0(p[1]) + cost1(p[2])
	case predTM:
		return c + cost1(p[0]) + cost1(p[1]) + cost0(p[3])
	}
	return c + cost1(p[0]) + cost1(p[1]) + cost1(p[3])
}

// intraChroma finds the best mode for chroma and codes it.
func (x *encWorker) intraChroma(mx, my int) {
	if x.uv != 255 {
		return
	}
	p := x.e.pic.h.probs.uv
	if x.e.pic.h.key {
		p = [3]uint8{142, 114, 183}
	}
	predict := func(m uint8) {
		for c := range 2 {
			top := *(*[8]uint8)(x.alt[1+8*c:])
			predictChroma(&x.alt, origin+8*c, m, &top, &x.left[c], mx > 0, my > 0)
		}
	}
	low := int32(math.MaxInt32)
	last := uint8(0)
	for _, m := range [4]uint8{predDC, predVE, predHE, predTM} {
		bits := 0
		putChroma(m, func(b bool, i int) bool { bits += costOf(b, p[i]); return b })
		predict(m)
		last = m
		if s := x.k.SATD(x.srcC[:], 16, x.alt[origin:], bps, 16, 8) + x.worth(bits); s < low {
			low, x.uv, x.uvBits = s, m, bits
		}
	}
	if last != x.uv {
		predict(x.uv)
	}
	c := &x.chroma
	for j := range 8 {
		*(*[16]uint8)(c.pred[16*j:]) = *(*[16]uint8)(x.alt[origin+j*bps:])
	}
	x.codeChroma(mx, c)
	c.plain = 0
	for j := range 2 {
		for i := range 4 {
			c.plain += energy(x.coefs[(4+j)*stripLen+4*i:], 0)
		}
	}
}

// intraModes tries predictions from the picture itself, unless they look worse
// than the ones from others.
func (x *encWorker) intraModes(mx, my int, inter int32, best, next **trial, keep func()) {
	b := &x.space
	low, mode, last := int32(math.MaxInt32), uint8(0), uint8(0)
	for _, m := range [4]uint8{predDC, predVE, predHE, predTM} {
		predictMB(b, m, mx > 0, my > 0)
		last = m
		if s := x.k.SATD(x.srcY[:], 16, b[origin:], bps, 16, 16) + x.worth(x.lumaCost(m)); s < low {
			low, mode = s, m
		}
	}
	if inter != math.MaxInt32 && low/2 > inter {
		return
	}
	x.intraChroma(mx, my)
	if inter == math.MaxInt32 || low-low/8 < inter {
		if last != mode {
			predictMB(b, mode, mx > 0, my > 0)
		}
		t := *next
		t.mb = macroblock{y: mode, uv: x.uv}
		for j := range 16 {
			*(*[16]uint8)(t.pred[16*j:]) = *(*[16]uint8)(b[origin+j*bps:])
		}
		x.finish(mx, t, x.lumaCost(mode)+x.uvBits, (*best).score)
		keep()
	}
	if x.tune.modes > 0 {
		most := int32(math.MaxInt32)
		if inter != math.MaxInt32 {
			most = inter + inter/8
		}
		x.smallBlocks(mx, *next, (*best).score, most)
		keep()
	}
}

// smallBlocks codes the macroblock with a mode for each block of 4x4 samples.
// It gives up once the sum of differences is over a limit.
func (x *encWorker) smallBlocks(mx int, t *trial, limit float32, most int32) {
	satd := int32(0)
	f := x.e.pic
	b := &x.space
	lambda := x.sc.lambda
	t.score = math.MaxFloat32
	t.mb = macroblock{y: predB, uv: x.uv}
	t.t, t.l = f.topNZ[mx], x.leftNZ
	c := &x.chroma
	*(*[4]uint8)(t.t[4:]), *(*[4]uint8)(t.l[4:]) = c.t, c.l
	bits := x.lumaCost(predB) + x.uvBits + cost0(f.h.skipProb) + c.bits
	total := c.dist + lambda*float32(bits)
	topM, leftM := f.topM[mx], x.leftM
	any := false
	for _, e := range c.ends {
		any = any || e > 0
	}
	for i := range 16 {
		if total >= limit {
			return
		}
		o := origin + i>>2*4*bps + i&3*4
		src := x.srcY[i>>2*64+i&3*4:]
		k := i>>2*stripLen + i&3*4
		costs := &interCosts4
		if f.h.key {
			costs = &modeCosts4[topM[i&3]][leftM[i>>2]]
		}
		preds := &x.preds
		for m := range uint8(nPred) {
			predict4(b, o, m)
			p := &preds[m]
			for j := range 4 {
				*(*[4]uint8)(p[4*j:]) = *(*[4]uint8)(b[o+j*bps:])
			}
		}
		var sums [nPred + 2]int32
		rankModes(src, preds, &sums)
		var rank [nPred]int32
		var order [nPred]uint8
		for m := range uint8(nPred) {
			r := sums[m] + x.worth(int(costs[m]))
			n := int(m)
			for ; n > 0 && rank[n-1] > r; n-- {
				rank[n], order[n] = rank[n-1], order[n-1]
			}
			rank[n], order[n] = r, m
		}
		if satd += rank[0]; satd > most {
			return
		}
		ctx := int(t.t[i&3] + t.l[i>>2])
		low := float32(math.MaxFloat32)
		var lev [2][52]int16
		keep, end := 0, 0
		for _, m := range order[:x.tune.modes] {
			var co [52]int16
			forwardDCT(src, 16, preds[m][:], 4, co[:])
			e, bits, gain := x.quantize(co[:], lev[1-keep][:], &x.sc.y1, planeY, ctx, 0)
			if s := energy(co[:], 0) + gain + lambda*float32(bits+int(costs[m])); s < low {
				low, end = s, e
				keep = 1 - keep
				t.mb.modes[i] = m
			}
		}
		total += low
		m := t.mb.modes[i]
		for j := range 4 {
			*(*[4]uint8)(b[o+j*bps:]) = *(*[4]uint8)(preds[m][4*j:])
			*(*[4]int16)(t.lev[k+16*j:]) = *(*[4]int16)(lev[keep][16*j:])
		}
		if end > 0 {
			var co [52]int16
			for n, at := range scan[:end] {
				co[at] = int16(int32(lev[keep][at]) * x.sc.y1.step[min(n, 1)])
			}
			inverseDCT(b[:], o, bps, co[:])
			any = true
		}
		t.ends[i] = uint8(end)
		nz := b2u(end > 0)
		t.t[i&3], t.l[i>>2] = nz, nz
		topM[i&3], leftM[i>>2] = m, m
	}
	t.any, t.done = any, true
	t.chroma = *c
	for j := range 16 {
		*(*[16]uint8)(t.pred[16*j:]) = *(*[16]uint8)(b[origin+j*bps:])
	}
	t.score = total
}
