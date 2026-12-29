package av1

import "math"

// guess is a way to predict from around a block, with an estimate of its cost.
type guess struct {
	score float32
	mode  uint8
	angle int8
}

// lead moves the k best guesses to the front in order.
func lead(g []guess, k int) {
	for i := range min(k, len(g)) {
		best := i
		for j := i + 1; j < len(g); j++ {
			if g[j].score < g[best].score {
				best = j
			}
		}
		g[i], g[best] = g[best], g[i]
	}
}

// tolerance is how much worse than the best guess a mode may look to be tried.
const tolerance = 1.15

var (
	allModes   = []uint8{dcPred, vertPred, horPred, diagDownLeftPred, diagDownRightPred, vertRightPred, horDownPred, horUpPred, vertLeftPred, smoothPred, smoothVPred, smoothHPred, paethPred}
	plainModes = []uint8{dcPred, vertPred, horPred, smoothPred, paethPred}
)

// predictAt fills dst with the prediction of a transform of a block. Its place
// is given in units of four samples of the plane, from the corner of the block.
func (x *encWorker) predictAt(k *block, dst []uint8, st, p, tx int, mode uint8, angle int8, u, v int) {
	dim := &blockDimensions[k.bs]
	s := min(p, 1)
	bx, by := int(k.bx)>>s, int(k.by)>>s
	w4, h4 := min(int(dim[0]), x.d.bw-int(k.bx)), min(int(dim[1]), x.d.bh-int(k.by))
	tr, bl, smooth := uint8(hasTR444), uint8(hasBL444), k.smoothY
	if p > 0 {
		w4, h4 = (w4+1)>>1, (h4+1)>>1
		tr, bl, smooth = hasTR420, hasBL420, k.smoothC
	}
	td := &txDims[tx]
	tw, th := int(td.w), int(td.h)
	x.b.predict(dst, st, p, int(mode), int(angle), bx+u, by+v, tw, th,
		v == 0 && k.edges&tr != 0 || u+tw < w4, u == 0 && (k.edges&bl != 0 || v+th < h4), smooth)
}

// modeBits returns the prices of the modes of luma for the trial block.
func (x *encWorker) modeBits() *[nIntraPredModes]float32 {
	ax, ly := x.bx-x.x0, x.by&31
	if x.d.h.intra {
		return &x.costs.keyModes[intraModeContext[x.above.mode[ax]]][intraModeContext[x.left.mode[ly]]]
	}
	return &x.costs.modes[sizeGroup[x.trial.bs]]
}

// guessIntra tells about how well prediction from around the trial block does,
// in sums of differences.
func (x *encWorker) guessIntra() int32 {
	k := &x.trial
	k.inter = false
	x.noteSmooth(k)
	dim := &blockDimensions[k.bs]
	src, ss := x.source(0, 4*x.bx, 4*x.by)
	bits := x.modeBits()
	best := int32(math.MaxInt32)
	for _, m := range [4]uint8{dcPred, vertPred, horPred, smoothPred} {
		x.predictAt(&k.block, x.view[3][:], 64, 0, int(k.tx), m, 0, 0, 0)
		best = min(best, x.k.SATD(src, ss, x.view[3][:], 64, 4*int(dim[0]), 4*int(dim[1]))+x.price(bits[m]))
	}
	return best
}

func (x *encWorker) noteSmooth(k *choice) {
	a, l := x.above, x.left
	ax, ly := x.bx-x.x0, x.by&31
	k.smoothY = a.intra[ax] != 0 && isSmooth(a.mode[ax]) || l.intra[ly] != 0 && isSmooth(l.mode[ly])
	k.smoothC = isSmooth(a.uvMode[ax>>1]) || isSmooth(l.uvMode[ly>>1])
}

// intraPlane codes a plane of the trial block with one mode and size of
// transform, and appends the levels.
func (x *encWorker) intraPlane(p, tx int, mode uint8, angle, alpha int8, limit float32) (cost float32, any bool) {
	k := &x.trial
	t := &x.tile
	dim := &blockDimensions[k.bs]
	bw4, bh4 := int(dim[0]), int(dim[1])
	ax, ly := t.bx-t.x0, t.by&31
	w4, h4 := min(bw4, x.d.bw-t.bx), min(bh4, x.d.bh-t.by)
	var a levelsAround
	typ := -1
	if p == 0 {
		copy(a.above[:bw4], t.above.lcoef[ax:])
		copy(a.left[:bh4], t.left.lcoef[ly:])
	} else {
		w4, h4 = (w4+1)>>1, (h4+1)>>1
		copy(a.above[:(bw4+1)>>1], t.above.ccoef[p-1][ax>>1:])
		copy(a.left[:(bh4+1)>>1], t.left.ccoef[p-1][ly>>1:])
		if typ = dctDct; txDims[tx].max < tx32x32 {
			typ = int(txtpFromUvmode[mode])
		}
	}
	from := mode
	if p > 0 && from == cflPred {
		from = dcPred
	}
	td := &txDims[tx]
	tw, th := int(td.w), int(td.h)
	rebuild := w4 > tw || h4 > th
	s := min(p, 1)
	for v := 0; v < h4; v += th {
		for u := 0; u < w4; u += tw {
			dst, st := x.sample(p, x.bx>>s+u, x.by>>s+v)
			x.predictAt(&k.block, dst, st, p, tx, from, angle, u, v)
			if alpha != 0 {
				x.b.k.addAC(dst, st, x.b.ac[:], 4*tw, 4*th, int32(alpha), 255)
			}
			at := len(x.levels)
			j, n := x.codeTx(k, tx, p, u, v, a.above[u:], a.left[v:], typ)
			if cost += j; cost >= limit {
				return never, any
			}
			any = any || n > 0
			a.set(tx, u, v, w4, h4, x.lastContext(n))
			if n > 0 && rebuild {
				x.addLevels(dst, st, tx, p, x.levels[at:])
			}
		}
	}
	return cost, any
}

// addLevels adds what the levels of a transform stand for.
func (x *encWorker) addLevels(dst []uint8, st, tx, p int, levels []int16) {
	o := &x.out
	o.coef = unquantize(o.coef[:0], levels[2:2+levels[0]], tx, &x.dq[x.trial.seg&7][p])
	if len(o.coef) > 0 {
		addTransform(&x.b.k, dst, st, o.coef, tx, int(levels[1]), 8, &x.b.tx)
	}
}

// intraUnit finds the best way to code the trial block with a prediction from
// around it. base is the price of saying so. It returns the cost and leaves the
// block in out if that is below the limit.
func (x *encWorker) intraUnit(out *choice, base float32, r rates, limit float32) float32 {
	k := &x.trial
	c := &x.costs
	k.inter, k.join, k.motion, k.skipMode = false, joinNone, motionSimple, false
	x.noteSmooth(k)
	start := len(x.levels)
	limit -= base + min(r.none, r.some)
	dim := &blockDimensions[k.bs]
	bw4, bh4 := int(dim[0]), int(dim[1])
	ax, ly := x.bx-x.x0, x.by&31
	big := int(maxTxfmSizeForBs[k.bs][0])
	td := &txDims[big]
	src, ss := x.source(0, 4*x.bx, 4*x.by)

	// Rank the modes by a cheap transform, then price the best ones.
	modes := x.modeBits()
	angled := dim[2]+dim[3] >= 2
	filters := max(bw4, bh4) <= 8
	price := func(mode uint8, angle int8) float32 {
		if mode == filterPred {
			return modes[dcPred] + c.recur[k.bs][1] + c.recurSet[angle]
		}
		j := modes[mode]
		if angled && mode >= vertPred && mode <= vertLeftPred {
			j += c.angle[mode-vertPred][angle+3]
		}
		if mode == dcPred && filters {
			j += c.recur[k.bs][0]
		}
		return j
	}
	rank := func(mode uint8, angle int8) float32 {
		x.predictAt(&k.block, x.view[3][:], 64, 0, big, mode, angle, 0, 0)
		s := float32(x.k.SATD(src, ss, x.view[3][:], 64, 4*bw4, 4*bh4)) + float32(price(mode, angle)*x.sc.lambda)
		x.guesses = append(x.guesses, guess{s, mode, angle})
		return s
	}
	x.guesses = x.guesses[:0]
	list := plainModes
	if x.d.h.intra || x.tune.angles {
		list = allModes
	}
	for _, m := range list {
		rank(m, 0)
	}
	lead(x.guesses, 3)
	if angled && x.tune.angles {
		// Look around the best direction.
		for _, g := range x.guesses[:3] {
			if g.mode < vertPred || g.mode > vertLeftPred {
				continue
			}
			lo, hi := rank(g.mode, -2), rank(g.mode, 2)
			switch {
			case lo < g.score && lo <= hi:
				rank(g.mode, -3)
				rank(g.mode, -1)
			case hi < g.score:
				rank(g.mode, 3)
				rank(g.mode, 1)
			default:
				rank(g.mode, -1)
				rank(g.mode, 1)
			}
			break
		}
	}
	if filters && x.tune.recursive {
		for f := range int8(5) {
			rank(filterPred, f)
		}
	}
	lead(x.guesses, x.tune.modes)

	sizes := &c.txSize[max(td.max, 1)-1][b2i(x.left.txIntra[ly] >= int8(td.lh))+b2i(x.above.txIntra[ax] >= int8(td.lw))]
	sizeBits := func(depth int) float32 {
		if td.max == tx4x4 {
			return 0
		}
		return sizes[depth]
	}
	best, any := limit, false
	found := false
	try := func(mode uint8, angle int8, tx, depth int) bool {
		from := len(x.levels)
		j := price(mode, angle) + sizeBits(depth)
		m, a := k.yMode, k.yAngle
		k.yMode, k.yAngle = mode, angle
		l, some := x.intraPlane(0, tx, mode, angle, 0, best-j)
		if j += l; j >= best {
			x.levels = x.levels[:from]
			k.yMode, k.yAngle = m, a
			return false
		}
		best, any, found = j, some, true
		k.tx = uint8(tx)
		x.pack(start, from)
		return true
	}
	lowest := x.guesses[0].score
	for i := range min(x.tune.modes, len(x.guesses)) {
		if g := x.guesses[i]; i == 0 || g.score < float32(lowest*tolerance) {
			try(g.mode, g.angle, big, 0)
		}
	}
	if !found {
		// Small transforms can still do better.
		k.yMode, k.yAngle = x.guesses[0].mode, x.guesses[0].angle
	}
	if (any || !found) && td.max > tx4x4 {
		tx := big
		for depth := 1; depth <= min(int(td.max), 2, x.tune.splits); depth++ {
			if tx = int(txDims[tx].sub); !try(k.yMode, k.yAngle, tx, depth) {
				break
			}
		}
	}
	if !found {
		x.levels = x.levels[:start]
		return never
	}
	total := best
	if k.chroma {
		j, some := x.intraChroma(start, limit-total)
		if j == never {
			x.levels = x.levels[:start]
			return never
		}
		total += j
		any = any || some
	}
	k.skip = !any
	k.at = int32(start)
	if total += base; any {
		total += r.some
	} else {
		total += r.none
	}
	if total >= limit+base+min(r.none, r.some) {
		x.levels = x.levels[:start]
		return never
	}
	*out = *k
	return total
}

// signs maps the signs of the two scales for chroma from luma to a symbol.
func (x *encWorker) cflBits(v [2]int8) float32 {
	c := &x.costs
	a, b := signOf(v[0]), signOf(v[1])
	j := c.cflSign[a*3+b-1]
	if a != 0 {
		j += c.cflAlpha[b2i(a == 2)*3+b][abs(int(v[0]))-1]
	}
	if b != 0 {
		j += c.cflAlpha[b2i(b == 2)*3+a][abs(int(v[1]))-1]
	}
	return j
}

// intraChroma chooses how to code the chroma of the trial block, whose luma is
// chosen and has its levels at start, and appends the levels.
func (x *encWorker) intraChroma(start int, limit float32) (float32, bool) {
	k := &x.trial
	dim := &blockDimensions[k.bs]
	bw4, bh4 := int(dim[0]), int(dim[1])
	w4, h4 := min(bw4, x.d.bw-x.bx), min(bh4, x.d.bh-x.by)
	cw4, ch4 := (w4+1)>>1, (h4+1)>>1
	tx := int(k.uvtx)
	td := &txDims[tx]
	cfl := max(bw4, bh4) <= 8
	mode := k.yMode
	if mode == filterPred {
		mode = dcPred
	}
	bits := &x.costs.uv[b2i(cfl)][mode]
	angled := dim[2]+dim[3] >= 2
	price := func(mode uint8, angle int8) float32 {
		j := bits[mode]
		if angled && mode >= vertPred && mode <= vertLeftPred {
			j += x.costs.angle[mode-vertPred][angle+3]
		}
		return j
	}
	x.guesses = x.guesses[:0]
	rank := func(mode uint8, angle int8) {
		s := float32(price(mode, angle) * x.sc.lambda)
		for p := 1; p < 3; p++ {
			src, ss := x.source(p, 8*(x.bx>>1), 8*(x.by>>1))
			x.predictAt(&k.block, x.view[3][:], 64, p, tx, mode, angle, 0, 0)
			s += float32(x.k.SATD(src, ss, x.view[3][:], 64, 4*int(td.w), 4*int(td.h)))
		}
		x.guesses = append(x.guesses, guess{s, mode, angle})
	}
	rank(mode, max(min(k.yAngle, 3), -3)*int8(b2i(k.yMode != filterPred)))
	if x.tune.modes > 1 || !cfl {
		for _, m := range plainModes {
			if m != mode {
				rank(m, 0)
			}
		}
	} else if mode != dcPred {
		rank(dcPred, 0)
	}
	lead(x.guesses, x.tune.modes)
	mark := len(x.levels)
	best, any := limit, false
	found := false
	try := func(mode uint8, angle int8, scale [2]int8, bits float32) {
		from := len(x.levels)
		j := bits
		some := false
		for p := 1; p < 3; p++ {
			l, s := x.intraPlane(p, tx, mode, angle, scale[p-1], best-j)
			if j += l; j >= best {
				x.levels = x.levels[:from]
				return
			}
			some = some || s
		}
		best, any, found = j, some, true
		k.uvMode, k.uvAngle, k.cfl = mode, angle, scale
		x.pack(mark, from)
	}
	for i := range min((x.tune.modes+1)/2, len(x.guesses)) {
		if g := x.guesses[i]; i == 0 || g.score < float32(x.guesses[0].score*tolerance) {
			try(g.mode, g.angle, [2]int8{}, price(g.mode, g.angle))
		}
	}
	if cfl {
		// Rebuild luma, which chroma may be made from.
		levels := x.levels[start:]
		ld := &txDims[k.tx]
		for v := 0; v < h4; v += int(ld.h) {
			for u := 0; u < w4; u += int(ld.w) {
				dst, st := x.sample(0, x.bx+u, x.by+v)
				x.predictAt(&k.block, dst, st, 0, int(k.tx), k.yMode, k.yAngle, u, v)
				x.addLevels(dst, st, int(k.tx), 0, levels)
				levels = levels[2+levels[0]:]
			}
		}
		cbw, cbh := (bw4+1)>>1*4, (bh4+1)>>1*4
		tw, th := int(ld.w), int(ld.h)
		right := (cw4<<1 + tw - 1) &^ (tw - 1) >> 1 * 4
		bottom := (ch4<<1 + th - 1) &^ (th - 1) >> 1 * 4
		x.b.lumaAC(x.bx>>1, x.by>>1, cbw, cbh, min(right, cbw), min(bottom, cbh))
		var scale [2]int8
		for p := 1; p < 3; p++ {
			x.predictAt(&k.block, x.view[3][:], 64, p, tx, dcPred, 0, 0, 0)
			src, ss := x.source(p, 8*(x.bx>>1), 8*(x.by>>1))
			scale[p-1] = fitCFL(src, x.view[3][0], ss, x.b.ac[:], cbw, cbh)
		}
		if scale != [2]int8{} {
			try(cflPred, 0, scale, bits[cflPred]+x.cflBits(scale))
		}
	}
	if !found {
		return never, false
	}
	return best, any
}

// fitCFL returns the scale of the luma detail that comes closest to the
// source, given a flat prediction.
func fitCFL(src []uint8, dc uint8, st int, ac []int16, w, h int) int8 {
	var xy, xx int64
	for y := range h {
		row := src[y*st:][:w]
		for x, a := range ac[y*w:][:w] {
			xy += int64(a) * int64(int32(row[x])-int32(dc))
			xx += int64(a) * int64(a)
		}
	}
	if xx == 0 {
		return 0
	}
	v := float64(xy) * 64 / float64(xx)
	return int8(min(max(math.Round(v), -16), 16))
}
