package vp9

// guess is an intra mode with an estimate of its cost.
type guess struct {
	score float32
	mode  uint8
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
const tolerance = 1.2

// putSource copies the source of a plane into the picture where a block is, so
// that transforms have something to look at before the ones around them are
// there.
func (x *encWorker) putSource(k *block, c int) {
	s := min(c, 1)
	src, ss := x.source(c, 8*int(k.x), 8*int(k.y))
	stride := x.p.stride[c]
	dst := x.p.p8[c][8*int(k.y)>>s*stride+8*int(k.x)>>s:]
	for v := range 8 * int(unitsHigh[k.size]) >> s {
		copy(dst[v*stride:][:8*int(unitsWide[k.size])>>s], src[v*ss:])
	}
}

// guessMode compares the source of a plane with the prediction from one mode,
// in sums of differences. putSource comes first.
func (x *encWorker) guessMode(k *block, c int, mode uint8, tx int, limit int32) (sum int32) {
	s := min(c, 1)
	w, h := x.job.visible(k, s, s)
	wide := int(unitsWide[k.size]) * 2 >> s
	n := 1 << tx
	px, py := 8*int(k.x)>>s, 8*int(k.y)>>s
	for v := 0; v < h; v += n {
		for u := 0; u < w; u += n {
			x.b.predictIntra(x.view[3][:], 64, c, px+4*u, py+4*v, mode, tx, u > 0 || int(k.x) > x.x0, u+n < wide)
			src, ss := x.source(c, 8*int(k.x)+4*u<<s, 8*int(k.y)+4*v<<s)
			if sum += x.k.SATD(src, ss, x.view[3][:], 64, 4*n, 4*n); sum > limit {
				return sum
			}
		}
	}
	return sum
}

// guessIntra tells about how well prediction from around the current block
// does.
func (x *encWorker) guessIntra(b area) int32 {
	k := &x.trial.block
	tx := int(sizeGroup[k.size])
	x.putSource(k, 0)
	best := int32(1 << 30)
	for _, m := range [4]uint8{dcPred, vPred, hPred, tmPred} {
		best = min(best, x.guessMode(k, 0, m, tx, best))
	}
	return best + x.price(4)
}

// intraLuma codes the luma of a block with one mode and size of transform,
// and returns the cost. The prediction and the residual go into the picture.
func (x *encWorker) intraLuma(k *block, c int, mode uint8, tx int, limit float32) (cost float32, any bool) {
	s := min(c, 1)
	var above, left [16]uint8
	wide := int(unitsWide[k.size]) * 2 >> s
	copy(above[:wide], x.around.above[c][2*int(k.x)>>s:]) // no more: others write there
	copy(left[:], x.around.left[c][2*int(k.y)&15>>s:])
	w, h := x.job.visible(k, s, s)
	n := 1 << tx
	px, py := 8*int(k.x)>>s, 8*int(k.y)>>s
	stride := x.p.stride[c]
	kind := dctDct
	if c == 0 && tx < tx32 {
		kind = int(modeTransform[mode])
	}
	tokens, order := &x.costs.tokens[tx][s][0], unitOrders[tx][kind]
	steps := &x.job.quants[k.seg&7][s]
	for v := 0; v < h; v += n {
		for u := 0; u < w; u += n {
			dst := x.p.p8[c][(py+4*v)*stride+px+4*u:]
			x.b.predictIntra(dst, stride, c, px+4*u, py+4*v, mode, tx, u > 0 || int(k.x) > x.x0, u+n < wide)
			src, ss := x.source(c, 8*int(k.x)+4*u<<s, 8*int(k.y)+4*v<<s)
			ctx := someSet(above[u:], tx) + someSet(left[v:], tx)
			at := len(x.levels)
			j, end := x.codeBlock(src, ss, dst, stride, tx, kind, s, ctx, tokens, order)
			nz := uint8(b2i(end > 0))
			any = any || end > 0
			setNZ(above[u:], tx, w-u, nz)
			setNZ(left[v:], tx, h-v, nz)
			if cost += j; cost >= limit {
				return never, any
			}
			if end > 0 && (w > n || h > n) {
				x.tokens = x.tokens[:0]
				x.token(x.levels[at+1:], tx, order, steps)
				x.b.addTransform(c, px+4*u, py+4*v, tx, kind, x.tokens)
			}
		}
	}
	return cost, any
}

// modeCosts returns the prices of the modes of luma for the current block.
func (x *encWorker) modeCosts(above, left uint8) *[10]float32 {
	if x.job.h.intra() {
		return &keyModeCosts[above][left]
	}
	return &x.costs.modes[sizeGroup[x.trial.size]]
}

func (x *encWorker) chromaCosts(mode uint8) *[10]float32 {
	if x.job.h.intra() {
		return &keyChromaCosts[mode]
	}
	return &x.costs.chroma[mode]
}

// intraUnit finds the best way to code the current block with prediction from
// around it.
func (x *encWorker) intraUnit(out *choice, bits float32, skip *[2]float32, limit float32) float32 {
	k := &x.trial
	most := int(min(sizeGroup[k.size], uint8(min(x.job.tx, tx32))))
	costs := x.modeCosts(modeOf(x.above, 2), modeOf(x.left, 1))
	x.putSource(&k.block, 0)
	var list [10]guess
	bound := int32(1 << 30)
	for m := range list {
		c := x.guessMode(&k.block, 0, uint8(m), most, bound)
		if x.tune.modes == 1 {
			bound = min(bound, c)
		}
		list[m] = guess{float32(c) + float32(costs[m]*x.sc.lambda), uint8(m)}
	}
	lead(list[:], x.tune.modes)
	txs := &x.costs.tx[most][x.txContext(uint8(most))]
	best := limit - bits - skip[0]
	mark := len(x.levels)
	found, any := false, false
	mode, tx := uint8(0), 0
	at := len(x.levels)
	for i, g := range list[:x.tune.modes] {
		if i > 0 && g.score > tolerance*list[0].score {
			break
		}
		last := never
		for s := range min(x.tune.sizes, most+1) {
			t := most - s
			from := len(x.levels)
			c, some := x.intraLuma(&k.block, 0, g.mode, t, best-costs[g.mode]-txs[t])
			c += costs[g.mode] + txs[t]
			if c < best {
				best, found, any = c, true, some
				mode, tx = g.mode, t
				at, mark = from, len(x.levels)
			} else {
				x.levels = x.levels[:mark]
			}
			if c > last {
				break
			}
			last = c
		}
	}
	if !found {
		return never
	}
	k.mode, k.tx = mode, uint8(tx)
	k.at = int32(at)
	return x.finishIntra(out, bits, skip, limit, best, any)
}

// finishIntra adds the chroma to a block whose luma costs so much.
func (x *encWorker) finishIntra(out *choice, bits float32, skip *[2]float32, limit, cost float32, any bool) float32 {
	k := &x.trial
	k.utx = x.job.chromaTx(&k.block)
	most := limit
	limit -= bits + skip[0] + cost
	mark := len(x.levels)
	costs := x.chromaCosts(k.mode)
	x.putSource(&k.block, 1)
	x.putSource(&k.block, 2)
	var list [10]guess
	for m := range list {
		c := x.guessMode(&k.block, 1, uint8(m), int(k.utx), 1<<30) + x.guessMode(&k.block, 2, uint8(m), int(k.utx), 1<<30)
		list[m] = guess{float32(c) + float32(costs[m]*x.sc.lambda), uint8(m)}
	}
	tries := (x.tune.modes + 1) / 2
	lead(list[:], tries)
	best, some := limit, false
	found := false
	at := mark
	for i, g := range list[:tries] {
		if i > 0 && g.score > tolerance*list[0].score {
			break
		}
		from := len(x.levels)
		c, any1 := x.intraLuma(&k.block, 1, g.mode, int(k.utx), best-costs[g.mode])
		any2 := false
		if c < best {
			var d float32
			d, any2 = x.intraLuma(&k.block, 2, g.mode, int(k.utx), best-costs[g.mode]-c)
			c += d
		}
		if c += costs[g.mode]; c < best {
			best, found, some = c, true, any1 || any2
			k.uv = g.mode
			at = from
		} else {
			x.levels = x.levels[:from]
		}
	}
	if !found {
		return never
	}
	if at > mark {
		x.levels = x.levels[:mark+copy(x.levels[mark:], x.levels[at:])]
	}
	k.skip = !any && !some
	if cost += best + bits + skip[b2i(k.skip)]; cost >= most {
		return never
	}
	*out = *k
	return cost
}

// smallUnit codes 8x8 samples as four blocks with their own modes.
func (x *encWorker) smallUnit(out *choice, y, col int, limit float32) float32 {
	k := &x.trial
	*k = choice{}
	k.ref = [2]int8{refIntra, refNone}
	k.filter = noFilter
	x.place(&k.block, y, col, block4x4)
	k.seg = x.segment(y, col, block4x4)
	x.setSegment(k.seg)
	bits := x.segmentCost(k.seg)
	skip := &x.costs.skip[x.skipContext()]
	if !x.job.h.intra() {
		bits += x.costs.inter[x.interContext()][0]
	}
	k.at = int32(len(x.levels))
	stride := x.p.stride[0]
	px, py := 8*col, 8*y
	var above, left [2]uint8
	copy(above[:2], x.around.above[0][2*col:])
	copy(left[:], x.around.left[0][2*y&15:])
	cost, any := float32(0), false
	steps := &x.job.quants[k.seg&7][0]
	for i := range 4 {
		u, v := i&1, i>>1
		up, before := modeOf(x.above, 2+u), modeOf(x.left, 2*v+1)
		if v > 0 {
			up = k.modes[u]
		}
		if u > 0 {
			before = k.modes[2*v]
		}
		costs := x.modeCosts(up, before)
		src, ss := x.source(0, px+4*u, py+4*v)
		dst := x.p.p8[0][(py+4*v)*stride+px+4*u:]
		predict := func(m uint8) {
			x.b.predictIntra(dst, stride, 0, px+4*u, py+4*v, m, tx4, u > 0 || col > x.x0, u == 0)
		}
		var list [10]guess
		for m := range list {
			predict(uint8(m))
			c := x.k.SATD(src, ss, dst, stride, 4, 4)
			list[m] = guess{float32(c) + float32(costs[m]*x.sc.lambda), uint8(m)}
		}
		lead(list[:], x.tune.modes)
		ctx := int(above[u] + left[v])
		best, end, mode := never, 0, uint8(0)
		at := len(x.levels)
		for n, g := range list[:x.tune.modes] {
			if n > 0 && g.score > tolerance*list[0].score {
				break
			}
			predict(g.mode)
			from := len(x.levels)
			kind := int(modeTransform[g.mode])
			c, e := x.codeBlock(src, ss, dst, stride, tx4, kind, 0, ctx, &x.costs.tokens[tx4][0][0], unitOrders[tx4][kind])
			if c += costs[g.mode]; c < best {
				best, end, mode = c, e, g.mode
				x.levels = x.levels[:at+copy(x.levels[at:], x.levels[from:])]
			} else {
				x.levels = x.levels[:from]
			}
		}
		if cost += best; cost+bits+skip[0] >= limit {
			return never
		}
		k.modes[i] = mode
		predict(mode)
		if end > 0 {
			any = true
			kind := int(modeTransform[mode])
			x.tokens = x.tokens[:0]
			x.token(x.levels[at+1:], tx4, unitOrders[tx4][kind], steps)
			x.b.addTransform(0, px+4*u, py+4*v, tx4, kind, x.tokens)
		}
		above[u], left[v] = uint8(b2i(end > 0)), uint8(b2i(end > 0))
	}
	k.mode = k.modes[3]
	return x.finishIntra(out, bits, skip, limit, cost, any)
}
