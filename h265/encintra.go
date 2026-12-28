package h265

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

// modeBits is the price of a luma mode.
func (x *encWorker) modeBits(cand *[3]int, mode int) float32 {
	flag := &x.p.bin[ctxPrevIntra]
	switch mode {
	case cand[0]:
		return flag[1] + 1
	case cand[1], cand[2]:
		return flag[1] + 2
	}
	return flag[0] + 5
}

// openEdges collects the samples around a luma block.
func (x *encWorker) openEdges(px, py, lg int) {
	n := 1 << lg
	x.recon.gather(&x.worker, px, py, n, 0)
	if lg > 2 {
		x.recon.edges.smooth(n, x.sps.strongSmoothing, 8)
	}
}

// guessMode compares the source with the prediction from one mode, in sums of
// differences. openEdges comes first.
func (x *encWorker) guessMode(px, py, lg, mode int) int32 {
	e := &x.recon.edges
	top, left := &e.top, &e.left
	if smoothed(mode, lg) {
		top, left = &e.top2, &e.left2
	}
	n := 1 << lg
	p := x.view[0][:]
	x.recon.render(p, 64, top, left, lg, mode, 8, n < 32, false)
	src, ss := x.source(area{px, py, n, n})
	return x.k.satd(src, ss, p, 64, n, n)
}

// guessIntra tells about how well intra prediction does.
func (x *encWorker) guessIntra(b area, lg int) int32 {
	x.openEdges(b.x, b.y, lg)
	best := int32(1 << 30)
	for _, m := range [6]int{modePlanar, modeDC, modeHor, modeVer, 18, 2} {
		best = min(best, x.guessMode(b.x, b.y, lg, m))
	}
	return best + x.price(5)
}

// rankModes sorts the luma modes of a block by an estimate of their cost, the
// best first.
func (x *encWorker) rankModes(px, py, lg int, cand *[3]int) []guess {
	x.openEdges(px, py, lg)
	root := 256 / float32(x.lambda)
	x.guesses = x.guesses[:0]
	var seen uint64
	try := func(mode int) float32 {
		if mode < 0 || mode > 34 || seen>>mode&1 != 0 {
			return never
		}
		seen |= 1 << mode
		j := float32(float32(x.guessMode(px, py, lg, mode))*root) + x.modeBits(cand, mode)
		x.guesses = append(x.guesses, guess{j, uint8(mode)})
		return j
	}
	try(modePlanar)
	try(modeDC)
	from := len(x.guesses)
	step := x.tune.step
	for m := 2; m <= 34; m += step {
		try(m)
	}
	const around = 2
	lead(x.guesses[from:], around)
	var best [around]guess
	for _, g := range best[:copy(best[:], x.guesses[from:])] {
		for d := step / 2; d > 0; d /= 2 {
			m := int(g.mode)
			a, b := try(m-d), try(m+d)
			if a < g.score && a <= b {
				g = guess{a, uint8(m - d)}
			} else if b < g.score {
				g = guess{b, uint8(m + d)}
			}
		}
	}
	for _, m := range cand {
		try(m)
	}
	lead(x.guesses, x.tune.modes)
	return x.guesses
}

// tolerance is how much worse than the best guess a mode may look to be tried.
const tolerance = 1.2

// codeLuma finds the best mode and the levels of a luma block. The prediction
// is left in x.view[1].
func (x *encWorker) codeLuma(px, py, lg int, flag *[2]float32) (mode uint8, t txBlock, best float32) {
	cand := x.likely(px, py)
	list := x.rankModes(px, py, lg, &cand)
	n := 1 << lg
	src, ss := x.source(area{px, py, n, n})
	best = never
	for i, g := range list[:min(x.tune.modes, len(list))] {
		if i > 0 && g.score > list[0].score*tolerance {
			break
		}
		m := int(g.mode)
		x.guessMode(px, py, lg, m)
		var k txBlock
		mark := len(x.levels)
		_, j := x.codeBlock(&k, src, ss, x.view[0][:], 64, lg, 0, x.scanOf(true, lg, 0, m), lg == 2, flag)
		if j += x.modeBits(&cand, m); j < best {
			mode, t, best = g.mode, k, j
		} else {
			x.levels = x.levels[:mark]
		}
	}
	return mode, t, best
}

// intraUnit finds the best intra prediction of a unit. If it costs less than
// the limit, it becomes the best of the node, and its cost is returned.
func (x *encWorker) intraUnit(n *node, b area, lg int, bits, limit float32) float32 {
	x.worker.intra = true
	defer func() { x.worker.intra = false }()
	u := unit{lg: uint8(lg), qp: int8(x.qp), intra: true}
	split := [2]float32{}
	if x.sps.maxDepth[1] > 0 {
		split = x.p.bin[ctxSplitTx+5-lg]
	}
	whole := bits + split[0]
	if lg == 3 {
		whole += x.p.bin[ctxPart][1]
	}
	mode, t, best := x.codeLuma(b.x, b.y, lg, &x.p.bin[ctxCbfLuma+1])
	best += whole
	u.luma = [4]uint8{mode, mode, mode, mode}
	u.tx[0][0] = t
	if best >= limit {
		return never
	}
	if lg == 3 && t.n > 0 {
		// Four blocks with a mode each. They depend on one another.
		v := unit{lg: uint8(lg), qp: int8(x.qp), intra: true, part: partNxN, split: true}
		j := bits + x.p.bin[ctxPart][0]
		x.lumaQP = x.qp
		for i := range 4 {
			px, py := b.x+i&1*4, b.y+i>>1*4
			mode, t, c := x.codeLuma(px, py, 2, &x.p.bin[ctxCbfLuma])
			v.luma[i], v.tx[0][i] = mode, t
			if j += c; j >= best {
				break
			}
			x.mode[py>>2*x.w4+px>>2] = mode
			x.recon.predict(&x.worker, px, py, 2, 0, int(mode))
			x.addBlock(&t, px, py, 2, 0, x.scanOf(true, 2, 0, int(mode)))
		}
		if j < best {
			best, u = j, v
		}
	}
	best += x.codeColor(b, lg, &u)
	if best >= limit {
		return never
	}
	n.unit = u
	return best
}

// codeColor finds the mode and the levels of the chroma blocks.
func (x *encWorker) codeColor(b area, lg int, u *unit) float32 {
	clg := lg - 1
	size := 1 << clg
	flag := &x.p.bin[ctxChroma]
	root := 256 / float32(x.lambda)
	r := x.recon
	px, py := b.x/2, b.y/2
	predict := func(code uint8) {
		m := chromaOf(code, u.luma[0])
		for c := 1; c < 3; c++ {
			r.predict(&x.worker, px, py, clg, c, m)
		}
	}
	at := py*r.stride[1] + px
	var list [5]guess
	for i := range list {
		code := uint8(derivedMode - i)
		j := flag[1] + 2
		if code == derivedMode {
			j = flag[0]
		}
		predict(code)
		for c := 1; c < 3; c++ {
			src, ss := x.plane(c, b.x, b.y)
			j += float32(float32(x.k.satd(src, ss, r.p[c][at:], r.stride[1], size, size)) * root)
		}
		list[i] = guess{j, code}
	}
	tries := (x.tune.modes + 1) / 2
	lead(list[:], tries)
	best := never
	for i, g := range list[:tries] {
		if i > 0 && g.score > list[0].score*tolerance {
			break
		}
		j := flag[1] + 2
		if g.mode == derivedMode {
			j = flag[0]
		}
		m := chromaOf(g.mode, u.luma[0])
		predict(g.mode)
		var t [3]txBlock
		mark := len(x.levels)
		for c := 1; c < 3; c++ {
			src, ss := x.plane(c, b.x, b.y)
			_, k := x.codeBlock(&t[c], src, ss, r.p[c][at:], r.stride[1], clg, c, x.scanOf(true, clg, c, m), false, &x.p.bin[ctxCbfChroma])
			j += k
		}
		if j < best {
			best = j
			u.chroma, u.tx[1][0], u.tx[2][0] = g.mode, t[1], t[2]
		} else {
			x.levels = x.levels[:mark]
		}
	}
	return best
}

// rebuildIntra predicts a unit and adds its residual.
func (x *encWorker) rebuildIntra(b area, lg int, u *unit) {
	r := x.recon
	parts, tlg := 1, lg
	if u.split {
		parts, tlg = 4, lg-1
	}
	n := 1 << tlg
	for i := range parts {
		px, py, m := b.x+i&1*n, b.y+i>>1*n, int(u.luma[i])
		r.predict(&x.worker, px, py, tlg, 0, m)
		x.addBlock(&u.tx[0][i], px, py, tlg, 0, x.scanOf(true, tlg, 0, m))
		fill(x.mode, x.w4, px>>2, py>>2, n>>2, n>>2, u.luma[i])
	}
	m := chromaOf(u.chroma, u.luma[0])
	clg := lg - 1
	for c := 1; c < 3; c++ {
		r.predict(&x.worker, b.x/2, b.y/2, clg, c, m)
		x.addBlock(&u.tx[c][0], b.x/2, b.y/2, clg, c, x.scanOf(true, clg, c, m))
	}
}
