package h265

import (
	"math"

	"github.com/notnil/vid/internal/look"
)

// tuning is how much effort the encoder makes.
type tuning struct {
	refs          int // reference pictures for each list
	span          int // steps of the hexagon search
	half, quarter int // steps of the refinement
	merge         int // candidates for merging
	bframes       int
	ahead         int // frames that the lookahead sees

	rect     bool // units in two halves
	allRefs  bool // look at all references for small units too
	splitTx  bool // try four transforms in a unit
	skipTx   bool // try blocks without a transform
	step     int  // between the intra directions tried first
	modes    int  // intra modes coded to see what they take
	fullSkip bool // split units even if they need no residual
	once     bool // code units with motion of their own or of a neighbor, not both
	coarse   bool // no units of 8x8 samples
	settle   float32
	usual    float32 // do not divide units that cost this part of what such units do
	deeper   int     // try no units this much larger than the neighbors
	offsets  int     // sample adaptive offsets: 1 for reference pictures, 2 for all
}

// price of errors and bits by the quantization parameter.
type scales struct {
	step   [3]float32 // of the quantizer
	inv    [3]float32 // price of squared error in bits
	lambda int32      // price of a bit in sums of differences, in 1/256
}

const (
	lambdaScale  = 0.1  // price of a bit in squared quantizer steps
	chromaWeight = 1.25 // of errors in chroma against those in luma
)

var scalesAt = func() (t [52]scales) {
	for qp := range t {
		k := &t[qp]
		for c := range k.step {
			q := qp
			if c > 0 {
				q = chromaQuantizer(q, 1)
			}
			k.step[c] = float32(int(levelScale[q%6])<<(q/6)) / 64
			k.inv[c] = 1 / float32(float32(lambdaScale*k.step[c])*k.step[c])
			if c > 0 {
				k.inv[c] *= chromaWeight
			}
		}
		k.lambda = int32(math.Round(256 * math.Sqrt(1/float64(k.inv[0]))))
	}
	return t
}()

var never = float32(math.Inf(1))

// samples holds the prediction of a unit.
type samples struct {
	y block64
	c [2][32 * 32]uint8
}

// node is the working memory for the units of one size.
type node struct {
	best, next *samples
	bufs       [2]samples
	unit       unit
	vectors    [2][16]mv // that the search found, by list and reference
	used       [2]uint16 // references that turned out best
}

// use notes the references of a prediction.
func (n *node) use(p *predicted) {
	for l, r := range p.ref {
		if r >= 0 {
			n.used[l] |= 1 << r
		}
	}
}

// treeBlock chooses how to code a coding tree block and writes it.
func (x *encWorker) treeBlock(col, row int) {
	s := x.sps
	x.ctbX, x.ctbY = col<<s.ctb, row<<s.ctb
	x.left, x.up = col > 0, row > 0
	x.upLeft, x.upRight = col > 0 && row > 0, row > 0 && col+1 < s.ctbW
	x.p.update(&x.rec1.ctx)
	x.units, x.levels = x.units[:0], x.levels[:0]
	start := x.quant
	x.region(x.ctbX, x.ctbY, s.ctb, 0, never)
	x.quant, x.next = start, 0
	x.writeTree(x.ctbX, x.ctbY, s.ctb, 0)
}

// target returns the quantization parameter for a unit.
func (x *encWorker) target(px, py, lg int) int {
	n := max(1<<lg>>4, 1)
	sum, count := 0, 0
	for j := py >> 4; j < min(py>>4+n, x.src.H); j++ {
		for i := px >> 4; i < min(px>>4+n, x.src.W); i++ {
			sum += int(x.targets[j*x.src.W+i])
			count++
		}
	}
	return (2*sum + count) / (2 * count)
}

// region codes a square in the cheapest way found and returns the cost in
// bits. It gives up and returns infinity once the cost passes the limit.
func (x *encWorker) region(px, py, lg, depth int, limit float32) float32 {
	size := 1 << lg
	half := size >> 1
	s := x.sps
	if lg > 3 {
		x.startGroup(px, py)
	}
	children := func(j, limit float32) float32 {
		for i := range 4 {
			cx, cy := px+i&1*half, py+i>>1*half
			if cx < s.w && cy < s.h {
				if j += x.region(cx, cy, lg-1, depth+1, limit-j); j >= limit {
					return never
				}
			}
		}
		return j
	}
	n := &x.nodes[lg-3]
	if px+size > s.w || py+size > s.h {
		n.used = [2]uint16{}
		return children(0, limit)
	}
	flag := [2]float32{}
	if lg > 3 {
		flag = x.p.bin[x.splitContext(px, py, depth)]
	}
	b := area{px, py, size, size}
	quant, mark := x.quant, len(x.units)
	if lg > 4 && x.tune.deeper > 0 && x.deeper(px, py, depth) {
		n.used = [2]uint16{}
		return children(flag[1], limit)
	}
	x.setQP(x.target(px, py, lg))
	cost, settled := x.unit(b, lg, depth, limit-flag[0])
	cost += flag[0]
	usual := &x.usual[lg-3]
	if cost < x.tune.usual**usual || lg == 4 && x.tune.coarse {
		settled = true
	}
	if lg > 3 && !settled {
		if j := children(flag[1], min(cost, limit)); j < cost {
			return j
		}
		x.quant, x.units = quant, x.units[:mark]
		if *usual == 0 {
			*usual = cost
		}
		*usual += 0.1 * (cost - *usual)
	}
	if cost >= limit {
		return never
	}
	x.commit(b, lg, depth, &n.unit, n.best)
	x.units = append(x.units, n.unit)
	return cost
}

// deeper reports if the neighbors of a square are all in much smaller units.
func (x *encWorker) deeper(px, py, depth int) bool {
	at := py>>3*x.w8 + px>>3
	if !(px > x.ctbX || x.left) || !(py > x.ctbY || x.up) {
		return false
	}
	more := depth + x.tune.deeper
	return int(x.depths[at-1]&^skipped) >= more && int(x.depths[at-x.w8]&^skipped) >= more && int(x.depths[at-x.w8-1]&^skipped) >= more
}

func (x *encWorker) setQP(qp int) {
	x.qp = qp
	x.sc = &scalesAt[qp]
	x.lambda = x.sc.lambda
}

// unit finds the best way to code a coding unit as a whole and leaves it in
// the node. It returns the cost, and whether smaller units are not worth a
// try.
func (x *encWorker) unit(b area, lg, depth int, limit float32) (cost float32, settled bool) {
	n := &x.nodes[lg-3]
	n.used = [2]uint16{}
	if x.s.kind == sliceI {
		if lg == 6 {
			return never, false
		}
		return x.intraUnit(n, b, lg, 0, limit), false
	}
	x.part, x.cuX, x.cuY, x.cuLog = part2Nx2N, b.x, b.y, lg
	x.worker.intra = false
	skipFlag := &x.p.bin[x.skipContext(b.x, b.y)]
	predMode := &x.p.bin[ctxPredMode]
	inter := skipFlag[0] + predMode[0]

	// Take over the motion of a neighbor.
	list, count := x.mergeList(b, 0)
	bestMerge, mergeCost := 0, int32(1<<30)
	for i := range count {
		if i > 0 && x.known(list[:i], &list[i]) {
			continue
		}
		c := x.compare(b, &list[i]) + x.price(int32(min(i+1, x.s.merge-1)))
		if c < mergeCost {
			bestMerge, mergeCost = i, c
		}
	}
	cost = never
	var own predicted
	ownCost := int32(1 << 30)
	if x.tune.once {
		own, ownCost = x.searchPart(n, b, 0, lg, depth, &list, count)
		n.use(&own)
	}
	x.trial = unit{lg: uint8(lg), qp: int8(x.qp)}
	x.trial.preds[0] = predicted{motion: list[bestMerge], merge: int8(bestMerge)}
	x.predictUnit(b, &x.trial, n.next)
	idx := x.mergeBits(bestMerge)
	coded, plain := never, float32(0)
	if ownCost < mergeCost {
		plain = x.energy(b, n.next)
	} else {
		coded, plain = x.codeInter(b, lg, &x.trial, n.next)
	}
	coded += inter + x.p.bin[ctxPart][1] + x.p.bin[ctxMergeFlag][1] + idx
	plain += skipFlag[1] + idx
	if plain <= coded {
		x.trial.skip = true
		x.trial.tx = [3][4]txBlock{}
		coded = plain
	}
	x.keep(n, coded, &cost)
	if n.unit.skip && !x.tune.fullSkip && ownCost >= mergeCost && plain < x.tune.settle*float32(b.w*b.h) {
		return cost, true
	}

	best := mergeCost
	if ownCost < mergeCost || !x.tune.once {
		best = x.searchUnit(n, b, lg, depth, inter, &list, count, own, ownCost, mergeCost, &cost)
		if x.tune.once && n.unit.skip {
			// No vector is worth its price, but coefficients may be.
			x.trial = unit{lg: uint8(lg), qp: int8(x.qp)}
			x.trial.preds[0] = n.unit.preds[0]
			coded, _ := x.codeInter(b, lg, &x.trial, n.best)
			if coded += inter + x.p.bin[ctxPart][1] + x.p.bin[ctxMergeFlag][1] + idx; coded < cost {
				cost, n.unit = coded, x.trial
			}
		}
	}

	// Intra prediction, if the others leave a lot.
	if lg < 6 && best > int32(b.w*b.h) {
		if x.guessIntra(b, lg) < best+best>>3 {
			bits := skipFlag[0] + predMode[1]
			if j := x.intraUnit(n, b, lg, bits, min(cost, limit)); j < cost {
				cost = j
			}
		}
	}
	return cost, n.unit.skip && !x.tune.fullSkip
}

// keep makes the trial the best way to code a unit if it is cheaper.
func (x *encWorker) keep(n *node, j float32, cost *float32) bool {
	if j >= *cost {
		return false
	}
	*cost = j
	n.unit = x.trial
	n.best, n.next = n.next, n.best
	return true
}

func (x *encWorker) known(list []motion, m *motion) bool {
	for i := range list {
		if list[i] == *m {
			return true
		}
	}
	return false
}

// mergeList returns the motion that a part of a unit can take over.
func (x *encWorker) mergeList(b area, part int) (list [5]motion, count int) {
	h := x.s.header
	count = x.candidates(b.x, b.y, b.w, b.h, part, h.merge-1)
	list = x.merged
	if count < h.merge {
		list[count] = motion{ref: [2]int8{0, -1}}
		if h.kind == sliceB {
			list[count].ref[1] = 0
		}
		count++
	}
	if b.w+b.h == 12 {
		for i := range list[:count] {
			if m := &list[i]; m.ref[0] >= 0 && m.ref[1] >= 0 {
				m.ref[1], m.mv[1] = -1, mv{}
			}
		}
	}
	return list, min(count, h.merge)
}

func (x *encWorker) mergeBits(idx int) float32 {
	if x.s.merge == 1 {
		return 0
	}
	j := x.p.bin[ctxMergeIdx][b2u(idx > 0)]
	if idx > 0 {
		j += float32(min(idx, x.s.merge-2))
	}
	return j
}

// searchUnit looks for motion of a unit. best is what merging leaves; it
// returns the lowest such cost. p and c are the motion of the whole unit and
// its cost if they are known.
func (x *encWorker) searchUnit(n *node, b area, lg, depth int, inter float32, list *[5]motion, count int, p predicted, c, best int32, cost *float32) int32 {
	bits := inter + x.p.bin[ctxRootCbf][1]
	if !x.tune.once {
		p, c = x.searchPart(n, b, 0, lg, depth, list, count)
	}
	try := func() {
		x.predictUnit(b, &x.trial, n.next)
		coded, _ := x.codeInter(b, lg, &x.trial, n.next)
		coded += bits
		for i := range 1 + int(b2u(x.trial.part != part2Nx2N)) {
			coded += x.motionBits(&x.trial.preds[i], lg)
		}
		x.keep(n, coded, cost)
	}
	limit := best + best>>3
	if c < limit {
		x.trial = unit{lg: uint8(lg), qp: int8(x.qp)}
		x.trial.preds[0] = p
		n.use(&p)
		bits += x.p.bin[ctxPart][1]
		try()
		bits -= x.p.bin[ctxPart][1]
	}
	best = min(best, c)
	if !x.tune.rect || n.unit.skip || float32(best) < 0.1*float32(b.w*b.h)*x.sc.step[0] {
		return best
	}
	for _, shape := range [2]int{part2NxN, partNx2N} {
		u := unit{lg: uint8(lg), qp: int8(x.qp), part: uint8(shape), split: x.sps.maxDepth[0] == 0}
		pw, ph, dx, dy := u.parts()
		x.part = shape
		total := x.price(2)
		for i := range 2 {
			a := area{b.x + i*dx, b.y + i*dy, pw, ph}
			list, count := x.mergeList(a, i)
			q, c := x.searchPart(n, a, i, lg, depth, &list, count)
			for k := range count {
				if k > 0 && x.known(list[:k], &list[k]) {
					continue
				}
				if j := x.compare(a, &list[k]) + x.price(int32(min(k+1, x.s.merge-1))); j < c {
					c, q = j, predicted{motion: list[k], merge: int8(k)}
				}
			}
			u.preds[i] = q
			total += c
			fill(x.motion, x.w4, a.x>>2, a.y>>2, pw>>2, ph>>2, q.motion)
		}
		if total >= best+best>>4 || u.preds[0].motion == u.preds[1].motion {
			continue
		}
		best = min(best, total)
		x.trial = u
		more := x.p.bin[ctxPart][0] + x.p.bin[ctxPart+1][b2u(shape == part2NxN)]
		bits += more
		try()
		bits -= more
	}
	x.part = part2Nx2N
	return best
}

// motionBits is the price of the motion of a part.
func (x *encWorker) motionBits(p *predicted, lg int) float32 {
	b := &x.p.bin
	if p.merge >= 0 {
		return b[ctxMergeFlag][1] + x.mergeBits(int(p.merge))
	}
	j := b[ctxMergeFlag][0]
	if x.s.kind == sliceB {
		both := p.ref[0] >= 0 && p.ref[1] >= 0
		j += b[ctxInterPred+x.sps.ctb-lg][b2u(both)]
		if !both {
			j += b[ctxInterPred+4][b2u(p.ref[1] >= 0)]
		}
	}
	for l, ref := range p.ref {
		if ref < 0 {
			continue
		}
		most := x.s.refs[l] - 1
		for i := range min(int(ref)+1, most) {
			if i < 2 {
				j += b[ctxRefIdx+i][b2u(i < int(ref))]
			} else {
				j++
			}
		}
		j += b[ctxPredictor][b2u(p.second[l])]
		for _, v := range [2]int16{p.diff[l].x, p.diff[l].y} {
			v = max(v, -v)
			j += b[ctxDiffer0][b2u(v > 0)]
			if v > 0 {
				j += b[ctxDiffer1][b2u(v > 1)] + 1
			}
			if v > 1 {
				j += float32(2 * (ceilLog2(int(v)+1) - 1))
			}
		}
	}
	return j
}

// searchPart finds vectors for a part of a unit. The cost is in sums of
// differences.
func (x *encWorker) searchPart(n *node, b area, part, lg, depth int, list *[5]motion, count int) (predicted, int32) {
	h := x.s.header
	var one [2]predicted
	costs := [2]int32{1 << 30, 1 << 30}
	var near [8]mv
	lists := 2 - h.kind
	idc := int32(0)
	if lists == 2 {
		idc = x.price(2)
	}
	var up *node
	if depth > 0 {
		up = &x.nodes[lg-2]
		if up.used == [2]uint16{} {
			up = nil
		}
	}
	few := up
	if b.w != b.h && n.used != [2]uint16{} {
		few = n
	}
	for l := range lists {
		one[l].merge = -1
		one[l].ref = bothUnused
		refs := h.refs[l]
		for r := range refs {
			if r > 0 && few != nil && !x.tune.allRefs && few.used[l]>>r&1 == 0 {
				continue
			}
			preds, k := x.nearVectors(b.x, b.y, b.w, b.h, l, r)
			if k < 2 && h.temporal {
				if v, ok := x.temporalVector(b.x, b.y, b.w, b.h, l, r); ok {
					preds[k] = v
				}
			}
			c := near[:0]
			c = append(c, preds[1])
			if up != nil {
				c = append(c, up.vectors[l][r])
			}
			if part > 0 || b.w != b.h {
				c = append(c, n.vectors[l][r])
			}
			if r == 0 {
				if hints := x.hints[l]; hints != nil {
					v := hints[(b.y+b.h/2)>>4*x.src.W+(b.x+b.w/2)>>4]
					c = append(c, mv{v.X, v.Y})
				}
				for i := range count {
					if m := &list[i]; m.ref[l] == 0 && len(c) < 7 {
						c = append(c, m.mv[l])
					}
				}
			} else if one[l].ref[l] == 0 {
				c = append(c, scaleVector(one[l].mv[l], h.poc-h.pocs[l][0], h.poc-h.pocs[l][r]))
			}
			c = append(c, mv{})
			v, cost := x.search(x.refs[l][r], b, preds[0], c)
			if part == 0 && b.w == b.h {
				n.vectors[l][r] = v
			}
			p := predicted{motion: motion{ref: bothUnused}, merge: -1}
			p.ref[l], p.mv[l] = int8(r), v
			p.diff[l] = mv{v.x - preds[0].x, v.y - preds[0].y}
			was, now := x.costMV(v, preds[0]), x.costMV(v, preds[1])
			if now < was {
				cost += now - was
				p.second[l] = true
				p.diff[l] = mv{v.x - preds[1].x, v.y - preds[1].y}
			}
			if cost += x.price(bitsRef(r, refs)+2) + idc; cost < costs[l] {
				costs[l], one[l] = cost, p
			}
		}
	}
	best, cost := one[0], costs[0]
	if costs[1] < cost {
		best, cost = one[1], costs[1]
	}
	if lists == 2 && b.w+b.h > 12 && one[0].ref[0] >= 0 && one[1].ref[1] >= 0 {
		p := one[0]
		p.ref[1], p.mv[1], p.diff[1], p.second[1] = one[1].ref[1], one[1].mv[1], one[1].diff[1], one[1].second[1]
		c := x.compare(b, &p.motion) + x.price(4)
		for l := range 2 {
			c += x.price(bitsRef(int(p.ref[l]), h.refs[l])) + x.costMV(p.diff[l], mv{})
		}
		if c < cost {
			best, cost = p, c
		}
	}
	return best, cost
}

// predictUnit builds the inter prediction of a unit.
func (x *encWorker) predictUnit(b area, u *unit, to *samples) {
	stride := [3]int{64, 32, 32}
	pw, ph, dx, dy := u.parts()
	for i := range 1 + int(b2u(dx+dy > 0)) {
		ox, oy := i*dx, i*dy
		x.dst = [3][]uint8{to.y[oy*64+ox:], to.c[0][oy/2*32+ox/2:], to.c[1][oy/2*32+ox/2:]}
		x.unitMotion = u.preds[i].motion
		x.recon.interTo(&x.worker, &x.dst, &stride, b.x+ox, b.y+oy, pw, ph, &x.unitMotion)
	}
}

// plane returns the source of a component at a luma position, and the
// subsampling.
func (x *encWorker) plane(c, px, py int) ([]uint8, int) {
	w := 16 * x.src.W
	switch c {
	case 0:
		return x.src.Y[py*w+px:], w
	case 1:
		return x.src.U[py/2*(w/2)+px/2:], w / 2
	}
	return x.src.V[py/2*(w/2)+px/2:], w / 2
}

// codeInter finds the levels of a unit with inter prediction. It returns the
// cost with them, which is infinite if there are none, and without.
func (x *encWorker) codeInter(b area, lg int, u *unit, p *samples) (coded, plain float32) {
	tlg, parts := lg, 1
	if lg == 6 {
		u.split = true
	}
	mark := len(x.levels)
	if u.split {
		tlg, parts = lg-1, 4
	}
	coded, plain = x.codeResidual(b, tlg, parts, u, p)
	if !u.split && x.tune.splitTx && u.coded() && x.sps.maxDepth[0] > 0 {
		v := *u
		v.split = true
		if j, _ := x.codeResidual(b, lg-1, 4, &v, p); j < coded {
			*u, coded = v, j
		}
	}
	if !u.coded() {
		x.levels = x.levels[:mark]
		return never, plain
	}
	return coded, plain
}

// energy is the cost of a unit without any levels.
func (x *encWorker) energy(b area, p *samples) (j float32) {
	for y := 0; y < b.h; y += 32 {
		for px := 0; px < b.w; px += 32 {
			src, ss := x.plane(0, b.x+px, b.y+y)
			j += float32(float32(x.k.residual(&x.fwd.res, src, ss, p.y[64*y+px:], 64, min(b.w, 32))) * x.sc.inv[0])
		}
	}
	for c := 1; c < 3; c++ {
		src, ss := x.plane(c, b.x, b.y)
		j += float32(float32(x.k.residual(&x.fwd.res, src, ss, p.c[c-1][:], 32, b.w/2)) * x.sc.inv[c])
	}
	return j
}

func (x *encWorker) codeResidual(b area, tlg, parts int, u *unit, p *samples) (coded, plain float32) {
	size := 1 << tlg
	deep := int(b2u(parts > 1))
	if x.canSplit(u) {
		coded = x.p.bin[ctxSplitTx+5-int(u.lg)][deep]
	}
	flag := &x.p.bin[ctxCbfLuma+1-deep]
	for i := range parts {
		ox, oy := i&1*size, i>>1*size
		src, ss := x.plane(0, b.x+ox, b.y+oy)
		e, j := x.codeBlock(&u.tx[0][i], src, ss, p.y[oy*64+ox:], 64, tlg, 0, scanDiag, false, flag)
		plain += e
		coded += j
	}
	clg := tlg - 1
	if clg < 2 {
		clg, parts = 2, 1
	}
	size = 1 << clg
	for c := 1; c < 3; c++ {
		// The first flag is for all blocks.
		sum, none, any := float32(0), float32(0), false
		flag := &x.p.bin[ctxCbfChroma+int(b2u(parts > 1))]
		for i := range parts {
			ox, oy := i&1*size, i>>1*size
			src, ss := x.plane(c, b.x+2*ox, b.y+2*oy)
			e, j := x.codeBlock(&u.tx[c][i], src, ss, p.c[c-1][oy*32+ox:], 32, clg, c, scanDiag, false, flag)
			none += e
			sum += j
			any = any || u.tx[c][i].n > 0
		}
		plain += none
		if parts > 1 {
			first := &x.p.bin[ctxCbfChroma]
			if sum += first[1]; !any || none+first[0] <= sum {
				for i := range parts {
					u.tx[c][i].n = 0
				}
				sum = none + first[0]
			}
		}
		coded += sum
	}
	return coded, plain
}

// codeBlock finds the levels of a transform block and appends them to
// x.levels. It returns the costs without and with the best choice of levels,
// including the flag that tells if there are any.
func (x *encWorker) codeBlock(t *txBlock, src []uint8, ss int, pred []uint8, ps, lg, c, scan int, sine bool, flag *[2]float32) (plain, best float32) {
	n := 1 << lg
	energy := x.k.residual(&x.fwd.res, src, ss, pred, ps, n)
	step, inv := x.sc.step[c], x.sc.inv[c]
	plain = float32(float32(energy) * inv)
	at := len(x.levels)
	*t = txBlock{at: int32(at)}
	best = flag[0]
	// No coefficient can be larger than the energy allows.
	if float32(energy) < float32(step*step)*0.25 {
		return plain, plain + best
	}
	try := func(skipped bool, extra float32) {
		k, j := x.levelsOf.quantize(x.k.levels, &x.p, x.fwd.co[:], lg, c, scan, step, inv, true)
		if j += extra; k > 0 && j < best {
			best = j
			t.n, t.skip = int16(k), skipped
			x.levels = append(x.levels[:at], x.levelsOf.out[:k]...)
		}
	}
	extra := flag[1]
	if lg == 2 && x.pps.transformSkip {
		skip := &x.p.bin[ctxSkipTx+min(c, 1)]
		x.fwd.flat()
		try(true, flag[1]+skip[1])
		extra += skip[0]
	}
	x.fwd.transform(lg, sine)
	try(false, extra)
	return plain, plain + best
}

// commit puts a unit into the picture and the maps that later units look at.
func (x *encWorker) commit(b area, lg, depth int, u *unit, p *samples) {
	size := b.w
	mark, level := uint8(0), uint8(depth)
	if u.intra {
		mark = isIntra
	}
	if u.skip {
		level |= skipped
	}
	fill(x.depths, x.w8, b.x>>3, b.y>>3, size>>3, size>>3, level)
	x.worker.intra = u.intra
	x.lumaQP = int(u.qp)
	if u.intra {
		x.rebuildIntra(b, lg, u)
	} else {
		fill(x.mode, x.w4, b.x>>2, b.y>>2, size>>2, size>>2, modeDC)
		pw, ph, dx, dy := u.parts()
		fill(x.motion, x.w4, b.x>>2, b.y>>2, pw>>2, ph>>2, u.preds[0].motion)
		if dx+dy > 0 {
			fill(x.motion, x.w4, (b.x+dx)>>2, (b.y+dy)>>2, pw>>2, ph>>2, u.preds[1].motion)
		}
		r := x.recon
		for y := range size {
			copy(r.p[0][(b.y+y)*r.stride[0]+b.x:][:size], p.y[64*y:])
		}
		for c := range 2 {
			for y := range size / 2 {
				copy(r.p[1+c][(b.y/2+y)*r.stride[1]+b.x/2:][:size/2], p.c[c][32*y:])
			}
		}
		x.rebuild(b, lg, u)
	}
	fill(x.flags, x.w4, b.x>>2, b.y>>2, size>>2, size>>2, mark)
	if q := &x.quant; !q.coded && u.coded() {
		q.coded, q.cur = true, int(u.qp)
	}
	x.endUnit(b.x, b.y, lg)
}

// rebuild adds the residual of a unit with inter prediction.
func (x *encWorker) rebuild(b area, lg int, u *unit) {
	parts := 1
	if u.split {
		parts, lg = 4, lg-1
	}
	size := 1 << lg
	for i := range parts {
		x.addBlock(&u.tx[0][i], b.x+i&1*size, b.y+i>>1*size, lg, 0, scanDiag)
	}
	if lg--; lg < 2 {
		lg, parts = 2, 1
	}
	size = 1 << lg
	for c := 1; c < 3; c++ {
		for i := range parts {
			x.addBlock(&u.tx[c][i], b.x/2+i&1*size, b.y/2+i>>1*size, lg, c, scanDiag)
		}
	}
}

// addBlock adds the residual of a transform block to the picture.
func (x *encWorker) addBlock(t *txBlock, px, py, lg, c, scan int) {
	if t.n == 0 {
		return
	}
	n := 1 << lg
	q := x.quantizer(c)
	sc := scale{shift: uint(lg + 3), mul: 16 * int64(levelScale[q%6]) << (q / 6), lo: -1 << 15, hi: 1<<15 - 1}
	sc.round = 1 << (sc.shift - 1)
	b := &x.block
	*b = residual{lg: lg, skip: t.skip}
	order := orders[scan][lg-2]
	for i, v := range x.levels[t.at:][:t.n] {
		if v != 0 {
			o := int(order[i])
			cx, cy := o>>lg, o&(n-1)
			b.maxX, b.maxY = max(b.maxX, cx), max(b.maxY, cy)
			x.coefs[cy<<lg|cx] = sc.level(int(v), 0)
		}
	}
	x.recon.residual(&x.worker, px, py, lg, c, 0, true)
}

// hintsOf returns the vectors that the lookahead found for the first reference
// of a list.
func hintsOf(j *job, l int) []look.MV {
	if len(j.refs[l]) == 0 {
		return nil
	}
	d := int(j.cur.poc - j.refs[l][0].poc)
	return j.src.Hints(l, max(d, -d))
}
