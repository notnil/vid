package vp9

import (
	"math"

	"github.com/notnil/vid/internal/fdct"
	"github.com/notnil/vid/internal/pel"
)

// tuning is how much effort the encoder makes.
type tuning struct {
	ahead                 int     // frames that the lookahead sees
	span                  int     // steps of the hexagon search
	half, quarter, eighth int     // steps of the refinement
	keep                  int     // predictions from other pictures to code
	modes                 int     // predictions from around the block to code
	sizes                 int     // of transforms to try
	smallest              int     // level of the smallest blocks
	filters               bool    // try all interpolation filters
	small                 bool    // intra blocks of 4x4 samples
	settle                float32 // do not divide blocks without coefficients that cost less than this for each sample
	rect                  float32 // code halves if they look better than this part of the whole
	usual                 float32 // do not divide blocks that cost this part of what such blocks do
	rivals                float32 // code predictions whose guessed cost is up to this many times the least one
	even                  float32 // do not try smaller transforms if no quarter of a block has more than this many times its share of the errors
	narrow                int     // do not code blocks of this level and above whole where the neighbors are much smaller
}

// block64 has rows of 64 samples and room for vector code to read on.
type block64 = [64*64 + 32]uint8

// samples holds the prediction of a block, in rows of 64.
type samples [3]block64

var never = float32(math.Inf(1))

// node is the working memory for the squares of one size.
type node struct {
	best    [2]choice
	next    [2]choice
	vectors [4]mv // that the search found, by reference
	used    [4]bool
	saved   edges
	cost    int32 // of the best option for the whole square
}

// edges is a copy of what surrounds a square.
type edges struct {
	above, left         [3][16]uint8
	partAbove, partLeft [8]uint8
}

// encWorker encodes one row of superblocks at a time.
type encWorker struct {
	tile
	b     *builder[uint8]
	k     pel.Kernels
	tune  *tuning
	costs *prices
	p     *surface
	src   *source
	refs  [4]*surface // nil if there is none, or it is the same as another
	enc   *Encoder

	around  around // for the search
	written around // for what follows

	targets  []int8
	scales   *[maxSegments]scales
	sc       *scales
	lambda   int32
	choices  [8][8]choice // of the superblock in work, by their first units
	levels   []int16
	nodes    [4]node
	usual    [4]float32
	trial    choice
	options  []option
	known    [2][]option // for the halves of a square
	knownAt  [2][3]int
	half     int
	view     [4]block64
	pred     [2]samples
	fwd      forwardBuf
	quant    quantScratch
	tokens   []uint32
	taper    taper
	guesses  [3][2]uint32
	segments [maxSegments]uint32
}

func newEncWorker(e *Encoder) *encWorker {
	x := &encWorker{enc: e, b: newBuilder[uint8](), k: pel.New(), tune: &e.tune, costs: &e.costs, scales: &e.scales, src: &e.src}
	x.b.unfiltered = true
	x.tile.job = &e.job
	return x
}

// superblock chooses how to code a superblock and records it.
func (x *encWorker) superblock(y, col int) {
	x.levels = x.levels[:0]
	x.region(y, col, 3, never)
	x.writeSquare(y, col, 3)
}

func (x *encWorker) saveEdges(s *edges, y, col, level int) {
	n := 2 << level
	for c := range 3 {
		h := min(c, 1)
		copy(s.above[c][:n>>h], x.around.above[c][2*col>>h:])
		copy(s.left[c][:n>>h], x.around.left[c][2*y&15>>h:])
	}
	copy(s.partAbove[:n/2], x.around.partAbove[col:])
	copy(s.partLeft[:n/2], x.around.partLeft[y&7:])
}

func (x *encWorker) restoreEdges(s *edges, y, col, level int) {
	n := 2 << level
	for c := range 3 {
		h := min(c, 1)
		copy(x.around.above[c][2*col>>h:], s.above[c][:n>>h])
		copy(x.around.left[c][2*y&15>>h:], s.left[c][:n>>h])
	}
	copy(x.around.partAbove[col:], s.partAbove[:n/2])
	copy(x.around.partLeft[y&7:], s.partLeft[:n/2])
}

// region codes a square in the cheapest way found and returns the cost in
// bits. It gives up and returns infinity once the cost passes the limit.
func (x *encWorker) region(y, col, level int, limit float32) float32 {
	j := x.job
	if y >= j.rows || col >= j.cols {
		return 0
	}
	half := 1 << level >> 1
	below, right := y+half < j.rows, col+half < j.cols
	n := &x.nodes[level]
	n.used = [4]bool{}
	n.vectors = [4]mv{}
	ctx := x.around.partition(y, col, level)
	var parts [4]float32
	{
		p := &j.probs.partitions[ctx]
		c := &x.costs.partitions[ctx]
		if j.h.intra() {
			p, c = &keyPartitions[ctx], &keyPartitionCosts[ctx]
		}
		parts = *c
		switch {
		case below && right:
		case right:
			parts = [4]float32{never, costOf(false, p[1]), never, costOf(true, p[1])}
		case below:
			parts = [4]float32{never, never, costOf(false, p[2]), costOf(true, p[2])}
		default:
			parts = [4]float32{never, never, never, 0}
		}
	}
	x.saveEdges(&n.saved, y, col, level)
	x.half, x.knownAt = 0, [2][3]int{{-1}, {-1}}
	best, shape, settled := limit, -1, false
	// The levels of the best way so far are below this mark.
	mark := len(x.levels)
	done := false // it is in the picture
	// Between neighbors that are far smaller a large block rarely wins.
	narrow := !j.h.intra() && below && right && level >= x.tune.narrow && ctx&3 == 3 && (level == 3 || x.around.partition(y, col, level-1)&3 == 3)
	if parts[partNone] < never && !narrow {
		c := x.unit(&n.best[0], y, col, partSizes[level][partNone], best-parts[partNone]) + parts[partNone]
		if c < best {
			best, shape = c, partNone
			mark = len(x.levels)
			k := &n.best[0]
			if k.skip && k.inter() && c < x.tune.settle*float32(int(64)<<(2*level)) {
				settled = true
			}
			usual := &x.usual[level]
			if c < x.tune.usual**usual {
				settled = true
			}
			if level <= x.tune.smallest && (level > 0 || !x.tune.small || k.inter()) {
				settled = true
			}
		}
	}
	if !narrow && !settled && level > 0 && (x.tune.rect > 0 || shape < 0) {
		for _, s := range [2]int{partHorizontal, partVertical} {
			if parts[s] == never || shape == partNone && n.best[0].skip {
				continue
			}
			size := partSizes[level][s]
			c := parts[s]
			dy, dx := half, 0
			if s == partVertical {
				dy, dx = 0, half
			}
			x.knownAt = [2][3]int{{-1}, {-1}}
			two := s == partHorizontal && below || s == partVertical && right
			promising := j.h.intra() || shape < 0 || !two
			if !promising {
				sum := x.guessUnit(0, y, col, size)
				sum += x.guessUnit(1, y+dy, col+dx, size) + x.price(c-parts[partNone])
				promising = float32(sum) < x.tune.rect*float32(n.cost)
			}
			if !promising {
				continue
			}
			x.half = 0
			c += x.unit(&n.next[0], y, col, size, best-c)
			if c < best && two {
				x.commit(&n.next[0])
				if a, b := &n.next[0], &x.known[0]; len(*b) > 0 {
					// The second half's vectors were predicted from this one's.
					if o := &(*b)[0]; a.mode != o.mode || a.ref != o.ref || a.mv != o.mv {
						x.knownAt[1] = [3]int{-1}
					}
				}
				x.half = 1
				c += x.unit(&n.next[1], y+dy, col+dx, size, best-c)
				x.restoreEdges(&n.saved, y, col, level)
			}
			if c < best {
				best, shape = c, s
				n.best = n.next
				mark = len(x.levels)
			} else {
				x.levels = x.levels[:mark]
			}
		}
	}
	if !settled && parts[partSplit] < never {
		if level == 0 {
			if x.tune.small || shape < 0 {
				c := parts[partSplit]
				if c += x.smallUnit(&n.next[0], y, col, best-c); c < best {
					best, shape = c, partSplit
					n.best[0] = n.next[0]
				}
			}
		} else {
			c := parts[partSplit]
			for i := range 4 {
				if c += x.region(y+i>>1*half, col+i&1*half, level-1, best-c); c >= best {
					break
				}
			}
			if shape == partNone {
				u := &x.usual[level]
				if *u == 0 {
					*u = best
				}
				*u += 0.1 * (best - *u)
			}
			if c < best {
				best, shape, done = c, partSplit, true
			} else {
				x.levels = x.levels[:mark]
			}
		}
	}
	if shape < 0 {
		return never
	}
	if done {
		return best
	}
	x.commit(&n.best[0])
	size := n.best[0].size
	switch {
	case shape == partHorizontal && below, shape == partVertical && right:
		x.commit(&n.best[1])
	}
	x.around.setPartition(y, col, level, size)
	return best
}

// guessUnit returns how good motion alone is for one half of a square, in sums
// of differences, and makes later blocks see it.
func (x *encWorker) guessUnit(half, y, col int, size uint8) int32 {
	j := x.job
	k := &x.trial
	*k = choice{}
	k.filter = 0
	x.place(&k.block, y, col, size)
	k.seg = x.segment(y, col, size)
	x.setSegment(k.seg)
	b := area{8 * col, 8 * y, 8 * int(unitsWide[size]), 8 * int(unitsHigh[size])}
	x.collectOptions(b, size)
	x.known[half] = append(x.known[half][:0], x.options...)
	x.knownAt[half] = [3]int{y, col, int(size)}
	o := &x.options[0]
	k.mode, k.ref, k.mv = o.mode, o.ref, o.mv
	at := y*j.cols + col
	j.blocks[at] = k.block
	for v := range x.h {
		row := j.grid[at+v*j.cols:][:x.w]
		for u := range row {
			row[u] = uint32(at)
		}
	}
	return o.cost
}

// segment returns the segment that a block should have.
func (x *encWorker) segment(y, col int, size uint8) uint8 {
	if !x.job.h.seg.on {
		return 0
	}
	w := (x.p.w + 15) >> 4
	x0, y0 := col>>1, y>>1
	x1, y1 := min((col+int(unitsWide[size])+1)>>1, w), min((y+int(unitsHigh[size])+1)>>1, (x.p.h+15)>>4)
	sum, n := 0, 0
	for v := y0; v < y1; v++ {
		for u := x0; u < x1; u++ {
			sum += int(x.targets[v*w+u])
			n++
		}
	}
	return x.enc.segmentOf(float64(sum) / float64(n))
}

func (x *encWorker) setSegment(seg uint8) {
	x.sc = &x.scales[seg&7]
	x.lambda = int32(256*x.sc.lambda + 0.5)
}

// segmentCost is the price of telling the segment of the current block.
func (x *encWorker) segmentCost(seg uint8) float32 {
	h := &x.job.h
	if !h.seg.on {
		return 0
	}
	if !h.intra() && h.seg.temporal {
		if x.guessSegment() == seg {
			return x.costs.guess[1]
		}
		return x.costs.guess[0] + x.costs.segments[seg&7]
	}
	return x.costs.segments[seg&7]
}

// option is a way to predict a block from other pictures.
type option struct {
	mode uint8
	ref  [2]int8
	mv   [2]mv
	pred [2]mv
	bits float32
	cost int32 // in sums of differences
}

// unit finds the best way to code a block as a whole and returns the cost,
// which is infinite if it is above the limit.
func (x *encWorker) unit(out *choice, y, col int, size uint8, limit float32) float32 {
	j := x.job
	k := &x.trial
	*k = choice{}
	k.ref = [2]int8{refIntra, refNone}
	k.filter = noFilter
	x.place(&k.block, y, col, size)
	k.seg = x.segment(y, col, size)
	x.setSegment(k.seg)
	bits := x.segmentCost(k.seg)
	skip := &x.costs.skip[x.skipContext()]
	if j.h.intra() {
		return x.intraUnit(out, bits, skip, limit)
	}
	inter := &x.costs.inter[x.interContext()]
	best := limit
	b := area{8 * col, 8 * y, 8 * int(unitsWide[size]), 8 * int(unitsHigh[size])}
	if h := x.half; x.knownAt[h] == [3]int{y, col, int(size)} {
		x.options = append(x.options[:0], x.known[h]...)
	} else {
		x.collectOptions(b, size)
	}
	list := x.options
	if b.w == b.h {
		x.nodeOf(size).cost = list[0].cost
	}
	base := bits + inter[1]
	found := false
	mark := len(x.levels)
	for i := range min(x.tune.keep, len(list)) {
		if i > 0 && float32(list[i].cost) > float32(x.tune.rivals*float32(list[0].cost)) {
			break
		}
		c := x.codeInter(&list[i], b, base, skip, best, out)
		if c < best {
			best, found = c, true
			mark = len(x.levels)
		} else {
			x.levels = x.levels[:mark]
		}
	}
	// Prediction from around the block, if the others leave a lot.
	x.place(&k.block, y, col, size)
	if !found || !out.skip && list[0].cost > int32(b.w*b.h) {
		if x.guessIntra(b) < list[0].cost+list[0].cost>>3 {
			*k = choice{}
			k.ref = [2]int8{refIntra, refNone}
			k.filter = noFilter
			x.place(&k.block, y, col, size)
			k.seg = x.segment(y, col, size)
			if c := x.intraUnit(out, bits+inter[0], skip, best); c < best {
				best, found = c, true
			} else {
				x.levels = x.levels[:mark]
			}
		}
	}
	if !found {
		return never
	}
	return best
}

// collectOptions lists ways to predict a block, the best first.
func (x *encWorker) collectOptions(b area, size uint8) {
	j := x.job
	x.options = x.options[:0]
	src, ss := x.source(0, b.x, b.y)
	modes := &x.costs.interModes[x.modeContext()]
	n := x.nodeOf(size)
	up := n
	square := b.w == b.h
	if square && b.w < 64 {
		up = &x.nodes[levelOfSize(size)+1]
	}
	single := &x.costs.single[x.singleContext()][0]
	gold := &x.costs.single[x.goldContext()][1]
	var one, two float32
	if j.refMode == refSelect {
		c := &x.costs.compound[x.compoundContext()]
		one, two = c[0], c[1]
	}
	add := func(o option) {
		for i := range x.options {
			if q := &x.options[i]; q.ref == o.ref && q.mv == o.mv {
				if o.bits < q.bits {
					q.cost += x.price(o.bits) - x.price(q.bits)
					q.bits, q.mode, q.pred = o.bits, o.mode, o.pred
				}
				return
			}
		}
		p, stride := x.at(&x.view[0], x.refs[o.ref[0]], b, x.limitMV(b, o.mv[0]))
		if o.ref[1] > refIntra {
			q, qs := x.at(&x.view[1], x.refs[o.ref[1]], b, x.limitMV(b, o.mv[1]))
			x.k.Average(x.view[2][:], 64, p, stride, q, qs, b.w, b.h)
			p, stride = x.view[2][:], 64
		}
		o.cost = x.k.SATD(src, ss, p, stride, b.w, b.h) + x.price(o.bits)
		x.options = append(x.options, o)
	}
	var near [4][2]mv
	var fresh [4]mv
	var known [4]bool
	for r := int8(refLast); r <= refAlt; r++ {
		if x.refs[r] == nil {
			continue
		}
		if up != n && up.used != [4]bool{} && !up.used[r] {
			continue
		}
		bits := one
		if r == refLast {
			bits += single[0]
		} else {
			bits += single[1] + gold[r-refGold]
		}
		list, _ := x.candidates(false, r, -1)
		near[r] = [2]mv{x.lower(list[0]), x.lower(list[1])}
		ref := [2]int8{r, refNone}
		add(option{mode: nearestMV, ref: ref, mv: [2]mv{near[r][0]}, bits: bits + modes[0]})
		add(option{mode: nearMV, ref: ref, mv: [2]mv{near[r][1]}, bits: bits + modes[nearMV-nearestMV]})
		add(option{mode: zeroMV, ref: ref, bits: bits + modes[zeroMV-nearestMV]})
		var c [10]mv
		m := append(c[:0], near[r][1], mv{})
		if up != n || !square {
			m = append(m, up.vectors[r])
		}
		m = append(m, x.enc.hint(r, b.x>>4, b.y>>4), x.enc.hint(r, min(b.x+b.w/2, x.p.w-1)>>4, min(b.y+b.h/2, x.p.h-1)>>4))
		pred := near[r][0]
		v, _ := x.search(x.refs[r], b, pred, m, j.h.fine && small(pred))
		if square {
			n.vectors[r] = v
		}
		fresh[r], known[r] = v, true
		add(option{mode: newMV, ref: ref, mv: [2]mv{v}, pred: [2]mv{pred},
			bits: bits + modes[newMV-nearestMV] + x.costs.difference(v, pred, j.h.fine)})
	}
	if j.refMode == refSelect && known[j.fixedRef] {
		pair := &x.costs.pair[x.compoundRefContext()]
		i := b2i(j.h.bias[j.fixedRef])
		for k, r := range j.otherRefs {
			if !known[r] {
				continue
			}
			var ref [2]int8
			ref[i], ref[i^1] = j.fixedRef, r
			bits := two + pair[k]
			a, b := ref[0], ref[1]
			for m := range 2 {
				add(option{mode: uint8(nearestMV + m), ref: ref, mv: [2]mv{near[a][m], near[b][m]}, bits: bits + modes[m]})
			}
			add(option{mode: zeroMV, ref: ref, bits: bits + modes[zeroMV-nearestMV]})
			o := option{mode: newMV, ref: ref, mv: [2]mv{fresh[a], fresh[b]}, pred: [2]mv{near[a][0], near[b][0]}}
			o.bits = bits + modes[newMV-nearestMV] + x.costs.difference(o.mv[0], o.pred[0], j.h.fine) + x.costs.difference(o.mv[1], o.pred[1], j.h.fine)
			add(o)
		}
	}
	for i := range min(x.tune.keep, len(x.options)) {
		at := i
		for k := i + 1; k < len(x.options); k++ {
			if x.options[k].cost < x.options[at].cost {
				at = k
			}
		}
		x.options[i], x.options[at] = x.options[at], x.options[i]
	}
	if square {
		for r := range n.used {
			n.used[r] = false
		}
		for i := range min(2, len(x.options)) {
			for _, r := range x.options[i].ref {
				if r > refIntra {
					n.used[r] = true
				}
			}
		}
	}
}

func levelOfSize(size uint8) int { return int(sizeLevels[size]) }

// sizeLevels are the levels of the squares that blocks are parts of.
var sizeLevels = [13]uint8{0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3}

func (x *encWorker) nodeOf(size uint8) *node { return &x.nodes[sizeLevels[size]] }

// render makes the prediction of a block from other pictures.
func (x *encWorker) render(k *block, to *samples, planes int) {
	taps := filters[k.filter&3]
	for i, ref := range k.ref {
		if ref <= refIntra {
			break
		}
		r := x.refs[ref]
		for c := range planes {
			s := min(c, 1)
			src := reference[uint8]{r.p8[c], r.stride[c], (r.w + s) >> s, (r.h + s) >> s}
			w, h := int(unitsWide[k.size])*8>>s, int(unitsHigh[k.size])*8>>s
			v := k.mv[i]
			x.b.predict(to[c][:], 64, &src, int(k.x)*8>>s, int(k.y)*8>>s, w, h, int(v.x)<<(1-s), int(v.y)<<(1-s), taps, i > 0)
		}
	}
}

// codeInter codes a block with a prediction from other pictures. It returns
// the cost and leaves the block in out if that is below the limit.
func (x *encWorker) codeInter(o *option, b area, bits float32, skip *[2]float32, limit float32, out *choice) float32 {
	k := &x.trial
	k.mode, k.ref, k.mv, k.pred = o.mode, o.ref, o.mv, o.pred
	k.uv = dcPred
	bits += o.bits
	if x.job.h.filter == switchable {
		costs := &x.costs.filters[x.filterContext()]
		k.filter = 0
		moves := (o.mv[0].x|o.mv[0].y|o.mv[1].x|o.mv[1].y)&7 != 0
		if moves && x.tune.filters {
			src, ss := x.source(0, b.x, b.y)
			best, at := int32(math.MaxInt32), uint8(0)
			for f := range uint8(3) {
				k.filter = f
				x.render(&k.block, &x.pred[1], 1)
				if c := x.k.SATD(src, ss, x.pred[1][0][:], 64, b.w, b.h) + x.price(costs[f]); c < best {
					best, at = c, f
				}
			}
			k.filter = at
		} else if !moves {
			for f, c := range costs {
				if c < costs[k.filter] {
					k.filter = uint8(f)
				}
			}
		}
		bits += costs[k.filter]
	} else {
		k.filter = x.job.h.filter
	}
	x.render(&k.block, &x.pred[0], 3)
	best := limit
	plain := x.energy(&k.block, &x.pred[0]) + bits + skip[1]
	if plain < best {
		best = plain
		k.skip = true
		k.tx = min(sizeGroup[k.size], uint8(min(x.job.tx, tx32)))
		k.utx = x.job.chromaTx(&k.block)
		*out = *k
	}
	k.skip = false
	most := int(min(sizeGroup[k.size], uint8(min(x.job.tx, tx32))))
	txs := &x.costs.tx[most][x.txContext(uint8(most))]
	mark := len(x.levels)
	last := never
	for i := range min(x.tune.sizes, most+1) {
		if i == 1 && x.tune.even > 0 {
			src, ss := x.source(0, 8*int(k.x), 8*int(k.y))
			if x.k.Even(src, ss, x.pred[0][0][:], 64, 8*int(unitsWide[k.size]), 8*int(unitsHigh[k.size]), x.tune.even) {
				break
			}
		}
		k.tx = uint8(most - i)
		k.utx = x.job.chromaTx(&k.block)
		k.at = int32(len(x.levels))
		c, any := x.codeResidual(&k.block, &x.pred[0], best-bits-skip[0]-txs[k.tx])
		c += bits + skip[0] + txs[k.tx]
		if c < best && any {
			best = c
			*out = *k
			mark = len(x.levels)
		} else {
			x.levels = x.levels[:mark]
		}
		if c > last {
			break
		}
		last = c
	}
	return best
}

// energy is the price of the errors of a block without coefficients.
func (x *encWorker) energy(k *block, p *samples) float32 {
	s := float32(0)
	for c := range 3 {
		h := min(c, 1)
		w, n := x.job.visible(k, h, h)
		src, ss := x.source(c, 8*int(k.x), 8*int(k.y))
		s += float32(float32(x.k.SSE(src, ss, p[c][:], 64, 4*w, 4*n)) * x.sc.inv[h])
	}
	return s
}

// codeResidual finds the coefficients of a block with inter prediction and
// appends them to the levels. It returns the cost and if there are any.
func (x *encWorker) codeResidual(k *block, p *samples, limit float32) (cost float32, any bool) {
	var above, left [16]uint8
	for c := range 3 {
		h, tx := min(c, 1), int(k.tx)
		if c > 0 {
			tx = int(k.utx)
		}
		copy(above[:int(unitsWide[k.size])*2>>h], x.around.above[c][2*int(k.x)>>h:])
		copy(left[:], x.around.left[c][2*int(k.y)&15>>h:])
		w, high := x.job.visible(k, h, h)
		tokens := &x.costs.tokens[tx][h][1]
		order := unitOrders[tx][dctDct]
		n := 1 << tx
		for v := 0; v < high; v += n {
			for u := 0; u < w; u += n {
				src, ss := x.source(c, 8*int(k.x)+4*u<<h, 8*int(k.y)+4*v<<h)
				ctx := someSet(above[u:], tx) + someSet(left[v:], tx)
				j, end := x.codeBlock(src, ss, p[c][256*v+4*u:], 64, tx, dctDct, h, ctx, tokens, order)
				nz := uint8(b2i(end > 0))
				any = any || end > 0
				setNZ(above[u:], tx, w-u, nz)
				setNZ(left[v:], tx, high-v, nz)
				if cost += j; cost >= limit {
					return never, any
				}
			}
		}
	}
	return cost, any
}

// codeBlock finds the coefficients of a transform and appends them to the
// levels. It returns the cost and the number up to the last one.
func (x *encWorker) codeBlock(src []uint8, ss int, pred []uint8, ps, tx, kind, plane, ctx int, tokens *[6][6]tokenCost, order []unitStep) (float32, int) {
	energy := float32(fdct.Residual(x.fwd.res[:], src, ss, pred, ps, 4<<tx, 4<<tx))
	sc := x.sc
	step := sc.step[plane][0]
	// No coefficient can be larger than the energy allows.
	if energy < float32(step*step)*0.25 {
		x.levels = append(x.levels, 0)
		return float32(energy*sc.inv[plane]) + tokens[0][ctx].end, 0
	}
	x.fwd.transform(tx, kind)
	n, cost := x.quant.quantize(tokens, order, x.fwd.co[:], plane, ctx, sc)
	x.levels = append(append(x.levels, int16(n)), x.quant.out[:n]...)
	return float32(energy*sc.inv[plane]) + cost, n
}

// commit puts a block into the picture and into what later blocks look at.
func (x *encWorker) commit(k *choice) {
	j := x.job
	y, col := int(k.y), int(k.x)
	x.choices[y&7][col&7] = *k
	at := y*j.cols + col
	b := &j.blocks[at]
	*b = k.block
	b.coded = !b.skip
	w, h := min(int(unitsWide[b.size]), j.cols-col), min(int(unitsHigh[b.size]), j.rows-y)
	for v := range h {
		row := j.grid[at+v*j.cols:][:w]
		for u := range row {
			row[u] = uint32(at)
		}
	}
	if b.skip {
		x.around.clear(b)
	} else {
		x.unpack(b, x.levels[k.at:])
	}
	if b.inter() {
		x.b.inter(b, x.tokens)
	} else {
		x.b.intra(b, x.tokens, x.x0)
	}
}

// unpack turns levels into what the decoder has after reading a block, and
// notes where there are any.
func (x *encWorker) unpack(b *block, levels []int16) {
	a := &x.around
	x.tokens = x.tokens[:0]
	steps := &x.job.quants[b.seg&7]
	x.eachTransform(b, func(c, tx, y, u, w, h int) {
		s := min(c, 1)
		n := int(levels[0])
		x.token(levels[1:1+n], tx, unitOrders[tx][b.kindOf(c, tx, y, u)], &steps[s])
		levels = levels[1+n:]
		nz := uint8(b2i(n > 0))
		setNZ(a.above[c][2*int(b.x)>>s+u:], tx, w-u, nz)
		setNZ(a.left[c][2*int(b.y)&15>>s+y:], tx, h-y, nz)
	})
}

// token appends the coefficients of a transform for the decoder.
func (x *encWorker) token(levels []int16, tx int, order []unitStep, steps *[2]int32) {
	at := len(x.tokens)
	x.tokens = append(x.tokens, 0)
	mask, count := uint32(0), uint32(0)
	step := steps[0]
	half := b2i(tx == tx32)
	for i, v := range levels {
		if v != 0 {
			a := min(max(int32(v), -int32(v))*step>>half, 32767)
			if v < 0 {
				a = -a
			}
			o := uint32(order[i].out)
			mask |= o
			count++
			x.tokens = append(x.tokens, o<<16|uint32(uint16(a)))
		}
		step = steps[1]
	}
	x.tokens[at] = count | mask<<tokenCount
}
