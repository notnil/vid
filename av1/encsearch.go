package av1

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
	refs                  int     // pictures to search in, at most
	keep                  int     // predictions from other pictures to code
	modes                 int     // predictions from around the block to code
	angles                bool    // look between the main directions
	recursive             bool    // try filters for small intra blocks
	splits                int     // how often transforms may be halved
	types                 int     // sets of transform types: 0 for DCT alone
	smallest              int     // level of the smallest blocks
	filters               bool    // try all interpolation filters
	small                 bool    // blocks of 4 samples a side
	settle                float32 // do not divide blocks without coefficients that cost less than this for each sample
	rect                  float32 // code halves if they look better than this part of the whole
	usual                 float32 // do not divide blocks that cost this part of what such blocks do
	strengths             int     // of the directional filter to try
	shapes                bool    // divisions into three or four strips
	overlap               bool    // mix in the motion of neighbors
	margin                float32 // the sum of a transform's coefficients may be this many times the least one
	rivals                float32 // the same for the guessed cost of predictions
	pairs                 float32 // and for that of the pictures in a pair
	few                   int     // do not divide transforms with so few levels
	even                  float32 // nor if no quarter has more than this many times its share of the errors
	narrow                int     // do not code blocks of this level and above whole where the neighbors are much smaller
}

// block64 has rows of 64 samples and room for vector code to read or write on.
type block64 = [64*64 + 64]uint8

var never = float32(math.Inf(1))

// node is the working memory for the regions of one size.
type node struct {
	best    [4]choice
	next    [4]choice
	vectors [7]mv // that the search found, by reference
	used    [7]bool
	saved   edges
	cost    int32 // of the best option for the whole region
}

// edges is a copy of what surrounds a region.
type edges struct {
	bytes [2][12][16]uint8
	ints  [2][4][16]int8
}

// encWorker encodes one row of superblocks at a time.
type encWorker struct {
	tile
	row, col int // of the tile
	b        *builder[uint8]
	k        pel.Kernels
	tune     *tuning
	costs    prices
	p        *surface
	src      *source
	refs     [7]*surface // nil if there is none, or it is the same as another
	enc      *Encoder

	targets []int8
	scales  *[maxSegments]scales
	sc      *scales
	lambda  int32

	parts    [nBlLevels][64]uint8
	choices  [16][16]choice // of the superblock in work, by their first units
	levels   []int16        // for each transform their number, its type, and themselves
	nodes    [nBlLevels]node
	usual    [nBlLevels]float32
	trial    choice
	options  []option
	known    [2][]option // for the halves of a region
	knownAt  [2][3]int
	half     int
	view     [4]block64
	fwd      forwardBuf
	quant    quantScratch
	taper    taper
	unmarked bool // no block of the superblock had coefficients
	guesses  []guess
	cur      cursor
}

func newEncWorker(e *Encoder) *encWorker {
	x := &encWorker{enc: e, b: new(builder[uint8]), k: pel.New(), tune: &e.tune, scales: &e.scales, src: &e.src}
	x.b.unfiltered, x.b.filter.apart = true, true
	x.b.depth, x.b.maxv = 8, 255
	x.b.k = newKernels[uint8](8)
	x.b.inter = new(interSpace[uint8])
	x.d, x.b.d = &e.job, &e.job
	x.tile.left = newEdgeState(64)
	x.taper.cdf = &x.tile.cdf
	return x
}

// superblock chooses how to code a superblock and records it.
func (x *encWorker) superblock() {
	x.levels = x.levels[:0]
	var saved edges
	x.saveEdges(&saved, 16)
	x.region(bl64x64, hasTR, never)
	x.restoreEdges(&saved, 16)
	x.unmarked = true
	x.writeRegion(bl64x64, hasTR)
}

func (x *encWorker) eachEdge(n int, s *edges, copyBytes func(a, b []uint8), copyInts func(a, b []int8)) {
	t := &x.tile
	for i, e := range [2]*edgeState{t.above, t.left} {
		o := t.bx - t.x0
		if i == 1 {
			o = t.by & 31
		}
		b, k := &s.bytes[i], &s.ints[i]
		copyBytes(b[0][:n], e.mode[o:])
		copyBytes(b[1][:n], e.skip[o:])
		copyBytes(b[2][:n], e.lcoef[o:])
		copyBytes(b[3][:n/2], e.ccoef[0][o/2:])
		copyBytes(b[4][:n/2], e.ccoef[1][o/2:])
		copyBytes(b[5][:n/2], e.uvMode[o/2:])
		copyBytes(b[6][:n/2], e.part[o/2:])
		copyBytes(b[7][:n], e.intra[o:])
		copyInts(k[0][:n], e.txIntra[o:])
		copyInts(k[1][:n], e.tx[o:])
		if t.d.h.intra {
			continue
		}
		copyBytes(b[8][:n], e.skipMode[o:])
		copyBytes(b[9][:n], e.join[o:])
		copyBytes(b[10][:n], e.filter[0][o:])
		copyInts(k[2][:n], e.ref[0][o:])
		copyInts(k[3][:n], e.ref[1][o:])
	}
}

// saveEdges copies what surrounds a region of n units a side.
func (x *encWorker) saveEdges(s *edges, n int) {
	x.eachEdge(n, s, func(a, b []uint8) { copy(a, b) }, func(a, b []int8) { copy(a, b) })
}

func (x *encWorker) restoreEdges(s *edges, n int) {
	x.eachEdge(n, s, func(a, b []uint8) { copy(b, a) }, func(a, b []int8) { copy(b, a) })
}

// region codes a square in the cheapest way found and returns the cost in
// bits. It gives up and returns infinity once the cost passes the limit.
func (x *encWorker) region(bl int, edges uint8, limit float32) float32 {
	t, d := &x.tile, x.tile.d
	hsz := 16 >> bl
	fitsH, fitsV := d.bw > t.bx+hsz, d.bh > t.by+hsz
	kids := [4]uint8{hasTR | hasBL, edges & hasTR, hasTR | edges&hasBL, 0}
	n := &x.nodes[bl]
	n.used, n.vectors = [7]bool{}, [7]mv{}
	if !fitsH && !fitsV {
		return x.region(bl+1, kids[0], limit)
	}
	ctx := t.partContext(bl)
	price := func(bp int) float32 {
		if fitsH && fitsV {
			return x.costs.part[bl][ctx][bp]
		}
		return x.costs.edge[b2i(fitsH)][bl][ctx][b2i(bp == partitionSplit)]
	}
	size := 32 >> bl
	x.saveEdges(&n.saved, size)
	x.half, x.knownAt = 0, [2][3]int{{-1}, {-1}}
	bx, by := t.bx, t.by
	best, shape, settled := limit, -1, false
	// The levels of the best way so far are below this mark.
	mark := len(x.levels)
	done := false // it is in the picture
	level := bl8x8 - bl
	// Between neighbors that are far smaller a large block rarely wins.
	narrow := fitsH && fitsV && !d.h.intra && level >= x.tune.narrow && ctx == 3 && (bl == bl64x64 || t.partContext(bl+1) == 3)
	if fitsH && fitsV && !narrow {
		c := price(partitionNone)
		if c += x.unit(&n.best[0], part{0, 0, blockSizes[bl][partitionNone][0], edges}, best-c); c < best {
			best, shape = c, partitionNone
			mark = len(x.levels)
			k := &n.best[0]
			if k.skip && k.inter && c < x.tune.settle*float32(int(64)<<(2*level)) {
				settled = true
			}
			if c < x.tune.usual*x.usual[bl] {
				settled = true
			}
			if level <= x.tune.smallest && (level > 0 || !x.tune.small) {
				settled = true
			}
		}
	}
	// try codes a region as several blocks.
	try := func(bp int) {
		c := price(bp)
		var list [4]part
		parts := splitRegion(list[:0], bl, bp, edges)
		coded := 0
		for i, p := range parts {
			if t.bx, t.by = bx+int(p.x), by+int(p.y); t.bx >= d.bw || t.by >= d.bh {
				continue
			}
			x.half = min(i, 1)
			if len(parts) > 2 {
				x.knownAt[x.half] = [3]int{-1}
			}
			if i > 0 {
				x.commit(&n.next[i-1])
				if a, b := &n.next[0], &x.known[0]; i == 1 && len(*b) > 0 {
					// The second half's vectors were predicted from this one's.
					if o := &(*b)[0]; a.mode != o.mode || a.ref != o.ref || a.mv != o.mv {
						x.knownAt[1] = [3]int{-1}
					}
				}
			}
			p.x, p.y = 0, 0
			if c += x.unit(&n.next[i], p, best-c); c >= best {
				break
			}
			coded = i
		}
		t.bx, t.by = bx, by
		if len(parts) > 1 {
			x.restoreEdges(&n.saved, size)
		}
		if c < best {
			best, shape = c, bp
			n.best = n.next
			for i := coded + 1; i < len(n.best); i++ {
				n.best[i].bs = nBsSizes
			}
			mark = len(x.levels)
		} else {
			x.levels = x.levels[:mark]
		}
	}
	if !narrow && !settled && (level > 0 || x.tune.small || shape < 0) && (x.tune.rect > 0 || shape < 0) {
		for _, bp := range [2]int{partitionH, partitionV} {
			if bp == partitionH && !fitsH || bp == partitionV && !fitsV || shape == partitionNone && n.best[0].skip {
				continue
			}
			x.knownAt = [2][3]int{{-1}, {-1}}
			if two := fitsH && fitsV; two && shape >= 0 && !d.h.intra {
				var list [4]part
				sum := x.price(price(bp) - price(partitionNone))
				for i, p := range splitRegion(list[:0], bl, bp, edges) {
					t.bx, t.by = bx+int(p.x), by+int(p.y)
					p.x, p.y = 0, 0
					sum += x.guessUnit(i, p)
				}
				t.bx, t.by = bx, by
				if float32(sum) >= x.tune.rect*float32(n.cost) {
					continue
				}
			} else if two && d.h.intra && x.tune.rect < 1 {
				continue
			}
			try(bp)
		}
	}
	if x.tune.shapes && level > 0 && fitsH && fitsV && (shape == partitionH || shape == partitionV) {
		more := [3]int{partitionTTopSplit, partitionTBottomSplit, partitionH4}
		if shape == partitionV {
			more = [3]int{partitionTLeftSplit, partitionTRightSplit, partitionV4}
		}
		for _, bp := range more {
			x.knownAt = [2][3]int{{-1}, {-1}}
			try(bp)
		}
	}
	if !settled && level == 0 && (x.tune.small || shape < 0) {
		x.knownAt = [2][3]int{{-1}, {-1}}
		try(partitionSplit)
	}
	if !settled && level > 0 {
		c := price(partitionSplit)
		for i, e := range kids {
			if i&1 != 0 && !fitsH || i&2 != 0 && !fitsV {
				continue
			}
			t.bx, t.by = bx+i&1*hsz, by+i>>1*hsz
			if c += x.region(bl+1, e, best-c); c >= best {
				break
			}
		}
		t.bx, t.by = bx, by
		if shape == partitionNone {
			u := &x.usual[bl]
			if *u == 0 {
				*u = best
			}
			*u += 0.1 * (best - *u)
		}
		if c < best {
			best, shape, done = c, partitionSplit, true
		} else {
			x.levels = x.levels[:mark]
			x.restoreEdges(&n.saved, size)
		}
	}
	if shape < 0 {
		return never
	}
	*x.partAt(bl, bx, by) = uint8(shape)
	if done {
		return best
	}
	for i := range n.best[:] {
		k := &n.best[i]
		if k.bs == nBsSizes {
			break
		}
		t.bx, t.by = int(k.bx), int(k.by)
		x.commit(k)
		if shape == partitionNone {
			break
		}
	}
	t.bx, t.by = bx, by
	t.notePart(bl, shape)
	return best
}

// guessUnit returns how good motion alone is for one half of a region, in sums
// of differences, and makes later blocks see it.
func (x *encWorker) guessUnit(half int, p part) int32 {
	k := &x.trial
	n := x.begin(p)
	x.collectOptions(&n)
	x.known[half] = append(x.known[half][:0], x.options...)
	x.knownAt[half] = [3]int{x.bx, x.by, int(p.bs)}
	o := &x.options[0]
	k.use(o)
	dim := &blockDimensions[p.bs]
	r := refBlock{mv: k.mv, ref: [2]int8{k.ref[0] + 1, k.ref[1] + 1}, bs: k.bs}
	x.setGrid(&r, min(int(dim[0]), x.d.bw-x.bx), min(int(dim[1]), x.d.bh-x.by))
	return o.cost
}

// begin prepares the trial block at the current position.
func (x *encWorker) begin(p part) (n around) {
	k := &x.trial
	*k = choice{}
	dim := &blockDimensions[p.bs]
	k.bx, k.by, k.bs, k.edges = uint16(x.bx), uint16(x.by), p.bs, p.edges
	k.chroma = (dim[0] > 1 || x.bx&1 != 0) && (dim[1] > 1 || x.by&1 != 0)
	k.ref = [2]int8{-1, -1}
	k.tx, k.uvtx = maxTxfmSizeForBs[p.bs][0], maxTxfmSizeForBs[p.bs][layout420]
	k.seg = x.segment(p.bs)
	x.setSegment(k.seg)
	if !x.d.h.intra {
		n = x.lookAround()
	}
	return n
}

// segment returns the segment that a block should have.
func (x *encWorker) segment(size uint8) uint8 {
	if !x.d.h.segEnabled {
		return 0
	}
	dim := &blockDimensions[size]
	w := (x.p.w + 15) >> 4
	x0, y0 := x.bx>>2, x.by>>2
	x1, y1 := min((x.bx+int(dim[0])+3)>>2, w), min((x.by+int(dim[1])+3)>>2, (x.p.h.h+15)>>4)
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
	x.seg = int(seg)
	x.sc = &x.scales[seg&7]
	x.lambda = int32(256*x.sc.lambda + 0.5)
}

// rates are the prices of what blocks say about their coefficients.
type rates struct{ none, some float32 }

func (x *encWorker) rates() (r rates) {
	c := &x.costs.skip[x.above.skip[x.bx-x.x0]+x.left.skip[x.by&31]]
	r.none, r.some = c[1], c[0]
	if x.d.h.segEnabled {
		pred, ctx := x.segmentGuess()
		r.some += x.costs.segment[ctx][foldSegment[pred&7][x.seg&7]]
	}
	return r
}

// option is a way to predict a block from other pictures.
type option struct {
	mode    uint8
	further uint8
	skip    bool // skip mode
	ref     [2]int8
	mv      [2]mv
	bits    float32
	cost    int32 // in sums of differences
}

// use makes a block use an option.
func (k *choice) use(o *option) {
	k.inter = true
	k.mode, k.ref, k.mv, k.further, k.skipMode = o.mode, o.ref, o.mv, o.further, o.skip
	k.join = joinNone
	if o.ref[1] >= 0 {
		k.join = joinAverage
	}
	k.split, k.motion, k.filter = [2]uint16{}, motionSimple, [2]uint8{}
}

// unit finds the best way to code a block at the current position and returns
// the cost, which is infinite if it is above the limit.
func (x *encWorker) unit(out *choice, p part, limit float32) float32 {
	n := x.begin(p)
	r := x.rates()
	if x.d.h.intra {
		return x.intraUnit(out, 0, r, limit)
	}
	dim := &blockDimensions[p.bs]
	area := int32(dim[0]) * int32(dim[1]) * 16
	best := limit
	if h := x.half; x.knownAt[h] == [3]int{x.bx, x.by, int(p.bs)} {
		x.options = append(x.options[:0], x.known[h]...)
	} else {
		x.collectOptions(&n)
	}
	list := x.options
	if dim[0] == dim[1] {
		x.nodes[nodeOf(p.bs)].cost = list[0].cost
	}
	found := false
	mark := len(x.levels)
	at := mark
	for i := range min(x.tune.keep, len(list)) {
		if i > 0 && float32(list[i].cost) > x.tune.rivals*float32(list[0].cost) {
			break
		}
		from := len(x.levels)
		c := x.codeInter(&list[i], &n, r, best, out)
		if c < best {
			best, found = c, true
			x.pack(at, from)
			out.at = int32(at)
			mark = len(x.levels)
		} else {
			x.levels = x.levels[:mark]
		}
	}
	// Prediction from around the block, if the others leave a lot.
	if !found || !out.skip && list[0].cost > area {
		base := x.costs.inter[n.intra()][0]
		if x.d.h.skipMode && min(dim[0], dim[1]) > 1 {
			base += x.skipModeCosts()[0]
		}
		x.begin(p)
		if float32(x.guessIntra()) < 1.125*float32(list[0].cost) {
			from := len(x.levels)
			if c := x.intraUnit(out, base, r, best); c < best {
				best, found = c, true
				x.pack(at, from)
				out.at = int32(at)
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

// pack removes the levels between at and from.
func (x *encWorker) pack(at, from int) {
	if from > at {
		x.levels = x.levels[:at+copy(x.levels[at:], x.levels[from:])]
	}
}

// nodeOf returns the level of the smallest square region around a block.
func nodeOf(bs uint8) int {
	dim := &blockDimensions[bs]
	return 5 - max(int(max(dim[2], dim[3])), 1)
}

func (x *encWorker) skipModeCosts() *[2]float32 {
	return &x.costs.skipMode[x.above.skipMode[x.bx-x.x0]+x.left.skipMode[x.by&31]]
}

// refBits prices the choice of references.
func (x *encWorker) refBits(r [2]int8, n *around) float32 {
	c := &x.costs
	if r[1] < 0 {
		if r[0] >= 4 {
			s := c.ref[0][n.backward()][1] + c.ref[1][n.alt()][b2i(r[0] == 6)]
			if r[0] < 6 {
				s += c.ref[5][n.backOrAlt2()][b2i(r[0] == 5)]
			}
			return s
		}
		s := c.ref[0][n.backward()][0] + c.ref[2][n.lastOrGold()][b2i(r[0] >= 2)]
		if r[0] >= 2 {
			return s + c.ref[4][n.last3OrGold()][b2i(r[0] == 3)]
		}
		return s + c.ref[3][n.lastOrLast2()][r[0]&1]
	}
	if r[0] < 4 && r[1] >= 4 {
		s := c.direction[n.direction()][1] + c.fwd[0][n.lastOrGold()][b2i(r[0] >= 2)]
		if r[0] >= 2 {
			s += c.fwd[2][n.last3OrGold()][b2i(r[0] == 3)]
		} else {
			s += c.fwd[1][n.lastOrLast2()][r[0]&1]
		}
		s += c.bwd[0][n.alt()][b2i(r[1] == 6)]
		if r[1] < 6 {
			s += c.bwd[1][n.backOrAlt2()][b2i(r[1] == 5)]
		}
		return s
	}
	s := c.direction[n.direction()][0] + c.uni[0][n.backward()][b2i(r[0] >= 4)]
	if r[0] < 4 {
		s += c.uni[1][n.lastPair()][b2i(r[1] > 1)]
		if r[1] > 1 {
			s += c.uni[2][n.last3OrGold()][b2i(r[1] == 3)]
		}
	}
	return s
}

// furtherBits prices the use of one of n candidates.
func (x *encWorker) furtherBits(from, n, at int) (s float32) {
	for i := from; i < from+2 && n > i+1; i++ {
		s += x.costs.further[x.stack.furtherContext(i)][b2i(at > i)]
		if at == i {
			break
		}
	}
	return s
}

// collectOptions lists ways to predict a block, the best first.
func (x *encWorker) collectOptions(around *around) {
	t, h, k := &x.tile, x.d.h, &x.trial
	c := &x.costs
	x.options = x.options[:0]
	size := k.bs
	dim := &blockDimensions[size]
	b := area{4 * x.bx, 4 * x.by, 4 * int(dim[0]), 4 * int(dim[1])}
	src, ss := x.source(0, b.x, b.y)
	square := b.w == b.h && b.w > 4
	small := min(b.w, b.h) == 4
	at := nodeOf(size)
	n := &x.nodes[at]
	up := n
	if square && b.w < 64 {
		up = &x.nodes[at-1]
	}
	limited := up != n && up.used != [7]bool{}
	base := c.inter[around.intra()][1]
	if h.skipMode && !small {
		base += x.skipModeCosts()[0]
	}
	var one, two float32
	pairs := h.compound && !small
	if pairs {
		p := &c.pair[around.pair()]
		one, two = p[0], p[1]
	}
	add := func(o option) {
		for i := range x.options {
			if q := &x.options[i]; q.ref == o.ref && q.mv == o.mv && !q.skip && !o.skip {
				if o.bits < q.bits {
					q.cost += x.price(o.bits) - x.price(q.bits)
					q.bits, q.mode, q.further = o.bits, o.mode, o.further
				}
				return
			}
		}
		p, stride := x.at(&x.view[0], x.surfaceOf(o.ref[0]), b, x.limitMV(b, o.mv[0]))
		if o.ref[1] >= 0 {
			q, qs := x.at(&x.view[1], x.surfaceOf(o.ref[1]), b, x.limitMV(b, o.mv[1]))
			x.k.Average(x.view[2][:], 64, p, stride, q, qs, b.w, b.h)
			p, stride = x.view[2][:], 64
		}
		o.cost = x.k.SATD(src, ss, p, stride, b.w, b.h) + x.price(o.bits)
		x.options = append(x.options, o)
	}
	var fresh [7]mv
	var known [7]bool
	var score [7]int32
	searched := 0
	for _, r := range x.enc.refOrder[:x.enc.refCount] {
		if limited && !up.used[r] || searched >= x.tune.refs {
			continue
		}
		searched++
		ref := [2]int8{r, -1}
		bits := base + one + x.refBits(ref, around)
		count, ctx := t.findMVs([2]int8{r + 1, -1}, int(size), k.edges)
		s := &t.stack
		isNew, isGlobal, isNear := &c.isNew[ctx&7], &c.isGlobal[ctx>>3&1], &c.isNear[ctx>>4]
		first := len(x.options)
		near := s.c[0].mv[0]
		h.round(&near)
		add(option{mode: modeNearest, ref: ref, mv: [2]mv{near}, bits: bits + isNew[1] + isGlobal[1] + isNear[0]})
		for i := 1; i < min(max(count, 2), 4); i++ {
			v := s.c[i].mv[0]
			if i < 2 {
				h.round(&v)
			}
			add(option{mode: modeNear, further: uint8(i), ref: ref, mv: [2]mv{v},
				bits: bits + isNew[1] + isGlobal[1] + isNear[1] + x.furtherBits(1, count, i)})
		}
		add(option{mode: modeGlobal, ref: ref, bits: bits + isNew[1] + isGlobal[0]})
		var m [10]mv
		list := append(m[:0], s.c[1].mv[0], mv{})
		if up != n || !square {
			list = append(list, up.vectors[r])
		}
		list = append(list, x.enc.hint(r, b.x>>4, b.y>>4), x.enc.hint(r, min(b.x+b.w/2, x.p.w-1)>>4, min(b.y+b.h/2, x.p.h.h-1)>>4))
		v, _ := x.search(x.refs[r], b, near, list, h.fineMV)
		if square {
			n.vectors[r] = v
		}
		fresh[r], known[r] = v, true
		cost, which := never, 0
		for i := range max(min(count, 3), 1) {
			pred := s.c[i].mv[0]
			if count <= 1 {
				h.round(&pred)
			}
			if j := x.furtherBits(0, count, i) + c.difference(v, pred, h.fineMV); j < cost {
				cost, which = j, i
			}
		}
		add(option{mode: modeNew, further: uint8(which), ref: ref, mv: [2]mv{v}, bits: bits + isNew[0] + cost})
		score[r] = math.MaxInt32
		for i := first; i < len(x.options); i++ {
			score[r] = min(score[r], x.options[i].cost)
		}
	}
	if pairs {
		best := int32(math.MaxInt32)
		for r, ok := range known {
			if ok {
				best = min(best, score[r])
			}
		}
		most := x.tune.pairs * float32(best)
		for a := int8(0); a < 5; a++ {
			for z := a + 1; z < 7; z++ {
				if !known[a] || !known[z] || !(a < 4 && z >= 4 || a == 0 || a == 4 && z == 6) || float32(max(score[a], score[z])) > most {
					continue
				}
				x.pairOptions([2]int8{a, z}, [2]mv{fresh[a], fresh[z]}, base+two, around, add)
			}
		}
		if r := h.skipRefs; h.skipMode {
			t.findMVs([2]int8{r[0] + 1, r[1] + 1}, int(size), k.edges)
			v := t.stack.c[0].mv
			h.round(&v[0])
			h.round(&v[1])
			add(option{skip: true, ref: r, mv: v, bits: x.skipModeCosts()[1]})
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
		n.used = [7]bool{}
		for i := range min(2, len(x.options)) {
			for _, r := range x.options[i].ref {
				if r >= 0 {
					n.used[r] = true
				}
			}
		}
	}
}

// pairOptions adds the ways to predict a block from two pictures.
func (x *encWorker) pairOptions(ref [2]int8, fresh [2]mv, bits float32, around *around, add func(option)) {
	t, h, c := &x.tile, x.d.h, &x.costs
	bits += x.refBits(ref, around)
	if x.d.s.jointComp {
		bits += c.average[t.averageContext(ref, around)][1]
	}
	count, ctx := t.findMVs([2]int8{ref[0] + 1, ref[1] + 1}, int(x.trial.bs), x.trial.edges)
	modes := &c.pairModes[ctx&7]
	s := &t.stack
	lower := func(m [2]mv) [2]mv {
		h.round(&m[0])
		h.round(&m[1])
		return m
	}
	nearest := lower(s.c[0].mv)
	add(option{mode: 0, ref: ref, mv: nearest, bits: bits + modes[0]})
	for i := 1; i < min(max(count, 2), 4); i++ {
		j := x.furtherBits(1, count, i)
		near := lower(s.c[i].mv)
		add(option{mode: 1, further: uint8(i), ref: ref, mv: near, bits: bits + modes[1] + j})
		if i == 1 {
			add(option{mode: 4, further: uint8(i), ref: ref, mv: [2]mv{near[0], fresh[1]},
				bits: bits + modes[4] + j + c.difference(fresh[1], s.c[i].mv[1], h.fineMV)})
			add(option{mode: 5, further: uint8(i), ref: ref, mv: [2]mv{fresh[0], near[1]},
				bits: bits + modes[5] + j + c.difference(fresh[0], s.c[i].mv[0], h.fineMV)})
		}
	}
	add(option{mode: 2, ref: ref, mv: [2]mv{nearest[0], fresh[1]}, bits: bits + modes[2] + c.difference(fresh[1], s.c[0].mv[1], h.fineMV)})
	add(option{mode: 3, ref: ref, mv: [2]mv{fresh[0], nearest[1]}, bits: bits + modes[3] + c.difference(fresh[0], s.c[0].mv[0], h.fineMV)})
	add(option{mode: pairGlobal, ref: ref, bits: bits + modes[pairGlobal]})
	cost, which := never, 0
	for i := range max(min(count, 3), 1) {
		m := &s.c[i].mv
		if j := x.furtherBits(0, count, i) + c.difference(fresh[0], m[0], h.fineMV) + c.difference(fresh[1], m[1], h.fineMV); j < cost {
			cost, which = j, i
		}
	}
	add(option{mode: pairNew, further: uint8(which), ref: ref, mv: fresh, bits: bits + modes[pairNew] + cost})
}

// surfaceOf returns the picture of a reference.
func (x *encWorker) surfaceOf(r int8) *surface { return x.enc.refs[r&7] }

// predictLuma predicts the luma of a block without its neighbors.
func (x *encWorker) predictLuma(k *block, dst []uint8) {
	dim := &blockDimensions[k.bs]
	px, py, w, h := 4*int(k.bx), 4*int(k.by), 4*int(dim[0]), 4*int(dim[1])
	if k.join == joinNone {
		x.b.move(target[uint8]{dst: dst, stride: 64}, 0, px, py, w, h, int(k.ref[0]), k.mv[0], k.filter)
		return
	}
	in := x.b.inter
	for i := range 2 {
		x.b.move(target[uint8]{pair: in.pair[i][:]}, 0, px, py, w, h, int(k.ref[i]), k.mv[i], k.filter)
	}
	x.b.k.average(dst, 64, in.pair[0][:w*h], in.pair[1][:w*h], w, h, 8)
}

// codeInter codes a block with a prediction from other pictures. It returns
// the cost and leaves the block in out if that is below the limit.
func (x *encWorker) codeInter(o *option, n *around, r rates, limit float32, out *choice) float32 {
	k := &x.trial
	k.use(o)
	bits := o.bits
	dim := &blockDimensions[k.bs]
	w, high := 4*int(dim[0]), 4*int(dim[1])
	small := min(w, high) == 4
	fractions := x.d.h.filter == filterSwitchable && !o.skip && (!k.global() || small)
	src, ss := x.source(0, x.bx*4, x.by*4)
	if fractions {
		costs := &x.costs.filter[n.filter(k.join != joinNone, 0, k.ref[0])]
		moves := (o.mv[0].x|o.mv[0].y|o.mv[1].x|o.mv[1].y)&7 != 0
		if moves && x.tune.filters {
			best, at := int32(math.MaxInt32), uint8(0)
			for f := range uint8(3) {
				k.filter = [2]uint8{f, f}
				x.predictLuma(&k.block, x.view[1][:])
				if c := x.k.SATD(src, ss, x.view[1][:], 64, w, high) + x.price(costs[f]); c < best {
					best, at = c, f
				}
			}
			k.filter = [2]uint8{at, at}
		} else if !moves {
			for f, c := range costs {
				if c < costs[k.filter[0]] {
					k.filter = [2]uint8{uint8(f), uint8(f)}
				}
			}
		}
		bits += costs[k.filter[0]&3]
	}
	kinds := 0
	if k.join == joinNone {
		kinds, _ = x.motionKinds(&k.block, n)
	}
	motion := [3]float32{}
	switch kinds {
	case 1:
		motion = [3]float32{x.costs.overlap[k.bs][0], x.costs.overlap[k.bs][1]}
	case 2:
		motion = x.costs.motion[k.bs]
	}
	x.b.predictInter(&x.cur, &k.block)
	if kinds > 0 && x.tune.overlap {
		pic, stride := x.sample(0, x.bx, x.by)
		plain := x.k.SATD(src, ss, pic, stride, w, high) + x.price(motion[0])
		k.motion = motionOverlapped
		x.b.predictInter(&x.cur, &k.block)
		if x.k.SATD(src, ss, pic, stride, w, high)+x.price(motion[1]) >= plain {
			k.motion = motionSimple
			x.b.predictInter(&x.cur, &k.block)
		}
	}
	bits += motion[k.motion]
	best := limit
	plain := x.energy(&k.block) + bits
	if !o.skip {
		plain += r.none
	}
	if plain < best {
		best = plain
		k.skip = true
		k.split = [2]uint16{}
		*out = *k
	}
	if o.skip {
		return best
	}
	k.skip = false
	k.at = int32(len(x.levels))
	c, any := x.codeResidual(k, best-bits-r.some)
	if c += bits + r.some; c < best && any {
		best = c
		*out = *k
	} else {
		x.levels = x.levels[:k.at]
	}
	return best
}

// sample returns the samples of the picture from a position in units of four
// samples.
func (x *encWorker) sample(p, x4, y4 int) ([]uint8, int) {
	st := x.p.stride[p]
	return x.p.p8[p][4*y4*st+4*x4:], st
}

// energy is the price of the errors of the prediction in the picture.
func (x *encWorker) energy(k *block) float32 {
	dim := &blockDimensions[k.bs]
	w4, h4 := min(int(dim[0]), x.d.bw-x.bx), min(int(dim[1]), x.d.bh-x.by)
	src, ss := x.source(0, 4*x.bx, 4*x.by)
	dst, st := x.sample(0, x.bx, x.by)
	s := float32(float32(x.k.SSE(src, ss, dst, st, 4*w4, 4*h4)) * x.sc.inv[0])
	if k.chroma {
		for p := 1; p < 3; p++ {
			dst, st := x.sample(p, x.bx>>1, x.by>>1)
			src, ss := x.source(p, 8*(x.bx>>1), 8*(x.by>>1))
			s += float32(float32(x.k.SSE(src, ss, dst, st, 4*((w4+1)>>1), 4*((h4+1)>>1))) * x.sc.inv[1])
		}
	}
	return s
}

// levelsAround is a copy of the contexts for coefficients around a block.
type levelsAround struct{ above, left [16]uint8 }

func (a *levelsAround) set(tx, u, v, w4, h4 int, c uint8) {
	td := &txDims[tx]
	fill(a.above[u:min(u+int(td.w), w4)], c)
	fill(a.left[v:min(v+int(td.h), h4)], c)
}

// treeWork is the state while the transforms of a block are chosen.
type treeWork struct {
	around levelsAround
	txw    [16]int8
	txh    [16]int8
	w4, h4 int
	any    bool
}

// codeResidual finds the coefficients of a block with inter prediction, which
// is in the picture, and appends them to the levels. It returns the cost and
// if there are any.
func (x *encWorker) codeResidual(k *choice, limit float32) (cost float32, any bool) {
	t := &x.tile
	dim := &blockDimensions[k.bs]
	bw4, bh4 := int(dim[0]), int(dim[1])
	ax, ly := t.bx-t.x0, t.by&31
	w := &treeWork{w4: min(bw4, x.d.bw-t.bx), h4: min(bh4, x.d.bh-t.by)}
	copy(w.around.above[:bw4], t.above.lcoef[ax:])
	copy(w.around.left[:bh4], t.left.lcoef[ly:])
	copy(w.txw[:bw4], t.above.tx[ax:])
	copy(w.txh[:bh4], t.left.tx[ly:])
	k.split = [2]uint16{}
	if cost = x.codeTree(k, w, int(k.tx), 0, 0, 0, 0, 0, limit); cost >= limit {
		return never, w.any
	}
	if !k.chroma {
		return cost, w.any
	}
	tx := int(k.uvtx)
	td := &txDims[tx]
	typ := uvInterType(td, int(t.txTypes[ly*32+t.bx&31]))
	cw4, ch4 := (w.w4+1)>>1, (w.h4+1)>>1
	for p := 1; p < 3; p++ {
		var a levelsAround
		copy(a.above[:(bw4+1)>>1], t.above.ccoef[p-1][ax>>1:])
		copy(a.left[:(bh4+1)>>1], t.left.ccoef[p-1][ly>>1:])
		for v := 0; v < ch4; v += int(td.h) {
			for u := 0; u < cw4; u += int(td.w) {
				if u|v != 0 {
					typ = uvInterType(td, int(t.txTypes[(ly+2*v)*32+t.bx&31+2*u]))
				}
				j, n := x.codeTx(k, tx, p, u, v, a.above[u:], a.left[v:], typ)
				a.set(tx, u, v, cw4, ch4, x.lastContext(n))
				w.any = w.any || n > 0
				if cost += j; cost >= limit {
					return never, w.any
				}
			}
		}
	}
	return cost, w.any
}

// lastContext returns the context that the n levels at the end leave.
func (x *encWorker) lastContext(n int) uint8 { return levelContext(x.levels[len(x.levels)-n:]) }

// codeTree chooses how to divide a transform of luma at u, v within a block,
// and codes it.
func (x *encWorker) codeTree(k *choice, w *treeWork, tx, depth, u, v, xo, yo int, limit float32) float32 {
	t := &x.tile
	td := &txDims[tx]
	tw, th := int(td.w), int(td.h)
	at := len(x.levels)
	var split *[2]float32
	whole := float32(0)
	if depth < 2 && tx > tx4x4 {
		c := b2i(w.txw[u] < int8(td.lw)) + b2i(w.txh[v] < int8(td.lh))
		split = &x.costs.txSplit[2*(tx64x64-int(td.max))-depth][c]
		whole = split[0]
	}
	before := *w
	cost, n := x.codeTx(k, tx, 0, u, v, w.around.above[u:], w.around.left[v:], -1)
	cost += whole
	typ := x.levels[at+1]
	w.around.set(tx, u, v, w.w4, w.h4, x.lastContext(n))
	w.any = w.any || n > 0
	fill(w.txw[u:u+tw], int8(td.lw))
	fill(w.txh[v:v+th], int8(td.lh))
	ly := t.by & 31
	divide := split != nil && n > x.tune.few && depth < x.tune.splits
	if divide && x.tune.even > 0 {
		src, ss := x.source(0, 4*x.bx+4*u, 4*x.by+4*v)
		pred, ps := x.sample(0, x.bx+u, x.by+v)
		divide = !x.k.Even(src, ss, pred, ps, 4*tw, 4*th, x.tune.even)
	}
	if divide {
		after := *w
		*w = before
		from := len(x.levels)
		k.split[depth] |= 1 << (yo*4 + xo)
		c := split[1]
		sub := &txDims[td.sub]
		sw, sh := int(sub.w), int(sub.h)
		most := min(cost, limit)
	parts:
		for j := 0; j <= b2i(th >= tw); j++ {
			for i := 0; i <= b2i(tw >= th); i++ {
				if u+i*sw < w.w4 && v+j*sh < w.h4 {
					if c += x.codeTree(k, w, int(td.sub), depth+1, u+i*sw, v+j*sh, 2*xo+i, 2*yo+j, most-c); c >= most {
						break parts
					}
				}
			}
		}
		if td.max <= tx8x8 {
			fill(w.txw[u:u+tw], tx4x4)
			fill(w.txh[v:v+th], tx4x4)
		}
		if c < most {
			x.pack(at, from)
			return c
		}
		k.split[depth] &^= 1 << (yo*4 + xo)
		if depth == 0 {
			k.split[1] = 0
		}
		*w = after
		x.levels = x.levels[:from]
	}
	for j := range th {
		fill(t.txTypes[(ly+v+j)*32+t.bx&31+u:][:tw], uint8(typ))
	}
	return cost
}

// Transform types to try, by effort.
var (
	interTypes = [4][]uint8{
		{dctDct}, {dctDct, adstAdst, flipadstFlipadst, adstFlipadst, flipadstAdst},
		{dctDct, adstAdst, flipadstFlipadst, adstFlipadst, flipadstAdst, adstDct, dctAdst, flipadstDct, dctFlipadst},
		{dctDct, adstAdst, flipadstFlipadst, adstFlipadst, flipadstAdst, adstDct, dctAdst, flipadstDct, dctFlipadst, idtx},
	}
	intraTypes = [4][]uint8{{dctDct}, {dctDct, adstAdst}, {dctDct, adstAdst, adstDct, dctAdst}, {dctDct, adstAdst, adstDct, dctAdst, idtx}}
	bigTypes   = [2][]uint8{{dctDct}, {dctDct, idtx}}
)

// codeTx finds the coefficients of a transform and appends them to the levels.
// The prediction is in the picture. typ is -1 if it is free. It returns the cost
// and the number of levels up to the last one.
func (x *encWorker) codeTx(k *choice, tx, p, u, v int, a, l []uint8, typ int) (float32, int) {
	d := &txDims[tx]
	w, h := 4*int(d.w), 4*int(d.h)
	s := min(p, 1)
	src, ss := x.source(p, 8*(x.bx>>s)>>(1-s)+4*u<<s, 8*(x.by>>s)>>(1-s)+4*v<<s)
	pred, ps := x.sample(p, x.bx>>s+u, x.by>>s+v)
	sc := x.sc
	skip := skipContext(d, int(k.bs), a, l, p > 0, 1, 1)
	energy := float32(fdct.Residual(x.fwd.res[:], src, ss, pred, ps, w, h))
	lost := float32(energy * sc.inv[s])
	// No coefficient can be larger than the energy allows.
	if energy < float32(sc.step[p][0]*sc.step[p][0])*0.25 {
		x.levels = append(x.levels, 0, dctDct)
		return lost + x.costs.empty[d.ctx][skip][1], 0
	}
	dc := dcSignContext(d, a, l)
	x.fwd.done = [4]bool{}
	if typ >= 0 {
		x.fwd.transform(tx, typ)
		n, cost := x.quant.quantize(x.fwd.co[typ][:], sc, &x.costs, tx, p, skip, dc, 0)
		x.levels = append(append(x.levels, int16(n), int16(typ)), x.quant.out[:n]...)
		return lost + cost, n
	}
	var types []uint8
	var costs *[nTxTypes]float32
	switch {
	case int(d.max)+b2i(!k.inter) >= tx64x64:
		types = bigTypes[0]
	case !k.inter:
		types = intraTypes[x.tune.types]
		mode := k.yMode
		if mode == filterPred {
			mode = filterModeToYMode[k.yAngle]
		}
		if d.min == tx16x16 {
			costs = &x.costs.types5[d.min][mode]
		} else {
			costs = &x.costs.types7[d.min][mode]
		}
	case d.max == tx32x32:
		types = bigTypes[b2i(x.tune.types > 2)]
		c := &x.costs.types2[d.min]
		costs = &[nTxTypes]float32{dctDct: c[1], idtx: c[0]}
	default:
		types = interTypes[x.tune.types]
		costs = &x.costs.types16[d.min&1]
		if d.min == tx16x16 {
			costs = &x.costs.types12
		}
	}
	extra := func(typ uint8) float32 {
		if costs == nil {
			return 0
		}
		return costs[typ&15]
	}
	at := len(x.levels)
	x.fwd.transform(tx, dctDct)
	n, best := x.quant.quantize(x.fwd.co[dctDct][:], sc, &x.costs, tx, p, skip, dc, extra(dctDct))
	x.levels = append(append(x.levels, int16(n), dctDct), x.quant.out[:n]...)
	if len(types) == 1 || n == 0 && lost < 4 {
		return lost + best, n
	}
	// Compact spectra have small sums. Price only those.
	var norms [nTxTypes]float32
	area := min(w, 32) * min(h, 32)
	least := fdct.Norm(x.fwd.co[dctDct][:area])
	for _, typ := range types[1:] {
		x.fwd.transform(tx, int(typ))
		norms[typ] = fdct.Norm(x.fwd.co[typ][:area])
		least = min(least, norms[typ])
	}
	for _, typ := range types[1:] {
		if norms[typ] > float32(least*x.tune.margin) {
			continue
		}
		if m, c := x.quant.quantize(x.fwd.co[typ][:], sc, &x.costs, tx, p, skip, dc, extra(typ)); c < best && m > 0 {
			best, n = c, m
			x.levels = append(append(x.levels[:at], int16(n), int16(typ)), x.quant.out[:n]...)
		}
	}
	return lost + best, n
}

// commit puts a block into the picture and into what later blocks look at.
func (x *encWorker) commit(k *choice) {
	t, d := &x.tile, x.tile.d
	b := &k.block
	bx, by := t.bx, t.by
	t.bx, t.by = int(b.bx), int(b.by)
	x.choices[t.by&15][t.bx&15] = *k
	dim := &blockDimensions[b.bs]
	w4, h4 := min(int(dim[0]), d.bw-t.bx), min(int(dim[1]), d.bh-t.by)
	x.seg = int(k.seg)
	if d.h.segEnabled {
		if b.skip {
			x.seg, _ = t.segmentGuess()
		}
		t.setSegments(uint8(x.seg), w4, h4)
	}
	o := &t.out
	o.tx, o.coef, o.warps = o.tx[:0], o.coef[:0], o.warps[:0]
	if b.skip {
		t.clearContexts(b)
	} else {
		levels := x.levels[k.at:]
		each := d.eachIntra
		if b.inter {
			each = d.eachCopied
		}
		each(b, w4, h4, func(tx, p, u, y int) {
			n := int(levels[0])
			lv := levels[2 : 2+n]
			at := len(o.coef)
			o.coef = unquantize(o.coef, lv, tx, &t.dq[x.seg&7][p])
			o.tx = append(o.tx, txBlock{n: uint16(len(o.coef) - at), typ: uint8(levels[1])})
			a, l, w, h := t.contextsAt(tx, p, u, y, w4, h4)
			c := levelContext(lv)
			fill(a[:w], c)
			fill(l[:h], c)
			levels = levels[2+n:]
		})
	}
	x.cur = cursor{o: o}
	if b.inter {
		x.b.interBlock(&x.cur, b)
		x.noteSplits(b)
		t.noteInter(b)
	} else {
		x.b.block(&x.cur, b)
		t.noteIntra(b)
	}
	t.note(b)
	t.bx, t.by = bx, by
}
