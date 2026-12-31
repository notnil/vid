package av1

import (
	"math"
	"runtime"
	"slices"

	"github.com/notnil/vid/internal/par"
)

// job decodes one frame at a time: first all symbols, after which the next
// frame can begin, then the samples.
type job struct {
	s       *seqHeader
	h       *frameHeader
	data    []byte   // of all tiles
	parts   [][]byte // the data by tile
	p       *picture
	refs    [7]*picture
	prev    *picture // the one whose state this frame continues
	workers int

	sx, sy   int // chroma subsampling
	layout   int
	bw, bh   int // size in units of four samples, rounded up to eight samples
	sbStep   int // superblock size in the same units
	w64, h64 int
	maxv     int

	tiles []*tile
	first cdfs // the distributions that tiles begin with

	cdefIdx  []int8  // for each 64x64, nil without CDEF
	coded    []bool  // 8x8 blocks with residual, nil without CDEF
	segs     []uint8 // of this frame
	lastSegs []uint8
	restore  bool
	lr       [3]lrPlane

	grid      []refBlock // of units of four samples
	motion    motionRefs
	projected []temporal
	scales    [7]scale
	warps     [7]warp // the global ones; typ is warpNone if they do not apply
	weights   [7][7]uint8

	lf      [2][]uint8 // transform edges of luma and chroma
	lvl     [][4]uint8 // filter level of each 4x4 when they vary
	flatLvl [4]uint8   // filter level of every block otherwise
	lim     [64]limits
	mem     struct { // what the slices above use
		cdefIdx []int8
		coded   []bool
		lf      [2][]uint8
		lvl     [][4]uint8
	}

	b8  *builder[uint8]
	b16 *builder[uint16]
}

func resize[T any](s []T, n int) []T { return slices.Grow(s[:0], n)[:n] }

func (d *job) planes() int { return d.p.planes() }

func (d *job) run() {
	ok := d.prepare()
	if ok {
		par.Each(len(d.parts), d.workers, func(i int) { d.tiles[i].parse(d.parts[i]) })
		for i := range d.parts {
			ok = ok && !d.tiles[i].broken
		}
	}
	d.publish(ok)
	// The frame that waited for this goes first: only one frame at a time can
	// be parsed, while samples can be made for several.
	runtime.Gosched()
	if !ok {
		d.p.damaged.Store(true)
	}
	if d.s.bitDepth > 8 {
		if d.b16 == nil {
			d.b16 = new(builder[uint16])
		}
		d.b16.build(d)
	} else {
		if d.b8 == nil {
			d.b8 = new(builder[uint8])
		}
		d.b8.build(d)
	}
	d.p.Advance(math.MaxInt32)
	for _, r := range d.refs {
		if r != nil {
			<-r.done
			d.p.suspect = d.p.suspect || r.suspect || r.damaged.Load()
		}
	}
	close(d.p.done)
	for i, r := range d.refs {
		if r != nil {
			r.release()
			d.refs[i] = nil
		}
	}
	d.p.release()
	d.p, d.prev = nil, nil
}

// prepare waits for what the frame continues from.
func (d *job) prepare() bool {
	s, h := d.s, d.h
	d.sx, d.sy, d.layout = s.subX, s.subY, s.layout()
	d.bw, d.bh = (h.w+7)>>3<<1, (h.h+7)>>3<<1
	d.sbStep = 16 << b2i(s.sb128)
	d.w64, d.h64 = (d.bw+15)>>4, (d.bh+15)>>4
	d.maxv = 1<<s.bitDepth - 1
	units := d.bw * d.bh

	// Blocks that copy from an intra frame look for vectors as well, but not
	// among those of an earlier frame.
	d.motion.project = nil
	if !h.intra {
		for i, r := range d.refs {
			if h.refMVs {
				<-r.moved
			}
			d.scales[i].set(r, h.w, h.h)
			d.warps[i] = h.global[i]
			if g := &d.warps[i]; g.typ <= warpMove || h.intMV || d.scales[i].on || !g.shear() {
				g.typ = warpNone
			}
		}
		d.prepareMotion()
		if s.refMVs {
			d.p.motion = motionPool.Get(units >> 2)
		}
		if h.compound {
			d.prepareWeights()
		}
	}
	if !h.intra || h.intrabc {
		if len(d.grid) != units {
			d.grid = resize(d.grid, units)
			// Damaged data can make a tile look at units that it has not read.
			clear(d.grid)
		}
	}

	d.cdefIdx, d.coded = nil, nil
	if h.cdefDamping > 0 && (h.cdefBits > 0 || h.cdefY[0]|h.cdefUV[0] != 0) {
		d.mem.cdefIdx = resize(d.mem.cdefIdx, d.w64*d.h64)
		d.mem.coded = resize(d.mem.coded, units>>2)
		d.cdefIdx, d.coded = d.mem.cdefIdx, d.mem.coded
		fill(d.cdefIdx, -1)
		clear(d.coded)
	}
	d.restore = false
	for p := range d.planes() {
		if h.lrType[p] == restoreNone {
			continue
		}
		d.restore = true
		sx, sy := subOf(p, d.sx), subOf(p, d.sy)
		u := h.lrUnit[p]
		n := func(v int) int { return max(1, (v+1<<u>>1)>>u) }
		g := &d.lr[p]
		g.cols, g.rows = n((h.upW+sx)>>sx), n((h.h+sy)>>sy)
		g.units = resize(g.units, g.cols*g.rows)
		clear(g.units)
	}
	d.lf, d.lvl = [2][]uint8{}, nil
	if h.lfLevel[0]|h.lfLevel[1] != 0 {
		for i, n := range [2]int{units, d.bw >> d.sx * (d.bh >> d.sy)} {
			if i < d.planes() {
				d.mem.lf[i] = resize(d.mem.lf[i], n)
				d.lf[i] = d.mem.lf[i]
			}
		}
		vary := h.deltaLF
		for i := range h.seg {
			vary = vary || h.seg[i].lf != [4]int{}
		}
		if h.lfDelta && !h.intra {
			for r := 1; r < 8; r++ {
				vary = vary || h.refDelta[r] != h.refDelta[0]
			}
			vary = vary || h.modeDelta != [2]int{}
		}
		if vary {
			d.mem.lvl = resize(d.mem.lvl, units)
			d.lvl = d.mem.lvl
		}
		for i := range d.lim {
			d.lim[i] = limitsOf(i, h.sharpness, s.bitDepth)
		}
	}

	// Last what waits for the frame that this one continues: everything up to
	// publish happens for one frame after the other.
	if d.prev != nil {
		<-d.prev.parsed
		d.first = *d.prev.cdf
	} else {
		d.first.init(h.qidx)
	}
	d.lastSegs = nil
	if h.segEnabled {
		var last *segmentMap
		if q := d.prev; q != nil && (q.h.w+7)>>3<<1 == d.bw && (q.h.h+7)>>3<<1 == d.bh {
			last = q.segs
		}
		if last != nil {
			d.lastSegs = last.of
		}
		if h.segUpdate {
			d.p.segs = newSegmentMap(units)
			d.segs = d.p.segs.of
		} else if last != nil {
			last.users.Add(1)
			d.p.segs = last
		}
	}

	for len(d.tiles) < len(d.parts) {
		d.tiles = append(d.tiles, new(tile))
	}
	for i := range d.parts {
		d.tiles[i].start(d, i)
	}
	if d.lf[0] != nil && len(d.parts) > 0 {
		d.flatLvl = d.tiles[0].lvl[0][0][0]
	}
	return true
}

// prepareWeights finds how much each picture of a pair counts, by their
// distance in time.
func (d *job) prepareWeights() {
	dist := func(i int) int { return min(abs(d.s.distance(d.p.refHints[i], d.h.hint)), 31) }
	for i := range 7 {
		for j := i + 1; j < 7; j++ {
			d1, d0 := dist(i), dist(j)
			k := 0
			for ; k < 3; k++ {
				c := 2*k + 3
				if d0 > d1 && d0*2 < d1*c || d0 <= d1 && d0*c > d1*2 {
					break
				}
			}
			w := [4]uint8{9, 11, 12, 13}[k]
			if d0 <= d1 {
				w = 16 - w
			}
			d.weights[i][j] = w
		}
	}
}

// publish passes on what other frames need to begin.
func (d *job) publish(ok bool) {
	to := d.p.cdf
	*to = d.first
	if ok && d.h.saveCDF {
		*to = d.tiles[d.h.contextTile].cdf
		to.restart()
	}
	if d.h.intra {
		to.mvJoint = defaultModes.mv.joint
		to.mvComp = [2]mvCDF{defaultModes.mv.comp, defaultModes.mv.comp}
	}
	close(d.p.parsed)
	if d.p.motion != nil {
		if ok {
			d.saveMotion()
		} else {
			clear(d.p.motion)
		}
	}
	close(d.p.moved)
}

// start prepares to parse the i-th tile.
func (t *tile) start(d *job, i int) {
	h := d.h
	col, row := i%h.tileCols, i/h.tileCols
	t.d = d
	t.broken = false
	t.x0, t.x1 = h.colStart[col]*d.sbStep, min(h.colStart[col+1]*d.sbStep, d.bw)
	t.y0, t.y1 = h.rowStart[row]*d.sbStep, min(h.rowStart[row+1]*d.sbStep, d.bh)
	t.out.reset()
	if n := t.x1 - t.x0 + 48; t.above == nil || len(t.above.mode) < n {
		t.above = newEdgeState(n)
	}
	if t.left == nil {
		t.left = newEdgeState(64)
	}
	t.lf = [4]int{}
	if d.lf[0] != nil {
		t.setLevels()
	}
}

// parse reads all symbols of a tile.
func (t *tile) parse(data []byte) {
	d := t.d
	t.cdf = d.first
	t.sym.init(data, d.h.noCDFUpdate)
	t.above.start(d.h)
	t.setQ(d.h.qidx)
	for p := range t.lr {
		t.lr[p] = lrParams{v: [3]int8{3, -7, 15}, h: [3]int8{3, -7, 15}, w: [2]int8{-32, 31}}
	}
	for y := t.y0; y < t.y1; y += d.sbStep {
		if !t.parseRow(y) {
			t.broken = true
			break
		}
	}
	t.out.rows = append(t.out.rows, len(t.out.blocks))
}

// wipe makes a picture gray.
func wipe[T sample](pl [3]plane[T], depth int) {
	for p := range pl {
		fill(pl[p].pix, T(1)<<(depth-1))
	}
}
