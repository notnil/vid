package vp9

import (
	"encoding/binary"
	"math"
	"runtime"
	"slices"

	"github.com/notnil/vid/internal/arith"
	"github.com/notnil/vid/internal/par"
)

// job decodes one frame at a time: first all symbols, after which the next
// frame can begin, then the samples.
type job struct {
	h    header
	data []byte // of the frame, after the first header
	p    *picture
	refs [3]*picture

	from, to *saved   // the probabilities before and after
	last     *picture // whose motion serves to predict vectors
	afterKey bool

	segs, lastSegs *segmentMap
	workers        int

	rows, cols int // in units of 8 samples
	blocks     []block
	grid       []uint32 // the index of the block that covers a unit

	probs      probs
	tx         int
	refMode    int
	fixedRef   int8
	otherRefs  [2]int8
	quants     [maxSegments][2][2]int32
	motion     []motion
	lastMotion []motion

	partAbove []uint8
	above     [3][]uint8 // whether units of 4 samples above have coefficients
	tiles     []tile     // one for each column of tiles

	scales [3]scale // of the references
	levels [maxSegments][4][2]uint8
	b8     *builder[uint8]
	b16    *builder[uint16]
}

// tile reads the tiles of a column, from top to bottom.
type tile struct {
	job    *job
	r      arith.Reader
	parts  [4][]byte
	broken bool
	x0, x1 int
	n      counts

	partLeft [8]uint8
	leftNZ   [3][16]uint8
	cache    [1024]uint8 // of the sizes of coefficients

	b                       *block
	y, x, h, w              int // of the visible part
	above, left             *block
	top, bottom, start, end int // distances to the edges of the picture in eighths of a sample

	// The blocks in the order of the stream and their coefficients, with where
	// each row of superblocks begins.
	order  []uint32
	tokens []uint32
	begins []begin
}

type begin struct{ order, tokens int }

func resize[T any](s []T, n int) []T { return slices.Grow(s[:0], n)[:n] }

func (j *job) run() {
	j.prepare()
	<-j.from.done
	j.probs = j.from.probs
	ok := j.compressed()
	if j.lastSegs != nil {
		<-j.lastSegs.done
	}
	if j.last != nil {
		<-j.last.parsed
		j.lastMotion = j.last.motion
	}
	n := 1 << j.h.logCols
	par.Each(n, j.workers, func(i int) { j.tiles[i].read(ok) })
	for i := range n {
		if j.tiles[i].broken {
			ok = false
		}
	}
	j.publish()
	// The frame that waited for this goes first: only one frame at a time can
	// be read, while samples can be made for several.
	runtime.Gosched()
	if !ok {
		j.p.damaged.Store(true)
	}

	if j.h.depth > 8 {
		if j.b16 == nil {
			j.b16 = newBuilder[uint16]()
		}
		j.b16.build(j)
	} else {
		if j.b8 == nil {
			j.b8 = newBuilder[uint8]()
		}
		j.b8.build(j)
	}
	j.p.Advance(math.MaxInt32)
	close(j.p.done)
	for i, r := range j.refs {
		if r != nil {
			r.release()
			j.refs[i] = nil
		}
	}
	j.p.release()
	j.p = nil
}

// publish passes on what the next frame needs to begin.
func (j *job) publish() {
	if j.to != nil {
		p := &j.probs
		if !j.h.parallel {
			n := &j.tiles[0].n
			for i := range 1<<j.h.logCols - 1 {
				n.add(&j.tiles[i+1].n)
			}
			adapted := j.from.probs
			adapted.adapt(&j.probs, n, &j.h, j.tx, j.afterKey)
			p = &adapted
		}
		j.to.probs = *p
		close(j.to.done)
	}
	if j.segs != nil {
		close(j.segs.done)
		j.segs.release()
	}
	if j.lastSegs != nil {
		j.lastSegs.release()
	}
	close(j.p.parsed)
	if j.last != nil {
		j.last.release()
	}
	j.from, j.to, j.last, j.segs, j.lastSegs, j.motion, j.lastMotion = nil, nil, nil, nil, nil, nil, nil
}

func (j *job) prepare() {
	h := &j.h
	j.rows, j.cols = (h.h+7)>>3, (h.w+7)>>3
	n := j.rows * j.cols
	if len(j.blocks) != n {
		j.blocks, j.grid = resize(j.blocks, n), resize(j.grid, n)
		// Damaged data can make a tile look at units that it has not read.
		clear(j.grid)
		clear(j.blocks)
	}
	wide := (j.cols + 7) &^ 7
	j.partAbove = resize(j.partAbove, wide)
	clear(j.partAbove)
	for c := range j.above {
		j.above[c] = resize(j.above[c], 2*wide)
		clear(j.above[c])
	}
	for i := range j.quants {
		j.quants[i] = h.steps(i)
		j.levels[i] = h.levels(i)
	}
	j.motion = j.p.motion
	for i, r := range j.refs {
		if r != nil {
			j.scales[i].set(r, h.w, h.h)
		}
	}
	cols := 1 << h.logCols
	if len(j.tiles) < cols {
		j.tiles = append(j.tiles, make([]tile, cols-len(j.tiles))...)
	}
	for i := range cols {
		t := &j.tiles[i]
		t.job = j
		t.broken = false
		t.x0, t.x1 = tileStart(i, j.cols, h.logCols), tileStart(i+1, j.cols, h.logCols)
		t.parts = [4][]byte{}
	}
}

// compressed reads the second header and splits the tiles.
func (j *job) compressed() bool {
	h := &j.h
	var r arith.Reader
	r.Init(j.data[:h.size])
	if r.Bit(128) {
		j.tx, j.refMode = 0, refSingle
		return false
	}
	j.tx, j.refMode = j.probs.read(&r, h)
	j.pairRefs()
	if r.Over() {
		return false
	}
	data := j.data[h.size:]
	rows, cols := 1<<h.logRows, 1<<h.logCols
	for y := range rows {
		for x := range cols {
			n := len(data)
			if y < rows-1 || x < cols-1 {
				if n < 4 {
					return false
				}
				size := binary.BigEndian.Uint32(data)
				data = data[4:]
				if uint64(size) > uint64(len(data)) {
					return false
				}
				n = int(size)
			}
			j.tiles[x].parts[y] = data[:n]
			data = data[n:]
		}
	}
	return true
}

// pairRefs finds out which references can go together.
func (j *job) pairRefs() {
	switch b := &j.h.bias; {
	case b[refLast] == b[refGold]:
		j.fixedRef, j.otherRefs = refAlt, [2]int8{refLast, refGold}
	case b[refLast] == b[refAlt]:
		j.fixedRef, j.otherRefs = refGold, [2]int8{refLast, refAlt}
	default:
		j.fixedRef, j.otherRefs = refLast, [2]int8{refGold, refAlt}
	}
}

// read reads all symbols of a column of tiles.
func (t *tile) read(ok bool) {
	j := t.job
	t.n = counts{}
	t.order, t.tokens, t.begins = t.order[:0], t.tokens[:0], t.begins[:0]
	for i := range 1 << j.h.logRows {
		if !t.broken {
			t.broken = !ok || len(t.parts[i]) == 0
			t.r.Init(t.parts[i])
			t.broken = t.broken || t.r.Bit(128)
		}
		for y := tileStart(i, j.rows, j.h.logRows); y < tileStart(i+1, j.rows, j.h.logRows); y += 8 {
			t.begins = append(t.begins, begin{len(t.order), len(t.tokens)})
			t.partLeft, t.leftNZ = [8]uint8{}, [3][16]uint8{}
			for x := t.x0; x < t.x1; x += 8 {
				t.partition(y, x, 3)
			}
		}
		t.broken = t.broken || t.r.Over()
	}
	t.begins = append(t.begins, begin{len(t.order), len(t.tokens)})
}
