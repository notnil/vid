package h265

import (
	"time"

	"github.com/notnil/vid/internal/look"
)

// job is a picture to encode.
type job struct {
	look.Job
	src    *look.Frame
	cur    *surface
	h      *header
	refs   [2][]*surface
	qps    []int8 // of each block of 16x16 samples
	refer  bool
	prefix []byte // what comes before the slice
	head   []byte // of the slice, without emulation prevention

	dts time.Duration
	out []byte
}

// inspect, if a test sets it, gets every picture after encoding.
var inspect func(*job)

// encWorker encodes one row of coding tree blocks at a time.
type encWorker struct {
	worker
	crew  *crew
	recon *recon[uint8]
	k     encKernels
	tune  *tuning
	rec1  recorder
	delta int
	record

	src     *look.Frame
	refs    [2][]*surface
	hints   [2][]look.MV
	targets []int8
	sliceQP int

	qp     int
	sc     *scales
	lambda int32
	p      prices

	units  []unit
	next   int // the unit to write
	levels []int16
	nodes  [4]node // by size
	trial  unit
	usual  [4]float32 // cost of units that are best undivided, by size

	view       [4]block64
	dst        [3][]uint8
	unitMotion motion
	fwd        forwardBuf
	levelsOf   quantScratch
	guesses    []guess

	// For the steps after the search.
	code   coder
	quant  quantState
	deltas []int8
	stats  [3]saoStats
}

func newEncWorker(c *crew) *encWorker {
	x := &encWorker{crew: c, tune: c.tune, k: newEncKernels(), recon: new(recon[uint8])}
	x.rec8, x.rec = x.recon, x.recon
	for i := range x.nodes {
		n := &x.nodes[i]
		n.best, n.next = &n.bufs[0], &n.bufs[1]
	}
	return x
}

// begin prepares for a picture. All workers share the maps of the first, which
// does not search, but does all that follows.
func (x *encWorker) begin(j *job, first *encWorker) {
	if x == first {
		x.picture, x.pps, x.s = j.cur.picture, j.h.pps, &slice{header: j.h}
		x.maps(j.h.sps)
		for i := range x.owner {
			x.owner[i] = j.h
		}
		x.recon.start(&x.worker)
	} else {
		x.picture, x.pps, x.s = first.picture, first.pps, first.s
		x.owner, x.sao, x.mode, x.flags, x.motion = first.owner, first.sao, first.mode, first.flags, first.motion
		x.depths, x.qps, x.w4, x.w8 = first.depths, first.qps, first.w4, first.w8
		x.recon.share(first.recon)
	}
	x.src, x.refs, x.targets = j.src, j.refs, j.qps
	x.sliceQP = j.h.qp
	for l := range x.hints {
		x.hints[l] = hintsOf(j, l)
	}
}

// end lets go of the picture.
func (x *encWorker) end(first *encWorker) {
	if x == first {
		clear(x.owner)
	} else {
		x.owner, x.sao, x.mode, x.flags, x.motion, x.depths, x.qps = nil, nil, nil, nil, nil, nil, nil
		x.recon.p, x.recon.line = [3][]uint8{}, [2][3][]uint8{}
	}
	x.picture, x.pps, x.s, x.src, x.refs, x.targets, x.hints = nil, nil, nil, nil, [2][]*surface{}, nil, [2][]look.MV{}
}

// searchRow chooses how to code a row of coding tree blocks. It stays two
// blocks behind the row above.
func (x *encWorker) searchRow(t *team, row int) {
	s := x.sps
	x.rec1.bins, x.marks, x.placed = x.bins[:0], x.marks[:0], x.placed[:0]
	if x.s.temporal {
		x.await(&x.s.lists[x.s.colList][x.s.colIdx].gate, max(min((row+1)<<s.ctb, s.h)-8, 1))
	}
	cur := &t.rows[row]
	for col := range s.ctbW {
		if row > 0 {
			up := &t.rows[row-1]
			x.await(&up.gate, min(col+2, s.ctbW))
			if col == 0 {
				x.rec1.ctx, x.usual = up.ctx, up.usual
			}
		} else if col == 0 {
			x.rec1.ctx, x.usual = t.ctx, [4]float32{}
		}
		x.marks = append(x.marks, len(x.rec1.bins))
		x.treeBlock(col, row)
		x.rec1.terminate(row == s.ctbH-1 && col == s.ctbW-1)
		x.recon.keepLine(&x.worker, col, row)
		if col == min(1, s.ctbW-1) {
			// What the next row starts from.
			cur.ctx, cur.usual = x.rec1.ctx, x.usual
		}
		cur.advance(col + 1)
	}
	x.marks = append(x.marks, len(x.rec1.bins))
	x.bins = x.rec1.bins
}

// finishRow filters a row and writes it. It gets the rows in order.
func (x *encWorker) finishRow(j *job, row int, r *record) {
	h, s := j.h, x.sps
	keep := j.refer || inspect != nil
	x.settleQuantizers(r.placed)
	sao := h.saoOn[0]
	if keep || sao {
		x.recon.deblock(&x.worker, row, true)
		x.recon.deblock(&x.worker, row, false)
	}
	if sao {
		x.chooseOffsets(row)
	}
	deltas := x.deltas
	for col := range s.ctbW {
		if sao {
			x.writeSao(col, row)
		}
		deltas = x.code.play(r.bins[r.marks[col]:r.marks[col+1]], deltas)
	}
	if !keep {
		return
	}
	if sao {
		x.recon.offsetRow(&x.worker, row)
	}
	x.keepMotion(row)
	known := (row+1)<<s.ctb - 8
	if row == s.ctbH-1 {
		known = s.h
	}
	if j.refer {
		j.cur.complete(&x.k, known)
	}
}
