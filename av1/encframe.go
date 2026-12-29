package av1

import (
	"encoding/binary"
	"math"
	"sync"
	"sync/atomic"

	"github.com/notnil/vid/internal/look"
	"github.com/notnil/vid/internal/par"
)

// segmentOf returns the segment whose quantizer is closest. They have the same
// distance from one to the next on the scale of H.264, with that of the frame
// in the middle.
func (e *Encoder) segmentOf(qp float64) uint8 {
	return uint8(min(max(int(math.Round((qp-e.middle)/segmentStep+3.5)), 0), maxSegments-1))
}

// quantIndex returns the index of the quantizer whose step is closest to that
// of H.264.
func quantIndex(qp float64) int {
	step := 8 * math.Exp2((qp-4)/6)
	best := 1
	for i := 1; i < 256; i++ {
		if math.Abs(float64(dqTbl[0][i][1])-step) < math.Abs(float64(dqTbl[0][best][1])-step) {
			best = i
		}
	}
	return best
}

// setSegments prepares the segments for the quantizers of the blocks.
func (e *Encoder) setSegments(qp float64, qps []int8) {
	h := e.job.h
	sum := 0
	for _, q := range qps {
		sum += int(q)
	}
	e.middle = math.Round(4*float64(sum)/float64(len(qps))) / 4
	var n [maxSegments]int
	for _, q := range qps {
		n[e.segmentOf(float64(q))]++
	}
	h.qidx = quantIndex(e.middle)
	for i := range h.seg {
		h.seg[i].ref = -1
		h.segQ[i] = h.qidx
	}
	for _, c := range n {
		if c == len(qps) {
			return
		}
	}
	h.segEnabled, h.segUpdate, h.segLast = true, true, maxSegments-1
	for i := range h.seg {
		h.segQ[i] = quantIndex(e.middle + segmentStep*(float64(i)-3.5))
		h.seg[i].deltaQ = h.segQ[i] - h.qidx
	}
}

// hint returns the vector to a reference that the lookahead suggests for a
// block of 16x16 samples.
func (e *Encoder) hint(r int8, bx, by int) mv {
	to := e.paths[r]
	if to == noPath {
		return mv{}
	}
	v := look.Path(e.series, e.at, to, bx, by)
	return mv{x: 2 * v.X, y: 2 * v.Y}
}

// each runs a function on all workers.
func (e *Encoder) each(n int, fn func(x *encWorker)) {
	n = min(n, len(e.workers))
	var wg sync.WaitGroup
	for _, x := range e.workers[1:max(n, 1)] {
		wg.Go(func() { fn(x) })
	}
	fn(e.workers[0])
	wg.Wait()
}

// share calls fn for all numbers below n on all workers.
func (e *Encoder) share(n int, fn func(x *encWorker, i int)) {
	var next atomic.Int32
	e.each(n, func(x *encWorker) {
		for {
			i := int(next.Add(1)) - 1
			if i >= n {
				return
			}
			fn(x, i)
		}
	})
}

// wave calls fn for all superblocks, each after the one before it in its row
// and the ones up to one further to the right in the row above.
func (e *Encoder) wave(start func(x *encWorker, y int), fn func(x *encWorker, y, col int), end func(x *encWorker, y int)) {
	rows, cols := e.job.h64, e.job.w64
	if len(e.gates) != rows {
		e.gates = make([]par.Gate, rows)
	}
	for i := range e.gates {
		e.gates[i].Open()
	}
	e.share(rows, func(x *encWorker, y int) {
		start(x, y)
		for col := range cols {
			if y > 0 {
				e.gates[y-1].Wait(min(col+2, cols))
			}
			fn(x, y, col)
			e.gates[y].Advance(col + 1)
		}
		end(x, y)
	})
}

// rowTape has the symbols of a row of superblocks and where each tile begins,
// with what the row below starts from.
type rowTape struct {
	tape
	marks []int
	usual [nBlLevels]float32
	state []*cdfs // by tile
}

// search chooses how to code all blocks and records their symbols.
func (e *Encoder) search(qps []int8) {
	j := &e.job
	h := j.h
	for len(e.tapes) < j.h64 {
		e.tapes = append(e.tapes, rowTape{})
	}
	for i := range h.tileRows {
		for k := range h.tileCols {
			at := i*h.tileCols + k
			n := 16*(h.colStart[k+1]-h.colStart[k]) + 48
			if len(e.edges) <= at {
				e.edges = append(e.edges, nil)
			}
			if s := e.edges[at]; s == nil || len(s.mode) < n {
				e.edges[at] = newEdgeState(n)
			}
			e.edges[at].start(h)
		}
	}
	for _, x := range e.workers {
		x.d, x.b.d, x.p = j, j, e.cur
		x.b.pl = planesOf[uint8](j.p)
		x.b.out = x.b.pl
		x.refs = e.refs
		x.tune = &e.tune
		if h.intra {
			x.tune = &e.keys
		}
		x.targets = qps
		x.setQ(h.qidx)
	}
	for i := range e.scales {
		e.scales[i].set(&e.workers[0].dq[i])
	}
	e.wave(func(x *encWorker, y int) {
		r := &e.tapes[y]
		x.taper.tape, r.marks = r.tape[:0], r.marks[:0]
		for len(r.state) < h.tileCols {
			r.state = append(r.state, new(cdfs))
		}
		x.by = 16 * y
		x.y0, x.y1 = 0, j.bh
		for i, s := range h.rowStart[:h.tileRows] {
			if s <= y {
				x.y0, x.y1, x.row = 16*s, min(16*h.rowStart[i+1], j.bh), i
			}
		}
		x.usual = [nBlLevels]float32{}
	}, func(x *encWorker, y, col int) {
		r := &e.tapes[y]
		x.bx, x.by = 16*col, 16*y
		if i := len(r.marks); i < h.tileCols && col == h.colStart[i] {
			r.marks = append(r.marks, len(x.taper.tape))
			x.x0, x.x1, x.col = 16*col, min(16*h.colStart[i+1], j.bw), i
			x.above = e.edges[x.row*h.tileCols+i]
			x.left.start(h)
			x.b.x0, x.b.x1, x.b.y0, x.b.y1 = x.x0, x.x1, x.y0, x.y1
			if x.by == x.y0 {
				x.cdf = j.first
			} else {
				x.cdf = *e.tapes[y-1].state[i]
			}
		}
		if col == 0 && y > 0 {
			x.usual = e.tapes[y-1].usual
		}
		x.costs.set(&x.cdf, h.intra)
		x.costs.setCoefs(&x.cdf.coef)
		x.superblock()
		if from := h.colStart[x.col]; col == min(from+1, h.colStart[x.col+1]-1) {
			*r.state[x.col] = x.cdf
		}
		if col == 0 {
			r.usual = x.usual
		}
	}, func(x *encWorker, y int) {
		r := &e.tapes[y]
		r.tape = x.taper.tape
		r.marks = append(r.marks, len(r.tape))
	})
}

// tilePart is the work on the data of a tile.
type tilePart struct {
	symEncoder
	cdf  cdfs
	data []byte
}

// write puts the frame together, and leaves the state for frames that continue
// from this one. pairs tells if skip mode is possible.
func (e *Encoder) write(pairs bool) []byte {
	j := &e.job
	h := j.h
	n := h.tileCols * h.tileRows
	for len(e.parts) < n {
		e.parts = append(e.parts, tilePart{})
	}
	e.share(n, func(_ *encWorker, i int) {
		w := &e.parts[i]
		w.reset()
		w.cdf = j.first
		col, row := i%h.tileCols, i/h.tileCols
		for y := h.rowStart[row]; y < h.rowStart[row+1]; y++ {
			r := &e.tapes[y]
			w.play(r.tape[r.marks[col]:r.marks[col+1]], &w.cdf, func(kind, at int) {
				if kind == markFilter {
					w.bits(uint32(j.cdefIdx[at]), h.cdefBits)
				}
			})
		}
		w.data = w.finish()
	})
	size := 0
	h.contextTile = 0
	for i := range n {
		size += 4 + len(e.parts[i].data)
		if len(e.parts[i].data) > len(e.parts[h.contextTile].data) {
			h.contextTile = i
		}
	}
	to := j.p.cdf
	*to = e.parts[h.contextTile].cdf
	to.restart()
	if h.intra {
		to.mvJoint = defaultModes.mv.joint
		to.mvComp = [2]mvCDF{defaultModes.mv.comp, defaultModes.mv.comp}
	}
	var w bitWriter
	h.write(&w, j.s, pairs)
	w.n = (w.n + 7) &^ 7
	if n > 1 {
		w.uint(0, 8) // all tiles follow
	}
	data := make([]byte, 0, size)
	for i := range n {
		p := e.parts[i].data
		if i < n-1 {
			data = binary.LittleEndian.AppendUint32(data, uint32(len(p)-1))
		}
		data = append(data, p...)
	}
	return appendUnit(make([]byte, 0, size+len(w.b)+10), obuFrame, w.b, data)
}

// complete prepares the picture for use as a reference.
func (e *Encoder) complete(refer bool) {
	if !refer {
		return
	}
	s := e.cur
	s.surround()
	const n = 64
	from, to := -reach, s.h.h+reach
	e.share((to-from+n-1)/n, func(x *encWorker, i int) {
		s.half(&x.b.k, x.b.inter.mid[:], from+i*n, min(from+(i+1)*n, to))
	})
	s.finish()
}
