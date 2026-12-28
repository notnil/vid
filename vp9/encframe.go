package vp9

import (
	"encoding/binary"
	"math"
	"sync"
	"sync/atomic"

	"github.com/notnil/vid/internal/arith"
	"github.com/notnil/vid/internal/look"
	"github.com/notnil/vid/internal/mem"
	"github.com/notnil/vid/internal/par"
)

// Segments have quantizers at this distance from one to the next, on the scale
// of H.264, with that of the frame in the middle.
const segmentStep = 2

func (e *Encoder) segmentOf(qp float64) uint8 {
	return uint8(min(max(int(math.Round((qp-e.middle)/segmentStep+3.5)), 0), maxSegments-1))
}

// quantIndex returns the index of the quantizer whose step is closest to that
// of H.264.
func quantIndex(qp float64) int {
	step := 8 * math.Exp2((qp-4)/6)
	best := 1
	for i := 1; i < 256; i++ {
		if math.Abs(float64(acSteps8[i])-step) < math.Abs(float64(acSteps8[best])-step) {
			best = i
		}
	}
	return best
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

// wave calls fn for all superblocks, each after the one before it in its row
// and the ones up to ahead further to the right in the row above.
func (e *Encoder) wave(ahead int, start func(x *encWorker, y int), fn func(x *encWorker, y, col int), end func(x *encWorker, y int)) {
	rows, cols := (e.job.rows+7)>>3, (e.job.cols+7)>>3
	if len(e.gates) != rows {
		e.gates = make([]par.Gate, rows)
	}
	for i := range e.gates {
		e.gates[i].Open()
	}
	var next atomic.Int32
	e.each(rows, func(x *encWorker) {
		for {
			y := int(next.Add(1)) - 1
			if y >= rows {
				return
			}
			start(x, y)
			for col := range cols {
				if y > 0 {
					e.gates[y-1].Wait(min(col+1+ahead, cols))
				}
				fn(x, 8*y, 8*col)
				e.gates[y].Advance(col + 1)
			}
			end(x, y)
		}
	})
}

// rowTape has the symbols of a row of superblocks and where each tile begins.
type rowTape struct {
	tape
	marks []int
	usual [4]float32
}

// setSegments prepares the segments for the quantizers of the blocks.
func (e *Encoder) setSegments(qp float64, qps []int8) {
	h := &e.job.h
	sum := 0
	for _, q := range qps {
		sum += int(q)
	}
	e.middle = math.Round(4*float64(sum)/float64(len(qps))) / 4
	var n [maxSegments]int
	for _, q := range qps {
		n[e.segmentOf(float64(q))]++
	}
	h.seg = segmentation{}
	h.quant = quantIndex(e.middle)
	most := 0
	for i, c := range n {
		if c > n[most] {
			most = i
		}
	}
	if n[most] == len(qps) {
		return
	}
	s := &h.seg
	s.on, s.update, s.absolute = true, true, true
	for i := range s.values {
		s.mask[i] = 1 << segQuant
		s.values[i][segQuant] = int16(quantIndex(e.middle + segmentStep*(float64(i)-3.5)))
	}
	s.temporal = !h.intra() && e.segs != nil
	for i, c := range n {
		e.costs.segments[i] = 0.5 + float32(math.Log2(float64(len(qps))/(float64(c)+0.02*float64(len(qps)))))
	}
	e.costs.guess = [2]float32{2, 0.4}
}

// search chooses how to code all blocks and records their symbols.
func (e *Encoder) search(qps []int8) {
	j := &e.job
	tiles := 1 << j.h.logCols
	rows := (j.rows + 7) >> 3
	for len(e.tapes) < rows {
		e.tapes = append(e.tapes, rowTape{})
	}
	wide := (j.cols + 7) &^ 7
	for i := range e.above {
		for c := range e.above[i] {
			e.above[i][c] = resize(e.above[i][c], 2*wide)
			clear(e.above[i][c])
		}
		e.partAbove[i] = resize(e.partAbove[i], wide)
		clear(e.partAbove[i])
	}
	for _, x := range e.workers {
		x.p, x.b.j = e.cur, j
		x.b.pix = planesOf[uint8](j.p)
		x.refs = e.refs
		x.targets = qps
		x.taper.base = &j.probs
		x.taper.n, x.taper.tails = counts{}, [tokenSets][8][2]uint32{}
		x.guesses, x.segments = [3][2]uint32{}, [maxSegments]uint32{}
		x.around.above, x.around.partAbove = &e.above[0], e.partAbove[0]
		x.written.above, x.written.partAbove = &e.above[1], e.partAbove[1]
	}
	e.wave(0, func(x *encWorker, y int) {
		r := &e.tapes[y]
		x.taper.tape, r.marks = r.tape[:0], r.marks[:0]
	}, func(x *encWorker, y, col int) {
		r := &e.tapes[y>>3]
		if col == 0 {
			x.usual = [4]float32{}
			if y > 0 {
				x.usual = e.tapes[y>>3-1].usual
			}
		}
		if i := len(r.marks); i < tiles && col == tileStart(i, j.cols, j.h.logCols) {
			r.marks = append(r.marks, len(x.taper.tape))
			x.x0, x.x1 = col, tileStart(i+1, j.cols, j.h.logCols)
			x.around.startTile()
			x.written.startTile()
		}
		x.superblock(y, col)
		if col == 0 {
			r.usual = x.usual
		}
	}, func(x *encWorker, y int) {
		r := &e.tapes[y]
		r.tape = x.taper.tape
		r.marks = append(r.marks, len(r.tape))
	})
}

// setLevel sets the strength of the loop filter.
func (e *Encoder) setLevel(level int) {
	j := &e.job
	j.h.loop.level = level
	for i := range j.levels {
		j.levels[i] = j.h.levels(i)
	}
}

// chooseFilter finds the strength of the loop filter that brings the picture
// closest to the source, on some of the rows.
func (e *Encoder) chooseFilter() {
	j := &e.job
	guess := int(min(float64(acSteps8[j.h.quant])/8*0.4, 63))
	if !e.tune.search {
		e.setLevel(guess)
		return
	}
	if !j.h.intra() && e.lastLevel >= 0 {
		guess = e.lastLevel
	}
	rows := (j.rows + 7) >> 3
	step := max(2, rows/5) // tries must not touch the rows of others
	start := min(step/2, rows-1)
	var known [64]int64
	stride := e.cur.stride[0]
	plane := mem.Bytes.Get(stride*e.cur.rows[0] + margin)
	defer mem.Bytes.Put(plane)
	try := func(level int) int64 {
		if level < 0 || level > 63 {
			return math.MaxInt64
		}
		if known[level] > 0 {
			return known[level] - 1
		}
		e.setLevel(level)
		var total atomic.Int64
		var next atomic.Int32
		e.each(rows, func(x *encWorker) {
			for {
				y := start + step*(int(next.Add(1))-1)
				if y >= rows {
					return
				}
				from := max(64*y-8, 0)
				to := min(64*y+64, e.cur.rows[0])
				copy(plane[from*stride:to*stride], e.cur.p8[0][from*stride:])
				if level > 0 {
					old := x.b.pix[0]
					x.b.pix[0] = plane
					for col := 0; col < j.cols; col += 8 {
						x.b.filterSquare(0, 8*y, col)
					}
					x.b.pix[0] = old
				}
				to = min(64*y+56, e.cur.h&^7)
				ss := e.src.stride[0]
				for u := 0; u < 8*(j.cols-1); u += 64 {
					w := min(8*(j.cols-1)-u, 64)
					total.Add(int64(x.k.SSE(plane[from*stride+u:], stride, e.src.p[0][from*ss+u:], ss, w, to-from)))
				}
			}
		})
		known[level] = total.Load() + 1
		return known[level] - 1
	}
	at, low := guess, try(guess)
	for d := 8; d > 0; d /= 2 {
		for moved := true; moved; {
			moved = false
			for _, l := range [2]int{at - d, at + d} {
				if s := try(l); s < low {
					at, low, moved = l, s, true
				}
			}
		}
	}
	e.lastLevel = at
	e.setLevel(at)
}

// complete filters the picture and prepares it for use as a reference.
func (e *Encoder) complete(refer bool) {
	if e.job.h.loop.level > 0 && (refer || inspect != nil) {
		e.wave(1, func(*encWorker, int) {}, func(x *encWorker, y, col int) {
			for c := range 3 {
				x.b.filterSquare(c, y, col)
			}
		}, func(*encWorker, int) {})
	}
	if !refer {
		return
	}
	s := e.cur
	s.surround()
	const n = 64
	from, to := -reach, s.h+reach
	count := (to - from + n - 1) / n
	var next atomic.Int32
	e.each(count, func(x *encWorker) {
		for {
			i := int(next.Add(1)) - 1
			if i >= count {
				return
			}
			s.half(&x.b.kernels, from+i*n, min(from+(i+1)*n, to))
		}
	})
	s.finish()
}

// write puts the frame together, and moves the probabilities on.
func (e *Encoder) write() []byte {
	j := &e.job
	h := &j.h
	first := &e.workers[0].taper
	guesses, segments := e.workers[0].guesses, e.workers[0].segments
	for _, x := range e.workers[1:] {
		first.n.add(&x.taper.n)
		for i := range first.tails {
			for k := range first.tails[i] {
				first.tails[i][k][0] += x.taper.tails[i][k][0]
				first.tails[i][k][1] += x.taper.tails[i][k][1]
			}
		}
		for i := range guesses {
			guesses[i][0] += x.guesses[i][0]
			guesses[i][1] += x.guesses[i][1]
		}
		for i := range segments {
			segments[i] += x.segments[i]
		}
	}
	if s := &h.seg; s.on {
		var split [7][2]uint32
		splitCounts(segmentTree, segments[:], split[:])
		for i := range s.tree {
			if s.tree[i] = 128; split[i][0]+split[i][1] > 0 {
				s.tree[i] = uint8(ratio(split[i][0], split[i][1]))
			}
		}
		for i := range s.pred {
			if s.pred[i] = 128; !s.temporal {
				s.pred[i] = 255
			} else if n := guesses[i]; n[0]+n[1] > 0 {
				s.pred[i] = uint8(ratio(n[0], n[1]))
			}
		}
	}
	w := &e.head
	w.Reset()
	w.Flag(false)
	before := j.probs
	j.probs.write(w, h, j.tx, j.refMode, &first.n, &first.tails)
	head := w.Finish()
	h.size = len(head)

	from := &e.saved[h.context]
	adapted := before
	adapted.adapt(&j.probs, &first.n, h, j.tx, e.lastKey)
	*from = adapted

	j.probs.resolve(&e.flat, &h.seg)
	tiles, rows := 1<<h.logCols, (j.rows+7)>>3
	for len(e.parts) < tiles {
		e.parts = append(e.parts, arith.Writer{})
	}
	var next atomic.Int32
	e.each(tiles, func(*encWorker) {
		for {
			i := int(next.Add(1)) - 1
			if i >= tiles {
				return
			}
			w := &e.parts[i]
			w.Reset()
			w.Flag(false)
			for y := range rows {
				r := &e.tapes[y]
				r.tape[r.marks[i]:r.marks[i+1]].write(w, &e.flat)
			}
			w.Finish()
			// The last byte must not look like the index of a superframe.
			if n := len(w.Buf); w.Buf[n-1]&0xE0 == 0xC0 {
				w.Buf = append(w.Buf, 0)
			}
		}
	})
	size := 100 + len(head)
	for i := range tiles {
		size += 4 + len(e.parts[i].Buf)
	}
	b := bitWriter{b: make([]byte, 0, size)}
	h.write(&b)
	out := append(b.b, head...)
	for i := range tiles {
		if i < tiles-1 {
			out = binary.BigEndian.AppendUint32(out, uint32(len(e.parts[i].Buf)))
		}
		out = append(out, e.parts[i].Buf...)
	}
	return out
}

// write writes the first header.
func (h *header) write(w *bitWriter) {
	w.uint(2, 2)
	w.uint(0, 2) // profile
	w.flag(false)
	w.flag(!h.key)
	w.flag(h.show)
	w.flag(h.resilient)
	if h.key {
		w.uint(0x498342, 24)
		w.uint(1, 3) // BT.601
		w.flag(false)
		w.uint(h.w-1, 16)
		w.uint(h.h-1, 16)
	} else {
		if !h.show {
			w.flag(false)
		}
		if !h.resilient {
			w.uint(0, 2)
		}
		w.uint(h.refresh, 8)
		for i, r := range h.refs {
			w.uint(r, 3)
			w.flag(h.bias[refLast+i])
		}
		w.flag(true) // the size is that of the first reference
	}
	w.flag(false) // it is also the size to show
	if !h.key {
		w.flag(h.fine)
		if !w.flag(h.filter == switchable) {
			w.uint([4]int{1, 0, 2, 3}[h.filter], 2)
		}
	}
	if !h.resilient {
		w.flag(h.keep)
		w.flag(h.parallel)
	}
	w.uint(h.context, 2)
	w.uint(h.loop.level, 6)
	w.uint(h.loop.sharpness, 3)
	if w.flag(h.loop.useDelta) {
		w.flag(false)
	}
	w.uint(h.quant, 8)
	w.uint(0, 3) // no differences between kinds of coefficients
	s := &h.seg
	if w.flag(s.on) {
		if w.flag(s.update) {
			prob := func(p uint8) {
				if w.flag(p != 255) {
					w.uint(int(p), 8)
				}
			}
			for _, p := range s.tree {
				prob(p)
			}
			if w.flag(s.temporal) {
				for _, p := range s.pred {
					prob(p)
				}
			}
		}
		w.flag(true)
		w.flag(s.absolute)
		for i := range s.values {
			w.flag(true)
			v := int(s.values[i][segQuant])
			w.uint(max(v, -v), 8)
			w.flag(v < 0)
			w.uint(0, 3)
		}
	}
	blocks := (h.w + 63) >> 6
	least := 0
	for blocks > 64<<least {
		least++
	}
	for log := least; log < 6 && blocks>>(log+1) >= 4; log++ {
		if !w.flag(log < h.logCols) {
			break
		}
	}
	w.flag(false) // one row of tiles
	w.uint(h.size, 16)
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
