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

	dts    time.Duration
	out    []byte
	worker *encWorker
}

// inspect, if a test sets it, gets every picture after encoding.
var inspect func(*job)

// encWorker encodes one picture at a time.
type encWorker struct {
	worker
	recon *recon[uint8]
	k     encKernels
	tune  *tuning
	rec1  recorder
	code  coder
	marks []int // where the bins of each coding tree block begin

	src     *look.Frame
	refs    [2][]*surface
	hints   [2][]look.MV
	targets []int8
	sliceQP int

	qp     int
	sc     *scales
	lambda int32
	quant  quantState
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
	stats      [3]saoStats
}

func newEncWorker(t *tuning) *encWorker {
	x := &encWorker{tune: t, k: newEncKernels(), recon: new(recon[uint8])}
	x.rec8, x.rec = x.recon, x.recon
	for i := range x.nodes {
		n := &x.nodes[i]
		n.best, n.next = &n.bufs[0], &n.bufs[1]
	}
	return x
}

func (x *encWorker) encode(j *job) {
	h := j.h
	s := h.sps
	x.picture, x.pps, x.s = j.cur.picture, h.pps, &slice{header: h}
	x.src, x.refs, x.targets = j.src, j.refs, j.qps
	x.sliceQP = h.qp
	for l := range x.hints {
		x.hints[l] = hintsOf(j, l)
	}
	x.maps(s)
	for i := range x.owner {
		x.owner[i] = h
	}
	x.recon.start(&x.worker)
	kind := 0
	switch h.kind {
	case sliceP:
		kind = 1
	case sliceB:
		kind = 2
	}
	x.rec1.ctx.init(kind, h.qp)
	x.code.ctx = x.rec1.ctx
	x.code.out = append(x.code.out[:0], j.head...)
	x.code.start()
	x.quant = quantState{last: h.qp}
	x.usual = [4]float32{}
	keep := j.refer || inspect != nil
	for row := range s.ctbH {
		x.rec1.bins, x.marks = x.rec1.bins[:0], x.marks[:0]
		for col := range s.ctbW {
			x.marks = append(x.marks, len(x.rec1.bins))
			x.treeBlock(col, row)
			x.rec1.terminate(row == s.ctbH-1 && col == s.ctbW-1)
			x.recon.keepLine(&x.worker, col, row)
		}
		sao := h.saoOn[0]
		if keep || sao {
			x.recon.deblock(&x.worker, row, true)
			x.recon.deblock(&x.worker, row, false)
		}
		if sao {
			x.chooseOffsets(row)
		}
		x.marks = append(x.marks, len(x.rec1.bins))
		for col := range s.ctbW {
			if sao {
				x.writeSao(col, row)
			}
			x.code.play(x.rec1.bins[x.marks[col]:x.marks[col+1]])
		}
		if keep {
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
	}
	if inspect != nil {
		inspect(j)
	}
	n := len(j.prefix) + len(x.code.out)
	j.out = appendEscaped(append(make([]byte, 0, n+n/64+16), j.prefix...), x.code.out)
	j.Size = len(j.out)
	clear(x.owner)
	x.picture, x.pps, x.s, x.src, x.refs, x.targets, x.hints = nil, nil, nil, nil, [2][]*surface{}, nil, [2][]look.MV{}
}
