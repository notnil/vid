package vp8

import (
	"math"
	"slices"

	"github.com/notnil/vid/internal/arith"
)

const edgeStride = 32 + 5

// worker decodes one picture at a time.
type worker struct {
	p        *picture
	h        *header
	header   header
	data     []byte // of the frame, after the start
	refs     [4]*picture
	segs     *segmentMap
	own      bool // the map of segments belongs to this picture
	mbw, mbh int
	first    arith.Reader
	parts    [8]arith.Reader
	count    int

	// Macroblocks of the row above and of this one, after one outside.
	above, row []macroblock
	topModes   []uint8 // 4 per macroblock
	leftModes  [4]uint8
	topNZ      [][9]uint8 // luma, U, V, and the second luma level
	leftNZ     [9]uint8

	// The last lines of the macroblocks above and of these, before the
	// filters, with a sample to the left and four to the right.
	lines, next [3][]uint8

	filters *[8]taps
	coeffs  [mbCoeffs]int16
	space   workspace
	edge    [edgeStride * (16 + 6)]uint8
	rows    [16 * (16 + 6)]uint8
	block   [16 * 16]uint8
}

func (w *worker) start() {
	p := w.p
	w.mbw, w.mbh = p.stride[0]/16, p.rows[0]/16
	w.above = resize(w.above, w.mbw+1)
	w.row = resize(w.row, w.mbw+1)
	w.topModes = resize(w.topModes, 4*w.mbw)
	w.topNZ = resize(w.topNZ, w.mbw)
	for c := range w.lines {
		n := p.stride[c] + 5
		w.lines[c], w.next[c] = resize(w.lines[c], n), resize(w.next[c], n)
		for i := range w.lines[c] {
			w.lines[c][i] = 127
		}
	}
	w.filters = &sixTap
	if w.h.bilinear {
		w.filters = &twoTap
	}
}

// resize returns a cleared slice of n values, in the memory of s if there is
// enough.
func resize[T any](s []T, n int) []T {
	s = slices.Grow(s[:0], n)[:n]
	clear(s)
	return s
}

// decode decodes a picture.
func (w *worker) decode() {
	w.start()
	p := w.p
	for y := range w.mbh {
		if w.h.seg.on && !w.own {
			w.segs.Wait(y + 1)
		}
		part := &w.parts[y&(w.count-1)]
		w.leftModes, w.leftNZ = [4]uint8{}, [9]uint8{}
		for x := range w.mbw {
			mb := &w.row[x+1]
			w.parseModes(x, y, mb)
			if !mb.skip {
				w.residuals(part, x, mb)
			} else {
				// The context of the second level survives macroblocks without
				// one.
				t, l := w.topNZ[x][8], w.leftNZ[8]
				w.topNZ[x], w.leftNZ = [9]uint8{}, [9]uint8{}
				if mb.y == predB || mb.split {
					w.topNZ[x][8], w.leftNZ[8] = t, l
				}
				mb.nz = 0
			}
			mb.filter.inner = mb.filter.inner || mb.nz != 0
			w.build(x, y, mb)
			if mb.nz != 0 {
				clear(w.coeffs[:])
			}
		}
		if w.own {
			w.segs.Advance(y + 1)
		}
		w.filterRow(y)
		w.above, w.row = w.row, w.above
		w.lines, w.next = w.next, w.lines
		for c := range w.lines {
			w.lines[c][0] = 129
		}
		if y < w.mbh-1 {
			p.Advance(16*y + 8)
		}
	}
	over := w.first.Over()
	for i := range w.count {
		over = over || w.parts[i].Over()
	}
	if over {
		p.damaged.Store(true)
	}
	if w.own {
		w.segs.Advance(math.MaxInt32)
	}
	p.Advance(math.MaxInt32)
	w.p, w.refs, w.segs = nil, [4]*picture{}, nil
}

// build makes the samples of a macroblock and keeps its last lines.
func (w *worker) build(x, y int, mb *macroblock) {
	p, b := w.p, &w.space
	stride := p.stride[0]
	at := 16*y*stride + 16*x
	luma := p.pix[0][at:]
	if mb.ref != refIntra {
		w.inter(x, y, mb, luma, stride, b[origin:], bps)
		for j := range 4 {
			if mb.nz>>(4*j)&15 != 0 {
				inverseStrip(luma, 4*j*stride, stride, (*[stripLen]int16)(w.coeffs[j*stripLen:]))
			}
		}
		*(*[16]uint8)(w.next[0][1+16*x:]) = *(*[16]uint8)(luma[15*stride:])
	} else {
		w.gather(b, 0, 16, x, at, 1+16*x, 0)
		if mb.y == predB {
			w.blocks(x, y, mb)
		} else {
			predictMB(b, mb.y, x > 0, y > 0)
			for j := range 4 {
				if mb.nz>>(4*j)&15 != 0 {
					inverseStrip(b[:], origin+4*j*bps, bps, (*[stripLen]int16)(w.coeffs[j*stripLen:]))
				}
			}
		}
		for j := range 16 {
			*(*[16]uint8)(luma[j*stride:]) = *(*[16]uint8)(b[origin+j*bps:])
		}
		*(*[16]uint8)(w.next[0][1+16*x:]) = *(*[16]uint8)(b[origin+15*bps:])

		stride := p.stride[1]
		at := 8*y*stride + 8*x
		for c := 1; c < 3; c++ {
			var left [9]uint8
			line := w.lines[c][8*x:]
			left[0] = line[0]
			for j := range 8 {
				left[1+j] = 129
				if x > 0 {
					left[1+j] = p.pix[c][at+j*stride-1]
				}
			}
			predictChroma(b, origin+8*(c-1), mb.uv, (*[8]uint8)(line[1:]), &left, x > 0, y > 0)
		}
	}
	for j := range 2 {
		if mb.nz>>(16+4*j)&15 != 0 {
			inverseStrip(b[:], origin+4*j*bps, bps, (*[stripLen]int16)(w.coeffs[(4+j)*stripLen:]))
		}
	}
	stride = p.stride[1]
	at = 8*y*stride + 8*x
	u, v := p.pix[1][at:], p.pix[2][at:]
	for j := range 8 {
		r := (*[16]uint8)(b[origin+j*bps:])
		*(*[8]uint8)(u[j*stride:]) = *(*[8]uint8)(r[:])
		*(*[8]uint8)(v[j*stride:]) = *(*[8]uint8)(r[8:])
	}
	*(*[8]uint8)(w.next[1][1+8*x:]) = *(*[8]uint8)(b[origin+7*bps:])
	*(*[8]uint8)(w.next[2][1+8*x:]) = *(*[8]uint8)(b[origin+7*bps+8:])
}

// gather puts the samples around a macroblock of luma in the workspace.
func (w *worker) gather(b *workspace, c, n, x, at, line, o int) {
	copy(b[o:o+n+1], w.lines[c][line-1:])
	stride := w.p.stride[c]
	pix := w.p.pix[c]
	for j := range n {
		v := uint8(129)
		if x > 0 {
			v = pix[at+j*stride-1]
		}
		b[o+origin+j*bps-1] = v
	}
}

// blocks makes the luma of a macroblock with a mode for each block.
func (w *worker) blocks(x, y int, mb *macroblock) {
	b := &w.space
	// The samples above and to the right of the macroblock serve all four rows
	// of blocks.
	line := w.lines[0][16*x+16:]
	right := [4]uint8(line[1:])
	if x == w.mbw-1 && y > 0 {
		right = [4]uint8{line[0], line[0], line[0], line[0]}
	}
	for j := range 4 {
		copy(b[j*4*bps+17:], right[:])
	}
	for i, m := range mb.modes {
		o := origin + i>>2*4*bps + i&3*4
		predict4(b, o, m)
		if mb.nz>>i&1 != 0 {
			inverseDCT(b[:], o, bps, w.coeffs[i>>2*stripLen+i&3*4:])
		}
	}
}

// filterRow runs the loop filter over a row of macroblocks. The one above has
// been filtered.
func (w *worker) filterRow(y int) {
	if w.h.level == 0 {
		return
	}
	p := w.p
	row := w.row[1:][:w.mbw]
	filterLuma(p.pix[0], 16*y*p.stride[0], p.stride[0], row, y > 0, w.h.simple)
	if !w.h.simple {
		filterChroma(p.pix[1], p.pix[2], 8*y*p.stride[1], p.stride[1], row, y > 0)
	}
}

// filterLuma filters a row of macroblocks, which begins at o.
func filterLuma(p []uint8, o, stride int, row []macroblock, top, simple bool) {
	for x := range row {
		f := row[x].filter
		if f.limit == 0 {
			continue
		}
		o := o + 16*x
		if simple {
			if x > 0 {
				simpleEdge(p, o, 1, stride, f.limit+4)
			}
			if f.inner {
				for i := 4; i < 16; i += 4 {
					simpleEdge(p, o+i, 1, stride, f.limit)
				}
			}
			if top {
				simpleEdge(p, o, stride, 1, f.limit+4)
			}
			if f.inner {
				for i := 4; i < 16; i += 4 {
					simpleEdge(p, o+i*stride, stride, 1, f.limit)
				}
			}
			continue
		}
		if x > 0 {
			filterV(p[o-4:], p[o-4+8*stride:], stride, f, true)
		}
		if f.inner {
			innerV(p, o, stride, f)
		}
		if top {
			q := p[o-4*stride:]
			filterH(q, q[8:], stride, f, true)
		}
		if f.inner {
			for i := 4; i < 16; i += 4 {
				q := p[o+(i-4)*stride:]
				filterH(q, q[8:], stride, f, false)
			}
		}
	}
}

func filterChroma(u, v []uint8, o, stride int, row []macroblock, top bool) {
	for x := range row {
		f := row[x].filter
		if f.limit == 0 {
			continue
		}
		o := o + 8*x
		if x > 0 {
			filterV(u[o-4:], v[o-4:], stride, f, true)
		}
		if f.inner {
			filterV(u[o:], v[o:], stride, f, false)
		}
		if top {
			filterH(u[o-4*stride:], v[o-4*stride:], stride, f, true)
		}
		if f.inner {
			filterH(u[o:], v[o:], stride, f, false)
		}
	}
}
