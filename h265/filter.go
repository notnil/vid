package h265

import (
	"encoding/binary"
	"math/bits"
)

const (
	saoOff = iota
	saoBand
	saoEdge
)

// saoParams are the sample adaptive offsets of a coding tree block.
type saoParams [3]saoComponent

type saoComponent struct {
	kind   uint8
	class  uint8 // direction of an edge offset, or the first band
	offset [4]int16
}

func (w *worker) readSao(rs int) {
	if w.left && w.bin(ctxSaoMerge) != 0 {
		w.sao[rs] = w.sao[rs-1]
		return
	}
	if w.up && w.bin(ctxSaoMerge) != 0 {
		w.sao[rs] = w.sao[rs-w.sps.ctbW]
		return
	}
	p := &w.sao[rs]
	*p = saoParams{}
	planes := 3
	if w.sps.arrayType() == 0 {
		planes = 1
	}
	for c := range planes {
		s := &p[c]
		if !w.s.saoOn[min(c, 1)] {
			continue
		}
		if c == 2 {
			s.kind, s.class = p[1].kind, p[1].class
		} else if w.bin(ctxSaoType) != 0 {
			s.kind = saoBand + uint8(w.bypass())
		}
		if s.kind == saoOff {
			continue
		}
		most := 1<<(min(w.sps.depth[min(c, 1)], 10)-5) - 1
		for i := range s.offset {
			v := 0
			for v < most && w.bypass() != 0 {
				v++
			}
			s.offset[i] = int16(v << w.pps.saoShift[min(c, 1)])
		}
		if s.kind == saoBand {
			for i, v := range s.offset {
				if v != 0 && w.bypass() != 0 {
					s.offset[i] = -v
				}
			}
			s.class = uint8(w.bypassBits(5))
			continue
		}
		s.offset[2], s.offset[3] = -s.offset[2], -s.offset[3]
		if c != 2 {
			s.class = uint8(w.bypassBits(2))
		}
	}
}

// filter runs the loop filters over a row of coding tree blocks. The last
// eight lines wait for the row below.
func (r *recon[T]) filter(w *worker, row int) {
	r.deblock(w, row, true)
	r.deblock(w, row, false)
	if w.sps.sao {
		r.offsetRow(w, row)
	}
}

// offsetRow applies the sample adaptive offsets after the deblocking of a row,
// also to the last lines of the row above.
func (r *recon[T]) offsetRow(w *worker, row int) {
	s := w.sps
	top, end := row<<s.ctb, (row+1)<<s.ctb-8
	if row > 0 {
		r.offset(w, row-1, top-8, top)
	}
	if row == s.ctbH-1 {
		end = s.h
	}
	r.offset(w, row, top, end)
}

// strength is 1 if the motion of two 4x4 blocks differs, or 0.
func (w *worker) strength(p, q int, h, hp *header) uint8 {
	a, b := &w.motion[p], &w.motion[q]
	if hp == h && *a == *b {
		return 0
	}
	a0, a1 := hp.lists[0][a.ref[0]&15], hp.lists[1][a.ref[1]&15]
	if a.ref[0] < 0 {
		a0 = nil
	}
	if a.ref[1] < 0 {
		a1 = nil
	}
	b0, b1 := h.lists[0][b.ref[0]&15], h.lists[1][b.ref[1]&15]
	if b.ref[0] < 0 {
		b0 = nil
	}
	if b.ref[1] < 0 {
		b1 = nil
	}
	far := func(u, v mv) bool {
		dx, dy := int(u.x)-int(v.x), int(u.y)-int(v.y)
		return uint(dx+3) > 6 || uint(dy+3) > 6
	}
	straight := a0 == b0 && a1 == b1
	crossed := a0 == b1 && a1 == b0
	if straight && (a0 == nil || !far(a.mv[0], b.mv[0])) && (a1 == nil || !far(a.mv[1], b.mv[1])) {
		return 0
	}
	if crossed && (a0 == nil || !far(a.mv[0], b.mv[1])) && (a1 == nil || !far(a.mv[1], b.mv[0])) {
		return 0
	}
	return 1
}

// deblock smooths the vertical or the horizontal edges between blocks in a
// row of coding tree blocks.
func (r *recon[T]) deblock(w *worker, row int, vertical bool) {
	s := w.sps
	y0, y1 := row<<s.ctb>>2, min((row+1)<<s.ctb, s.h)>>2
	marks, tx := uint8(edgeTxH|edgeMvH), uint8(edgeTxH)
	before, step := w.w4, 2
	places := uint64(0x00FF00FF00FF00FF) // where edges can be among eight blocks
	if vertical {
		marks, tx = edgeTxV|edgeMvV, edgeTxV
		before, step = 1, 4
	} else {
		places = ^uint64(0)
	}
	places &= uint64(marks) * 0x0101010101010101
	for y := y0; y < y1; y += step {
		lines := 1
		if vertical {
			lines = min(4, y1-y)
		}
		for x0 := 0; x0 < w.w4; x0 += 8 {
			found := uint64(0)
			for i := range lines {
				// Another goroutine may write the next row of blocks.
				found |= eight(w.flags[:(y+i+1)*w.w4], (y+i)*w.w4+x0)
			}
			found &= places
			for found != 0 {
				// Four parts of four lines each make an edge.
				x := bits.TrailingZeros64(found) >> 3
				if vertical {
					found &^= 0xFF << (8 * uint(x))
				} else {
					x &^= 3
					found &^= 0xFFFFFFFF << (8 * uint(x))
				}
				x += x0
				any, keep := uint8(0), uint8(0)
				var bs [4]uint8
				n, along := min(4, w.w4-x), 1
				h, hp := w.ownerAt(x, y), (*header)(nil)
				if vertical {
					n, along = lines, w.w4
					hp = w.ownerAt(x-1, y)
				} else {
					hp = w.ownerAt(x, y-1)
				}
				q := y*w.w4 + x
				for i := range n {
					if f := w.flags[q]; f&marks != 0 {
						g := w.flags[q-before]
						switch {
						case (f|g)&isIntra != 0:
							bs[i&3] = 2
						case f&tx != 0 && (f|g)&hasCoefs != 0:
							bs[i&3] = 1
						default:
							bs[i&3] = w.strength(q-before, q, h, hp)
						}
						any |= bs[i&3]
						keep |= (f | g) & noFilter
					}
					q += along
				}
				if any != 0 {
					r.deblockEdge(w, x, y, vertical, &bs, h, keep != 0)
				}
			}
		}
	}
}

// eight returns eight bytes, with zeros for those past the end.
func eight(b []uint8, at int) uint64 {
	if at+8 <= len(b) {
		return binary.LittleEndian.Uint64(b[at:])
	}
	v := uint64(0)
	for i, c := range b[at:] {
		v |= uint64(c) << (8 * uint(i))
	}
	return v
}

func (w *worker) ownerAt(x4, y4 int) *header {
	lg := w.sps.ctb - 2
	return w.owner[y4>>lg*w.sps.ctbW+x4>>lg]
}

// deblockEdge filters an edge of 16 luma samples that starts at a 4x4 block.
func (r *recon[T]) deblockEdge(w *worker, x, y int, vertical bool, bs *[4]uint8, h *header, keep bool) {
	s := w.sps
	before := w.w8
	if vertical {
		before = 1
	}
	var qps [4]int
	n := 0
	r.beta, r.tc = [4]int32{}, [4]int32{}
	chroma := false
	for i, b := range bs {
		if b == 0 {
			continue
		}
		n = i + 1
		qx, qy := x+i, y
		if vertical {
			qx, qy = x, y+i
		}
		at := qy>>1*w.w8 + qx>>1
		// Edges lie between blocks of 8x8.
		qp := (int(w.qps[at]) + int(w.qps[at-before]) + 1) >> 1
		qps[i] = qp
		r.beta[i] = int32(betaTable[min(max(qp+h.beta, 0), 51)]) << (s.depth[0] - 8)
		r.tc[i] = int32(tcTable[min(max(qp+2*int(b-1)+h.tc, 0), 53)]) << (s.depth[0] - 8)
		chroma = chroma || b == 2
	}
	top := int32(1)<<s.depth[0] - 1
	stride := r.stride[0]
	at, across, along := 4*y*stride+4*x, stride, 1
	if vertical {
		across, along = 1, stride
	}
	if keep {
		for i := range n {
			if r.beta[i] > 0 {
				p, q := w.kept(x, y, i, vertical)
				edgeLuma4(r.p[0], at+4*i*along, across, along, r.beta[i], r.tc[i], top, p, q)
			}
		}
	} else if n == 4 || vertical && 4*y+16 <= s.h || !vertical && 4*x+16 <= s.w {
		r.edgeLuma(r.p[0], at, across, along, &r.beta, &r.tc, top)
	} else {
		edgeLumaScalar(r.p[0], at, across, along, &r.beta, &r.tc, top)
	}
	if !chroma || r.planes == 1 {
		return
	}
	// Chroma edges lie on a grid of eight samples.
	if vertical && x&(2<<s.subX-1) != 0 || !vertical && y&(2<<s.subY-1) != 0 {
		return
	}
	top = int32(1)<<s.depth[1] - 1
	for c := 1; c < 3; c++ {
		tc := &r.tc
		*tc = [4]int32{}
		for i, b := range bs {
			if b == 2 {
				q := chromaQuantizer(qps[i]+w.pps.qpOffset[c], s.arrayType())
				tc[i] = int32(tcTable[min(max(q+2+h.tc, 0), 53)]) << (s.depth[1] - 8)
			}
		}
		if *tc == [4]int32{} {
			continue
		}
		stride := r.stride[c]
		at, across, along, lines := 4*y>>s.subY*stride+4*x>>s.subX, stride, 1, 16>>s.subX
		if vertical {
			across, along, lines = 1, stride, 16>>s.subY
		}
		if keep {
			for i := range n {
				if tc[i] > 0 {
					p, q := w.kept(x, y, i, vertical)
					edgeChromaPart(r.p[c], at+lines/4*i*along, across, along, lines/4, tc[i], top, p, q)
				}
			}
		} else if n == 4 {
			r.edgeChroma(r.p[c], at, across, along, lines, tc, top)
		} else {
			edgeChromaScalar(r.p[c], at, across, along, lines, tc, top)
		}
	}
}

// kept reports if the samples before and after part i of an edge must not
// change.
func (w *worker) kept(x, y, i int, vertical bool) (p, q bool) {
	at, before := y*w.w4+x+i, w.w4
	if vertical {
		at, before = (y+i)*w.w4+x, 1
	}
	return w.flags[at-before]&noFilter != 0, w.flags[at]&noFilter != 0
}

// offset applies the sample adaptive offsets to the luma lines from y0 to y1,
// and the chroma lines that go with them. They belong to one row of coding
// tree blocks. The line below must be deblocked.
func (r *recon[T]) offset(w *worker, row, y0, y1 int) {
	s := w.sps
	params := w.sao[row*s.ctbW:][:s.ctbW]
	for c := range r.planes {
		sx, sy := s.scales(c)
		a, b := y0>>sy, y1>>sy
		width, stride := s.w>>sx, r.stride[c]
		p := r.p[c]
		on := false
		for i := range params {
			on = on || params[i][c].kind != saoOff
		}
		if on {
			// The samples before the filter with a margin of one on each side.
			st := width + 2 + 32
			copy(r.buf[1:], r.above[c][:width])
			n := b - a
			for y := range n {
				copy(r.buf[(y+1)*st+1:], p[(a+y)*stride:][:width])
			}
			if y1 < s.h {
				copy(r.buf[(n+1)*st+1:], p[b*stride:][:width])
			}
			copy(r.above[c], r.buf[n*st+1:][:width])
			for i := range params {
				if params[i][c].kind != saoOff {
					r.offsetBlock(w, c, i, row, a, n, st, y0 == row<<s.ctb, y1 == min((row+1)<<s.ctb, s.h))
				}
			}
		} else {
			copy(r.above[c], p[(b-1)*stride:][:width])
		}
	}
}

// offsetBlock filters n lines of a coding tree block from line a of the plane
// on. first and last tell if they are at its top and bottom.
func (r *recon[T]) offsetBlock(w *worker, c, col, row, a, n, st int, first, last bool) {
	s := w.sps
	sx, sy := s.scales(c)
	depth := s.depth[min(c, 1)]
	o := &w.sao[row*s.ctbW+col][c]
	x0 := col << s.ctb >> sx
	bw := min(1<<s.ctb>>sx, s.w>>sx-x0)
	stride := r.stride[c]
	dst := r.p[c][a*stride+x0:]
	at := st + 1 + x0
	src := r.buf
	if o.kind == saoBand {
		r.saoBands(dst, stride, src, at, st, bw, n, &o.offset, int(o.class), depth)
	} else {
		d := [4]int{1, st, st + 1, st - 1}[o.class&3]
		r.offsets = [5]int16{o.offset[0], o.offset[1], 0, o.offset[2], o.offset[3]}
		r.saoEdges(dst, stride, src, at, st, d, bw, n, &r.offsets, int32(1)<<depth-1)
		// Put back the samples whose neighbors are out of reach.
		keep := func(x, y, w, h int) {
			for j := range h {
				copy(dst[(y+j)*stride+x:][:w], src[at+(y+j)*st+x:])
			}
		}
		// A corner on the diagonal depends on the block across it alone.
		left, right, above, below := [2]int{0, n}, [2]int{0, n}, [2]int{0, bw}, [2]int{0, bw}
		switch o.class {
		case 2:
			if first {
				left[0], above[0] = 1, 1
				if !w.reach(col, row, -1, -1) {
					keep(0, 0, 1, 1)
				}
			}
			if last {
				right[1], below[1] = n-1, bw-1
				if !w.reach(col, row, 1, 1) {
					keep(bw-1, n-1, 1, 1)
				}
			}
		case 3:
			if first {
				right[0], above[1] = 1, bw-1
				if !w.reach(col, row, 1, -1) {
					keep(bw-1, 0, 1, 1)
				}
			}
			if last {
				left[1], below[0] = n-1, 1
				if !w.reach(col, row, -1, 1) {
					keep(0, n-1, 1, 1)
				}
			}
		}
		if o.class != 1 {
			if !w.reach(col, row, -1, 0) {
				keep(0, left[0], 1, left[1]-left[0])
			}
			if !w.reach(col, row, 1, 0) {
				keep(bw-1, right[0], 1, right[1]-right[0])
			}
		}
		if o.class != 0 {
			if first && !w.reach(col, row, 0, -1) {
				keep(above[0], 0, above[1]-above[0], 1)
			}
			if last && !w.reach(col, row, 0, 1) {
				keep(below[0], n-1, below[1]-below[0], 1)
			}
		}
	}
	if s.pcmNoFilter || w.pps.bypass {
		cw, ch := 4>>sx, 4>>sy
		for y := 0; y < n; y += ch {
			flags := w.flags[(a+y)<<sy>>2*w.w4+x0<<sx>>2:]
			for x := 0; x < bw; x += cw {
				if flags[x<<sx>>2]&noFilter == 0 {
					continue
				}
				for j := range ch {
					copy(dst[(y+j)*stride+x:][:cw], src[at+(y+j)*st+x:])
				}
			}
		}
	}
}

// reach reports whether a coding tree block may use the samples of another one
// at a distance of dx, dy.
func (w *worker) reach(col, row, dx, dy int) bool {
	x, y := col+dx, row+dy
	if x < 0 || y < 0 || x >= w.sps.ctbW || y >= w.sps.ctbH {
		return false
	}
	rs := row*w.sps.ctbW + col
	return w.crossing(rs, dy*w.sps.ctbW+dx)
}
