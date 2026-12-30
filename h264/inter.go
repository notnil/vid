package h264

import "github.com/notnil/vid/internal/pel"

// inter predicts the macroblock from other pictures.
func (c *recon[T]) inter(w *worker) {
	switch w.shape {
	case shape16x16:
		c.part(w, 0, 0, 4, 4, w.subPred[0])
	case shape16x8:
		c.part(w, 0, 0, 4, 2, w.subPred[0])
		c.part(w, 0, 2, 4, 2, w.subPred[1])
	case shape8x16:
		c.part(w, 0, 0, 2, 4, w.subPred[0])
		c.part(w, 2, 0, 2, 4, w.subPred[1])
	default:
		if w.kind&mbDirect != 0 && w.uniform() {
			c.part(w, 0, 0, 4, 4, w.subPred[0])
			return
		}
		for i := range 4 {
			x, y, use := i&1*2, i&2, w.subPred[i]
			switch w.sub[i] {
			case sub8x8:
				c.part(w, x, y, 2, 2, use)
			case sub8x4:
				c.part(w, x, y, 2, 1, use)
				c.part(w, x, y+1, 2, 1, use)
			case sub4x8:
				c.part(w, x, y, 1, 2, use)
				c.part(w, x+1, y, 1, 2, use)
			default:
				for k := range 4 {
					c.part(w, x+k&1, y+k>>1, 1, 1, use)
				}
			}
		}
	}
}

// uniform reports if all of the macroblock moves in the same way.
func (w *worker) uniform() bool {
	for l := range 2 {
		r, v := &w.refs[l], &w.mvs[l]
		r0, v0 := r[at(0, 0)], v[at(0, 0)]
		if r[at(2, 0)] != r0 || r[at(0, 2)] != r0 || r[at(2, 2)] != r0 {
			return false
		}
		if r0 < 0 {
			continue
		}
		same := [4]mv{v0, v0, v0, v0}
		for y := range 4 {
			if *(*[4]mv)(v[at(0, y):]) != same {
				return false
			}
		}
	}
	return true
}

// part predicts bw x bh blocks at x, y with the lists in use.
func (c *recon[T]) part(w *worker, x, y, bw, bh int, use uint8) {
	dst, stride := &c.dst, &c.dstStride
	planes := 1
	if c.ch > 0 {
		planes = 3
	}
	for p := range planes {
		o, s := c.origin(w, p)
		if p == 0 {
			o += 4*y*s + 4*x
		} else {
			o += c.ch/4*y*s + c.cw/4*x
		}
		dst[p], stride[p] = c.p[p][o:], s
	}
	i := at(x, y)
	r0, r1 := int(w.refs[0][i]), int(w.refs[1][i])
	s := w.s
	size := &[3][2]int{{4 * bw, 4 * bh}, {c.cw / 4 * bw, c.ch / 4 * bh}, {c.cw / 4 * bw, c.ch / 4 * bh}}
	if use != 3 {
		l, r := 0, r0
		if use == 2 {
			l, r = 1, r1
		}
		c.fetch(w, l, r, x, y, bw, bh, w.mvs[l][i], dst, stride)
		if s.weighted {
			if w.mbaff && w.field {
				r >>= 1
			}
			k := &s.weights[l][r]
			for p := range planes {
				d := s.denom[min(p, 1)]
				if k.w[p] == 1<<d && k.o[p] == 0 {
					continue
				}
				c.weigh(dst[p], stride[p], size[p][0], size[p][1], int32(k.w[p]), int32(k.o[p]), uint(d), c.top[min(p, 1)])
			}
		}
		return
	}
	c.fetch(w, 0, r0, x, y, bw, bh, w.mvs[0][i], dst, stride)
	other := &c.second
	c.fetch(w, 1, r1, x, y, bw, bh, w.mvs[1][i], other, &c.otherStride)
	for p := range planes {
		w0, w1, off, d := int32(32), int32(32), int32(0), uint(5)
		if w.implicit {
			w1 = 32 + int32(s.dirs.weight[w.tableMode()][r0][r1])
			w0 = 64 - w1
		} else if s.weighted {
			a, b := r0, r1
			if w.mbaff && w.field {
				a, b = a>>1, b>>1
			}
			k0, k1 := &s.weights[0][a], &s.weights[1][b]
			w0, w1 = int32(k0.w[p]), int32(k1.w[p])
			off = (int32(k0.o[p]) + int32(k1.o[p]) + 1) >> 1
			d = uint(s.denom[min(p, 1)])
		}
		if w0 == w1 && w0 == 1<<d && off == 0 {
			c.mix(dst[p], stride[p], other[p], 16, size[p][0], size[p][1])
		} else {
			c.blend(dst[p], stride[p], other[p], 16, size[p][0], size[p][1], w0, w1, off, d, c.top[min(p, 1)])
		}
	}
}

// fetch predicts a partition from one reference.
func (c *recon[T]) fetch(w *worker, l, r, x, y, bw, bh int, v mv, dst *[3][]T, stride *[3]int) {
	var pic *picture
	part := uint8(whole)
	if w.mbaff && w.field {
		pic = w.s.lists[l][r>>1&31].pic
		part = w.parity(r)
	} else {
		e := &w.s.lists[l][r&31]
		pic, part = e.pic, e.part
	}
	height := 16 * w.mbh
	py := 16*w.mby + 4*y
	lines, start := 1, 0
	if part != whole {
		height /= 2
		py = w.mby>>1*16 + 4*y
		lines = 2
		start = int(part) - 1
	}
	px := 16*w.mbx + 4*x
	width := 16 * w.mbw
	if pic != w.pic {
		last := min(max(py+int(v.y)>>2+4*bh+3, 1), height)
		pic.wait(last * lines)
	}
	src := planes[T](pic)
	s := lines * pic.stride[0]
	fx, fy := int(v.x)&3, int(v.y)&3
	for p := range 3 {
		if p > 0 && c.cw != 16 {
			break
		}
		base := src[p][start*pic.stride[p]:]
		from, o, ss := c.block(base, s, px+int(v.x)>>2, py+int(v.y)>>2, 4*bw, 4*bh, min(fx, 1)*5, min(fy, 1)*5, width, height)
		c.luma(dst[p], stride[p], from, o, ss, 4*bw, 4*bh, fx, fy, c.top[min(p, 1)])
	}
	if c.cw != 8 {
		return
	}
	s = lines * pic.stride[1]
	vy := int(v.y)
	cy := py
	n := 4 * bh
	var fc int
	if c.ch == 8 {
		if part != whole {
			// Lines of the two fields are a quarter of a sample apart.
			vy += 2 * (w.mby&1 - start)
		}
		cy, n, fc = py/2+vy>>3, 2*bh, vy&7
		height /= 2
	} else {
		cy, fc = py+vy>>2, vy&3*2
	}
	fx = int(v.x) & 7
	for p := 1; p < 3; p++ {
		base := src[p][start*pic.stride[p]:]
		from, o, ss := c.block(base, s, px/2+int(v.x)>>3, cy, 2*bw, n, min(fx, 1), min(fc, 1), width/2, height)
		c.chroma(dst[p], stride[p], from[o:], ss, 2*bw, n, fx, fc)
	}
}

// block finds w x h samples at x, y of a plane, with moreX and moreY around them
// in all: five where a luma filter is in use, two of which are before the
// block, one after the block for chroma, or none. Where they reach over the
// edge the nearest sample inside is repeated. The block is at from[o].
func (c *recon[T]) block(src []T, stride, x, y, w, h, moreX, moreY, width, height int) (from []T, o, ss int) {
	left, up := moreX>>1, moreY>>1
	x0, y0 := x-left, y-up
	w += moreX
	h += moreY
	if x0 >= 0 && y0 >= 0 && x0+w <= width && y0+h <= height {
		return src, y*stride + x, stride
	}
	const wide = 48
	pel.Around(c.edge[:], wide, src, stride, x0, y0, w, h, width, height)
	return c.edge[:], up*wide + left, wide
}
