package h265

// inter predicts a block from other pictures.
func (r *recon[T]) inter(w *worker, x, y, pw, ph int, m *motion) {
	var dst [3][]T
	for c := range r.planes {
		sx, sy := w.sps.scales(c)
		dst[c] = r.p[c][y>>sy*r.stride[c]+x>>sx:]
	}
	r.interTo(w, &dst, &r.stride, x, y, pw, ph, m)
}

// interTo writes the prediction for a block to other planes.
func (r *recon[T]) interTo(w *worker, to *[3][]T, strides *[3]int, x, y, pw, ph int, m *motion) {
	s, h := w.sps, w.s.header
	var pics [2][3][]T
	for l, ref := range m.ref {
		if ref >= 0 {
			pic := h.lists[l][ref&15]
			pic.wait(min(max(y+ph+int(m.mv[l].y)>>2+4, 1), s.h))
			pics[l] = planes[T](pic)
		}
	}
	both := m.ref[0] >= 0 && m.ref[1] >= 0
	for c := range r.planes {
		sx, sy := s.scales(c)
		bw, bh := pw>>sx, ph>>sy
		stride, dst := strides[c], to[c]
		depth := s.depth[min(c, 1)]
		if depth > 12 {
			r.interWide(w, dst, stride, x>>sx, y>>sy, bw, bh, c, m, &pics)
			continue
		}
		top := int32(1)<<depth - 1
		down := uint(14 - depth)
		copied := false
		for l, ref := range m.ref {
			if ref < 0 {
				continue
			}
			v := m.mv[l]
			src, o, ss, fx, fy := r.locate(w, pics[l][c], x>>sx, y>>sy, bw, bh, c, v)
			if !both && !h.weighted && fx|fy == 0 {
				for j := range bh {
					copy(dst[j*stride:][:bw], src[o+j*ss:])
				}
				copied = true
				continue
			}
			if c == 0 {
				r.luma(r.pred[l][:], src, o, ss, bw, bh, fx, fy, uint(depth-8), &r.rows)
			} else {
				r.chroma(r.pred[l][:], src, o, ss, bw, bh, fx, fy, uint(depth-8), &r.rows)
			}
		}
		if !both {
			l := 0
			if m.ref[0] < 0 {
				l = 1
			}
			t := &h.weights[l][m.ref[l]&15]
			d := uint(h.denom[min(c, 1)])
			if h.weighted && (t.w[c] != 1<<d || t.o[c] != 0) {
				r.weigh(dst, stride, r.pred[l][:], bw, bh, t.w[c], t.o[c], d+down, top)
			} else if !copied {
				r.put(dst, stride, r.pred[l][:], bw, bh, down, top)
			}
			continue
		}
		t0, t1 := &h.weights[0][m.ref[0]&15], &h.weights[1][m.ref[1]&15]
		d := uint(h.denom[min(c, 1)])
		if h.weighted && (t0.w[c] != 1<<d || t1.w[c] != 1<<d || t0.o[c]|t1.o[c] != 0) {
			r.blend(dst, stride, r.pred[0][:], r.pred[1][:], bw, bh, t0.w[c], t1.w[c], t0.o[c]+t1.o[c]+1, d+down, top)
		} else {
			r.mix(dst, stride, r.pred[0][:], r.pred[1][:], bw, bh, down+1, top)
		}
	}
}

// locate finds the block that a vector points to, and the fraction of the
// vector in quarters for luma and eighths for chroma samples. Where the block
// and its surroundings reach over the edge of the picture it makes a copy with
// the nearest samples inside.
func (r *recon[T]) locate(w *worker, src []T, x, y, bw, bh, c int, v mv) (from []T, o, ss, fx, fy int) {
	sx, sy := w.sps.scales(c)
	fx, fy = int(v.x)&(4<<sx-1), int(v.y)&(4<<sy-1)
	x += int(v.x) >> (2 + sx)
	y += int(v.y) >> (2 + sy)
	before, more := 3, 7
	if c > 0 {
		fx <<= 1 - sx
		fy <<= 1 - sy
		before, more = 1, 3
	}
	width, height := w.sps.w>>sx, w.sps.h>>sy
	ss = r.stride[c]
	x0, y0, bw, bh := x-before, y-before, bw+more, bh+more
	if x0 >= 0 && y0 >= 0 && x0+bw <= width && y0+bh <= height {
		return src, y*ss + x, ss, fx, fy
	}
	for j := range bh {
		line := src[min(max(y0+j, 0), height-1)*ss:][:width]
		row := r.edge[j*edgeStride:][:bw]
		if x0 >= 0 && x0+bw <= width {
			copy(row, line[x0:])
			continue
		}
		for i := range row {
			row[i] = line[min(max(x0+i, 0), width-1)]
		}
	}
	return r.edge[:], before*edgeStride + before, edgeStride, fx, fy
}

// interWide is inter for one plane with samples of more than 12 bits.
func (r *recon[T]) interWide(w *worker, dst []T, stride, x, y, bw, bh, c int, m *motion, pics *[2][3][]T) {
	h := w.s.header
	depth := w.sps.depth[min(c, 1)]
	top := int32(1)<<depth - 1
	down := uint(max(2, 14-depth))
	for l, ref := range m.ref {
		if ref < 0 {
			continue
		}
		src, o, ss, fx, fy := r.locate(w, pics[l][c], x, y, bw, bh, c, m.mv[l])
		taps := chromaTaps[fx][:]
		tapsV := chromaTaps[fy][:]
		if c == 0 {
			taps, tapsV = lumaTaps[fx][:], lumaTaps[fy][:]
		}
		interpolate(r.wide[l][:], src, o, ss, bw, bh, taps, tapsV, fx, fy, uint(min(4, depth-8)), down)
	}
	scale, off, d := [2]int64{}, int64(0), down
	if h.weighted {
		d += uint(h.denom[min(c, 1)])
	}
	for l, ref := range m.ref {
		if ref < 0 {
			continue
		}
		scale[l] = 1
		if h.weighted {
			t := &h.weights[l][ref&15]
			scale[l] = int64(t.w[c])
			off += int64(t.o[c])
		}
	}
	round := off<<d + 1<<(d-1)
	if m.ref[0] >= 0 && m.ref[1] >= 0 {
		round = (off + 1) << d
		d++
	}
	p, q := r.wide[0][:], r.wide[1][:]
	for j := range bh {
		row := dst[j*stride:][:bw]
		for i := range row {
			o := j*predStride + i
			row[i] = T(min(max((int64(p[o])*scale[0]+int64(q[o])*scale[1]+round)>>d, 0), int64(top)))
		}
	}
}
