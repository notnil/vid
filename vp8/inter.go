package vp8

// taps is an interpolation filter. The third tap is for the sample itself.
type taps [6]int16

func filterRowsScalar(dst []uint8, ds int, src []uint8, o, stride, step, h int, t *taps) {
	for y := range h {
		d := (*[16]uint8)(dst[y*ds:])
		at := o + y*stride
		for i := range d {
			p := at + i
			d[i] = clip8((int32(t[0])*int32(src[p-2*step]) + int32(t[1])*int32(src[p-step]) + int32(t[2])*int32(src[p]) +
				int32(t[3])*int32(src[p+step]) + int32(t[4])*int32(src[p+2*step]) + int32(t[5])*int32(src[p+3*step]) + 64) >> 7)
		}
	}
}

func filterAcrossScalar(dst []uint8, ds int, src []uint8, o, stride, h int, t *taps) {
	filterRowsScalar(dst, ds, src, o, stride, 1, h, t)
}

func filterDownScalar(dst []uint8, ds int, src []uint8, o, stride, h int, t *taps) {
	filterRowsScalar(dst, ds, src, o, stride, stride, h, t)
}

// plane is one component of a reference picture.
type plane struct {
	p      []uint8
	stride int
	w, h   int
}

// predict makes a block from a reference. The vector is in eighths of a
// sample.
func (w *worker) predict(dst []uint8, ds int, r *plane, x, y, bw, bh, vx, vy int) {
	x, y = x+vx>>3, y+vy>>3
	vx, vy = vx&7, vy&7
	src, o, stride := r.p, y*r.stride+x, r.stride
	if vx != 0 && (x < 2 || x+bw+3 > r.w) || vy != 0 && (y < 2 || y+bh+4 > r.h) || x < 0 || y < 0 || x+bw > r.w || y+bh > r.h {
		// Samples outside are like the nearest ones inside.
		const es = edgeStride
		for j := range bh + 6 {
			row := r.p[min(max(y-2+j, 0), r.h-1)*r.stride:][:r.w]
			e := w.edge[j*es:][:bw+5]
			lead := min(max(2-x, 0), bw+5)
			for i := range lead {
				e[i] = row[0]
			}
			n := 0
			if from := x - 2 + lead; lead < len(e) && from < r.w {
				n = copy(e[lead:], row[from:])
			}
			for i := lead + n; i < len(e); i++ {
				e[i] = row[r.w-1]
			}
		}
		src, o, stride = w.edge[:], 2*es+2, es
	}
	if vx|vy == 0 {
		copyBlock(dst, ds, src[o:], stride, bw, bh)
		return
	}
	if bw < 16 && hasAVX2 {
		switch {
		case vy == 0:
			narrowAcross(dst, ds, src, o, stride, bw, bh, &w.filters[vx])
		case vx == 0:
			narrowDown(dst, ds, src, o, stride, bw, bh, &w.filters[vy])
		default:
			narrowAcross(w.rows[:], 16, src, o-2*stride, stride, 8, bh+5, &w.filters[vx])
			narrowDown(dst, ds, w.rows[:], 32, 16, bw, bh, &w.filters[vy])
		}
		return
	}
	out, os := dst, ds
	if bw < 16 {
		out, os = w.block[:], 16
	}
	switch {
	case vy == 0:
		filterAcross(out, os, src, o, stride, bh, &w.filters[vx])
	case vx == 0:
		filterDown(out, os, src, o, stride, bh, &w.filters[vy])
	default:
		filterAcross(w.rows[:], 16, src, o-2*stride, stride, bh+5, &w.filters[vx])
		filterDown(out, os, w.rows[:], 32, 16, bh, &w.filters[vy])
	}
	if bw < 16 {
		copyBlock(dst, ds, w.block[:], 16, bw, bh)
	}
}

// inter predicts a macroblock from another picture. V goes 8 bytes after U.
func (w *worker) inter(x, y int, mb *macroblock, luma []uint8, stride int, b []uint8, bs int) {
	ref := w.refs[mb.ref]
	var planes [3]plane
	for c := range planes {
		// Field by field, as copies of the whole would stall.
		p := &planes[c]
		p.p, p.stride, p.w, p.h = ref.pix[c], ref.stride[c], 16*w.mbw, ref.rows[c]
		if c > 0 {
			p.w = 8 * w.mbw
		}
	}
	mask := -1
	if w.h.whole {
		mask = ^7
	}
	if !mb.split {
		v := mb.mv
		w.await(ref, 16*y+16+int(v.y)>>2)
		w.predict(luma, stride, &planes[0], 16*x, 16*y, 16, 16, 2*int(v.x), 2*int(v.y))
		cx, cy := int(v.x)&mask, int(v.y)&mask
		w.predict(b, bs, &planes[1], 8*x, 8*y, 8, 8, cx, cy)
		w.predict(b[8:], bs, &planes[2], 8*x, 8*y, 8, 8, cx, cy)
		return
	}
	low := 0
	for i := range mb.mvs {
		low = max(low, i&^3+4+int(mb.mvs[i].y)>>2)
	}
	w.await(ref, 16*y+low)
	if mb.part == 3 {
		for i, v := range mb.mvs {
			bx, by := i&3*4, i>>2*4
			w.predict(luma[by*stride+bx:], stride, &planes[0], 16*x+bx, 16*y+by, 4, 4, 2*int(v.x), 2*int(v.y))
		}
	} else {
		for i := range 4 {
			bx, by := i&1*8, i>>1*8
			v := mb.mvs[by+bx/4]
			w.predict(luma[by*stride+bx:], stride, &planes[0], 16*x+bx, 16*y+by, 8, 8, 2*int(v.x), 2*int(v.y))
		}
	}
	for i := range 4 {
		bx, by := i&1*4, i>>1*4
		k := 2*by + bx/2
		v0, v1, v2, v3 := mb.mvs[k], mb.mvs[k+1], mb.mvs[k+4], mb.mvs[k+5]
		cx := quarter(int(v0.x)+int(v1.x)+int(v2.x)+int(v3.x)) & mask
		cy := quarter(int(v0.y)+int(v1.y)+int(v2.y)+int(v3.y)) & mask
		o := by*bs + bx
		w.predict(b[o:], bs, &planes[1], 8*x+bx, 8*y+by, 4, 4, cx, cy)
		w.predict(b[o+8:], bs, &planes[2], 8*x+bx, 8*y+by, 4, 4, cx, cy)
	}
}

// quarter divides by four, rounding to the nearest and halves away from zero.
func quarter(v int) int {
	if v < 0 {
		return -((2 - v) >> 2)
	}
	return (v + 2) >> 2
}

// await waits until the samples above a row of luma are final in a reference,
// along with what the filters read below it.
func (w *worker) await(ref *picture, row int) { ref.Wait(min(max(row+8, 1), 16*w.mbh)) }
