package vp9

import "math"

// edgeStride is the distance between rows of a block that was extended past
// the edge of the picture, with room for the eight taps of the filters.
const edgeStride = 64 + 16

// kernels are the inner loops on samples. The width of a block is a multiple
// of 4, and vector versions may write more, up to a multiple of 16.
type kernels[T sample] struct {
	// across and down run a filter over the samples at src[o].
	across, down func(dst []T, ds int, src []T, o, stride, w, h int, taps *[8]int16, limit int32)
	average      func(dst []T, ds int, src []T, ss, w, h int)
	edge         func(p, q []T, o, o2, stride int, across bool, runs *[4]run, n, second, depth int)
}

func scalarKernels[T sample]() kernels[T] {
	return kernels[T]{
		across: func(dst []T, ds int, src []T, o, stride, w, h int, taps *[8]int16, limit int32) {
			filterScalar(dst, ds, src, o, stride, 1, w, h, taps, limit)
		},
		down: func(dst []T, ds int, src []T, o, stride, w, h int, taps *[8]int16, limit int32) {
			filterScalar(dst, ds, src, o, stride, stride, w, h, taps, limit)
		},
		average: averageScalar[T],
		edge:    edgeScalar[T],
	}
}

func filterScalar[T sample](dst []T, ds int, src []T, o, stride, step, w, h int, taps *[8]int16, limit int32) {
	for y := range h {
		d := dst[y*ds:][:w]
		at := o + y*stride - 3*step
		for x := range d {
			s := int32(64)
			p := at + x
			for _, t := range taps {
				s += int32(t) * int32(src[p])
				p += step
			}
			d[x] = T(min(max(s>>7, 0), limit))
		}
	}
}

func averageScalar[T sample](dst []T, ds int, src []T, ss, w, h int) {
	for y := range h {
		d, s := dst[y*ds:][:w], src[y*ss:][:w]
		for x := range d {
			d[x] = T((uint32(d[x]) + uint32(s[x]) + 1) >> 1)
		}
	}
}

var filters = [4]*[16][8]int16{&regularTaps, &smoothTaps, &sharpTaps, &bilinearTaps}

// scale says how the size of a reference relates to that of the picture.
type scale struct {
	valid, on    bool
	x, y         int // the ratio times 1<<14
	xStep, yStep int // from one sample to the next, times 16
}

func (s *scale) set(r *picture, w, h int) {
	*s = scale{valid: scalable(r, w, h), on: r.w != w || r.h != h}
	if s.valid && s.on {
		s.x, s.y = r.w<<14/w, r.h<<14/h
		s.on = s.x != 1<<14 || s.y != 1<<14
		s.xStep, s.yStep = 16*s.x>>14, 16*s.y>>14
	}
}

// predictInter makes a block from one or two other pictures.
func (b *builder[T]) predictInter(k *block) {
	j := b.j
	p := j.p
	taps := filters[k.filter&3]
	var src reference[T]
	for i, ref := range k.ref {
		if ref <= refIntra {
			break
		}
		r, s := j.refs[ref-refLast], &j.scales[ref-refLast]
		if r == nil || !s.valid {
			p.damaged.Store(true)
			if i == 0 {
				b.gray(k)
			}
			continue
		}
		if s.on {
			r.Wait(math.MaxInt32)
		} else {
			low := int(k.mv[i].y)
			if k.size < block8x8 {
				for _, v := range k.mvs {
					low = max(low, int(v[i].y))
				}
			}
			// The filter for chroma reads the most.
			low = 8*(int(k.y)+int(unitsHigh[k.size])) + low>>3 + 12
			r.Wait(max(low, 1))
		}
		from := planesIn[T](r)
		for c := range 3 {
			ssx, ssy := p.shiftX(c), p.shiftY(c)
			// Field by field, as copies of the whole would stall.
			src.p, src.stride = from[c], r.stride[c]
			src.w, src.h = (r.w+ssx)>>ssx, (r.h+ssy)>>ssy
			px, py := int(k.x)*8>>ssx, int(k.y)*8>>ssy
			if s.on {
				b.predictScaled(k, c, i, &src, s, taps)
				continue
			}
			w, h := j.visible(k, ssx, ssy)
			dst := b.pix[c]
			stride := p.stride[c]
			if k.size >= block8x8 {
				v := k.mv[i]
				b.predict(dst[py*stride+px:], stride, &src, px, py, 4*w, 4*h, int(v.x)<<(1-ssx), int(v.y)<<(1-ssy), taps, i > 0)
				continue
			}
			for y := range h {
				for x := range w {
					v := k.smallVector(i, x, y, ssx, ssy)
					b.predict(dst[(py+4*y)*stride+px+4*x:], stride, &src, px+4*x, py+4*y, 4, 4, int(v.x)<<(1-ssx), int(v.y)<<(1-ssy), taps, i > 0)
				}
			}
		}
	}
}

// gray fills a block that has nothing to be predicted from. The memory may
// have parts of an earlier picture in it.
func (b *builder[T]) gray(k *block) {
	p := b.j.p
	for c := range 3 {
		ssx, ssy := p.shiftX(c), p.shiftY(c)
		w, h := b.j.visible(k, ssx, ssy)
		at := int(k.y)*8>>ssy*p.stride[c] + int(k.x)*8>>ssx
		for y := range 4 * h {
			fill(b.pix[c][at+y*p.stride[c]:][:4*w], T(1)<<(b.j.h.depth-1))
		}
	}
}

// smallVector returns the vector for 4x4 samples of a plane of a block that is
// smaller than 8x8: the average if they stand for several blocks of luma.
func (k *block) smallVector(i, x, y, ssx, ssy int) mv {
	m := &k.mvs
	half := func(a, b int16) int16 {
		v := int(a) + int(b)
		if v < 0 {
			return int16(-((1 - v) >> 1))
		}
		return int16((v + 1) >> 1)
	}
	switch {
	case ssx+ssy == 0:
		return m[2*y+x][i]
	case ssx+ssy == 2:
		var sx, sy int
		for n := range m {
			sx += int(m[n][i].x)
			sy += int(m[n][i].y)
		}
		return mv{y: quarter(sy), x: quarter(sx)}
	case ssx == 1:
		a, b := m[y][i], m[y+1][i] // as libvpx does it, not 2*y
		return mv{y: half(a.y, b.y), x: half(a.x, b.x)}
	}
	a, b := m[x][i], m[x+2][i]
	return mv{y: half(a.y, b.y), x: half(a.x, b.x)}
}

// quarter divides by four, rounding halves away from zero.
func quarter(v int) int16 {
	if v < 0 {
		return int16(-((2 - v) >> 2))
	}
	return int16((v + 2) >> 2)
}

// reference is a plane of a reference picture.
type reference[T sample] struct {
	p            []T
	stride, w, h int
}

// predict makes a block at (x, y) from the samples of a reference moved by a
// vector in sixteenths of a sample. The second prediction of a block is
// averaged with the first.
func (b *builder[T]) predict(dst []T, ds int, r *reference[T], x, y, w, h, vx, vy int, taps *[16][8]int16, second bool) {
	x, y = x+vx>>4, y+vy>>4
	vx, vy = vx&15, vy&15
	src, o, stride := r.p, y*r.stride+x, r.stride
	// Without a filter in a direction no samples around the block matter.
	ax, ay := min(vx, 1), min(vy, 1)
	if x < 3*ax || y < 3*ay || x+w+4*ax > r.w || y+h+4*ay > r.h {
		b.extend(r, x-3, y-3, w+7, h+7)
		src, o, stride = b.edge[:], 3*edgeStride+3, edgeStride
	}
	limit := int32(1)<<b.j.h.depth - 1
	out, os := dst, ds
	if second {
		out, os = b.block[:], 64
	}
	switch {
	case vx|vy == 0:
		if second {
			b.kernels.average(dst, ds, src[o:], stride, w, h)
			return
		}
		for i := range h {
			copy(dst[i*ds:][:w], src[o+i*stride:][:w])
		}
	case vy == 0:
		b.kernels.across(out, os, src, o, stride, w, h, &taps[vx], limit)
	case vx == 0:
		b.kernels.down(out, os, src, o, stride, w, h, &taps[vy], limit)
	default:
		b.kernels.across(b.rows[:], 64, src, o-3*stride, stride, w, h+7, &taps[vx], limit)
		b.kernels.down(out, os, b.rows[:], 3*64, 64, w, h, &taps[vy], limit)
	}
	if second {
		b.kernels.average(dst, ds, out, os, w, h)
	}
}

// extend copies a block, with samples outside of the picture like the nearest
// ones inside.
func (b *builder[T]) extend(r *reference[T], x, y, w, h int) {
	for i := range h {
		row := r.p[min(max(y+i, 0), r.h-1)*r.stride:][:r.w]
		e := b.edge[i*edgeStride:][:w]
		lead := min(max(-x, 0), w)
		fill(e[:lead], row[0])
		n := lead
		if from := x + lead; lead < w && from < r.w {
			n += copy(e[lead:], row[from:])
		}
		fill(e[n:], row[r.w-1])
	}
}

// scaledSpace is memory for references of another size.
type scaledSpace[T sample] struct {
	border [160 * 160]T
	rows   [64 * 160]T
}

// predictScaled is for references of another size. It repeats how libvpx
// rounds positions and extends the picture, as streams depend on both.
func (b *builder[T]) predictScaled(k *block, c, i int, r *reference[T], s *scale, taps *[16][8]int16) {
	if b.scaled == nil {
		b.scaled = new(scaledSpace[T])
	}
	p := b.j.p
	ssx, ssy := p.shiftX(c), p.shiftY(c)
	bw, bh := max(int(unitsWide[k.size])*8>>ssx, 4), max(int(unitsHigh[k.size])*8>>ssy, 4)
	if k.size >= block8x8 {
		b.scaledBlock(k, c, i, r, s, taps, k.mv[i], 0, 0, bw, bh, bw, bh)
		return
	}
	for y := 0; y < bh; y += 4 {
		for x := 0; x < bw; x += 4 {
			b.scaledBlock(k, c, i, r, s, taps, k.smallVector(i, x/4, y/4, ssx, ssy), x, y, 4, 4, bw, bh)
		}
	}
}

func (b *builder[T]) scaledBlock(k *block, c, i int, r *reference[T], s *scale, taps *[16][8]int16, v mv, x, y, w, h, bw, bh int) {
	j := b.j
	p := j.p
	ssx, ssy := p.shiftX(c), p.shiftY(c)
	sx := func(v int) int { return int(int64(v) * int64(s.x) >> 14) }
	sy := func(v int) int { return int(int64(v) * int64(s.y) >> 14) }
	// Vectors end at a distance from the edges of the picture.
	clamp := func(v int16, ss, at, units, all, size int) int {
		low, high := -64*at<<(1-ss), 64*(all-units-at)*(1<<(1-ss))
		return min(max(int(v)<<(1-ss), low-(4+size)<<4), high+(4+size)<<4-16)
	}
	vx := clamp(v.x, ssx, int(k.x), int(unitsWide[k.size]), j.cols, bw)
	vy := clamp(v.y, ssy, int(k.y), int(unitsHigh[k.size]), j.rows, bh)

	px, py := int(k.x)*8>>ssx+x, int(k.y)*8>>ssy+y
	x0, y0 := sx(px), sy(py)
	vx = sx(vx) + sx((int(k.x)*8+x)<<4)&15
	vy = sy(vy) + sy((int(k.y)*8+y)<<4)&15
	x16, y16 := sx(px<<4)+vx, sy(py<<4)+vy
	fx, fy := vx&15, vy&15
	x0 += vx >> 4
	y0 += vy >> 4
	x1, y1 := (x16+(w-1)*s.xStep)>>4+1, (y16+(h-1)*s.yStep)>>4+1
	padX, padY := 0, 0
	if fx != 0 || s.xStep != 16 {
		x0, x1, padX = x0-3, x1+4, 3
	}
	if fy != 0 || s.yStep != 16 {
		y0, y1, padY = y0-3, y1+4, 3
	}
	outside := func(v, n int) bool { return v < 0 || v >= n }
	src, o, stride := r.p, (y0+padY)*r.stride+x0+padX, r.stride
	if outside(x0, r.w) || outside(x1, r.w) || outside(y0, r.h) || outside(y1, r.h) {
		stride = min(max(x1-x0+1, 1), 160)
		border := b.scaled.border[:]
		for n := range min(max(y1-y0+1, 1), 160) {
			row := r.p[min(max(y0+n, 0), r.h-1)*r.stride:][:r.w]
			for m := range stride {
				border[n*stride+m] = row[min(max(x0+m, 0), r.w-1)]
			}
		}
		src, o = border, padY*stride+padX
	}
	limit := int32(1)<<j.h.depth - 1
	// Reads can go past the block, and in damaged streams out of the picture.
	at := func(o int) int32 { return int32(src[min(max(o, 0), len(src)-1)]) }
	rows := &b.scaled.rows
	for n := range min(((h-1)*s.yStep+fy)>>4+8, 160) {
		o := o + (n-3)*stride
		for m := range w {
			pos := fx + m*s.xStep
			sum := int32(64)
			for t, f := range taps[pos&15] {
				if f != 0 {
					sum += int32(f) * at(o+pos>>4+t-3)
				}
			}
			rows[n*64+m] = T(min(max(sum>>7, 0), limit))
		}
	}
	ds := p.stride[c]
	dst := b.pix[c][py*ds+px:]
	for n := range h {
		pos := fy + n*s.yStep
		f := &taps[pos&15]
		from := rows[pos>>4*64:]
		d := dst[n*ds:][:w]
		for m := range d {
			sum := int32(64)
			for t := range f {
				sum += int32(f[t]) * int32(from[t*64+m])
			}
			v := T(min(max(sum>>7, 0), limit))
			if i > 0 {
				v = T((uint32(d[m]) + uint32(v) + 1) >> 1)
			}
			d[m] = v
		}
	}
}
