package av1

import "math"

// interSpace is the memory for prediction from other pictures.
type interSpace[T sample] struct {
	mid    [midStride * (128 + 8)]int16 // between the two directions of a filter
	pair   [2][128 * 128]int16          // predictions with more precision
	mask   [128 * 128]uint8
	lap    [64 * 128]T // what is blended in
	warped [64]int16
	border [borderStride * (2*128 + 16)]T
}

const (
	midStride    = 128
	borderStride = 2*128 + 32
)

// scale is the size of a reference relative to this frame.
type scale struct {
	on           bool
	x, y         int // the ratio times 1<<14
	xStep, yStep int // from one sample to the next, times 1<<10
}

func (s *scale) set(r *picture, w, h int) {
	*s = scale{on: r.w != w || r.h.h != h}
	if s.on {
		s.x, s.y = (r.w<<14+w>>1)/w, (r.h.h<<14+h>>1)/h
		s.xStep, s.yStep = (s.x+8)>>4, (s.y+8)>>4
	}
}

func (r *builder[T]) interBlock(c *cursor, b *block) {
	r.predictInter(c, b)
	if b.skip {
		return
	}
	d := r.d
	dim := &blockDimensions[b.bs]
	bx, by := int(b.bx), int(b.by)
	w4, h4 := min(int(dim[0]), d.bw-bx), min(int(dim[1]), d.bh-by)
	d.eachCopied(b, w4, h4, func(tx, p, x, y int) {
		if p == 0 {
			r.addResidual(c, tx, 0, bx+x, by+y)
		} else {
			r.addResidual(c, tx, p, bx>>d.sx+x, by>>d.sy+y)
		}
	})
}

// predictInter predicts a block from samples elsewhere.
func (r *builder[T]) predictInter(c *cursor, b *block) {
	d := r.d
	dim := &blockDimensions[b.bs]
	bx, by := int(b.bx), int(b.by)
	bw4, bh4 := int(dim[0]), int(dim[1])
	switch {
	case d.h.intra:
		r.copyPlane(0, bx*4, by*4, bw4*4, bh4*4, b.mv[0])
		if b.chroma {
			for p := 1; p < 3; p++ {
				r.copyPlane(p, bx>>d.sx*4, by>>d.sy*4, max(bw4*4>>d.sx, 4), max(bh4*4>>d.sy, 4), b.mv[0])
			}
		}
	case b.join != joinNone:
		r.pairBlock(b, bw4, bh4)
	default:
		r.singleBlock(c, b, bw4, bh4, min(bw4, d.bw-bx), min(bh4, d.bh-by))
	}
}

// target is where a prediction goes: to samples, or with more precision to
// what is joined later.
type target[T sample] struct {
	dst    []T
	stride int
	pair   []int16 // the stride is the width
}

func (r *builder[T]) singleBlock(c *cursor, b *block, bw4, bh4, w4, h4 int) {
	d := r.d
	bx, by := int(b.bx), int(b.by)
	ref := int(b.ref[0])
	var w *warp
	if b.motion == motionWarped {
		w = &c.o.warps[c.warp]
		c.warp++
	} else if b.mode == modeGlobal {
		w = &d.warps[ref]
	}
	if w != nil && (w.typ == warpNone || min(bw4, bh4) == 1) {
		w = nil
	}
	for p := range d.planes() {
		if p > 0 && !b.chroma {
			break
		}
		sx, sy := subOf(p, d.sx), subOf(p, d.sy)
		var to target[T]
		to.dst, to.stride = r.at(p, bx>>sx, by>>sy)
		pw, ph := bw4*4>>sx, bh4*4>>sy
		if p > 0 && (pw < 4 || ph < 4) {
			if r.smallChroma(b, p, to, pw, ph) {
				continue
			}
			pw, ph = max(pw, 4), max(ph, 4)
		}
		x, y := bx>>sx*4, by>>sy*4
		if w != nil && min(pw, ph) >= 8 {
			r.warpPlane(to, p, x, y, pw, ph, ref, w)
		} else {
			r.move(to, p, x, y, pw, ph, ref, b.mv[0], b.filter)
			if b.motion == motionOverlapped {
				r.overlap(b, p, to, bw4, bh4, w4, h4)
			}
		}
		if b.blend != blendNone {
			lap := r.inter.lap[:]
			r.predict(lap, pw, p, int(b.blendMode), 0, x>>2, y>>2, pw>>2, ph>>2, false, false, false)
			r.k.blend(to.dst, to.stride, lap, pw, ph, blendMask(b, sx, sy))
		}
	}
}

// smallChroma predicts a chroma block that belongs to several luma blocks, each
// part with the vector of its own. It fails if one of these is intra.
func (r *builder[T]) smallChroma(b *block, p int, to target[T], pw, ph int) bool {
	d := r.d
	bx, by := int(b.bx), int(b.by)
	o := by*d.bw + bx
	back, up := b2i(pw < 4), b2i(ph < 4)
	for y := -up; y <= 0; y++ {
		for x := -back; x <= 0; x++ {
			if x|y != 0 && d.grid[o+y*d.bw+x].ref[0] <= 0 {
				return false
			}
		}
	}
	for y := -up; y <= 0; y++ {
		for x := -back; x <= 0; x++ {
			ref, v, f := int(b.ref[0]), b.mv[0], b.filter
			if x|y != 0 {
				g := &d.grid[o+y*d.bw+x]
				ref, v, f = int(g.ref[0])-1, g.mv[0], g.filters()
			}
			part := to
			part.dst = to.dst[(y+up)*ph*to.stride+(x+back)*pw:]
			r.move(part, p, (bx+x)*4>>d.sx, (by+y)*4>>d.sy, pw, ph, ref, v, f)
		}
	}
	return true
}

func (b *refBlock) filters() [2]uint8 {
	return [2]uint8{b.flags >> refFilterShift & 3, b.flags >> (refFilterShift + 2) & 3}
}

// overlap blends in what the vectors of the blocks above and to the left
// predict.
func (r *builder[T]) overlap(b *block, p int, to target[T], bw4, bh4, w4, h4 int) {
	d := r.d
	bx, by := int(b.bx), int(b.by)
	sx, sy := subOf(p, d.sx), subOf(p, d.sy)
	dim := &blockDimensions[b.bs]
	o := by*d.bw + bx
	lap := r.inter.lap[:]
	if by > r.y0 && (p == 0 || bw4*4>>sx+bh4*4>>sy >= 16) {
		n := 0
		for x := 0; x < w4 && n < min(int(dim[2]), 4); {
			g := &d.grid[o-d.bw+x+1]
			step := clip(int(blockDimensions[g.bs][0]), 2, 16)
			if g.ref[0] > 0 {
				w, h := min(step, bw4)*4>>sx, min(bh4, 16)*2>>sy
				rows := ((min(bh4, 16)>>1*3 + 3) >> 2) * 4 >> sy // those that count
				r.move(target[T]{dst: lap, stride: w}, p, (bx+x)*4>>sx, by*4>>sy, w, rows, int(g.ref[0])-1, g.mv[0], g.filters())
				r.k.blendDown(to.dst[x*4>>sx:], to.stride, lap, w, h)
				n++
			}
			x += step
		}
	}
	if bx > r.x0 {
		n := 0
		for y := 0; y < h4 && n < min(int(dim[3]), 4); {
			g := &d.grid[o-1+(y+1)*d.bw]
			step := clip(int(blockDimensions[g.bs][1]), 2, 16)
			if g.ref[0] > 0 {
				w, h := min(bw4, 16)*2>>sx, min(step, bh4)*4>>sy
				r.move(target[T]{dst: lap, stride: w}, p, bx*4>>sx, (by+y)*4>>sy, w, h, int(g.ref[0])-1, g.mv[0], g.filters())
				r.k.blendRight(to.dst[y*4>>sy*to.stride:], to.stride, lap, w, h)
				n++
			}
			y += step
		}
	}
}

func (r *builder[T]) pairBlock(b *block, bw4, bh4 int) {
	d := r.d
	bx, by := int(b.bx), int(b.by)
	in := r.inter
	var mask []uint8
	for p := range d.planes() {
		if p > 0 && !b.chroma {
			break
		}
		sx, sy := subOf(p, d.sx), subOf(p, d.sy)
		x, y, w, h := bx*4>>sx, by*4>>sy, bw4*4>>sx, bh4*4>>sy
		for i := range 2 {
			ref := int(b.ref[i])
			to := target[T]{pair: in.pair[i][:]}
			if g := &d.warps[ref]; b.mode == pairGlobal && g.typ != warpNone && min(w, h) >= 8 {
				r.warpPlane(to, p, x, y, w, h, ref, g)
			} else {
				r.move(to, p, x, y, w, h, ref, b.mv[i], b.filter)
			}
		}
		dst, st := r.at(p, bx>>sx, by>>sy)
		one, two := in.pair[b.maskSign&1][:w*h], in.pair[1-b.maskSign&1][:w*h]
		switch b.join {
		case joinAverage:
			r.k.average(dst, st, one, two, w, h, r.depth)
		case joinDistance:
			r.k.weighted(dst, st, one, two, w, h, int32(d.weights[b.ref[0]][b.ref[1]]), r.depth)
		case joinWedge:
			r.k.masked(dst, st, one, two, w, h, wedgeMask(b, sx, sy), r.depth)
		case joinDifference:
			if p == 0 {
				r.k.differenceMask(in.mask[:], one, two, r.depth)
				mask = in.mask[:w*h]
			} else if p == 1 {
				r.k.shrinkMask(in.mask[:], bw4*4, bh4*4, sx, sy, int(b.maskSign))
				mask = in.mask[:w*h]
			}
			r.k.masked(dst, st, one, two, w, h, mask, r.depth)
		}
	}
}

// taps returns a filter for a position between samples, in sixteenths, or nil
// for zero. Short blocks have shorter filters.
func taps(typ uint8, size, frac int) *[8]int8 {
	switch {
	case frac == 0:
		return nil
	case typ == filterBilinear:
		return &subpelFilters[5][frac-1]
	case size > 4:
		return &subpelFilters[typ][frac-1]
	}
	return &subpelFilters[3+typ&1][frac-1]
}

// move predicts w by h samples at x, y from another picture.
func (r *builder[T]) move(to target[T], p, x, y, w, h, ref int, v mv, filter [2]uint8) {
	d := r.d
	from := d.refs[ref]
	var pl plane[T]
	setPlane(&pl, from, p)
	sx, sy := subOf(p, d.sx), subOf(p, d.sy)
	if d.scales[ref].on {
		r.moveScaled(to, &pl, from, x, y, w, h, sx, sy, &d.scales[ref], v, filter)
		return
	}
	mx, my := int(v.x)<<(1-sx), int(v.y)<<(1-sy)
	x += mx >> 4
	y += my >> 4
	fh, fv := taps(filter[1], w, mx&15), taps(filter[0], h, my&15)
	left, right, up, down := 0, 0, 0, 0
	if fh != nil {
		left, right = 3, 4
	}
	if fv != nil {
		up, down = 3, 4
	}
	from.Wait(min(max((y+h+down)<<sy, 1), d.h.h))
	src, o, stride := pl.pix, y*pl.stride+x, pl.stride
	if x < left || y < up || x+w+right > pl.w || y+h+down > pl.h {
		src, stride = r.inter.border[:], borderStride
		copyBorder(src, &pl, x-left, y-up, w+left+right, h+up+down)
		o = up*stride + left
	}
	mid := r.inter.mid[:]
	if to.pair != nil {
		r.k.pair(to.pair, src, o, stride, w, h, fh, fv, mid, r.depth)
	} else {
		r.k.block(to.dst, to.stride, src, o, stride, w, h, fh, fv, mid, r.depth)
	}
}

// copyBorder copies samples around x, y, which can be outside of the picture.
func copyBorder[T sample](dst []T, pl *plane[T], x, y, w, h int) {
	left := min(max(-x, 0), w)
	right := min(max(x+w-pl.w, 0), w)
	for j := range h {
		row := pl.pix[min(max(y+j, 0), pl.h-1)*pl.stride:][:pl.w]
		out := dst[j*borderStride:][:w]
		if left < w-right {
			copy(out[left:w-right], row[x+left:])
		}
		fill(out[:left], row[0])
		fill(out[w-right:], row[len(row)-1])
	}
}

func (r *builder[T]) moveScaled(to target[T], pl *plane[T], from *picture, x, y, w, h, sx, sy int, s *scale, v mv, filter [2]uint8) {
	at := func(v, scale int) int {
		t := int64(v)*int64(scale) + int64(scale-0x4000)*8
		if t < 0 {
			return int(-((-t + 128) >> 8)) + 32
		}
		return int((t+128)>>8) + 32
	}
	px := at(x<<4+int(v.x)<<(1-sx), s.x)
	py := at(y<<4+int(v.y)<<(1-sy), s.y)
	left, top := px>>10, py>>10
	right, bottom := (px+(w-1)*s.xStep)>>10+1, (py+(h-1)*s.yStep)>>10+1
	from.Wait(math.MaxInt32)
	src, o, stride := pl.pix, top*pl.stride+left, pl.stride
	if left < 3 || top < 3 || right+4 > pl.w || bottom+4 > pl.h {
		src, stride = r.inter.border[:], borderStride
		copyBorder(src, pl, left-3, top-3, right-left+7, bottom-top+7)
		o = 3*stride + 3
	}
	filterScaled(to, src, o, stride, w, h, px&0x3ff, py&0x3ff, s.xStep, s.yStep, filter, r.depth)
}

// warpPlane predicts a block with a motion that differs between its parts of
// 8x8 samples.
func (r *builder[T]) warpPlane(to target[T], p, x, y, w, h, ref int, m *warp) {
	d := r.d
	from := d.refs[ref]
	var pl plane[T]
	setPlane(&pl, from, p)
	sx, sy := subOf(p, d.sx), subOf(p, d.sy)
	a := &m.abcd
	tmp := &r.inter.warped
	for j := 0; j < h; j += 8 {
		cy := int64(y+j+4) << sy
		for i := 0; i < w; i += 8 {
			cx := int64(x+i+4) << sx
			vx := int32((int64(m.m[2])*cx + int64(m.m[3])*cy + int64(m.m[0])) >> sx >> 16)
			fx := int((int64(m.m[2])*cx+int64(m.m[3])*cy+int64(m.m[0]))>>sx) & 0xffff
			vy := int32((int64(m.m[4])*cx + int64(m.m[5])*cy + int64(m.m[1])) >> sy >> 16)
			fy := int((int64(m.m[4])*cx+int64(m.m[5])*cy+int64(m.m[1]))>>sy) & 0xffff
			left, top := int(vx)-4, int(vy)-4
			fx = (fx - int(a[0])*4 - int(a[1])*7) &^ 63
			fy = (fy - int(a[2])*4 - int(a[3])*4) &^ 63
			from.Wait(min(max((top+12)<<sy, 1), d.h.h))
			src, o, stride := pl.pix, top*pl.stride+left, pl.stride
			if left < 3 || top < 3 || left+12 > pl.w || top+12 > pl.h {
				src, stride = r.inter.border[:], borderStride
				copyBorder(src, &pl, left-3, top-3, 15, 15)
				o = 3*stride + 3
			}
			if to.pair != nil {
				r.k.warpPair(tmp, src, o, stride, a, fx, fy, r.depth)
				for k := range 8 {
					copy(to.pair[(j+k)*w+i:][:8], tmp[k*8:])
				}
			} else {
				r.k.warpBlock(to.dst[j*to.stride+i:], to.stride, src, o, stride, a, fx, fy, r.depth)
			}
		}
	}
}

// copyPlane predicts from the same picture. The fraction of the vector is zero
// or a half.
func (r *builder[T]) copyPlane(p, x, y, w, h int, v mv) {
	d := r.d
	pl := &r.pl[p]
	sx, sy := subOf(p, d.sx), subOf(p, d.sy)
	mx, my := int(v.x)<<(1-sx), int(v.y)<<(1-sy)
	fx, fy := mx>>3&1, my>>3&1
	mx, my = x+mx>>4, y+my>>4
	maxX, maxY := (d.bw*4-1)>>sx, (d.bh*4-1)>>sy
	at := func(x, y int) int {
		return int(pl.pix[min(max(y, 0), maxY)*pl.stride+min(max(x, 0), maxX)])
	}
	if fx|fy == 0 && mx >= 0 && my >= 0 && mx+w <= maxX+1 && my+h <= maxY+1 {
		for j := range h {
			copy(pl.pix[(y+j)*pl.stride+x:][:w], pl.pix[(my+j)*pl.stride+mx:])
		}
		return
	}
	for j := range h {
		dst := pl.pix[(y+j)*pl.stride+x:][:w]
		for i := range dst {
			a, b := at(mx+i, my+j), at(mx+i+fx, my+j)
			c, e := at(mx+i, my+j+fy), at(mx+i+fx, my+j+fy)
			dst[i] = T((a + b + c + e + 2) >> 2)
		}
	}
}
