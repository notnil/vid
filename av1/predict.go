package av1

var modeAngles = [8]int{90, 180, 45, 135, 113, 157, 203, 67}

// predict fills a transform block at the given position of plane p, in units of
// four samples, from its neighbours. The result goes to dst.
func (r *builder[T]) predict(dst []T, st, p, mode, delta, x, y, tw, th int, haveTR, haveBL, smooth bool) {
	d := r.d
	pl := &r.pl[p]
	sx, sy := subOf(p, d.sx), subOf(p, d.sy)
	x0, x1, y0, y1 := r.x0>>sx, r.x1>>sx, r.y0>>sy, r.y1>>sy
	ps := pl.stride
	o := y*4*ps + x*4
	pix := pl.pix
	w, h := tw*4, th*4
	haveL, haveT := x > x0, y > y0
	// The samples above, with the one at the corner before them.
	var above []T
	if haveT {
		if y&(d.sbStep>>sy-1) == 0 && !r.unfiltered {
			above = r.lines[p][x*4:]
		} else {
			above = pix[o-ps-1:]
		}
	}
	e := &r.edge
	top := e[edgeMid+1:]
	mid := T(1) << (r.depth - 1)

	angle := 0
	if mode >= vertPred && mode <= vertLeftPred {
		angle = modeAngles[mode-vertPred] + 3*delta
		switch {
		case angle < 90 && haveT:
			mode = diagDownLeftPred
		case angle <= 90:
			mode = vertPred
		case angle < 180:
			mode = diagDownRightPred
		case angle > 180 && haveL:
			mode = horUpPred
		default:
			mode = horPred
		}
	}

	switch mode {
	case vertPred:
		if !haveT {
			v := mid - 1
			if haveL {
				v = pix[o-1]
			}
			flat(dst, st, w, h, v)
			return
		}
		n := min(w, (x1-x)*4)
		copy(dst[:n], above[1:])
		fill(dst[n:w], above[n])
		for j := 1; j < h; j++ {
			copy(dst[j*st:][:w], dst[:w])
		}
		return
	case horPred:
		if !haveL {
			v := mid + 1
			if haveT {
				v = above[1]
			}
			flat(dst, st, w, h, v)
			return
		}
		n := min(h, (y1-y)*4)
		for j := range h {
			fill(dst[j*st:][:w], pix[o+min(j, n-1)*ps-1])
		}
		return
	case dcPred:
		var sum, n uint32
		if haveT {
			nw := min(w, (x1-x)*4)
			for _, v := range above[1:][:nw] {
				sum += uint32(v)
			}
			sum += uint32(w-nw) * uint32(above[nw])
			n += uint32(w)
		}
		if haveL {
			nh := min(h, (y1-y)*4)
			i := o - 1
			for range nh {
				sum += uint32(pix[i])
				i += ps
			}
			sum += uint32(h-nh) * uint32(pix[i-ps])
			n += uint32(h)
		}
		if n == 0 {
			flat(dst, st, w, h, mid)
			return
		}
		// Exact for every size and depth, though the standard writes it as
		// multiplications.
		flat(dst, st, w, h, T((sum+n>>1)/n))
		return
	}

	// Every other mode reads a border collected around the block.
	z1, z3 := mode == diagDownLeftPred, mode == horUpPred
	if !z1 {
		// Left column, stored downwards from the corner.
		left := e[edgeMid-2*h : edgeMid]
		if haveL {
			n := min(h, (y1-y)*4)
			i := o - 1
			for j := range n {
				left[2*h-1-j] = uint16(pix[i])
				i += ps
			}
			fill(left[h:2*h-n], left[2*h-n])
			if z3 {
				n := 0
				if haveBL && y+th < y1 {
					n = min(h, (y1-y-th)*4)
					i := o + h*ps - 1
					for j := range n {
						left[h-1-j] = uint16(pix[i])
						i += ps
					}
				}
				fill(left[:h-n], left[h-n])
			}
		} else {
			v := mid + 1
			if haveT {
				v = above[1]
			}
			fill(left, uint16(v))
		}
	}
	if !z3 {
		if haveT {
			n := min(w, (x1-x)*4)
			widen(top[:n], above[1:])
			fill(top[n:w], top[n-1])
			if z1 {
				n := 0
				if haveTR && x+tw < x1 {
					n = min(w, (x1-x-tw)*4)
					widen(top[w:w+n], above[1+w:])
				}
				fill(top[w+n:2*w], top[w+n-1])
			}
		} else {
			v := mid - 1
			if haveL {
				v = pix[o-1]
			}
			fill(top[:2*w], uint16(v))
		}
	}
	switch {
	case haveL && haveT:
		e[edgeMid] = uint16(above[0])
	case haveL:
		e[edgeMid] = uint16(pix[o-1])
	case haveT:
		e[edgeMid] = uint16(above[1])
	default:
		e[edgeMid] = uint16(mid)
	}

	switch mode {
	case smoothPred:
		r.k.smooth(dst, st, e, w, h)
	case smoothVPred:
		r.k.smoothV(dst, st, e, w, h)
	case smoothHPred:
		r.k.smoothH(dst, st, e, w, h)
	case paethPred:
		r.k.paeth(dst, st, e, w, h)
	case filterPred:
		r.k.recursive(dst, st, e, w, h, delta, int32(r.maxv))
	case diagDownLeftPred:
		r.predZ1(dst, st, w, h, angle, smooth)
	case horUpPred:
		r.predZ3(dst, st, w, h, angle, smooth)
	default:
		if tw+th >= 6 && d.s.intraEdge {
			e[edgeMid] = uint16(((uint32(e[edgeMid-1])+uint32(e[edgeMid+1]))*5 + uint32(e[edgeMid])*6 + 8) >> 4)
		}
		r.predZ2(dst, st, w, h, angle, smooth, d.bw*4>>sx-x*4, d.bh*4>>sy-y*4)
	}
}

func subOf(p, s int) int {
	if p == 0 {
		return 0
	}
	return s
}

func flat[T sample](dst []T, st, w, h int, v T) {
	for j := range h {
		fill(dst[j*st:][:w], v)
	}
}

// edgeBuf has room for reads past the last sample of either side.
type edgeBuf = [2*edgeMid + 64]uint16

func predSmooth[T sample](dst []T, st int, e *edgeBuf, w, h int) {
	wh, wv := smWeights[w:2*w], smWeights[h:2*h]
	right, bottom := int32(e[edgeMid+w]), int32(e[edgeMid-h])
	top := e[edgeMid+1:][:w]
	for y, v := range wv {
		v := int32(v)
		l := int32(e[edgeMid-1-y])
		row := dst[y*st:][:w]
		base := (256-v)*bottom + 256
		for x, t := range top {
			u := int32(wh[x])
			row[x] = T((v*int32(t) + base + u*l + (256-u)*right) >> 9)
		}
	}
}

func predSmoothV[T sample](dst []T, st int, e *edgeBuf, w, h int) {
	bottom := int32(e[edgeMid-h])
	top := e[edgeMid+1:][:w]
	for y, v := range smWeights[h : 2*h] {
		v := int32(v)
		row := dst[y*st:][:w]
		base := (256-v)*bottom + 128
		for x, t := range top {
			row[x] = T((v*int32(t) + base) >> 8)
		}
	}
}

func predSmoothH[T sample](dst []T, st int, e *edgeBuf, w, h int) {
	right := int32(e[edgeMid+w])
	wh := smWeights[w : 2*w]
	for y := range h {
		l := int32(e[edgeMid-1-y])
		row := dst[y*st:][:w]
		for x, u := range wh {
			row[x] = T((int32(u)*(l-right) + 256*right + 128) >> 8)
		}
	}
}

func predPaeth[T sample](dst []T, st int, e *edgeBuf, w, h int) {
	tl := int32(e[edgeMid])
	top := e[edgeMid+1:][:w]
	for y := range h {
		l := int32(e[edgeMid-1-y])
		row := dst[y*st:][:w]
		dt := l - tl // distance of the estimate from the top sample
		if dt < 0 {
			dt = -dt
		}
		for x, t := range top {
			t := int32(t)
			dl, dc := t-tl, l+t-2*tl
			if dl < 0 {
				dl = -dl
			}
			if dc < 0 {
				dc = -dc
			}
			switch {
			case dl <= dt && dl <= dc:
				row[x] = T(l)
			case dt <= dc:
				row[x] = T(t)
			default:
				row[x] = T(tl)
			}
		}
	}
}

func predFilter[T sample](dst []T, st int, e *edgeBuf, w, h, set int, maxv int32) {
	f := &filterIntraTaps[set]
	for y := 0; y < h; y += 2 {
		for x := 0; x < w; x += 4 {
			var p [7]int32
			if y == 0 {
				for i := range 5 {
					p[i] = int32(e[edgeMid+x+i])
				}
			} else {
				a := dst[(y-1)*st:]
				p[0] = int32(e[edgeMid-y])
				if x > 0 {
					p[0] = int32(a[x-1])
				}
				for i, v := range a[x : x+4] {
					p[1+i] = int32(v)
				}
			}
			if x == 0 {
				p[5], p[6] = int32(e[edgeMid-1-y]), int32(e[edgeMid-2-y])
			} else {
				p[5], p[6] = int32(dst[y*st+x-1]), int32(dst[(y+1)*st+x-1])
			}
			for i := range 8 {
				v := int32(8)
				for k := range 7 {
					v += int32(f[i+8*k]) * p[k]
				}
				dst[(y+i>>2)*st+x+i&3] = T(min(max(v>>4, 0), maxv))
			}
		}
	}
}

func widen[T sample](dst []uint16, src []T) {
	src = src[:len(dst)]
	for i, v := range src {
		dst[i] = uint16(v)
	}
}

// edgeStrength picks the filter for the border samples of a directional mode.
func edgeStrength(wh, angle int, smooth bool) int {
	if smooth {
		switch {
		case wh <= 8:
			return b2i(angle >= 40) + b2i(angle >= 64)
		case wh <= 16:
			return b2i(angle >= 20) + b2i(angle >= 48)
		case wh <= 24:
			return 3 * b2i(angle >= 4)
		}
		return 3
	}
	switch {
	case wh <= 8:
		return b2i(angle >= 56)
	case wh <= 16:
		return b2i(angle >= 40)
	case wh <= 24:
		return b2i(angle >= 8) + b2i(angle >= 16) + b2i(angle >= 32)
	case wh <= 32:
		return 1 + b2i(angle >= 4) + b2i(angle >= 32)
	}
	return 3
}

var edgeKernels = [4][3]uint32{1: {0, 4, 8}, 2: {0, 5, 6}, 3: {2, 4, 4}}

// smoothEdge filters samples lo to hi of n border samples and copies the
// rest. Reads stay within from and to.
func smoothEdge(out []uint16, n, lo, hi int, in []uint16, base, from, to, strength int) {
	k := &edgeKernels[strength]
	at := func(i int) uint32 { return uint32(in[base+min(max(i, from), to-1)]) }
	lo, hi = min(max(lo, 0), n), min(hi, n)
	for i := range lo {
		out[i] = uint16(at(i))
	}
	i := lo
	for ; i < hi; i++ {
		if i-2 >= from && i+2 < to {
			break
		}
		out[i] = uint16(((at(i-2)+at(i+2))*k[0] + (at(i-1)+at(i+1))*k[1] + at(i)*k[2] + 8) >> 4)
	}
	if end := min(hi, to-2); i < end {
		s := in[base+i-2 : base+end+2]
		o := out[i:end]
		for j := range o {
			s := s[j : j+5 : j+5]
			o[j] = uint16(((uint32(s[0])+uint32(s[4]))*k[0] + (uint32(s[1])+uint32(s[3]))*k[1] + uint32(s[2])*k[2] + 8) >> 4)
		}
		i = end
	}
	for ; i < hi; i++ {
		out[i] = uint16(((at(i-2)+at(i+2))*k[0] + (at(i-1)+at(i+1))*k[1] + at(i)*k[2] + 8) >> 4)
	}
	for ; i < n; i++ {
		out[i] = uint16(at(i))
	}
}

// doubleEdge interpolates between n border samples.
func doubleEdge(out []uint16, n int, in []uint16, base, from, to int, maxv int32) {
	at := func(i int) int32 { return int32(in[base+min(max(i, from), to-1)]) }
	for i := range n {
		out[2*i] = uint16(at(i))
		if i < n-1 {
			v := (9*(at(i)+at(i+1)) - at(i-1) - at(i+2) + 8) >> 4
			out[2*i+1] = uint16(min(max(v, 0), maxv))
		}
	}
}

// flank prepares one side of the border for the modes that read a single
// side. in[base] is the sample next to the corner and in[base-1] the corner.
// It returns the samples, which repeat the last one from there on, its index
// and whether they are doubled.
func (r *builder[T]) flank(in []uint16, base, w, h, angle int, smooth bool) ([]uint16, int, int) {
	wh := w + h
	n := w + min(w, h)
	out, last, up := in[base:], n-1, 0
	if r.d.s.intraEdge {
		lim := 16
		if smooth {
			lim = 8
		}
		if angle < 40 && wh <= lim {
			out, last, up = r.turn[:], 2*wh-2, 1
			doubleEdge(out, wh, in, base, -1, n, int32(r.maxv))
		} else if s := edgeStrength(wh, angle, smooth); s != 0 {
			out, last = r.turn[:], wh-1
			smoothEdge(out, wh, 0, wh, in, base, -1, n, s)
		}
	}
	fill(out[last+1:][:w+17], out[last])
	return out, last, up
}

func (r *builder[T]) predZ1(dst []T, st, w, h, angle int, smooth bool) {
	top, last, up := r.flank(r.edge[edgeMid:], 1, w, h, 90-angle, smooth)
	dx := int(drIntraDerivative[angle>>1]) << up
	r.k.slant(dst, st, w, h, top, 0, last, dx, dx, up)
}

func (r *builder[T]) predZ3(dst []T, st, w, h, angle int, smooth bool) {
	// The mirror image of predZ1: turn the left column into a row, predict
	// the transposed block and transpose it back.
	in := r.left[:]
	for i := range h + min(w, h) + 1 {
		in[i] = r.edge[edgeMid-i]
	}
	left, last, up := r.flank(in, 1, h, w, angle-180, smooth)
	dy := int(drIntraDerivative[(270-angle)>>1]) << up
	buf := r.side[0][:]
	r.k.slant(buf, 64, h, w, left, 0, last, dy, dy, up)
	r.k.transpose(dst, st, buf, 64, w, h)
}

// slant interpolates lines between the samples of a border. The first line
// starts at pos, in units of 1/64 after side[zero], and each one step further
// than the one before. Within a line there are 1<<up samples between two
// positions. From side[zero+last] on all samples are equal, and what comes
// before side[0] is not needed.
func slant[T sample](dst []T, st, w, h int, side []uint16, zero, last, pos, step, up int) {
	for y := range h {
		row := dst[y*st:][:w]
		f := uint32(pos & 0x3e)
		s := side[zero+min(max(pos>>6, -zero), last):][:(w-1)<<up+2]
		for x := range row {
			row[x] = T((uint32(s[x<<up])*(64-f) + uint32(s[x<<up+1])*f + 32) >> 6)
		}
		pos += step
	}
}

// transpose writes the w by h block whose columns are the rows of src.
func transpose[T sample](dst []T, st int, src []T, ss, w, h int) {
	for y := range h {
		row := dst[y*st:][:w]
		for x := range row {
			row[x] = src[x*ss+y]
		}
	}
}

// before returns how many of the w samples of a line that begins at pos lie
// before the corner.
func before(pos, w, up int) int {
	if base := pos >> 6; base < 0 {
		return min(w, (-base+up)>>up)
	}
	return 0
}

// chooseBefore takes the samples that lie before the corner from src.
func chooseBefore[T sample](dst []T, st int, src []T, ss, w, h, pos, step, up int) {
	for y := range h {
		n := before(pos+y*step, w, up)
		copy(dst[y*st:][:n], src[y*ss:])
	}
}

func (r *builder[T]) predZ2(dst []T, st, w, h, angle int, smooth bool, maxW, maxH int) {
	e := &r.edge
	wh := w + h
	upL, upT := 0, 0
	if r.d.s.intraEdge {
		lim := 16
		if smooth {
			lim = 8
		}
		if wh <= lim {
			upL, upT = b2i(180-angle < 40), b2i(angle-90 < 40)
		}
	}
	// top[pad] and left[pad] are the corner.
	const pad = 80
	top, left, in := r.turn[:], r.left[:], r.flip[:]
	for i := range h + 1 {
		in[i] = e[edgeMid-i]
	}
	side := func(out, in []uint16, n, up, angle, lim int) {
		s := 0
		if up != 0 {
			doubleEdge(out[pad:], n+1, in, 0, 0, n+1, int32(r.maxv))
			return
		}
		if r.d.s.intraEdge {
			s = edgeStrength(wh, angle, smooth)
		}
		if s != 0 {
			smoothEdge(out[pad+1:], n, 0, lim, in, 1, -1, n, s)
		} else {
			copy(out[pad+1:][:n], in[1:])
		}
		out[pad] = in[0]
	}
	side(top, e[edgeMid:], w, upT, angle-90, maxW)
	side(left, in, h, upL, 180-angle, maxH)

	const far = 2 * 64 // beyond all positions
	dx := int(drIntraDerivative[(180-angle)>>1]) << upT
	pos := (1+upT)<<6 - dx
	r.k.slant(dst, st, w, h, top, pad, far, pos, -dx, upT)
	// Samples whose position lies before the corner read the left column. As
	// for predZ3, that is a prediction with lines and columns exchanged.
	if n := before(pos-(h-1)*dx, w, upT); n > 0 {
		dy := int(drIntraDerivative[(angle-90)>>1]) << upL
		n = (n + 3) &^ 3
		a, b := r.side[0][:], r.side[1][:]
		r.k.slant(a, 64, h, n, left, pad, far, (1+upL)<<6-dy, -dy, upL)
		r.k.transpose(b, 64, a, 64, n, h)
		r.k.choose(dst, st, b, 64, w, h, pos, -dx, upT)
	}
}
