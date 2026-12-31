package h264

// reconstructor turns parsed macroblocks into samples.
type reconstructor interface {
	start(p *picture)
	macroblock(w *worker)
	conceal(w *worker, from *picture)
	deblock(w *worker, row int)
}

// recon is the reconstructor for samples of one type.
type recon[T sample] struct {
	p      [3][]T
	stride [3]int
	depth  [2]int
	top    [2]int32 // the largest luma and chroma sample
	cw, ch int      // size of a chroma block
	kernels[T]

	edge        [(16 + 5 + 3) * 48]T // blocks that reach over the edge of a picture
	other       [3][256 + margin]T   // the second prediction of two
	side, above [16]T                // samples next to a macroblock
	limits      [4]int32             // for the deblocking filters

	// Where to put the prediction of a partition, and the second of two.
	dst, second            [3][]T
	dstStride, otherStride [3]int
}

func (c *recon[T]) start(p *picture) {
	c.p, c.stride = *planes[T](p), p.stride
	c.depth = p.sps.depth
	c.top = [2]int32{1<<c.depth[0] - 1, 1<<c.depth[1] - 1}
	c.cw, c.ch = chromaSize(p.sps)
	if c.kernels.luma == nil {
		c.kernels = newKernels[T]()
		for i := range c.other {
			c.second[i], c.otherStride[i] = c.other[i][:], 16
		}
	}
}

// origin returns the start of the macroblock in a plane and the distance of
// its lines.
func (c *recon[T]) origin(w *worker, plane int) (at, stride int) {
	stride = c.stride[plane]
	bw, bh := 16, 16
	if plane > 0 {
		bw, bh = c.cw, c.ch
	}
	if w.field {
		return (w.mby&^1*bh+w.mby&1)*stride + w.mbx*bw, 2 * stride
	}
	return w.mby*bh*stride + w.mbx*bw, stride
}

func (c *recon[T]) macroblock(w *worker) {
	if w.kind&mbInter != 0 {
		c.inter(w)
	}
	planes := 1
	if c.ch > 0 {
		planes = 3
	}
	if w.kind&mbPCM != 0 {
		for p := range planes {
			o, stride := c.origin(w, p)
			bw, bh := 16, 16
			if p > 0 {
				bw, bh = c.cw, c.ch
			}
			for y := range bh {
				row := c.p[p][o+y*stride:][:bw]
				for x := range row {
					row[x] = T(w.coefs[256*p+y*bw+x])
				}
			}
		}
		clear(w.coefs[:])
		w.dirty = false
		return
	}
	for p := range planes {
		o, stride := c.origin(w, p)
		dst := c.p[p][o:]
		if p == 0 || c.cw == 16 {
			switch {
			case w.kind&mbI16 != 0:
				c.intra16(w, p, o, stride)
			case w.kind&mbI4 != 0:
				c.intra4(w, p, o, stride)
				continue
			case w.kind&mbI8 != 0:
				c.intra8(w, p, o, stride)
				continue
			}
			if w.dirty {
				c.residual(w, p, dst, stride)
			}
			continue
		}
		if w.kind&mbIntra != 0 {
			c.intraChroma(w, p, o, stride)
		}
		if w.dirty {
			c.residualChroma(w, p, dst, stride)
		}
	}
	w.dirty = false
	w.coded = [3]uint16{}
}

// residual adds the residual of a plane that is coded like luma.
func (c *recon[T]) residual(w *worker, p int, dst []T, stride int) {
	top := c.top[min(p, 1)]
	coefs := w.coefs[256*p:][:256]
	coded := w.coded[p]
	if w.bypass {
		c.lossless(w, p, dst, stride)
		return
	}
	if w.kind&mbT8 != 0 {
		for b := range 4 {
			if coded>>(4*b)&1 != 0 {
				c.idct8(dst[b>>1*8*stride+b&1*8:], stride, (*[64]int32)(coefs[64*b:]), top)
			}
		}
		return
	}
	if coded == 0 && w.kind&mbI16 == 0 {
		return
	}
	for i := range 16 {
		b := (*[16]int32)(coefs[16*i:])
		z := int(zorder[i])
		d := dst[z>>2*4*stride+z&3*4:]
		if coded>>i&1 != 0 {
			c.idct4(d, stride, b, top)
		} else if b[0] != 0 {
			addDC(d, stride, b[0], top)
			b[0] = 0
		}
	}
}

func (c *recon[T]) residualChroma(w *worker, p int, dst []T, stride int) {
	if w.cbp>>4 == 0 {
		return
	}
	if w.bypass {
		c.lossless(w, p, dst, stride)
		return
	}
	top := c.top[1]
	for i := range c.ch / 2 {
		b := (*[16]int32)(w.coefs[256*p+16*i:])
		d := dst[i>>1*4*stride+i&1*4:]
		if w.coded[p]>>i&1 != 0 {
			c.idct4(d, stride, b, top)
		} else if b[0] != 0 {
			addDC(d, stride, b[0], top)
			b[0] = 0
		}
	}
}

func addDC[T sample](dst []T, stride int, dc, top int32) {
	dc = (dc + 32) >> 6
	for y := range 4 {
		row := dst[y*stride:][:4]
		for x := range row {
			row[x] = T(clip(int32(row[x])+dc, 0, top))
		}
	}
}

// lossless adds a residual that is not transformed. Prediction along lines or
// columns goes from sample to sample.
func (c *recon[T]) lossless(w *worker, p int, dst []T, stride int) {
	bw, bh := 16, 16
	chroma := p > 0 && c.cw != 16
	if chroma {
		bw, bh = c.cw, c.ch
	}
	mode := -1
	if chroma && w.kind&mbIntra != 0 {
		mode = [4]int{-1, 1, 0, -1}[w.modeC]
	} else if w.kind&mbI16 != 0 {
		mode = w.mode16
	}
	coefs := w.coefs[256*p:][:256]
	at := func(x, y int) *int32 {
		switch {
		case chroma:
			return &coefs[16*(y>>2*2+x>>2)+x&3*4+y&3]
		case w.kind&mbT8 != 0:
			return &coefs[64*(y>>3*2+x>>3)+x&7*8+y&7]
		}
		return &coefs[16*int(zorder[y>>2*4+x>>2])+x&3*4+y&3]
	}
	for y := range bh {
		for x := range bw {
			v := *at(x, y)
			if mode == 0 && y > 0 {
				v += *at(x, y-1)
			} else if mode == 1 && x > 0 {
				v += *at(x-1, y)
			}
			*at(x, y) = v
			dst[y*stride+x] = T(int32(dst[y*stride+x]) + v)
		}
	}
	clear(coefs)
}

// losslessBlock is lossless for a block of 4x4 or 8x8 intra prediction.
func losslessBlock[T sample](dst []T, stride int, coefs []int32, n, mode int) {
	for y := range n {
		for x := range n {
			v := &coefs[x*n+y]
			if mode == 0 && y > 0 {
				*v += coefs[x*n+y-1]
			} else if mode == 1 && x > 0 {
				*v += coefs[(x-1)*n+y]
			}
			dst[y*stride+x] = T(int32(dst[y*stride+x]) + *v)
		}
	}
	clear(coefs[:n*n])
}

// usable reports if intra prediction may use a macroblock.
func (w *worker) usable(mb int) bool {
	return mb >= 0 && (!w.s.pps.constrained || w.mbs[mb].kind&mbIntra != 0)
}

// usableLeft has a bit for each row of 4x4 blocks on the left that intra
// prediction may use.
func (w *worker) usableLeft() (rows uint) {
	if w.a < 0 {
		return 0
	}
	if !w.s.pps.constrained {
		return 15
	}
	if w.pairs == 2 { // rows alternate between the macroblocks
		pair := w.xy - w.mby&1*w.mbw - 1
		if w.usable(pair) && w.usable(pair+w.mbw) {
			return 15
		}
		return 0
	}
	for i := range 4 {
		if w.usable(int(w.left[i].mb)) {
			rows |= 1 << i
		}
	}
	return rows
}

func (c *recon[T]) intra16(w *worker, p, o, stride int) {
	s := c.p[p]
	left, up := w.usableLeft() == 15, w.usable(w.b)
	l, t := &c.side, &c.above
	*l, *t = [16]T{}, [16]T{}
	if left {
		for y := range l {
			l[y] = s[o+y*stride-1]
		}
	}
	if up {
		copy(t[:], s[o-stride:])
	}
	dst := s[o:]
	switch w.mode16 {
	case 0:
		for y := range 16 {
			copy(dst[y*stride:], t[:])
		}
	case 1:
		for y := range 16 {
			fill(dst[y*stride:][:16], l[y])
		}
	case 2:
		v := int32(1) << (c.depth[min(p, 1)] - 1)
		sl, st := int32(0), int32(0)
		for i := range 16 {
			sl += int32(l[i])
			st += int32(t[i])
		}
		switch {
		case left && up:
			v = (sl + st + 16) >> 5
		case left:
			v = (sl + 8) >> 4
		case up:
			v = (st + 8) >> 4
		}
		for y := range 16 {
			fill(dst[y*stride:][:16], T(v))
		}
	case 3:
		corner := int32(0)
		if left && up {
			corner = int32(s[o-stride-1])
		}
		c.plane(dst, stride, t[:], l[:], corner, 5, 5, 6, 6, c.top[min(p, 1)])
	}
}

// planeScalar predicts a slope from the samples above and to the left. The
// slopes are scaled by a and b with shifts of sa and sb.
func planeScalar[T sample](dst []T, stride int, t, l []T, corner, a, b int32, sa, sb uint, top int32) {
	n, m := len(t), len(l)
	h, v := int32(0), int32(0)
	get := func(s []T, i int) int32 {
		if i < 0 {
			return corner
		}
		return int32(s[i])
	}
	for i := range n / 2 {
		h += int32(i+1) * (int32(t[n/2+i]) - get(t, n/2-2-i))
	}
	for i := range m / 2 {
		v += int32(i+1) * (int32(l[m/2+i]) - get(l, m/2-2-i))
	}
	h = (a*h + 1<<(sa-1)) >> sa
	v = (b*v + 1<<(sb-1)) >> sb
	base := 16*(int32(t[n-1])+int32(l[m-1])) + 16
	for y := range m {
		row := dst[y*stride:][:n]
		at := base - h*int32(n/2-1) + v*int32(y-m/2+1)
		for x := range row {
			row[x] = T(clip(at>>5, 0, top))
			at += h
		}
	}
}

func (c *recon[T]) intraChroma(w *worker, p, o, stride int) {
	s := c.p[p]
	rows, up := w.usableLeft(), w.usable(w.b)
	n, m := c.cw, c.ch
	l, t := &c.side, &c.above
	*l, *t = [16]T{}, [16]T{}
	if rows != 0 {
		for y := range m {
			l[y] = s[o+y*stride-1]
		}
	}
	if up {
		copy(t[:n], s[o-stride:])
	}
	dst := s[o:]
	switch w.modeC {
	case 0:
		for i := range m / 2 {
			x, y := i&1, i>>1
			// The part of the macroblock that the row belongs to.
			row := y * 16 / m
			left := rows>>row&1 != 0
			if m == 8 {
				left = rows>>(2*y)&3 == 3
			}
			sl, st := int32(0), int32(0)
			for k := range 4 {
				sl += int32(l[4*y+k])
				st += int32(t[4*x+k])
			}
			v := int32(1) << (c.depth[1] - 1)
			// Blocks on the diagonal use both sides, others prefer one.
			switch {
			case left && up && (x == 0 && y == 0 || x == 1 && y > 0):
				v = (sl + st + 4) >> 3
			case left && (x == 0 || !up):
				v = (sl + 2) >> 2
			case up && (x == 1 || !left):
				v = (st + 2) >> 2
			}
			for k := range 4 {
				fill(dst[(4*y+k)*stride+4*x:][:4], T(v))
			}
		}
	case 1:
		for y := range m {
			fill(dst[y*stride:][:n], l[y])
		}
	case 2:
		for y := range m {
			copy(dst[y*stride:][:n], t[:n])
		}
	case 3:
		corner := int32(0)
		if up && rows == 15 {
			corner = int32(s[o-stride-1])
		}
		b, sb := int32(34), uint(6)
		if m == 16 {
			b = 5
		}
		c.plane(dst, stride, t[:n], l[:m], corner, 34, b, 6, sb, c.top[1])
	}
}

func (c *recon[T]) intra4(w *worker, p, o, stride int) {
	s := c.p[p]
	top := c.top[min(p, 1)]
	rows, up := w.usableLeft(), w.usable(w.b)
	upRight := w.usable(w.c)
	coefs := w.coefs[256*p:][:256]
	var e [13]T // left from the bottom up, corner, above
	for i := range 16 {
		z := int(zorder[i])
		x, y := z&3, z>>2
		q := o + 4*y*stride + 4*x
		hasLeft, hasUp := x > 0 || rows>>y&1 != 0, y > 0 || up
		if hasLeft {
			e[0], e[1], e[2], e[3] = s[q+3*stride-1], s[q+2*stride-1], s[q+stride-1], s[q-1]
		}
		if hasUp {
			*(*[4]T)(e[5:]) = *(*[4]T)(s[q-stride:])
			right := upRight
			if y > 0 {
				right = x < 3 && zorder[z-3] < uint8(i)
			} else if x < 3 {
				right = up
			}
			if right {
				*(*[4]T)(e[9:]) = *(*[4]T)(s[q-stride+4:])
			} else {
				v := e[8]
				e[9], e[10], e[11], e[12] = v, v, v, v
			}
			if hasLeft { // the modes that use the corner need both sides
				e[4] = s[q-stride-1]
			}
		}
		mode := int(w.modes[at(x, y)])
		dst := s[q:]
		predict4(dst, stride, &e, mode, hasLeft, hasUp, c.depth[min(p, 1)])
		if !w.dirty {
			continue
		}
		b := (*[16]int32)(coefs[16*i:])
		if w.bypass {
			losslessBlock(dst, stride, b[:], 4, mode)
		} else if w.coded[p]>>i&1 != 0 {
			c.idct4(dst, stride, b, top)
		}
	}
}

// predict4 is 4x4 intra prediction. Edge holds the samples on the left from
// the bottom up, the corner, and those above.
func predict4[T sample](dst []T, stride int, e *[13]T, mode int, left, up bool, depth int) {
	r0, r1, r2, r3 := (*[4]T)(dst), (*[4]T)(dst[stride:]), (*[4]T)(dst[2*stride:]), (*[4]T)(dst[3*stride:])
	mid := func(i int) T { return T((int32(e[i-1]) + 2*int32(e[i]) + int32(e[i+1]) + 2) >> 2) }
	avg := func(i int) T { return T((int32(e[i]) + int32(e[i+1]) + 1) >> 1) }
	switch mode {
	case 0:
		t := *(*[4]T)(e[5:])
		*r0, *r1, *r2, *r3 = t, t, t, t
	case 1:
		*r0 = [4]T{e[3], e[3], e[3], e[3]}
		*r1 = [4]T{e[2], e[2], e[2], e[2]}
		*r2 = [4]T{e[1], e[1], e[1], e[1]}
		*r3 = [4]T{e[0], e[0], e[0], e[0]}
	case 2:
		sl := int32(e[0]) + int32(e[1]) + int32(e[2]) + int32(e[3])
		st := int32(e[5]) + int32(e[6]) + int32(e[7]) + int32(e[8])
		v := int32(1) << (depth - 1)
		switch {
		case left && up:
			v = (sl + st + 4) >> 3
		case left:
			v = (sl + 2) >> 2
		case up:
			v = (st + 2) >> 2
		}
		t := [4]T{T(v), T(v), T(v), T(v)}
		*r0, *r1, *r2, *r3 = t, t, t, t
	case 3: // down and left
		a, b, c, d, f, g := mid(6), mid(7), mid(8), mid(9), mid(10), mid(11)
		h := T((int32(e[11]) + 3*int32(e[12]) + 2) >> 2)
		*r0 = [4]T{a, b, c, d}
		*r1 = [4]T{b, c, d, f}
		*r2 = [4]T{c, d, f, g}
		*r3 = [4]T{d, f, g, h}
	case 4: // down and right
		a, b, c, d, f, g, h := mid(1), mid(2), mid(3), mid(4), mid(5), mid(6), mid(7)
		*r0 = [4]T{d, f, g, h}
		*r1 = [4]T{c, d, f, g}
		*r2 = [4]T{b, c, d, f}
		*r3 = [4]T{a, b, c, d}
	case 5: // vertical, to the right
		a, b, c, d := avg(4), avg(5), avg(6), avg(7)
		f, g, h, i := mid(4), mid(5), mid(6), mid(7)
		j, k := mid(3), mid(2)
		*r0 = [4]T{a, b, c, d}
		*r1 = [4]T{f, g, h, i}
		*r2 = [4]T{j, a, b, c}
		*r3 = [4]T{k, f, g, h}
	case 6: // horizontal, down
		a, b, c, d := avg(3), mid(4), mid(5), mid(6)
		f, g, h, i, j, k := avg(2), mid(3), avg(1), mid(2), avg(0), mid(1)
		*r0 = [4]T{a, b, c, d}
		*r1 = [4]T{f, g, a, b}
		*r2 = [4]T{h, i, f, g}
		*r3 = [4]T{j, k, h, i}
	case 7: // vertical, to the left
		a, b, c, d, f := avg(5), avg(6), avg(7), avg(8), avg(9)
		g, h, i, j, k := mid(6), mid(7), mid(8), mid(9), mid(10)
		*r0 = [4]T{a, b, c, d}
		*r1 = [4]T{g, h, i, j}
		*r2 = [4]T{b, c, d, f}
		*r3 = [4]T{h, i, j, k}
	case 8: // horizontal, up
		a, b, c, d, f := avg(2), mid(2), avg(1), mid(1), avg(0)
		g := T((int32(e[1]) + 3*int32(e[0]) + 2) >> 2)
		h := e[0]
		*r0 = [4]T{a, b, c, d}
		*r1 = [4]T{c, d, f, g}
		*r2 = [4]T{f, g, h, h}
		*r3 = [4]T{h, h, h, h}
	}
}

func (c *recon[T]) intra8(w *worker, p, o, stride int) {
	s := c.p[p]
	top := c.top[min(p, 1)]
	rows, up := w.usableLeft(), w.usable(w.b)
	for i := range 4 {
		x, y := i&1, i>>1
		q := o + 8*y*stride + 8*x
		hasLeft := x > 0 || rows>>(2*y)&3 == 3
		hasUp := y > 0 || up
		var hasCorner, hasRight bool
		switch i {
		case 0:
			hasCorner, hasRight = w.usable(w.d), up
		case 1:
			hasCorner, hasRight = up, w.usable(w.c)
		case 2:
			hasCorner, hasRight = rows>>1&1 != 0, true
		case 3:
			hasCorner = true
		}
		// The samples around, filtered: left from the bottom up, corner,
		// above.
		var e, f [25]int32
		if hasLeft {
			for k := range 8 {
				e[7-k] = int32(s[q+k*stride-1])
			}
		}
		if hasCorner {
			e[8] = int32(s[q-stride-1])
		}
		if hasUp {
			for k, v := range s[q-stride:][:8] {
				e[9+k] = int32(v)
			}
			if hasRight {
				for k, v := range s[q-stride+8:][:8] {
					e[17+k] = int32(v)
				}
			} else {
				for k := range 8 {
					e[17+k] = e[16]
				}
			}
		}
		filterEdge(&f, &e, hasLeft, hasUp, hasCorner)
		mode := int(w.modes[at(2*x, 2*y)])
		dst := s[q:]
		predict8(dst, stride, &f, mode, hasLeft, hasUp, c.depth[min(p, 1)])
		if !w.dirty {
			continue
		}
		b := (*[64]int32)(w.coefs[256*p+64*i:])
		if w.bypass {
			losslessBlock(dst, stride, b[:], 8, mode)
		} else if w.coded[p]>>(4*i)&1 != 0 {
			c.idct8(dst, stride, b, top)
		}
	}
}

// filterEdge smooths the samples around an 8x8 block.
func filterEdge(f, e *[25]int32, hasLeft, hasUp, hasCorner bool) {
	if hasUp {
		for k := 10; k < 24; k++ {
			f[k] = (e[k-1] + 2*e[k] + e[k+1] + 2) >> 2
		}
		f[24] = (e[23] + 3*e[24] + 2) >> 2
		if hasCorner {
			f[9] = (e[8] + 2*e[9] + e[10] + 2) >> 2
		} else {
			f[9] = (3*e[9] + e[10] + 2) >> 2
		}
	}
	if hasCorner {
		switch {
		case hasUp && hasLeft:
			f[8] = (e[7] + 2*e[8] + e[9] + 2) >> 2
		case hasUp:
			f[8] = (3*e[8] + e[9] + 2) >> 2
		case hasLeft:
			f[8] = (3*e[8] + e[7] + 2) >> 2
		default:
			f[8] = e[8]
		}
	}
	if hasLeft {
		for k := 1; k < 7; k++ {
			f[k] = (e[k-1] + 2*e[k] + e[k+1] + 2) >> 2
		}
		f[0] = (3*e[0] + e[1] + 2) >> 2
		if hasCorner {
			f[7] = (e[6] + 2*e[7] + e[8] + 2) >> 2
		} else {
			f[7] = (e[6] + 3*e[7] + 2) >> 2
		}
	}
}

// predict8 is 8x8 intra prediction from filtered samples, in the order of
// predict4.
func predict8[T sample](dst []T, stride int, e *[25]int32, mode int, left, up bool, depth int) {
	mid := func(i int) T { return T((e[i-1] + 2*e[i] + e[i+1] + 2) >> 2) }
	avg := func(i int) T { return T((e[i] + e[i+1] + 1) >> 1) }
	put := func(f func(x, y int) T) {
		for y := range 8 {
			row := dst[y*stride:][:8]
			for x := range row {
				row[x] = f(x, y)
			}
		}
	}
	// Directional modes are made of one or two lines of samples that shift
	// from row to row.
	var a, b [24]T
	switch mode {
	case 0:
		for y := range 8 {
			row := dst[y*stride:][:8]
			for x := range row {
				row[x] = T(e[9+x])
			}
		}
	case 1:
		for y := range 8 {
			fill(dst[y*stride:][:8], T(e[7-y]))
		}
	case 2:
		sl, st := int32(0), int32(0)
		for k := range 8 {
			sl += e[k]
			st += e[9+k]
		}
		v := int32(1) << (depth - 1)
		switch {
		case left && up:
			v = (sl + st + 8) >> 4
		case left:
			v = (sl + 4) >> 3
		case up:
			v = (st + 4) >> 3
		}
		for y := range 8 {
			fill(dst[y*stride:][:8], T(v))
		}
	case 3:
		for i := range 14 {
			a[i] = mid(10 + i)
		}
		a[14] = T((e[23] + 3*e[24] + 2) >> 2)
		for y := range 8 {
			copy(dst[y*stride:][:8], a[y:])
		}
	case 4:
		for i := range 15 {
			a[i] = mid(1 + i)
		}
		for y := range 8 {
			copy(dst[y*stride:][:8], a[7-y:])
		}
	case 5:
		// Even rows, then odd ones, with what enters from the left before.
		for i := range 8 {
			a[4+i], b[4+i] = avg(8+i), mid(8+i)
		}
		for i := range 3 {
			a[3-i], b[3-i] = mid(7-2*i), mid(6-2*i)
		}
		for y := range 8 {
			l := &a
			if y&1 != 0 {
				l = &b
			}
			copy(dst[y*stride:][:8], l[4-y/2:])
		}
	case 6:
		for i := range 8 {
			a[2*i], a[2*i+1] = avg(i), mid(i+1)
		}
		for i := range 6 {
			a[16+i] = mid(9 + i)
		}
		for y := range 8 {
			copy(dst[y*stride:][:8], a[14-2*y:])
		}
	case 7:
		for i := range 11 {
			a[i], b[i] = avg(9+i), mid(10+i)
		}
		for y := range 8 {
			l := &a
			if y&1 != 0 {
				l = &b
			}
			copy(dst[y*stride:][:8], l[y/2:])
		}
	case 8:
		put(func(x, y int) T {
			z := x + 2*y
			switch {
			case z > 13:
				return T(e[0])
			case z == 13:
				return T((e[1] + 3*e[0] + 2) >> 2)
			case z&1 != 0:
				return mid(7 - z>>1 - 1)
			}
			return avg(6 - z>>1)
		})
	}
}

// conceal fills a lost macroblock from another picture, or with gray.
func (c *recon[T]) conceal(w *worker, from *picture) {
	var src [3][]T
	if from != nil {
		src = *planes[T](from)
	}
	for p := range 3 {
		bw, bh := 16, 16
		if p > 0 {
			if bw, bh = c.cw, c.ch; bw == 0 {
				return
			}
		}
		o, stride := c.origin(w, p)
		for y := range bh {
			row := c.p[p][o+y*stride:][:bw]
			if from != nil {
				copy(row, src[p][o+y*stride:])
			} else {
				fill(row, 1<<(c.depth[min(p, 1)]-1))
			}
		}
	}
}
