package h264

// The samples around the macroblock are those of the picture before the
// deblocking filter.

// predict16 fills dst with a mode of 16x16 intra prediction.
func (x *encWorker) predict16(dst *[256]uint8, mode int) {
	p, o, s := x.cur.p8[0], 16*x.mby*x.cur.stride[0]+16*x.mbx, x.cur.stride[0]
	left, up := x.a >= 0, x.b >= 0
	switch mode {
	case 0:
		t := *(*[16]uint8)(p[o-s:])
		for y := range 16 {
			*(*[16]uint8)(dst[16*y:]) = t
		}
	case 1:
		for y := range 16 {
			fill(dst[16*y:][:16], p[o+y*s-1])
		}
	case 2:
		v, n := 0, 0
		if left {
			for y := range 16 {
				v += int(p[o+y*s-1])
			}
			n++
		}
		if up {
			for _, t := range p[o-s:][:16] {
				v += int(t)
			}
			n++
		}
		switch n {
		case 0:
			v = 128
		case 1:
			v = (v + 8) >> 4
		default:
			v = (v + 16) >> 5
		}
		fill(dst[:], uint8(v))
	case 3:
		x.above = [16]uint8(p[o-s:])
		for y := range 16 {
			x.left[y] = p[o+y*s-1]
		}
		x.rec.plane(dst[:], 16, x.above[:], x.left[:], int32(p[o-s-1]), 5, 5, 6, 6, 255)
	}
}

// predictC fills dst with a mode of chroma intra prediction.
func (x *encWorker) predictC(dst *[128]uint8, mode int) {
	left, up := x.a >= 0, x.b >= 0
	for i := range 2 {
		p, s := x.cur.p8[1+i], x.cur.stride[1+i]
		o := 8*x.mby*s + 8*x.mbx
		out := dst[8*i:]
		switch mode {
		case 0:
			var l, t [2]int
			for k := range 8 {
				if left {
					l[k>>2] += int(p[o+k*s-1])
				}
				if up {
					t[k>>2] += int(p[o-s+k])
				}
			}
			for b := range 4 {
				bx, by := b&1, b>>1
				v := 128
				switch {
				case left && up && bx == by:
					v = (l[by] + t[bx] + 4) >> 3
				case left && (bx == 0 || !up):
					v = (l[by] + 2) >> 2
				case up:
					v = (t[bx] + 2) >> 2
				}
				for y := range 4 {
					fill(out[16*(4*by+y)+4*bx:][:4], uint8(v))
				}
			}
		case 1:
			for y := range 8 {
				fill(out[16*y:][:8], p[o+y*s-1])
			}
		case 2:
			for y := range 8 {
				*(*[8]uint8)(out[16*y:]) = *(*[8]uint8)(p[o-s:])
			}
		case 3:
			copy(x.above[:8], p[o-s:])
			for y := range 8 {
				x.left[y] = p[o+y*s-1]
			}
			x.rec.plane(out, 16, x.above[:8], x.left[:8], int32(p[o-s-1]), 34, 34, 6, 6, 255)
		}
	}
}

// possible reports if the samples for a mode exist. Modes of 16x16 blocks and
// of chroma have different numbers.
func (x *encWorker) possible(needLeft, needUp, needCorner bool) bool {
	return !(needLeft && x.a < 0 || needUp && x.b < 0 || needCorner && x.d < 0)
}

// intra16 finds the best mode of 16x16 prediction by sums of differences.
func (x *encWorker) intra16() (mode int, cost int32) {
	cost = 1 << 30
	for m := range 4 {
		if !x.possible(m == 1 || m == 3, m == 0 || m == 3, m == 3) {
			continue
		}
		x.predict16(&x.twoY[0], m)
		c := x.satd(part{0, 0, 2, 2}, x.twoY[0][:], 16) + x.price([4]int32{3, 3, 3, 3}[m])
		if c < cost {
			mode, cost = m, c
			x.twoY[0], x.twoY[1] = x.twoY[1], x.twoY[0]
		}
	}
	x.predY = x.twoY[1]
	return mode, cost
}

func (x *encWorker) intraC() (mode int) {
	cost := int32(1 << 30)
	for m := range 4 {
		if !x.possible(m == 1 || m == 3, m == 2 || m == 3, m == 3) {
			continue
		}
		x.predictC(&x.twoC[0], m)
		l, r := x.k.satd(&x.srcC, x.twoC[0][:], 16)
		c := l + r + x.price([4]int32{1, 2, 3, 3}[m])
		if c < cost {
			mode, cost = m, c
			x.predC2 = x.twoC[0]
		}
	}
	return mode
}

// startCanvas copies the samples around the macroblock.
func (x *encWorker) startCanvas() {
	p, s := x.cur.p8[0], x.cur.stride[0]
	o := 16*x.mby*s + 16*x.mbx
	c := &x.canvas
	if x.b >= 0 {
		copy(c[canvasAt-32:][:16], p[o-s:])
		if x.c >= 0 {
			copy(c[canvasAt-16:][:8], p[o-s+16:])
		}
	}
	if x.d >= 0 {
		c[canvasAt-33] = p[o-s-1]
	}
	if x.a >= 0 {
		for y := range 16 {
			c[canvasAt+32*y-1] = p[o+y*s-1]
		}
	}
}

// keepCanvas moves the reconstructed samples to a trial.
func (x *encWorker) keepCanvas(t *trial) {
	for y := range 16 {
		*(*[16]uint8)(t.y[16*y:]) = *(*[16]uint8)(x.canvas[canvasAt+32*y:])
	}
}

// modeCost is the price of an intra mode, given the predicted one.
func (x *encWorker) modeCosts() (same, other int32) { return x.price(1), x.price(4) }

// codeIntra4 chooses modes for the 4x4 blocks one by one and codes them. It
// stops and returns false once the cost is above the limit.
func (x *encWorker) codeIntra4(t *trial, limit int32) (int32, bool) {
	x.startCanvas()
	x.loadModes()
	t.kind = mbI4
	t.nz, t.cbp, t.dc = 0, 0, 0
	same, other := x.modeCosts()
	total := x.price(16)
	c := &x.canvas
	e := &x.edge
	src, pred, co, back, s := &x.work.src4, &x.work.pred4, &x.work.c4, &x.work.back4, &x.work.satd
	for i := range 16 {
		z := int(zorder[i])
		bx, by := z&3, z>>2
		o := canvasAt + 128*by + 4*bx
		left, up := bx > 0 || x.a >= 0, by > 0 || x.b >= 0
		if left {
			e[0], e[1], e[2], e[3] = c[o+95], c[o+63], c[o+31], c[o-1]
		}
		if up {
			*(*[4]uint8)(e[5:]) = *(*[4]uint8)(c[o-32:])
			right := x.c >= 0
			if by > 0 {
				right = bx < 3 && zorder[z-3] < uint8(i)
			} else if bx < 3 {
				right = true
			}
			if right {
				*(*[4]uint8)(e[9:]) = *(*[4]uint8)(c[o-28:])
			} else {
				v := e[8]
				e[9], e[10], e[11], e[12] = v, v, v, v
			}
		}
		if left && up {
			e[4] = c[o-33]
		}
		// The source four times, for as many modes at once.
		for y := range 4 {
			v := *(*[4]uint8)(x.srcY[16*(4*by+y)+4*bx:])
			r := (*[16]uint8)(src[16*y:])
			*(*[4]uint8)(r[0:]), *(*[4]uint8)(r[4:]), *(*[4]uint8)(r[8:]), *(*[4]uint8)(r[12:]) = v, v, v, v
		}
		k := at(bx, by)
		likely := int(min(x.modes[k-1], x.modes[k-8]))
		if likely < 0 {
			likely = 2
		}
		list, n := modesFor(left, up)
		for j, m := range list[:n] {
			predict4(pred[j>>2][4*(j&3):], 16, e, int(m), left, up, 8)
		}
		best, cost := 0, int32(1<<30)
		for j := 0; j < n; j += 4 {
			x.k.satd4(src, &pred[j>>2], s)
			for u := range min(4, n-j) {
				v := s[u] + other
				if int(list[j+u]) == likely {
					v = s[u] + same
				}
				if v < cost {
					best, cost = j+u, v
				}
			}
		}
		if total += cost; total > limit {
			return total, false
		}
		t.modes[z] = int8(list[best])
		x.modes[k] = int8(list[best])
		p := &pred[best>>2]
		*back = [64]int16{}
		b := best & 3
		x.k.forward4(co, src, p)
		if x.quant4((*[16]int16)(back[16*b:]), (*[16]int16)(co[16*b:]), (*[16]int16)(t.levels.luma[16*i:]), 0, 2) {
			t.nz |= 1 << z
			t.cbp |= 1 << (i >> 2)
			x.k.scale((*[16]int16)(back[16*b:]), (*[16]int16)(back[16*b:]), &x.q.back4)
			x.k.inverse4(p, back)
		}
		for y := range 4 {
			*(*[4]uint8)(c[o+32*y:]) = *(*[4]uint8)(p[16*y+4*b:])
		}
	}
	x.keepCanvas(t)
	return total, true
}

// modesFor lists the modes of 4x4 and 8x8 prediction that the samples allow.
func modesFor(left, up bool) (*[9]uint8, int) {
	switch {
	case left && up:
		return &[9]uint8{0, 1, 2, 3, 4, 5, 6, 7, 8}, 9
	case left:
		return &[9]uint8{1, 2, 8}, 3
	case up:
		return &[9]uint8{0, 2, 3, 7}, 4
	}
	return &[9]uint8{2}, 1
}

func (x *encWorker) codeIntra8(t *trial, limit int32) (int32, bool) {
	x.startCanvas()
	x.loadModes()
	t.kind = mbI8 | mbT8
	t.nz, t.cbp, t.dc = 0, 0, 0
	same, other := x.modeCosts()
	total := x.price(4)
	c := &x.canvas
	src, pred, back := &x.work.src8, &x.work.pred8, &x.work.back8
	for i := range 4 {
		bx, by := i&1, i>>1
		o := canvasAt + 256*by + 8*bx
		left, up := bx > 0 || x.a >= 0, by > 0 || x.b >= 0
		corner := [4]bool{x.d >= 0, x.b >= 0, x.a >= 0, true}[i]
		right := [4]bool{x.b >= 0, x.c >= 0, true, false}[i]
		var e, f [25]int32
		if left {
			for k := range 8 {
				e[7-k] = int32(c[o+32*k-1])
			}
		}
		if corner {
			e[8] = int32(c[o-33])
		}
		if up {
			for k := range 8 {
				e[9+k] = int32(c[o-32+k])
			}
			for k := range 8 {
				if right {
					e[17+k] = int32(c[o-24+k])
				} else {
					e[17+k] = e[16]
				}
			}
		}
		filterEdge(&f, &e, left, up, corner)
		for y := range 8 {
			v := *(*[8]uint8)(x.srcY[16*(8*by+y)+8*bx:])
			*(*[8]uint8)(src[16*y:]), *(*[8]uint8)(src[16*y+8:]) = v, v
		}
		k := at(2*bx, 2*by)
		likely := int(min(x.modes[k-1], x.modes[k-8]))
		if likely < 0 {
			likely = 2
		}
		list, n := modesFor(left, up)
		for j, m := range list[:n] {
			predict8(pred[j>>1][8*(j&1):], 16, &f, int(m), left, up, 8)
		}
		best, cost := 0, int32(1<<30)
		for j := 0; j < n; j += 2 {
			a, b := x.k.satd8(src, &pred[j>>1])
			for u, s := range [2]int32{a, b} {
				if j+u >= n {
					break
				}
				v := s + other
				if int(list[j+u]) == likely {
					v = s + same
				}
				if v < cost {
					best, cost = j+u, v
				}
			}
		}
		if total += cost; total > limit {
			return total, false
		}
		m := int8(list[best])
		for y := range 2 {
			z := 4*(2*by+y) + 2*bx
			t.modes[z], t.modes[z+1] = m, m
			x.modes[k+8*y], x.modes[k+8*y+1] = m, m
		}
		p := &pred[best>>1]
		*back = [128]int16{}
		b := best & 1
		x.k.forward8(&x.coef, src, p)
		if x.quant8((*[64]int16)(back[64*b:]), (*[64]int16)(x.coef[64*b:]), (*[64]int16)(t.levels.luma[64*i:]), 0) {
			t.nz |= 0x33 << (8*by + 2*bx)
			t.cbp |= 1 << i
			x.k.scale8(&x.coefBack, back, x.mbQP)
			x.k.inverse8(p, &x.coefBack)
		}
		for y := range 8 {
			*(*[8]uint8)(c[o+32*y:]) = *(*[8]uint8)(p[16*y+8*b:])
		}
	}
	x.keepCanvas(t)
	return total, true
}
