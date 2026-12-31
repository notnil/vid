package h264

// kernels are the inner loops for one type of samples. Most have a vector
// version for samples of eight bits.
type kernels[T sample] struct {
	// luma interpolates w x h samples from src[o] on at a quarter position.
	luma func(dst []T, ds int, src []T, o, ss, w, h, fx, fy int, top int32)
	// chroma interpolates at an eighth position.
	chroma func(dst []T, ds int, src []T, ss, w, h, fx, fy int)
	// mix averages src into dst.
	mix func(dst []T, ds int, src []T, ss, w, h int)
	// weigh scales a prediction, and blend mixes two.
	weigh func(dst []T, ds, w, h int, weight, offset int32, denom uint, top int32)
	blend func(dst []T, ds int, src []T, ss, w, h int, w0, w1, offset int32, denom uint, top int32)
	// idct4 and idct8 add the inverse transform of a transposed block and
	// clear it.
	idct4 func(dst []T, stride int, c *[16]int32, top int32)
	idct8 func(dst []T, stride int, c *[64]int32, top int32)
	plane func(dst []T, stride int, t, l []T, corner, a, b int32, sa, sb uint, top int32)

	// The deblocking filters change the lines on both sides of the edge
	// before p[at]. Across is the step over the edge, and along the one to the
	// next line. The limits tc hold for seg lines each; they are negative
	// where nothing changes. The strong filters have none and take n lines.
	edgeLuma     func(p []T, at, across, along, seg int, alpha, beta int32, tc *[4]int32, top int32)
	edgeChroma   func(p []T, at, across, along, seg int, alpha, beta int32, tc *[4]int32, top int32)
	strongLuma   func(p []T, at, across, along, n int, alpha, beta int32)
	strongChroma func(p []T, at, across, along, n int, alpha, beta int32)
	// chromaPair filters eight lines of both chroma planes, with the strong
	// filter if tc is nil.
	chromaPair func(u, v []T, at, across, along int, alpha, beta int32, tc *[4]int32, top int32)
}

func newKernels[T sample]() kernels[T] {
	k := kernels[T]{
		luma:         lumaScalar[T],
		chroma:       chromaScalar[T],
		mix:          mixScalar[T],
		weigh:        weighScalar[T],
		blend:        blendScalar[T],
		idct4:        idct4Scalar[T],
		idct8:        idct8Scalar[T],
		plane:        planeScalar[T],
		edgeLuma:     edgeLumaScalar[T],
		edgeChroma:   edgeChromaScalar[T],
		strongLuma:   strongLumaScalar[T],
		strongChroma: strongChromaScalar[T],
		chromaPair:   chromaPairScalar[T],
	}
	if k8, ok := any(&k).(*kernels[uint8]); ok {
		vectorize(k8)
	}
	return k
}

func lumaScalar[T sample](dst []T, ds int, src []T, o, ss, w, h, fx, fy int, top int32) {
	at := func(x, y int) int32 { return int32(src[o+y*ss+x]) }
	if fx|fy == 0 {
		for y := range h {
			copy(dst[y*ds:][:w], src[o+y*ss:])
		}
		return
	}
	tap := func(a, b, c, d, e, f int32) int32 { return a - 5*b + 20*c + 20*d - 5*e + f }
	horizontal := func(x, y int) int32 {
		return clip((tap(at(x-2, y), at(x-1, y), at(x, y), at(x+1, y), at(x+2, y), at(x+3, y))+16)>>5, 0, top)
	}
	vertical := func(x, y int) int32 {
		return clip((tap(at(x, y-2), at(x, y-1), at(x, y), at(x, y+1), at(x, y+2), at(x, y+3))+16)>>5, 0, top)
	}
	center := func(x, y int) int32 {
		var t [6]int32
		for i := range 6 {
			j := y + i - 2
			t[i] = tap(at(x-2, j), at(x-1, j), at(x, j), at(x+1, j), at(x+2, j), at(x+3, j))
		}
		return clip((tap(t[0], t[1], t[2], t[3], t[4], t[5])+512)>>10, 0, top)
	}
	for y := range h {
		row := dst[y*ds:][:w]
		for x := range row {
			var a, b int32
			switch {
			case fy == 0:
				a = horizontal(x, y)
				b = a
				if fx != 2 {
					b = at(x+fx>>1, y)
				}
			case fx == 0:
				a = vertical(x, y)
				b = a
				if fy != 2 {
					b = at(x, y+fy>>1)
				}
			case fx == 2:
				a = center(x, y)
				b = a
				if fy != 2 {
					b = horizontal(x, y+fy>>1)
				}
			case fy == 2:
				a, b = center(x, y), vertical(x+fx>>1, y)
			default:
				a, b = horizontal(x, y+fy>>1), vertical(x+fx>>1, y)
			}
			row[x] = T((a + b + 1) >> 1)
		}
	}
}

func chromaScalar[T sample](dst []T, ds int, src []T, ss, w, h, fx, fy int) {
	a, b, c, d := int32((8-fx)*(8-fy)), int32(fx*(8-fy)), int32((8-fx)*fy), int32(fx*fy)
	next := min(fy, 1) * ss // the line below the block counts only if needed
	for y := range h {
		row := dst[y*ds:][:w]
		s, t := src[y*ss:][:w+1], src[y*ss+next:][:w+1]
		for x := range row {
			row[x] = T((a*int32(s[x]) + b*int32(s[x+1]) + c*int32(t[x]) + d*int32(t[x+1]) + 32) >> 6)
		}
	}
}

func mixScalar[T sample](dst []T, ds int, src []T, ss, w, h int) {
	for y := range h {
		row, s := dst[y*ds:][:w], src[y*ss:][:w]
		for x := range row {
			row[x] = T((int32(row[x]) + int32(s[x]) + 1) >> 1)
		}
	}
}

func weighScalar[T sample](dst []T, ds, w, h int, weight, offset int32, denom uint, top int32) {
	round := int32(0)
	if denom > 0 {
		round = 1 << (denom - 1)
	}
	for y := range h {
		row := dst[y*ds:][:w]
		for x := range row {
			row[x] = T(clip((int32(row[x])*weight+round)>>denom+offset, 0, top))
		}
	}
}

func blendScalar[T sample](dst []T, ds int, src []T, ss, w, h int, w0, w1, offset int32, denom uint, top int32) {
	for y := range h {
		row, s := dst[y*ds:][:w], src[y*ss:][:w]
		for x := range row {
			row[x] = T(clip((int32(row[x])*w0+int32(s[x])*w1+1<<denom)>>(denom+1)+offset, 0, top))
		}
	}
}

func idct4Scalar[T sample](dst []T, stride int, c *[16]int32, top int32) {
	c[0] += 32
	for i := range 4 {
		a, b, d, e := c[i], c[4+i], c[8+i], c[12+i]
		s, t := a+d, a-d
		u, v := b>>1-e, b+e>>1
		c[i], c[4+i], c[8+i], c[12+i] = s+v, t+u, t-u, s-v
	}
	for x := range 4 {
		a, b, d, e := c[4*x], c[4*x+1], c[4*x+2], c[4*x+3]
		s, t := a+d, a-d
		u, v := b>>1-e, b+e>>1
		for y, r := range [4]int32{s + v, t + u, t - u, s - v} {
			p := &dst[y*stride+x]
			*p = T(clip(int32(*p)+r>>6, 0, top))
		}
	}
	*c = [16]int32{}
}

func idct8Pass(c *[8]int32) {
	a0, a2 := c[0]+c[4], c[0]-c[4]
	a4, a6 := c[2]>>1-c[6], c[2]+c[6]>>1
	b0, b2, b4, b6 := a0+a6, a2+a4, a2-a4, a0-a6
	a1 := -c[3] + c[5] - c[7] - c[7]>>1
	a3 := c[1] + c[7] - c[3] - c[3]>>1
	a5 := -c[1] + c[7] + c[5] + c[5]>>1
	a7 := c[3] + c[5] + c[1] + c[1]>>1
	b1, b7 := a1+a7>>2, a7-a1>>2
	b3, b5 := a3+a5>>2, a3>>2-a5
	*c = [8]int32{b0 + b7, b2 + b5, b4 + b3, b6 + b1, b6 - b1, b4 - b3, b2 - b5, b0 - b7}
}

func idct8Scalar[T sample](dst []T, stride int, c *[64]int32, top int32) {
	c[0] += 32
	for i := range 8 {
		var t [8]int32
		for k := range t {
			t[k] = c[8*k+i]
		}
		idct8Pass(&t)
		for k, v := range t {
			c[8*k+i] = v
		}
	}
	for x := range 8 {
		t := (*[8]int32)(c[8*x:])
		idct8Pass(t)
		for y, r := range t {
			p := &dst[y*stride+x]
			*p = T(clip(int32(*p)+r>>6, 0, top))
		}
	}
	*c = [64]int32{}
}

func edgeLumaScalar[T sample](p []T, at, across, along, seg int, alpha, beta int32, tc *[4]int32, top int32) {
	for i := range 4 * seg {
		limit := tc[i/seg]
		if limit < 0 {
			continue
		}
		q := at + i*along
		p0, p1, p2 := int32(p[q-across]), int32(p[q-2*across]), int32(p[q-3*across])
		q0, q1, q2 := int32(p[q]), int32(p[q+across]), int32(p[q+2*across])
		if abs(p0-q0) >= alpha || abs(p1-p0) >= beta || abs(q1-q0) >= beta {
			continue
		}
		t := limit
		if abs(p2-p0) < beta {
			t++
			p[q-2*across] = T(p1 + clip((p2+(p0+q0+1)>>1-2*p1)>>1, -limit, limit))
		}
		if abs(q2-q0) < beta {
			t++
			p[q+across] = T(q1 + clip((q2+(p0+q0+1)>>1-2*q1)>>1, -limit, limit))
		}
		d := clip(((q0-p0)*4+p1-q1+4)>>3, -t, t)
		p[q-across] = T(clip(p0+d, 0, top))
		p[q] = T(clip(q0-d, 0, top))
	}
}

func edgeChromaScalar[T sample](p []T, at, across, along, seg int, alpha, beta int32, tc *[4]int32, top int32) {
	for i := range 4 * seg {
		limit := tc[i/seg]
		if limit < 0 {
			continue
		}
		q := at + i*along
		p0, p1 := int32(p[q-across]), int32(p[q-2*across])
		q0, q1 := int32(p[q]), int32(p[q+across])
		if abs(p0-q0) >= alpha || abs(p1-p0) >= beta || abs(q1-q0) >= beta {
			continue
		}
		d := clip(((q0-p0)*4+p1-q1+4)>>3, -limit-1, limit+1)
		p[q-across] = T(clip(p0+d, 0, top))
		p[q] = T(clip(q0-d, 0, top))
	}
}

func chromaPairScalar[T sample](u, v []T, at, across, along int, alpha, beta int32, tc *[4]int32, top int32) {
	for _, p := range [2][]T{u, v} {
		if tc == nil {
			strongChromaScalar(p, at, across, along, 8, alpha, beta)
		} else {
			edgeChromaScalar(p, at, across, along, 2, alpha, beta, tc, top)
		}
	}
}

func strongLumaScalar[T sample](p []T, at, across, along, n int, alpha, beta int32) {
	for i := range n {
		q := at + i*along
		p0, p1, p2 := int32(p[q-across]), int32(p[q-2*across]), int32(p[q-3*across])
		q0, q1, q2 := int32(p[q]), int32(p[q+across]), int32(p[q+2*across])
		if abs(p0-q0) >= alpha || abs(p1-p0) >= beta || abs(q1-q0) >= beta {
			continue
		}
		near := abs(p0-q0) < alpha>>2+2
		if near && abs(p2-p0) < beta {
			p3 := int32(p[q-4*across])
			p[q-across] = T((p2 + 2*p1 + 2*p0 + 2*q0 + q1 + 4) >> 3)
			p[q-2*across] = T((p2 + p1 + p0 + q0 + 2) >> 2)
			p[q-3*across] = T((2*p3 + 3*p2 + p1 + p0 + q0 + 4) >> 3)
		} else {
			p[q-across] = T((2*p1 + p0 + q1 + 2) >> 2)
		}
		if near && abs(q2-q0) < beta {
			q3 := int32(p[q+3*across])
			p[q] = T((p1 + 2*p0 + 2*q0 + 2*q1 + q2 + 4) >> 3)
			p[q+across] = T((p0 + q0 + q1 + q2 + 2) >> 2)
			p[q+2*across] = T((2*q3 + 3*q2 + q1 + q0 + p0 + 4) >> 3)
		} else {
			p[q] = T((2*q1 + q0 + p1 + 2) >> 2)
		}
	}
}

func strongChromaScalar[T sample](p []T, at, across, along, n int, alpha, beta int32) {
	for i := range n {
		q := at + i*along
		p0, p1 := int32(p[q-across]), int32(p[q-2*across])
		q0, q1 := int32(p[q]), int32(p[q+across])
		if abs(p0-q0) >= alpha || abs(p1-p0) >= beta || abs(q1-q0) >= beta {
			continue
		}
		p[q-across] = T((2*p1 + p0 + q1 + 2) >> 2)
		p[q] = T((2*q1 + q0 + p1 + 2) >> 2)
	}
}
