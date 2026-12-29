package h265

// lanesBuf holds eight columns or rows of a transform side by side.
type lanesBuf struct {
	in, out [32 * 8]int32
	mid     [32 * 32]int32
}

func clip16(v int32) int32 { return min(max(v, -32768), 32767) }

// sine4 is the inverse of the transform for small luma blocks.
func sine4(c []int32, shift int) {
	_ = c[15]
	for x := range 4 {
		a, b, d, e := c[x], c[4+x], c[8+x], c[12+x]
		s0, s1, s2, s3 := a+d, d+e, a-e, 74*b
		c[x] = clip16((29*s0 + 55*s1 + s3 + 64) >> 7)
		c[4+x] = clip16((55*s2 - 29*s1 + s3 + 64) >> 7)
		c[8+x] = clip16((74*(a-d+e) + 64) >> 7)
		c[12+x] = clip16((55*s0 + 29*s2 - s3 + 64) >> 7)
	}
	r := int32(1) << (shift - 1)
	for y := 0; y < 16; y += 4 {
		a, b, d, e := c[y], c[y+1], c[y+2], c[y+3]
		s0, s1, s2, s3 := a+d, d+e, a-e, 74*b
		c[y] = (29*s0 + 55*s1 + s3 + r) >> shift
		c[y+1] = (55*s2 - 29*s1 + s3 + r) >> shift
		c[y+2] = (74*(a-d+e) + r) >> shift
		c[y+3] = (55*s0 + 29*s2 - s3 + r) >> shift
	}
}

func cosine4(c []int32, shift int) {
	_ = c[15]
	for x := range 4 {
		a, b, d, e := c[x], c[4+x], c[8+x], c[12+x]
		e0, e1 := 64*(a+d), 64*(a-d)
		o0, o1 := 83*b+36*e, 36*b-83*e
		c[x], c[4+x] = clip16((e0+o0+64)>>7), clip16((e1+o1+64)>>7)
		c[8+x], c[12+x] = clip16((e1-o1+64)>>7), clip16((e0-o0+64)>>7)
	}
	r := int32(1) << (shift - 1)
	for y := 0; y < 16; y += 4 {
		a, b, d, e := c[y], c[y+1], c[y+2], c[y+3]
		e0, e1 := 64*(a+d), 64*(a-d)
		o0, o1 := 83*b+36*e, 36*b-83*e
		c[y], c[y+1] = (e0+o0+r)>>shift, (e1+o1+r)>>shift
		c[y+2], c[y+3] = (e1-o1+r)>>shift, (e0-o0+r)>>shift
	}
}

// inverse undoes the cosine transform of a block of eight samples or more,
// whose coefficients beyond (maxX, maxY) are zero.
func inverse(c []int32, lg, maxX, maxY, shift int, b *lanesBuf) {
	n := 1 << lg
	b.columns(c, lg, maxX, maxY)
	for y := 0; y < n; y += 8 {
		b.row(y, lg, maxX, shift)
		for i := range 8 {
			row := c[(y+i)*n:][:n]
			for x := range row {
				row[x] = b.out[x*8+i]
			}
		}
	}
}

// columns runs the first pass, into b.mid.
func (b *lanesBuf) columns(c []int32, lg, maxX, maxY int) {
	n := 1 << lg
	for x := 0; x <= maxX; x += 8 {
		inverseLanes(b.mid[x:], n, c[x:], n, lg, maxY, 7)
	}
}

// row runs the second pass over eight lines, into b.out.
func (b *lanesBuf) row(y, lg, maxX, shift int) {
	n := 1 << lg
	for x := 0; x <= maxX; x += 8 {
		turn8((*[64]int32)(b.in[8*x:]), b.mid[y*n+x:], n)
	}
	inverseLanes(b.out[:], 8, b.in[:], 8, lg, maxX, shift)
}

// laneLimit is the largest result of a pass. Only the first has one that
// matters, but residuals of deep samples do not fit 16 bits.
func laneLimit(shift int) int32 {
	if shift == 7 {
		return 1<<15 - 1
	}
	return 1<<20 - 1
}

// inverseLanesScalar transforms eight columns of 1<<lg numbers side by side.
// Their lines are ss apart and those beyond last are zero.
func inverseLanesScalar(dst []int32, ds int, src []int32, ss, lg, last, shift int) {
	var in, out [32]int32
	r, limit := int32(1)<<(shift-1), laneLimit(shift)
	for i := range 8 {
		for k := range last + 1 {
			in[k] = src[k*ss+i]
		}
		cosine(&out, &in, lg, last)
		for k := range 1 << lg {
			dst[k*ds+i] = min(max((out[k]+r)>>shift, ^limit), limit)
		}
	}
}

// cosine is a one-dimensional inverse transform of 1<<lg points, of which
// those beyond last are zero.
func cosine(out, in *[32]int32, lg, last int) {
	n, step := 1<<lg, 32>>lg
	// Even part: a butterfly for each halving.
	var e [32]int32
	e[0], e[1] = 64*in[0], 64*in[0]
	if last >= n/2 {
		e[0] += 64 * in[n/2]
		e[1] -= 64 * in[n/2]
	}
	for size := 4; size <= n; size *= 2 {
		first := n / size // odd multiples of this belong here
		var o [16]int32
		for k := first; k <= last; k += 2 * first {
			v := in[k]
			if v == 0 {
				continue
			}
			row := &basis[k*step]
			for j := range size / 2 {
				o[j] += v * int32(row[j])
			}
		}
		var t [32]int32
		for j := range size / 2 {
			t[j], t[size-1-j] = e[j]+o[j], e[j]-o[j]
		}
		e = t
	}
	*out = e
}

// transformWide is the inverse transform of the extended precision profiles.
func transformWide(c []int32, lg int, sine bool, shift int, lo int64) {
	n := 1 << lg
	at := func(k, j int) int64 {
		if sine {
			return int64(sineBasis[k][j])
		}
		return int64(basis[k<<(5-lg)][j])
	}
	var t [32]int64
	pass := func(o, step, shift int) {
		for j := range n {
			t[j] = 0
			for k := range n {
				t[j] += at(k, j) * int64(c[o+k*step])
			}
		}
		for j := range n {
			c[o+j*step] = int32(min(max((t[j]+int64(1)<<(shift-1))>>shift, lo), ^lo))
		}
	}
	for x := range n {
		pass(x, n, 7)
	}
	for y := range n {
		pass(y*n, 1, shift)
	}
}

var sineBasis = [4][4]int8{{29, 55, 74, 84}, {74, 74, 0, -74}, {84, -29, -74, 55}, {55, -84, 74, -29}}

// turn8Scalar copies an eight by eight block out of src, transposed.
func turn8Scalar(dst *[64]int32, src []int32, stride int) {
	for y := range 8 {
		for x := range 8 {
			dst[x*8+y] = src[y*stride+x]
		}
	}
}
