package vp9

//go:generate go run ./gen

// transformSpace is memory for the values between the two directions.
type transformSpace struct{ a, b [1024]int16 }

// deepSpace is that for samples of more than 8 bits, and the coefficients.
type deepSpace struct{ coeffs, a, b [1024]int32 }

func clip16(v int32) int32 { return min(max(v, -32768), 32767) }

func round16(v int32) int32 { return clip16((v + 1<<13) >> 14) }

func roundDeep(v int64) int64 { return (v + 1<<13) >> 14 }

// The final shift by size of the transform.
var finalShift = [4]int{4, 5, 6, 6}

// lanes runs a transform in one direction. It reads line after line, each a
// coefficient of all the transforms that run side by side, of which it does
// the one at o, or the 16 from there on for vectors.
type lanes[T int16 | int32] func(out, in *[1024]T, o int)

// Transforms by size and by how many quarters of the coefficients there can
// be: all, half, or one.
var (
	cosines     = [4][3]lanes[int16]{{cosine4, cosine4, cosine4}, {cosine8, cosine4of8, cosine4of8}, {cosine16, cosine8of16, cosine4of16}, {cosine32, cosine16of32, cosine8of32}}
	sines       = [4]lanes[int16]{sine4, sine8, sine16, nil}
	cosinesDeep = [4][3]lanes[int32]{{cosine4Deep, cosine4Deep, cosine4Deep}, {cosine8Deep, cosine4of8Deep, cosine4of8Deep},
		{cosine16Deep, cosine8of16Deep, cosine4of16Deep}, {cosine32Deep, cosine16of32Deep, cosine8of32Deep}}
	sinesDeep = [4]lanes[int32]{sine4Deep, sine8Deep, sine16Deep, nil}
)

// part returns which variant to use if there are no coefficients past last.
func part(last, n int) int {
	switch {
	case last < n/4:
		return 2
	case last < n/2:
		return 1
	}
	return 0
}

// inverseScalar adds the inverse transform of coefficients to dst. The mask
// has all bits of the positions of coefficients that are not zero.
func inverseScalar(dst []uint8, stride int, coeffs *[1024]int16, tx, kind, mask int, s *transformSpace) {
	a, b := &s.a, &s.b
	pass(a, b, coeffs, tx, kind, mask, &cosines, &sines)
	n := 4 << tx
	shift := finalShift[tx]
	r := int32(1) << (shift - 1)
	for y := range n {
		row := dst[y*stride:][:n]
		for x := range row {
			row[x] = uint8(min(max(int32(row[x])+min(int32(a[y*lineLen+x])+r, 32767)>>shift, 0), 255))
		}
	}
}

// pass runs both directions; the result is in a, row by row.
func pass[T int16 | int32](a, b, coeffs *[1024]T, tx, kind, mask int, cosines *[4][3]lanes[T], sines *[4]lanes[T]) {
	n := 4 << tx
	lastX, lastY := mask/lineLen, mask%lineLen
	across, down := cosines[tx][part(lastX, n)], cosines[tx][part(lastY, n)]
	if kind&dctAdst != 0 {
		across = sines[tx]
	}
	if kind&adstDct != 0 {
		down = sines[tx]
	}
	for o := range min(lastY+1, n) {
		across(a, coeffs, o)
		for x := range n {
			b[o*lineLen+x] = a[x*lineLen+o]
		}
	}
	// Lines without coefficients can be left from before.
	for o := min(lastY+1, n); o < n; o++ {
		clear(b[o*lineLen:][:n])
	}
	for o := range n {
		down(a, b, o)
	}
}

// inverseDeep is inverse for samples of more than 8 bits.
func inverseDeep(dst []uint16, stride int, tx, kind, mask, depth int, s *deepSpace) {
	a, b := &s.a, &s.b
	pass(a, b, &s.coeffs, tx, kind, mask, &cosinesDeep, &sinesDeep)
	n := 4 << tx
	shift := finalShift[tx]
	limit := int64(1)<<depth - 1
	for y := range n {
		row := dst[y*stride:][:n]
		for x := range row {
			row[x] = uint16(min(max(int64(row[x])+(int64(a[y*lineLen+x])+1<<(shift-1))>>shift, 0), limit))
		}
	}
}

// hadamard is the transform of lossless blocks.
func hadamard[T sample, C int16 | int32](dst []T, stride int, coeffs []C, mask, depth int) {
	var m [16]int32
	turn := func(a, c, d, b int32) (int32, int32, int32, int32) {
		a += c
		d -= b
		e := (a - d) >> 1
		b = e - b
		c = e - c
		return a - b, b, c, d + c
	}
	for y := range 4 {
		c := func(x int) int32 { return int32(coeffs[x*lineLen+y]) >> 2 }
		m[4*y], m[4*y+1], m[4*y+2], m[4*y+3] = turn(c(0), c(1), c(2), c(3))
	}
	limit := int32(1)<<depth - 1
	for x := range 4 {
		var v [4]int32
		v[0], v[1], v[2], v[3] = turn(m[x], m[4+x], m[8+x], m[12+x])
		for y := range v {
			d := &dst[y*stride+x]
			*d = T(min(max(int32(*d)+v[y], 0), limit))
		}
	}
}
