//go:build goexperiment.simd && amd64 && !nosimd

package vp9

import (
	"encoding/binary"
	"simd/archsimd"
	"unsafe"
)

var hasAVX2 = archsimd.X86.AVX2()

type (
	i16 = archsimd.Int16x16
	i32 = archsimd.Int32x8
	u8  = archsimd.Uint8x32
)

func load(p *[16]int16) i16 { return archsimd.LoadInt16x16Array(p) }

func splat(v int16) i16 { return archsimd.BroadcastInt16x16(v) }

// twice repeats two values.
func twice(a, b int16) (t [16]int16) {
	for i := 0; i < 16; i += 2 {
		t[i], t[i+1] = a, b
	}
	return t
}

// laneMask repeats a byte shuffle for both halves of a register.
func laneMask(m ...int8) (t [32]int8) {
	copy(t[:], m)
	copy(t[16:], m)
	return t
}

func mask(p *[32]int8) archsimd.Int8x32 { return archsimd.LoadInt8x32Array(p) }

func bytesAt(p []uint8, o int) *[16]uint8 {
	_ = p[o+15]
	return (*[16]uint8)(unsafe.Pointer(&p[o]))
}

func wideAt(p []uint8, o int) *[32]uint8 {
	_ = p[o+31]
	return (*[32]uint8)(unsafe.Pointer(&p[o]))
}

// widen loads 16 bytes as 16-bit lanes.
func widen(p *[16]uint8) i16 {
	return archsimd.LoadUint8x16Array(p).ExtendToUint16().BitsToInt16()
}

func clampTo(v, limit i16) i16 { return v.Max(i16{}).Min(limit) }

var (
	packLo = laneMask(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1)
	packHi = laneMask(-1, -1, -1, -1, -1, -1, -1, -1, 0, 2, 4, 6, 8, 10, 12, 14)
	middle = [8]uint32{0, 1, 4, 5, 2, 3, 6, 7}
)

// pack puts the low bytes of a and b next to each other.
func pack(a, b i16) u8 {
	v := a.AsUint8x32().PermuteOrZeroGrouped(mask(&packLo)).Or(b.AsUint8x32().PermuteOrZeroGrouped(mask(&packHi)))
	return v.ReshapeToUint32s().Permute(archsimd.LoadUint32x8Array(&middle)).ReshapeToUint8s()
}

// store2 stores the low bytes of a and b.
func store2(a, b i16, p, q *[16]uint8) {
	v := pack(a, b)
	v.GetLo().StoreArray(p)
	v.GetHi().StoreArray(q)
}

func newKernels[T sample]() kernels[T] {
	k := scalarKernels[T]()
	if hasAVX2 {
		if p, ok := any(&k).(*kernels[uint8]); ok {
			*p = kernels[uint8]{acrossBytes, downBytes, averageBytes, edgeBytes}
		} else {
			*any(&k).(*kernels[uint16]) = kernels[uint16]{acrossWords, downWords, averageWords, edgeWords}
		}
	}
	return k
}

func pairOf(a, b int16) archsimd.Int8x32 {
	return splat(a&0xFF | b<<8).AsInt8x32()
}

// total adds the products of the pairs of taps. The outer ones are small, and
// the order of the others is such that only sums that end up out of range
// anyway can saturate.
func total(p01, p23, p45, p67 i16) i16 {
	return p01.AddSaturated(p67).AddSaturated(p23.Min(p45)).AddSaturated(p23.Max(p45)).AddSaturated(splat(64)).ShiftAllRight(7)
}

// span returns a pointer to p[o] after a check that h lines of n samples from
// there on are in the slice. A check for each line takes longer than the
// arithmetic. Pointers past the end are not allowed even if nothing uses them,
// so the callers add to the first one.
func span[T sample](p []T, o, stride, n, h int) unsafe.Pointer {
	_ = p[o+(h-1)*stride+n-1]
	return unsafe.Pointer(&p[o])
}

func load16(p unsafe.Pointer, o int) i16 {
	return archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(p, o))).ExtendToUint16().BitsToInt16()
}

func load32(p unsafe.Pointer, o int) u8 {
	return archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Add(p, o)))
}

func join16(p unsafe.Pointer, a, b int) u8 {
	return u8{}.SetLo(archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(p, a)))).SetHi(archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(p, b))))
}

var (
	from0 = laneMask(0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8)
	from2 = laneMask(2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10)
	from4 = laneMask(4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12)
	from6 = laneMask(6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14)
)

// put8 stores eight numbers from each half as bytes, limited to their range.
func put8(d unsafe.Pointer, a, b int, v i16) {
	var t [4]uint64
	clampTo(v, splat(255)).AsUint8x32().PermuteOrZeroGrouped(mask(&packLo)).ReshapeToUint64s().StoreArray(&t)
	*(*uint64)(unsafe.Add(d, a)), *(*uint64)(unsafe.Add(d, b)) = t[0], t[2]
}

// acrossBytes8 and downBytes8 are for blocks of up to eight columns. They have
// a line in each half of a register.
func acrossBytes8(dst []uint8, ds int, src []uint8, o, stride, h int, taps *[8]int16) {
	c01, c23, c45, c67 := pairOf(taps[0], taps[1]), pairOf(taps[2], taps[3]), pairOf(taps[4], taps[5]), pairOf(taps[6], taps[7])
	m0, m2, m4, m6 := mask(&from0), mask(&from2), mask(&from4), mask(&from6)
	s, d := span(src, o-3, stride, 16, h), span(dst, 0, ds, 8, h)
	for y := 0; y < h; y += 2 {
		next := min(y+1, h-1)
		v := join16(s, y*stride, next*stride)
		put8(d, y*ds, next*ds, total(v.PermuteOrZeroGrouped(m0).DotProductPairsSaturated(c01), v.PermuteOrZeroGrouped(m2).DotProductPairsSaturated(c23),
			v.PermuteOrZeroGrouped(m4).DotProductPairsSaturated(c45), v.PermuteOrZeroGrouped(m6).DotProductPairsSaturated(c67)))
	}
	archsimd.ClearAVXUpperBits()
}

func downBytes8(dst []uint8, ds int, src []uint8, o, stride, h int, taps *[8]int16) {
	c01, c23, c45, c67 := pairOf(taps[0], taps[1]), pairOf(taps[2], taps[3]), pairOf(taps[4], taps[5]), pairOf(taps[6], taps[7])
	rows := (h + 1) &^ 1
	s, d := span(src, o-3*stride, stride, 16, rows+7), span(dst, 0, ds, 8, rows)
	// at has lines y and y+1 side by side, and y+1 and y+2.
	at := func(y int) u8 {
		a, b := join16(s, y*stride, (y+1)*stride), join16(s, (y+1)*stride, (y+2)*stride)
		return a.ReshapeToUint64s().InterleaveLoGrouped(b.ReshapeToUint64s()).ReshapeToUint8s().PermuteOrZeroGrouped(mask(&pairs))
	}
	p0, p1, p2 := at(0), at(2), at(4)
	for y := 0; y < h; y += 2 {
		p3 := at(y + 6)
		put8(d, y*ds, (y+1)*ds, total(p0.DotProductPairsSaturated(c01), p1.DotProductPairsSaturated(c23), p2.DotProductPairsSaturated(c45), p3.DotProductPairsSaturated(c67)))
		p0, p1, p2 = p1, p2, p3
	}
	archsimd.ClearAVXUpperBits()
}

// acrossBytes makes the even and the odd samples on their own, as then the
// pairs that the multiplication wants are in place in memory.
func acrossBytes(dst []uint8, ds int, src []uint8, o, stride, w, h int, taps *[8]int16, _ int32) {
	if w <= 8 {
		acrossBytes8(dst, ds, src, o, stride, h, taps)
		return
	}
	c01, c23, c45, c67 := pairOf(taps[0], taps[1]), pairOf(taps[2], taps[3]), pairOf(taps[4], taps[5]), pairOf(taps[6], taps[7])
	top := splat(255)
	n := (max(w, 16) + 15) &^ 15
	if w > 16 {
		n = (w + 31) &^ 31
	}
	s, d := span(src, o-3, stride, n+7, h), span(dst, 0, ds, n, h)
	if w > 16 {
		for y := range h {
			for x := 0; x < w; x += 32 {
				i := y*stride + x
				a := total(load32(s, i).DotProductPairsSaturated(c01), load32(s, i+2).DotProductPairsSaturated(c23),
					load32(s, i+4).DotProductPairsSaturated(c45), load32(s, i+6).DotProductPairsSaturated(c67))
				b := total(load32(s, i+1).DotProductPairsSaturated(c01), load32(s, i+3).DotProductPairsSaturated(c23),
					load32(s, i+5).DotProductPairsSaturated(c45), load32(s, i+7).DotProductPairsSaturated(c67))
				clampTo(a, top).Or(clampTo(b, top).ShiftAllLeft(8)).AsUint8x32().StoreArray((*[32]uint8)(unsafe.Add(d, y*ds+x)))
			}
		}
		archsimd.ClearAVXUpperBits()
		return
	}
	for y := 0; y < h; y += 2 {
		next := min(y+1, h-1)
		i, j := y*stride, next*stride
		a := total(join16(s, i, j).DotProductPairsSaturated(c01), join16(s, i+2, j+2).DotProductPairsSaturated(c23),
			join16(s, i+4, j+4).DotProductPairsSaturated(c45), join16(s, i+6, j+6).DotProductPairsSaturated(c67))
		b := total(join16(s, i+1, j+1).DotProductPairsSaturated(c01), join16(s, i+3, j+3).DotProductPairsSaturated(c23),
			join16(s, i+5, j+5).DotProductPairsSaturated(c45), join16(s, i+7, j+7).DotProductPairsSaturated(c67))
		v := clampTo(a, top).Or(clampTo(b, top).ShiftAllLeft(8)).AsUint8x32()
		v.GetLo().StoreArray((*[16]uint8)(unsafe.Add(d, y*ds)))
		v.GetHi().StoreArray((*[16]uint8)(unsafe.Add(d, next*ds)))
	}
	archsimd.ClearAVXUpperBits()
}

func weave(a, b i16) u8 { return a.Or(b.ShiftAllLeft(8)).AsUint8x32() }

func downBytes(dst []uint8, ds int, src []uint8, o, stride, w, h int, taps *[8]int16, _ int32) {
	if w <= 8 {
		downBytes8(dst, ds, src, o, stride, h, taps)
		return
	}
	c01, c23, c45, c67 := pairOf(taps[0], taps[1]), pairOf(taps[2], taps[3]), pairOf(taps[4], taps[5]), pairOf(taps[6], taps[7])
	top := splat(255)
	n := 16
	if w > 16 {
		n = (w + 31) &^ 31
	}
	rows := (h + 1) &^ 1
	s, d := span(src, o-3*stride, stride, n, rows+7), span(dst, 0, ds, n, rows)
	if w <= 16 {
		row := func(y int) i16 { return load16(s, y*stride) }
		r1, r2, r3, r4, r5, r6 := row(1), row(2), row(3), row(4), row(5), row(6)
		a0, a1, a2 := weave(row(0), r1), weave(r2, r3), weave(r4, r5)
		b0, b1, b2 := weave(r1, r2), weave(r3, r4), weave(r5, r6)
		for y := 0; y < h; y += 2 {
			r7, r8 := row(y+7), row(y+8)
			a3, b3 := weave(r6, r7), weave(r7, r8)
			u := total(a0.DotProductPairsSaturated(c01), a1.DotProductPairsSaturated(c23), a2.DotProductPairsSaturated(c45), a3.DotProductPairsSaturated(c67))
			v := total(b0.DotProductPairsSaturated(c01), b1.DotProductPairsSaturated(c23), b2.DotProductPairsSaturated(c45), b3.DotProductPairsSaturated(c67))
			store2(clampTo(u, top), clampTo(v, top), (*[16]uint8)(unsafe.Add(d, y*ds)), (*[16]uint8)(unsafe.Add(d, (y+1)*ds)))
			a0, a1, a2 = a1, a2, a3
			b0, b1, b2 = b1, b2, b3
			r6 = r8
		}
		archsimd.ClearAVXUpperBits()
		return
	}
	low := splat(255)
	for x := 0; x < w; x += 32 {
		row := func(y int) i16 { return load32(s, y*stride+x).AsInt16x16() }
		even := func(a, b i16) u8 { return a.And(low).Or(b.ShiftAllLeft(8)).AsUint8x32() }
		odd := func(a, b i16) u8 {
			return a.AsUint16x16().ShiftAllRight(8).AsInt16x16().Or(b.AndNot(low)).AsUint8x32()
		}
		line := func(p0, p1, p2, p3, q0, q1, q2, q3 u8, to *[32]uint8) {
			u := total(p0.DotProductPairsSaturated(c01), p1.DotProductPairsSaturated(c23), p2.DotProductPairsSaturated(c45), p3.DotProductPairsSaturated(c67))
			v := total(q0.DotProductPairsSaturated(c01), q1.DotProductPairsSaturated(c23), q2.DotProductPairsSaturated(c45), q3.DotProductPairsSaturated(c67))
			clampTo(u, top).Or(clampTo(v, top).ShiftAllLeft(8)).AsUint8x32().StoreArray(to)
		}
		r1, r2, r3, r4, r5, r6 := row(1), row(2), row(3), row(4), row(5), row(6)
		r0 := row(0)
		a0, a1, a2 := even(r0, r1), even(r2, r3), even(r4, r5)
		b0, b1, b2 := even(r1, r2), even(r3, r4), even(r5, r6)
		c0, c1, c2 := odd(r0, r1), odd(r2, r3), odd(r4, r5)
		d0, d1, d2 := odd(r1, r2), odd(r3, r4), odd(r5, r6)
		for y := 0; y < h; y += 2 {
			r7, r8 := row(y+7), row(y+8)
			a3, c3 := even(r6, r7), odd(r6, r7)
			line(a0, a1, a2, a3, c0, c1, c2, c3, (*[32]uint8)(unsafe.Add(d, y*ds+x)))
			b3, d3 := even(r7, r8), odd(r7, r8)
			line(b0, b1, b2, b3, d0, d1, d2, d3, (*[32]uint8)(unsafe.Add(d, (y+1)*ds+x)))
			a0, a1, a2 = a1, a2, a3
			b0, b1, b2 = b1, b2, b3
			c0, c1, c2 = c1, c2, c3
			d0, d1, d2 = d1, d2, d3
			r6 = r8
		}
	}
	archsimd.ClearAVXUpperBits()
}

// averageBytes only writes the block, as others may already be there to the
// right.
func averageBytes(dst []uint8, ds int, src []uint8, ss, w, h int) {
	x := 0
	for ; x+32 <= w; x += 32 {
		for y := range h {
			p := wideAt(dst, y*ds+x)
			archsimd.LoadUint8x32Array(p).Average(archsimd.LoadUint8x32Array(wideAt(src, y*ss+x))).StoreArray(p)
		}
	}
	if x+16 <= w {
		for y := 0; y < h; y += 2 {
			p, q := bytesAt(dst, y*ds+x), bytesAt(dst, (y+1)*ds+x)
			a := u8{}.SetLo(archsimd.LoadUint8x16Array(p)).SetHi(archsimd.LoadUint8x16Array(q))
			b := u8{}.SetLo(archsimd.LoadUint8x16Array(bytesAt(src, y*ss+x))).SetHi(archsimd.LoadUint8x16Array(bytesAt(src, (y+1)*ss+x)))
			v := a.Average(b)
			v.GetLo().StoreArray(p)
			v.GetHi().StoreArray(q)
		}
		x += 16
	}
	archsimd.ClearAVXUpperBits()
	if x+8 <= w {
		for y := range h {
			d, s := dst[y*ds+x:], src[y*ss+x:]
			a, b := binary.LittleEndian.Uint64(d), binary.LittleEndian.Uint64(s)
			binary.LittleEndian.PutUint64(d, (a|b)-(a^b)>>1&0x7F7F7F7F7F7F7F7F)
		}
		x += 8
	}
	if x+4 <= w {
		for y := range h {
			d, s := dst[y*ds+x:], src[y*ss+x:]
			a, b := binary.LittleEndian.Uint32(d), binary.LittleEndian.Uint32(s)
			binary.LittleEndian.PutUint32(d, (a|b)-(a^b)>>1&0x7F7F7F7F)
		}
	}
}

func wordsAt(p []uint16, o int) *[16]uint16 { return (*[16]uint16)(p[o:]) }

func loadWords(p []uint16, o int) i16 {
	return archsimd.LoadUint16x16Array(wordsAt(p, o)).BitsToInt16()
}

func acrossWords(dst []uint16, ds int, src []uint16, o, stride, w, h int, taps *[8]int16, limit int32) {
	t := [4][16]int16{twice(taps[0], taps[1]), twice(taps[2], taps[3]), twice(taps[4], taps[5]), twice(taps[6], taps[7])}
	c01, c23, c45, c67 := load(&t[0]), load(&t[1]), load(&t[2]), load(&t[3])
	half, top, zero := archsimd.BroadcastInt32x8(64), archsimd.BroadcastInt32x8(limit), i32{}
	o -= 3
	for y := range h {
		for x := 0; x < w; x += 16 {
			p := (*[16 + 7]uint16)(src[o+y*stride+x:])
			sum := func(i int) i32 {
				at := func(i int) i16 { return archsimd.LoadUint16x16Array((*[16]uint16)(p[i:])).BitsToInt16() }
				return at(i).DotProductPairs(c01).Add(at(i + 2).DotProductPairs(c23)).Add(at(i + 4).DotProductPairs(c45)).
					Add(at(i + 6).DotProductPairs(c67)).Add(half).ShiftAllRight(7).Max(zero).Min(top)
			}
			sum(0).Or(sum(1).ShiftAllLeft(16)).AsUint16x16().StoreArray(wordsAt(dst, y*ds+x))
		}
	}
	archsimd.ClearAVXUpperBits()
}

func downWords(dst []uint16, ds int, src []uint16, o, stride, w, h int, taps *[8]int16, limit int32) {
	t := [4][16]int16{twice(taps[0], taps[1]), twice(taps[2], taps[3]), twice(taps[4], taps[5]), twice(taps[6], taps[7])}
	half, top := archsimd.BroadcastInt32x8(64), archsimd.BroadcastUint16x16(uint16(limit))
	o -= 3 * stride
	for x := 0; x < w; x += 16 {
		for y := range h {
			var lo, hi i32
			for i := range &t {
				at := o + (y+2*i)*stride + x
				a, b, c := loadWords(src, at), loadWords(src, at+stride), load(&t[i])
				lo = lo.Add(a.InterleaveLoGrouped(b).DotProductPairs(c))
				hi = hi.Add(a.InterleaveHiGrouped(b).DotProductPairs(c))
			}
			lo.Add(half).ShiftAllRight(7).SaturateToUint16ConcatGrouped(hi.Add(half).ShiftAllRight(7)).Min(top).StoreArray(wordsAt(dst, y*ds+x))
		}
	}
	archsimd.ClearAVXUpperBits()
}

func averageWords(dst []uint16, ds int, src []uint16, ss, w, h int) {
	x := 0
	for ; x+16 <= w; x += 16 {
		for y := range h {
			p := wordsAt(dst, y*ds+x)
			archsimd.LoadUint16x16Array(p).Average(archsimd.LoadUint16x16Array(wordsAt(src, y*ss+x))).StoreArray(p)
		}
	}
	archsimd.ClearAVXUpperBits()
	if x < w {
		averageScalar(dst[x:], ds, src[x:], ss, w-x, h)
	}
}

// Vector versions of the transforms.
var (
	cosinesVector = [4][3]lanes[int16]{{cosine4Vector, cosine4Vector, cosine4Vector}, {cosine8Vector, cosine4of8Vector, cosine4of8Vector},
		{cosine16Vector, cosine8of16Vector, cosine4of16Vector}, {cosine32Vector, cosine16of32Vector, cosine8of32Vector}}
	sinesVector = [4]lanes[int16]{sine4Vector, sine8Vector, sine16Vector, nil}

	firstLanes = [3][16]int16{{-1, -1, -1, -1}, {-1, -1, -1, -1, -1, -1, -1, -1}, {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}}
)

func inverse(dst []uint8, stride int, coeffs *[1024]int16, tx, kind, mask int, s *transformSpace) {
	if !hasAVX2 {
		inverseScalar(dst, stride, coeffs, tx, kind, mask, s)
		return
	}
	if mask|kind == 0 {
		addFlat(dst, stride, coeffs[0], tx)
		return
	}
	n := 4 << tx
	lastX, lastY := mask/lineLen, mask%lineLen
	across, down := cosinesVector[tx][part(lastX, n)], cosinesVector[tx][part(lastY, n)]
	if kind&dctAdst != 0 {
		across = sinesVector[tx]
	}
	if kind&adstDct != 0 {
		down = sinesVector[tx]
	}
	a, b := &s.a, &s.b
	across(a, coeffs, 0)
	switch tx {
	case tx4:
		turn4(b, a)
	case tx8:
		turn8(b, a)
	case tx16:
		turn16(b, a, 0, 0)
	default:
		turn16(b, a, 0, 0)
		turn16(b, a, 16, 0)
		if lastY >= 16 {
			across(a, coeffs, 16)
			turn16(b, a, 0, 16)
			turn16(b, a, 16, 16)
		}
		down(a, b, 16)
	}
	down(a, b, 0)

	// A shift by a variable amount would go through a legacy SSE instruction,
	// which stalls. The upper half of a product does the same.
	shift := finalShift[tx]
	r, scale, top := splat(1<<(shift-1)), splat(1<<(16-shift)), splat(255)
	at := func(i int) i16 { return load((*[16]int16)(a[i:])).AddSaturated(r).MulHigh(scale) }
	if tx == tx32 {
		for y := range 32 {
			p := (*[32]uint8)(dst[y*stride:])
			u := clampTo(widen((*[16]uint8)(p[:])).AddSaturated(at(y*lineLen)), top)
			v := clampTo(widen((*[16]uint8)(p[16:])).AddSaturated(at(y*lineLen+16)), top)
			pack(u, v).StoreArray(p)
		}
	} else {
		only := load(&firstLanes[tx])
		for y := 0; y < n; y += 2 {
			p, q := bytesAt(dst, y*stride), bytesAt(dst, (y+1)*stride)
			u := clampTo(widen(p).AddSaturated(at(y*lineLen).And(only)), top)
			v := clampTo(widen(q).AddSaturated(at((y+1)*lineLen).And(only)), top)
			store2(u, v, p, q)
		}
	}
	archsimd.ClearAVXUpperBits()
}

// addFlat adds the inverse transform of a block that only has a mean.
func addFlat(dst []uint8, stride int, dc int16, tx int) {
	v := round16(round16(int32(dc)*11585) * 11585)
	v = min(v+1<<(finalShift[tx]-1), 32767) >> finalShift[tx]
	up, down := uint8(min(max(v, 0), 255)), uint8(min(max(-v, 0), 255))
	n := 4 << tx
	if tx < tx16 {
		more, less := uint64(up)*0x0101010101010101, uint64(down)*0x0101010101010101
		if tx == tx4 {
			more, less = more&0xFFFFFFFF, less&0xFFFFFFFF
		}
		const high = 0x8080808080808080
		for y := range n {
			p := dst[y*stride:]
			x := binary.LittleEndian.Uint64(p)
			// Add and subtract bytes, which stop at the limits.
			s := (x&^high + more&^high) ^ (x^more)&high
			over := (x&more | (x|more)&^s) & high
			x = s | (over>>7)*255
			d := (x | high - less&^high) ^ (x^^less)&high
			under := (^x&less | (^x|less)&d) & high
			binary.LittleEndian.PutUint64(p, d&^((under>>7)*255))
		}
		return
	}
	more, less := archsimd.BroadcastUint8x32(up), archsimd.BroadcastUint8x32(down)
	if tx == tx32 {
		for y := range n {
			p := wideAt(dst, y*stride)
			archsimd.LoadUint8x32Array(p).AddSaturated(more).SubSaturated(less).StoreArray(p)
		}
	} else {
		for y := 0; y < n; y += 2 {
			p, q := bytesAt(dst, y*stride), bytesAt(dst, (y+1)*stride)
			v := u8{}.SetLo(archsimd.LoadUint8x16Array(p)).SetHi(archsimd.LoadUint8x16Array(q)).AddSaturated(more).SubSaturated(less)
			v.GetLo().StoreArray(p)
			v.GetHi().StoreArray(q)
		}
	}
	archsimd.ClearAVXUpperBits()
}

func line(p *[1024]int16, i int) *[16]int16 { return (*[16]int16)(p[i&1023:]) }

func turn4(out, in *[1024]int16) {
	l0, l1, l2, l3 := load(line(in, 0)), load(line(in, 32)), load(line(in, 64)), load(line(in, 96))
	a, b := l0.InterleaveLoGrouped(l1).AsInt32x8(), l2.InterleaveLoGrouped(l3).AsInt32x8()
	c, d := a.InterleaveLoGrouped(b).AsInt64x4(), a.InterleaveHiGrouped(b).AsInt64x4()
	c.AsInt16x16().StoreArray(line(out, 0))
	c.InterleaveHiGrouped(c).AsInt16x16().StoreArray(line(out, 32))
	d.AsInt16x16().StoreArray(line(out, 64))
	d.InterleaveHiGrouped(d).AsInt16x16().StoreArray(line(out, 96))
}

func turn8(out, in *[1024]int16) {
	at := func(i int) i16 {
		return load(line(in, 32*i)).ConcatPermute128Scalars(0, 2, load(line(in, 32*i+128)))
	}
	r0, r1, r2, r3 := at(0), at(1), at(2), at(3)
	a, b := r0.InterleaveLoGrouped(r1).AsInt32x8(), r0.InterleaveHiGrouped(r1).AsInt32x8()
	c, d := r2.InterleaveLoGrouped(r3).AsInt32x8(), r2.InterleaveHiGrouped(r3).AsInt32x8()
	order := archsimd.LoadUint32x8Array(&middle)
	put := func(i int, v i32) {
		w := v.Permute(order).AsInt16x16()
		w.StoreArray(line(out, 32*i))
		w.ConcatPermute128Scalars(1, 1, w).StoreArray(line(out, 32*i+32))
	}
	put(0, a.InterleaveLoGrouped(c))
	put(2, a.InterleaveHiGrouped(c))
	put(4, b.InterleaveLoGrouped(d))
	put(6, b.InterleaveHiGrouped(d))
}

// turn16 transposes 16 columns of 16 values each: the lines from from on, to
// the lanes from to on.
func turn16(out, in *[1024]int16, from, to int) {
	quad := func(i int) (_, _, _, _ archsimd.Int64x4) {
		i = 32*(from+i) + to
		r0, r1, r2, r3 := load(line(in, i)), load(line(in, i+32)), load(line(in, i+64)), load(line(in, i+96))
		a, b := r0.InterleaveLoGrouped(r1).AsInt32x8(), r0.InterleaveHiGrouped(r1).AsInt32x8()
		c, d := r2.InterleaveLoGrouped(r3).AsInt32x8(), r2.InterleaveHiGrouped(r3).AsInt32x8()
		return a.InterleaveLoGrouped(c).AsInt64x4(), a.InterleaveHiGrouped(c).AsInt64x4(),
			b.InterleaveLoGrouped(d).AsInt64x4(), b.InterleaveHiGrouped(d).AsInt64x4()
	}
	var m [2][8]archsimd.Int64x4 // rows 0 to 7 and 8 to 15 of the columns i and i+8
	for i := range &m {
		a0, a1, a2, a3 := quad(8 * i)
		b0, b1, b2, b3 := quad(8*i + 4)
		t := &m[i]
		t[0], t[1] = a0.InterleaveLoGrouped(b0), a0.InterleaveHiGrouped(b0)
		t[2], t[3] = a1.InterleaveLoGrouped(b1), a1.InterleaveHiGrouped(b1)
		t[4], t[5] = a2.InterleaveLoGrouped(b2), a2.InterleaveHiGrouped(b2)
		t[6], t[7] = a3.InterleaveLoGrouped(b3), a3.InterleaveHiGrouped(b3)
	}
	for i := range 8 {
		a, b := m[0][i], m[1][i]
		at := (to+i)*lineLen + from
		a.ConcatPermute128Scalars(0, 2, b).AsInt16x16().StoreArray(line(out, at))
		a.ConcatPermute128Scalars(1, 3, b).AsInt16x16().StoreArray(line(out, at+8*lineLen))
	}
}
