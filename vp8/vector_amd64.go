//go:build goexperiment.simd && amd64 && !nosimd

package vp8

import (
	"encoding/binary"
	"simd/archsimd"
	"unsafe"
)

var hasAVX2 = archsimd.X86.AVX2()

type (
	i16 = archsimd.Int16x16
)

func bytesAt(p []uint8, o int) *[16]uint8 {
	_ = p[o+15]
	return (*[16]uint8)(unsafe.Pointer(&p[o]))
}

// span checks that h lines of n samples from p[o] on are there, so that what
// follows can do without a check for each line.
func span(p []uint8, o, stride, n, h int) unsafe.Pointer {
	_ = p[o+(h-1)*stride+n-1]
	return unsafe.Pointer(&p[o])
}

func line16(p unsafe.Pointer, o int) *[16]uint8 { return (*[16]uint8)(unsafe.Add(p, o)) }

func line8(p unsafe.Pointer, o int) *[8]uint8 { return (*[8]uint8)(unsafe.Add(p, o)) }

// widen loads 16 bytes as 16-bit lanes.
func widen(p *[16]uint8) i16 {
	return archsimd.LoadUint8x16Array(p).ExtendToUint16().BitsToInt16()
}

var (
	packLo   = laneMask(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1)
	packHi   = laneMask(-1, -1, -1, -1, -1, -1, -1, -1, 0, 2, 4, 6, 8, 10, 12, 14)
	spreadLo = laneMask(0, -1, 1, -1, 2, -1, 3, -1, 4, -1, 5, -1, 6, -1, 7, -1)
	spreadHi = laneMask(8, -1, 9, -1, 10, -1, 11, -1, 12, -1, 13, -1, 14, -1, 15, -1)
	pairs    = laneMask(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15)
	middle   = [8]uint32{0, 1, 4, 5, 2, 3, 6, 7}
)

// laneMask repeats a byte shuffle for both halves of a register.
func laneMask(m ...int8) (t [32]int8) {
	copy(t[:], m)
	copy(t[16:], m)
	return t
}

func mask(p *[32]int8) archsimd.Int8x32 { return archsimd.LoadInt8x32Array(p) }

// store2 stores the low bytes of a and b.
func store2(a, b i16, p, q *[16]uint8) {
	v := a.ToBits().ReshapeToUint8s().PermuteOrZeroGrouped(mask(&packLo)).Or(b.ToBits().ReshapeToUint8s().PermuteOrZeroGrouped(mask(&packHi)))
	v = v.ReshapeToUint32s().Permute(archsimd.LoadUint32x8Array(&middle)).ReshapeToUint8s()
	v.GetLo().StoreArray(p)
	v.GetHi().StoreArray(q)
}

func clampU8(v i16) i16 {
	return v.Max(archsimd.Int16x16{}).Min(archsimd.BroadcastInt16x16(255))
}

func trueMotion(b *workspace, n int) {
	if !hasAVX2 {
		trueMotionScalar(b, n)
		return
	}
	top := widen(bytesAt(b[:], 1)).Sub(archsimd.BroadcastInt16x16(int16(b[0])))
	for j := 0; j < n; j += 2 {
		o := origin + j*bps
		r0 := clampU8(top.Add(archsimd.BroadcastInt16x16(int16(b[o-1]))))
		r1 := clampU8(top.Add(archsimd.BroadcastInt16x16(int16(b[o+bps-1]))))
		store2(r0, r1, bytesAt(b[:], o), bytesAt(b[:], o+bps))
	}
	archsimd.ClearAVXUpperBits()
}

// transpose4 transposes the 4x4 matrix in each quarter of its arguments.
func transpose4(a, b, c, d i16) (i16, i16, i16, i16) {
	t0, t1 := a.InterleaveLoGrouped(b).AsInt32x8(), a.InterleaveHiGrouped(b).AsInt32x8()
	t2, t3 := c.InterleaveLoGrouped(d).AsInt32x8(), c.InterleaveHiGrouped(d).AsInt32x8()
	u0, u1 := t0.InterleaveLoGrouped(t2).AsInt64x4(), t0.InterleaveHiGrouped(t2).AsInt64x4()
	u2, u3 := t1.InterleaveLoGrouped(t3).AsInt64x4(), t1.InterleaveHiGrouped(t3).AsInt64x4()
	return u0.InterleaveLoGrouped(u2).AsInt16x16(), u0.InterleaveHiGrouped(u2).AsInt16x16(),
		u1.InterleaveLoGrouped(u3).AsInt16x16(), u1.InterleaveHiGrouped(u3).AsInt16x16()
}

func dctPass(c0, c1, c2, c3 i16) (i16, i16, i16, i16) {
	kc, ks := archsimd.BroadcastInt16x16(85627-65536), archsimd.BroadcastInt16x16(35468-65536)
	a, d := c0.Add(c2), c0.Sub(c2)
	sin1, cos3 := c1.MulHigh(ks).Add(c1), c3.MulHigh(kc).Add(c3)
	cos1, sin3 := c1.MulHigh(kc).Add(c1), c3.MulHigh(ks).Add(c3)
	e, f := sin1.Sub(cos3), cos1.Add(sin3)
	return a.Add(f), d.Add(e), d.Sub(e), a.Sub(f)
}

func inverseStrip(b []uint8, o, stride int, c *[stripLen]int16) {
	if !hasAVX2 {
		inverseStripScalar(b, o, stride, c)
		return
	}
	row := func(i int) i16 { return archsimd.LoadInt16x16Array((*[16]int16)(c[16*i:])) }
	r0, r1, r2, r3 := dctPass(row(0), row(1), row(2), row(3))
	r0, r1, r2, r3 = transpose4(r0, r1, r2, r3)
	r0, r1, r2, r3 = dctPass(r0.Add(archsimd.BroadcastInt16x16(4)), r1, r2, r3)
	r0, r1, r2, r3 = transpose4(r0, r1, r2, r3)
	p := span(b, o, stride, 16, 4)
	p0, p1, p2, p3 := line16(p, 0), line16(p, stride), line16(p, 2*stride), line16(p, 3*stride)
	r0 = clampU8(r0.ShiftAllRight(3).Add(widen(p0)))
	r1 = clampU8(r1.ShiftAllRight(3).Add(widen(p1)))
	r2 = clampU8(r2.ShiftAllRight(3).Add(widen(p2)))
	r3 = clampU8(r3.ShiftAllRight(3).Add(widen(p3)))
	store2(r0, r1, p0, p1)
	store2(r2, r3, p2, p3)
	archsimd.ClearAVXUpperBits()
}

// edge holds 16 pixels on each of the eight lines around an edge.
type edge struct{ p3, p2, p1, p0, q0, q1, q2, q3 i16 }

func diff(a, b i16) i16 { return a.Sub(b).Abs() }

func clampTo(v i16, lo, hi int16) i16 {
	return v.Max(archsimd.BroadcastInt16x16(lo)).Min(archsimd.BroadcastInt16x16(hi))
}

// apply filters the edge. It reports false when no pixel changes.
func (e *edge) apply(f filterParam, strong bool) bool {
	limit := int16(f.limit)
	if strong {
		limit += 4
	}
	p3, p2, p1, p0 := e.p3, e.p2, e.p1, e.p0
	q0, q1, q2, q3 := e.q0, e.q1, e.q2, e.q3
	dp, dq := diff(p1, p0), diff(q1, q0)
	near := dp.Max(dq)
	flat := near.Max(diff(p3, p2)).Max(diff(p2, p1)).Max(diff(q3, q2)).Max(diff(q2, q1))
	step := diff(p0, q0).ShiftAllLeft(2).Add(diff(p1, q1))
	// All-ones where the pixel must be left alone.
	off := flat.Greater(archsimd.BroadcastInt16x16(int16(f.ilimit))).ToInt16x16().
		Or(step.Greater(archsimd.BroadcastInt16x16(2*limit + 1)).ToInt16x16())
	if off.Not().IsZero() {
		return false
	}
	hev := near.Greater(archsimd.BroadcastInt16x16(int16(f.hev))).ToInt16x16()
	d := q0.Sub(p0)
	d = d.Add(d).Add(d)
	outer := clampTo(p1.Sub(q1), -128, 127)
	if strong {
		// Where the variance is high only p0 and q0 move.
		a := d.Add(outer)
		h := off.Not().And(hev)
		a1 := clampTo(a.Add(archsimd.BroadcastInt16x16(4)).ShiftAllRight(3), -16, 15).And(h)
		a2 := clampTo(a.Add(archsimd.BroadcastInt16x16(3)).ShiftAllRight(3), -16, 15).And(h)
		w := clampTo(a, -128, 127).AndNot(off.Or(hev))
		nine := w.ShiftAllLeft(3).Add(w)
		r := archsimd.BroadcastInt16x16(63)
		w3 := nine.Add(r).ShiftAllRight(7)
		w2 := nine.Add(nine).Add(r).ShiftAllRight(7)
		w1 := nine.Add(nine).Add(nine).Add(r).ShiftAllRight(7)
		e.p2, e.q2 = clampU8(p2.Add(w3)), clampU8(q2.Sub(w3))
		e.p1, e.q1 = clampU8(p1.Add(w2)), clampU8(q1.Sub(w2))
		e.p0, e.q0 = clampU8(p0.Add(w1).Add(a2)), clampU8(q0.Sub(w1).Sub(a1))
		return true
	}
	a := d.Add(outer.And(hev))
	a1 := clampTo(a.Add(archsimd.BroadcastInt16x16(4)).ShiftAllRight(3), -16, 15).AndNot(off)
	a2 := clampTo(a.Add(archsimd.BroadcastInt16x16(3)).ShiftAllRight(3), -16, 15).AndNot(off)
	a3 := a1.Add(archsimd.BroadcastInt16x16(1)).ShiftAllRight(1).AndNot(hev)
	e.p1, e.q1 = clampU8(p1.Add(a3)), clampU8(q1.Sub(a3))
	e.p0, e.q0 = clampU8(p0.Add(a2)), clampU8(q0.Sub(a1))
	return true
}

func filterH(a, b []uint8, stride int, f filterParam, strong bool) {
	if !hasAVX2 {
		filterHScalar(a, b, stride, f, strong)
		return
	}
	var e edge
	joined := unsafe.Pointer(&a[8]) == unsafe.Pointer(&b[0])
	if joined {
		p := span(a, 0, stride, 16, 8)
		e.p3, e.p2, e.p1, e.p0 = widen(line16(p, 0)), widen(line16(p, stride)), widen(line16(p, 2*stride)), widen(line16(p, 3*stride))
		e.q0, e.q1, e.q2, e.q3 = widen(line16(p, 4*stride)), widen(line16(p, 5*stride)), widen(line16(p, 6*stride)), widen(line16(p, 7*stride))
		if e.apply(f, strong) {
			store2(e.p1, e.p0, line16(p, 2*stride), line16(p, 3*stride))
			store2(e.q0, e.q1, line16(p, 4*stride), line16(p, 5*stride))
			if strong {
				store2(e.p2, e.q2, line16(p, stride), line16(p, 6*stride))
			}
		}
		archsimd.ClearAVXUpperBits()
		return
	}
	var t [8][16]uint8
	p, q := span(a, 0, stride, 8, 8), span(b, 0, stride, 8, 8)
	for i := range t {
		*(*[8]uint8)(t[i][:]) = *line8(p, i*stride)
		*(*[8]uint8)(t[i][8:]) = *line8(q, i*stride)
	}
	e.p3, e.p2, e.p1, e.p0 = widen(&t[0]), widen(&t[1]), widen(&t[2]), widen(&t[3])
	e.q0, e.q1, e.q2, e.q3 = widen(&t[4]), widen(&t[5]), widen(&t[6]), widen(&t[7])
	changed := e.apply(f, strong)
	if changed {
		store2(e.p2, e.p1, &t[1], &t[2])
		store2(e.p0, e.q0, &t[3], &t[4])
		store2(e.q1, e.q2, &t[5], &t[6])
	}
	archsimd.ClearAVXUpperBits()
	if changed {
		for i := 1; i < 7; i++ {
			*line8(p, i*stride) = *(*[8]uint8)(t[i][:])
			*line8(q, i*stride) = *(*[8]uint8)(t[i][8:])
		}
	}
}

func filterV(a, b []uint8, stride int, f filterParam, strong bool) {
	if !hasAVX2 {
		filterVScalar(a, b, stride, f, strong)
		return
	}
	// Gather the rows so that rows 0 to 7 of a and of b end up in the two
	// halves of each register.
	var rows [16]uint64
	p, q := span(a, 0, stride, 8, 8), span(b, 0, stride, 8, 8)
	for i := range 4 {
		rows[4*i] = binary.LittleEndian.Uint64(line8(p, 2*i*stride)[:])
		rows[4*i+1] = binary.LittleEndian.Uint64(line8(p, (2*i+1)*stride)[:])
		rows[4*i+2] = binary.LittleEndian.Uint64(line8(q, 2*i*stride)[:])
		rows[4*i+3] = binary.LittleEndian.Uint64(line8(q, (2*i+1)*stride)[:])
	}
	// Merge rows pairwise until each 64-bit group is a column.
	load := func(i int) archsimd.Uint16x16 {
		return archsimd.LoadUint64x4Array((*[4]uint64)(rows[4*i:])).ReshapeToUint8s().PermuteOrZeroGrouped(mask(&pairs)).ReshapeToUint16s()
	}
	r0, r1, r2, r3 := load(0), load(1), load(2), load(3)
	s0, s1 := r0.InterleaveLoGrouped(r1).ReshapeToUint32s(), r0.InterleaveHiGrouped(r1).ReshapeToUint32s()
	s2, s3 := r2.InterleaveLoGrouped(r3).ReshapeToUint32s(), r2.InterleaveHiGrouped(r3).ReshapeToUint32s()
	c01, c23 := s0.InterleaveLoGrouped(s2).ReshapeToUint8s(), s0.InterleaveHiGrouped(s2).ReshapeToUint8s()
	c45, c67 := s1.InterleaveLoGrouped(s3).ReshapeToUint8s(), s1.InterleaveHiGrouped(s3).ReshapeToUint8s()
	lo, hi := mask(&spreadLo), mask(&spreadHi)
	var e edge
	e.p3, e.p2 = c01.PermuteOrZeroGrouped(lo).AsInt16x16(), c01.PermuteOrZeroGrouped(hi).AsInt16x16()
	e.p1, e.p0 = c23.PermuteOrZeroGrouped(lo).AsInt16x16(), c23.PermuteOrZeroGrouped(hi).AsInt16x16()
	e.q0, e.q1 = c45.PermuteOrZeroGrouped(lo).AsInt16x16(), c45.PermuteOrZeroGrouped(hi).AsInt16x16()
	e.q2, e.q3 = c67.PermuteOrZeroGrouped(lo).AsInt16x16(), c67.PermuteOrZeroGrouped(hi).AsInt16x16()
	if !e.apply(f, strong) {
		archsimd.ClearAVXUpperBits()
		return
	}
	// Bytes of two columns interleaved: the high one moves to the odd bytes.
	join := func(x, y i16) archsimd.Uint16x16 { return x.Or(y.ShiftAllLeft(8)).ToBits() }
	if !strong {
		// Only the four columns next to the edge have changed.
		k, l := join(e.p1, e.p0), join(e.q0, e.q1)
		var t [16]uint32
		k.InterleaveLoGrouped(l).ReshapeToUint32s().StoreArray((*[8]uint32)(t[:]))
		k.InterleaveHiGrouped(l).ReshapeToUint32s().StoreArray((*[8]uint32)(t[8:]))
		archsimd.ClearAVXUpperBits()
		for y := range 4 {
			o := y*stride + 2
			binary.LittleEndian.PutUint32(line8(p, o)[:4], t[y])
			binary.LittleEndian.PutUint32(line8(p, o+4*stride)[:4], t[8+y])
			binary.LittleEndian.PutUint32(line8(q, o)[:4], t[4+y])
			binary.LittleEndian.PutUint32(line8(q, o+4*stride)[:4], t[12+y])
		}
		return
	}
	k0, k1, k2, k3 := join(e.p3, e.p2), join(e.p1, e.p0), join(e.q0, e.q1), join(e.q2, e.q3)
	m0, m1 := k0.InterleaveLoGrouped(k1).ReshapeToUint32s(), k0.InterleaveHiGrouped(k1).ReshapeToUint32s()
	m2, m3 := k2.InterleaveLoGrouped(k3).ReshapeToUint32s(), k2.InterleaveHiGrouped(k3).ReshapeToUint32s()
	m0.InterleaveLoGrouped(m2).ReshapeToUint64s().StoreArray((*[4]uint64)(rows[0:]))
	m0.InterleaveHiGrouped(m2).ReshapeToUint64s().StoreArray((*[4]uint64)(rows[4:]))
	m1.InterleaveLoGrouped(m3).ReshapeToUint64s().StoreArray((*[4]uint64)(rows[8:]))
	m1.InterleaveHiGrouped(m3).ReshapeToUint64s().StoreArray((*[4]uint64)(rows[12:]))
	archsimd.ClearAVXUpperBits()
	for i := range 4 {
		binary.LittleEndian.PutUint64(line8(p, 2*i*stride)[:], rows[4*i])
		binary.LittleEndian.PutUint64(line8(p, (2*i+1)*stride)[:], rows[4*i+1])
		binary.LittleEndian.PutUint64(line8(q, 2*i*stride)[:], rows[4*i+2])
		binary.LittleEndian.PutUint64(line8(q, (2*i+1)*stride)[:], rows[4*i+3])
	}
}

// innerV filters the three vertical edges inside a macroblock of luma.
func innerV(p []uint8, o, stride int, f filterParam) {
	if !hasAVX2 {
		innerVScalar(p, o, stride, f)
		return
	}
	s := span(p, o, stride, 16, 16)
	// Rows i and i+8 share a register. After three rounds of merging, each has
	// two columns.
	load := func(i int) archsimd.Uint64x4 {
		return archsimd.Uint8x32{}.SetLo(archsimd.LoadUint8x16Array(line16(s, i*stride))).SetHi(archsimd.LoadUint8x16Array(line16(s, (i+8)*stride))).ReshapeToUint64s()
	}
	alternate := mask(&pairs)
	mix := func(v archsimd.Uint64x4) archsimd.Uint16x16 {
		return v.ReshapeToUint8s().PermuteOrZeroGrouped(alternate).ReshapeToUint16s()
	}
	r0, r1, r2, r3, r4, r5, r6, r7 := load(0), load(1), load(2), load(3), load(4), load(5), load(6), load(7)
	a0, a1 := mix(r0.InterleaveLoGrouped(r1)), mix(r0.InterleaveHiGrouped(r1))
	a2, a3 := mix(r2.InterleaveLoGrouped(r3)), mix(r2.InterleaveHiGrouped(r3))
	a4, a5 := mix(r4.InterleaveLoGrouped(r5)), mix(r4.InterleaveHiGrouped(r5))
	a6, a7 := mix(r6.InterleaveLoGrouped(r7)), mix(r6.InterleaveHiGrouped(r7))
	b0, b1 := a0.InterleaveLoGrouped(a2).ReshapeToUint32s(), a0.InterleaveHiGrouped(a2).ReshapeToUint32s()
	b2, b3 := a1.InterleaveLoGrouped(a3).ReshapeToUint32s(), a1.InterleaveHiGrouped(a3).ReshapeToUint32s()
	b4, b5 := a4.InterleaveLoGrouped(a6).ReshapeToUint32s(), a4.InterleaveHiGrouped(a6).ReshapeToUint32s()
	b6, b7 := a5.InterleaveLoGrouped(a7).ReshapeToUint32s(), a5.InterleaveHiGrouped(a7).ReshapeToUint32s()
	lo, hi := mask(&spreadLo), mask(&spreadHi)
	left := func(v archsimd.Uint32x8) i16 {
		return v.ReshapeToUint8s().PermuteOrZeroGrouped(lo).ReshapeToUint16s().BitsToInt16()
	}
	right := func(v archsimd.Uint32x8) i16 {
		return v.ReshapeToUint8s().PermuteOrZeroGrouped(hi).ReshapeToUint16s().BitsToInt16()
	}
	c0, c1, c2, c3 := b0.InterleaveLoGrouped(b4), b0.InterleaveHiGrouped(b4), b1.InterleaveLoGrouped(b5), b1.InterleaveHiGrouped(b5)
	c4, c5, c6, c7 := b2.InterleaveLoGrouped(b6), b2.InterleaveHiGrouped(b6), b3.InterleaveLoGrouped(b7), b3.InterleaveHiGrouped(b7)
	var e edge
	e.p3 = left(c0)
	e.p2 = right(c0)
	e.p1 = left(c1)
	e.p0 = right(c1)
	e.q0 = left(c2)
	e.q1 = right(c2)
	e.q2 = left(c3)
	e.q3 = right(c3)
	changed := e.apply(f, false)
	x2, x3, x4, x5 := e.p1, e.p0, e.q0, e.q1
	e.p3 = x4
	e.p2 = x5
	e.p1 = e.q2
	e.p0 = e.q3
	e.q0 = left(c4)
	e.q1 = right(c4)
	e.q2 = left(c5)
	e.q3 = right(c5)
	changed = e.apply(f, false) || changed
	x6, x7, x8, x9 := e.p1, e.p0, e.q0, e.q1
	e.p3 = x8
	e.p2 = x9
	e.p1 = e.q2
	e.p0 = e.q3
	e.q0 = left(c6)
	e.q1 = right(c6)
	e.q2 = left(c7)
	e.q3 = right(c7)
	if changed = e.apply(f, false) || changed; !changed {
		archsimd.ClearAVXUpperBits()
		return
	}
	join := func(x, y i16) archsimd.Uint16x16 { return x.Or(y.ShiftAllLeft(8)).ToBits() }
	k0, k1, k2, k3 := mix(c0.ReshapeToUint64s()), join(x2, x3), join(x4, x5), join(x6, x7)
	k4, k5, k6, k7 := join(x8, x9), join(e.p1, e.p0), join(e.q0, e.q1), mix(c7.ReshapeToUint64s())
	// The first and the last register have not changed. All of them have eight
	// rows of two columns in each half.
	m0, m1 := k0.InterleaveLoGrouped(k1).ReshapeToUint32s(), k0.InterleaveHiGrouped(k1).ReshapeToUint32s()
	m2, m3 := k2.InterleaveLoGrouped(k3).ReshapeToUint32s(), k2.InterleaveHiGrouped(k3).ReshapeToUint32s()
	m4, m5 := k4.InterleaveLoGrouped(k5).ReshapeToUint32s(), k4.InterleaveHiGrouped(k5).ReshapeToUint32s()
	m6, m7 := k6.InterleaveLoGrouped(k7).ReshapeToUint32s(), k6.InterleaveHiGrouped(k7).ReshapeToUint32s()
	n0, n1 := m0.InterleaveLoGrouped(m2).ReshapeToUint64s(), m0.InterleaveHiGrouped(m2).ReshapeToUint64s()
	n2, n3 := m1.InterleaveLoGrouped(m3).ReshapeToUint64s(), m1.InterleaveHiGrouped(m3).ReshapeToUint64s()
	n4, n5 := m4.InterleaveLoGrouped(m6).ReshapeToUint64s(), m4.InterleaveHiGrouped(m6).ReshapeToUint64s()
	n6, n7 := m5.InterleaveLoGrouped(m7).ReshapeToUint64s(), m5.InterleaveHiGrouped(m7).ReshapeToUint64s()
	// Storing the lower halves directly would compile to legacy SSE moves,
	// which stall while the upper halves are in use.
	var rows [8][4]uint64
	n0.InterleaveLoGrouped(n4).StoreArray(&rows[0])
	n0.InterleaveHiGrouped(n4).StoreArray(&rows[1])
	n1.InterleaveLoGrouped(n5).StoreArray(&rows[2])
	n1.InterleaveHiGrouped(n5).StoreArray(&rows[3])
	n2.InterleaveLoGrouped(n6).StoreArray(&rows[4])
	n2.InterleaveHiGrouped(n6).StoreArray(&rows[5])
	n3.InterleaveLoGrouped(n7).StoreArray(&rows[6])
	n3.InterleaveHiGrouped(n7).StoreArray(&rows[7])
	archsimd.ClearAVXUpperBits()
	for i := range &rows {
		r := &rows[i]
		x, y := line16(s, i*stride), line16(s, (i+8)*stride)
		binary.LittleEndian.PutUint64(x[:], r[0])
		binary.LittleEndian.PutUint64(x[8:], r[1])
		binary.LittleEndian.PutUint64(y[:], r[2])
		binary.LittleEndian.PutUint64(y[8:], r[3])
	}
}

// Places of the bytes for pairs of taps, two apart. Neighboring ones could
// overflow together.
var (
	pairOuter = laneMask(0, 5, 1, 6, 2, 7, 3, 8, 4, 9, 5, 10, 6, 11, 7, 12)
	pairLeft  = laneMask(1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 8, 7, 9, 8, 10)
	pairRight = laneMask(2, 4, 3, 5, 4, 6, 5, 7, 6, 8, 7, 9, 8, 10, 9, 11)
	halves    = [8]uint32{0, 1, 2, 3, 2, 3, 4, 5}
)

func pairOf(a, b int16) archsimd.Int8x32 {
	return archsimd.BroadcastInt16x16(a&0xFF | b<<8).ToBits().ReshapeToUint8s().BitsToInt8()
}

// weave puts the bytes of two lines side by side.
func weave(a, b i16) archsimd.Uint8x32 {
	return a.Or(b.ShiftAllLeft(8)).ToBits().ReshapeToUint8s()
}

// filterAcross runs an interpolation filter over h rows of 16 samples. It may
// write one more row if h is odd.
func filterAcross(dst []uint8, ds int, src []uint8, o, stride, h int, t *taps) {
	if !hasAVX2 {
		filterAcrossScalar(dst, ds, src, o, stride, h, t)
		return
	}
	round := archsimd.BroadcastInt16x16(64)
	order := archsimd.LoadUint32x8Array(&halves)
	left, right, outer := mask(&pairLeft), mask(&pairRight), mask(&pairOuter)
	c0, c1, c2 := pairOf(t[0], t[5]), pairOf(t[1], t[3]), pairOf(t[2], t[4])
	n := (h + 1) &^ 1
	p, out := span(src, o-2, stride, 32, n), span(dst, 0, ds, 16, n)
	o = 0
	if t[0] == 0 && t[5] == 0 {
		row := func(o int) i16 {
			v := archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Add(p, o))).ReshapeToUint32s().Permute(order).ReshapeToUint8s()
			a := v.PermuteOrZeroGrouped(left).DotProductPairsSaturated(c1)
			b := v.PermuteOrZeroGrouped(right).DotProductPairsSaturated(c2)
			return clampU8(a.AddSaturated(b).AddSaturated(round).ShiftAllRight(7))
		}
		for y := 0; y < h; y += 2 {
			store2(row(o), row(o+stride), line16(out, y*ds), line16(out, (y+1)*ds))
			o += 2 * stride
		}
	} else {
		row := func(o int) i16 {
			v := archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Add(p, o))).ReshapeToUint32s().Permute(order).ReshapeToUint8s()
			a := v.PermuteOrZeroGrouped(left).DotProductPairsSaturated(c1)
			b := v.PermuteOrZeroGrouped(right).DotProductPairsSaturated(c2)
			c := v.PermuteOrZeroGrouped(outer).DotProductPairsSaturated(c0)
			return clampU8(a.AddSaturated(b).AddSaturated(c).AddSaturated(round).ShiftAllRight(7))
		}
		for y := 0; y < h; y += 2 {
			store2(row(o), row(o+stride), line16(out, y*ds), line16(out, (y+1)*ds))
			o += 2 * stride
		}
	}
	archsimd.ClearAVXUpperBits()
}

// filterDown is filterAcross for a filter from top to bottom. The number of
// rows is even.
func filterDown(dst []uint8, ds int, src []uint8, o, stride, h int, t *taps) {
	if !hasAVX2 {
		filterDownScalar(dst, ds, src, o, stride, h, t)
		return
	}
	round := archsimd.BroadcastInt16x16(64)
	c0, c1, c2 := pairOf(t[0], t[5]), pairOf(t[1], t[3]), pairOf(t[2], t[4])
	p, out := span(src, o-2*stride, stride, 16, h+5), span(dst, 0, ds, 16, h)
	o = 2 * stride
	line := func(k int) i16 { return widen(line16(p, o+k*stride)) }
	if t[0] == 0 && t[5] == 0 {
		r0, r1, r2 := line(-1), line(0), line(1)
		o += 2 * stride
		for y := 0; y < h; y += 2 {
			r3, r4 := line(0), line(1)
			o += 2 * stride
			p02, p13, p24 := weave(r0, r2), weave(r1, r3), weave(r2, r4)
			a := p02.DotProductPairsSaturated(c1).AddSaturated(p13.DotProductPairsSaturated(c2))
			b := p13.DotProductPairsSaturated(c1).AddSaturated(p24.DotProductPairsSaturated(c2))
			store2(clampU8(a.AddSaturated(round).ShiftAllRight(7)), clampU8(b.AddSaturated(round).ShiftAllRight(7)),
				line16(out, y*ds), line16(out, (y+1)*ds))
			r0, r1, r2 = r2, r3, r4
		}
	} else {
		r0, r1, r2, r3, r4 := line(-2), line(-1), line(0), line(1), line(2)
		p13, p24 := weave(r1, r3), weave(r2, r4)
		o += 3 * stride
		for y := 0; y < h; y += 2 {
			r5, r6 := line(0), line(1)
			o += 2 * stride
			p35, p46 := weave(r3, r5), weave(r4, r6)
			a := p13.DotProductPairsSaturated(c1).AddSaturated(p24.DotProductPairsSaturated(c2)).
				AddSaturated(weave(r0, r5).DotProductPairsSaturated(c0))
			b := p24.DotProductPairsSaturated(c1).AddSaturated(p35.DotProductPairsSaturated(c2)).
				AddSaturated(weave(r1, r6).DotProductPairsSaturated(c0))
			store2(clampU8(a.AddSaturated(round).ShiftAllRight(7)), clampU8(b.AddSaturated(round).ShiftAllRight(7)),
				line16(out, y*ds), line16(out, (y+1)*ds))
			r0, r1, r2, r3, r4 = r2, r3, r4, r5, r6
			p13, p24 = p35, p46
		}
	}
	archsimd.ClearAVXUpperBits()
}

// two returns 16 bytes from o and 16 from o+ss on.
func two(p unsafe.Pointer, o, ss int) archsimd.Uint8x32 {
	return archsimd.Uint8x32{}.SetLo(archsimd.LoadUint8x16Array(line16(p, o))).SetHi(archsimd.LoadUint8x16Array(line16(p, o+ss)))
}

// put2 stores the first w numbers of each half as bytes.
func put2(p unsafe.Pointer, o, ds, w int, v i16) {
	var t [4]uint64
	clampU8(v).ToBits().ReshapeToUint8s().PermuteOrZeroGrouped(mask(&packLo)).ReshapeToUint64s().StoreArray(&t)
	if w == 8 {
		*(*uint64)(unsafe.Add(p, o)), *(*uint64)(unsafe.Add(p, o+ds)) = t[0], t[2]
	} else {
		*(*uint32)(unsafe.Add(p, o)), *(*uint32)(unsafe.Add(p, o+ds)) = uint32(t[0]), uint32(t[2])
	}
}

// narrowAcross and narrowDown filter blocks of eight or four columns. They
// have a line in each half of a register. The first may write one more row if
// h is odd.
func narrowAcross(dst []uint8, ds int, src []uint8, o, stride, w, h int, t *taps) {
	round := archsimd.BroadcastInt16x16(64)
	left, right, outer := mask(&pairLeft), mask(&pairRight), mask(&pairOuter)
	c0, c1, c2 := pairOf(t[0], t[5]), pairOf(t[1], t[3]), pairOf(t[2], t[4])
	n := (h + 1) &^ 1
	p, out := span(src, o-2, stride, 16, n), span(dst, 0, ds, w, n)
	long := t[0] != 0 || t[5] != 0
	for y := 0; y < h; y += 2 {
		v := two(p, y*stride, stride)
		s := v.PermuteOrZeroGrouped(left).DotProductPairsSaturated(c1).AddSaturated(v.PermuteOrZeroGrouped(right).DotProductPairsSaturated(c2))
		if long {
			s = s.AddSaturated(v.PermuteOrZeroGrouped(outer).DotProductPairsSaturated(c0))
		}
		put2(out, y*ds, ds, w, s.AddSaturated(round).ShiftAllRight(7))
	}
	archsimd.ClearAVXUpperBits()
}

func narrowDown(dst []uint8, ds int, src []uint8, o, stride, w, h int, t *taps) {
	round := archsimd.BroadcastInt16x16(64)
	c0, c1, c2 := pairOf(t[0], t[5]), pairOf(t[1], t[3]), pairOf(t[2], t[4])
	p, out := span(src, o-2*stride, stride, 16, h+5), span(dst, 0, ds, w, h)
	alternate := mask(&pairs)
	side := func(a, b archsimd.Uint8x32) archsimd.Uint8x32 {
		return a.ReshapeToUint64s().InterleaveLoGrouped(b.ReshapeToUint64s()).ReshapeToUint8s().PermuteOrZeroGrouped(alternate)
	}
	long := t[0] != 0 || t[5] != 0
	// Each has two lines, the second of which is the first of the next.
	r0, r1, r2, r3 := two(p, 0, stride), two(p, stride, stride), two(p, 2*stride, stride), two(p, 3*stride, stride)
	for y := 0; y < h; y += 2 {
		r4 := two(p, (y+4)*stride, stride)
		s := side(r1, r3).DotProductPairsSaturated(c1).AddSaturated(side(r2, r4).DotProductPairsSaturated(c2))
		r5 := two(p, (y+5)*stride, stride)
		if long {
			s = s.AddSaturated(side(r0, r5).DotProductPairsSaturated(c0))
		}
		put2(out, y*ds, ds, w, s.AddSaturated(round).ShiftAllRight(7))
		r0, r1, r2, r3 = r2, r3, r4, r5
	}
	archsimd.ClearAVXUpperBits()
}

// copyBlock copies h rows of 16, 8, or 4 samples.
func copyBlock(dst []uint8, ds int, src []uint8, ss, w, h int) {
	p, q := span(src, 0, ss, w, h), span(dst, 0, ds, w, h)
	switch w {
	case 16:
		for y := range h {
			*line16(q, y*ds) = *line16(p, y*ss)
		}
	case 8:
		for y := range h {
			*line8(q, y*ds) = *line8(p, y*ss)
		}
	default:
		for y := range h {
			*(*[4]uint8)(unsafe.Add(q, y*ds)) = *(*[4]uint8)(unsafe.Add(p, y*ss))
		}
	}
}

// rotate returns (a*p + b*q + round) >> shift.
func rotate(a, b i16, p, q int16, round int32, shift uint64) i16 {
	c := archsimd.BroadcastInt32x8(int32(q)<<16 | int32(uint16(p))).AsInt16x16()
	r := archsimd.BroadcastInt32x8(round)
	lo := a.InterleaveLoGrouped(b).DotProductPairs(c).Add(r).ShiftAllRight(shift)
	hi := a.InterleaveHiGrouped(b).DotProductPairs(c).Add(r).ShiftAllRight(shift)
	return lo.SaturateToInt16ConcatGrouped(hi)
}

// forwardStrip transforms the difference between four blocks in a row and
// their prediction.
func forwardStrip(src []uint8, ss int, pred []uint8, ps int, out *[stripLen]int16) {
	if !hasAVX2 {
		forwardStripScalar(src, ss, pred, ps, out)
		return
	}
	row := func(i int) i16 { return widen(bytesAt(src, i*ss)).Sub(widen(bytesAt(pred, i*ps))) }
	c0, c1, c2, c3 := transpose4(row(0), row(1), row(2), row(3))
	a0, a1, a2, a3 := c0.Add(c3), c1.Add(c2), c1.Sub(c2), c0.Sub(c3)
	r0, r1, r2, r3 := transpose4(a0.Add(a1).ShiftAllLeft(3), rotate(a2, a3, 2217, 5352, 1812, 9),
		a0.Sub(a1).ShiftAllLeft(3), rotate(a2, a3, -5352, 2217, 937, 9))
	a0, a1, a2, a3 = r0.Add(r3), r1.Add(r2), r1.Sub(r2), r0.Sub(r3)
	seven := archsimd.BroadcastInt16x16(7)
	put := func(i int, v i16) { v.StoreArray((*[16]int16)(out[16*i:])) }
	put(0, a0.Add(a1).Add(seven).ShiftAllRight(4))
	one := archsimd.BroadcastInt16x16(1).Add(a3.Equal(i16{}).ToInt16x16())
	put(1, rotate(a2, a3, 2217, 5352, 12000, 16).Add(one))
	put(2, a0.Sub(a1).Add(seven).ShiftAllRight(4))
	put(3, rotate(a2, a3, -5352, 2217, 51000, 16))
	archsimd.ClearAVXUpperBits()
}

// turnBlocks makes registers with one row each of four blocks from registers
// with one block each, or the other way around.
func turnBlocks(a, b, c, d i16) (i16, i16, i16, i16) {
	p, q := a.AsInt64x4().InterleaveLoGrouped(b.AsInt64x4()), a.AsInt64x4().InterleaveHiGrouped(b.AsInt64x4())
	r, s := c.AsInt64x4().InterleaveLoGrouped(d.AsInt64x4()), c.AsInt64x4().InterleaveHiGrouped(d.AsInt64x4())
	return p.ConcatPermute128Scalars(0, 2, r).AsInt16x16(), q.ConcatPermute128Scalars(0, 2, s).AsInt16x16(),
		p.ConcatPermute128Scalars(1, 3, r).AsInt16x16(), q.ConcatPermute128Scalars(1, 3, s).AsInt16x16()
}

// rankModes returns for each prediction of a block half of the sum of the
// differences after a Hadamard transform.
func rankModes(src []uint8, preds *[nPred + 2][16]uint8, out *[nPred + 2]int32) {
	if !hasAVX2 {
		rankModesScalar(src, preds, out)
		return
	}
	var b [16]uint8
	for j := range 4 {
		*(*[4]uint8)(b[4*j:]) = *(*[4]uint8)(src[16*j:])
	}
	s := widen(&b)
	ones := archsimd.BroadcastInt16x16(1)
	for i := 0; i < len(preds); i += 4 {
		q := (*[4][16]uint8)(preds[i:])
		a, b, c, d := turnBlocks(s.Sub(widen(&q[0])), s.Sub(widen(&q[1])), s.Sub(widen(&q[2])), s.Sub(widen(&q[3])))
		t, u, v, w := a.Add(b), a.Sub(b), c.Add(d), c.Sub(d)
		a, b, c, d = transpose4(t.Add(v), u.Add(w), t.Sub(v), u.Sub(w))
		t, u, v, w = a.Add(b), a.Sub(b), c.Add(d), c.Sub(d)
		// The last step makes a+b and a-b, whose magnitudes add up to twice the
		// larger one of a and b.
		sum := t.Abs().Max(v.Abs()).Add(u.Abs().Max(w.Abs())).DotProductPairs(ones)
		var r [8]int32
		sum.StoreArray(&r)
		o := (*[4]int32)(out[i:])
		o[0], o[1], o[2], o[3] = r[0]+r[1], r[2]+r[3], r[4]+r[5], r[6]+r[7]
	}
	archsimd.ClearAVXUpperBits()
}
