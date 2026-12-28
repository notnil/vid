//go:build goexperiment.simd && amd64 && !nosimd

package h264

import (
	"encoding/binary"
	"simd/archsimd"
)

func vectorizeEnc(k *encKernels) {
	if !archsimd.X86.AVX2() {
		return
	}
	k.sad = sadVector
	k.satd = satdVector
	k.satd4 = satd4Vector
	k.satd8 = satd8Vector
	k.ssd = ssdVector
	k.forward4 = forward4Vector
	k.forward8 = forward8Vector
	k.inverse4 = inverse4Vector
	k.inverse8 = inverse8Vector
	k.quant = quantVector
	k.scale = scaleVector
	k.average = averageVector
	k.half = halfVector
	k.shrink = shrinkVector
	k.variance = varianceVector
}

// twoRows loads two rows of 16 bytes.
func twoRows(a, b *[16]uint8) u8 {
	return u8{}.SetLo(archsimd.LoadUint8x16Array(a)).SetHi(archsimd.LoadUint8x16Array(b))
}

func sadVector(src *rows, ref []uint8, stride int) (l, r int32) {
	var t [4]uint64
	d := func(y int) archsimd.Uint64x4 {
		s := archsimd.LoadUint8x32Array((*[32]uint8)(src[16*y:]))
		return s.SumOf8AbsDiff(twoRows(bytesAt(ref, y*stride), bytesAt(ref, (y+1)*stride)))
	}
	d(0).Add(d(2)).Add(d(4)).Add(d(6)).StoreArray(&t)
	archsimd.ClearAVXUpperBits()
	return int32(t[0] + t[2]), int32(t[1] + t[3])
}

// butterfly is the Hadamard transform of four values.
func butterfly(a, b, c, d i16) (i16, i16, i16, i16) {
	s, t, u, v := a.Add(b), a.Sub(b), c.Add(d), c.Sub(d)
	return s.Add(u), t.Add(v), s.Sub(u), t.Sub(v)
}

// turn4 transposes the four 4x4 blocks that share the registers.
func turn4(a, b, c, d i16) (i16, i16, i16, i16) {
	t0, t1 := a.InterleaveLoGrouped(b).AsInt32x8(), a.InterleaveHiGrouped(b).AsInt32x8()
	t2, t3 := c.InterleaveLoGrouped(d).AsInt32x8(), c.InterleaveHiGrouped(d).AsInt32x8()
	u0, u1 := t0.InterleaveLoGrouped(t2).AsInt64x4(), t0.InterleaveHiGrouped(t2).AsInt64x4()
	u2, u3 := t1.InterleaveLoGrouped(t3).AsInt64x4(), t1.InterleaveHiGrouped(t3).AsInt64x4()
	return u0.InterleaveLoGrouped(u2).AsInt16x16(), u0.InterleaveHiGrouped(u2).AsInt16x16(),
		u1.InterleaveLoGrouped(u3).AsInt16x16(), u1.InterleaveHiGrouped(u3).AsInt16x16()
}

// turn8 transposes the two 8x8 blocks that share the registers.
func turn8(r0, r1, r2, r3, r4, r5, r6, r7 i16) (i16, i16, i16, i16, i16, i16, i16, i16) {
	t0, t1 := r0.InterleaveLoGrouped(r1).AsInt32x8(), r0.InterleaveHiGrouped(r1).AsInt32x8()
	t2, t3 := r2.InterleaveLoGrouped(r3).AsInt32x8(), r2.InterleaveHiGrouped(r3).AsInt32x8()
	t4, t5 := r4.InterleaveLoGrouped(r5).AsInt32x8(), r4.InterleaveHiGrouped(r5).AsInt32x8()
	t6, t7 := r6.InterleaveLoGrouped(r7).AsInt32x8(), r6.InterleaveHiGrouped(r7).AsInt32x8()
	u0, u1 := t0.InterleaveLoGrouped(t2).AsInt64x4(), t0.InterleaveHiGrouped(t2).AsInt64x4()
	u2, u3 := t1.InterleaveLoGrouped(t3).AsInt64x4(), t1.InterleaveHiGrouped(t3).AsInt64x4()
	u4, u5 := t4.InterleaveLoGrouped(t6).AsInt64x4(), t4.InterleaveHiGrouped(t6).AsInt64x4()
	u6, u7 := t5.InterleaveLoGrouped(t7).AsInt64x4(), t5.InterleaveHiGrouped(t7).AsInt64x4()
	return u0.InterleaveLoGrouped(u4).AsInt16x16(), u0.InterleaveHiGrouped(u4).AsInt16x16(),
		u1.InterleaveLoGrouped(u5).AsInt16x16(), u1.InterleaveHiGrouped(u5).AsInt16x16(),
		u2.InterleaveLoGrouped(u6).AsInt16x16(), u2.InterleaveHiGrouped(u6).AsInt16x16(),
		u3.InterleaveLoGrouped(u7).AsInt16x16(), u3.InterleaveHiGrouped(u7).AsInt16x16()
}

// satdRows returns half of the sums of the transformed differences, over the
// columns of the registers. The last step of the transform turns a and b into
// their sum and difference, whose absolute values add up to twice the larger
// one of |a| and |b|.
func satdRows(a, b, c, d i16) i16 {
	a, b, c, d = turn4(butterfly(a, b, c, d))
	s, t, u, v := a.Add(b), a.Sub(b), c.Add(d), c.Sub(d)
	return s.Abs().Max(u.Abs()).Add(t.Abs().Max(v.Abs()))
}

func satdVector(src *rows, ref []uint8, stride int) (l, r int32) {
	d := func(y int) i16 { return widen(bytesAt(src[:], 16*y)).Sub(widen(bytesAt(ref, y*stride))) }
	s := satdRows(d(0), d(1), d(2), d(3)).Add(satdRows(d(4), d(5), d(6), d(7))).DotProductPairs(splat(1))
	var t [8]int32
	s.StoreArray(&t)
	archsimd.ClearAVXUpperBits()
	return t[0] + t[1] + t[2] + t[3], t[4] + t[5] + t[6] + t[7]
}

func satd4Vector(a, b *strip, out *[4]int32) {
	d := func(y int) i16 { return widen(bytesAt(a[:], 16*y)).Sub(widen(bytesAt(b[:], 16*y))) }
	s := satdRows(d(0), d(1), d(2), d(3)).DotProductPairs(splat(1))
	var t [8]int32
	s.StoreArray(&t)
	archsimd.ClearAVXUpperBits()
	*out = [4]int32{t[0] + t[1], t[2] + t[3], t[4] + t[5], t[6] + t[7]}
}

func satd8Vector(a, b *rows) (l, r int32) {
	d := func(y int) i16 { return widen(bytesAt(a[:], 16*y)).Sub(widen(bytesAt(b[:], 16*y))) }
	d0, d1, d2, d3 := butterfly(d(0), d(1), d(2), d(3))
	d4, d5, d6, d7 := butterfly(d(4), d(5), d(6), d(7))
	d0, d1, d2, d3, d4, d5, d6, d7 = turn8(d0.Add(d4), d1.Add(d5), d2.Add(d6), d3.Add(d7), d0.Sub(d4), d1.Sub(d5), d2.Sub(d6), d3.Sub(d7))
	d0, d1, d2, d3 = butterfly(d0, d1, d2, d3)
	d4, d5, d6, d7 = butterfly(d4, d5, d6, d7)
	one := splat(1)
	s := d0.Abs().Max(d4.Abs()).Add(d1.Abs().Max(d5.Abs())).DotProductPairs(one).
		Add(d2.Abs().Max(d6.Abs()).Add(d3.Abs().Max(d7.Abs())).DotProductPairs(one))
	var t [8]int32
	s.StoreArray(&t)
	archsimd.ClearAVXUpperBits()
	return (t[0] + t[1] + t[2] + t[3] + 1) >> 1, (t[4] + t[5] + t[6] + t[7] + 1) >> 1
}

func ssdVector(a, b *rows) (l, r int32) {
	d := func(y int) i32 {
		v := widen(bytesAt(a[:], 16*y)).Sub(widen(bytesAt(b[:], 16*y)))
		return v.DotProductPairs(v)
	}
	s := d(0).Add(d(1)).Add(d(2)).Add(d(3)).Add(d(4)).Add(d(5)).Add(d(6)).Add(d(7))
	var t [8]int32
	s.StoreArray(&t)
	archsimd.ClearAVXUpperBits()
	return t[0] + t[1] + t[2] + t[3], t[4] + t[5] + t[6] + t[7]
}

func forward4Pass(a, b, c, d i16) (i16, i16, i16, i16) {
	s, t, u, v := a.Add(d), b.Add(c), b.Sub(c), a.Sub(d)
	return s.Add(t), v.Add(v).Add(u), s.Sub(t), v.Sub(u.Add(u))
}

// quarters4 turns registers that have a row of four blocks each into ones that
// have a block each. It is its own inverse.
func quarters4(a, b, c, d i16) (i16, i16, i16, i16) {
	p, q := a.AsInt64x4().InterleaveLoGrouped(b.AsInt64x4()), a.AsInt64x4().InterleaveHiGrouped(b.AsInt64x4())
	r, s := c.AsInt64x4().InterleaveLoGrouped(d.AsInt64x4()), c.AsInt64x4().InterleaveHiGrouped(d.AsInt64x4())
	return p.ConcatPermute128Scalars(0, 2, r).AsInt16x16(), q.ConcatPermute128Scalars(0, 2, s).AsInt16x16(),
		p.ConcatPermute128Scalars(1, 3, r).AsInt16x16(), q.ConcatPermute128Scalars(1, 3, s).AsInt16x16()
}

func forward4Vector(c *[64]int16, src, pred *strip) {
	d := func(y int) i16 { return widen(bytesAt(src[:], 16*y)).Sub(widen(bytesAt(pred[:], 16*y))) }
	r0, r1, r2, r3 := turn4(forward4Pass(d(0), d(1), d(2), d(3)))
	r0, r1, r2, r3 = quarters4(forward4Pass(r0, r1, r2, r3))
	r0.StoreArray((*[16]int16)(c[0:]))
	r1.StoreArray((*[16]int16)(c[16:]))
	r2.StoreArray((*[16]int16)(c[32:]))
	r3.StoreArray((*[16]int16)(c[48:]))
	archsimd.ClearAVXUpperBits()
}

func inverse4Pass(a, b, c, d i16) (i16, i16, i16, i16) {
	e, f := a.Add(c), a.Sub(c)
	g, h := b.ShiftAllRight(1).Sub(d), b.Add(d.ShiftAllRight(1))
	return e.Add(h), f.Add(g), f.Sub(g), e.Sub(h)
}

// addRows adds a residual to two rows of samples.
func addRows(p *[32]uint8, a, b i16) {
	a, b = widen((*[16]uint8)(p[:])).Add(a), widen((*[16]uint8)(p[16:])).Add(b)
	join(clampU8(a), clampU8(b)).StoreArray(p)
}

func inverse4Vector(dst *strip, c *[64]int16) {
	at := func(i int) i16 { return archsimd.LoadInt16x16Array((*[16]int16)(c[16*i:])) }
	r0, r1, r2, r3 := quarters4(at(0), at(1), at(2), at(3))
	r0, r1, r2, r3 = turn4(inverse4Pass(r0.Add(splat(0)), r1, r2, r3))
	r0, r1, r2, r3 = inverse4Pass(r0.Add(splat(32)), r1, r2, r3)
	addRows((*[32]uint8)(dst[0:]), r0.ShiftAllRight(6), r1.ShiftAllRight(6))
	addRows((*[32]uint8)(dst[32:]), r2.ShiftAllRight(6), r3.ShiftAllRight(6))
	archsimd.ClearAVXUpperBits()
}

func forward8Pass(d0, d1, d2, d3, d4, d5, d6, d7 i16) (i16, i16, i16, i16, i16, i16, i16, i16) {
	a, b, c, e := d0.Add(d7), d1.Add(d6), d2.Add(d5), d3.Add(d4)
	s, t, u, v := a.Add(e), b.Add(c), a.Sub(e), b.Sub(c)
	f, g, h, i := d0.Sub(d7), d1.Sub(d6), d2.Sub(d5), d3.Sub(d4)
	j := g.Add(h).Add(f).Add(f.ShiftAllRight(1))
	k := f.Sub(i).Sub(h.Add(h.ShiftAllRight(1)))
	l := f.Add(i).Sub(g.Add(g.ShiftAllRight(1)))
	m := g.Sub(h).Add(i).Add(i.ShiftAllRight(1))
	return s.Add(t), j.Add(m.ShiftAllRight(2)), u.Add(v.ShiftAllRight(1)), k.Add(l.ShiftAllRight(2)),
		s.Sub(t), l.Sub(k.ShiftAllRight(2)), u.ShiftAllRight(1).Sub(v), j.ShiftAllRight(2).Sub(m)
}

func forward8Vector(c *[128]int16, src, pred *rows) {
	d := func(y int) i16 { return widen(bytesAt(src[:], 16*y)).Sub(widen(bytesAt(pred[:], 16*y))) }
	r0, r1, r2, r3, r4, r5, r6, r7 := turn8(forward8Pass(d(0), d(1), d(2), d(3), d(4), d(5), d(6), d(7)))
	r0, r1, r2, r3, r4, r5, r6, r7 = forward8Pass(r0, r1, r2, r3, r4, r5, r6, r7)
	put := func(o int, a, b i16) {
		a.ConcatPermute128Scalars(0, 2, b).StoreArray((*[16]int16)(c[o:]))
		a.ConcatPermute128Scalars(1, 3, b).StoreArray((*[16]int16)(c[64+o:]))
	}
	put(0, r0, r1)
	put(16, r2, r3)
	put(32, r4, r5)
	put(48, r6, r7)
	archsimd.ClearAVXUpperBits()
}

func inverse8Pass(c0, c1, c2, c3, c4, c5, c6, c7 i16) (i16, i16, i16, i16, i16, i16, i16, i16) {
	a0, a2 := c0.Add(c4), c0.Sub(c4)
	a4, a6 := c2.ShiftAllRight(1).Sub(c6), c2.Add(c6.ShiftAllRight(1))
	b0, b2, b4, b6 := a0.Add(a6), a2.Add(a4), a2.Sub(a4), a0.Sub(a6)
	a1 := c5.Sub(c3).Sub(c7).Sub(c7.ShiftAllRight(1))
	a3 := c1.Add(c7).Sub(c3).Sub(c3.ShiftAllRight(1))
	a5 := c7.Sub(c1).Add(c5).Add(c5.ShiftAllRight(1))
	a7 := c3.Add(c5).Add(c1).Add(c1.ShiftAllRight(1))
	b1, b7 := a1.Add(a7.ShiftAllRight(2)), a7.Sub(a1.ShiftAllRight(2))
	b3, b5 := a3.Add(a5.ShiftAllRight(2)), a3.ShiftAllRight(2).Sub(a5)
	return b0.Add(b7), b2.Add(b5), b4.Add(b3), b6.Add(b1), b6.Sub(b1), b4.Sub(b3), b2.Sub(b5), b0.Sub(b7)
}

func inverse8Vector(dst *rows, c *[128]int16) {
	get := func(o int) (a, b i16) {
		p, q := archsimd.LoadInt16x16Array((*[16]int16)(c[o:])), archsimd.LoadInt16x16Array((*[16]int16)(c[64+o:]))
		return p.ConcatPermute128Scalars(0, 2, q), p.ConcatPermute128Scalars(1, 3, q)
	}
	r0, r1 := get(0)
	r2, r3 := get(16)
	r4, r5 := get(32)
	r6, r7 := get(48)
	r0, r1, r2, r3, r4, r5, r6, r7 = turn8(inverse8Pass(r0, r1, r2, r3, r4, r5, r6, r7))
	r0, r1, r2, r3, r4, r5, r6, r7 = inverse8Pass(r0.Add(splat(32)), r1, r2, r3, r4, r5, r6, r7)
	addRows((*[32]uint8)(dst[0:]), r0.ShiftAllRight(6), r1.ShiftAllRight(6))
	addRows((*[32]uint8)(dst[32:]), r2.ShiftAllRight(6), r3.ShiftAllRight(6))
	addRows((*[32]uint8)(dst[64:]), r4.ShiftAllRight(6), r5.ShiftAllRight(6))
	addRows((*[32]uint8)(dst[96:]), r6.ShiftAllRight(6), r7.ShiftAllRight(6))
	archsimd.ClearAVXUpperBits()
}

func quantVector(level, c *[16]int16, factor, bias *[16]uint16) bool {
	v := archsimd.LoadInt16x16Array(c)
	a := v.Abs().ToBits().Add(archsimd.LoadUint16x16Array(bias)).MulHigh(archsimd.LoadUint16x16Array(factor)).BitsToInt16()
	a = a.MulSign(v)
	a.StoreArray(level)
	any := !a.IsZero()
	archsimd.ClearAVXUpperBits()
	return any
}

func scaleVector(c, level *[16]int16, factor *[16]int16) {
	archsimd.LoadInt16x16Array(level).Mul(archsimd.LoadInt16x16Array(factor)).StoreArray(c)
	archsimd.ClearAVXUpperBits()
}

func averageVector(dst *rows, a []uint8, as int, b []uint8, bs int) {
	for y := 0; y < 8; y += 2 {
		twoRows(bytesAt(a, y*as), bytesAt(a, (y+1)*as)).Average(twoRows(bytesAt(b, y*bs), bytesAt(b, (y+1)*bs))).
			StoreArray((*[32]uint8)(dst[16*y:]))
	}
	archsimd.ClearAVXUpperBits()
}

func halfVector(right, below, both, p []uint8, o, stride, n int) {
	const chunk = 128
	var t [chunk + 32]int16 // the vertical filter, from two samples to the left
	for x := 0; x < n; x += chunk {
		m := min(chunk, n-x)
		for i := 0; i < m+5; i += 16 {
			q := o + x + i - 2
			v := tap6(widen(bytesAt(p, q-2*stride)), widen(bytesAt(p, q-stride)), widen(bytesAt(p, q)),
				widen(bytesAt(p, q+stride)), widen(bytesAt(p, q+2*stride)), widen(bytesAt(p, q+3*stride)))
			v.StoreArray((*[16]int16)(t[i:]))
		}
		for i := 0; i < m; i += 16 {
			q := o + x + i
			h := tap6(widen(bytesAt(p, q-2)), widen(bytesAt(p, q-1)), widen(bytesAt(p, q)),
				widen(bytesAt(p, q+1)), widen(bytesAt(p, q+2)), widen(bytesAt(p, q+3)))
			at := func(j int) i16 { return archsimd.LoadInt16x16Array((*[16]int16)(t[i+j:])) }
			v := at(2)
			a, b, c := at(0).Add(at(5)), at(1).Add(at(4)), v.Add(at(3))
			w := a.Sub(b).ShiftAllRight(2).Sub(b).AddSaturated(c).ShiftAllRight(2).Add(c)
			h, v, w = round5(h), round5(v), clampU8(w.Add(splat(32)).ShiftAllRight(6))
			if m-i >= 16 {
				store2(h, v, bytesAt(right, x+i), bytesAt(below, x+i))
				store2(w, w, bytesAt(both, x+i), bytesAt(both, x+i))
				continue
			}
			var s [48]uint8
			store2(h, v, bytesAt(s[:], 0), bytesAt(s[:], 16))
			store2(w, w, bytesAt(s[:], 32), bytesAt(s[:], 32))
			copy(right[x+i:x+m], s[:16])
			copy(below[x+i:x+m], s[16:32])
			copy(both[x+i:x+m], s[32:])
		}
	}
	archsimd.ClearAVXUpperBits()
}

func shrinkVector(dst, a, b []uint8) {
	x := 0
	for ; x+16 <= len(dst); x += 16 {
		v := archsimd.LoadUint8x32Array((*[32]uint8)(a[2*x:])).Average(archsimd.LoadUint8x32Array((*[32]uint8)(b[2*x:]))).AsUint16x16()
		v = v.And(splat(255).ToBits()).Average(v.ShiftAllRight(8))
		var t [4]uint64
		v.ReshapeToUint8s().PermuteOrZeroGrouped(mask(&packLo)).ReshapeToUint64s().StoreArray(&t)
		binary.LittleEndian.PutUint64(dst[x:], t[0])
		binary.LittleEndian.PutUint64(dst[x+8:], t[2])
	}
	archsimd.ClearAVXUpperBits()
	shrinkScalar(dst[x:], a[2*x:], b[2*x:])
}

func varianceVector(p []uint8, stride int) (sum, square [2]uint32) {
	s, q := i16{}, i32{}
	for y := range 8 {
		v := widen(bytesAt(p, y*stride))
		s, q = s.Add(v), q.Add(v.DotProductPairs(v))
	}
	var t [2][8]int32
	s.DotProductPairs(splat(1)).StoreArray(&t[0])
	q.StoreArray(&t[1])
	archsimd.ClearAVXUpperBits()
	add := func(v []int32) uint32 { return uint32(v[0] + v[1] + v[2] + v[3]) }
	return [2]uint32{add(t[0][:4]), add(t[0][4:])}, [2]uint32{add(t[1][:4]), add(t[1][4:])}
}
