//go:build goexperiment.simd && amd64 && !nosimd

package pel

import (
	"simd/archsimd"
	"unsafe"
)

type (
	i16 = archsimd.Int16x16
	i32 = archsimd.Int32x8
	u8  = archsimd.Uint8x32
)

func vectorize(k *Kernels) {
	if !archsimd.X86.AVX2() {
		return
	}
	k.SAD = sadVector
	k.SATD = satdVector
	k.SSE = sseVector
	k.Average = averageVector
}

// load returns the 16 values from p[o] on.
func load(p []uint8, o int) i16 {
	_ = p[o+15]
	return archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(&p[o]))).ExtendToUint16().BitsToInt16()
}

// Other goroutines may be writing the samples right of a narrow block, so the
// functions below do not read them, even if nothing would use the values.

func eight(p []uint8, o int) archsimd.Uint8x16 {
	return archsimd.BroadcastUint64x2(*(*uint64)(unsafe.Pointer((*[8]uint8)(p[o:])))).ReshapeToUint8s()
}

func four(p []uint8, o int) archsimd.Uint8x16 {
	return archsimd.BroadcastUint32x4(*(*uint32)(unsafe.Pointer((*[4]uint8)(p[o:])))).ReshapeToUint8s()
}

// diff returns the differences of the first 4, 8 or 16 samples from p[o] and
// q[u] on. The other values have no meaning.
func diff(p []uint8, o int, q []uint8, u, n int) i16 {
	if n >= 16 {
		return load(p, o).Sub(load(q, u))
	}
	if n >= 8 {
		return eight(p, o).ExtendToUint16().BitsToInt16().Sub(eight(q, u).ExtendToUint16().BitsToInt16())
	}
	return four(p, o).ExtendToUint16().BitsToInt16().Sub(four(q, u).ExtendToUint16().BitsToInt16())
}

func loadBytes(p []uint8, o int) u8 {
	_ = p[o+31]
	return archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Pointer(&p[o])))
}

func splat(v int16) i16 { return archsimd.BroadcastInt16x16(v) }

// turn8x8 transposes two blocks of 8x8 numbers, one in each half of the
// registers.
func turn8x8(r0, r1, r2, r3, r4, r5, r6, r7 i16) (_, _, _, _, _, _, _, _ i16) {
	a0, a1 := r0.InterleaveLoGrouped(r1).AsInt32x8(), r0.InterleaveHiGrouped(r1).AsInt32x8()
	a2, a3 := r2.InterleaveLoGrouped(r3).AsInt32x8(), r2.InterleaveHiGrouped(r3).AsInt32x8()
	a4, a5 := r4.InterleaveLoGrouped(r5).AsInt32x8(), r4.InterleaveHiGrouped(r5).AsInt32x8()
	a6, a7 := r6.InterleaveLoGrouped(r7).AsInt32x8(), r6.InterleaveHiGrouped(r7).AsInt32x8()
	b0, b1 := a0.InterleaveLoGrouped(a2).AsInt64x4(), a0.InterleaveHiGrouped(a2).AsInt64x4()
	b2, b3 := a1.InterleaveLoGrouped(a3).AsInt64x4(), a1.InterleaveHiGrouped(a3).AsInt64x4()
	b4, b5 := a4.InterleaveLoGrouped(a6).AsInt64x4(), a4.InterleaveHiGrouped(a6).AsInt64x4()
	b6, b7 := a5.InterleaveLoGrouped(a7).AsInt64x4(), a5.InterleaveHiGrouped(a7).AsInt64x4()
	return b0.InterleaveLoGrouped(b4).AsInt16x16(), b0.InterleaveHiGrouped(b4).AsInt16x16(),
		b1.InterleaveLoGrouped(b5).AsInt16x16(), b1.InterleaveHiGrouped(b5).AsInt16x16(),
		b2.InterleaveLoGrouped(b6).AsInt16x16(), b2.InterleaveHiGrouped(b6).AsInt16x16(),
		b3.InterleaveLoGrouped(b7).AsInt16x16(), b3.InterleaveHiGrouped(b7).AsInt16x16()
}

// twoRows loads 16 samples of two lines.
func twoRows(p []uint8, o, stride int) u8 {
	_, _ = p[o+15], p[o+stride+15]
	return u8{}.SetLo(archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(&p[o])))).
		SetHi(archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(&p[o+stride]))))
}

// twoHalves is twoRows for lines of 8 samples.
func twoHalves(p []uint8, o, stride int) u8 {
	return u8{}.SetLo(eight(p, o)).SetHi(eight(p, o+stride))
}

func sadVector(a []uint8, as int, b []uint8, bs int, w, h int) int32 {
	if w < 8 {
		return sadScalar(a, as, b, bs, w, h)
	}
	var s archsimd.Uint64x4
	var t [4]uint64
	x := 0
	for ; x+32 <= w; x += 32 {
		for y := range h {
			s = s.Add(loadBytes(a, y*as+x).SumOf8AbsDiff(loadBytes(b, y*bs+x)))
		}
	}
	for ; x+16 <= w; x += 16 {
		for y := 0; y < h; y += 2 {
			s = s.Add(twoRows(a, y*as+x, as).SumOf8AbsDiff(twoRows(b, y*bs+x, bs)))
		}
	}
	s.StoreArray(&t)
	sum := t[0] + t[1] + t[2] + t[3]
	if x < w {
		s = archsimd.Uint64x4{}
		for y := 0; y < h; y += 2 {
			s = s.Add(twoHalves(a, y*as+x, as).SumOf8AbsDiff(twoHalves(b, y*bs+x, bs)))
		}
		s.StoreArray(&t)
		sum += t[0] + t[2]
	}
	archsimd.ClearAVXUpperBits()
	return int32(sum)
}

func butterfly(a, b, c, d i16) (i16, i16, i16, i16) {
	s, t, u, v := a.Add(b), a.Sub(b), c.Add(d), c.Sub(d)
	return s.Add(u), t.Add(v), s.Sub(u), t.Sub(v)
}

// satd4 is satdVector with transforms of 4 by 4 samples.
func satd4(a []uint8, as int, b []uint8, bs int, w, h int) (sum int32) {
	one := splat(1)
	for x := 0; x < w; x += 16 {
		var s i32
		for y := 0; y < h; y += 4 {
			p, q := a[y*as+x:], b[y*bs+x:]
			d := func(i int) i16 { return diff(p, i*as, q, i*bs, w-x) }
			r0, r1, r2, r3 := butterfly(d(0), d(1), d(2), d(3))
			a0, a1 := r0.InterleaveLoGrouped(r1).AsInt32x8(), r0.InterleaveHiGrouped(r1).AsInt32x8()
			a2, a3 := r2.InterleaveLoGrouped(r3).AsInt32x8(), r2.InterleaveHiGrouped(r3).AsInt32x8()
			b0, b1 := a0.InterleaveLoGrouped(a2).AsInt64x4(), a0.InterleaveHiGrouped(a2).AsInt64x4()
			b2, b3 := a1.InterleaveLoGrouped(a3).AsInt64x4(), a1.InterleaveHiGrouped(a3).AsInt64x4()
			c0, c1 := b0.InterleaveLoGrouped(b2).AsInt16x16(), b0.InterleaveHiGrouped(b2).AsInt16x16()
			c2, c3 := b1.InterleaveLoGrouped(b3).AsInt16x16(), b1.InterleaveHiGrouped(b3).AsInt16x16()
			// As above, the last step is a maximum.
			s = s.Add(c0.Add(c1).Abs().Max(c2.Add(c3).Abs()).Add(c0.Sub(c1).Abs().Max(c2.Sub(c3).Abs())).DotProductPairs(one))
		}
		var t [8]int32
		s.StoreArray(&t)
		for i := range min(w-x, 16) / 2 {
			sum += t[i&7]
		}
	}
	archsimd.ClearAVXUpperBits()
	return sum
}

func satdVector(a []uint8, as int, b []uint8, bs int, w, h int) int32 {
	if min(w, h) == 4 {
		return satd4(a, as, b, bs, w, h)
	}
	one := splat(1)
	sum := int32(0)
	for x := 0; x < w; x += 16 {
		var s i32
		for y := 0; y < h; y += 8 {
			p, q := a[y*as+x:], b[y*bs+x:]
			d := func(i int) i16 { return diff(p, i*as, q, i*bs, w-x) }
			d0, d1, d2, d3 := butterfly(d(0), d(1), d(2), d(3))
			d4, d5, d6, d7 := butterfly(d(4), d(5), d(6), d(7))
			d0, d1, d2, d3, d4, d5, d6, d7 = turn8x8(d0.Add(d4), d1.Add(d5), d2.Add(d6), d3.Add(d7), d0.Sub(d4), d1.Sub(d5), d2.Sub(d6), d3.Sub(d7))
			d0, d1, d2, d3 = butterfly(d0, d1, d2, d3)
			d4, d5, d6, d7 = butterfly(d4, d5, d6, d7)
			// The last step makes a+b and a-b, whose magnitudes add up to
			// twice the larger one of a and b.
			s = s.Add(d0.Abs().Max(d4.Abs()).Add(d1.Abs().Max(d5.Abs())).DotProductPairs(one)).
				Add(d2.Abs().Max(d6.Abs()).Add(d3.Abs().Max(d7.Abs())).DotProductPairs(one))
		}
		var t [8]int32
		s.StoreArray(&t)
		sum += t[0] + t[1] + t[2] + t[3]
		if x+16 <= w {
			sum += t[4] + t[5] + t[6] + t[7]
		}
	}
	archsimd.ClearAVXUpperBits()
	return (sum + 1) >> 1
}

func averageVector(dst []uint8, ds int, a []uint8, as int, b []uint8, bs int, w, h int) {
	x := 0
	for ; x+32 <= w; x += 32 {
		for y := range h {
			loadBytes(a, y*as+x).Average(loadBytes(b, y*bs+x)).StoreArray((*[32]uint8)(dst[y*ds+x:]))
		}
	}
	for ; x+16 <= w; x += 16 {
		for y := 0; y < h; y += 2 {
			v := twoRows(a, y*as+x, as).Average(twoRows(b, y*bs+x, bs))
			v.GetLo().StoreArray((*[16]uint8)(dst[y*ds+x:]))
			v.GetHi().StoreArray((*[16]uint8)(dst[(y+1)*ds+x:]))
		}
	}
	if x < w {
		for y := 0; y < h; y += 2 {
			var t [4]uint64
			twoHalves(a, y*as+x, as).Average(twoHalves(b, y*bs+x, bs)).ReshapeToUint64s().StoreArray(&t)
			*(*uint64)(unsafe.Pointer((*[8]uint8)(dst[y*ds+x:]))) = t[0]
			*(*uint64)(unsafe.Pointer((*[8]uint8)(dst[(y+1)*ds+x:]))) = t[2]
		}
	}
	archsimd.ClearAVXUpperBits()
}

func sseVector(a []uint8, as int, b []uint8, bs int, w, h int) int32 {
	if w < 8 {
		return sseScalar(a, as, b, bs, w, h)
	}
	var s, l i32
	x := 0
	for ; x+16 <= w; x += 16 {
		for y := range h {
			d := load(a, y*as+x).Sub(load(b, y*bs+x))
			s = s.Add(d.DotProductPairs(d))
		}
	}
	if x+8 <= w {
		for y := range h {
			d := diff(a, y*as+x, b, y*bs+x, 8)
			l = l.Add(d.DotProductPairs(d))
		}
		x += 8
	}
	var t, u [8]int32
	s.StoreArray(&t)
	l.StoreArray(&u)
	archsimd.ClearAVXUpperBits()
	sum := t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7] + u[0] + u[1] + u[2] + u[3]
	if x < w {
		sum += sseScalar(a[x:], as, b[x:], bs, w-x, h)
	}
	return sum
}
