//go:build goexperiment.simd && amd64 && !nosimd

package pel

import (
	"encoding/binary"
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

func splat(v int16) i16 { return archsimd.BroadcastInt16x16(v) }

// block returns a pointer to the first sample of a block, after a check that
// all of it is in the slice, with the width rounded up to a multiple of 8. It
// saves the checks of each line, which take longer than the work.
func block(p []uint8, stride, w, h int) unsafe.Pointer {
	_ = p[(h-1)*stride+(w+7)&^7-1]
	return unsafe.Pointer(&p[0])
}

// Pointers past the end of a slice are not allowed even if nothing uses them,
// so the functions below take the place in the block as a number.

func bytes32(p unsafe.Pointer, o int) u8 {
	return archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Add(p, o)))
}

func two16(p unsafe.Pointer, o, stride int) u8 {
	return u8{}.SetLo(archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(p, o)))).
		SetHi(archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(p, o+stride))))
}

// two8 has each line twice.
func two8(p unsafe.Pointer, o, stride int) u8 {
	return u8{}.SetLo(archsimd.BroadcastUint64x2(*(*uint64)(unsafe.Add(p, o))).ReshapeToUint8s()).
		SetHi(archsimd.BroadcastUint64x2(*(*uint64)(unsafe.Add(p, o+stride))).ReshapeToUint8s())
}

// two4 has two lines of 4 samples in each of its quarters.
func two4(p []uint8, stride int) u8 {
	return archsimd.BroadcastUint64x4(uint64(binary.LittleEndian.Uint32(p)) | uint64(binary.LittleEndian.Uint32(p[stride:]))<<32).ReshapeToUint8s()
}

func sadVector(a []uint8, as int, b []uint8, bs int, w, h int) int32 {
	if w == 4 {
		var s archsimd.Uint64x4
		var t [4]uint64
		for y := 0; y < h; y += 2 {
			s = s.Add(two4(a[y*as:], as).SumOf8AbsDiff(two4(b[y*bs:], bs)))
		}
		s.StoreArray(&t)
		archsimd.ClearAVXUpperBits()
		return int32(t[0])
	}
	p, q := block(a, as, w, h), block(b, bs, w, h)
	var s, l archsimd.Uint64x4
	x := 0
	for ; x+32 <= w; x += 32 {
		for i, j, y := x, x, 0; y < h; y++ {
			s = s.Add(bytes32(p, i).SumOf8AbsDiff(bytes32(q, j)))
			i, j = i+as, j+bs
		}
	}
	if x+16 <= w {
		for i, j, y := x, x, 0; y < h; y += 2 {
			s = s.Add(two16(p, i, as).SumOf8AbsDiff(two16(q, j, bs)))
			i, j = i+2*as, j+2*bs
		}
		x += 16
	}
	if x < w {
		for i, j, y := x, x, 0; y < h; y += 2 {
			l = l.Add(two8(p, i, as).SumOf8AbsDiff(two8(q, j, bs)))
			i, j = i+2*as, j+2*bs
		}
	}
	var t, u [4]uint64
	s.StoreArray(&t)
	l.StoreArray(&u)
	archsimd.ClearAVXUpperBits()
	return int32(t[0] + t[1] + t[2] + t[3] + u[0] + u[2])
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
	p, q := block(a, as, w, h), block(b, bs, w, h)
	var s, l i32
	x := 0
	for ; x+16 <= w; x += 16 {
		for i, j, y := x, x, 0; y < h; y += 8 {
			p, q := unsafe.Add(p, i), unsafe.Add(q, j)
			d0, d1, d2, d3 := butterfly(diff16(p, q, 0, 0), diff16(p, q, as, bs), diff16(p, q, 2*as, 2*bs), diff16(p, q, 3*as, 3*bs))
			p, q = unsafe.Add(p, 4*as), unsafe.Add(q, 4*bs)
			d4, d5, d6, d7 := butterfly(diff16(p, q, 0, 0), diff16(p, q, as, bs), diff16(p, q, 2*as, 2*bs), diff16(p, q, 3*as, 3*bs))
			s = s.Add(satd16(d0, d1, d2, d3, d4, d5, d6, d7))
			i, j = i+8*as, j+8*bs
		}
	}
	if x < w {
		// Two blocks at a time, one above the other. The last one may be single.
		weights := archsimd.LoadInt8x32Array(&sumDiff)
		for i, j, y := x, x, 0; y < h; y += 16 {
			e, f := 8*as, 8*bs
			if y+8 == h {
				e, f = 0, 0
			}
			p, q := unsafe.Add(p, i), unsafe.Add(q, j)
			d0, d1, d2, d3 := butterfly(diff8(p, q, 0, 0, e, f, weights), diff8(p, q, as, bs, e, f, weights),
				diff8(p, q, 2*as, 2*bs, e, f, weights), diff8(p, q, 3*as, 3*bs, e, f, weights))
			p, q = unsafe.Add(p, 4*as), unsafe.Add(q, 4*bs)
			d4, d5, d6, d7 := butterfly(diff8(p, q, 0, 0, e, f, weights), diff8(p, q, as, bs, e, f, weights),
				diff8(p, q, 2*as, 2*bs, e, f, weights), diff8(p, q, 3*as, 3*bs, e, f, weights))
			l = halfSATD(d0.Add(d4), d1.Add(d5), d2.Add(d6), d3.Add(d7), d0.Sub(d4), d1.Sub(d5), d2.Sub(d6), d3.Sub(d7))
			if y+8 < h {
				s, l = s.Add(l), i32{}
			}
			i, j = i+16*as, j+16*bs
		}
	}
	var t, u [8]int32
	s.StoreArray(&t)
	l.StoreArray(&u)
	archsimd.ClearAVXUpperBits()
	return (t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7] + u[0] + u[1] + u[2] + u[3] + 1) >> 1
}

// diff16 returns the differences between 16 samples at p+i and q+j.
func diff16(p, q unsafe.Pointer, i, j int) i16 {
	return archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(p, i))).ExtendToUint16().BitsToInt16().
		Sub(archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(q, j))).ExtendToUint16().BitsToInt16())
}

// sumDiff has the weights for diff8.
var sumDiff = [32]int8{
	1, 1, 1, 1, 1, 1, 1, 1, 1, -1, 1, -1, 1, -1, 1, -1,
	1, 1, 1, 1, 1, 1, 1, 1, 1, -1, 1, -1, 1, -1, 1, -1,
}

// diff8 returns what p and q differ by in the sums and the differences of
// neighbors. The first half has 8 samples from p+i and q+j on, the second one
// those e and f after them.
func diff8(p, q unsafe.Pointer, i, j, e, f int, w archsimd.Int8x32) i16 {
	if uintptr(p)+uintptr(i) < 8 {
		// Never so, but it keeps the compiler from loading all lines before it
		// works on them: that takes more registers than there are, and saving
		// halves of registers is very slow.
		panic("pel: invalid block")
	}
	return two8(p, i, e).DotProductPairsSaturated(w).Sub(two8(q, j, f).DotProductPairsSaturated(w))
}

// satd16 takes over after two of three steps of the vertical transform, and
// returns the values whose sum is half that of the magnitudes.
func satd16(d0, d1, d2, d3, d4, d5, d6, d7 i16) i32 {
	d0, d1, d2, d3, d4, d5, d6, d7 = d0.Add(d4), d1.Add(d5), d2.Add(d6), d3.Add(d7), d0.Sub(d4), d1.Sub(d5), d2.Sub(d6), d3.Sub(d7)
	d0, d1 = fours(d0, d1)
	d2, d3 = fours(d2, d3)
	d4, d5 = fours(d4, d5)
	d6, d7 = fours(d6, d7)
	return halfSATD(d0, d1, d2, d3, d4, d5, d6, d7)
}

// fours does the step between samples at a distance of four.
func fours(a, b i16) (i16, i16) {
	l, h := a.AsInt64x4().InterleaveLoGrouped(b.AsInt64x4()).AsInt16x16(), a.AsInt64x4().InterleaveHiGrouped(b.AsInt64x4()).AsInt16x16()
	return l.Add(h), l.Sub(h)
}

// twos does the step between samples at a distance of two, and the last one:
// it makes a+b and a-b of neighbors, whose magnitudes add up to twice the
// larger one of a and b. It returns half of that in the even values, and other
// numbers in the odd ones.
func twos(a, b i16) i16 {
	x, y := a.AsInt32x8(), b.AsInt32x8()
	l, h := x.ConcatPermuteScalarsGrouped(0, 2, 4, 6, y).AsInt16x16(), x.ConcatPermuteScalarsGrouped(1, 3, 5, 7, y).AsInt16x16()
	s, t := l.Add(h).Abs(), l.Sub(h).Abs()
	return s.Max(s.AsInt32x8().ShiftAllRight(16).AsInt16x16()).Add(t.Max(t.AsInt32x8().ShiftAllRight(16).AsInt16x16()))
}

// halfSATD does the steps between samples at a distance of two and one, and
// returns the values whose sum is half that of the magnitudes.
func halfSATD(d0, d1, d2, d3, d4, d5, d6, d7 i16) i32 {
	return twos(d0, d1).Add(twos(d2, d3)).Add(twos(d4, d5).Add(twos(d6, d7))).AsInt32x8().And(archsimd.BroadcastInt32x8(0xFFFF))
}

func averageVector(dst []uint8, ds int, a []uint8, as int, b []uint8, bs int, w, h int) {
	if w == 4 {
		for y := range h {
			p, q := binary.LittleEndian.Uint32(a[y*as:]), binary.LittleEndian.Uint32(b[y*bs:])
			binary.LittleEndian.PutUint32(dst[y*ds:], p|q-(p^q)&0xFEFEFEFE>>1)
		}
		return
	}
	d, p, q := block(dst, ds, w, h), block(a, as, w, h), block(b, bs, w, h)
	x := 0
	for ; x+32 <= w; x += 32 {
		for i, j, k, y := x, x, x, 0; y < h; y++ {
			bytes32(p, i).Average(bytes32(q, j)).StoreArray((*[32]uint8)(unsafe.Add(d, k)))
			i, j, k = i+as, j+bs, k+ds
		}
	}
	if x+16 <= w {
		for i, j, k, y := x, x, x, 0; y < h; y += 2 {
			v := two16(p, i, as).Average(two16(q, j, bs))
			v.GetLo().StoreArray((*[16]uint8)(unsafe.Add(d, k)))
			v.GetHi().StoreArray((*[16]uint8)(unsafe.Add(d, k+ds)))
			i, j, k = i+2*as, j+2*bs, k+2*ds
		}
		x += 16
	}
	if x < w {
		for i, j, k, y := x, x, x, 0; y < h; y += 2 {
			v := two8(p, i, as).Average(two8(q, j, bs)).ReshapeToUint64s()
			*(*uint64)(unsafe.Add(d, k)) = v.GetLo().GetElem(0)
			*(*uint64)(unsafe.Add(d, k+ds)) = v.GetHi().GetElem(0)
			i, j, k = i+2*as, j+2*bs, k+2*ds
		}
	}
	archsimd.ClearAVXUpperBits()
}

func sseVector(a []uint8, as int, b []uint8, bs int, w, h int) int32 {
	if w < 8 || h <= 0 {
		return sseScalar(a, as, b, bs, w, h)
	}
	_, _ = a[(h-1)*as+w-1], b[(h-1)*bs+w-1]
	p, q := unsafe.Pointer(&a[0]), unsafe.Pointer(&b[0])
	var s i32
	x := 0
	for ; x+16 <= w; x += 16 {
		for i, j, y := x, x, 0; y < h; y++ {
			d := diff16(p, q, i, j)
			s = s.Add(d.DotProductPairs(d))
			i, j = i+as, j+bs
		}
	}
	if x+8 <= w {
		zero := archsimd.LoadInt8x32Array(&spread)
		for i, j, y := x, x, 0; y < h; y++ {
			// The first half has the samples, the second one zeros.
			d := one8(p, i).PermuteOrZeroGrouped(zero).AsInt16x16().Sub(one8(q, j).PermuteOrZeroGrouped(zero).AsInt16x16())
			s = s.Add(d.DotProductPairs(d))
			i, j = i+as, j+bs
		}
		x += 8
	}
	var t [8]int32
	s.StoreArray(&t)
	archsimd.ClearAVXUpperBits()
	sum := t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7]
	if x < w {
		sum += sseScalar(a[x:], as, b[x:], bs, w-x, h)
	}
	return sum
}

// spread makes 16 bits of the first 8 bytes.
var spread = [32]int8{
	0, -1, 1, -1, 2, -1, 3, -1, 4, -1, 5, -1, 6, -1, 7, -1,
	-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
}

func one8(p unsafe.Pointer, o int) u8 {
	return archsimd.BroadcastUint64x4(*(*uint64)(unsafe.Add(p, o))).ReshapeToUint8s()
}
