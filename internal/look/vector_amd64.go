//go:build goexperiment.simd && amd64 && !nosimd

package look

import (
	"encoding/binary"
	"simd/archsimd"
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
	k.Average = averageVector
	k.Shrink = shrinkVector
	k.Variance = varianceVector
}

func bytesAt(p []uint8, o int) *[16]uint8 { return (*[16]uint8)(p[o:]) }

func widen(p *[16]uint8) i16 { return archsimd.LoadUint8x16Array(p).ExtendToUint16().BitsToInt16() }

func splat(v int16) i16 { return archsimd.BroadcastInt16x16(v) }

// packLo puts the low bytes of the lanes in front, in both halves.
var packLo = [32]int8{0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1,
	0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1}

// twoRows loads two rows of 16 bytes.
func twoRows(a, b *[16]uint8) u8 {
	return u8{}.SetLo(archsimd.LoadUint8x16Array(a)).SetHi(archsimd.LoadUint8x16Array(b))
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

// satdRows returns half of the sums of the transformed differences, over the
// columns of the registers. The last step of the transform turns a and b into
// their sum and difference, whose absolute values add up to twice the larger
// one of |a| and |b|.
func satdRows(a, b, c, d i16) i16 {
	a, b, c, d = turn4(butterfly(a, b, c, d))
	s, t, u, v := a.Add(b), a.Sub(b), c.Add(d), c.Sub(d)
	return s.Abs().Max(u.Abs()).Add(t.Abs().Max(v.Abs()))
}

func sadVector(src *Rows, ref []uint8, stride int) (l, r int32) {
	var t [4]uint64
	d := func(y int) archsimd.Uint64x4 {
		s := archsimd.LoadUint8x32Array((*[32]uint8)(src[16*y:]))
		return s.SumOf8AbsDiff(twoRows(bytesAt(ref, y*stride), bytesAt(ref, (y+1)*stride)))
	}
	d(0).Add(d(2)).Add(d(4)).Add(d(6)).StoreArray(&t)
	archsimd.ClearAVXUpperBits()
	return int32(t[0] + t[2]), int32(t[1] + t[3])
}

func satdVector(src *Rows, ref []uint8, stride int) (l, r int32) {
	d := func(y int) i16 { return widen(bytesAt(src[:], 16*y)).Sub(widen(bytesAt(ref, y*stride))) }
	s := satdRows(d(0), d(1), d(2), d(3)).Add(satdRows(d(4), d(5), d(6), d(7))).DotProductPairs(splat(1))
	var t [8]int32
	s.StoreArray(&t)
	archsimd.ClearAVXUpperBits()
	return t[0] + t[1] + t[2] + t[3], t[4] + t[5] + t[6] + t[7]
}

func averageVector(dst *Rows, a []uint8, as int, b []uint8, bs int) {
	for y := 0; y < 8; y += 2 {
		twoRows(bytesAt(a, y*as), bytesAt(a, (y+1)*as)).Average(twoRows(bytesAt(b, y*bs), bytesAt(b, (y+1)*bs))).
			StoreArray((*[32]uint8)(dst[16*y:]))
	}
	archsimd.ClearAVXUpperBits()
}

func shrinkVector(dst, a, b []uint8) {
	x := 0
	for ; x+16 <= len(dst); x += 16 {
		v := archsimd.LoadUint8x32Array((*[32]uint8)(a[2*x:])).Average(archsimd.LoadUint8x32Array((*[32]uint8)(b[2*x:]))).AsUint16x16()
		v = v.And(splat(255).ToBits()).Average(v.ShiftAllRight(8))
		var t [4]uint64
		v.ReshapeToUint8s().PermuteOrZeroGrouped(archsimd.LoadInt8x32Array(&packLo)).ReshapeToUint64s().StoreArray(&t)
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
