//go:build goexperiment.simd && amd64 && !nosimd

package scale

import (
	"simd/archsimd"
	"unsafe"
)

type (
	i16 = archsimd.Int16x16
	i32 = archsimd.Int32x8
)

var vector = archsimd.X86.AVX2()

// load returns 16 samples from p on.
func load[T uint8 | uint16](p unsafe.Pointer) i16 {
	var t T
	if unsafe.Sizeof(t) == 1 {
		return archsimd.LoadUint8x16Array((*[16]uint8)(p)).ExtendToUint16().BitsToInt16()
	}
	return archsimd.LoadUint16x16Array((*[16]uint16)(p)).BitsToInt16()
}

// shifts returns the operand to shift all numbers by n bits. ShiftAllRight with a
// variable moves it to a register with an old kind of instruction, which takes
// ages between those for 256 bits.
func shifts(n int) archsimd.Uint32x8 { return archsimd.BroadcastUint32x8(uint32(n)) }

// downVector is down for at least 16 samples. It returns how many it did.
func downVector[T uint8 | uint16](dst []int16, src []T, stride int, coef []int16, depth int) int {
	n := len(dst)
	// The rows that are in use must have n samples. That goes for all but the
	// last one, as there may be an even number only on paper.
	rows := len(coef)
	if coef[rows-1] == 0 {
		rows--
	}
	_ = src[(rows-1)*stride+n-1]
	var t T
	size := int(unsafe.Sizeof(t))
	base, out := unsafe.Pointer(&src[0]), unsafe.Pointer(&dst[0])
	bits := coefBits + depth - rowBits
	shift, round := shifts(bits), archsimd.BroadcastInt32x8(1<<(bits-1))
	x := 0
	for ; x+32 <= n; x += 32 {
		a, b, c, d := round, round, round, round
		for j := 0; j < len(coef); j += 2 {
			o := (j*stride + x) * size
			u := o
			if j+1 < rows {
				u += stride * size
			}
			f := archsimd.BroadcastInt32x8(int32(uint16(coef[j])) | int32(coef[j+1])<<16).AsInt16x16()
			p, q := load[T](unsafe.Add(base, o)), load[T](unsafe.Add(base, u))
			a = a.Add(p.InterleaveLoGrouped(q).DotProductPairs(f))
			b = b.Add(p.InterleaveHiGrouped(q).DotProductPairs(f))
			p, q = load[T](unsafe.Add(base, o+16*size)), load[T](unsafe.Add(base, u+16*size))
			c = c.Add(p.InterleaveLoGrouped(q).DotProductPairs(f))
			d = d.Add(p.InterleaveHiGrouped(q).DotProductPairs(f))
		}
		a.ShiftRight(shift).SaturateToInt16ConcatGrouped(b.ShiftRight(shift)).StoreArray((*[16]int16)(unsafe.Add(out, 2*x)))
		c.ShiftRight(shift).SaturateToInt16ConcatGrouped(d.ShiftRight(shift)).StoreArray((*[16]int16)(unsafe.Add(out, 2*x+32)))
	}
	for x < n {
		x = min(x, n-16) // the last ones may be done twice
		a, b := round, round
		for j := 0; j < len(coef); j += 2 {
			o := (j*stride + x) * size
			u := o
			if j+1 < rows {
				u += stride * size
			}
			f := archsimd.BroadcastInt32x8(int32(uint16(coef[j])) | int32(coef[j+1])<<16).AsInt16x16()
			p, q := load[T](unsafe.Add(base, o)), load[T](unsafe.Add(base, u))
			a = a.Add(p.InterleaveLoGrouped(q).DotProductPairs(f))
			b = b.Add(p.InterleaveHiGrouped(q).DotProductPairs(f))
		}
		a.ShiftRight(shift).SaturateToInt16ConcatGrouped(b.ShiftRight(shift)).StoreArray((*[16]int16)(unsafe.Add(out, 2*x)))
		x += 16
	}
	archsimd.ClearAVXUpperBits()
	return n
}

// low has the low bytes of numbers with 32 bits.
var low = [32]int8{
	0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
	0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
}

// acrossVector is across for groups of eight samples. It returns how many it
// did.
func acrossVector[T uint8 | uint16](dst []T, row []int16, a *axis, depth int) int {
	n := len(dst) &^ 7
	if n == 0 {
		return 0
	}
	var t T
	bytes := unsafe.Sizeof(t) == 1
	taps, at := a.taps, a.at[:n]
	_ = a.coef[n*taps-1]
	c := unsafe.Pointer(&a.coef[0])
	in, out := unsafe.Pointer(&row[0]), unsafe.Pointer(&dst[0])
	last := len(row) - taps
	bits := coefBits + rowBits - depth
	shift, round := shifts(bits), archsimd.BroadcastInt32x8(1<<(bits-1))
	zero, top := i32{}, archsimd.BroadcastInt32x8(1<<depth-1)
	pack := archsimd.LoadInt8x32Array(&low)
	for x := 0; x < n; x += 8 {
		p := (*[8]int32)(at[x:])
		if int(max(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7])) > last || p[0] < 0 {
			panic("scale: filter outside of the row")
		}
		o := unsafe.Add(c, 2*x*taps)
		s0 := two(in, o, p[0], p[4], taps)
		s1 := two(in, unsafe.Add(o, 4*taps), p[1], p[5], taps)
		s2 := two(in, unsafe.Add(o, 8*taps), p[2], p[6], taps)
		s3 := two(in, unsafe.Add(o, 12*taps), p[3], p[7], taps)
		v := s0.ConcatAddPairsGrouped(s1).ConcatAddPairsGrouped(s2.ConcatAddPairsGrouped(s3))
		v = v.Add(round).ShiftRight(shift).Max(zero).Min(top)
		if bytes {
			w := v.AsInt8x32().PermuteOrZeroGrouped(pack).AsInt32x8()
			*(*int64)(unsafe.Add(out, x)) = w.GetLo().InterleaveLo(w.GetHi()).AsInt64x2().GetElem(0)
		} else {
			v.GetLo().SaturateToInt16Concat(v.GetHi()).StoreArray((*[8]int16)(unsafe.Add(out, 2*x)))
		}
	}
	archsimd.ClearAVXUpperBits()
	return n
}

// two adds up the products for two positions, one in each half.
func two(in, c unsafe.Pointer, p, q int32, taps int) i32 {
	var s i32
	a, b := unsafe.Add(in, 2*int(p)), unsafe.Add(in, 2*int(q))
	for j := 0; j < taps; j += 8 {
		v := i16{}.SetLo(archsimd.LoadInt16x8Array((*[8]int16)(unsafe.Add(a, 2*j)))).SetHi(archsimd.LoadInt16x8Array((*[8]int16)(unsafe.Add(b, 2*j))))
		s = s.Add(v.DotProductPairs(archsimd.LoadInt16x16Array((*[16]int16)(unsafe.Add(c, 4*j)))))
	}
	return s
}
