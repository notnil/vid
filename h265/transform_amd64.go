//go:build goexperiment.simd && amd64 && !nosimd

package h265

import "simd/archsimd"

func lanes8(p []int32) i32 { return archsimd.LoadInt32x8Array((*[8]int32)(p)) }

// pairs holds the odd rows of the transforms of 4 to 32 points two by two:
// pairs[lg-2][i*16+j] multiplies inputs 4i+1 and 4i+3 for output j.
var pairs = func() (t [4][8 * 16][16]int16) {
	for s := range t {
		n := 4 << s
		for i := range n / 4 {
			for j := range n / 2 {
				for l := range 8 {
					t[s][i*16+j][2*l] = int16(basis[(4*i+1)*32/n][j])
					if 4*i+3 < n {
						t[s][i*16+j][2*l+1] = int16(basis[(4*i+3)*32/n][j])
					}
				}
			}
		}
	}
	return t
}()

func inverseLanes(dst []int32, ds int, src []int32, ss, lg, last, shift int) {
	if !hasAVX2 {
		inverseLanesScalar(dst, ds, src, ss, lg, last, shift)
		return
	}
	n := 1 << lg
	low := archsimd.BroadcastInt32x8(0xffff)
	pair := func(a, b int) i16 {
		v := lanes8(src[a*ss:]).And(low)
		if b <= last {
			v = v.Or(lanes8(src[b*ss:]).ShiftAllLeft(16))
		}
		return v.AsInt16x16()
	}
	var bufs [2][16][8]int32
	e, o := &bufs[0], &bufs[1]
	{
		v := lanes8(src).ShiftAllLeft(6)
		w := v
		if n/2 <= last {
			h := lanes8(src[n/2*ss:]).ShiftAllLeft(6)
			v, w = v.Add(h), w.Sub(h)
		}
		v.StoreArray(&e[0])
		w.StoreArray(&e[1])
	}
	r, sh := archsimd.BroadcastInt32x8(1<<(shift-1)), archsimd.BroadcastUint32x8(uint32(shift))
	limit := laneLimit(shift)
	lo, hi := splat32(^limit), splat32(limit)
	for s := range min(lg-1, 4) {
		size := 4 << s
		step := n / size
		half := size / 2
		tab := &pairs[s]
		count := 0
		var in [8][16]int16
		for i := 0; i < size/4 && (4*i+1)*step <= last; i++ {
			pair((4*i+1)*step, (4*i+3)*step).StoreArray(&in[i&7])
			count++
		}
		switch {
		case count == 0:
			*o = [16][8]int32{}
		case count == 1:
			a := archsimd.LoadInt16x16Array(&in[0])
			for j := range half {
				a.DotProductPairs(archsimd.LoadInt16x16Array(&tab[j&15])).StoreArray(&o[j&15])
			}
		case count == 2:
			a, b := archsimd.LoadInt16x16Array(&in[0]), archsimd.LoadInt16x16Array(&in[1])
			for j := range half {
				j &= 15
				a.DotProductPairs(archsimd.LoadInt16x16Array(&tab[j])).Add(
					b.DotProductPairs(archsimd.LoadInt16x16Array(&tab[16+j]))).StoreArray(&o[j])
			}
		default:
			a, b := archsimd.LoadInt16x16Array(&in[0]), archsimd.LoadInt16x16Array(&in[1])
			c, d := archsimd.LoadInt16x16Array(&in[2]), archsimd.LoadInt16x16Array(&in[3])
			for j := range half {
				j &= 15
				v := a.DotProductPairs(archsimd.LoadInt16x16Array(&tab[j])).Add(
					b.DotProductPairs(archsimd.LoadInt16x16Array(&tab[16+j])))
				w := c.DotProductPairs(archsimd.LoadInt16x16Array(&tab[32+j])).Add(
					d.DotProductPairs(archsimd.LoadInt16x16Array(&tab[48+j])))
				v.Add(w).StoreArray(&o[j])
			}
			if count > 4 {
				a, b := archsimd.LoadInt16x16Array(&in[4]), archsimd.LoadInt16x16Array(&in[5])
				c, d := archsimd.LoadInt16x16Array(&in[6]), archsimd.LoadInt16x16Array(&in[7])
				for j := range half {
					j &= 15
					v := a.DotProductPairs(archsimd.LoadInt16x16Array(&tab[64+j])).Add(
						b.DotProductPairs(archsimd.LoadInt16x16Array(&tab[80+j])))
					w := c.DotProductPairs(archsimd.LoadInt16x16Array(&tab[96+j])).Add(
						d.DotProductPairs(archsimd.LoadInt16x16Array(&tab[112+j])))
					v.Add(w).Add(archsimd.LoadInt32x8Array(&o[j])).StoreArray(&o[j])
				}
			}
		}
		if size == n {
			for j := range half {
				a, b := archsimd.LoadInt32x8Array(&e[j&15]).Add(r), archsimd.LoadInt32x8Array(&o[j&15])
				a.Add(b).ShiftRight(sh).Max(lo).Min(hi).StoreArray((*[8]int32)(dst[j*ds:]))
				a.Sub(b).ShiftRight(sh).Max(lo).Min(hi).StoreArray((*[8]int32)(dst[(n-1-j)*ds:]))
			}
			break
		}
		for j := half - 1; j >= 0; j-- {
			a, b := archsimd.LoadInt32x8Array(&e[j&15]), archsimd.LoadInt32x8Array(&o[j&15])
			a.Add(b).StoreArray(&o[j&15])
			a.Sub(b).StoreArray(&o[(size-1-j)&15])
		}
		e, o = o, e
	}
	archsimd.ClearAVXUpperBits()
}

func turn8(dst *[64]int32, src []int32, stride int) {
	if !hasAVX2 {
		turn8Scalar(dst, src, stride)
		return
	}
	r0, r1, r2, r3 := lanes8(src), lanes8(src[stride:]), lanes8(src[2*stride:]), lanes8(src[3*stride:])
	r4, r5, r6, r7 := lanes8(src[4*stride:]), lanes8(src[5*stride:]), lanes8(src[6*stride:]), lanes8(src[7*stride:])
	a0, a1 := r0.InterleaveLoGrouped(r1).AsInt64x4(), r0.InterleaveHiGrouped(r1).AsInt64x4()
	a2, a3 := r2.InterleaveLoGrouped(r3).AsInt64x4(), r2.InterleaveHiGrouped(r3).AsInt64x4()
	a4, a5 := r4.InterleaveLoGrouped(r5).AsInt64x4(), r4.InterleaveHiGrouped(r5).AsInt64x4()
	a6, a7 := r6.InterleaveLoGrouped(r7).AsInt64x4(), r6.InterleaveHiGrouped(r7).AsInt64x4()
	b0, b1 := a0.InterleaveLoGrouped(a2).AsInt32x8(), a0.InterleaveHiGrouped(a2).AsInt32x8()
	b2, b3 := a1.InterleaveLoGrouped(a3).AsInt32x8(), a1.InterleaveHiGrouped(a3).AsInt32x8()
	b4, b5 := a4.InterleaveLoGrouped(a6).AsInt32x8(), a4.InterleaveHiGrouped(a6).AsInt32x8()
	b6, b7 := a5.InterleaveLoGrouped(a7).AsInt32x8(), a5.InterleaveHiGrouped(a7).AsInt32x8()
	b0.ConcatPermute128Scalars(0, 2, b4).StoreArray((*[8]int32)(dst[0:]))
	b1.ConcatPermute128Scalars(0, 2, b5).StoreArray((*[8]int32)(dst[8:]))
	b2.ConcatPermute128Scalars(0, 2, b6).StoreArray((*[8]int32)(dst[16:]))
	b3.ConcatPermute128Scalars(0, 2, b7).StoreArray((*[8]int32)(dst[24:]))
	b0.ConcatPermute128Scalars(1, 3, b4).StoreArray((*[8]int32)(dst[32:]))
	b1.ConcatPermute128Scalars(1, 3, b5).StoreArray((*[8]int32)(dst[40:]))
	b2.ConcatPermute128Scalars(1, 3, b6).StoreArray((*[8]int32)(dst[48:]))
	b3.ConcatPermute128Scalars(1, 3, b7).StoreArray((*[8]int32)(dst[56:]))
	archsimd.ClearAVXUpperBits()
}
