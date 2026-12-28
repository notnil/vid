//go:build goexperiment.simd && amd64 && !nosimd

package h265

import (
	"simd/archsimd"
	"unsafe"

	"github.com/notnil/vid/internal/fdct"
)

func vectorizeEnc(k *encKernels) {
	if !hasAVX2 {
		return
	}
	k.sad = sadVector
	k.satd = satdVector
	k.average = averageVector
	k.residual = residualVector
	k.levels = levelsVector
	k.half = halfVector
	k.sort = sortVector
}

// twoRows loads 16 samples of two lines.
func twoRows(p []uint8, o, stride int) u8 {
	_, _ = p[o+15], p[o+stride+15]
	return u8{}.SetLo(archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(&p[o])))).
		SetHi(archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(&p[o+stride]))))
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
			s = s.Add(twoRows(a, y*as+x, as).SumOf8AbsDiff(twoRows(b, y*bs+x, bs)))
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

func satdVector(a []uint8, as int, b []uint8, bs int, w, h int) int32 {
	if min(w, h) == 4 {
		return satdScalar(a, as, b, bs, w, h)
	}
	one := splat(1)
	sum := int32(0)
	for x := 0; x < w; x += 16 {
		var s i32
		for y := 0; y < h; y += 8 {
			p, q := a[y*as+x:], b[y*bs+x:]
			d := func(i int) i16 { return load(p, i*as).Sub(load(q, i*bs)) }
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
	for ; x < w; x += 16 {
		for y := 0; y < h; y += 2 {
			v := twoRows(a, y*as+x, as).Average(twoRows(b, y*bs+x, bs))
			if x+16 <= w {
				v.GetLo().StoreArray((*[16]uint8)(dst[y*ds+x:]))
				v.GetHi().StoreArray((*[16]uint8)(dst[(y+1)*ds+x:]))
				continue
			}
			var t [4]uint64
			v.ReshapeToUint64s().StoreArray(&t)
			*(*uint64)(unsafe.Pointer((*[8]uint8)(dst[y*ds+x:]))) = t[0]
			*(*uint64)(unsafe.Pointer((*[8]uint8)(dst[(y+1)*ds+x:]))) = t[2]
		}
	}
	archsimd.ClearAVXUpperBits()
}

func residualVector(res *[4]fdct.Lanes, src []uint8, ss int, pred []uint8, ps, n int) int32 {
	if n < 8 {
		return residualScalar(res, src, ss, pred, ps, n)
	}
	var s i32
	for x := 0; x < n; x += 16 {
		l, r := &res[x>>3&3], &res[(x>>3+1)&3]
		for y := range n {
			d := load(src, y*ss+x).Sub(load(pred, y*ps+x))
			lo, hi := d.GetLo().ExtendToInt32(), d.GetHi().ExtendToInt32()
			lo.ConvertToFloat32().StoreArray(&l[y&63])
			if n == 8 {
				s = s.Add(lo.Mul(lo))
				continue
			}
			hi.ConvertToFloat32().StoreArray(&r[y&63])
			s = s.Add(d.DotProductPairs(d))
		}
	}
	sum := total(s)
	archsimd.ClearAVXUpperBits()
	return sum
}

func total(v i32) int32 {
	var t [8]int32
	v.StoreArray(&t)
	return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7]
}

func levelsVector(out []int32, co []float32, inv float32) {
	k, half := archsimd.BroadcastFloat32x8(inv), archsimd.BroadcastFloat32x8(0.5)
	out = out[:len(co)]
	for len(co) >= 8 {
		archsimd.LoadFloat32x8Array((*[8]float32)(co)).Abs().Mul(k).Add(half).ConvertToInt32().StoreArray((*[8]int32)(out))
		co, out = co[8:], out[8:]
	}
	archsimd.ClearAVXUpperBits()
}

func halfVector(right, below, both, p []uint8, o, stride, n int) {
	const chunk = 128
	var t [chunk + 32]int16 // the vertical filter, from three samples to the left
	taps := &lumaWords[2]
	four, eleven, forty, round := splat(4), splat(11), splat(40), splat(32)
	tap := func(q, d int) i16 {
		at := func(k int) i16 { return load(p, q+k*d) }
		return at(0).Add(at(1)).Mul(forty).Add(at(-2).Add(at(3)).Mul(four)).
			Sub(at(-1).Add(at(2)).Mul(eleven)).Sub(at(-3).Add(at(4)))
	}
	pack := func(v i16) i16 { return clamp(v.Add(round).ShiftAllRight(6), splat(255)) }
	for x := 0; x < n; x += chunk {
		m := min(chunk, n-x)
		for i := 0; i < m+7; i += 16 {
			tap(o+x+i-3, stride).StoreArray((*[16]int16)(t[i:]))
		}
		for i := 0; i < m; i += 16 {
			var a, b i32
			for k := range 4 {
				c := words(&taps[k])
				a = a.Add(words((*[16]int16)(t[i+2*k:])).DotProductPairs(c))
				b = b.Add(words((*[16]int16)(t[i+2*k+1:])).DotProductPairs(c))
			}
			r := splat32(2048)
			a, b = a.Add(r).ShiftAllRight(12), b.Add(r).ShiftAllRight(12)
			w := clamp(a.And(splat32(0xFFFF)).Or(b.ShiftAllLeft(16)).AsInt16x16(), splat(255))
			h, v := pack(tap(o+x+i, 1)), pack(words((*[16]int16)(t[i+3:])))
			hv, ww := join(h, v), join(w, w)
			if m-i >= 16 {
				hv.GetLo().StoreArray((*[16]uint8)(right[x+i:]))
				hv.GetHi().StoreArray((*[16]uint8)(below[x+i:]))
				ww.GetLo().StoreArray((*[16]uint8)(both[x+i:]))
				continue
			}
			var s, u [32]uint8
			hv.StoreArray(&s)
			ww.StoreArray(&u)
			copy(right[x+i:x+m], s[:16])
			copy(below[x+i:x+m], s[16:])
			copy(both[x+i:x+m], u[:16])
		}
	}
	archsimd.ClearAVXUpperBits()
}

func sortVector(t *[5]tally, src []uint8, ss int, p []uint8, o, stride, d, w, h int) {
	one := splat(1)
	x := 0
	for ; x+16 <= w; x += 16 {
		var n0, n1, n3, n4, s0, s1, s3, s4, all i32
		for y := range h {
			q := o + y*stride + x
			v, a, b := load(p, q), load(p, q-d), load(p, q+d)
			// A true comparison is minus one.
			k := below(v, a).Sub(below(a, v)).Add(below(v, b)).Sub(below(b, v))
			e := load(src, y*ss+x).Sub(v)
			m0, m1 := k.Equal(splat(-2)).ToInt16x16(), k.Equal(splat(-1)).ToInt16x16()
			m3, m4 := k.Equal(one).ToInt16x16(), k.Equal(splat(2)).ToInt16x16()
			n0, n1 = n0.Sub(m0.DotProductPairs(one)), n1.Sub(m1.DotProductPairs(one))
			n3, n4 = n3.Sub(m3.DotProductPairs(one)), n4.Sub(m4.DotProductPairs(one))
			s0, s1 = s0.Sub(m0.DotProductPairs(e)), s1.Sub(m1.DotProductPairs(e))
			s3, s4 = s3.Sub(m3.DotProductPairs(e)), s4.Sub(m4.DotProductPairs(e))
			all = all.Add(e.DotProductPairs(one))
		}
		k := [5]tally{{total(n0), total(s0)}, {total(n1), total(s1)}, {}, {total(n3), total(s3)}, {total(n4), total(s4)}}
		k[2] = tally{16 * int32(h), total(all)}
		for _, i := range [4]int{0, 1, 3, 4} {
			k[2].n -= k[i].n
			k[2].sum -= k[i].sum
		}
		for i := range t {
			t[i].n += k[i].n
			t[i].sum += k[i].sum
		}
	}
	archsimd.ClearAVXUpperBits()
	if x < w {
		sortScalar(t, src[x:], ss, p, o+x, stride, d, w-x, h)
	}
}
