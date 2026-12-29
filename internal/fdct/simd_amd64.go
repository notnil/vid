//go:build goexperiment.simd && amd64 && !nosimd

package fdct

import "simd/archsimd"

var hasAVX2 = archsimd.X86.AVX2()

func forward(v *Lanes, lg, n int) {
	if !hasAVX2 {
		forwardScalar(v, lg, n)
		return
	}
	switch lg {
	case 1:
		forward2Vec(v)
	case 2:
		forward4Vec(v)
	case 3:
		forward8Vec(v)
	case 4:
		forward16Vec(v)
	case 5:
		forward32Vec(v)
	default:
		forward64Vec(v)
	}
	archsimd.ClearAVXUpperBits()
}

func inverse(v *Lanes, lg, n int) {
	if !hasAVX2 {
		inverseScalar(v, lg, n)
		return
	}
	switch lg {
	case 1:
		inverse2Vec(v)
	case 2:
		inverse4Vec(v)
	case 3:
		inverse8Vec(v)
	case 4:
		inverse16Vec(v)
	case 5:
		inverse32Vec(v)
	default:
		inverse64Vec(v)
	}
	archsimd.ClearAVXUpperBits()
}

// Turn transposes eight rows of eight values.
func Turn(out, in *[8][8]float32) {
	if !hasAVX2 {
		turnScalar(out, in)
		return
	}
	at := func(i int) archsimd.Int32x8 { return archsimd.LoadFloat32x8Array(&in[i]).ToBits().AsInt32x8() }
	r0, r1, r2, r3 := at(0), at(1), at(2), at(3)
	r4, r5, r6, r7 := at(4), at(5), at(6), at(7)
	a0, a1 := r0.InterleaveLoGrouped(r1).AsInt64x4(), r0.InterleaveHiGrouped(r1).AsInt64x4()
	a2, a3 := r2.InterleaveLoGrouped(r3).AsInt64x4(), r2.InterleaveHiGrouped(r3).AsInt64x4()
	a4, a5 := r4.InterleaveLoGrouped(r5).AsInt64x4(), r4.InterleaveHiGrouped(r5).AsInt64x4()
	a6, a7 := r6.InterleaveLoGrouped(r7).AsInt64x4(), r6.InterleaveHiGrouped(r7).AsInt64x4()
	b0, b1 := a0.InterleaveLoGrouped(a2), a0.InterleaveHiGrouped(a2)
	b2, b3 := a1.InterleaveLoGrouped(a3), a1.InterleaveHiGrouped(a3)
	b4, b5 := a4.InterleaveLoGrouped(a6), a4.InterleaveHiGrouped(a6)
	b6, b7 := a5.InterleaveLoGrouped(a7), a5.InterleaveHiGrouped(a7)
	put := func(i int, v archsimd.Int64x4) {
		v.AsUint32x8().BitsToFloat32().StoreArray(&out[i])
	}
	put(0, b0.ConcatPermute128Scalars(0, 2, b4))
	put(1, b1.ConcatPermute128Scalars(0, 2, b5))
	put(2, b2.ConcatPermute128Scalars(0, 2, b6))
	put(3, b3.ConcatPermute128Scalars(0, 2, b7))
	put(4, b0.ConcatPermute128Scalars(1, 3, b4))
	put(5, b1.ConcatPermute128Scalars(1, 3, b5))
	put(6, b2.ConcatPermute128Scalars(1, 3, b6))
	put(7, b3.ConcatPermute128Scalars(1, 3, b7))
	archsimd.ClearAVXUpperBits()
}

// Sine applies the sine transform of size 1<<lg, for lg from 2 to 4, to the
// first n lanes. Its bases start near zero and grow.
func Sine(v *Lanes, lg, n int) {
	if !hasAVX2 {
		sineScalar(v, lg, n)
		return
	}
	switch lg {
	case 2:
		sine4Vec(v)
	case 3:
		sine8Vec(v)
	default:
		sine16Vec(v)
	}
	archsimd.ClearAVXUpperBits()
}

// Residual subtracts the prediction of a block of w by h samples from the source
// and returns the energy of the difference. Each element of res has eight
// columns. The slices must reach 16 samples past the start of the last row.
func Residual(res []Lanes, src []uint8, ss int, pred []uint8, ps, w, h int) int32 {
	if w < 8 || !hasAVX2 {
		return residualScalar(res, src, ss, pred, ps, w, h)
	}
	load := func(p []uint8, o int) archsimd.Int16x16 {
		return archsimd.LoadUint8x16Array((*[16]uint8)(p[o:])).ExtendToUint16().BitsToInt16()
	}
	var s archsimd.Int32x8
	for x := 0; x < w; x += 16 {
		l, r := &res[x>>3], &res[min(x>>3+1, len(res)-1)]
		for y := range h {
			d := load(src, y*ss+x).Sub(load(pred, y*ps+x))
			lo, hi := d.GetLo().ExtendToInt32(), d.GetHi().ExtendToInt32()
			lo.ConvertToFloat32().StoreArray(&l[y&63])
			if w == 8 {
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

// Levels multiplies magnitudes and rounds. The number of coefficients is a
// multiple of eight.
func Levels(out []int32, co []float32, inv float32) {
	if !hasAVX2 {
		levelsScalar(out, co, inv)
		return
	}
	k, half := archsimd.BroadcastFloat32x8(inv), archsimd.BroadcastFloat32x8(0.5)
	out = out[:len(co)]
	for len(co) >= 8 {
		archsimd.LoadFloat32x8Array((*[8]float32)(co)).Abs().Mul(k).Add(half).ConvertToInt32().StoreArray((*[8]int32)(out))
		co, out = co[8:], out[8:]
	}
	archsimd.ClearAVXUpperBits()
}

func total(v archsimd.Int32x8) int32 {
	var t [8]int32
	v.StoreArray(&t)
	return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7]
}

// Norm returns the sum of the magnitudes. The number of coefficients is a
// multiple of sixteen.
func Norm(co []float32) float32 {
	if !hasAVX2 {
		return normScalar(co)
	}
	var a, b archsimd.Float32x8
	for len(co) >= 16 {
		a = a.Add(archsimd.LoadFloat32x8Array((*[8]float32)(co)).Abs())
		b = b.Add(archsimd.LoadFloat32x8Array((*[8]float32)(co[8:])).Abs())
		co = co[16:]
	}
	var t [8]float32
	a.Add(b).StoreArray(&t)
	archsimd.ClearAVXUpperBits()
	return sum8(&t)
}
