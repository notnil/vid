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
	size := 1 << lg
	in := *v
	for k := range size {
		row := &sines[lg-2][k]
		var sum archsimd.Float32x8
		for i := range size {
			sum = sum.Add(archsimd.LoadFloat32x8Array(&in[i&63]).Mul(archsimd.BroadcastFloat32x8(row[i&15])))
		}
		sum.StoreArray(&v[k&63])
	}
	archsimd.ClearAVXUpperBits()
}
