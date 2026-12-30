//go:build goexperiment.simd && amd64 && !nosimd

package av1

import "simd/archsimd"

func inverseVector(v *lanes, kind, lg, n int, low bool, limit int32) {
	size := 1 << lg
	if kind == kindIdentity {
		mul, round := splat32(1697), splat32(2048)
		half := splat32(1024)
		for i := range v[:size&127] {
			x := archsimd.LoadInt32x8Array(&v[i])
			switch lg {
			case 2:
				x = x.Add(x.Mul(mul).Add(round).ShiftAllRight(12))
			case 3:
				x = x.Add(x)
			case 4:
				x = x.Add(x).Add(x.Mul(mul).Add(half).ShiftAllRight(11))
			default:
				x = x.ShiftAllLeft(2)
			}
			x.StoreArray(&v[i])
		}
		archsimd.ClearAVXUpperBits()
		return
	}
	lo, hi := splat32(^limit), splat32(limit)
	if kind != kindDCT {
		switch lg {
		case 2:
			iadst4Vec(v)
		case 3:
			iadst8Vec(v, lo, hi)
		default:
			iadst16Vec(v, lo, hi)
		}
		if kind == kindFlip {
			for i := range size / 2 {
				a, b := archsimd.LoadInt32x8Array(&v[i&63]), archsimd.LoadInt32x8Array(&v[(size-1-i)&63])
				b.StoreArray(&v[i&63])
				a.StoreArray(&v[(size-1-i)&63])
			}
		}
		archsimd.ClearAVXUpperBits()
		return
	}
	switch lg {
	case 2:
		idct4Vec(v, lo, hi)
	case 3:
		idct8Vec(v, lo, hi)
	case 4:
		if low {
			idct16lowVec(v, lo, hi)
		} else {
			idct16Vec(v, lo, hi)
		}
	case 5:
		if low {
			idct32lowVec(v, lo, hi)
		} else {
			idct32Vec(v, lo, hi)
		}
	default:
		if low {
			idct64lowVec(v, lo, hi)
		} else {
			idct64Vec(v, lo, hi)
		}
	}
	archsimd.ClearAVXUpperBits()
}

func iadst4Vec(v *lanes) {
	a, b := archsimd.LoadInt32x8Array(&v[0]), archsimd.LoadInt32x8Array(&v[1])
	c, d := archsimd.LoadInt32x8Array(&v[2]), archsimd.LoadInt32x8Array(&v[3])
	k1321, k3803 := splat32(1321), splat32(3803-4096)
	k2482, k3344 := splat32(2482-4096), splat32(3344-4096)
	r := splat32(2048)
	bk := b.Mul(k3344)
	o0 := a.Mul(k1321).Add(c.Mul(k3803)).Add(d.Mul(k2482)).Add(bk).Add(r).ShiftAllRight(12).Add(c).Add(d).Add(b)
	o1 := a.Mul(k2482).Sub(c.Mul(k1321)).Sub(d.Mul(k3803)).Add(bk).Add(r).ShiftAllRight(12).Add(a).Sub(d).Add(b)
	o2 := a.Sub(c).Add(d).Mul(splat32(209)).Add(splat32(128)).ShiftAllRight(8)
	o3 := a.Mul(k3803).Add(c.Mul(k2482)).Sub(d.Mul(k1321)).Sub(bk).Add(r).ShiftAllRight(12).Add(a).Add(c).Sub(b)
	o0.StoreArray(&v[0])
	o1.StoreArray(&v[1])
	o2.StoreArray(&v[2])
	o3.StoreArray(&v[3])
}

func turn8Vector(in, out *[8][8]int32, round int32, shift uint8, limit int32) {
	rnd, sh := splat32(round), count32(int(shift))
	lo, hi := splat32(^limit), splat32(limit)
	at := func(i int) i32 {
		return archsimd.LoadInt32x8Array(&in[i]).Add(rnd).ShiftRight(sh).Max(lo).Min(hi)
	}
	r0, r1, r2, r3 := at(0), at(1), at(2), at(3)
	r4, r5, r6, r7 := at(4), at(5), at(6), at(7)
	a0, a1 := r0.InterleaveLoGrouped(r1).AsInt64x4(), r0.InterleaveHiGrouped(r1).AsInt64x4()
	a2, a3 := r2.InterleaveLoGrouped(r3).AsInt64x4(), r2.InterleaveHiGrouped(r3).AsInt64x4()
	a4, a5 := r4.InterleaveLoGrouped(r5).AsInt64x4(), r4.InterleaveHiGrouped(r5).AsInt64x4()
	a6, a7 := r6.InterleaveLoGrouped(r7).AsInt64x4(), r6.InterleaveHiGrouped(r7).AsInt64x4()
	b0, b1 := a0.InterleaveLoGrouped(a2).AsInt32x8(), a0.InterleaveHiGrouped(a2).AsInt32x8()
	b2, b3 := a1.InterleaveLoGrouped(a3).AsInt32x8(), a1.InterleaveHiGrouped(a3).AsInt32x8()
	b4, b5 := a4.InterleaveLoGrouped(a6).AsInt32x8(), a4.InterleaveHiGrouped(a6).AsInt32x8()
	b6, b7 := a5.InterleaveLoGrouped(a7).AsInt32x8(), a5.InterleaveHiGrouped(a7).AsInt32x8()
	b0.ConcatPermute128Scalars(0, 2, b4).StoreArray(&out[0])
	b1.ConcatPermute128Scalars(0, 2, b5).StoreArray(&out[1])
	b2.ConcatPermute128Scalars(0, 2, b6).StoreArray(&out[2])
	b3.ConcatPermute128Scalars(0, 2, b7).StoreArray(&out[3])
	b0.ConcatPermute128Scalars(1, 3, b4).StoreArray(&out[4])
	b1.ConcatPermute128Scalars(1, 3, b5).StoreArray(&out[5])
	b2.ConcatPermute128Scalars(1, 3, b6).StoreArray(&out[6])
	b3.ConcatPermute128Scalars(1, 3, b7).StoreArray(&out[7])
	archsimd.ClearAVXUpperBits()
}

func addResidueVector[T sample](dst []T, st, w, h int, c *[8]lanes, maxv int32) {
	r, top := splat32(8), splat(int16(maxv))
	d := span(dst, 0, st, w, h)
	switch w {
	case 4:
		v := &c[0]
		at := func(y int) i32 { return archsimd.LoadInt32x8Array(&v[y&63]).Add(r).ShiftAllRight(4) }
		for y := 0; y < h; y += 4 {
			a := at(y).SaturateToInt16ConcatGrouped(at(y + 1))
			b := at(y + 2).SaturateToInt16ConcatGrouped(at(y + 3))
			o := y * st
			store4x4At[T](d, o, st, clamp(load4x4At[T](d, o, st).AddSaturated(a.ConcatPermute128Scalars(0, 2, b)), top))
		}
	case 8:
		v := &c[0]
		at := func(y int) i32 { return archsimd.LoadInt32x8Array(&v[y&63]).Add(r).ShiftAllRight(4) }
		for y := 0; y < h; y += 2 {
			a := swapMiddle(at(y).SaturateToInt16ConcatGrouped(at(y + 1)))
			o := y * st
			store8x2At[T](d, o, o+st, clamp(load8x2At[T](d, o, o+st).AddSaturated(a), top))
		}
	default:
		for x := 0; x < w; x += 16 {
			a, b := &c[x>>3&7], &c[(x>>3+1)&7]
			line := func(y int) i16 {
				u := archsimd.LoadInt32x8Array(&a[y&63]).Add(r).ShiftAllRight(4)
				v := archsimd.LoadInt32x8Array(&b[y&63]).Add(r).ShiftAllRight(4)
				return clamp(loadAt[T](d, y*st+x).AddSaturated(swapMiddle(u.SaturateToInt16ConcatGrouped(v))), top)
			}
			for y := 0; y < h; y += 2 {
				store2At[T](d, y*st+x, (y+1)*st+x, line(y), line(y+1))
			}
		}
	}
	archsimd.ClearAVXUpperBits()
}

func addFlatVector[T sample](dst []T, st, w, h int, v, maxv int32) {
	add, top := splat(int16(min(max(v, -32768), 32767))), splat(int16(maxv))
	d := span(dst, 0, st, w, h)
	switch w {
	case 4:
		for o := 0; o < h*st; o += 4 * st {
			store4x4At[T](d, o, st, clamp(load4x4At[T](d, o, st).AddSaturated(add), top))
		}
	case 8:
		for o := 0; o < h*st; o += 2 * st {
			store8x2At[T](d, o, o+st, clamp(load8x2At[T](d, o, o+st).AddSaturated(add), top))
		}
	default:
		for x := 0; x < w; x += 16 {
			for o := x; o < h*st; o += 2 * st {
				store2At[T](d, o, o+st, clamp(loadAt[T](d, o).AddSaturated(add), top), clamp(loadAt[T](d, o+st).AddSaturated(add), top))
			}
		}
	}
	archsimd.ClearAVXUpperBits()
}
