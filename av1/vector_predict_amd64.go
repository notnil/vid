//go:build goexperiment.simd && amd64 && !nosimd

package av1

import (
	"simd/archsimd"
	"unsafe"
)

func smoothVector[T sample](dst []T, st int, e *edgeBuf, w, h int) {
	right, bottom := int32(e[edgeMid+w]), int32(e[edgeMid-h])
	weights := smWeights[h : 2*h]
	full := splat(256)
	for x := 0; x < w; x += 16 {
		top, u := load(e[:], edgeMid+1+x), load(smWeights[:], w+x)
		var line func(y int) i16
		if bytewise[T]() {
			side := full.Sub(u).Mul(splat(int16(right)))
			one, half := splat(1), archsimd.BroadcastUint16x16(128)
			line = func(y int) i16 {
				v := int32(weights[y])
				a := top.Mul(splat(int16(v))).Add(splat(int16((256 - v) * bottom)))
				b := u.Mul(splat(int16(e[edgeMid-1-y]))).Add(side)
				// Their mean, rounded down, still has room for rounding.
				m := a.ToBits().Average(b.ToBits()).Sub(a.Xor(b).And(one).ToBits())
				return m.Add(half).ShiftAllRight(8).BitsToInt16()
			}
		} else {
			inv, r := full.Sub(u), splat(int16(right))
			s0, s1 := inv.InterleaveLoGrouped(i16{}).DotProductPairs(r), inv.InterleaveHiGrouped(i16{}).DotProductPairs(r)
			t0, t1 := top.InterleaveLoGrouped(u), top.InterleaveHiGrouped(u)
			line = func(y int) i16 {
				v := int32(weights[y])
				k, base := splatPair(v, int32(e[edgeMid-1-y])), splat32((256-v)*bottom+256)
				a := t0.DotProductPairs(k).Add(s0).Add(base).ShiftAllRight(9)
				b := t1.DotProductPairs(k).Add(s1).Add(base).ShiftAllRight(9)
				return a.SaturateToInt16ConcatGrouped(b)
			}
		}
		for y := 0; y < h; y += 2 {
			store2(dst, y*st+x, (y+1)*st+x, line(y), line(y+1))
		}
	}
	archsimd.ClearAVXUpperBits()
}

func smoothVVector[T sample](dst []T, st int, e *edgeBuf, w, h int) {
	bottom := int32(e[edgeMid-h])
	weights := smWeights[h : 2*h]
	low := splat(int16(bottom))
	for x := 0; x < w; x += 16 {
		top := load(e[:], edgeMid+1+x)
		t0, t1 := top.InterleaveLoGrouped(low), top.InterleaveHiGrouped(low)
		line := func(y int) i16 {
			v := int32(weights[y])
			if bytewise[T]() {
				return top.Mul(splat(int16(v))).Add(splat(int16((256-v)*bottom + 128))).ToBits().ShiftAllRight(8).BitsToInt16()
			}
			k, r := splatPair(v, 256-v), splat32(128)
			a := t0.DotProductPairs(k).Add(r).ShiftAllRight(8)
			b := t1.DotProductPairs(k).Add(r).ShiftAllRight(8)
			return a.SaturateToInt16ConcatGrouped(b)
		}
		for y := 0; y < h; y += 2 {
			store2(dst, y*st+x, (y+1)*st+x, line(y), line(y+1))
		}
	}
	archsimd.ClearAVXUpperBits()
}

func smoothHVector[T sample](dst []T, st int, e *edgeBuf, w, h int) {
	right := int32(e[edgeMid+w])
	for x := 0; x < w; x += 16 {
		u := load(smWeights[:], w+x)
		inv := splat(256).Sub(u)
		t0, t1 := u.InterleaveLoGrouped(inv), u.InterleaveHiGrouped(inv)
		side := inv.Mul(splat(int16(right))).Add(splat(128))
		line := func(y int) i16 {
			l := int32(e[edgeMid-1-y])
			if bytewise[T]() {
				return u.Mul(splat(int16(l))).Add(side).ToBits().ShiftAllRight(8).BitsToInt16()
			}
			k, r := splatPair(l, right), splat32(128)
			a := t0.DotProductPairs(k).Add(r).ShiftAllRight(8)
			b := t1.DotProductPairs(k).Add(r).ShiftAllRight(8)
			return a.SaturateToInt16ConcatGrouped(b)
		}
		for y := 0; y < h; y += 2 {
			store2(dst, y*st+x, (y+1)*st+x, line(y), line(y+1))
		}
	}
	archsimd.ClearAVXUpperBits()
}

func paethVector[T sample](dst []T, st int, e *edgeBuf, w, h int) {
	tl := splat(int16(e[edgeMid]))
	for x := 0; x < w; x += 16 {
		t := load(e[:], edgeMid+1+x)
		dt := t.Sub(tl)
		dl := dt.Abs() // distance of the estimate from the left sample
		line := func(y int) i16 {
			l := splat(int16(e[edgeMid-1-y]))
			d := l.Sub(tl)
			da, dc := d.Abs(), dt.Add(d).Abs()
			// Left unless something is closer, then top unless the corner is.
			corner := da.Greater(dc).ToInt16x16()
			other := dl.Greater(da.Min(dc)).ToInt16x16()
			return choose(other, choose(corner, tl, t), l)
		}
		for y := 0; y < h; y += 2 {
			store2(dst, y*st+x, (y+1)*st+x, line(y), line(y+1))
		}
	}
	archsimd.ClearAVXUpperBits()
}

// choose picks a where m is all ones and b where it is zero.
func choose(m, a, b i16) i16 { return a.And(m).Or(b.AndNot(m)) }

// recursiveTaps has the filters for two inputs at a time, for all outputs.
var recursiveTaps = func() (t [len(filterIntraTaps)][4][16]int16) {
	for set := range t {
		for k := range 7 {
			for i := range 8 {
				t[set][k>>1][2*i+k&1] = int16(filterIntraTaps[set][i+8*k])
			}
		}
	}
	return t
}()

func recursiveVector[T sample](dst []T, st int, e *edgeBuf, w, h, set int, maxv int32) {
	f := &recursiveTaps[set]
	f0, f1, f2, f3 := words(&f[0]), words(&f[1]), words(&f[2]), words(&f[3])
	r, top := splat32(8), splat(int16(maxv))
	for y := 0; y < h; y += 2 {
		above := dst[max(y-1, 0)*st:]
		corner := int32(e[edgeMid-y])
		p5, p6 := int32(e[edgeMid-1-y]), int32(e[edgeMid-2-y])
		for x := 0; x < w; x += 4 {
			var p1, p2, p3, p4 int32
			if y == 0 {
				s := (*[4]uint16)(e[edgeMid+1+x:])
				p1, p2, p3, p4 = int32(s[0]), int32(s[1]), int32(s[2]), int32(s[3])
			} else {
				s := (*[4]T)(above[x:])
				p1, p2, p3, p4 = int32(s[0]), int32(s[1]), int32(s[2]), int32(s[3])
			}
			v := splatPair(corner, p1).DotProductPairs(f0).Add(splatPair(p2, p3).DotProductPairs(f1)).
				Add(splatPair(p4, p5).DotProductPairs(f2)).Add(splatPair(p6, 0).DotProductPairs(f3)).
				Add(r).ShiftAllRight(4)
			c := clamp(v.SaturateToInt16ConcatGrouped(v), top)
			a, b := (*[4]T)(dst[y*st+x:]), (*[4]T)(dst[(y+1)*st+x:])
			if bytewise[T]() {
				var t [8]uint32
				c.AsUint8x32().PermuteOrZeroGrouped(mask(&packLo)).ReshapeToUint32s().StoreArray(&t)
				*(*uint32)(unsafe.Pointer(a)), *(*uint32)(unsafe.Pointer(b)) = t[0], t[4]
			} else {
				var t [4]uint64
				c.AsUint64x4().StoreArray(&t)
				*(*uint64)(unsafe.Pointer(a)), *(*uint64)(unsafe.Pointer(b)) = t[0], t[2]
			}
			corner, p5, p6 = p4, int32(a[3]), int32(b[3])
		}
	}
	archsimd.ClearAVXUpperBits()
}

func slantVector[T sample](dst []T, st, w, h int, side []uint16, zero, last, pos, step, up int) {
	r := splat(32)
	if up != 0 {
		even := splat32(0xFFFF)
		line := func(y int) i16 {
			p := pos + y*step
			f := p & 0x3e
			v := load(side, zero+min(max(p>>6, -zero), last)).AsInt32x8()
			a, b := v.And(even).AsInt16x16(), v.ToBits().ShiftAllRight(16).AsInt16x16()
			v = a.Mul(splat(int16(64 - f))).Add(b.Mul(splat(int16(f)))).Add(r).ToBits().ShiftAllRight(6).AsInt32x8()
			return swapMiddle(v.SaturateToInt16ConcatGrouped(v))
		}
		for y := 0; y < h; y += 2 {
			store2(dst, y*st, (y+1)*st, line(y), line(y+1))
		}
		archsimd.ClearAVXUpperBits()
		return
	}
	line := func(y, x int) i16 {
		p := pos + y*step
		f := p & 0x3e
		o := zero + min(max(p>>6, -zero), last) + x
		a, b := load(side, o), load(side, o+1)
		return a.Mul(splat(int16(64 - f))).Add(b.Mul(splat(int16(f)))).Add(r).ToBits().ShiftAllRight(6).BitsToInt16()
	}
	for x := 0; x < w; x += 16 {
		for y := 0; y < h; y += 2 {
			store2(dst, y*st+x, (y+1)*st+x, line(y, x), line(y+1, x))
		}
	}
	archsimd.ClearAVXUpperBits()
}

// transposeVector reads 16 columns at a time, which is within the space that
// all callers have.
func transposeVector[T sample](dst []T, st int, src []T, ss, w, h int) {
	if h < 8 {
		transpose(dst, st, src, ss, w, h)
		return
	}
	for y := 0; y < h; y += 8 {
		for x := 0; x < w; x += 16 {
			at := func(i int) i16 { return load8x2(src, (x+i)*ss+y, (x+8+i)*ss+y) }
			r0, r1, r2, r3, r4, r5, r6, r7 := turn8x8(at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7))
			o := y*st + x
			store2(dst, o, o+st, r0, r1)
			store2(dst, o+2*st, o+3*st, r2, r3)
			store2(dst, o+4*st, o+5*st, r4, r5)
			store2(dst, o+6*st, o+7*st, r6, r7)
		}
	}
	archsimd.ClearAVXUpperBits()
}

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

// slide has ones before its middle.
var slide = func() (t [32]int16) {
	for i := range 16 {
		t[i] = -1
	}
	return t
}()

func chooseVector[T sample](dst []T, st int, src []T, ss, w, h, pos, step, up int) {
	for y := range h {
		n := before(pos+y*step, w, up)
		for x := 0; x < n; x += 16 {
			m := load(slide[:], 16-min(n-x, 16))
			o := y*st + x
			v := choose(m, load(src, y*ss+x), load(dst, o))
			put(dst, o, 0, 16, v)
		}
	}
	archsimd.ClearAVXUpperBits()
}

func addACVector[T sample](dst []T, st int, ac []int16, w, h int, alpha, maxv int32) {
	dc, top := splat(int16(dst[0])), splat(int16(maxv))
	a, k := splat(int16(alpha)), splatPair(abs32(alpha), 32)
	one := splat(1)
	for i := 0; i < w*h; i += 16 {
		v := load(ac, i)
		if bytewise[T]() {
			v = v.Mul(a)
			v = v.Abs().Add(splat(32)).ShiftAllRight(6).MulSign(v)
		} else {
			u := v.Abs()
			lo := u.InterleaveLoGrouped(one).DotProductPairs(k).ShiftAllRight(6)
			hi := u.InterleaveHiGrouped(one).DotProductPairs(k).ShiftAllRight(6)
			v = lo.SaturateToInt16ConcatGrouped(hi).MulSign(v).MulSign(a)
		}
		put(dst, i/w*st+i&(w-1), st, w, clamp(v.Add(dc), top))
	}
	archsimd.ClearAVXUpperBits()
}

func paletteVector[T sample](dst []T, st int, index []uint8, w, h int, colors *[8]T) {
	var table u8
	scale, base := splat(1), splat(-256) // the upper byte of each lane is zero
	if bytewise[T]() {
		table = archsimd.BroadcastUint64x4(*(*uint64)(unsafe.Pointer(colors))).AsUint8x32()
	} else {
		var t [16]uint16
		for i, v := range colors {
			t[i], t[i+8] = uint16(v), uint16(v)
		}
		table = archsimd.LoadUint16x16Array(&t).ReshapeToUint8s()
		scale, base = splat(0x0202), splat(0x0100)
	}
	for i := 0; i < w*h; i += 16 {
		v := table.PermuteOrZeroGrouped(load(index, i).Mul(scale).Add(base).AsInt8x32()).AsInt16x16()
		put(dst, i/w*st+i&(w-1), st, w, v)
	}
	archsimd.ClearAVXUpperBits()
}
