//go:build goexperiment.simd && amd64 && !nosimd

package vp9

import (
	"simd/archsimd"
	"unsafe"
)

// Samples of eight bits are filtered as bytes, 32 lines at once. For edges
// that go across they are in order. Otherwise, the even bytes hold the lines
// of the first two runs and the odd ones those of the others, if any.

func apart8(a, b u8) u8 { return a.SubSaturated(b).Or(b.SubSaturated(a)) }

func choose8(m, a, b u8) u8 { return a.And(m).Or(b.AndNot(m)) }

func isZero8(v u8) u8 { return v.Equal(u8{}).ToInt8x32().ToBits() }

// halfOf returns the even (0) or the odd (1) bytes, and addHalf is its reverse.
func halfOf(v *u8, h int) i16 {
	w := v.AsUint16x16()
	if h == 0 {
		return w.And(archsimd.BroadcastUint16x16(0xff)).BitsToInt16()
	}
	return w.ShiftAllRight(8).BitsToInt16()
}

func addHalf(to *u8, h int, v i16) {
	if h == 0 {
		*to = v.AsUint8x32()
	} else {
		*to = to.Or(v.ShiftAllLeft(8).AsUint8x32())
	}
}

func shr(v i16, n uint64) i16 { return v.ToBits().ShiftAllRight(n).AsInt16x16() }

// fieldOf finds the numbers of a run for each byte. The first index is one of
// the orders below, and the second the place in a run.
var fieldOf = func() (t [5][4][32]int8) {
	for f := range 4 {
		for k := range 32 {
			lane, odd := k>>4, k&1
			t[inOrder][f][k] = int8(4*(k>>3) + f)
			t[inOrderTwice][f][k] = int8(4*(k>>3&1) + f)
			t[woven][f][k] = int8(4*(lane+2*odd) + f)
			t[wovenTwice][f][k] = int8(4*lane + f)
			t[single][f][k] = int8(4*lane + f)
			if odd > 0 {
				t[single][f][k] = -1
			}
		}
	}
	return
}()

// The orders of lines: four runs, two runs for two planes, and two runs.
const (
	inOrder = iota
	inOrderTwice
	woven
	wovenTwice
	single
)

// filterLines filters the samples across an edge. v[7] and v[8] are next to
// it. It returns how many samples on each side of the edge may have changed.
// Without wide only eight samples are known.
func filterLines(v *[16]u8, runs *[4]run, order, halves int, wide bool) int {
	p3, p2, p1, p0, q0, q1, q2, q3 := v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11]
	r := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(runs)))
	all := u8{}.SetLo(r).SetHi(r)
	fields := &fieldOf[order]
	field := func(i int) u8 { return all.PermuteOrZeroGrouped(mask(&fields[i&3])) }
	width := field(0)
	near := apart8(p1, p0).Max(apart8(q1, q0))
	step := apart8(p0, q0)
	half := apart8(p1, q1).AsUint16x16().ShiftAllRight(1).ReshapeToUint8s().And(archsimd.BroadcastUint8x32(0x7f))
	most := near.Max(apart8(p2, p1)).Max(apart8(q2, q1)).Max(apart8(p3, p2)).Max(apart8(q3, q2))
	run := isZero8(most.SubSaturated(field(2)).Or(step.AddSaturated(step).AddSaturated(half).SubSaturated(field(1)))).
		AndNot(isZero8(width))
	if run.IsZero() {
		return 0
	}

	// The narrow filter, with numbers that have a sign.
	sign := archsimd.BroadcastUint8x32(0x80)
	calm := isZero8(near.SubSaturated(field(3)))
	a1, a0, b0, b1 := p1.Xor(sign).BitsToInt8(), p0.Xor(sign).BitsToInt8(), q0.Xor(sign).BitsToInt8(), q1.Xor(sign).BitsToInt8()
	f := a1.SubSaturated(b1).ToBits().AndNot(calm).BitsToInt8()
	d := b0.SubSaturated(a0)
	f = f.AddSaturated(d).AddSaturated(d).AddSaturated(d).ToBits().And(run).BitsToInt8()
	// Numbers from 0 to 31 stand for -16 to 15.
	low, sixteen := archsimd.BroadcastUint8x32(31), archsimd.BroadcastUint8x32(16)
	eighth := func(f archsimd.Int8x32) u8 {
		return f.ToBits().Xor(sign).AsUint16x16().ShiftAllRight(3).ReshapeToUint8s().And(low)
	}
	f1 := eighth(f.AddSaturated(archsimd.BroadcastInt8x32(4)))
	f2 := eighth(f.AddSaturated(archsimd.BroadcastInt8x32(3)))
	f3 := f1.Average(sixteen).Sub(archsimd.BroadcastUint8x32(8)).Sub(archsimd.BroadcastUint8x32(8)).And(calm).BitsToInt8()
	n0 := a0.AddSaturated(f2.Sub(sixteen).BitsToInt8()).ToBits().Xor(sign)
	m0 := b0.SubSaturated(f1.Sub(sixteen).BitsToInt8()).ToBits().Xor(sign)
	n1 := a1.AddSaturated(f3).ToBits().Xor(sign)
	m1 := b1.SubSaturated(f3).ToBits().Xor(sign)
	spread := near.Max(apart8(p2, p0)).Max(apart8(q2, q0)).Max(apart8(p3, p0)).Max(apart8(q3, q0))
	one := archsimd.BroadcastUint8x32(1)
	flat := isZero8(spread.SubSaturated(one)).And(run).And(width.Max(archsimd.BroadcastUint8x32(8)).Equal(width).ToInt8x32().ToBits())
	if flat.IsZero() {
		v[6], v[7], v[8], v[9] = n1, n0, m0, m1
		return 2
	}

	var out [6]u8 // the results for samples 5 to 10
	n2, m2 := p2, q2
	var even u8
	if wide {
		spread := apart8(v[3], p0).Max(apart8(v[2], p0)).Max(apart8(v[1], p0)).Max(apart8(v[0], p0)).
			Max(apart8(v[12], q0)).Max(apart8(v[13], q0)).Max(apart8(v[14], q0)).Max(apart8(v[15], q0))
		even = isZero8(spread.SubSaturated(one)).And(flat).And(width.Equal(archsimd.BroadcastUint8x32(16)).ToInt8x32().ToBits())
	}
	if !flat.Xor(even).IsZero() {
		for h := range halves {
			at := func(i int) i16 { return halfOf(&v[i&15], h) }
			p3, p2, p1, p0, q0, q1, q2, q3 := at(4), at(5), at(6), at(7), at(8), at(9), at(10), at(11)
			s := p3.Add(p3).Add(p3).Add(p2).Add(p2).Add(p1).Add(p0).Add(q0).Add(splat(4))
			addHalf(&out[0], h, shr(s, 3))
			s = s.Sub(p3).Sub(p2).Add(p1).Add(q1)
			addHalf(&out[1], h, shr(s, 3))
			s = s.Sub(p3).Sub(p1).Add(p0).Add(q2)
			addHalf(&out[2], h, shr(s, 3))
			s = s.Sub(p3).Sub(p0).Add(q0).Add(q3)
			addHalf(&out[3], h, shr(s, 3))
			s = s.Sub(p2).Sub(q0).Add(q1).Add(q3)
			addHalf(&out[4], h, shr(s, 3))
			s = s.Sub(p1).Sub(q1).Add(q2).Add(q3)
			addHalf(&out[5], h, shr(s, 3))
		}
		n1, n0 = choose8(flat, out[1], n1), choose8(flat, out[2], n0)
		m0, m1 = choose8(flat, out[3], m0), choose8(flat, out[4], m1)
		n2, m2 = choose8(flat, out[0], n2), choose8(flat, out[5], m2)
	}
	if even.IsZero() {
		v[5], v[6], v[7], v[8], v[9], v[10] = n2, n1, n0, m0, m1, m2
		return 3
	}
	var far [14]u8 // the results for samples 1 to 14
	for h := range halves {
		at := func(i int) i16 { return halfOf(&v[i&15], h) }
		p7, p6, p5, p4, p3, p2, p1, p0 := at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7)
		q0, q1, q2, q3, q4, q5, q6, q7 := at(8), at(9), at(10), at(11), at(12), at(13), at(14), at(15)
		// The mean of 15 samples around each one, which counts twice.
		s := p7.ShiftAllLeft(3).Sub(p7).Add(p6).Add(p5).Add(p4).Add(p3).Add(p2).Add(p1).Add(p0).Add(q0).Add(splat(8))
		addHalf(&far[0], h, shr(s.Add(p6), 4))
		s = s.Sub(p7).Add(q1)
		addHalf(&far[1], h, shr(s.Add(p5), 4))
		s = s.Sub(p7).Add(q2)
		addHalf(&far[2], h, shr(s.Add(p4), 4))
		s = s.Sub(p7).Add(q3)
		addHalf(&far[3], h, shr(s.Add(p3), 4))
		s = s.Sub(p7).Add(q4)
		addHalf(&far[4], h, shr(s.Add(p2), 4))
		s = s.Sub(p7).Add(q5)
		addHalf(&far[5], h, shr(s.Add(p1), 4))
		s = s.Sub(p7).Add(q6)
		addHalf(&far[6], h, shr(s.Add(p0), 4))
		s = s.Sub(p7).Add(q7)
		addHalf(&far[7], h, shr(s.Add(q0), 4))
		s = s.Sub(p6).Add(q7)
		addHalf(&far[8], h, shr(s.Add(q1), 4))
		s = s.Sub(p5).Add(q7)
		addHalf(&far[9], h, shr(s.Add(q2), 4))
		s = s.Sub(p4).Add(q7)
		addHalf(&far[10], h, shr(s.Add(q3), 4))
		s = s.Sub(p3).Add(q7)
		addHalf(&far[11], h, shr(s.Add(q4), 4))
		s = s.Sub(p2).Add(q7)
		addHalf(&far[12], h, shr(s.Add(q5), 4))
		s = s.Sub(p1).Add(q7)
		addHalf(&far[13], h, shr(s.Add(q6), 4))
	}
	v[5], v[6], v[7] = n2, n1, n0
	v[8], v[9], v[10] = m0, m1, m2
	for i := range &far {
		v[i+1] = choose8(even, far[i], v[i+1])
	}
	return 7
}

func edgeBytes(p, q []uint8, o, o2, stride int, across bool, runs *[4]run, n, second, depth int) {
	reach := 4
	if max(runs[0].width, runs[1].width) >= 16 || n == 4 && max(runs[second&2].width, runs[second&2+1].width) >= 16 {
		reach = 8
	}
	var v [16]u8
	order := single
	if n == 4 && across {
		order = inOrderTwice
		if second > 0 {
			order = inOrder
		}
	} else if n == 4 {
		order = wovenTwice
		if second > 0 {
			order = woven
		}
	}
	if across {
		edgeAcross(&v, p, q, o, o2, stride, runs, order, reach)
	} else {
		edgeDown(&v, p, q, o, o2, stride, runs, order, reach)
	}
	archsimd.ClearAVXUpperBits()
}

func edgeAcross(v *[16]u8, p, q []uint8, o, o2, stride int, runs *[4]run, order, reach int) {
	a := span(p, o-reach*stride, stride, 16, 2*reach)
	if order == single {
		for i := range 2 * reach {
			v[(8-reach+i)&15] = widen((*[16]uint8)(unsafe.Add(a, i*stride))).AsUint8x32()
		}
		k := filterLines(v, runs, order, 1, reach == 8)
		a = unsafe.Add(a, reach*stride)
		for i := -k; i < k; i++ {
			w := v[(8+i)&15].AsInt16x16()
			i++
			x := v[(8+i)&15].AsInt16x16()
			store2(w, x, (*[16]uint8)(unsafe.Add(a, (i-1)*stride)), (*[16]uint8)(unsafe.Add(a, i*stride)))
		}
		return
	}
	b := span(q, o2-reach*stride, stride, 16, 2*reach)
	for i := range 2 * reach {
		v[(8-reach+i)&15] = u8{}.SetLo(archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(a, i*stride)))).
			SetHi(archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(b, i*stride))))
	}
	k := filterLines(v, runs, order, 2, reach == 8)
	a, b = unsafe.Add(a, reach*stride), unsafe.Add(b, reach*stride)
	for i := -k; i < k; i++ {
		w := &v[(8+i)&15]
		w.GetLo().StoreArray((*[16]uint8)(unsafe.Add(a, i*stride)))
		w.GetHi().StoreArray((*[16]uint8)(unsafe.Add(b, i*stride)))
	}
}

func edgeDown(v *[16]u8, p, q []uint8, o, o2, stride int, runs *[4]run, order, reach int) {
	planes := [2]unsafe.Pointer{span(p, o-reach, stride, 2*reach+8, 16)}
	halves := 1
	if order != single {
		halves = 2
		planes[1] = span(q, o2-reach, stride, 2*reach+8, 16)
	}
	for h := range halves {
		for i := 8 - reach; i < 8+reach; i += 8 {
			loadCols((*[8]u8)(v[i&15:]), unsafe.Add(planes[h&1], i-8+reach), stride, h)
		}
	}
	k := filterLines(v, runs, order, halves, reach == 8)
	if k == 0 {
		return
	}
	for h := range halves {
		s := unsafe.Add(planes[h&1], reach) // the edge
		switch k {
		case 2:
			store4Cols((*[4]u8)(v[6:]), unsafe.Add(s, -2), stride, h)
		case 3:
			store8Cols((*[8]u8)(v[4:]), unsafe.Add(s, -4), stride, h)
		default:
			store8Cols((*[8]u8)(v[:]), unsafe.Add(s, -8), stride, h)
			store8Cols((*[8]u8)(v[8:]), s, stride, h)
		}
	}
}

// loadCols turns eight samples of each of 16 lines into columns, in the even
// (0) or the odd (1) bytes of v. Lines y and y+8 share a register. It loads 16
// samples of each line, which is faster, so they have to exist.
func loadCols(v *[8]u8, p unsafe.Pointer, st, h int) {
	pair := mask(&pairs)
	two := func(p unsafe.Pointer) archsimd.Uint64x4 {
		return u8{}.SetLo(archsimd.LoadUint8x16Array((*[16]uint8)(p))).
			SetHi(archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(p, 8*st)))).ReshapeToUint64s()
	}
	load := func(y int) i16 {
		a := unsafe.Add(p, y*st)
		return two(a).InterleaveLoGrouped(two(unsafe.Add(a, st))).ReshapeToUint8s().PermuteOrZeroGrouped(pair).AsInt16x16()
	}
	a0, a1, a2, a3 := load(0), load(2), load(4), load(6)
	b0, b1 := a0.InterleaveLoGrouped(a1).AsInt32x8(), a0.InterleaveHiGrouped(a1).AsInt32x8()
	b2, b3 := a2.InterleaveLoGrouped(a3).AsInt32x8(), a2.InterleaveHiGrouped(a3).AsInt32x8()
	c0, c1 := b0.InterleaveLoGrouped(b2).AsUint8x32(), b0.InterleaveHiGrouped(b2).AsUint8x32()
	c2, c3 := b1.InterleaveLoGrouped(b3).AsUint8x32(), b1.InterleaveHiGrouped(b3).AsUint8x32()
	if h == 0 {
		lo, hi := mask(&spreadLo), mask(&spreadHi)
		v[0], v[1] = c0.PermuteOrZeroGrouped(lo), c0.PermuteOrZeroGrouped(hi)
		v[2], v[3] = c1.PermuteOrZeroGrouped(lo), c1.PermuteOrZeroGrouped(hi)
		v[4], v[5] = c2.PermuteOrZeroGrouped(lo), c2.PermuteOrZeroGrouped(hi)
		v[6], v[7] = c3.PermuteOrZeroGrouped(lo), c3.PermuteOrZeroGrouped(hi)
		return
	}
	lo, hi := mask(&oddLo), mask(&oddHi)
	v[0], v[1] = v[0].Or(c0.PermuteOrZeroGrouped(lo)), v[1].Or(c0.PermuteOrZeroGrouped(hi))
	v[2], v[3] = v[2].Or(c1.PermuteOrZeroGrouped(lo)), v[3].Or(c1.PermuteOrZeroGrouped(hi))
	v[4], v[5] = v[4].Or(c2.PermuteOrZeroGrouped(lo)), v[5].Or(c2.PermuteOrZeroGrouped(hi))
	v[6], v[7] = v[6].Or(c3.PermuteOrZeroGrouped(lo)), v[7].Or(c3.PermuteOrZeroGrouped(hi))
}

var (
	spreadLo = laneMask(0, -1, 1, -1, 2, -1, 3, -1, 4, -1, 5, -1, 6, -1, 7, -1)
	spreadHi = laneMask(8, -1, 9, -1, 10, -1, 11, -1, 12, -1, 13, -1, 14, -1, 15, -1)
	oddLo    = laneMask(-1, 0, -1, 1, -1, 2, -1, 3, -1, 4, -1, 5, -1, 6, -1, 7)
	oddHi    = laneMask(-1, 8, -1, 9, -1, 10, -1, 11, -1, 12, -1, 13, -1, 14, -1, 15)
	pairs    = laneMask(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15)
)

// twoCols puts the even or the odd bytes of two columns next to each other.
func twoCols(a, b *u8, h int) i16 {
	v, w := a.AsUint16x16(), b.AsUint16x16()
	low := archsimd.BroadcastUint16x16(0xff)
	if h == 0 {
		return v.And(low).Or(w.ShiftAllLeft(8)).BitsToInt16()
	}
	return v.ShiftAllRight(8).Or(w.AndNot(low)).BitsToInt16()
}

// store4Cols stores four columns of 16 lines.
func store4Cols(v *[4]u8, p unsafe.Pointer, st, h int) {
	a, b := twoCols(&v[0], &v[1], h), twoCols(&v[2], &v[3], h)
	var t [16]uint32
	a.InterleaveLoGrouped(b).AsUint32x8().StoreArray((*[8]uint32)(t[:]))
	a.InterleaveHiGrouped(b).AsUint32x8().StoreArray((*[8]uint32)(t[8:]))
	for y := range 4 {
		q := unsafe.Add(p, y*st)
		*(*uint32)(q) = t[y]
		*(*uint32)(unsafe.Add(q, 4*st)) = t[8+y]
		q = unsafe.Add(q, 8*st)
		*(*uint32)(q) = t[4+y]
		*(*uint32)(unsafe.Add(q, 4*st)) = t[12+y]
	}
}

// store8Cols stores eight columns of 16 lines.
func store8Cols(v *[8]u8, p unsafe.Pointer, st, h int) {
	k0, k1, k2, k3 := twoCols(&v[0], &v[1], h), twoCols(&v[2], &v[3], h), twoCols(&v[4], &v[5], h), twoCols(&v[6], &v[7], h)
	m0, m1 := k0.InterleaveLoGrouped(k1).AsInt32x8(), k0.InterleaveHiGrouped(k1).AsInt32x8()
	m2, m3 := k2.InterleaveLoGrouped(k3).AsInt32x8(), k2.InterleaveHiGrouped(k3).AsInt32x8()
	var t [4][4]uint64
	m0.InterleaveLoGrouped(m2).AsUint64x4().StoreArray(&t[0])
	m0.InterleaveHiGrouped(m2).AsUint64x4().StoreArray(&t[1])
	m1.InterleaveLoGrouped(m3).AsUint64x4().StoreArray(&t[2])
	m1.InterleaveHiGrouped(m3).AsUint64x4().StoreArray(&t[3])
	for y := range &t {
		r := &t[y]
		q := unsafe.Add(p, 2*y*st)
		*(*uint64)(q), *(*uint64)(unsafe.Add(q, st)) = r[0], r[1]
		q = unsafe.Add(q, 8*st)
		*(*uint64)(q), *(*uint64)(unsafe.Add(q, st)) = r[2], r[3]
	}
}
