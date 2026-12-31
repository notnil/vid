//go:build goexperiment.simd && amd64 && !nosimd

package av1

import (
	"simd/archsimd"
	"unsafe"
)

// byteLimits holds the thresholds of a filter level.
type byteLimits struct{ e, i, h, flat u8 }

func (b *byteLimits) set(l *limits) {
	wide := func(x int32) u8 { return archsimd.BroadcastUint8x32(uint8(x)) }
	b.e, b.i, b.h, b.flat = wide(l.e), wide(l.i), wide(l.h), wide(l.flat)
}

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

// edgeBytes filters the samples across an edge for 32 lines at once, or for 16
// lines in the even bytes. v[7] and v[8] are next to the edge. It returns how
// many samples on each side of the edge may have changed. Lines that are not in
// only stay as they are.
func edgeBytes(v *[16]u8, taps, halves int, l *byteLimits, only u8) int {
	p1, p0, q0, q1 := v[6], v[7], v[8], v[9]
	near := apart8(p1, p0).Max(apart8(q1, q0))
	step := apart8(p0, q0)
	half := apart8(p1, q1).AsUint16x16().ShiftAllRight(1).ReshapeToUint8s().And(archsimd.BroadcastUint8x32(0x7f))
	most, spread := near, near
	if taps > 4 {
		p2, q2 := v[5], v[10]
		most = most.Max(apart8(p2, p1)).Max(apart8(q2, q1))
		spread = spread.Max(apart8(p2, p0)).Max(apart8(q2, q0))
		if taps > 6 {
			p3, q3 := v[4], v[11]
			most = most.Max(apart8(p3, p2)).Max(apart8(q3, q2))
			spread = spread.Max(apart8(p3, p0)).Max(apart8(q3, q0))
		}
	}
	run := isZero8(most.SubSaturated(l.i).Or(step.AddSaturated(step).AddSaturated(half).SubSaturated(l.e))).And(only)
	if run.IsZero() {
		return 0
	}

	// The narrow filter, with numbers that have a sign.
	sign := archsimd.BroadcastUint8x32(0x80)
	calm := isZero8(near.SubSaturated(l.h))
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
	if taps == 4 {
		v[6], v[7], v[8], v[9] = n1, n0, m0, m1
		return 2
	}
	flat := isZero8(spread.SubSaturated(l.flat)).And(run)
	if flat.IsZero() {
		v[6], v[7], v[8], v[9] = n1, n0, m0, m1
		return 2
	}

	var out [6]u8 // the results for samples 5 to 10
	n2, m2 := v[5], v[10]
	if taps == 6 {
		for h := range halves {
			at := func(i int) i16 { return halfOf(&v[i&15], h) }
			p2, p1, p0, q0, q1, q2 := at(5), at(6), at(7), at(8), at(9), at(10)
			c := p2.Add(p1).Add(p0)
			s := c.Add(c).Add(p2).Add(q0).Add(splat(4))
			addHalf(&out[1], h, shr(s, 3))
			s = s.Sub(p2).Sub(p2).Add(q0).Add(q1)
			addHalf(&out[2], h, shr(s, 3))
			s = s.Sub(p2).Sub(p1).Add(q1).Add(q2)
			addHalf(&out[3], h, shr(s, 3))
			s = s.Sub(p1).Sub(p0).Add(q2).Add(q2)
			addHalf(&out[4], h, shr(s, 3))
		}
		v[6], v[7] = choose8(flat, out[1], n1), choose8(flat, out[2], n0)
		v[8], v[9] = choose8(flat, out[3], m0), choose8(flat, out[4], m1)
		return 2
	}
	var even u8
	if taps == 14 {
		spread := apart8(v[3], p0).Max(apart8(v[2], p0)).Max(apart8(v[1], p0)).
			Max(apart8(v[12], q0)).Max(apart8(v[13], q0)).Max(apart8(v[14], q0))
		even = isZero8(spread.SubSaturated(l.flat)).And(flat)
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
	if taps == 8 || even.IsZero() {
		v[5], v[6], v[7], v[8], v[9], v[10] = n2, n1, n0, m0, m1, m2
		return 3
	}
	var wide [12]u8
	for h := range halves {
		at := func(i int) i16 { return halfOf(&v[i&15], h) }
		p6, p5, p4, p3, p2, p1, p0 := at(1), at(2), at(3), at(4), at(5), at(6), at(7)
		q0, q1, q2, q3, q4, q5, q6 := at(8), at(9), at(10), at(11), at(12), at(13), at(14)
		s := p6.ShiftAllLeft(3).Sub(p6).Add(p5).Add(p5).Add(p4).Add(p4).
			Add(p3).Add(p2).Add(p1).Add(p0).Add(q0).Add(splat(8))
		addHalf(&wide[0], h, shr(s, 4))
		s = s.Sub(p6).Sub(p6).Add(p3).Add(q1)
		addHalf(&wide[1], h, shr(s, 4))
		s = s.Sub(p6).Sub(p5).Add(p2).Add(q2)
		addHalf(&wide[2], h, shr(s, 4))
		s = s.Sub(p6).Sub(p4).Add(p1).Add(q3)
		addHalf(&wide[3], h, shr(s, 4))
		s = s.Sub(p6).Sub(p3).Add(p0).Add(q4)
		addHalf(&wide[4], h, shr(s, 4))
		s = s.Sub(p6).Sub(p2).Add(q0).Add(q5)
		addHalf(&wide[5], h, shr(s, 4))
		s = s.Sub(p6).Sub(p1).Add(q1).Add(q6)
		addHalf(&wide[6], h, shr(s, 4))
		s = s.Sub(p5).Sub(p0).Add(q2).Add(q6)
		addHalf(&wide[7], h, shr(s, 4))
		s = s.Sub(p4).Sub(q0).Add(q3).Add(q6)
		addHalf(&wide[8], h, shr(s, 4))
		s = s.Sub(p3).Sub(q1).Add(q4).Add(q6)
		addHalf(&wide[9], h, shr(s, 4))
		s = s.Sub(p2).Sub(q2).Add(q5).Add(q6)
		addHalf(&wide[10], h, shr(s, 4))
		s = s.Sub(p1).Sub(q3).Add(q6).Add(q6)
		addHalf(&wide[11], h, shr(s, 4))
	}
	v[5], v[6], v[7] = n2, n1, n0
	v[8], v[9], v[10] = m0, m1, m2
	for i := 2; i < 14; i++ {
		v[i&15] = choose8(even, wide[i-2], v[i&15])
	}
	return 6
}

// onlyRows selects the first lines, for 4, 8, 12 or 16 of them.
var onlyRows = [4][32]uint8{0: rowMask(16), 1: rowMask(4), 2: rowMask(8), 3: rowMask(12)}

func rowMask(n int) (m [32]uint8) {
	for i := range n {
		m[2*i] = 0xff
	}
	return m
}

// filterRowsBytes filters n columns across a horizontal edge.
func filterRowsBytes(pix []uint8, o, st, n, taps int, l *limits) {
	reach := reachOf(taps)
	var v [16]u8
	var b byteLimits
	b.set(l)
	p := span(pix, o-reach*st, st, (n+15)&^15, 2*reach)
	p = unsafe.Add(p, reach*st)
	all := archsimd.BroadcastUint8x32(0xff)
	for ; n >= 32; n -= 32 {
		for i := -reach; i < reach; i++ {
			v[(8+i)&15] = bytesAt(p, i*st)
		}
		k := edgeBytes(&v, taps, 2, &b, all)
		for i := -k; i < k; i++ {
			v[(8+i)&15].StoreArray((*[32]uint8)(unsafe.Add(p, i*st)))
		}
		p = unsafe.Add(p, 32)
	}
	for ; n > 0; n -= 16 {
		for i := -reach; i < reach; i++ {
			v[(8+i)&15] = loadAt[uint8](p, i*st).AsUint8x32()
		}
		only := all
		if n < 16 {
			only = archsimd.LoadUint8x32Array(&onlyRows[n>>2&3])
		}
		k := edgeBytes(&v, taps, 1, &b, only)
		for i := -k; i < k; i += 2 {
			store2At[uint8](p, i*st, (i+1)*st, v[(8+i)&15].AsInt16x16(), v[(9+i)&15].AsInt16x16())
		}
		p = unsafe.Add(p, 16)
	}
	archsimd.ClearAVXUpperBits()
}

// filterColsBytes filters n lines, a multiple of four, across a vertical edge.
func filterColsBytes(pix []uint8, o, st, n, taps int, l *limits) {
	var v [16]u8
	var b byteLimits
	b.set(l)
	all := archsimd.BroadcastUint8x32(0xff)
	for n > 0 {
		m := 16
		if n < 16 {
			m = min(n, 8)
		}
		// With fewer than 16 lines, some are loaded more than once.
		far, k := 0, 7
		switch m {
		case 16:
			far = 8 * st
		case 4:
			k = 3
		}
		side := 4
		if taps == 14 {
			side = 8
		}
		p := unsafe.Add(span(pix, o-side, st, 2*side, m), side)
		if taps == 14 {
			loadCols((*[8]u8)(v[:]), unsafe.Add(p, -8), st, far, k)
			loadCols((*[8]u8)(v[8:]), p, st, far, k)
		} else {
			loadCols((*[8]u8)(v[4:]), unsafe.Add(p, -4), st, far, k)
		}
		switch edgeBytes(&v, taps, 1, &b, all) {
		case 2:
			store4Cols((*[4]u8)(v[6:]), unsafe.Add(p, -2), st, m)
		case 3:
			store8Cols((*[8]u8)(v[4:]), unsafe.Add(p, -4), st, m)
		case 6:
			store8Cols((*[8]u8)(v[:]), unsafe.Add(p, -8), st, m)
			store8Cols((*[8]u8)(v[8:]), p, st, m)
		}
		o += m * st
		n -= m
	}
	archsimd.ClearAVXUpperBits()
}

var (
	pairBytes  = laneMask(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15)
	spreadLow8 = laneMask(0, -1, 1, -1, 2, -1, 3, -1, 4, -1, 5, -1, 6, -1, 7, -1)
	spreadTop8 = laneMask(8, -1, 9, -1, 10, -1, 11, -1, 12, -1, 13, -1, 14, -1, 15, -1)
)

// loadCols turns eight samples of each of 16 lines into columns. Lines y and
// y+8 share a register.
func loadCols(v *[8]u8, p unsafe.Pointer, st, far, k int) {
	pair := mask(&pairBytes)
	load := func(y int) i16 {
		a, b := unsafe.Add(p, (y&k)*st), unsafe.Add(p, ((y+1)&k)*st)
		one := func(p unsafe.Pointer) archsimd.Uint64x4 { return archsimd.BroadcastUint64x4(*(*uint64)(p)) }
		near := one(a).InterleaveLoGrouped(one(b))
		next := one(unsafe.Add(a, far)).InterleaveLoGrouped(one(unsafe.Add(b, far)))
		return near.ConcatPermute128Scalars(0, 2, next).ReshapeToUint8s().PermuteOrZeroGrouped(pair).AsInt16x16()
	}
	a0, a1, a2, a3 := load(0), load(2), load(4), load(6)
	b0, b1 := a0.InterleaveLoGrouped(a1).AsInt32x8(), a0.InterleaveHiGrouped(a1).AsInt32x8()
	b2, b3 := a2.InterleaveLoGrouped(a3).AsInt32x8(), a2.InterleaveHiGrouped(a3).AsInt32x8()
	lo, hi := mask(&spreadLow8), mask(&spreadTop8)
	c0, c1 := b0.InterleaveLoGrouped(b2).AsUint8x32(), b0.InterleaveHiGrouped(b2).AsUint8x32()
	c2, c3 := b1.InterleaveLoGrouped(b3).AsUint8x32(), b1.InterleaveHiGrouped(b3).AsUint8x32()
	v[0], v[1] = c0.PermuteOrZeroGrouped(lo), c0.PermuteOrZeroGrouped(hi)
	v[2], v[3] = c1.PermuteOrZeroGrouped(lo), c1.PermuteOrZeroGrouped(hi)
	v[4], v[5] = c2.PermuteOrZeroGrouped(lo), c2.PermuteOrZeroGrouped(hi)
	v[6], v[7] = c3.PermuteOrZeroGrouped(lo), c3.PermuteOrZeroGrouped(hi)
}

// twoCols has two columns in each word.
func twoCols(a, b *u8) i16 { return a.AsInt16x16().Or(b.AsInt16x16().ShiftAllLeft(8)) }

// store4Cols stores four columns of n lines.
func store4Cols(v *[4]u8, p unsafe.Pointer, st, n int) {
	a, b := twoCols(&v[0], &v[1]), twoCols(&v[2], &v[3])
	var t [2][8]uint32
	a.InterleaveLoGrouped(b).AsUint32x8().StoreArray(&t[0])
	a.InterleaveHiGrouped(b).AsUint32x8().StoreArray(&t[1])
	for y := 0; y < min(n, 8); y += 4 {
		r := (*[4]uint32)(t[y>>2&1][:])
		*(*uint32)(p) = r[0]
		*(*uint32)(unsafe.Add(p, st)) = r[1]
		*(*uint32)(unsafe.Add(p, 2*st)) = r[2]
		*(*uint32)(unsafe.Add(p, 3*st)) = r[3]
		p = unsafe.Add(p, 4*st)
	}
	for y := 8; y < n; y += 4 {
		r := (*[4]uint32)(t[y>>2&1][4:])
		*(*uint32)(p) = r[0]
		*(*uint32)(unsafe.Add(p, st)) = r[1]
		*(*uint32)(unsafe.Add(p, 2*st)) = r[2]
		*(*uint32)(unsafe.Add(p, 3*st)) = r[3]
		p = unsafe.Add(p, 4*st)
	}
}

// store8Cols stores eight columns of n lines.
func store8Cols(v *[8]u8, p unsafe.Pointer, st, n int) {
	k0, k1, k2, k3 := twoCols(&v[0], &v[1]), twoCols(&v[2], &v[3]), twoCols(&v[4], &v[5]), twoCols(&v[6], &v[7])
	m0, m1 := k0.InterleaveLoGrouped(k1).AsInt32x8(), k0.InterleaveHiGrouped(k1).AsInt32x8()
	m2, m3 := k2.InterleaveLoGrouped(k3).AsInt32x8(), k2.InterleaveHiGrouped(k3).AsInt32x8()
	var t [4][4]uint64
	m0.InterleaveLoGrouped(m2).AsUint64x4().StoreArray(&t[0])
	m0.InterleaveHiGrouped(m2).AsUint64x4().StoreArray(&t[1])
	m1.InterleaveLoGrouped(m3).AsUint64x4().StoreArray(&t[2])
	m1.InterleaveHiGrouped(m3).AsUint64x4().StoreArray(&t[3])
	for y := range min(n, 8) >> 1 {
		r := &t[y&3]
		*(*uint64)(unsafe.Add(p, 2*y*st)) = r[0]
		*(*uint64)(unsafe.Add(p, (2*y+1)*st)) = r[1]
		if n == 16 {
			*(*uint64)(unsafe.Add(p, (2*y+8)*st)) = r[2]
			*(*uint64)(unsafe.Add(p, (2*y+9)*st)) = r[3]
		}
	}
}
