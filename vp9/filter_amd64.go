//go:build goexperiment.simd && amd64 && !nosimd

package vp9

import (
	"encoding/binary"
	"simd/archsimd"
)

// edgeLines holds 16 samples on each of the lines around an edge: at 7 is the
// last one before it, and at 8 the first one after it.
type edgeLines struct{ at [16]i16 }

// thresholds are those of two runs in the halves of a register.
type thresholds struct{ inner, edge, high, eight, sixteen, one, low, most, top i16 }

func (t *thresholds) set(a, b *run, depth int) {
	shift := depth - 8
	both := func(x, y int16) i16 { return splat(x).SetHi(archsimd.BroadcastInt16x8(y)) }
	limit := func(r *run) int16 {
		if r.width == 0 {
			return -1 // which no sample passes
		}
		return int16(r.edge) << shift
	}
	wide := func(r *run, w uint8) int16 {
		if r.width >= w {
			return -1
		}
		return 0
	}
	t.edge = both(limit(a), limit(b))
	t.inner = both(int16(a.inner)<<shift, int16(b.inner)<<shift)
	t.high = both(int16(a.high)<<shift, int16(b.high)<<shift)
	t.eight = both(wide(a, 8), wide(b, 8))
	t.sixteen = both(wide(a, 16), wide(b, 16))
	t.one = splat(1 << shift)
	t.low, t.most = splat(-128<<shift), splat(128<<shift-1)
	t.top = splat(256<<shift - 1)
}

func apart(a, b i16) i16 { return a.Sub(b).Abs() }

func choose(m, a, b i16) i16 { return a.And(m).Or(b.AndNot(m)) }

func halve(v i16, n uint64) i16 { return v.AsUint16x16().ShiftAllRight(n).AsInt16x16() }

// apply filters the edge and returns how many lines on each side of it may
// have changed. With wide set it knows all eight, and else four.
func (e *edgeLines) apply(t *thresholds, wide bool) int {
	p3, p2, p1, p0 := e.at[4], e.at[5], e.at[6], e.at[7]
	q0, q1, q2, q3 := e.at[8], e.at[9], e.at[10], e.at[11]
	dp, dq := apart(p1, p0), apart(q1, q0)
	near := dp.Max(dq)
	steps := near.Max(apart(p3, p2)).Max(apart(p2, p1)).Max(apart(q3, q2)).Max(apart(q2, q1))
	d := apart(p0, q0)
	off := steps.Greater(t.inner).ToInt16x16().Or(d.Add(d).Add(halve(apart(p1, q1), 1)).Greater(t.edge).ToInt16x16())
	if off.Not().IsZero() {
		return 0
	}
	flat := near.Max(apart(p2, p0)).Max(apart(q2, q0)).Max(apart(p3, p0)).Max(apart(q3, q0)).Greater(t.one).ToInt16x16().Or(off)
	flat = t.eight.AndNot(flat)

	// The narrow filter.
	hev := near.Greater(t.high).ToInt16x16()
	f := p1.Sub(q1).Max(t.low).Min(t.most).And(hev)
	x := q0.Sub(p0)
	f = f.Add(x).Add(x).Add(x).Max(t.low).Min(t.most).AndNot(off)
	f1 := f.Add(splat(4)).Min(t.most).ShiftAllRight(3)
	f2 := f.Add(splat(3)).Min(t.most).ShiftAllRight(3)
	f3 := f1.Add(splat(1)).ShiftAllRight(1).AndNot(hev)
	n0, m0 := clampTo(p0.Add(f2), t.top), clampTo(q0.Sub(f1), t.top)
	n1, m1 := clampTo(p1.Add(f3), t.top), clampTo(q1.Sub(f3), t.top)
	if flat.IsZero() {
		e.at[6] = n1
		e.at[7] = n0
		e.at[8] = m0
		e.at[9] = m1
		return 2
	}

	// The one that changes three lines on each side.
	r := splat(4)
	s := p3.Add(p3).Add(p3).Add(p2).Add(p2).Add(p1).Add(p0).Add(q0).Add(r)
	e.at[5] = choose(flat, halve(s, 3), p2)
	s = s.Sub(p3).Sub(p2).Add(p1).Add(q1)
	e.at[6] = choose(flat, halve(s, 3), n1)
	s = s.Sub(p3).Sub(p1).Add(p0).Add(q2)
	e.at[7] = choose(flat, halve(s, 3), n0)
	s = s.Sub(p3).Sub(p0).Add(q0).Add(q3)
	e.at[8] = choose(flat, halve(s, 3), m0)
	s = s.Sub(p2).Sub(q0).Add(q1).Add(q3)
	e.at[9] = choose(flat, halve(s, 3), m1)
	s = s.Sub(p1).Sub(q1).Add(q2).Add(q3)
	e.at[10] = choose(flat, halve(s, 3), q2)
	if !wide {
		return 3
	}
	p7, p6, p5, p4 := e.at[0], e.at[1], e.at[2], e.at[3]
	q4, q5, q6, q7 := e.at[12], e.at[13], e.at[14], e.at[15]
	even := apart(p4, p0).Max(apart(p5, p0)).Max(apart(p6, p0)).Max(apart(p7, p0)).
		Max(apart(q4, q0)).Max(apart(q5, q0)).Max(apart(q6, q0)).Max(apart(q7, q0)).Greater(t.one).ToInt16x16()
	even = t.sixteen.And(flat).AndNot(even)
	if even.IsZero() {
		return 3
	}
	// The mean of 15 lines around each one, which counts twice.
	s = p7.ShiftAllLeft(3).Sub(p7).Add(p6).Add(p5).Add(p4).Add(p3).Add(p2).Add(p1).Add(p0).Add(q0).Add(splat(8))
	put := func(i int, line i16) { e.at[i] = choose(even, halve(s.Add(line), 4), e.at[i]) }
	put(1, p6)
	s = s.Sub(p7).Add(q1)
	put(2, p5)
	s = s.Sub(p7).Add(q2)
	put(3, p4)
	s = s.Sub(p7).Add(q3)
	put(4, p3)
	s = s.Sub(p7).Add(q4)
	put(5, p2)
	s = s.Sub(p7).Add(q5)
	put(6, p1)
	s = s.Sub(p7).Add(q6)
	put(7, p0)
	s = s.Sub(p7).Add(q7)
	put(8, q0)
	s = s.Sub(p6).Add(q7)
	put(9, q1)
	s = s.Sub(p5).Add(q7)
	put(10, q2)
	s = s.Sub(p4).Add(q7)
	put(11, q3)
	s = s.Sub(p3).Add(q7)
	put(12, q4)
	s = s.Sub(p2).Add(q7)
	put(13, q5)
	s = s.Sub(p1).Add(q7)
	put(14, q6)
	return 7
}

func edgeBytes(p []uint8, o, stride int, across bool, a, b *run, depth int) {
	var e edgeLines
	var t thresholds
	t.set(a, b, depth)
	wide := a.width|b.width >= 16
	if across {
		from, to := 4, 12
		if wide {
			from, to = 0, 16
		}
		for i := from; i < to; i++ {
			e.at[i&15] = widen(bytesAt(p, o+(i-8)*stride))
		}
		n := e.apply(&t, wide)
		if n == 7 {
			store2(e.at[1], e.at[2], bytesAt(p, o-7*stride), bytesAt(p, o-6*stride))
			store2(e.at[3], e.at[4], bytesAt(p, o-5*stride), bytesAt(p, o-4*stride))
			store2(e.at[11], e.at[12], bytesAt(p, o+3*stride), bytesAt(p, o+4*stride))
			store2(e.at[13], e.at[14], bytesAt(p, o+5*stride), bytesAt(p, o+6*stride))
		}
		if n >= 3 {
			store2(e.at[5], e.at[10], bytesAt(p, o-3*stride), bytesAt(p, o+2*stride))
		}
		if n > 0 {
			store2(e.at[6], e.at[7], bytesAt(p, o-2*stride), bytesAt(p, o-stride))
			store2(e.at[8], e.at[9], bytesAt(p, o), bytesAt(p, o+stride))
		}
		archsimd.ClearAVXUpperBits()
		return
	}
	if !wide {
		e.loadColumns(p, o-4, stride, 4)
		if e.apply(&t, false) > 0 {
			e.storeColumns(p, o-4, stride, 4)
		}
		archsimd.ClearAVXUpperBits()
		return
	}
	e.loadColumns(p, o-8, stride, 0)
	e.loadColumns(p, o, stride, 8)
	switch n := e.apply(&t, true); {
	case n > 3:
		e.storeColumns(p, o-8, stride, 0)
		e.storeColumns(p, o, stride, 8)
	case n > 0:
		e.storeColumns(p, o-4, stride, 4)
	}
	archsimd.ClearAVXUpperBits()
}

var (
	spreadLo = laneMask(0, -1, 1, -1, 2, -1, 3, -1, 4, -1, 5, -1, 6, -1, 7, -1)
	spreadHi = laneMask(8, -1, 9, -1, 10, -1, 11, -1, 12, -1, 13, -1, 14, -1, 15, -1)
	pairs    = laneMask(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15)
)

// loadColumns turns 8 columns of 16 rows into lines, the first of them at i.
func (e *edgeLines) loadColumns(p []uint8, o, stride, i int) {
	// Rows y and y+8 share a register. The columns merge in three rounds.
	alternate := mask(&pairs)
	load := func(y int) i16 {
		two := func(y int) archsimd.Uint64x4 {
			return u8{}.SetLo(archsimd.LoadUint8x16Array(bytesAt(p, o+y*stride))).SetHi(archsimd.LoadUint8x16Array(bytesAt(p, o+(y+8)*stride))).ReshapeToUint64s()
		}
		return two(y).InterleaveLoGrouped(two(y + 1)).ReshapeToUint8s().PermuteOrZeroGrouped(alternate).AsInt16x16()
	}
	a0, a1, a2, a3 := load(0), load(2), load(4), load(6)
	b0, b1 := a0.InterleaveLoGrouped(a1).AsInt32x8(), a0.InterleaveHiGrouped(a1).AsInt32x8()
	b2, b3 := a2.InterleaveLoGrouped(a3).AsInt32x8(), a2.InterleaveHiGrouped(a3).AsInt32x8()
	lo, hi := mask(&spreadLo), mask(&spreadHi)
	l := (*[8]i16)(e.at[i:])
	split := func(i int, v i32) {
		w := v.AsUint8x32()
		l[i&7] = w.PermuteOrZeroGrouped(lo).AsInt16x16()
		l[(i+1)&7] = w.PermuteOrZeroGrouped(hi).AsInt16x16()
	}
	split(0, b0.InterleaveLoGrouped(b2))
	split(2, b0.InterleaveHiGrouped(b2))
	split(4, b1.InterleaveLoGrouped(b3))
	split(6, b1.InterleaveHiGrouped(b3))
}

// storeColumns is the reverse of loadColumns.
func (e *edgeLines) storeColumns(p []uint8, o, stride, i int) {
	l := (*[8]i16)(e.at[i:])
	join := func(i int) i16 { return l[i&7].Or(l[(i+1)&7].ShiftAllLeft(8)) }
	k0, k1, k2, k3 := join(0), join(2), join(4), join(6)
	m0, m1 := k0.InterleaveLoGrouped(k1).AsInt32x8(), k0.InterleaveHiGrouped(k1).AsInt32x8()
	m2, m3 := k2.InterleaveLoGrouped(k3).AsInt32x8(), k2.InterleaveHiGrouped(k3).AsInt32x8()
	var rows [4][4]uint64
	m0.InterleaveLoGrouped(m2).AsUint64x4().StoreArray(&rows[0])
	m0.InterleaveHiGrouped(m2).AsUint64x4().StoreArray(&rows[1])
	m1.InterleaveLoGrouped(m3).AsUint64x4().StoreArray(&rows[2])
	m1.InterleaveHiGrouped(m3).AsUint64x4().StoreArray(&rows[3])
	for y := range &rows {
		r := &rows[y]
		at := o + 2*y*stride
		binary.LittleEndian.PutUint64(p[at:], r[0])
		binary.LittleEndian.PutUint64(p[at+stride:], r[1])
		binary.LittleEndian.PutUint64(p[at+8*stride:], r[2])
		binary.LittleEndian.PutUint64(p[at+9*stride:], r[3])
	}
}

func edgeWords(p []uint16, o, stride int, across bool, a, b *run, depth int) {
	var e edgeLines
	var t thresholds
	t.set(a, b, depth)
	wide := a.width|b.width >= 16
	from, to := 4, 12
	if wide {
		from, to = 0, 16
	}
	if across {
		for i := from; i < to; i++ {
			e.at[i&15] = loadWords(p, o+(i-8)*stride)
		}
		n := e.apply(&t, wide)
		for i := 8 - n; i < 8+n; i++ {
			e.at[i&15].AsUint16x16().StoreArray(wordsAt(p, o+(i-8)*stride))
		}
		archsimd.ClearAVXUpperBits()
		return
	}
	for i := from; i < to; i += 8 {
		l := (*[8]i16)(e.at[i:])
		for y := range l {
			at := o + y*stride + i - 8
			l[y] = i16{}.SetLo(archsimd.LoadUint16x8Array((*[8]uint16)(p[at:])).BitsToInt16()).
				SetHi(archsimd.LoadUint16x8Array((*[8]uint16)(p[at+8*stride:])).BitsToInt16())
		}
		turnLanes(l)
	}
	n := e.apply(&t, wide)
	if n == 0 {
		archsimd.ClearAVXUpperBits()
		return
	}
	if wide && n <= 3 {
		from, to = 4, 12
	}
	for i := from; i < to; i += 8 {
		l := (*[8]i16)(e.at[i:])
		turnLanes(l)
		for y := range l {
			var t [16]int16
			l[y].StoreArray(&t)
			at := o + y*stride + i - 8
			q, r := (*[8]uint16)(p[at:]), (*[8]uint16)(p[at+8*stride:])
			for x := range q {
				q[x], r[x] = uint16(t[x]), uint16(t[8+x])
			}
		}
	}
	archsimd.ClearAVXUpperBits()
}

// turnLanes transposes the 8x8 values in each half of the lines.
func turnLanes(l *[8]i16) {
	a0, a1 := l[0].InterleaveLoGrouped(l[1]).AsInt32x8(), l[0].InterleaveHiGrouped(l[1]).AsInt32x8()
	a2, a3 := l[2].InterleaveLoGrouped(l[3]).AsInt32x8(), l[2].InterleaveHiGrouped(l[3]).AsInt32x8()
	a4, a5 := l[4].InterleaveLoGrouped(l[5]).AsInt32x8(), l[4].InterleaveHiGrouped(l[5]).AsInt32x8()
	a6, a7 := l[6].InterleaveLoGrouped(l[7]).AsInt32x8(), l[6].InterleaveHiGrouped(l[7]).AsInt32x8()
	b0, b1 := a0.InterleaveLoGrouped(a2).AsInt64x4(), a0.InterleaveHiGrouped(a2).AsInt64x4()
	b2, b3 := a1.InterleaveLoGrouped(a3).AsInt64x4(), a1.InterleaveHiGrouped(a3).AsInt64x4()
	b4, b5 := a4.InterleaveLoGrouped(a6).AsInt64x4(), a4.InterleaveHiGrouped(a6).AsInt64x4()
	b6, b7 := a5.InterleaveLoGrouped(a7).AsInt64x4(), a5.InterleaveHiGrouped(a7).AsInt64x4()
	l[0] = b0.InterleaveLoGrouped(b4).AsInt16x16()
	l[1] = b0.InterleaveHiGrouped(b4).AsInt16x16()
	l[2] = b1.InterleaveLoGrouped(b5).AsInt16x16()
	l[3] = b1.InterleaveHiGrouped(b5).AsInt16x16()
	l[4] = b2.InterleaveLoGrouped(b6).AsInt16x16()
	l[5] = b2.InterleaveHiGrouped(b6).AsInt16x16()
	l[6] = b3.InterleaveLoGrouped(b7).AsInt16x16()
	l[7] = b3.InterleaveHiGrouped(b7).AsInt16x16()
}
