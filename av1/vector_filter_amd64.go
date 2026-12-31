//go:build goexperiment.simd && amd64 && !nosimd

package av1

import (
	"simd/archsimd"
	"unsafe"
)

// edgeLanes filters the samples across an edge for sixteen lines at once.
// v[6] and v[7] are the samples next to the edge.
func edgeLanes(v *[14]i16, taps int, l *limits) {
	wide := func(x int32) i16 { return splat(int16(x)) }
	p1, p0, q0, q1 := v[5], v[6], v[7], v[8]
	near := p1.Sub(p0).Abs().Max(q1.Sub(q0).Abs())
	i := wide(l.i)
	step := p0.Sub(q0).Abs()
	stop := near.Greater(i).ToInt16x16().Or(
		step.Add(step).Add(p1.Sub(q1).Abs().ToBits().ShiftAllRight(1).AsInt16x16()).Greater(wide(l.e)).ToInt16x16())
	hev := near.Greater(wide(l.h))
	flat, flat2 := archsimd.Int16x16{}, archsimd.Int16x16{}
	var p2, q2, p3, q3 i16
	if taps > 4 {
		p2, q2 = v[4], v[9]
		far := p2.Sub(p1).Abs().Max(q2.Sub(q1).Abs())
		spread := near.Max(p2.Sub(p0).Abs()).Max(q2.Sub(q0).Abs())
		if taps > 6 {
			p3, q3 = v[3], v[10]
			far = far.Max(p3.Sub(p2).Abs()).Max(q3.Sub(q2).Abs())
			spread = spread.Max(p3.Sub(p0).Abs()).Max(q3.Sub(q0).Abs())
		}
		stop = stop.Or(far.Greater(i).ToInt16x16())
		flat = wide(l.flat + 1).Greater(spread).ToInt16x16()
	}
	if stop.Equal(splat(-1)).ToInt16x16().Not().IsZero() {
		return
	}

	// The narrow filter.
	half := (l.maxv + 1) >> 1
	lo, hi := wide(-half), wide(half-1)
	f := p1.Sub(q1).Max(lo).Min(hi).Masked(hev)
	d := q0.Sub(p0)
	f = d.Add(d).Add(d).Add(f).Max(lo).Min(hi)
	f1 := f.Add(wide(4)).Min(hi).ShiftAllRight(3)
	f2 := f.Add(wide(3)).Min(hi).ShiftAllRight(3)
	zero, top := archsimd.Int16x16{}, wide(l.maxv)
	n0, m0 := p0.Add(f2).Max(zero).Min(top), q0.Sub(f1).Max(zero).Min(top)
	f = f1.Add(wide(1)).ShiftAllRight(1)
	f = f.Sub(f.Masked(hev))
	n1, m1 := p1.Add(f).Max(zero).Min(top), q1.Sub(f).Max(zero).Min(top)

	flat = flat.AndNot(stop)
	if taps == 4 || flat.IsZero() {
		v[5], v[6] = choose(stop, p1, n1), choose(stop, p0, n0)
		v[7], v[8] = choose(stop, q0, m0), choose(stop, q1, m1)
		return
	}
	n1, n0 = choose(stop, p1, n1), choose(stop, p0, n0)
	m0, m1 = choose(stop, q0, m0), choose(stop, q1, m1)
	four := wide(4)
	if taps == 6 {
		s := p2.Add(p2).Add(p2).Add(p1).Add(p1).Add(p0).Add(p0).Add(q0).Add(four)
		v[5] = choose(flat, shr(s, 3), n1)
		s = s.Sub(p2).Sub(p2).Add(q0).Add(q1)
		v[6] = choose(flat, shr(s, 3), n0)
		s = s.Sub(p2).Sub(p1).Add(q1).Add(q2)
		v[7] = choose(flat, shr(s, 3), m0)
		s = s.Sub(p1).Sub(p0).Add(q2).Add(q2)
		v[8] = choose(flat, shr(s, 3), m1)
		return
	}
	n2, m2 := p2, q2
	s := p3.Add(p3).Add(p3).Add(p2).Add(p2).Add(p1).Add(p0).Add(q0).Add(four)
	n2 = choose(flat, shr(s, 3), n2)
	s = s.Sub(p3).Sub(p2).Add(p1).Add(q1)
	n1 = choose(flat, shr(s, 3), n1)
	s = s.Sub(p3).Sub(p1).Add(p0).Add(q2)
	n0 = choose(flat, shr(s, 3), n0)
	s = s.Sub(p3).Sub(p0).Add(q0).Add(q3)
	m0 = choose(flat, shr(s, 3), m0)
	s = s.Sub(p2).Sub(q0).Add(q1).Add(q3)
	m1 = choose(flat, shr(s, 3), m1)
	s = s.Sub(p1).Sub(q1).Add(q2).Add(q3)
	m2 = choose(flat, shr(s, 3), m2)
	if taps == 14 {
		p4, p5, p6, q4, q5, q6 := v[2], v[1], v[0], v[11], v[12], v[13]
		spread := p4.Sub(p0).Abs().Max(p5.Sub(p0).Abs()).Max(p6.Sub(p0).Abs())
		spread = spread.Max(q4.Sub(q0).Abs()).Max(q5.Sub(q0).Abs()).Max(q6.Sub(q0).Abs())
		flat2 = wide(l.flat + 1).Greater(spread).ToInt16x16().And(flat)
		if !flat2.IsZero() {
			// Sums reach 16 times the largest sample, so they are unsigned.
			s := p6.ShiftAllLeft(3).Sub(p6).Add(p5).Add(p5).Add(p4).Add(p4).
				Add(p3).Add(p2).Add(p1).Add(p0).Add(q0).Add(wide(8))
			v[1] = choose(flat2, shr(s, 4), p5)
			s = s.Sub(p6).Sub(p6).Add(p3).Add(q1)
			v[2] = choose(flat2, shr(s, 4), p4)
			s = s.Sub(p6).Sub(p5).Add(p2).Add(q2)
			v[3] = choose(flat2, shr(s, 4), p3)
			s = s.Sub(p6).Sub(p4).Add(p1).Add(q3)
			n2 = choose(flat2, shr(s, 4), n2)
			s = s.Sub(p6).Sub(p3).Add(p0).Add(q4)
			n1 = choose(flat2, shr(s, 4), n1)
			s = s.Sub(p6).Sub(p2).Add(q0).Add(q5)
			n0 = choose(flat2, shr(s, 4), n0)
			s = s.Sub(p6).Sub(p1).Add(q1).Add(q6)
			m0 = choose(flat2, shr(s, 4), m0)
			s = s.Sub(p5).Sub(p0).Add(q2).Add(q6)
			m1 = choose(flat2, shr(s, 4), m1)
			s = s.Sub(p4).Sub(q0).Add(q3).Add(q6)
			m2 = choose(flat2, shr(s, 4), m2)
			s = s.Sub(p3).Sub(q1).Add(q4).Add(q6)
			v[10] = choose(flat2, shr(s, 4), q3)
			s = s.Sub(p2).Sub(q2).Add(q5).Add(q6)
			v[11] = choose(flat2, shr(s, 4), q4)
			s = s.Sub(p1).Sub(q3).Add(q6).Add(q6)
			v[12] = choose(flat2, shr(s, 4), q5)
		}
	}
	v[4], v[5], v[6] = n2, n1, n0
	v[7], v[8], v[9] = m0, m1, m2
}

func shr(v i16, n uint64) i16 { return v.ToBits().ShiftAllRight(n).AsInt16x16() }

func reachOf(taps int) int {
	switch taps {
	case 4:
		return 2
	case 6:
		return 3
	case 8:
		return 4
	}
	return 7
}

// firstOnly selects the first lanes, for 4, 8 or 12 lines.
var firstOnly = [4][16]int16{1: firstLanes[2], 2: firstLanes[3], 3: {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}}

func filterRowsVector[T sample](pix []T, o, st, n, taps int, l *limits) {
	if bytewise[T]() {
		filterRowsBytes(asBytes(pix), o, st, n, taps, l)
		return
	}
	reach := reachOf(taps)
	keep := max(reach-1, 2)
	var v [14]i16
	p := span(pix, o-reach*st, st, (n+15)&^15, 2*reach)
	o = reach * st
	for ; n >= 16; n -= 16 {
		for i := -reach; i < reach; i++ {
			v[7+i] = loadAt[T](p, o+i*st)
		}
		edgeLanes(&v, taps, l)
		for i := -keep; i < keep; i += 2 {
			store2At[T](p, o+i*st, o+(i+1)*st, v[7+i], v[8+i])
		}
		o += 16
	}
	if n > 0 {
		// The other lanes hold samples that must stay as they are.
		for i := -reach; i < reach; i++ {
			v[7+i] = loadAt[T](p, o+i*st)
		}
		edgeLanes(&v, taps, l)
		only := words(&firstOnly[n>>2&3])
		for i := -keep; i < keep; i += 2 {
			store2At[T](p, o+i*st, o+(i+1)*st, choose(only, v[7+i], loadAt[T](p, o+i*st)), choose(only, v[8+i], loadAt[T](p, o+(i+1)*st)))
		}
	}
	archsimd.ClearAVXUpperBits()
}

// filterColsVector filters n lines, a multiple of four, across a vertical
// edge.
func filterColsVector[T sample](pix []T, o, st, n, taps int, l *limits) {
	if bytewise[T]() {
		filterColsBytes(asBytes(pix), o, st, n, taps, l)
		return
	}
	reach := reachOf(taps)
	for n > 0 {
		m := 16
		if n < 16 {
			m = min(n, 8)
		}
		if reach <= 4 {
			colsNear(pix, o, st, m, taps, l)
		} else {
			colsFar(pix, o, st, m, taps, l)
		}
		archsimd.ClearAVXUpperBits()
		o += m * st
		n -= m
	}
}

// colsNear loads eight samples of each line, lines i and i+8 together. With
// fewer lines, some are loaded more than once.
func colsNear[T sample](pix []T, o, st, n, taps int, l *limits) {
	var v [14]i16
	s := span(pix, o-4, st, 8, n)
	far, k := 0, 7
	switch n {
	case 16:
		far = 8 * st
	case 4:
		k = 3
	}
	at := func(i int) i16 { p := i & k * st; return load8x2At[T](s, p, p+far) }
	v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10] = turn8x8(at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7))
	edgeLanes(&v, taps, l)
	a, b, c, d, e, f, g, h := turn8x8(v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10])
	out := func(i int, v i16) { store8x2At[T](s, i*st, i*st+far, v) }
	out(0, a)
	out(1, b)
	out(2, c)
	out(3, d)
	if n > 4 {
		out(4, e)
		out(5, f)
		out(6, g)
		out(7, h)
	}
}

// colsFar does the same with 16 samples of each line.
func colsFar[T sample](pix []T, o, st, n, taps int, l *limits) {
	var v [14]i16
	var a, b [8]i16
	s := span(pix, o-8, st, 16, n)
	far, k := 0, 7
	switch n {
	case 16:
		far = 8 * st
	case 4:
		k = 3
	}
	for i := range 8 {
		p := i & k * st
		a[i] = loadAt[T](s, p)
		b[i] = loadAt[T](s, p+far)
	}
	turn(&a)
	turn(&b)
	for i := range 7 {
		v[i] = a[i+1].ConcatPermute128Scalars(0, 2, b[i+1])
		v[i+7] = a[i].ConcatPermute128Scalars(1, 3, b[i])
	}
	p7, q7 := a[0].ConcatPermute128Scalars(0, 2, b[0]), a[7].ConcatPermute128Scalars(1, 3, b[7])
	edgeLanes(&v, taps, l)
	a[0], b[0] = p7.ConcatPermute128Scalars(0, 2, v[7]), p7.ConcatPermute128Scalars(1, 3, v[7])
	a[7], b[7] = v[6].ConcatPermute128Scalars(0, 2, q7), v[6].ConcatPermute128Scalars(1, 3, q7)
	for i := 1; i < 7; i++ {
		a[i] = v[i-1].ConcatPermute128Scalars(0, 2, v[i+7])
		b[i] = v[i-1].ConcatPermute128Scalars(1, 3, v[i+7])
	}
	turn(&a)
	if n == 16 {
		turn(&b)
	}
	for i := 0; i < min(n, 8); i += 2 {
		store2At[T](s, i*st, (i+1)*st, a[i], a[i+1])
	}
	if n == 16 {
		for i := 0; i < 8; i += 2 {
			store2At[T](s, far+i*st, far+(i+1)*st, b[i], b[i+1])
		}
	}
}

func turn(v *[8]i16) {
	v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7] = turn8x8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7])
}

func cdefVector[T sample](dst []T, st int, tmp *cdefBlock, w, h int, c *cdefParams) {
	cdefWords(dst, st, tmp, w, h, c, false)
}

// cdefOpenVector needs no marks for samples that do not exist.
func cdefOpenVector[T sample](dst []T, st int, src []T, o, ss, w, h int, c *cdefParams, tmp *cdefBlock) {
	if bytewise[T]() {
		d, s := unsafe.Pointer(&dst[0]), span(src, o-2*ss-2, ss, 20, h+4)
		_ = dst[(h-1)*st+w-1]
		cdefBytes(d, st, unsafe.Add(s, 2*ss+2), ss, w, h, c)
		return
	}
	aroundVector(tmp, src, o-2*ss-2, ss, h)
	cdefWords(dst, st, tmp, w, h, c, true)
}

// cdefBytes filters four lines at a time, all with bytes: what raises a sample
// and what lowers it are added up apart, and neither exceeds 228.
func cdefBytes(dst unsafe.Pointer, st int, src unsafe.Pointer, ss, w, h int, c *cdefParams) {
	pri, sec := archsimd.BroadcastUint8x32(uint8(c.pri)), archsimd.BroadcastUint8x32(uint8(c.sec))
	ps, ts := archsimd.BroadcastUint32x8(uint32(c.priShift)), archsimd.BroadcastUint32x8(uint32(c.secShift))
	pm, tm := archsimd.BroadcastUint8x32(0xff>>(c.priShift&7)), archsimd.BroadcastUint8x32(0xff>>(c.secShift&7))
	eight, low := archsimd.BroadcastUint8x32(8), archsimd.BroadcastUint8x32(15)
	var first [4]int
	var second [8]int
	for k := range 2 {
		o := cdefBytesAt(c.dir+2, k, ss)
		first[2*k], first[2*k+1] = o, -o
		o, p := cdefBytesAt(c.dir+4, k, ss), cdefBytesAt(c.dir, k, ss)
		second[4*k], second[4*k+1], second[4*k+2], second[4*k+3] = o, -o, p, -p
	}
	for y := 0; y < h; y += 4 {
		s := unsafe.Add(src, y*ss)
		px := fourLines(s, ss)
		lo, hi := px, px
		var up, down u8
		if c.pri != 0 {
			var u, d, u0, d0 u8
			for i, o := range &first {
				if i == 2 {
					u0, d0 = u, d
				}
				v := fourLines(unsafe.Add(s, o), ss)
				lo, hi = lo.Min(v), hi.Max(v)
				more, less := v.SubSaturated(px), px.SubSaturated(v)
				far := more.Or(less).ReshapeToUint32s().ShiftRight(ps).ReshapeToUint8s().And(pm)
				most := pri.SubSaturated(far)
				u, d = u.Add(more.Min(most)), d.Add(less.Min(most))
			}
			// Weights of 4 and 2, or of 3 for all.
			if c.priTap[0] == 4 {
				u, d = u.Add(u0), d.Add(d0)
				up, down = u.Add(u), d.Add(d)
			} else {
				up, down = u.Add(u).Add(u), d.Add(d).Add(d)
			}
		}
		if c.sec != 0 {
			var u, d u8
			for i, o := range &second {
				if i == 4 {
					// The nearer ones count twice.
					up, down = up.Add(u), down.Add(d)
				}
				v := fourLines(unsafe.Add(s, o), ss)
				lo, hi = lo.Min(v), hi.Max(v)
				more, less := v.SubSaturated(px), px.SubSaturated(v)
				far := more.Or(less).ReshapeToUint32s().ShiftRight(ts).ReshapeToUint8s().And(tm)
				most := sec.SubSaturated(far)
				u, d = u.Add(more.Min(most)), d.Add(less.Min(most))
			}
			up, down = up.Add(u), down.Add(d)
		}
		rise := up.SubSaturated(down).Add(eight).ReshapeToUint16s().ShiftAllRight(4).ReshapeToUint8s().And(low)
		fall := down.SubSaturated(up).Add(eight).ReshapeToUint16s().ShiftAllRight(4).ReshapeToUint8s().And(low)
		var t [4]uint64
		px.AddSaturated(rise).SubSaturated(fall).Max(lo).Min(hi).ReshapeToUint64s().StoreArray(&t)
		// Ranging over a copy would go through 128-bit moves, which stall here.
		for i := range t {
			p, v := unsafe.Add(dst, (y+i)*st), t[i]
			if w == 8 {
				*(*uint64)(p) = v
			} else {
				*(*uint32)(p) = uint32(v)
			}
		}
	}
	archsimd.ClearAVXUpperBits()
}

// cdefBytesAt is cdefOffsets for a picture with lines of st samples.
func cdefBytesAt(dir, k, st int) int {
	d := &cdefSteps[dir][k]
	return int(d[0])*st + int(d[1])
}

// fourLines returns the first eight bytes of four lines.
func fourLines(p unsafe.Pointer, st int) u8 {
	line := func(i int) archsimd.Uint64x2 {
		return archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(p, i*st))).ReshapeToUint64s()
	}
	a, b := archsimd.Uint64x4{}.SetLo(line(0)).SetHi(line(2)), archsimd.Uint64x4{}.SetLo(line(1)).SetHi(line(3))
	return a.InterleaveLoGrouped(b).ReshapeToUint8s()
}

func cdefWords[T sample](dst []T, st int, tmp *cdefBlock, w, h int, c *cdefParams, open bool) {
	large := splat(cdefLarge)
	pri, sec := splat(int16(c.pri)).ToBits(), splat(int16(c.sec)).ToBits()
	ps, ss := archsimd.BroadcastUint16x16(1<<(15-c.priShift&15)), archsimd.BroadcastUint16x16(1<<(15-c.secShift&15))
	d := span(dst, 0, st, w, h)
	zero, eight := i16{}, splat(8)
	for y := 0; y < h; y += 2 {
		o := cdefOrigin + y*cdefStride
		at := func(o int) i16 {
			return i16{}.SetLo(archsimd.LoadUint16x8Array((*[8]uint16)(tmp[o:])).BitsToInt16()).
				SetHi(archsimd.LoadUint16x8Array((*[8]uint16)(tmp[o+cdefStride:])).BitsToInt16())
		}
		px := at(o)
		seen := func(v i16) i16 {
			if open {
				return v
			}
			return v.IfElse(v.Less(large), px)
		}
		sum, lo, hi := zero, px, px
		for k := range 2 {
			if c.pri != 0 {
				off := cdefOffsets[c.dir+2][k]
				a, b := at(o+off), at(o-off)
				t := constrain(a, px, pri, ps).Add(constrain(b, px, pri, ps))
				sum = sum.Add(t.Mul(splat(int16(c.priTap[k]))))
				lo = lo.Min(a).Min(b)
				hi = hi.Max(seen(a)).Max(seen(b))
			}
			if c.sec != 0 {
				o0, o1 := cdefOffsets[c.dir+4][k], cdefOffsets[c.dir][k]
				a, b, d, e := at(o+o0), at(o-o0), at(o+o1), at(o-o1)
				t := constrain(a, px, sec, ss).Add(constrain(b, px, sec, ss)).
					Add(constrain(d, px, sec, ss)).Add(constrain(e, px, sec, ss))
				if k == 0 {
					t = t.Add(t)
				}
				sum = sum.Add(t)
				lo = lo.Min(a).Min(b).Min(d).Min(e)
				hi = hi.Max(seen(a)).Max(seen(b)).
					Max(seen(d)).Max(seen(e))
			}
		}
		v := px.Add(sum.Add(eight).Add(sum.ShiftAllRight(15)).ShiftAllRight(4)).Max(lo).Min(hi).ToBits()
		if w == 8 {
			store8x2At[T](d, y*st, (y+1)*st, v.BitsToInt16())
			continue
		}
		// Four samples in each half.
		p, q := pointer[T](d, y*st), pointer[T](d, (y+1)*st)
		if bytewise[T]() {
			var t [8]uint32
			v.AsUint8x32().PermuteOrZeroGrouped(mask(&packLo)).ReshapeToUint32s().StoreArray(&t)
			*(*uint32)(p), *(*uint32)(q) = t[0], t[4]
		} else {
			var t [4]uint64
			v.AsUint64x4().StoreArray(&t)
			*(*uint64)(p), *(*uint64)(q) = t[0], t[2]
		}
	}
	archsimd.ClearAVXUpperBits()
}

// constrain limits the difference between a neighbour and a sample. It shifts by
// n with a multiplication by 1<<(15-n), as shifts by a variable count are slow.
func constrain(v, px i16, strength, shift archsimd.Uint16x16) i16 {
	d := v.Sub(px)
	a := d.Abs().ToBits()
	a = a.Min(strength.SubSaturated(a.Add(a).MulHigh(shift)))
	return a.AsInt16x16().MulSign(d)
}

// aroundVector copies the lines of a block with those around it.
func aroundVector[T sample](dst *cdefBlock, src []T, o, st, h int) {
	for y := range h + 4 {
		load(src, o+y*st).ToBits().StoreArray((*[16]uint16)(dst[y*cdefStride:]))
	}
	archsimd.ClearAVXUpperBits()
}

// Weights of the sums along the lines of a direction, in the order that
// interleaving gives.
var (
	costFull   = [8]int32{105, 105, 105, 105, 105, 105, 105, 105}
	costHalf   = [8]int32{105, 105, 105, 105}
	costDiag0  = [8]int32{840, 420, 280, 210, 120, 140, 168, 210}
	costDiag1  = [8]int32{168, 140, 120, 105, 280, 420, 840, 0}
	costSteep0 = [8]int32{420, 210, 140, 105, 140, 210, 420, 0}
)

func directionVector[T sample](img []T, st int, depth uint) (int, uint32) {
	// Numbers with zeroes around them, to be loaded at any position.
	var one, two, side [8][32]int16

	mid, scale := splat(128), splat(1<<(16-depth&15))
	at := func(i int) i16 {
		v := load8x2(img, i*st, (i+4)*st)
		if !bytewise[T]() && depth != 0 {
			v = v.MulHigh(scale)
		}
		return v.Sub(mid)
	}
	r0, r1, r2, r3 := at(0), at(1), at(2), at(3) // lines i and i+4

	put := func(t *[8][32]int16, i, j int, v i16) {
		v.ConcatPermute128Scalars(0, 2, i16{}).StoreArray((*[16]int16)(t[i&7][8:]))
		v.ConcatPermute128Scalars(1, 2, i16{}).StoreArray((*[16]int16)(t[j&7][8:]))
	}
	put(&one, 0, 4, r0)
	put(&one, 1, 5, r1)
	put(&one, 2, 6, r2)
	put(&one, 3, 7, r3)
	put(&two, 0, 2, r0.Add(r1))
	put(&two, 1, 3, r2.Add(r3))
	s0, s1 := r0.ConcatAddPairsGrouped(r1), r2.ConcatAddPairsGrouped(r3)
	zero := archsimd.Int64x4{}
	put(&side, 0, 4, s0.AsInt64x4().InterleaveLoGrouped(zero).AsInt16x16())
	put(&side, 1, 5, s0.AsInt64x4().InterleaveHiGrouped(zero).AsInt16x16())
	put(&side, 2, 6, s1.AsInt64x4().InterleaveLoGrouped(zero).AsInt16x16())
	put(&side, 3, 7, s1.AsInt64x4().InterleaveHiGrouped(zero).AsInt16x16())

	hor := s0.ConcatAddPairsGrouped(s1)
	hor = hor.ConcatAddPairsGrouped(hor)
	ver := r0.Add(r1).Add(r2.Add(r3))
	ver = ver.Add(ver.ConcatPermute128Scalars(1, 0, ver))
	var d0, d1, a0, a1, a2, a3 i16
	for y := range 8 {
		p, q := &one[y], &side[y]
		d0 = d0.Add(words((*[16]int16)(p[8-y:])))
		d1 = d1.Add(words((*[16]int16)(p[1+y:])))
		a0 = a0.Add(words((*[16]int16)(q[8-y:])))
		a1 = a1.Add(words((*[16]int16)(q[1+y:])))
	}
	for j := range 4 {
		p := &two[j]
		a2 = a2.Add(words((*[16]int16)(p[5+j:])))
		a3 = a3.Add(words((*[16]int16)(p[8-j:])))
	}
	cost := func(v i16, w0, w1 *[8]int32) i32 {
		lo, hi := v.InterleaveLoGrouped(i16{}), v.InterleaveHiGrouped(i16{})
		return lo.DotProductPairs(lo).Mul(archsimd.LoadInt32x8Array(w0)).
			Add(hi.DotProductPairs(hi).Mul(archsimd.LoadInt32x8Array(w1)))
	}
	lo := hor.InterleaveLoGrouped(i16{})
	c2 := lo.DotProductPairs(lo).Mul(archsimd.LoadInt32x8Array(&costFull))
	c6 := cost(ver, &costHalf, &costHalf)
	c0, c4 := cost(d0, &costDiag0, &costDiag1), cost(d1, &costDiag0, &costDiag1)
	c1, c3 := cost(a0, &costSteep0, &costHalf), cost(a1, &costSteep0, &costHalf)
	c5, c7 := cost(a2, &costSteep0, &costHalf), cost(a3, &costSteep0, &costHalf)
	a := c0.ConcatAddPairsGrouped(c1).ConcatAddPairsGrouped(c2.ConcatAddPairsGrouped(c3))
	b := c4.ConcatAddPairsGrouped(c5).ConcatAddPairsGrouped(c6.ConcatAddPairsGrouped(c7))
	var sums [8]uint32
	a.ConcatPermute128Scalars(0, 2, b).Add(a.ConcatPermute128Scalars(1, 3, b)).ToBits().StoreArray(&sums)
	archsimd.ClearAVXUpperBits()
	return cdefWinner(&sums)
}

// low8 returns eight samples as numbers of 32 bits.
func low8[T sample](p []T, o int) i32 {
	q := unsafe.Pointer((*[8]T)(p[o:]))
	if bytewise[T]() {
		return archsimd.BroadcastUint64x4(*(*uint64)(q)).AsUint8x32().PermuteOrZeroGrouped(mask(&spreadWide)).AsInt32x8()
	}
	return archsimd.LoadUint16x8Array((*[8]uint16)(q)).ExtendToUint32().BitsToInt32()
}

var spreadWide = func() (t [32]int8) {
	for i := range t {
		t[i] = -1
	}
	for i := range 8 {
		t[4*i] = int8(i)
	}
	return t
}()

func put16[T lane](p []T, o int, v i16) {
	if bytewise[T]() {
		_ = p[o+15]
		join(v, v).GetLo().StoreArray((*[16]uint8)(unsafe.Pointer(&p[o])))
		return
	}
	v.StoreArray((*[16]int16)(unsafe.Pointer((*[16]T)(p[o:]))))
}

// weigh returns the sum of two samples times their weights for 16 positions,
// as two vectors in the order that packing undoes.
func weigh(a, b, k i16) (i32, i32) {
	return a.InterleaveLoGrouped(b).DotProductPairs(k), a.InterleaveHiGrouped(b).DotProductPairs(k)
}

func wienerHVector[T sample](dst []uint16, src []T, f *[4]int32, round, limit int32, shift uint8) {
	x := 0
	k0, k1 := splatPair(f[0], f[1]), splatPair(f[2], f[3])
	rnd, top := splat32(round), splat(int16(limit))
	sh := archsimd.BroadcastUint32x8(uint32(shift))
	for ; x+16 <= len(dst) && x+22 <= len(src); x += 16 {
		s06 := load(src, x).Add(load(src, x+6))
		s15 := load(src, x+1).Add(load(src, x+5))
		s24 := load(src, x+2).Add(load(src, x+4))
		s3 := load(src, x+3)
		a0, a1 := weigh(s06, s15, k0)
		b0, b1 := weigh(s24, s3, k1)
		a0, a1 = a0.Add(b0).Add(rnd).ShiftRight(sh), a1.Add(b1).Add(rnd).ShiftRight(sh)
		put16(dst, x, a0.SaturateToUint16ConcatGrouped(a1).Min(top.ToBits()).AsInt16x16())
	}
	archsimd.ClearAVXUpperBits()
	if x < len(dst) {
		wienerH(dst[x:], src[x:], f, round, limit, shift)
	}
}

func wienerVVector[T sample](dst []T, mid []uint16, f *[4]int32, round, limit int32, shift uint8) {
	x := 0
	k0, k1, k2, k3 := splatPair(f[0], f[1]), splatPair(f[2], f[3]), splatPair(f[2], f[1]), splatPair(f[0], 0)
	rnd, top := splat32(round), splat(int16(limit))
	sh := archsimd.BroadcastUint32x8(uint32(shift))
	m := mid[:6*lrStride+len(dst)]
	for ; x+16 <= len(dst); x += 16 {
		at := func(i int) i16 { return load(m, i*lrStride+x) }
		a0, a1 := weigh(at(0), at(1), k0)
		b0, b1 := weigh(at(2), at(3), k1)
		a0, a1 = a0.Add(b0), a1.Add(b1)
		b0, b1 = weigh(at(4), at(5), k2)
		a0, a1 = a0.Add(b0), a1.Add(b1)
		b0, b1 = weigh(at(6), i16{}, k3)
		a0, a1 = a0.Add(b0).Add(rnd).ShiftRight(sh), a1.Add(b1).Add(rnd).ShiftRight(sh)
		put16(dst, x, a0.SaturateToUint16ConcatGrouped(a1).Min(top.ToBits()).AsInt16x16())
	}
	archsimd.ClearAVXUpperBits()
	if x < len(dst) {
		wienerV(dst[x:], mid[x:], f, round, limit, shift)
	}
}

func sgrStatsVector[T sample](a, b []int32, src []T, st, r int, scale uint32, depth uint8, sum *[2][lrStride]int32) {
	n := 2*r + 1
	m := len(a) + 2*r
	if m+8 > lrStride || (n-1)*st+m+8 > len(src) || len(a)+8 > cap(a) || len(a)+8 > cap(b) {
		sgrStats(a, b, src, st, r, scale, depth, sum)
		return
	}
	for x := 0; x < m; x += 8 {
		s, q := i32{}, i32{}
		for y := range n {
			v := low8(src, y*st+x)
			s = s.Add(v)
			q = q.Add(v.AsInt16x16().DotProductPairs(v.AsInt16x16()))
		}
		s.StoreArray((*[8]int32)(sum[0][x:]))
		q.StoreArray((*[8]int32)(sum[1][x:]))
	}
	area, inv := splat32(9), splat32(455)
	if r == 2 {
		area, inv = splat32(25), splat32(164)
	}
	d1, d2 := archsimd.BroadcastUint32x8(uint32(depth)), archsimd.BroadcastUint32x8(uint32(2*depth))
	r1, r2 := splat32(1<<depth>>1), splat32(1<<(2*depth)>>1)
	k := splat32(int32(scale))
	z0, z1 := archsimd.BroadcastUint32x8(1<<19), archsimd.BroadcastUint32x8(255)
	n0, n1 := archsimd.BroadcastFloat32x8(256), splat32(1)
	end := splat32(1 << 11)
	a, b = a[:cap(a)], b[:cap(b)]
	w := m - 2*r
	for x := 0; x < w; x += 8 {
		s, q := sum[0][x:], sum[1][x:]
		t := archsimd.LoadInt32x8Array((*[8]int32)(s))
		tq := archsimd.LoadInt32x8Array((*[8]int32)(q))
		for i := 1; i < n; i++ {
			t = t.Add(archsimd.LoadInt32x8Array((*[8]int32)(s[i:])))
			tq = tq.Add(archsimd.LoadInt32x8Array((*[8]int32)(q[i:])))
		}
		v, u := tq, t
		if depth > 0 {
			v, u = tq.Add(r2).ShiftRight(d2), t.Add(r1).ShiftRight(d1)
		}
		p := v.Mul(area).Sub(u.AsInt16x16().DotProductPairs(u.AsInt16x16())).Max(i32{})
		z := p.Mul(k).ToBits().Add(z0).ShiftAllRight(20).Min(z1).AsInt32x8()
		// The table of reciprocals. Its ends are 255 and 0.
		c := n0.Div(z.Add(n1).ConvertToFloat32()).Add(archsimd.BroadcastFloat32x8(0.5)).ConvertToInt32()
		c = c.Min(z1.AsInt32x8()).Masked(z.Less(z1.AsInt32x8()))
		c.Mul(t).Mul(inv).Add(end).ToBits().ShiftAllRight(12).AsInt32x8().StoreArray((*[8]int32)(a[x:]))
		c.StoreArray((*[8]int32)(b[x:]))
	}
	archsimd.ClearAVXUpperBits()
}

func loadI(p []int32) i32 { return archsimd.LoadInt32x8Array((*[8]int32)(p)) }

func sgrEvenVector[T sample](t []int32, src []T, a0, a1, b0, b1 []int32) {
	x := 0
	rnd := splat32(1 << 8)
	mix := func(p, q []int32) i32 {
		m := loadI(p[x+1:]).Add(loadI(q[x+1:]))
		s := loadI(p[x:]).Add(loadI(p[x+2:])).Add(loadI(q[x:])).Add(loadI(q[x+2:])).Add(m)
		return s.ShiftAllLeft(2).Add(s).Add(m)
	}
	for ; x+8 <= len(t) && x+8 <= len(src); x += 8 {
		v := mix(b0, b1).AsInt16x16().DotProductPairs(low8(src, x).AsInt16x16())
		mix(a0, a1).Sub(v).Add(rnd).ShiftAllRight(9).StoreArray((*[8]int32)(t[x:]))
	}
	archsimd.ClearAVXUpperBits()
	if x < len(t) {
		sgrEven(t[x:], src[x:], a0[x:], a1[x:], b0[x:], b1[x:])
	}
}

func sgrOddVector[T sample](t []int32, src []T, a, b []int32) {
	x := 0
	rnd := splat32(1 << 7)
	mix := func(p []int32) i32 {
		m := loadI(p[x+1:])
		s := loadI(p[x:]).Add(loadI(p[x+2:])).Add(m)
		return s.ShiftAllLeft(2).Add(s).Add(m)
	}
	for ; x+8 <= len(t) && x+8 <= len(src); x += 8 {
		v := mix(b).AsInt16x16().DotProductPairs(low8(src, x).AsInt16x16())
		mix(a).Sub(v).Add(rnd).ShiftAllRight(8).StoreArray((*[8]int32)(t[x:]))
	}
	archsimd.ClearAVXUpperBits()
	if x < len(t) {
		sgrOdd(t[x:], src[x:], a[x:], b[x:])
	}
}

func sgrFullVector[T sample](t []int32, src []T, a0, a1, a2, b0, b1, b2 []int32) {
	x := 0
	rnd := splat32(1 << 8)
	mix := func(p, q, r []int32) i32 {
		m := loadI(q[x:]).Add(loadI(q[x+1:])).Add(loadI(q[x+2:])).Add(loadI(p[x+1:])).Add(loadI(r[x+1:]))
		c := loadI(p[x:]).Add(loadI(p[x+2:])).Add(loadI(r[x:])).Add(loadI(r[x+2:]))
		return m.Add(c).ShiftAllLeft(2).Sub(c)
	}
	for ; x+8 <= len(t) && x+8 <= len(src); x += 8 {
		v := mix(b0, b1, b2).AsInt16x16().DotProductPairs(low8(src, x).AsInt16x16())
		mix(a0, a1, a2).Sub(v).Add(rnd).ShiftAllRight(9).StoreArray((*[8]int32)(t[x:]))
	}
	archsimd.ClearAVXUpperBits()
	if x < len(t) {
		sgrFull(t[x:], src[x:], a0[x:], a1[x:], a2[x:], b0[x:], b1[x:], b2[x:])
	}
}

func sgrMixVector[T sample](dst, src []T, t0, t1 []int32, w0, w1, maxv int32) {
	x := 0
	k0, k1 := splat32(w0), splat32(w1)
	rnd, top := splat32(1<<10), splat32(maxv)
	join := archsimd.LoadUint32x8Array(&middle)
	at := func(x int) i32 {
		v := loadI(t0[x:]).Mul(k0).Add(loadI(t1[x:]).Mul(k1)).Add(rnd).ShiftAllRight(11)
		return v.Add(low8(src, x)).Min(top)
	}
	for ; x+16 <= len(dst) && x+16 <= len(src); x += 16 {
		v := at(x).SaturateToUint16ConcatGrouped(at(x + 8)).AsUint32x8().Permute(join)
		put16(dst, x, v.AsInt16x16())
	}
	archsimd.ClearAVXUpperBits()
	if x < len(dst) {
		sgrMix(dst[x:], src[x:], t0[x:], t1[x:], w0, w1, maxv)
	}
}

func asBytes[T sample](p []T) []uint8 {
	return unsafe.Slice((*uint8)(unsafe.Pointer(unsafe.SliceData(p))), len(p))
}
