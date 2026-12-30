//go:build goexperiment.simd && amd64 && !nosimd

package av1

import (
	"simd/archsimd"
	"unsafe"
)

// The vector code serves samples of one and of two bytes: it computes with
// lanes of 16 bits, and only the loads and stores differ. It stays with
// registers of 256 bits and clears their upper halves at the end: mixing in
// shorter ones costs far more than it saves.
//
// Predictions may write up to 32 bytes per line, even if the block is
// narrower. What lies to the right of a block is always decoded after it.

type (
	i16 = archsimd.Int16x16
	i32 = archsimd.Int32x8
	u32 = archsimd.Uint32x8
	u8  = archsimd.Uint8x32
)

var hasAVX2 = archsimd.X86.AVX2()

func vectorize[T sample](k *kernels[T], depth int) {
	if !hasAVX2 {
		return
	}
	k.block = blockVector[T]
	k.pair = pairVector[T]
	k.warpBlock = warpBlockVector[T]
	k.warpPair = warpPairVector[T]
	k.average = averageVector[T]
	k.weighted = weightedVector[T]
	k.masked = maskedVector[T]
	k.differenceMask = differenceMaskVector
	k.shrinkMask = shrinkMaskVector

	k.smooth = smoothVector[T]
	k.smoothV = smoothVVector[T]
	k.smoothH = smoothHVector[T]
	k.paeth = paethVector[T]
	k.recursive = recursiveVector[T]
	k.transpose = transposeVector[T]
	k.choose = chooseVector[T]
	k.addAC = addACVector[T]
	k.palette = paletteVector[T]

	k.inverse = inverseVector
	k.turn8 = turn8Vector
	k.addResidue = addResidueVector[T]
	k.addFlat = addFlatVector[T]

	if depth <= 10 {
		// Products of a sample with a weight of six bits have to fit.
		k.blend = blendVector[T]
		k.blendRight = blendRightVector[T]
		k.blendDown = blendDownVector[T]
		k.slant = slantVector[T]
	}

	k.cols = filterColsVector[T]
	k.rows = filterRowsVector[T]
	k.cdef = cdefVector[T]
	k.cdefOpen = cdefOpenVector[T]
	k.direction = directionVector[T]
	k.wienerH = wienerHVector[T]
	k.wienerV = wienerVVector[T]
	k.sgrStats = sgrStatsVector[T]
	k.sgrEven = sgrEvenVector[T]
	k.sgrOdd = sgrOddVector[T]
	k.sgrFull = sgrFullVector[T]
	k.sgrMix = sgrMixVector[T]
}

// lane is what load turns into lanes of 16 bits.
type lane interface{ uint8 | uint16 | int16 }

// bytewise reports the size of T. The compiler knows the answer for each kind
// of samples, and leaves out the branch that does not apply.
func bytewise[T lane]() bool { return unsafe.Sizeof(*new(T)) == 1 }

// load returns the 16 values from p[o] on.
func load[T lane](p []T, o int) i16 {
	_ = p[o+15]
	q := unsafe.Pointer(&p[o])
	if bytewise[T]() {
		return archsimd.LoadUint8x16Array((*[16]uint8)(q)).ExtendToUint16().BitsToInt16()
	}
	return archsimd.LoadInt16x16Array((*[16]int16)(q))
}

// loadBytes returns 32 bytes from p[o] on.
func loadBytes[T lane](p []T, o int) u8 {
	n := 31
	if !bytewise[T]() {
		n = 15
	}
	_ = p[o+n]
	return archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Pointer(&p[o])))
}

// span checks that h lines of n values from p[o] on are there, so that what
// follows can do without a check for each line. The functions whose names end
// in At count from the first value.
func span[T lane](p []T, o, stride, n, h int) unsafe.Pointer {
	_ = p[o+(h-1)*stride+n-1]
	return unsafe.Pointer(&p[o])
}

func pointer[T lane](p unsafe.Pointer, o int) unsafe.Pointer {
	return unsafe.Add(p, o*int(unsafe.Sizeof(*new(T))))
}

func loadAt[T lane](p unsafe.Pointer, o int) i16 {
	if bytewise[T]() {
		return archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(p, o))).ExtendToUint16().BitsToInt16()
	}
	return archsimd.LoadInt16x16Array((*[16]int16)(unsafe.Add(p, 2*o)))
}

func bytesAt(p unsafe.Pointer, o int) u8 {
	return archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Add(p, o)))
}

// whole16 rounds a width up to what the loops over 16 values touch.
func whole16(w int) int { return (w + 15) &^ 15 }

func words(p *[16]int16) i16 { return archsimd.LoadInt16x16Array(p) }

func splat(v int16) i16 { return archsimd.BroadcastInt16x16(v) }

func splat32(v int32) i32 { return archsimd.BroadcastInt32x8(v) }

// splatPair repeats two numbers of 16 bits.
func splatPair(a, b int32) i16 { return splat32(a&0xFFFF | b<<16).AsInt16x16() }

func count32(n int) u32 { return archsimd.BroadcastUint32x8(uint32(n)) }

// laneMask repeats a byte shuffle for both halves of a register.
func laneMask(m ...int8) (t [32]int8) {
	copy(t[:], m)
	copy(t[16:], m)
	return t
}

func mask(p *[32]int8) archsimd.Int8x32 { return archsimd.LoadInt8x32Array(p) }

var (
	packLo = laneMask(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1)
	packHi = laneMask(-1, -1, -1, -1, -1, -1, -1, -1, 0, 2, 4, 6, 8, 10, 12, 14)
	zip    = laneMask(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15)
	middle = [8]uint32{0, 1, 4, 5, 2, 3, 6, 7}
	halves = [8]uint32{0, 1, 2, 3, 2, 3, 4, 5}
	upper  = [8]uint32{4, 5, 6, 7, 6, 7, 6, 7}
)

// swapMiddle exchanges the two quarters in the middle of a register.
func swapMiddle(v i16) i16 {
	return v.AsInt32x8().Permute(archsimd.LoadUint32x8Array(&middle)).AsInt16x16()
}

// join packs the low bytes of a and b.
func join(a, b i16) u8 {
	v := a.AsUint8x32().PermuteOrZeroGrouped(mask(&packLo)).Or(b.AsUint8x32().PermuteOrZeroGrouped(mask(&packHi)))
	return v.ReshapeToUint32s().Permute(archsimd.LoadUint32x8Array(&middle)).ReshapeToUint8s()
}

// store2 stores 16 values at p[a], and then at p[b].
func store2[T lane](p []T, a, b int, v, w i16) {
	_, _ = p[a+15], p[b+15]
	store2At[T](unsafe.Pointer(&p[0]), a, b, v, w)
}

func store2At[T lane](p unsafe.Pointer, a, b int, v, w i16) {
	q, r := pointer[T](p, a), pointer[T](p, b)
	if bytewise[T]() {
		j := join(v, w)
		j.GetLo().StoreArray((*[16]uint8)(q))
		j.GetHi().StoreArray((*[16]uint8)(r))
		return
	}
	v.StoreArray((*[16]int16)(q))
	w.StoreArray((*[16]int16)(r))
}

func clamp(v, top i16) i16 { return v.Max(i16{}).Min(top) }

// Two lines of eight samples share a register, one in each half.

func load8x2[T lane](p []T, a, b int) i16 {
	_, _ = p[a+7], p[b+7]
	return load8x2At[T](unsafe.Pointer(&p[0]), a, b)
}

func load8x2At[T lane](p unsafe.Pointer, a, b int) i16 {
	q, r := pointer[T](p, a), pointer[T](p, b)
	if bytewise[T]() {
		s := archsimd.BroadcastUint64x4(*(*uint64)(q)).AsUint8x32().PermuteOrZeroGrouped(mask(&spreadLow))
		t := archsimd.BroadcastUint64x4(*(*uint64)(r)).AsUint8x32().PermuteOrZeroGrouped(mask(&spreadHigh))
		return s.Or(t).AsInt16x16()
	}
	return i16{}.SetLo(archsimd.LoadInt16x8Array((*[8]int16)(q))).SetHi(archsimd.LoadInt16x8Array((*[8]int16)(r)))
}

var spreadLow, spreadHigh = func() (a, b [32]int8) {
	for i := range a {
		a[i], b[i] = -1, -1
	}
	for i := range 8 {
		a[2*i], b[16+2*i] = int8(i), int8(i)
	}
	return a, b
}()

func store8x2[T lane](p []T, a, b int, v i16) {
	_, _ = p[a+7], p[b+7]
	store8x2At[T](unsafe.Pointer(&p[0]), a, b, v)
}

func store8x2At[T lane](p unsafe.Pointer, a, b int, v i16) {
	q, r := pointer[T](p, a), pointer[T](p, b)
	if bytewise[T]() {
		var t [4]uint64
		v.AsUint8x32().PermuteOrZeroGrouped(mask(&packLo)).ReshapeToUint64s().StoreArray(&t)
		*(*uint64)(q), *(*uint64)(r) = t[0], t[2]
		return
	}
	v.GetLo().StoreArray((*[8]int16)(q))
	v.GetHi().StoreArray((*[8]int16)(r))
}

// store4x4 stores four lines of four samples from p[o] on.
func store4x4[T lane](p []T, o, stride int, v i16) {
	_ = p[o+3*stride+3]
	store4x4At[T](unsafe.Pointer(&p[0]), o, stride, v)
}

func store4x4At[T lane](p unsafe.Pointer, o, stride int, v i16) {
	a, b := pointer[T](p, o), pointer[T](p, o+stride)
	c, d := pointer[T](p, o+2*stride), pointer[T](p, o+3*stride)
	if bytewise[T]() {
		var t [8]uint32
		v.AsUint8x32().PermuteOrZeroGrouped(mask(&packLo)).ReshapeToUint32s().StoreArray(&t)
		*(*uint32)(a), *(*uint32)(b), *(*uint32)(c), *(*uint32)(d) = t[0], t[1], t[4], t[5]
		return
	}
	var t [4]uint64
	v.AsUint64x4().StoreArray(&t)
	*(*uint64)(a), *(*uint64)(b), *(*uint64)(c), *(*uint64)(d) = t[0], t[1], t[2], t[3]
}

// load4x4At is the reverse of store4x4At.
func load4x4At[T lane](p unsafe.Pointer, o, stride int) i16 {
	a, b := pointer[T](p, o), pointer[T](p, o+stride)
	c, d := pointer[T](p, o+2*stride), pointer[T](p, o+3*stride)
	if bytewise[T]() {
		s := uint64(*(*uint32)(a)) | uint64(*(*uint32)(b))<<32
		t := uint64(*(*uint32)(c)) | uint64(*(*uint32)(d))<<32
		u := archsimd.BroadcastUint64x4(s).AsUint8x32().PermuteOrZeroGrouped(mask(&spreadLow))
		w := archsimd.BroadcastUint64x4(t).AsUint8x32().PermuteOrZeroGrouped(mask(&spreadHigh))
		return u.Or(w).AsInt16x16()
	}
	t := [4]uint64{*(*uint64)(a), *(*uint64)(b), *(*uint64)(c), *(*uint64)(d)}
	return archsimd.LoadUint64x4Array(&t).AsInt16x16()
}

// put stores the first w samples of v: 16, or two or four short lines.
func put[T sample](p []T, o, stride, w int, v i16) {
	switch w {
	case 8:
		store8x2(p, o, o+stride, v)
	case 4:
		store4x4(p, o, stride, v)
	default:
		put16(p, o, v)
	}
}

// weave puts the bytes of two lines side by side.
func weave(a, b i16) u8 { return a.Or(b.ShiftAllLeft(8)).AsUint8x32() }

func bytePair(a, b int8) archsimd.Int8x32 {
	return splat(int16(a)&0xFF | int16(b)<<8).AsInt8x32()
}

// pairsAt[i] picks bytes i+k and i+k+1 for lane k.
var pairsAt = func() (t [7][32]int8) {
	for i := range t {
		for k := range 8 {
			t[i][2*k], t[i][2*k+1] = int8(i+k), int8(i+k+1)
			t[i][16+2*k], t[i][17+2*k] = int8(i+k), int8(i+k+1)
		}
	}
	return t
}()

// finish is how a filter makes numbers of 16 bits of its sums: it adds,
// shifts, and limits the result.
type finish struct {
	add     int32
	shift   int
	low, up int16
}

func across[D lane, S lane](dst []D, ds int, src []S, o, ss, w, h int, f *[8]int8, e finish) {
	if bytewise[S]() {
		acrossBytes(dst, ds, src, o-3, ss, w, h, f, e)
	} else {
		acrossWords(dst, ds, src, o-3, ss, w, h, f, e)
	}
}

func down[D lane, S lane](dst []D, ds int, src []S, o, ss, w, h int, f *[8]int8, e finish) {
	if bytewise[S]() {
		downBytes(dst, ds, src, o-3*ss, ss, w, h, f, e)
	} else {
		downWords(dst, ds, src, o-3*ss, ss, w, h, f, e)
	}
}

func acrossBytes[D lane, S lane](dst []D, ds int, src []S, o, ss, w, h int, f *[8]int8, e finish) {
	add, scale, low, up := splat(int16(e.add)), splat(1<<(16-e.shift)), splat(e.low), splat(e.up)
	from, to := span(src, o, ss, whole16(w)+16, h), span(dst, 0, ds, whole16(w), h)
	order := archsimd.LoadUint32x8Array(&halves)
	if f[0]|f[7] == 0 {
		// Most filters have six taps.
		c0, c1, c2 := bytePair(f[1], f[2]), bytePair(f[3], f[4]), bytePair(f[5], f[6])
		m0, m1, m2 := mask(&pairsAt[1]), mask(&pairsAt[3]), mask(&pairsAt[5])
		line := func(p int) i16 {
			v := bytesAt(from, p).ReshapeToUint32s().Permute(order).ReshapeToUint8s()
			a := v.PermuteOrZeroGrouped(m0).DotProductPairsSaturated(c0)
			b := v.PermuteOrZeroGrouped(m1).DotProductPairsSaturated(c1)
			c := v.PermuteOrZeroGrouped(m2).DotProductPairsSaturated(c2)
			return a.Add(c).Add(b).Add(add).MulHigh(scale).Max(low).Min(up)
		}
		for y := 0; y < h; y += 2 {
			next := min(y+1, h-1)
			for x := 0; x < w; x += 16 {
				store2At[D](to, y*ds+x, next*ds+x, line(y*ss+x), line(next*ss+x))
			}
		}
		return
	}
	c0, c1, c2, c3 := bytePair(f[0], f[1]), bytePair(f[2], f[3]), bytePair(f[4], f[5]), bytePair(f[6], f[7])
	m0, m1, m2, m3 := mask(&pairsAt[0]), mask(&pairsAt[2]), mask(&pairsAt[4]), mask(&pairsAt[6])
	line := func(p int) i16 {
		v := bytesAt(from, p).ReshapeToUint32s().Permute(order).ReshapeToUint8s()
		a := v.PermuteOrZeroGrouped(m0).DotProductPairsSaturated(c0)
		b := v.PermuteOrZeroGrouped(m1).DotProductPairsSaturated(c1)
		c := v.PermuteOrZeroGrouped(m2).DotProductPairsSaturated(c2)
		d := v.PermuteOrZeroGrouped(m3).DotProductPairsSaturated(c3)
		return a.Add(d).Add(b.Add(c)).Add(add).MulHigh(scale).Max(low).Min(up)
	}
	for y := 0; y < h; y += 2 {
		next := min(y+1, h-1)
		for x := 0; x < w; x += 16 {
			store2At[D](to, y*ds+x, next*ds+x, line(y*ss+x), line(next*ss+x))
		}
	}
}

// downBytes works on two lines at a time, and all blocks have an even number
// of them.
func downBytes[D lane, S lane](dst []D, ds int, src []S, o, ss, w, h int, f *[8]int8, e finish) {
	add, scale, low, up := splat(int16(e.add)), splat(1<<(16-e.shift)), splat(e.low), splat(e.up)
	first, last := 0, h+7
	if f[0]|f[7] == 0 {
		first, last = ss, h+5
	}
	from, to := span(src, o+first, ss, whole16(w), last), span(dst, 0, ds, whole16(w), h)
	if f[0]|f[7] == 0 {
		c0, c1, c2 := bytePair(f[1], f[2]), bytePair(f[3], f[4]), bytePair(f[5], f[6])
		for x := 0; x < w; x += 16 {
			q := x
			r0, r1, r2, r3, r := loadAt[S](from, q), loadAt[S](from, q+ss), loadAt[S](from, q+2*ss), loadAt[S](from, q+3*ss), loadAt[S](from, q+4*ss)
			p0, p1, p2, p3 := weave(r0, r1), weave(r1, r2), weave(r2, r3), weave(r3, r)
			q += 5 * ss
			for y := 0; y < h; y += 2 {
				s, t := loadAt[S](from, q), loadAt[S](from, q+ss)
				q += 2 * ss
				p4, p5 := weave(r, s), weave(s, t)
				r = t
				a := p0.DotProductPairsSaturated(c0).Add(p4.DotProductPairsSaturated(c2)).Add(p2.DotProductPairsSaturated(c1))
				b := p1.DotProductPairsSaturated(c0).Add(p5.DotProductPairsSaturated(c2)).Add(p3.DotProductPairsSaturated(c1))
				store2At[D](to, y*ds+x, (y+1)*ds+x, a.Add(add).MulHigh(scale).Max(low).Min(up), b.Add(add).MulHigh(scale).Max(low).Min(up))
				p0, p1, p2, p3 = p2, p3, p4, p5
			}
		}
		return
	}
	c0, c1, c2, c3 := bytePair(f[0], f[1]), bytePair(f[2], f[3]), bytePair(f[4], f[5]), bytePair(f[6], f[7])
	for x := 0; x < w; x += 16 {
		q := x
		r := loadAt[S](from, q+6*ss)
		var p0, p1, p2, p3, p4, p5 u8
		{
			r0, r1, r2, r3 := loadAt[S](from, q), loadAt[S](from, q+ss), loadAt[S](from, q+2*ss), loadAt[S](from, q+3*ss)
			r4, r5 := loadAt[S](from, q+4*ss), loadAt[S](from, q+5*ss)
			p0, p1, p2, p3, p4, p5 = weave(r0, r1), weave(r1, r2), weave(r2, r3), weave(r3, r4), weave(r4, r5), weave(r5, r)
		}
		q += 7 * ss
		for y := 0; y < h; y += 2 {
			s, t := loadAt[S](from, q), loadAt[S](from, q+ss)
			q += 2 * ss
			p6, p7 := weave(r, s), weave(s, t)
			r = t
			a := p0.DotProductPairsSaturated(c0).Add(p6.DotProductPairsSaturated(c3)).
				Add(p2.DotProductPairsSaturated(c1).Add(p4.DotProductPairsSaturated(c2)))
			b := p1.DotProductPairsSaturated(c0).Add(p7.DotProductPairsSaturated(c3)).
				Add(p3.DotProductPairsSaturated(c1).Add(p5.DotProductPairsSaturated(c2)))
			store2At[D](to, y*ds+x, (y+1)*ds+x, a.Add(add).MulHigh(scale).Max(low).Min(up), b.Add(add).MulHigh(scale).Max(low).Min(up))
			p0, p1, p2, p3, p4, p5 = p2, p3, p4, p5, p6, p7
		}
	}
}

func acrossWords[D lane, S lane](dst []D, ds int, src []S, o, ss, w, h int, f *[8]int8, e finish) {
	add, sh := splat32(e.add), count32(e.shift)
	low, up := splat32(int32(e.low)), splat32(int32(e.up))
	c0, c1 := splatPair(int32(f[0]), int32(f[1])), splatPair(int32(f[2]), int32(f[3]))
	c2, c3 := splatPair(int32(f[4]), int32(f[5])), splatPair(int32(f[6]), int32(f[7]))
	from, to := span(src, o, ss, whole16(w)+8, h), span(dst, 0, ds, whole16(w), h)
	half := splat32(0xFFFF)
	some := func(q int) i32 {
		return loadAt[S](from, q).DotProductPairs(c0).Add(loadAt[S](from, q+2).DotProductPairs(c1)).
			Add(loadAt[S](from, q+4).DotProductPairs(c2).Add(loadAt[S](from, q+6).DotProductPairs(c3))).
			Add(add).ShiftRight(sh).Max(low).Min(up)
	}
	line := func(q int) i16 {
		// The first are the results for even samples, the others for odd ones.
		return some(q).And(half).Or(some(q + 1).ShiftAllLeft(16)).AsInt16x16()
	}
	for y := 0; y < h; y += 2 {
		next := min(y+1, h-1)
		for x := 0; x < w; x += 16 {
			store2At[D](to, y*ds+x, next*ds+x, line(y*ss+x), line(next*ss+x))
		}
	}
}

func downWords[D lane, S lane](dst []D, ds int, src []S, o, ss, w, h int, f *[8]int8, e finish) {
	add, sh, low, up := splat32(e.add), count32(e.shift), splat(e.low), splat(e.up)
	c0, c1 := splatPair(int32(f[0]), int32(f[1])), splatPair(int32(f[2]), int32(f[3]))
	c2, c3 := splatPair(int32(f[4]), int32(f[5])), splatPair(int32(f[6]), int32(f[7]))
	six := f[0]|f[7] == 0
	if six {
		c0, c1, c2 = splatPair(int32(f[1]), int32(f[2])), splatPair(int32(f[3]), int32(f[4])), splatPair(int32(f[5]), int32(f[6]))
		o += ss
	}
	n := h + 7
	if six {
		n = h + 5
	}
	from, to := span(src, o, ss, whole16(w), n), span(dst, 0, ds, whole16(w), h)
	line := func(q int) i16 {
		r0, r1, r2, r3 := loadAt[S](from, q), loadAt[S](from, q+ss), loadAt[S](from, q+2*ss), loadAt[S](from, q+3*ss)
		q += 4 * ss
		r4, r5 := loadAt[S](from, q), loadAt[S](from, q+ss)
		a := r0.InterleaveLoGrouped(r1).DotProductPairs(c0).Add(r2.InterleaveLoGrouped(r3).DotProductPairs(c1)).
			Add(r4.InterleaveLoGrouped(r5).DotProductPairs(c2)).Add(add)
		b := r0.InterleaveHiGrouped(r1).DotProductPairs(c0).Add(r2.InterleaveHiGrouped(r3).DotProductPairs(c1)).
			Add(r4.InterleaveHiGrouped(r5).DotProductPairs(c2)).Add(add)
		if !six {
			r6, r7 := loadAt[S](from, q+2*ss), loadAt[S](from, q+3*ss)
			a = a.Add(r6.InterleaveLoGrouped(r7).DotProductPairs(c3))
			b = b.Add(r6.InterleaveHiGrouped(r7).DotProductPairs(c3))
		}
		return a.ShiftRight(sh).SaturateToInt16ConcatGrouped(b.ShiftRight(sh)).Max(low).Min(up)
	}
	for x := 0; x < w; x += 16 {
		for y := 0; y < h; y += 2 {
			store2At[D](to, y*ds+x, (y+1)*ds+x, line(y*ss+x), line((y+1)*ss+x))
		}
	}
}

// columns filters samples of 8 bits in columns of eight, with two lines in a
// register. What lies between the two directions is then small and in one piece.
func columns[D, S lane](dst []D, ds int, src []S, o, ss, w, h int, fh, fv *[8]int8, mid []int16, first, only, second finish) {
	left, up, n := 3, 3, h+7
	switch {
	case fv == nil:
		up, n = 0, h
	case fv[0]|fv[7] == 0:
		up, n = 2, h+5
	}
	if fh == nil {
		left = 0
	}
	w = max(w, 8)
	from, to := span(src, o-up*ss-left, ss, w+8, n), span(dst, 0, ds, w, h)
	line := unsafe.Pointer((*[8 * (128 + 8)]int16)(mid))
	for x := 0; x < w; x += 8 {
		s, d := pointer[S](from, x), pointer[D](to, x)
		switch {
		case fv == nil:
			across8[D](d, ds, s, ss, h, fh, only)
		case fh == nil:
			downBytes8[D](d, ds, s, ss, h, fv, only)
		default:
			across8[int16](line, 8, s, ss, n, fh, first)
			downWords8[D](d, ds, line, h, fv, second)
		}
	}
}

// twoLines returns 16 bytes from o and 16 from o+ss on.
func twoLines(p unsafe.Pointer, o, ss int) u8 {
	return u8{}.SetLo(archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(p, o)))).SetHi(archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(p, o+ss))))
}

// weaveLow puts the first eight bytes of the lines in a and b side by side.
func weaveLow(a, b u8) u8 {
	return a.ReshapeToUint64s().InterleaveLoGrouped(b.ReshapeToUint64s()).ReshapeToUint8s().PermuteOrZeroGrouped(mask(&pairs))
}

var pairs = laneMask(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15)

func across8[D lane](to unsafe.Pointer, ds int, from unsafe.Pointer, ss, h int, f *[8]int8, e finish) {
	add, scale, low, up := splat(int16(e.add)), splat(1<<(16-e.shift)), splat(e.low), splat(e.up)
	if f[0]|f[7] == 0 {
		c0, c1, c2 := bytePair(f[1], f[2]), bytePair(f[3], f[4]), bytePair(f[5], f[6])
		m0, m1, m2 := mask(&pairsAt[1]), mask(&pairsAt[3]), mask(&pairsAt[5])
		for y := 0; y < h; y += 2 {
			next := 1
			if y+1 == h {
				next = 0
			}
			v := twoLines(from, y*ss, next*ss)
			a := v.PermuteOrZeroGrouped(m0).DotProductPairsSaturated(c0)
			b := v.PermuteOrZeroGrouped(m1).DotProductPairsSaturated(c1)
			c := v.PermuteOrZeroGrouped(m2).DotProductPairsSaturated(c2)
			store8x2At[D](to, y*ds, (y+next)*ds, a.Add(c).Add(b).Add(add).MulHigh(scale).Max(low).Min(up))
		}
		return
	}
	c0, c1, c2, c3 := bytePair(f[0], f[1]), bytePair(f[2], f[3]), bytePair(f[4], f[5]), bytePair(f[6], f[7])
	m0, m1, m2, m3 := mask(&pairsAt[0]), mask(&pairsAt[2]), mask(&pairsAt[4]), mask(&pairsAt[6])
	for y := 0; y < h; y += 2 {
		next := 1
		if y+1 == h {
			next = 0
		}
		v := twoLines(from, y*ss, next*ss)
		a := v.PermuteOrZeroGrouped(m0).DotProductPairsSaturated(c0)
		b := v.PermuteOrZeroGrouped(m1).DotProductPairsSaturated(c1)
		c := v.PermuteOrZeroGrouped(m2).DotProductPairsSaturated(c2)
		d := v.PermuteOrZeroGrouped(m3).DotProductPairsSaturated(c3)
		store8x2At[D](to, y*ds, (y+next)*ds, a.Add(d).Add(b.Add(c)).Add(add).MulHigh(scale).Max(low).Min(up))
	}
}

func downBytes8[D lane](to unsafe.Pointer, ds int, from unsafe.Pointer, ss, h int, f *[8]int8, e finish) {
	add, scale, low, up := splat(int16(e.add)), splat(1<<(16-e.shift)), splat(e.low), splat(e.up)
	at := func(i int) u8 { return weaveLow(twoLines(from, i*ss, ss), twoLines(from, (i+1)*ss, ss)) }
	p0, p1 := at(0), at(2)
	if f[0]|f[7] == 0 {
		c0, c1, c2 := bytePair(f[1], f[2]), bytePair(f[3], f[4]), bytePair(f[5], f[6])
		for y := 0; y < h; y += 2 {
			p2 := at(y + 4)
			v := p0.DotProductPairsSaturated(c0).Add(p2.DotProductPairsSaturated(c2)).Add(p1.DotProductPairsSaturated(c1))
			store8x2At[D](to, y*ds, (y+1)*ds, v.Add(add).MulHigh(scale).Max(low).Min(up))
			p0, p1 = p1, p2
		}
		return
	}
	c0, c1, c2, c3 := bytePair(f[0], f[1]), bytePair(f[2], f[3]), bytePair(f[4], f[5]), bytePair(f[6], f[7])
	p2 := at(4)
	for y := 0; y < h; y += 2 {
		p3 := at(y + 6)
		v := p0.DotProductPairsSaturated(c0).Add(p3.DotProductPairsSaturated(c3)).
			Add(p1.DotProductPairsSaturated(c1).Add(p2.DotProductPairsSaturated(c2)))
		store8x2At[D](to, y*ds, (y+1)*ds, v.Add(add).MulHigh(scale).Max(low).Min(up))
		p0, p1, p2 = p1, p2, p3
	}
}

// downWords8 filters lines of eight numbers without gaps between them.
func downWords8[D lane](to unsafe.Pointer, ds int, from unsafe.Pointer, h int, f *[8]int8, e finish) {
	add, sh := splat32(e.add), count32(e.shift)
	at := func(i int) (i16, i16) {
		a, b := loadAt[int16](from, 8*i), loadAt[int16](from, 8*i+8)
		return a.InterleaveLoGrouped(b), a.InterleaveHiGrouped(b)
	}
	a0, b0 := at(0)
	a1, b1 := at(2)
	if f[0]|f[7] == 0 {
		c0, c1, c2 := splatPair(int32(f[1]), int32(f[2])), splatPair(int32(f[3]), int32(f[4])), splatPair(int32(f[5]), int32(f[6]))
		for y := 0; y < h; y += 2 {
			a2, b2 := at(y + 4)
			a := a0.DotProductPairs(c0).Add(a1.DotProductPairs(c1)).Add(a2.DotProductPairs(c2)).Add(add)
			b := b0.DotProductPairs(c0).Add(b1.DotProductPairs(c1)).Add(b2.DotProductPairs(c2)).Add(add)
			storeSums[D](to, y*ds, ds, a.ShiftRight(sh), b.ShiftRight(sh))
			a0, b0, a1, b1 = a1, b1, a2, b2
		}
		return
	}
	c0, c1 := splatPair(int32(f[0]), int32(f[1])), splatPair(int32(f[2]), int32(f[3]))
	c2, c3 := splatPair(int32(f[4]), int32(f[5])), splatPair(int32(f[6]), int32(f[7]))
	a2, b2 := at(4)
	for y := 0; y < h; y += 2 {
		a3, b3 := at(y + 6)
		a := a0.DotProductPairs(c0).Add(a1.DotProductPairs(c1)).Add(a2.DotProductPairs(c2).Add(a3.DotProductPairs(c3))).Add(add)
		b := b0.DotProductPairs(c0).Add(b1.DotProductPairs(c1)).Add(b2.DotProductPairs(c2).Add(b3.DotProductPairs(c3))).Add(add)
		storeSums[D](to, y*ds, ds, a.ShiftRight(sh), b.ShiftRight(sh))
		a0, b0, a1, b1, a2, b2 = a1, b1, a2, b2, a3, b3
	}
}

// storeSums stores two lines of eight values, limited to the range of the type.
func storeSums[D lane](to unsafe.Pointer, o, ds int, a, b i32) {
	v := a.SaturateToInt16ConcatGrouped(b)
	if bytewise[D]() {
		v = clamp(v, splat(255))
	}
	store8x2At[D](to, o, o+ds, v)
}

func blockVector[T sample](dst []T, ds int, src []T, o, ss, w, h int, fh, fv *[8]int8, mid []int16, depth int) {
	bits, _ := pairFormat(depth)
	top := int16(1)<<depth - 1
	switch {
	case bytewise[T]() && (fh != nil && fv != nil || w <= 8 && (fh != nil || fv != nil)):
		only := finish{32, 6, 0, 255}
		if fv == nil {
			only.add = 34
		}
		columns(dst, ds, src, o, ss, w, h, fh, fv, mid, finish{2, 2, -32768, 32767}, only, finish{512, 10, 0, 255})
	case fh != nil && fv != nil:
		shift := 6 - bits
		across(mid, midStride, src, o-3*ss, ss, w, h+7, fh, finish{1 << shift >> 1, shift, -32768, 32767})
		down(dst, ds, mid, 3*midStride, midStride, w, h, fv, finish{1 << (6 + bits) >> 1, 6 + bits, 0, top})
	case fh != nil:
		across(dst, ds, src, o, ss, w, h, fh, finish{32 + 1<<(6-bits)>>1, 6, 0, top})
	case fv != nil:
		down(dst, ds, src, o, ss, w, h, fv, finish{32, 6, 0, top})
	default:
		copyLines(dst, ds, src, o, ss, w, h)
	}
	archsimd.ClearAVXUpperBits()
}

func copyLines[T sample](dst []T, ds int, src []T, o, ss, w, h int) {
	step := int(32 / unsafe.Sizeof(src[0]))
	n := (w + step - 1) &^ (step - 1)
	p, q := span(src, o, ss, n, h), span(dst, 0, ds, n, h)
	for x := 0; x < w; x += step {
		for y := range h {
			bytesAt(p, int(unsafe.Sizeof(src[0]))*(y*ss+x)).StoreArray((*[32]uint8)(pointer[T](q, y*ds+x)))
		}
	}
}

func pairVector[T sample](dst []int16, src []T, o, ss, w, h int, fh, fv *[8]int8, mid []int16, depth int) {
	bits, bias := pairFormat(depth)
	shift := 6 - bits
	first := finish{1 << shift >> 1, shift, -32768, 32767}
	only := first
	only.add -= bias << shift
	switch {
	case bytewise[T]() && (fh != nil && fv != nil || w <= 8 && (fh != nil || fv != nil)):
		columns(dst, w, src, o, ss, w, h, fh, fv, mid, first, only, finish{32, 6, -32768, 32767})
	case fh != nil && fv != nil:
		across(mid, midStride, src, o-3*ss, ss, w, h+7, fh, first)
		down(dst, w, mid, 3*midStride, midStride, w, h, fv, finish{32 - bias<<6, 6, -32768, 32767})
	case fh != nil:
		across(dst, w, src, o, ss, w, h, fh, only)
	case fv != nil:
		down(dst, w, src, o, ss, w, h, fv, only)
	default:
		m, b := splat(1<<bits), splat(int16(bias))
		for y := range h {
			for x := 0; x < w; x += 16 {
				load(src, o+y*ss+x).Mul(m).Sub(b).StoreArray((*[16]int16)(dst[y*w+x:]))
			}
		}
	}
	archsimd.ClearAVXUpperBits()
}

// warpWords holds the warp filters with 16 bits for each tap.
var warpWords = func() (t [len(warpFilters)][8]int16) {
	for i := range t {
		for k, v := range warpFilters[i] {
			t[i][k] = int16(v)
		}
	}
	return t
}()

func warpTaps(f, step int) (a, b, c, d i16) {
	at := func(i int) i16 {
		p, q := &warpWords[64+(f+i*step+512)>>10], &warpWords[64+(f+(i+4)*step+512)>>10]
		return i16{}.SetLo(archsimd.LoadInt16x8Array(p)).SetHi(archsimd.LoadInt16x8Array(q))
	}
	return at(0), at(1), at(2), at(3)
}

func warpAcrossVector[T sample](mid *[16 * 8]int16, src []T, o, ss int, m *[4]int16, fx, bits int) {
	o -= 3*ss + 3
	if bytewise[T]() {
		warpAcrossBytes(mid, span(src, o, ss, 16, 15), ss, int(m[0]), int(m[1]), fx)
		return
	}
	shift := 7 - bits
	add, sh := splat32(1<<shift>>1), count32(shift)
	low, high := archsimd.LoadUint32x8Array(&halves), archsimd.LoadUint32x8Array(&upper)
	var rows [2]i32
	for y := range 16 {
		k := min(y, 14)
		v := load(src, o+k*ss).AsInt32x8()
		p, q := v.Permute(low).AsUint8x32(), v.Permute(high).AsUint8x32()
		f0, f1, f2, f3 := warpTaps(fx+k*int(m[1]), int(m[0]))
		a := p.AsInt16x16().DotProductPairs(f0).ConcatAddPairsGrouped(q.ConcatShiftBytesRightGrouped(p, 2).AsInt16x16().DotProductPairs(f1))
		b := q.ConcatShiftBytesRightGrouped(p, 4).AsInt16x16().DotProductPairs(f2).
			ConcatAddPairsGrouped(q.ConcatShiftBytesRightGrouped(p, 6).AsInt16x16().DotProductPairs(f3))
		rows[y&1] = a.ConcatAddPairsGrouped(b).Add(add).ShiftRight(sh)
		if y&1 != 0 {
			swapMiddle(rows[0].SaturateToInt16ConcatGrouped(rows[1])).StoreArray((*[16]int16)(mid[(y-1)*8:]))
		}
	}
}

// warpBytes holds the warp filters, with one more behind the last. Taps that are
// four apart are next to each other: such pairs never sum up to more than
// 32767.
var warpBytes = func() (t [len(warpFilters) + 1][8]int8) {
	for i, f := range warpFilters {
		for k, v := range f {
			t[i][k&3*2+k>>2] = v
		}
	}
	return
}()

// warpWindows picks the samples for the first four and the last four filters.
var warpWindows = func() (t [2][32]int8) {
	for i := range t {
		for k := range 32 {
			t[i][k] = int8(4*i + k>>3 + k&7>>1 + k&1*4)
		}
	}
	return
}()

var warpOrder = [8]uint32{0, 4, 1, 5, 2, 6, 3, 7}

func warpAcrossBytes(mid *[16 * 8]int16, from unsafe.Pointer, ss, step, slope, fx int) {
	m0, m1 := mask(&warpWindows[0]), mask(&warpWindows[1])
	// The sums have a range of less than 1<<16, but reach beyond 1<<15.
	bias, back := splat(1<<14-4), splat(1<<11)
	order := archsimd.LoadUint32x8Array(&warpOrder)
	line := func(y int) i16 {
		row := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(from, y*ss)))
		v := u8{}.SetLo(row).SetHi(row)
		f := fx + y*slope + 512
		at := func(i int) archsimd.Int8x16 {
			return archsimd.LoadInt8x16Array((*[16]int8)(unsafe.Pointer(&warpBytes[64+(f+i*step)>>10])))
		}
		four := func(i int) archsimd.Int8x32 {
			a := archsimd.Int8x32{}.SetLo(at(i)).SetHi(at(i + 2)).AsInt64x4()
			b := archsimd.Int8x32{}.SetLo(at(i + 1)).SetHi(at(i + 3)).AsInt64x4()
			return a.InterleaveLoGrouped(b).AsInt8x32()
		}
		return v.PermuteOrZeroGrouped(m0).DotProductPairsSaturated(four(0)).
			ConcatAddPairsGrouped(v.PermuteOrZeroGrouped(m1).DotProductPairsSaturated(four(4)))
	}
	for y := 0; y < 16; y += 2 {
		s := line(y).ConcatAddPairsGrouped(line(min(y+1, 14)))
		s = s.Sub(bias).ShiftAllRight(3).Add(back)
		s.AsInt32x8().Permute(order).StoreArray((*[8]int32)(unsafe.Pointer(&mid[8*y])))
	}
}

// warpDown calls out with two lines at a time.
func warpDown(mid *[16 * 8]int16, m *[4]int16, fy int, add int32, shift int, out *[4]i16) {
	round, sh := splat32(add), count32(shift)
	var in [14]i16
	for i := range &in {
		in[i] = swapMiddle(words((*[16]int16)(mid[i*8:]))).AsUint8x32().PermuteOrZeroGrouped(mask(&zip)).AsInt16x16()
	}
	var rows [2]i32
	for y := range 8 {
		f0, f1, f2, f3 := warpTaps(fy+y*int(m[3]), int(m[2]))
		// Turn the filters, so that each has its first two taps in one place.
		a, b := f0.AsInt32x8().InterleaveLoGrouped(f1.AsInt32x8()).AsInt64x4(), f0.AsInt32x8().InterleaveHiGrouped(f1.AsInt32x8()).AsInt64x4()
		c, d := f2.AsInt32x8().InterleaveLoGrouped(f3.AsInt32x8()).AsInt64x4(), f2.AsInt32x8().InterleaveHiGrouped(f3.AsInt32x8()).AsInt64x4()
		s := in[y].DotProductPairs(a.InterleaveLoGrouped(c).AsInt16x16()).
			Add(in[y+2].DotProductPairs(a.InterleaveHiGrouped(c).AsInt16x16())).
			Add(in[y+4].DotProductPairs(b.InterleaveLoGrouped(d).AsInt16x16())).
			Add(in[y+6].DotProductPairs(b.InterleaveHiGrouped(d).AsInt16x16()))
		rows[y&1] = s.Add(round).ShiftRight(sh)
		if y&1 != 0 {
			out[y>>1] = swapMiddle(rows[0].SaturateToInt16ConcatGrouped(rows[1]))
		}
	}
}

func warpBlockVector[T sample](dst []T, ds int, src []T, o, ss int, m *[4]int16, fx, fy, depth int) {
	bits, _ := pairFormat(depth)
	var mid [16 * 8]int16
	warpAcrossVector(&mid, src, o, ss, m, fx, bits)
	var out [4]i16
	warpDown(&mid, m, fy, 1<<(7+bits)>>1, 7+bits, &out)
	top := splat(1<<depth - 1)
	for i := range &out {
		store8x2(dst, 2*i*ds, (2*i+1)*ds, clamp(out[i], top))
	}
	archsimd.ClearAVXUpperBits()
}

func warpPairVector[T sample](dst *[64]int16, src []T, o, ss int, m *[4]int16, fx, fy, depth int) {
	bits, bias := pairFormat(depth)
	var mid [16 * 8]int16
	warpAcrossVector(&mid, src, o, ss, m, fx, bits)
	var out [4]i16
	warpDown(&mid, m, fy, 64-bias<<7, 7, &out)
	for i := range &out {
		out[i].StoreArray((*[16]int16)(dst[16*i:]))
	}
	archsimd.ClearAVXUpperBits()
}

// spread stores the numbers of a block that follow each other in memory from
// i on, as lines of w samples. There are 32 of them, or 16 in a block of 4x4.
func spread[T sample](dst unsafe.Pointer, ds, w, i, n int, a, b i16) {
	switch {
	case w >= 32:
		o := i/w*ds + i&(w-1)
		store2At[T](dst, o, o+16, a, b)
	case w == 16:
		o := i >> 4 * ds
		store2At[T](dst, o, o+ds, a, b)
	case w == 8:
		o := i >> 3 * ds
		store8x2At[T](dst, o, o+ds, a)
		store8x2At[T](dst, o+2*ds, o+3*ds, b)
	default:
		o := i >> 2 * ds
		store4x4At[T](dst, o, ds, a)
		if n > 16 {
			store4x4At[T](dst, o+4*ds, ds, b)
		}
	}
}

func averageVector[T sample](dst []T, ds int, a, b []int16, w, h, depth int) {
	bits, bias := pairFormat(depth)
	r, m := splat(1<<bits), splat(1<<(15-bits))
	back, top := splat(int16(2*bias>>(bits+1))), splat(1<<depth-1)
	n := w * h
	d, p0, p1 := span(dst, 0, ds, w, h), span(a, 0, 0, n, 1), span(b, 0, 0, n, 1)
	for i := 0; i < n; i += 32 {
		at := func(i int) i16 {
			return clamp(loadAt[int16](p0, i).AddSaturated(loadAt[int16](p1, i)).AddSaturated(r).MulHigh(m).Add(back), top)
		}
		u, v := at(i), i16{}
		if n > 16 {
			v = at(i + 16)
		}
		spread[T](d, ds, w, i, n, u, v)
	}
	archsimd.ClearAVXUpperBits()
}

func weightedVector[T sample](dst []T, ds int, a, b []int16, w, h int, weight int32, depth int) {
	bits, bias := pairFormat(depth)
	k, r, sh := splatPair(weight, 16-weight), splat32(8<<bits+16*bias), count32(bits+4)
	top := splat(1<<depth - 1)
	n := w * h
	d, p0, p1 := span(dst, 0, ds, w, h), span(a, 0, 0, n, 1), span(b, 0, 0, n, 1)
	for i := 0; i < n; i += 32 {
		at := func(i int) i16 {
			p, q := loadAt[int16](p0, i), loadAt[int16](p1, i)
			lo := p.InterleaveLoGrouped(q).DotProductPairs(k).Add(r).ShiftRight(sh)
			hi := p.InterleaveHiGrouped(q).DotProductPairs(k).Add(r).ShiftRight(sh)
			return clamp(lo.SaturateToInt16ConcatGrouped(hi), top)
		}
		u, v := at(i), i16{}
		if n > 16 {
			v = at(i + 16)
		}
		spread[T](d, ds, w, i, n, u, v)
	}
	archsimd.ClearAVXUpperBits()
}

func maskedVector[T sample](dst []T, ds int, a, b []int16, w, h int, m []uint8, depth int) {
	bits, bias := pairFormat(depth)
	r, sh, full := splat32(32<<bits+64*bias), count32(bits+6), splat(64)
	top := splat(1<<depth - 1)
	n := w * h
	p2 := span(m, 0, 0, n, 1)
	d, p0, p1 := span(dst, 0, ds, w, h), span(a, 0, 0, n, 1), span(b, 0, 0, n, 1)
	for i := 0; i < n; i += 32 {
		at := func(i int) i16 {
			p, q, k := loadAt[int16](p0, i), loadAt[int16](p1, i), loadAt[uint8](p2, i)
			l := full.Sub(k)
			lo := p.InterleaveLoGrouped(q).DotProductPairs(k.InterleaveLoGrouped(l)).Add(r).ShiftRight(sh)
			hi := p.InterleaveHiGrouped(q).DotProductPairs(k.InterleaveHiGrouped(l)).Add(r).ShiftRight(sh)
			return clamp(lo.SaturateToInt16ConcatGrouped(hi), top)
		}
		u, v := at(i), i16{}
		if n > 16 {
			v = at(i + 16)
		}
		spread[T](d, ds, w, i, n, u, v)
	}
	archsimd.ClearAVXUpperBits()
}

func differenceMaskVector(mask []uint8, a, b []int16, depth int) {
	bits, _ := pairFormat(depth)
	shift := depth + bits - 4
	r, m := splat(1<<(shift-5)), splat(1<<(16-shift)).ToBits()
	base, top := splat(38), splat(64)
	at := func(i int) i16 {
		// The difference can take all 16 bits.
		d := load(a, i).Sub(load(b, i)).Abs().Add(r).ToBits().MulHigh(m).BitsToInt16()
		return d.Add(base).Min(top)
	}
	for i := 0; i < len(a); i += 32 {
		store2(mask, i, i+16, at(i), at(i+16))
	}
	archsimd.ClearAVXUpperBits()
}

func shrinkMaskVector(m []uint8, w, h, sx, sy, sign int) {
	if sx == 0 {
		return
	}
	one := splat(0x0101).AsInt8x32()
	n := w * h
	if sy == 0 {
		r := splat(int16(1 - sign))
		at := func(i int) i16 { return loadBytes(m, i).DotProductPairsSaturated(one).Add(r).ShiftAllRight(1) }
		for i := 0; i < n; i += 64 {
			store2(m, i>>1, i>>1+16, at(i), at(i+32))
		}
		archsimd.ClearAVXUpperBits()
		return
	}
	r := splat(int16(2 - sign))
	if w == 8 {
		// Four sums each of the lines y to y+3.
		o := 0
		for i := 0; i < n; i += 32 {
			v := loadBytes(m, i).DotProductPairsSaturated(one)
			v = v.AsInt32x8().Permute(archsimd.LoadUint32x8Array(&evens)).AsInt16x16()
			v = v.Add(v.ConcatPermute128Scalars(1, 1, v)).Add(r).ShiftAllRight(2)
			t := join(v, v).ReshapeToUint64s().GetLo().GetElem(0)
			*(*uint64)(unsafe.Pointer(unsafe.SliceData(m[o:][:8]))) = t
			o += 8
		}
		archsimd.ClearAVXUpperBits()
		return
	}
	o := 0
	for y := 0; y < h; y += 2 {
		if w == 16 {
			// Lines y and y+1 share a register.
			v := loadBytes(m, y*w).DotProductPairsSaturated(one)
			v = v.Add(v.ConcatPermute128Scalars(1, 1, v)).Add(r).ShiftAllRight(2)
			t := join(v, v).ReshapeToUint64s().GetLo().GetElem(0)
			*(*uint64)(unsafe.Pointer(unsafe.SliceData(m[o:][:8]))) = t
			o += 8
			continue
		}
		for x := 0; x < w; x += 32 {
			v := loadBytes(m, y*w+x).DotProductPairsSaturated(one).Add(loadBytes(m, y*w+w+x).DotProductPairsSaturated(one))
			put(m, o, 0, 16, v.Add(r).ShiftAllRight(2))
			o += 16
		}
	}
	archsimd.ClearAVXUpperBits()
}

// evens puts the lines 0 and 2 of four lines of four numbers in one half.
var evens = [8]uint32{0, 1, 4, 5, 2, 3, 6, 7}

// mixLanes is (a*(64-m) + b*m + 32) / 64, for samples of at most ten bits.
func mixLanes(a, b, m i16) i16 {
	return a.Mul(splat(64).Sub(m)).Add(b.Mul(m)).Add(splat(32)).ToBits().ShiftAllRight(6).BitsToInt16()
}

func blendVector[T sample](dst []T, ds int, src []T, w, h int, mask []uint8) {
	d, s, m := span(dst, 0, ds, w, h), span(src, 0, 0, w*h, 1), span(mask, 0, 0, w*h, 1)
	for i := 0; i < w*h; i += 16 {
		o := i/w*ds + i&(w-1)
		var a i16
		switch w {
		case 4:
			a = load4x4At[T](d, o, ds)
		case 8:
			a = load8x2At[T](d, o, o+ds)
		default:
			a = loadAt[T](d, o)
		}
		v := mixLanes(a, loadAt[T](s, i), loadAt[uint8](m, i))
		switch w {
		case 4:
			store4x4At[T](d, o, ds, v)
		case 8:
			store8x2At[T](d, o, o+ds, v)
		default:
			put16(dst, o, v)
		}
	}
	archsimd.ClearAVXUpperBits()
}

// firstLanes[i] selects the first 1<<i lanes.
var firstLanes = func() (t [5][16]int16) {
	for i := range t {
		for k := range 1 << i {
			t[i][k] = -1
		}
	}
	return t
}()

func blendRightVector[T sample](dst []T, ds int, src []T, w, h int) {
	if w < 4 {
		blendRight(dst, ds, src, w, h)
		return
	}
	for x := 0; x < w; x += 16 {
		m := load(overlapMasks[:], min(w+x, len(overlapMasks)-16))
		if w < 16 {
			m = load(overlapMasks[:], w).And(words(&firstLanes[log2(uint32(w))]))
		}
		for y := 0; y < h; y += 2 {
			p, q := y*ds+x, (y+1)*ds+x
			a := mixLanes(load(dst, p), load(src, y*w+x), m)
			b := mixLanes(load(dst, q), load(src, (y+1)*w+x), m)
			store2(dst, p, q, a, b)
		}
	}
	archsimd.ClearAVXUpperBits()
}

func blendDownVector[T sample](dst []T, ds int, src []T, w, h int) {
	if h < 4 {
		blendDown(dst, ds, src, w, h)
		return
	}
	n := h * 3 >> 2
	only := words(&firstLanes[min(log2(uint32(w)), 4)])
	for y := 0; y < n; y += 2 {
		// The last lines of a block of four rows may have an odd one: its
		// neighbour has a weight of zero.
		m0, m1 := splat(int16(overlapMasks[h+y])).And(only), splat(int16(overlapMasks[h+y+1])).And(only)
		for x := 0; x < w; x += 16 {
			p, q := y*ds+x, (y+1)*ds+x
			a := mixLanes(load(dst, p), load(src, y*w+x), m0)
			b := mixLanes(load(dst, q), load(src, (y+1)*w+x), m1)
			store2(dst, p, q, a, b)
		}
	}
	archsimd.ClearAVXUpperBits()
}
