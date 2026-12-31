//go:build goexperiment.simd && amd64 && !nosimd

package h265

import (
	"simd/archsimd"
	"unsafe"
)

// The vector code serves samples of one and of two bytes: it computes with
// lanes of 16 bits, and only the loads and stores differ. It stays with
// registers of 256 bits and clears their upper halves at the end: mixing in
// shorter ones costs far more than it saves.

type (
	i16 = archsimd.Int16x16
	i32 = archsimd.Int32x8
	u8  = archsimd.Uint8x32
)

var hasAVX2 = archsimd.X86.AVX2()

func vectorize[T sample](k *kernels[T]) {
	if !hasAVX2 {
		return
	}
	k.luma = lumaVector[T]
	k.chroma = chromaVector[T]
	k.put = putVector[T]
	k.mix = mixVector[T]
	k.weigh = weighVector[T]
	k.blend = blendVector[T]
	k.addLanes = addLanesVector[T]
	k.addFlat = addFlatVector[T]
	k.planar = planarVector[T]
	k.slant = slantVector[T]
	k.transpose = transposeVector[T]
	k.edgeLuma = edgeLumaVector[T]
	k.edgeChroma = edgeChromaVector[T]
	k.saoBands = saoBandsVector[T]
	k.saoEdges = saoEdgesVector[T]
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

// span checks that h lines of n values from p[o] on are there, so that what
// follows can do without a check for each line. The offsets of loadAt and of
// the like count values from the first one.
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

// wordsAt is where 16 numbers go.
func wordsAt(p unsafe.Pointer, o int) *[16]int16 { return (*[16]int16)(unsafe.Add(p, 2*o)) }

// whole16 rounds a width up to what the loops over 16 values touch.
func whole16(w int) int { return (w + 15) &^ 15 }

func splat(v int16) i16 { return archsimd.BroadcastInt16x16(v) }

func splat32(v int32) i32 { return archsimd.BroadcastInt32x8(v) }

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
	middle = [8]uint32{0, 1, 4, 5, 2, 3, 6, 7}
	halves = [8]uint32{0, 1, 2, 3, 2, 3, 4, 5}
)

// join packs the low bytes of a and b.
func join(a, b i16) u8 {
	v := a.AsUint8x32().PermuteOrZeroGrouped(mask(&packLo)).Or(b.AsUint8x32().PermuteOrZeroGrouped(mask(&packHi)))
	return v.ReshapeToUint32s().Permute(archsimd.LoadUint32x8Array(&middle)).ReshapeToUint8s()
}

// store2 stores 16 samples at a and at b.
func store2[T sample](p unsafe.Pointer, a, b int, v, w i16) {
	if bytewise[T]() {
		j := join(v, w)
		j.GetLo().StoreArray((*[16]uint8)(unsafe.Add(p, a)))
		j.GetHi().StoreArray((*[16]uint8)(unsafe.Add(p, b)))
		return
	}
	v.StoreArray(wordsAt(p, a))
	w.StoreArray(wordsAt(p, b))
}

// put2 stores the first n samples of v at a and of w at b.
func put2[T sample](p unsafe.Pointer, a, b, n int, v, w i16) {
	if n >= 16 {
		store2[T](p, a, b, v, w)
		return
	}
	var t [4]uint64
	if bytewise[T]() {
		join(v, w).ReshapeToUint64s().StoreArray(&t)
		putPart(unsafe.Add(p, a), n, t[0], t[1])
		putPart(unsafe.Add(p, b), n, t[2], t[3])
		return
	}
	v.AsUint64x4().StoreArray(&t)
	putWords(unsafe.Add(p, 2*a), n, &t)
	w.AsUint64x4().StoreArray(&t)
	putWords(unsafe.Add(p, 2*b), n, &t)
}

// put1 stores the first n samples of v at a.
func put1[T sample](p unsafe.Pointer, a, n int, v i16) {
	var t [4]uint64
	if !bytewise[T]() {
		if n >= 16 {
			v.StoreArray(wordsAt(p, a))
			return
		}
		v.AsUint64x4().StoreArray(&t)
		putWords(unsafe.Add(p, 2*a), n, &t)
		return
	}
	j := join(v, v)
	if n >= 16 {
		j.GetLo().StoreArray((*[16]uint8)(unsafe.Add(p, a)))
		return
	}
	j.ReshapeToUint64s().StoreArray(&t)
	putPart(unsafe.Add(p, a), n, t[0], t[1])
}

// putPart stores the first n of 16 bytes, an even number.
func putPart(p unsafe.Pointer, n int, lo, hi uint64) {
	if n&8 != 0 {
		*(*uint64)(p) = lo
		p, lo = unsafe.Add(p, 8), hi
	}
	if n&4 != 0 {
		*(*uint32)(p) = uint32(lo)
		p, lo = unsafe.Add(p, 4), lo>>32
	}
	if n&2 != 0 {
		*(*uint16)(p) = uint16(lo)
	}
}

func putWords(p unsafe.Pointer, n int, t *[4]uint64) {
	if n&8 != 0 {
		*(*[2]uint64)(p) = [2]uint64(t[:2])
		p, t[0], t[1] = unsafe.Add(p, 16), t[2], t[3]
	}
	putPart(p, 2*n&15, t[0], t[1])
}

func clamp(v, top i16) i16 { return v.Max(i16{}).Min(top) }

// byteTaps holds filter coefficients two by two for multiplication with
// bytes, and wordTaps for multiplication with 16-bit numbers.
type (
	byteTaps [4][32]int8
	wordTaps [4][16]int16
)

func pairTaps(taps []int32) (b byteTaps, w wordTaps) {
	for i := range len(taps) / 2 {
		for k := range 16 {
			b[i][2*k], b[i][2*k+1] = int8(taps[2*i]), int8(taps[2*i+1])
		}
		for k := range 8 {
			w[i][2*k], w[i][2*k+1] = int16(taps[2*i]), int16(taps[2*i+1])
		}
	}
	return b, w
}

var (
	lumaBytes, lumaWords     = pairTables(4, func(i int) []int32 { return lumaTaps[i][:] })
	chromaBytes, chromaWords = pairTables(8, func(i int) []int32 { return chromaTaps[i][:] })

	// pairsAt[i] picks bytes i+k and i+k+1 for lane k.
	pairsAt = func() (t [7][32]int8) {
		for i := range t {
			for k := range 8 {
				t[i][2*k], t[i][2*k+1] = int8(i+k), int8(i+k+1)
				t[i][16+2*k], t[i][17+2*k] = int8(i+k), int8(i+k+1)
			}
		}
		return t
	}()
)

func pairTables(n int, taps func(int) []int32) (b []byteTaps, w []wordTaps) {
	b, w = make([]byteTaps, n), make([]wordTaps, n)
	for i := range n {
		b[i], w[i] = pairTaps(taps(i))
	}
	return b, w
}

func lumaVector[T sample](dst []int16, src []T, o, ss, w, h, fx, fy int, down uint, t *scratch) {
	switch {
	case fy == 0 && fx == 0:
		whole(dst, src, o, ss, w, h, down)
	case fy == 0:
		if bytewise[T]() {
			acrossBytes8(dst, src, o-3, ss, w, h, &lumaBytes[fx])
		} else {
			acrossWords(dst, src, o-3, ss, w, h, &lumaWords[fx], 4, down)
		}
	case fx == 0:
		if bytewise[T]() {
			downBytes8(dst, src, o-3*ss, ss, w, h, &lumaBytes[fy])
		} else {
			downWords(dst, src, o-3*ss, ss, w, h, &lumaWords[fy], 4, down)
		}
	default:
		if bytewise[T]() {
			acrossBytes8(t[:], src, o-3*ss-3, ss, w, h+7, &lumaBytes[fx])
		} else {
			acrossWords(t[:], src, o-3*ss-3, ss, w, h+7, &lumaWords[fx], 4, down)
		}
		if w <= 8 {
			narrowDown(dst, t[:], h, &lumaWords[fy], 4)
		} else {
			downWords(dst, t[:], 0, predStride, w, h, &lumaWords[fy], 4, 6)
		}
	}
	archsimd.ClearAVXUpperBits()
}

func chromaVector[T sample](dst []int16, src []T, o, ss, w, h, fx, fy int, down uint, t *scratch) {
	switch {
	case fy == 0 && fx == 0:
		whole(dst, src, o, ss, w, h, down)
	case fy == 0:
		if bytewise[T]() {
			acrossBytes4(dst, src, o-1, ss, w, h, &chromaBytes[fx])
		} else {
			acrossWords(dst, src, o-1, ss, w, h, &chromaWords[fx], 2, down)
		}
	case fx == 0:
		if bytewise[T]() {
			downBytes4(dst, src, o-ss, ss, w, h, &chromaBytes[fy])
		} else {
			downWords(dst, src, o-ss, ss, w, h, &chromaWords[fy], 2, down)
		}
	default:
		if bytewise[T]() {
			acrossBytes4(t[:], src, o-ss-1, ss, w, h+3, &chromaBytes[fx])
		} else {
			acrossWords(t[:], src, o-ss-1, ss, w, h+3, &chromaWords[fx], 2, down)
		}
		if w <= 8 {
			narrowDown(dst, t[:], h, &chromaWords[fy], 2)
		} else {
			downWords(dst, t[:], 0, predStride, w, h, &chromaWords[fy], 2, 6)
		}
	}
	archsimd.ClearAVXUpperBits()
}

// whole scales samples to 14 bits.
func whole[T sample](dst []int16, src []T, o, ss, w, h int, down uint) {
	m := splat(1 << (6 - down))
	p, d := span(src, o, ss, whole16(w), h), span(dst, 0, predStride, whole16(w), h)
	for y := range h {
		for x := 0; x < w; x += 16 {
			loadAt[T](p, y*ss+x).Mul(m).StoreArray(wordsAt(d, y*predStride+x))
		}
	}
}

// The filters for up to eight samples take two lines at a time, one in each
// half of a register.

func half(p unsafe.Pointer, o int) *[8]int16 { return (*[8]int16)(unsafe.Add(p, 2*o)) }

func storeHalves(p unsafe.Pointer, y int, v i16) {
	v.GetLo().StoreArray(half(p, y*predStride))
	v.GetHi().StoreArray(half(p, (y+1)*predStride))
}

func loadHalves(p unsafe.Pointer, y int) i16 {
	return i16{}.SetLo(archsimd.LoadInt16x8Array(half(p, y*predStride))).SetHi(archsimd.LoadInt16x8Array(half(p, (y+1)*predStride)))
}

// twoLines returns 16 bytes from o and 16 from o+ss on.
func twoLines(p unsafe.Pointer, o, ss int) u8 {
	return u8{}.SetLo(archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(p, o)))).SetHi(archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(p, o+ss))))
}

func narrowAcross8[T sample](dst []int16, src []T, o, ss, h int, taps *byteTaps) {
	c0, c1, c2, c3 := mask(&taps[0]), mask(&taps[1]), mask(&taps[2]), mask(&taps[3])
	m0, m1, m2, m3 := mask(&pairsAt[0]), mask(&pairsAt[2]), mask(&pairsAt[4]), mask(&pairsAt[6])
	p, to := span(src, o, ss, 16, h), span(dst, 0, predStride, 8, h+h&1)
	for y := 0; y < h; y += 2 {
		next := ss
		if y+1 == h {
			next = 0
		}
		v := twoLines(p, y*ss, next)
		a := v.PermuteOrZeroGrouped(m0).DotProductPairsSaturated(c0)
		b := v.PermuteOrZeroGrouped(m1).DotProductPairsSaturated(c1)
		c := v.PermuteOrZeroGrouped(m2).DotProductPairsSaturated(c2)
		d := v.PermuteOrZeroGrouped(m3).DotProductPairsSaturated(c3)
		storeHalves(to, y, a.Add(d).Add(b.Add(c)))
	}
}

func narrowAcross4[T sample](dst []int16, src []T, o, ss, h int, taps *byteTaps) {
	c0, c1 := mask(&taps[0]), mask(&taps[1])
	m0, m1 := mask(&pairsAt[0]), mask(&pairsAt[2])
	p, to := span(src, o, ss, 16, h), span(dst, 0, predStride, 8, h+h&1)
	for y := 0; y < h; y += 2 {
		next := ss
		if y+1 == h {
			next = 0
		}
		v := twoLines(p, y*ss, next)
		storeHalves(to, y, v.PermuteOrZeroGrouped(m0).DotProductPairsSaturated(c0).Add(v.PermuteOrZeroGrouped(m1).DotProductPairsSaturated(c1)))
	}
}

// narrowDown applies a vertical filter of 2n taps to lines of the scratch.
func narrowDown(dst, src []int16, h int, taps *wordTaps, n int) {
	c0, c1, c2, c3 := words(&taps[0]), words(&taps[1]), words(&taps[2]), words(&taps[3])
	p, d := span(src, 0, predStride, 8, h+2*n-1), span(dst, 0, predStride, 8, h)
	for y := 0; y < h; y += 2 {
		r0, r1, r2, r3 := loadHalves(p, y), loadHalves(p, y+1), loadHalves(p, y+2), loadHalves(p, y+3)
		a := r0.InterleaveLoGrouped(r1).DotProductPairs(c0).Add(r2.InterleaveLoGrouped(r3).DotProductPairs(c1))
		b := r0.InterleaveHiGrouped(r1).DotProductPairs(c0).Add(r2.InterleaveHiGrouped(r3).DotProductPairs(c1))
		if n == 4 {
			r0, r1, r2, r3 = loadHalves(p, y+4), loadHalves(p, y+5), loadHalves(p, y+6), loadHalves(p, y+7)
			a = a.Add(r0.InterleaveLoGrouped(r1).DotProductPairs(c2)).Add(r2.InterleaveLoGrouped(r3).DotProductPairs(c3))
			b = b.Add(r0.InterleaveHiGrouped(r1).DotProductPairs(c2)).Add(r2.InterleaveHiGrouped(r3).DotProductPairs(c3))
		}
		storeHalves(d, y, a.ShiftAllRight(6).SaturateToInt16ConcatGrouped(b.ShiftAllRight(6)))
	}
}

func acrossBytes8[T sample](dst []int16, src []T, o, ss, w, h int, taps *byteTaps) {
	if w <= 8 {
		narrowAcross8(dst, src, o, ss, h, taps)
		return
	}
	c0, c1, c2, c3 := mask(&taps[0]), mask(&taps[1]), mask(&taps[2]), mask(&taps[3])
	m0, m1, m2, m3 := mask(&pairsAt[0]), mask(&pairsAt[2]), mask(&pairsAt[4]), mask(&pairsAt[6])
	order := archsimd.LoadUint32x8Array(&halves)
	p, to := span(src, o, ss, whole16(w)+16, h), span(dst, 0, predStride, whole16(w), h)
	for y := range h {
		for x := 0; x < w; x += 16 {
			v := bytesAt(p, y*ss+x).ReshapeToUint32s().Permute(order).ReshapeToUint8s()
			a := v.PermuteOrZeroGrouped(m0).DotProductPairsSaturated(c0)
			b := v.PermuteOrZeroGrouped(m1).DotProductPairsSaturated(c1)
			c := v.PermuteOrZeroGrouped(m2).DotProductPairsSaturated(c2)
			d := v.PermuteOrZeroGrouped(m3).DotProductPairsSaturated(c3)
			a.Add(d).Add(b.Add(c)).StoreArray(wordsAt(to, y*predStride+x))
		}
	}
}

func acrossBytes4[T sample](dst []int16, src []T, o, ss, w, h int, taps *byteTaps) {
	if w <= 8 {
		narrowAcross4(dst, src, o, ss, h, taps)
		return
	}
	c0, c1 := mask(&taps[0]), mask(&taps[1])
	m0, m1 := mask(&pairsAt[0]), mask(&pairsAt[2])
	order := archsimd.LoadUint32x8Array(&halves)
	p, to := span(src, o, ss, whole16(w)+16, h), span(dst, 0, predStride, whole16(w), h)
	for y := range h {
		for x := 0; x < w; x += 16 {
			v := bytesAt(p, y*ss+x).ReshapeToUint32s().Permute(order).ReshapeToUint8s()
			a := v.PermuteOrZeroGrouped(m0).DotProductPairsSaturated(c0)
			b := v.PermuteOrZeroGrouped(m1).DotProductPairsSaturated(c1)
			a.Add(b).StoreArray(wordsAt(to, y*predStride+x))
		}
	}
}

// weave puts the bytes of two lines side by side.
func weave(a, b i16) u8 { return a.Or(b.ShiftAllLeft(8)).AsUint8x32() }

func downBytes8[T sample](dst []int16, src []T, o, ss, w, h int, taps *byteTaps) {
	c0, c1, c2, c3 := mask(&taps[0]), mask(&taps[1]), mask(&taps[2]), mask(&taps[3])
	from, to := span(src, o, ss, whole16(w), h+7), span(dst, 0, predStride, whole16(w), h)
	for x := 0; x < w; x += 16 {
		q := x
		r := loadAt[T](from, q+6*ss)
		var p0, p1, p2, p3, p4, p5 u8
		{
			r0, r1, r2, r3 := loadAt[T](from, q), loadAt[T](from, q+ss), loadAt[T](from, q+2*ss), loadAt[T](from, q+3*ss)
			r4, r5 := loadAt[T](from, q+4*ss), loadAt[T](from, q+5*ss)
			p0, p1, p2, p3, p4, p5 = weave(r0, r1), weave(r1, r2), weave(r2, r3), weave(r3, r4), weave(r4, r5), weave(r5, r)
		}
		q += 7 * ss
		for y := 0; y < h; y += 2 {
			s := loadAt[T](from, q)
			t := loadAt[T](from, q+ss)
			q += 2 * ss
			p6, p7 := weave(r, s), weave(s, t)
			r = t
			a := p0.DotProductPairsSaturated(c0).Add(p6.DotProductPairsSaturated(c3))
			b := p2.DotProductPairsSaturated(c1).Add(p4.DotProductPairsSaturated(c2))
			a.Add(b).StoreArray(wordsAt(to, y*predStride+x))
			a = p1.DotProductPairsSaturated(c0).Add(p7.DotProductPairsSaturated(c3))
			b = p3.DotProductPairsSaturated(c1).Add(p5.DotProductPairsSaturated(c2))
			a.Add(b).StoreArray(wordsAt(to, (y+1)*predStride+x))
			p0, p1, p2, p3, p4, p5 = p2, p3, p4, p5, p6, p7
		}
	}
}

func downBytes4[T sample](dst []int16, src []T, o, ss, w, h int, taps *byteTaps) {
	c0, c1 := mask(&taps[0]), mask(&taps[1])
	from, to := span(src, o, ss, whole16(w), h+3), span(dst, 0, predStride, whole16(w), h)
	for x := 0; x < w; x += 16 {
		q := x
		r0, r1, r := loadAt[T](from, q), loadAt[T](from, q+ss), loadAt[T](from, q+2*ss)
		p0, p1 := weave(r0, r1), weave(r1, r)
		q += 3 * ss
		for y := 0; y < h; y += 2 {
			s := loadAt[T](from, q)
			t := loadAt[T](from, q+ss)
			q += 2 * ss
			p2, p3 := weave(r, s), weave(s, t)
			r = t
			p0.DotProductPairsSaturated(c0).Add(p2.DotProductPairsSaturated(c1)).StoreArray(wordsAt(to, y*predStride+x))
			p1.DotProductPairsSaturated(c0).Add(p3.DotProductPairsSaturated(c1)).StoreArray(wordsAt(to, (y+1)*predStride+x))
			p0, p1 = p2, p3
		}
	}
}

func words(p *[16]int16) i16 { return archsimd.LoadInt16x16Array(p) }

// acrossWords applies a horizontal filter of 2n taps to 16-bit samples.
func acrossWords[T lane](dst []int16, src []T, o, ss, w, h int, taps *wordTaps, n int, down uint) {
	sh := archsimd.BroadcastUint32x8(uint32(down))
	low := splat32(0xFFFF)
	c0, c1, c2, c3 := words(&taps[0]), words(&taps[1]), words(&taps[2]), words(&taps[3])
	p, d := span(src, o, ss, whole16(w)+2*n-1, h), span(dst, 0, predStride, whole16(w), h)
	for y := range h {
		for x := 0; x < w; x += 16 {
			q := y*ss + x
			a := loadAt[T](p, q).DotProductPairs(c0).Add(loadAt[T](p, q+2).DotProductPairs(c1))
			b := loadAt[T](p, q+1).DotProductPairs(c0).Add(loadAt[T](p, q+3).DotProductPairs(c1))
			if n == 4 {
				a = a.Add(loadAt[T](p, q+4).DotProductPairs(c2)).Add(loadAt[T](p, q+6).DotProductPairs(c3))
				b = b.Add(loadAt[T](p, q+5).DotProductPairs(c2)).Add(loadAt[T](p, q+7).DotProductPairs(c3))
			}
			// a has the results for even samples and b for odd ones.
			v := a.ShiftRight(sh).And(low).Or(b.ShiftRight(sh).ShiftAllLeft(16))
			v.AsInt16x16().StoreArray(wordsAt(d, y*predStride+x))
		}
	}
}

// downWords applies a vertical filter of 2n taps to 16-bit samples.
func downWords[T lane](dst []int16, src []T, o, ss, w, h int, taps *wordTaps, n int, down uint) {
	sh := archsimd.BroadcastUint32x8(uint32(down))
	c0, c1, c2, c3 := words(&taps[0]), words(&taps[1]), words(&taps[2]), words(&taps[3])
	p, d := span(src, o, ss, whole16(w), h+2*n-1), span(dst, 0, predStride, whole16(w), h)
	for y := range h {
		for x := 0; x < w; x += 16 {
			q := y*ss + x
			r0, r1, r2, r3 := loadAt[T](p, q), loadAt[T](p, q+ss), loadAt[T](p, q+2*ss), loadAt[T](p, q+3*ss)
			a := r0.InterleaveLoGrouped(r1).DotProductPairs(c0).Add(r2.InterleaveLoGrouped(r3).DotProductPairs(c1))
			b := r0.InterleaveHiGrouped(r1).DotProductPairs(c0).Add(r2.InterleaveHiGrouped(r3).DotProductPairs(c1))
			if n == 4 {
				q += 4 * ss
				r0, r1, r2, r3 = loadAt[T](p, q), loadAt[T](p, q+ss), loadAt[T](p, q+2*ss), loadAt[T](p, q+3*ss)
				a = a.Add(r0.InterleaveLoGrouped(r1).DotProductPairs(c2)).Add(r2.InterleaveLoGrouped(r3).DotProductPairs(c3))
				b = b.Add(r0.InterleaveHiGrouped(r1).DotProductPairs(c2)).Add(r2.InterleaveHiGrouped(r3).DotProductPairs(c3))
			}
			a.ShiftRight(sh).SaturateToInt16ConcatGrouped(b.ShiftRight(sh)).StoreArray(wordsAt(d, y*predStride+x))
		}
	}
}

func predRow(p unsafe.Pointer, y, x int) i16 { return words(wordsAt(p, y*predStride+x)) }

func putVector[T sample](dst []T, ds int, p []int16, w, h int, down uint, top int32) {
	// Shift with a multiplication, as shifts by a variable count are slow.
	r, m, t := splat(1<<down>>1), splat(1<<(16-down)), splat(int16(top))
	d, s := span(dst, 0, ds, w, h), span(p, 0, predStride, whole16(w), h)
	if w == 8 {
		for y := 0; y < h; y += 2 {
			store8x2[T](d, y*ds, (y+1)*ds, clamp(loadHalves(s, y).AddSaturated(r).MulHigh(m), t))
		}
		archsimd.ClearAVXUpperBits()
		return
	}
	for x := 0; x < w; x += 16 {
		for y := 0; y < h; y += 2 {
			a := predRow(s, y, x).AddSaturated(r).MulHigh(m)
			b := predRow(s, y+1, x).AddSaturated(r).MulHigh(m)
			put2[T](d, y*ds+x, (y+1)*ds+x, w-x, clamp(a, t), clamp(b, t))
		}
	}
	archsimd.ClearAVXUpperBits()
}

func mixVector[T sample](dst []T, ds int, p, q []int16, w, h int, down uint, top int32) {
	r, m, t := splat(1<<down>>1), splat(1<<(16-down)), splat(int16(top))
	d, a, b := span(dst, 0, ds, w, h), span(p, 0, predStride, whole16(w), h), span(q, 0, predStride, whole16(w), h)
	if w == 8 {
		for y := 0; y < h; y += 2 {
			store8x2[T](d, y*ds, (y+1)*ds, clamp(loadHalves(a, y).AddSaturated(loadHalves(b, y)).AddSaturated(r).MulHigh(m), t))
		}
		archsimd.ClearAVXUpperBits()
		return
	}
	for x := 0; x < w; x += 16 {
		for y := 0; y < h; y += 2 {
			v := predRow(a, y, x).AddSaturated(predRow(b, y, x)).AddSaturated(r).MulHigh(m)
			u := predRow(a, y+1, x).AddSaturated(predRow(b, y+1, x)).AddSaturated(r).MulHigh(m)
			put2[T](d, y*ds+x, (y+1)*ds+x, w-x, clamp(v, t), clamp(u, t))
		}
	}
	archsimd.ClearAVXUpperBits()
}

func weighVector[T sample](dst []T, ds int, p []int16, w, h int, weight, offset int32, down uint, top int32) {
	scaleSum(dst, ds, p, p, w, h, weight, 0, 1<<down>>1, offset, down, top)
}

func blendVector[T sample](dst []T, ds int, p, q []int16, w, h int, w0, w1, offset int32, down uint, top int32) {
	scaleSum(dst, ds, p, q, w, h, w0, w1, offset<<down, 0, down+1, top)
}

// scaleSum computes (p*w0 + q*w1 + round) >> down + offset.
func scaleSum[T sample](dst []T, ds int, p, q []int16, w, h int, w0, w1, round, offset int32, down uint, top int32) {
	k := splat32(w0&0xFFFF | w1<<16).AsInt16x16()
	r, o, t := splat32(round), splat32(offset), splat(int16(top))
	sh := archsimd.BroadcastUint32x8(uint32(down))
	d, first, second := span(dst, 0, ds, w, h), span(p, 0, predStride, whole16(w), h), span(q, 0, predStride, whole16(w), h)
	line := func(y, x int) i16 {
		a, b := predRow(first, y, x), predRow(second, y, x)
		lo := a.InterleaveLoGrouped(b).DotProductPairs(k).Add(r).ShiftRight(sh).Add(o)
		hi := a.InterleaveHiGrouped(b).DotProductPairs(k).Add(r).ShiftRight(sh).Add(o)
		return clamp(lo.SaturateToInt16ConcatGrouped(hi), t)
	}
	for x := 0; x < w; x += 16 {
		for y := 0; y < h; y += 2 {
			put2[T](d, y*ds+x, (y+1)*ds+x, w-x, line(y, x), line(y+1, x))
		}
	}
	archsimd.ClearAVXUpperBits()
}

// Two lines of eight samples share a register, one in each half.

func load8x2[T sample](p unsafe.Pointer, a, b int) i16 {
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

func store8x2[T sample](p unsafe.Pointer, a, b int, v i16) {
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

func addLanesVector[T sample](dst []T, stride int, lanes []int32, n int, top int32) {
	if top > 4095 {
		addLanesScalar(dst, stride, lanes, n, top)
		return
	}
	d := span(dst, 0, stride, n, 8)
	t := splat(int16(top))
	for x := 0; x < n; x += 8 {
		c := (*[64]int32)(lanes[8*x:])
		at := func(i int) i32 { return archsimd.LoadInt32x8Array((*[8]int32)(c[8*i:])) }
		// Lines 0-3 of two columns at a time in the low half, 4-7 in the high.
		a0, a1 := at(0).SaturateToInt16ConcatGrouped(at(2)), at(1).SaturateToInt16ConcatGrouped(at(3))
		a2, a3 := at(4).SaturateToInt16ConcatGrouped(at(6)), at(5).SaturateToInt16ConcatGrouped(at(7))
		b0, b1 := a0.InterleaveLoGrouped(a1).AsInt32x8(), a0.InterleaveHiGrouped(a1).AsInt32x8()
		b2, b3 := a2.InterleaveLoGrouped(a3).AsInt32x8(), a2.InterleaveHiGrouped(a3).AsInt32x8()
		c0, c1 := b0.InterleaveLoGrouped(b1).AsInt64x4(), b0.InterleaveHiGrouped(b1).AsInt64x4()
		c2, c3 := b2.InterleaveLoGrouped(b3).AsInt64x4(), b2.InterleaveHiGrouped(b3).AsInt64x4()
		put := func(y int, v archsimd.Int64x4) {
			p, q := y*stride+x, (y+4)*stride+x
			store8x2[T](d, p, q, clamp(load8x2[T](d, p, q).AddSaturated(v.AsInt16x16()), t))
		}
		put(0, c0.InterleaveLoGrouped(c2))
		put(1, c0.InterleaveHiGrouped(c2))
		put(2, c1.InterleaveLoGrouped(c3))
		put(3, c1.InterleaveHiGrouped(c3))
	}
	archsimd.ClearAVXUpperBits()
}

func addFlatVector[T sample](dst []T, stride, n int, v, top int32) {
	if n < 8 || top > 4095 {
		addFlatScalar(dst, stride, n, v, top)
		return
	}
	d := span(dst, 0, stride, n, n)
	a, t := splat(int16(v)), splat(int16(top))
	for y := 0; y < n; y += 2 {
		p, q := y*stride, (y+1)*stride
		if n == 8 {
			store8x2[T](d, p, q, clamp(load8x2[T](d, p, q).AddSaturated(a), t))
			continue
		}
		for x := 0; x < n; x += 16 {
			store2[T](d, p+x, q+x, clamp(loadAt[T](d, p+x).AddSaturated(a), t), clamp(loadAt[T](d, q+x).AddSaturated(a), t))
		}
	}
	archsimd.ClearAVXUpperBits()
}

// ramp counts up from one.
var ramp = [32]int16{
	1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
	17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
}

func planarVector[T sample](dst []T, stride int, top, left *[80]T, lg, depth int) {
	if lg < 3 || depth > 10 {
		planarScalar(dst, stride, top, left, lg, depth)
		return
	}
	n := 1 << lg
	tr, bl := splat(int16(top[n+1])), splat(int16(left[n+1]))
	d := span(dst, 0, stride, n, n)
	size := splat(int16(n))
	shift := archsimd.BroadcastUint16x16(1 << (15 - lg))
	for x := 0; x < n; x += 16 {
		k := load(ramp[:], x)
		w := size.Sub(k) // weight of the left column
		t := load(top[:], 1+x)
		// What does not depend on the left column changes evenly. The sums
		// take all 16 bits without a sign.
		sum := t.Mul(size).Add(k.Mul(tr)).Add(size)
		step := bl.Sub(t)
		for y := 0; y < n; y += 2 {
			sum = sum.Add(step)
			a := sum.Add(w.Mul(splat(int16(left[1+y])))).AsUint16x16().MulHigh(shift)
			sum = sum.Add(step)
			b := sum.Add(w.Mul(splat(int16(left[2+y])))).AsUint16x16().MulHigh(shift)
			put2[T](d, y*stride+x, (y+1)*stride+x, n, a.AsInt16x16(), b.AsInt16x16())
		}
	}
	archsimd.ClearAVXUpperBits()
}

func slantVector[T sample](dst []T, stride int, line *[113]T, n, angle, depth int) {
	if n < 8 || depth > 10 {
		slantScalar(dst, stride, line, n, angle, depth)
		return
	}
	d := span(dst, 0, stride, n, n)
	r := splat(16)
	row := func(y, x int) i16 {
		pos := (y + 1) * angle
		f := int16(pos & 31)
		o := 33 + pos>>5 + x
		if f == 0 {
			return load(line[:], o)
		}
		v := load(line[:], o).Mul(splat(32 - f)).Add(load(line[:], o+1).Mul(splat(f))).Add(r)
		return v.AsUint16x16().ShiftAllRight(5).AsInt16x16()
	}
	for x := 0; x < n; x += 16 {
		for y := 0; y < n; y += 2 {
			put2[T](d, y*stride+x, (y+1)*stride+x, n, row(y, x), row(y+1, x))
		}
	}
	archsimd.ClearAVXUpperBits()
}

func transposeVector[T sample](dst []T, stride int, src []T, n int) {
	if n < 8 {
		transposeScalar(dst, stride, src, n)
		return
	}
	s, d := span(src, 0, n, n, n), span(dst, 0, stride, n, n)
	if n == 8 {
		// Lines 0-3 go to the low halves, 4-7 to the high ones.
		r0, r1, r2, r3 := load8x2[T](s, 0, 32), load8x2[T](s, 8, 40), load8x2[T](s, 16, 48), load8x2[T](s, 24, 56)
		a0, a1 := r0.InterleaveLoGrouped(r1).AsInt32x8(), r0.InterleaveHiGrouped(r1).AsInt32x8()
		a2, a3 := r2.InterleaveLoGrouped(r3).AsInt32x8(), r2.InterleaveHiGrouped(r3).AsInt32x8()
		b0, b1 := a0.InterleaveLoGrouped(a2), a0.InterleaveHiGrouped(a2)
		b2, b3 := a1.InterleaveLoGrouped(a3), a1.InterleaveHiGrouped(a3)
		// Each holds two columns of four, and those below them.
		order := archsimd.LoadUint32x8Array(&middle)
		put := func(y int, v i32) {
			store8x2[T](d, y*stride, (y+1)*stride, v.AsUint32x8().Permute(order).AsInt16x16())
		}
		put(0, b0)
		put(2, b1)
		put(4, b2)
		put(6, b3)
		archsimd.ClearAVXUpperBits()
		return
	}
	for y := 0; y < n; y += 16 {
		for x := 0; x < n; x += 8 {
			// Sixteen lines out of eight columns of the source.
			o := x*n + y
			r0, r1, r2, r3 := loadAt[T](s, o), loadAt[T](s, o+n), loadAt[T](s, o+2*n), loadAt[T](s, o+3*n)
			r4, r5, r6, r7 := loadAt[T](s, o+4*n), loadAt[T](s, o+5*n), loadAt[T](s, o+6*n), loadAt[T](s, o+7*n)
			r0, r1, r2, r3, r4, r5, r6, r7 = turn8x8(r0, r1, r2, r3, r4, r5, r6, r7)
			for i, v := range [8]i16{r0, r1, r2, r3, r4, r5, r6, r7} {
				store8x2[T](d, (y+i)*stride+x, (y+8+i)*stride+x, v)
			}
		}
	}
	archsimd.ClearAVXUpperBits()
}

// quarters spreads four limits over the lanes, four for each, and pairs2 over
// the first eight lanes, two for each.
var quarters, pairs2 = func() (a, b [32]int8) {
	for i := range 16 {
		a[2*i], a[2*i+1] = int8(2*(i/4)), int8(2*(i/4)+1)
		b[2*i], b[2*i+1] = int8(2*(i/2&3)), int8(2*(i/2&3)+1)
	}
	return a, b
}()

func limits(v *[4]int32, lanes *[32]int8) i16 {
	q := uint64(uint16(v[0])) | uint64(uint16(v[1]))<<16 | uint64(uint16(v[2]))<<32 | uint64(uint16(v[3]))<<48
	return archsimd.BroadcastUint64x4(q).AsInt8x32().PermuteOrZeroGrouped(mask(lanes)).AsInt16x16()
}

func choose(m, a, b i16) i16 { return a.And(m).Or(b.AndNot(m)) }

func below(a, b i16) i16 { return b.Greater(a).ToInt16x16() }

// firstLines and lastLines repeat the first and last of each four lanes.
var (
	firstLines = laneMask(0, 1, 0, 1, 0, 1, 0, 1, 8, 9, 8, 9, 8, 9, 8, 9)
	lastLines  = laneMask(6, 7, 6, 7, 6, 7, 6, 7, 14, 15, 14, 15, 14, 15, 14, 15)
)

// smoothLuma filters 16 lines across an edge. It reports false if nothing
// changes.
func smoothLuma(p3, p2, p1, p0, q0, q1, q2, q3, beta, tc, top i16) (_, _, _, _, _, _ i16, ok bool) {
	first := func(v i16) i16 { return v.AsInt8x32().PermuteOrZeroGrouped(mask(&firstLines)).AsInt16x16() }
	last := func(v i16) i16 { return v.AsInt8x32().PermuteOrZeroGrouped(mask(&lastLines)).AsInt16x16() }
	dp := p2.Add(p0).Sub(p1.Add(p1)).Abs()
	dq := q2.Add(q0).Sub(q1.Add(q1)).Abs()
	d := dp.Add(dq)
	on := below(first(d).Add(last(d)), beta)
	if on.IsZero() {
		return p2, p1, p0, q0, q1, q2, false
	}
	flat := below(d.Add(d), beta.ShiftAllRight(2)).
		And(below(p3.Sub(p0).Abs().Add(q3.Sub(q0).Abs()), beta.ShiftAllRight(3))).
		And(below(p0.Sub(q0).Abs(), tc.ShiftAllLeft(2).Add(tc).Add(splat(1)).ShiftAllRight(1)))
	strong := first(flat).And(last(flat)).And(on)

	// The normal filter.
	step := q0.Sub(p0)
	diff := step.ShiftAllLeft(3).Add(step)
	inner := q1.Sub(p1)
	diff = diff.Sub(inner.Add(inner).Add(inner)).Add(splat(8)).ShiftAllRight(4)
	normal := below(diff.Abs(), tc.ShiftAllLeft(3).Add(tc).Add(tc)).And(on)
	diff = diff.Min(tc).Max(i16{}.Sub(tc)).And(normal)
	side := beta.Add(beta.ShiftAllRight(1)).ShiftAllRight(3)
	half := tc.ShiftAllRight(1)
	more := func(d, x2, x1, x0, diff i16) i16 {
		m := below(first(d).Add(last(d)), side).And(normal)
		v := x2.AsUint16x16().Average(x0.AsUint16x16()).AsInt16x16().Sub(x1).Add(diff).ShiftAllRight(1)
		return clamp(x1.Add(v.Min(half).Max(i16{}.Sub(half)).And(m)), top)
	}
	n1, m1 := more(dp, p2, p1, p0, diff), more(dq, q2, q1, q0, i16{}.Sub(diff))
	n0, m0 := clamp(p0.Add(diff), top), clamp(q0.Sub(diff), top)
	if strong.IsZero() {
		return p2, n1, n0, m0, m1, q2, true
	}

	t := tc.Add(tc)
	near := func(v, x i16) i16 { return v.Min(x.Add(t)).Max(x.Sub(t)) }
	two, four := splat(2), splat(4)
	s := p0.Add(q0)
	sp, sq := s.Add(p1), s.Add(q1)
	a0 := near(p2.Add(sp).Add(sp).Add(q1).Add(four).ShiftAllRight(3), p0)
	a1 := near(p2.Add(sp).Add(two).ShiftAllRight(2), p1)
	a2 := near(p3.Add(p2).ShiftAllLeft(1).Add(p2).Add(sp).Add(four).ShiftAllRight(3), p2)
	b0 := near(q2.Add(sq).Add(sq).Add(p1).Add(four).ShiftAllRight(3), q0)
	b1 := near(q2.Add(sq).Add(two).ShiftAllRight(2), q1)
	b2 := near(q3.Add(q2).ShiftAllLeft(1).Add(q2).Add(sq).Add(four).ShiftAllRight(3), q2)
	return choose(strong, a2, p2), choose(strong, a1, n1), choose(strong, a0, n0),
		choose(strong, b0, m0), choose(strong, b1, m1), choose(strong, b2, q2), true
}

func edgeLumaVector[T sample](p []T, at, across, along int, beta, tc *[4]int32, top int32) {
	if top > 1023 {
		edgeLumaScalar(p, at, across, along, beta, tc, top)
		return
	}
	b, c, t := limits(beta, &quarters), limits(tc, &quarters), splat(int16(top))
	if along == 1 {
		s := span(p, at-4*across, across, 16, 8)
		p3, p2, p1, p0 := loadAt[T](s, 0), loadAt[T](s, across), loadAt[T](s, 2*across), loadAt[T](s, 3*across)
		q0, q1, q2, q3 := loadAt[T](s, 4*across), loadAt[T](s, 5*across), loadAt[T](s, 6*across), loadAt[T](s, 7*across)
		p2, p1, p0, q0, q1, q2, ok := smoothLuma(p3, p2, p1, p0, q0, q1, q2, q3, b, c, t)
		if ok {
			store2[T](s, across, 2*across, p2, p1)
			store2[T](s, 3*across, 4*across, p0, q0)
			store2[T](s, 5*across, 6*across, q1, q2)
		}
		archsimd.ClearAVXUpperBits()
		return
	}
	s := span(p, at-4, along, 8, 16)
	line := func(i int) i16 { return load8x2[T](s, i*along, (i+8)*along) }
	p3, p2, p1, p0, q0, q1, q2, q3 := turn8x8(line(0), line(1), line(2), line(3), line(4), line(5), line(6), line(7))
	p2, p1, p0, q0, q1, q2, ok := smoothLuma(p3, p2, p1, p0, q0, q1, q2, q3, b, c, t)
	if ok {
		r0, r1, r2, r3, r4, r5, r6, r7 := turn8x8(p3, p2, p1, p0, q0, q1, q2, q3)
		set := func(i int, v i16) { store8x2[T](s, i*along, (i+8)*along, v) }
		set(0, r0)
		set(1, r1)
		set(2, r2)
		set(3, r3)
		set(4, r4)
		set(5, r5)
		set(6, r6)
		set(7, r7)
	}
	archsimd.ClearAVXUpperBits()
}

func edgeChromaVector[T sample](p []T, at, across, along, n int, tc *[4]int32, top int32) {
	if top > 4095 || along != 1 {
		edgeChromaScalar(p, at, across, along, n, tc, top)
		return
	}
	lanes := &quarters
	if n == 8 {
		lanes = &pairs2
	}
	c, t := limits(tc, lanes), splat(int16(top))
	s := span(p, at-2*across, across, 16, 4)
	p1, p0, q0, q1 := loadAt[T](s, 0), loadAt[T](s, across), loadAt[T](s, 2*across), loadAt[T](s, 3*across)
	d := q0.Sub(p0).ShiftAllLeft(2).Add(p1).Sub(q1).Add(splat(4)).ShiftAllRight(3)
	d = d.Min(c).Max(i16{}.Sub(c))
	put2[T](s, across, 2*across, n, clamp(p0.Add(d), t), clamp(q0.Sub(d), t))
	archsimd.ClearAVXUpperBits()
}

func saoBandsVector[T sample](dst []T, ds int, src []T, o, ss, w, h int, offset *[4]int16, first, depth int) {
	if depth > 12 {
		saoBandsScalar(dst, ds, src, o, ss, w, h, offset, first, depth)
		return
	}
	var table [16]int16
	for i, v := range offset {
		table[i], table[8+i] = v, v
	}
	tab := words(&table).AsInt8x32()
	start, wrap := splat(int16(first)), splat(31)
	four := splat(4)
	mul, one := splat(0x202), splat(0x100)
	top := splat(1<<depth - 1)
	shift := splat(1 << (21 - depth))
	block := func(v i16) i16 {
		k := v.AsUint16x16().MulHigh(shift.AsUint16x16()).AsInt16x16().Sub(start).And(wrap)
		d := tab.PermuteOrZeroGrouped(k.Mul(mul).Add(one).AsInt8x32()).AsInt16x16()
		return clamp(v.Add(d.And(below(k, four))), top)
	}
	p, q := span(dst, 0, ds, w, h), span(src, o, ss, whole16(w), h)
	for y := range h {
		x := 0
		for ; x+32 <= w; x += 32 {
			store2[T](p, y*ds+x, y*ds+x+16, block(loadAt[T](q, y*ss+x)), block(loadAt[T](q, y*ss+x+16)))
		}
		for ; x < w; x += 16 {
			put1[T](p, y*ds+x, w-x, block(loadAt[T](q, y*ss+x)))
		}
	}
	archsimd.ClearAVXUpperBits()
}

func saoEdgesVector[T sample](dst []T, ds int, src []T, o, ss, d, w, h int, offsets *[5]int16, top int32) {
	if top > 4095 {
		saoEdgesScalar(dst, ds, src, o, ss, d, w, h, offsets, top)
		return
	}
	var table [16]int16
	for i, v := range offsets {
		table[i], table[8+i] = v, v
	}
	tab := words(&table).AsInt8x32()
	mul, two, t := splat(0x202), splat(0x504), splat(int16(top))
	p, q := span(dst, 0, ds, w, h), span(src, o-d, ss, whole16(w)+2*d, h)
	block := func(x int) i16 {
		a, v, b := loadAt[T](q, x), loadAt[T](q, x+d), loadAt[T](q, x+2*d)
		// A true comparison is minus one. two is where offset 2 has its bytes.
		k := below(v, a).Sub(below(a, v)).Add(below(v, b)).Sub(below(b, v))
		return clamp(v.Add(tab.PermuteOrZeroGrouped(k.Mul(mul).Add(two).AsInt8x32()).AsInt16x16()), t)
	}
	for y := range h {
		x := 0
		for ; x+32 <= w; x += 32 {
			store2[T](p, y*ds+x, y*ds+x+16, block(y*ss+x), block(y*ss+x+16))
		}
		for ; x < w; x += 16 {
			put1[T](p, y*ds+x, w-x, block(y*ss+x))
		}
	}
	archsimd.ClearAVXUpperBits()
}
