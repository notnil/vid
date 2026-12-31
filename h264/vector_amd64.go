//go:build goexperiment.simd && amd64 && !nosimd

package h264

import (
	"encoding/binary"
	"simd/archsimd"
	"unsafe"
)

// The vector code stays with registers of 256 bits and clears their upper
// halves at the end: mixing in shorter ones costs far more than it saves.

type (
	i16 = archsimd.Int16x16
	i32 = archsimd.Int32x8
	u8  = archsimd.Uint8x32
)

func vectorize(k *kernels[uint8]) {
	if !archsimd.X86.AVX2() {
		return
	}
	k.luma = lumaVector
	k.chroma = chromaVector
	k.mix = mixVector
	k.weigh = weighVector
	k.blend = blendVector
	k.idct4 = idct4Fast
	k.idct8 = idct8Vector
	k.edgeLuma = edgeLumaVector
	k.strongLuma = strongLumaVector
	k.edgeChroma = edgeChromaVector
	k.strongChroma = strongChromaVector
	k.chromaPair = chromaPairVector
}

func bytesAt(p []uint8, o int) *[16]uint8 {
	_ = p[o+15]
	return (*[16]uint8)(unsafe.Pointer(&p[o]))
}

// span checks that h lines of n samples from p[o] on are there, so that what
// follows can do without a check for each line.
func span(p []uint8, o, stride, n, h int) unsafe.Pointer {
	_ = p[o+(h-1)*stride+n-1]
	return unsafe.Pointer(&p[o])
}

func line16(p unsafe.Pointer, o int) *[16]uint8 { return (*[16]uint8)(unsafe.Add(p, o)) }

func line8(p unsafe.Pointer, o int) *[8]uint8 { return (*[8]uint8)(unsafe.Add(p, o)) }

func line4(p unsafe.Pointer, o int) *[4]uint8 { return (*[4]uint8)(unsafe.Add(p, o)) }

// widen loads 16 bytes as 16-bit lanes.
func widen(p *[16]uint8) i16 {
	return archsimd.LoadUint8x16Array(p).ExtendToUint16().BitsToInt16()
}

func splat(v int16) i16 { return archsimd.BroadcastInt16x16(v) }

var (
	packLo   = laneMask(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1)
	packHi   = laneMask(-1, -1, -1, -1, -1, -1, -1, -1, 0, 2, 4, 6, 8, 10, 12, 14)
	spreadLo = laneMask(0, -1, 1, -1, 2, -1, 3, -1, 4, -1, 5, -1, 6, -1, 7, -1)
	spreadHi = laneMask(8, -1, 9, -1, 10, -1, 11, -1, 12, -1, 13, -1, 14, -1, 15, -1)
	pairs    = laneMask(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15)
	middle   = [8]uint32{0, 1, 4, 5, 2, 3, 6, 7}
)

// laneMask repeats a byte shuffle for both halves of a register.
func laneMask(m ...int8) (t [32]int8) {
	copy(t[:], m)
	copy(t[16:], m)
	return t
}

func mask(p *[32]int8) archsimd.Int8x32 { return archsimd.LoadInt8x32Array(p) }

// join packs the low bytes of a and b.
func join(a, b i16) u8 {
	v := a.ToBits().ReshapeToUint8s().PermuteOrZeroGrouped(mask(&packLo)).Or(b.ToBits().ReshapeToUint8s().PermuteOrZeroGrouped(mask(&packHi)))
	return v.ReshapeToUint32s().Permute(archsimd.LoadUint32x8Array(&middle)).ReshapeToUint8s()
}

// store2 stores the low bytes of a and b.
func store2(a, b i16, p, q *[16]uint8) {
	v := join(a, b)
	v.GetLo().StoreArray(p)
	v.GetHi().StoreArray(q)
}

// put2 stores the first w bytes of two lines.
func put2(p unsafe.Pointer, o, ds, w int, a, b i16) {
	if w == 16 {
		store2(a, b, line16(p, o), line16(p, o+ds))
		return
	}
	var t [4]uint64
	join(a, b).ReshapeToUint64s().StoreArray(&t)
	if w == 8 {
		binary.LittleEndian.PutUint64(line8(p, o)[:], t[0])
		binary.LittleEndian.PutUint64(line8(p, o+ds)[:], t[2])
	} else if w == 4 {
		binary.LittleEndian.PutUint32(line4(p, o)[:], uint32(t[0]))
		binary.LittleEndian.PutUint32(line4(p, o+ds)[:], uint32(t[2]))
	} else {
		*(*[2]uint8)(unsafe.Add(p, o)) = [2]uint8{uint8(t[0]), uint8(t[0] >> 8)}
		*(*[2]uint8)(unsafe.Add(p, o+ds)) = [2]uint8{uint8(t[2]), uint8(t[2] >> 8)}
	}
}

func clampU8(v i16) i16 { return v.Max(archsimd.Int16x16{}).Min(splat(255)) }

// tap6 is the interpolation filter without rounding.
func tap6(a, b, c, d, e, f i16) i16 {
	m := c.Add(d).ShiftAllLeft(2).Sub(b.Add(e))
	return a.Add(f).Add(m.ShiftAllLeft(2)).Add(m)
}

func mean(a, b i16) i16 { return a.AsUint16x16().Average(b.AsUint16x16()).AsInt16x16() }

func round5(v i16) i16 { return clampU8(v.Add(splat(16)).ShiftAllRight(5)) }

// lines2 loads 16 bytes of two lines, one in each half.
func lines2(p unsafe.Pointer, o, ss int) u8 {
	return u8{}.SetLo(archsimd.LoadUint8x16Array(line16(p, o))).SetHi(archsimd.LoadUint8x16Array(line16(p, o+ss)))
}

// store2x stores the first w bytes of both halves.
func store2x(p unsafe.Pointer, o, ds, w int, v u8) {
	if w == 16 {
		v.GetLo().StoreArray(line16(p, o))
		v.GetHi().StoreArray(line16(p, o+ds))
		return
	}
	var t [4]uint64
	v.ReshapeToUint64s().StoreArray(&t)
	switch w {
	case 8:
		*(*uint64)(unsafe.Add(p, o)), *(*uint64)(unsafe.Add(p, o+ds)) = t[0], t[2]
	case 4:
		*(*uint32)(unsafe.Add(p, o)), *(*uint32)(unsafe.Add(p, o+ds)) = uint32(t[0]), uint32(t[2])
	default:
		*(*uint16)(unsafe.Add(p, o)), *(*uint16)(unsafe.Add(p, o+ds)) = uint16(t[0]), uint16(t[2])
	}
}

// pack2 packs the low bytes of a and b in each half.
func pack2(a, b i16) u8 {
	return a.AsUint8x32().PermuteOrZeroGrouped(mask(&packLo)).Or(b.AsUint8x32().PermuteOrZeroGrouped(mask(&packHi)))
}

// pack1 packs the low bytes of each half.
func pack1(a i16) u8 { return a.AsUint8x32().PermuteOrZeroGrouped(mask(&packLo)) }

// The filter 1, -5, 20, 20, -5, 1 two taps at a time, and the bytes that each
// two of them take.
var (
	tapsOut, tapsMid, tapsIn = laneMask(1, -5, 1, -5, 1, -5, 1, -5, 1, -5, 1, -5, 1, -5, 1, -5), laneMask(20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20),
		laneMask(-5, 1, -5, 1, -5, 1, -5, 1, -5, 1, -5, 1, -5, 1, -5, 1)
	next0 = laneMask(0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8)
	next2 = laneMask(2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10)
	next4 = laneMask(4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12)
)

// taps6 applies the filter to bytes in pairs, without rounding.
func taps6(ab, cd, ef u8) i16 {
	return ab.DotProductPairsSaturated(mask(&tapsOut)).Add(ef.DotProductPairsSaturated(mask(&tapsIn))).
		Add(cd.DotProductPairsSaturated(mask(&tapsMid)))
}

// row6 filters eight samples of two lines.
func row6(p unsafe.Pointer, o, ss int) i16 {
	v := lines2(p, o, ss)
	return taps6(v.PermuteOrZeroGrouped(mask(&next0)), v.PermuteOrZeroGrouped(mask(&next2)), v.PermuteOrZeroGrouped(mask(&next4)))
}

// lumaVector filters two lines at a time.
func lumaVector(dst []uint8, ds int, src []uint8, o, ss, w, h, fx, fy int, top int32) {
	if fx|fy == 0 {
		s, d := span(src, o, ss, w, h), span(dst, 0, ds, w, h)
		switch w {
		case 16:
			for y := range h {
				*line16(d, y*ds) = *line16(s, y*ss)
			}
		case 8:
			for y := range h {
				*line8(d, y*ds) = *line8(s, y*ss)
			}
		default:
			for y := range h {
				*line4(d, y*ds) = *line4(s, y*ss)
			}
		}
		return
	}
	switch {
	case fy == 0:
		s, d := span(src, o-2, ss, 16+8, h), span(dst, 0, ds, w, h)
		for y := 0; y < h; y += 2 {
			o := y * ss
			var v u8
			if w == 16 {
				v = pack2(round5(row6(s, o, ss)), round5(row6(s, o+8, ss)))
			} else {
				v = pack1(round5(row6(s, o, ss)))
			}
			if fx != 2 {
				v = v.Average(lines2(s, o+2+fx>>1, ss))
			}
			store2x(d, y*ds, ds, w, v)
		}
	case fx == 0 || fy != 2 && fx != 2:
		if w == 16 {
			downLuma16(dst, ds, src, o, ss, h, fx, fy)
		} else {
			downLuma8(dst, ds, src, o, ss, w, h, fx, fy)
		}
	case w == 16:
		centerLuma16(dst, ds, src, o, ss, h, fx, fy)
	default:
		centerLuma8(dst, ds, src, o, ss, w, h, fx, fy)
	}
	archsimd.ClearAVXUpperBits()
}

// weaveLow puts the first eight bytes of the lines in a and b side by side.
func weaveLow(a, b u8) u8 {
	return a.ReshapeToUint64s().InterleaveLoGrouped(b.ReshapeToUint64s()).ReshapeToUint8s().PermuteOrZeroGrouped(mask(&pairs))
}

// downLuma16 is downLuma for blocks of 16 columns.
func downLuma16(dst []uint8, ds int, src []uint8, at, ss, h, fx, fy int) {
	left := 2 // columns before the block
	if fx == 0 {
		left = 0
	}
	s, d := span(src, at-2*ss-left, ss, 16+4*left, h+5), span(dst, 0, ds, 16, h)
	o := left + fx>>1
	r0, r1, r2 := widen(line16(s, o)), widen(line16(s, o+ss)), widen(line16(s, o+2*ss))
	r3, r4 := widen(line16(s, o+3*ss)), widen(line16(s, o+4*ss))
	for y := 0; y < h; y += 2 {
		q := o + (y+5)*ss
		r5, r6 := widen(line16(s, q)), widen(line16(s, q+ss))
		v := join(round5(tap6(r0, r1, r2, r3, r4, r5)), round5(tap6(r1, r2, r3, r4, r5, r6)))
		if fx != 0 {
			q := (y + 2 + fy>>1) * ss
			v = v.Average(pack2(round5(row6(s, q, ss)), round5(row6(s, q+8, ss))))
		} else if fy != 2 {
			v = v.Average(lines2(s, o+(y+2+fy>>1)*ss, ss))
		}
		store2x(d, y*ds, ds, 16, v)
		r0, r1, r2, r3, r4 = r2, r3, r4, r5, r6
	}
}

// downLuma8 filters vertically, and mixes the result with whole samples or with
// horizontal ones.
func downLuma8(dst []uint8, ds int, src []uint8, at, ss, w, h, fx, fy int) {
	left := 2 // columns before the block
	if fx == 0 {
		left = 0
	}
	s, d := span(src, at-2*ss-left, ss, 16+4*left, h+5), span(dst, 0, ds, w, h)
	o := left + fx>>1
	r0, r1, r2, r3 := lines2(s, o, ss), lines2(s, o+ss, ss), lines2(s, o+2*ss, ss), lines2(s, o+3*ss, ss)
	p0, p1 := weaveLow(r0, r1), weaveLow(r2, r3)
	for y := 0; y < h; y += 2 {
		q := o + (y+4)*ss
		r4, r5 := lines2(s, q, ss), lines2(s, q+ss, ss)
		p2 := weaveLow(r4, r5)
		v := pack1(round5(taps6(p0, p1, p2)))
		if fx != 0 {
			v = v.Average(pack1(round5(row6(s, (y+2+fy>>1)*ss, ss))))
		} else if fy == 1 {
			v = v.Average(r2)
		} else if fy == 3 {
			v = v.Average(r3)
		}
		store2x(d, y*ds, ds, w, v)
		r2, r3, p0, p1 = r4, r5, p1, p2
	}
}

// center6 filters rows that have been filtered already.
func center6(a, b, c, d, e, f i16) i16 {
	a, b, c = a.Add(f), b.Add(e), c.Add(d)
	v := a.Sub(b).ShiftAllRight(2).Sub(b).AddSaturated(c).ShiftAllRight(2).Add(c)
	return clampU8(v.Add(splat(32)).ShiftAllRight(6))
}

// centerLuma16 is for places in the middle of a column or a row.
func centerLuma16(dst []uint8, ds int, src []uint8, at, ss, h, fx, fy int) {
	s, d := span(src, at-2*ss-2, ss, 16+8, h+5), span(dst, 0, ds, 16, h)
	// Columns 0-7 of a line come before columns 0-7 of the next one.
	var t [2][24][8]int16
	for y := 0; y < h+5; y += 2 {
		next := ss
		if y == h+4 {
			next = 0
		}
		row6(s, y*ss, next).StoreArray(twoRows(&t[0], y))
		row6(s, y*ss+8, next).StoreArray(twoRows(&t[1], y))
	}
	for y := 0; y < h; y += 2 {
		a, b := centerPair(&t[0], y), centerPair(&t[1], y)
		v := pack2(a, b)
		if fy != 2 {
			v = v.Average(pack2(round5(pairAt(&t[0], y+2+fy>>1)), round5(pairAt(&t[1], y+2+fy>>1))))
		} else if fx != 2 {
			o := 2 + fx>>1 + y*ss
			r1, r2, r3 := widen(line16(s, o+ss)), widen(line16(s, o+2*ss)), widen(line16(s, o+3*ss))
			r4, r5 := widen(line16(s, o+4*ss)), widen(line16(s, o+5*ss))
			v = v.Average(join(round5(tap6(widen(line16(s, o)), r1, r2, r3, r4, r5)),
				round5(tap6(r1, r2, r3, r4, r5, widen(line16(s, o+6*ss))))))
		}
		store2x(d, y*ds, ds, 16, v)
	}
}

func centerLuma8(dst []uint8, ds int, src []uint8, at, ss, w, h, fx, fy int) {
	s, d := span(src, at-2*ss-2, ss, 16+3, h+5), span(dst, 0, ds, w, h)
	var t [24][8]int16
	for y := 0; y < h+5; y += 2 {
		next := ss
		if y == h+4 {
			next = 0
		}
		row6(s, y*ss, next).StoreArray(twoRows(&t, y))
	}
	for y := 0; y < h; y += 2 {
		v := pack1(centerPair(&t, y))
		if fy != 2 {
			v = v.Average(pack1(round5(pairAt(&t, y+2+fy>>1))))
		} else if fx != 2 {
			o := 2 + fx>>1 + y*ss
			r0, r1, r2 := lines2(s, o, ss), lines2(s, o+ss, ss), lines2(s, o+2*ss, ss)
			r3, r4, r5 := lines2(s, o+3*ss, ss), lines2(s, o+4*ss, ss), lines2(s, o+5*ss, ss)
			v = v.Average(pack1(round5(taps6(weaveLow(r0, r1), weaveLow(r2, r3), weaveLow(r4, r5)))))
		}
		store2x(d, y*ds, ds, w, v)
	}
}

func twoRows(t *[24][8]int16, y int) *[16]int16 {
	_ = t[y+1]
	return (*[16]int16)(unsafe.Pointer(&t[y]))
}

// pairAt loads lines y and y+1.
func pairAt(t *[24][8]int16, y int) i16 {
	return archsimd.LoadInt16x16Array(twoRows(t, y))
}

func centerPair(t *[24][8]int16, y int) i16 {
	return center6(pairAt(t, y), pairAt(t, y+1), pairAt(t, y+2), pairAt(t, y+3), pairAt(t, y+4), pairAt(t, y+5))
}

func chromaVector(dst []uint8, ds int, src []uint8, ss, w, h, fx, fy int) {
	if fx|fy == 0 {
		s, d := span(src, 0, ss, w, h), span(dst, 0, ds, w, h)
		if w == 8 {
			for y := range h {
				*line8(d, y*ds) = *line8(s, y*ss)
			}
			return
		}
		for y := range h {
			copy(unsafe.Slice((*uint8)(unsafe.Add(d, y*ds)), w), unsafe.Slice((*uint8)(unsafe.Add(s, y*ss)), w))
		}
		return
	}
	d := span(dst, 0, ds, w, h)
	c0 := archsimd.BroadcastInt16x16(int16((8-fx)*(8-fy) | fx*(8-fy)<<8)).AsInt8x32()
	c1 := archsimd.BroadcastInt16x16(int16((8-fx)*fy | fx*fy<<8)).AsInt8x32()
	m, r := mask(&next0), splat(32)
	if fy == 0 {
		s := span(src, 0, ss, 16, h)
		for y := 0; y < h; y += 2 {
			a := lines2(s, y*ss, ss).PermuteOrZeroGrouped(m).DotProductPairsSaturated(c0)
			store2x(d, y*ds, ds, w, pack1(a.Add(r).ShiftAllRight(6)))
		}
		archsimd.ClearAVXUpperBits()
		return
	}
	s := span(src, 0, ss, 16, h+1)
	for y := 0; y < h; y += 2 {
		a := lines2(s, y*ss, ss).PermuteOrZeroGrouped(m).DotProductPairsSaturated(c0)
		b := lines2(s, (y+1)*ss, ss).PermuteOrZeroGrouped(m).DotProductPairsSaturated(c1)
		store2x(d, y*ds, ds, w, pack1(a.Add(b).Add(r).ShiftAllRight(6)))
	}
	archsimd.ClearAVXUpperBits()
}

func mixVector(dst []uint8, ds int, src []uint8, ss, w, h int) {
	d, s := span(dst, 0, ds, 16, h), span(src, 0, ss, 16, h)
	for y := 0; y < h; y += 2 {
		store2x(d, y*ds, ds, w, lines2(d, y*ds, ds).Average(lines2(s, y*ss, ss)))
	}
	archsimd.ClearAVXUpperBits()
}

func weighVector(dst []uint8, ds, w, h int, weight, offset int32, denom uint, top int32) {
	round := int32(0)
	if denom > 0 {
		round = 1 << (denom - 1)
	}
	mixPairs(dst, ds, nil, 0, w, h, weight, 0, round, offset, denom)
}

func blendVector(dst []uint8, ds int, src []uint8, ss, w, h int, w0, w1, offset int32, denom uint, top int32) {
	mixPairs(dst, ds, src, ss, w, h, w0, w1, 1<<denom, offset, denom+1)
}

// mixPairs sets dst to (dst*w0 + src*w1 + round) >> shift + offset.
func mixPairs(dst []uint8, ds int, src []uint8, ss, w, h int, w0, w1, round, offset int32, shift uint) {
	k := archsimd.BroadcastInt32x8(w0&0xFFFF | w1<<16).AsInt16x16()
	r, o := archsimd.BroadcastInt32x8(round), splat(int16(offset))
	sh := archsimd.BroadcastUint32x8(uint32(shift))
	d := span(dst, 0, ds, 16, h)
	line := func(y int) i16 {
		a := widen(line16(d, y*ds))
		b := i16{}
		if src != nil {
			b = widen(bytesAt(src, y*ss))
		}
		lo := a.InterleaveLoGrouped(b).DotProductPairs(k).Add(r).ShiftRight(sh)
		hi := a.InterleaveHiGrouped(b).DotProductPairs(k).Add(r).ShiftRight(sh)
		return clampU8(lo.SaturateToInt16ConcatGrouped(hi).AddSaturated(o))
	}
	for y := 0; y < h; y += 2 {
		put2(d, y*ds, ds, w, line(y), line(y+1))
	}
	archsimd.ClearAVXUpperBits()
}

// clamp8 limits a sample of eight bits.
func clamp8(v int32) uint8 {
	if uint32(v) > 255 {
		return uint8(^v >> 31)
	}
	return uint8(v)
}

// idct4Fast is idct4Scalar for bytes. Blocks are too small for vectors.
func idct4Fast(dst []uint8, stride int, c *[16]int32, top int32) {
	c[0] += 32
	for i := range 4 {
		a, b, d, e := c[i], c[4+i], c[8+i], c[12+i]
		s, t := a+d, a-d
		u, v := b>>1-e, b+e>>1
		c[i], c[4+i], c[8+i], c[12+i] = s+v, t+u, t-u, s-v
	}
	d := span(dst, 0, stride, 4, 4)
	r0, r1, r2, r3 := line4(d, 0), line4(d, stride), line4(d, 2*stride), line4(d, 3*stride)
	for x := range 4 {
		a, b, d, e := c[4*x], c[4*x+1], c[4*x+2], c[4*x+3]
		s, t := a+d, a-d
		u, v := b>>1-e, b+e>>1
		r0[x] = clamp8(int32(r0[x]) + (s+v)>>6)
		r1[x] = clamp8(int32(r1[x]) + (t+u)>>6)
		r2[x] = clamp8(int32(r2[x]) + (t-u)>>6)
		r3[x] = clamp8(int32(r3[x]) + (s-v)>>6)
	}
	*c = [16]int32{}
}

func idct8Lanes(c0, c1, c2, c3, c4, c5, c6, c7 i32) (i32, i32, i32, i32, i32, i32, i32, i32) {
	a0, a2 := c0.Add(c4), c0.Sub(c4)
	a4, a6 := c2.ShiftAllRight(1).Sub(c6), c2.Add(c6.ShiftAllRight(1))
	b0, b2, b4, b6 := a0.Add(a6), a2.Add(a4), a2.Sub(a4), a0.Sub(a6)
	a1 := c5.Sub(c3).Sub(c7).Sub(c7.ShiftAllRight(1))
	a3 := c1.Add(c7).Sub(c3).Sub(c3.ShiftAllRight(1))
	a5 := c7.Sub(c1).Add(c5).Add(c5.ShiftAllRight(1))
	a7 := c3.Add(c5).Add(c1).Add(c1.ShiftAllRight(1))
	b1, b7 := a1.Add(a7.ShiftAllRight(2)), a7.Sub(a1.ShiftAllRight(2))
	b3, b5 := a3.Add(a5.ShiftAllRight(2)), a3.ShiftAllRight(2).Sub(a5)
	return b0.Add(b7), b2.Add(b5), b4.Add(b3), b6.Add(b1), b6.Sub(b1), b4.Sub(b3), b2.Sub(b5), b0.Sub(b7)
}

// quarters spreads the bytes of two lines over the lanes: four of the first,
// four of the second, and so on.
var quarters = func() (t [2][32]int8) {
	for i := range t {
		for k := range t[i] {
			t[i][k] = -1
		}
		for k := range 4 {
			t[i][8*i+2*k], t[i][16+8*i+2*k] = int8(k), int8(4+k)
		}
	}
	return t
}()

func idct8Vector(dst []uint8, stride int, c *[64]int32, top int32) {
	c[0] += 32
	row := func(i int) i32 { return archsimd.LoadInt32x8Array((*[8]int32)(c[8*i:])) }
	r0, r1, r2, r3, r4, r5, r6, r7 := idct8Lanes(row(0), row(1), row(2), row(3), row(4), row(5), row(6), row(7))
	// Transpose.
	t0, t1 := r0.InterleaveLoGrouped(r1).AsInt64x4(), r0.InterleaveHiGrouped(r1).AsInt64x4()
	t2, t3 := r2.InterleaveLoGrouped(r3).AsInt64x4(), r2.InterleaveHiGrouped(r3).AsInt64x4()
	t4, t5 := r4.InterleaveLoGrouped(r5).AsInt64x4(), r4.InterleaveHiGrouped(r5).AsInt64x4()
	t6, t7 := r6.InterleaveLoGrouped(r7).AsInt64x4(), r6.InterleaveHiGrouped(r7).AsInt64x4()
	u0, u1 := t0.InterleaveLoGrouped(t2).AsInt32x8(), t0.InterleaveHiGrouped(t2).AsInt32x8()
	u2, u3 := t1.InterleaveLoGrouped(t3).AsInt32x8(), t1.InterleaveHiGrouped(t3).AsInt32x8()
	u4, u5 := t4.InterleaveLoGrouped(t6).AsInt32x8(), t4.InterleaveHiGrouped(t6).AsInt32x8()
	u6, u7 := t5.InterleaveLoGrouped(t7).AsInt32x8(), t5.InterleaveHiGrouped(t7).AsInt32x8()
	r0, r1, r2, r3, r4, r5, r6, r7 = idct8Lanes(
		u0.ConcatPermute128Scalars(0, 2, u4), u1.ConcatPermute128Scalars(0, 2, u5),
		u2.ConcatPermute128Scalars(0, 2, u6), u3.ConcatPermute128Scalars(0, 2, u7),
		u0.ConcatPermute128Scalars(1, 3, u4), u1.ConcatPermute128Scalars(1, 3, u5),
		u2.ConcatPermute128Scalars(1, 3, u6), u3.ConcatPermute128Scalars(1, 3, u7))
	zero := archsimd.Int32x8{}
	for i := range 8 {
		zero.StoreArray((*[8]int32)(c[8*i:]))
	}
	d := span(dst, 0, stride, 8, 8)
	// Two lines at a time, each in one half.
	add := func(y int, a, b i32) {
		p, q := line8(d, y*stride), line8(d, (y+1)*stride)
		v := a.ShiftAllRight(6).SaturateToInt16ConcatGrouped(b.ShiftAllRight(6)).AsInt64x4()
		// The order of the quarters is a, b, a, b.
		s := archsimd.BroadcastUint64x4(binary.LittleEndian.Uint64(p[:])).AsUint8x32().PermuteOrZeroGrouped(mask(&quarters[0]))
		t := archsimd.BroadcastUint64x4(binary.LittleEndian.Uint64(q[:])).AsUint8x32().PermuteOrZeroGrouped(mask(&quarters[1]))
		pq := s.Or(t).AsInt16x16()
		w := clampU8(v.AsInt16x16().Add(pq)).ToBits().ReshapeToUint8s().PermuteOrZeroGrouped(mask(&packLo))
		var out [4]uint64
		w.ReshapeToUint64s().StoreArray(&out)
		// Each half holds four samples of a, then four of b.
		x, z := out[0], out[2]
		binary.LittleEndian.PutUint64(p[:], x&0xFFFFFFFF|z<<32)
		binary.LittleEndian.PutUint64(q[:], x>>32|z&^0xFFFFFFFF)
	}
	add(0, r0, r1)
	add(2, r2, r3)
	add(4, r4, r5)
	add(6, r6, r7)
	archsimd.ClearAVXUpperBits()
}

// limits spreads four filter limits over the lanes, four for each.
var limitLanes = func() (t [32]int8) {
	for i := range 16 {
		t[2*i], t[2*i+1] = int8(2*(i/4)), int8(2*(i/4)+1)
	}
	return t
}()

var limitLanes2 = func() (t [32]int8) {
	for i := range 16 {
		t[2*i], t[2*i+1] = int8(2*(i/2&3)), int8(2*(i/2&3)+1)
	}
	return t
}()

func limits(tc *[4]int32, lanes *[32]int8) i16 {
	v := uint64(uint16(tc[0])) | uint64(uint16(tc[1]))<<16 | uint64(uint16(tc[2]))<<32 | uint64(uint16(tc[3]))<<48
	return archsimd.BroadcastUint64x4(v).AsInt8x32().PermuteOrZeroGrouped(mask(lanes)).AsInt16x16()
}

func below(a, b, limit i16) i16 { return limit.Greater(a.Sub(b).Abs()).ToInt16x16() }

// normalLuma filters 16 lines. It reports false if nothing changes.
func normalLuma(p2, p1, p0, q0, q1, q2 i16, alpha, beta int32, limit i16) (i16, i16, i16, i16, bool) {
	b := splat(int16(beta))
	on := below(p0, q0, splat(int16(alpha))).And(below(p1, p0, b)).And(below(q1, q0, b)).
		And(limit.Greater(splat(-1)).ToInt16x16())
	if on.IsZero() {
		return p1, p0, q0, q1, false
	}
	limit = limit.And(on)
	ap, aq := below(p2, p0, b).And(on), below(q2, q0, b).And(on)
	m := mean(p0, q0)
	neg := i16{}.Sub(limit)
	dp := p2.Add(m).Sub(p1.Add(p1)).ShiftAllRight(1).Max(neg).Min(limit).And(ap)
	dq := q2.Add(m).Sub(q1.Add(q1)).ShiftAllRight(1).Max(neg).Min(limit).And(aq)
	t := limit.Sub(ap).Sub(aq)
	d := q0.Sub(p0).ShiftAllLeft(2).Add(p1.Sub(q1)).Add(splat(4)).ShiftAllRight(3)
	d = d.Max(i16{}.Sub(t)).Min(t)
	return p1.Add(dp), clampU8(p0.Add(d)), clampU8(q0.Sub(d)), q1.Add(dq), true
}

// lines16 holds the bytes of 16 lines of eight samples each. The first four
// numbers are lines 0, 1, 8 and 9, and so on.
type lines16 [16]uint64

func (r *lines16) load(p unsafe.Pointer, stride int) {
	for i := range 4 {
		o := 2 * i * stride
		r[4*i] = binary.LittleEndian.Uint64(line8(p, o)[:])
		r[4*i+1] = binary.LittleEndian.Uint64(line8(p, o+stride)[:])
		r[4*i+2] = binary.LittleEndian.Uint64(line8(p, o+8*stride)[:])
		r[4*i+3] = binary.LittleEndian.Uint64(line8(p, o+9*stride)[:])
	}
}

func (r *lines16) store(p unsafe.Pointer, stride int) {
	for i := range 4 {
		o := 2 * i * stride
		binary.LittleEndian.PutUint64(line8(p, o)[:], r[4*i])
		binary.LittleEndian.PutUint64(line8(p, o+stride)[:], r[4*i+1])
		binary.LittleEndian.PutUint64(line8(p, o+8*stride)[:], r[4*i+2])
		binary.LittleEndian.PutUint64(line8(p, o+9*stride)[:], r[4*i+3])
	}
}

// columns turns the lines into eight columns.
func (r *lines16) columns() (p3, p2, p1, p0, q0, q1, q2, q3 i16) {
	load := func(i int) archsimd.Uint16x16 {
		return archsimd.LoadUint64x4Array((*[4]uint64)(r[4*i:])).ReshapeToUint8s().PermuteOrZeroGrouped(mask(&pairs)).ReshapeToUint16s()
	}
	r0, r1, r2, r3 := load(0), load(1), load(2), load(3)
	s0, s1 := r0.InterleaveLoGrouped(r1).ReshapeToUint32s(), r0.InterleaveHiGrouped(r1).ReshapeToUint32s()
	s2, s3 := r2.InterleaveLoGrouped(r3).ReshapeToUint32s(), r2.InterleaveHiGrouped(r3).ReshapeToUint32s()
	c01, c23 := s0.InterleaveLoGrouped(s2).ReshapeToUint8s(), s0.InterleaveHiGrouped(s2).ReshapeToUint8s()
	c45, c67 := s1.InterleaveLoGrouped(s3).ReshapeToUint8s(), s1.InterleaveHiGrouped(s3).ReshapeToUint8s()
	lo, hi := mask(&spreadLo), mask(&spreadHi)
	return c01.PermuteOrZeroGrouped(lo).AsInt16x16(), c01.PermuteOrZeroGrouped(hi).AsInt16x16(),
		c23.PermuteOrZeroGrouped(lo).AsInt16x16(), c23.PermuteOrZeroGrouped(hi).AsInt16x16(),
		c45.PermuteOrZeroGrouped(lo).AsInt16x16(), c45.PermuteOrZeroGrouped(hi).AsInt16x16(),
		c67.PermuteOrZeroGrouped(lo).AsInt16x16(), c67.PermuteOrZeroGrouped(hi).AsInt16x16()
}

// setColumns is the inverse of columns.
func (r *lines16) setColumns(p3, p2, p1, p0, q0, q1, q2, q3 i16) {
	two := func(x, y i16) archsimd.Uint16x16 { return x.Or(y.ShiftAllLeft(8)).ToBits() }
	k0, k1, k2, k3 := two(p3, p2), two(p1, p0), two(q0, q1), two(q2, q3)
	m0, m1 := k0.InterleaveLoGrouped(k1).ReshapeToUint32s(), k0.InterleaveHiGrouped(k1).ReshapeToUint32s()
	m2, m3 := k2.InterleaveLoGrouped(k3).ReshapeToUint32s(), k2.InterleaveHiGrouped(k3).ReshapeToUint32s()
	m0.InterleaveLoGrouped(m2).ReshapeToUint64s().StoreArray((*[4]uint64)(r[0:]))
	m0.InterleaveHiGrouped(m2).ReshapeToUint64s().StoreArray((*[4]uint64)(r[4:]))
	m1.InterleaveLoGrouped(m3).ReshapeToUint64s().StoreArray((*[4]uint64)(r[8:]))
	m1.InterleaveHiGrouped(m3).ReshapeToUint64s().StoreArray((*[4]uint64)(r[12:]))
}

func edgeLumaVector(p []uint8, at, across, along, seg int, alpha, beta int32, tc *[4]int32, top int32) {
	if seg != 4 {
		edgeLumaScalar(p, at, across, along, seg, alpha, beta, tc, top)
		return
	}
	limit := limits(tc, &limitLanes)
	if along == 1 {
		s := span(p, at-3*across, across, 16, 6)
		p2, p1, p0 := widen(line16(s, 0)), widen(line16(s, across)), widen(line16(s, 2*across))
		q0, q1, q2 := widen(line16(s, 3*across)), widen(line16(s, 4*across)), widen(line16(s, 5*across))
		p1, p0, q0, q1, ok := normalLuma(p2, p1, p0, q0, q1, q2, alpha, beta, limit)
		if ok {
			store2(p1, p0, line16(s, across), line16(s, 2*across))
			store2(q0, q1, line16(s, 3*across), line16(s, 4*across))
		}
		archsimd.ClearAVXUpperBits()
		return
	}
	var r lines16
	s := span(p, at-4, along, 8, 16)
	r.load(s, along)
	_, p2, p1, p0, q0, q1, q2, _ := r.columns()
	p1, p0, q0, q1, ok := normalLuma(p2, p1, p0, q0, q1, q2, alpha, beta, limit)
	if !ok {
		archsimd.ClearAVXUpperBits()
		return
	}
	// Only the four columns next to the edge have changed.
	a, b := p1.Or(p0.ShiftAllLeft(8)), q0.Or(q1.ShiftAllLeft(8))
	var t [16]uint32
	a.InterleaveLoGrouped(b).AsUint32x8().StoreArray((*[8]uint32)(t[:]))
	a.InterleaveHiGrouped(b).AsUint32x8().StoreArray((*[8]uint32)(t[8:]))
	archsimd.ClearAVXUpperBits()
	for y := range 4 {
		q := unsafe.Add(s, y*along+2)
		binary.LittleEndian.PutUint32(line4(q, 0)[:], t[y])
		binary.LittleEndian.PutUint32(line4(q, 4*along)[:], t[8+y])
		q = unsafe.Add(q, 8*along)
		binary.LittleEndian.PutUint32(line4(q, 0)[:], t[4+y])
		binary.LittleEndian.PutUint32(line4(q, 4*along)[:], t[12+y])
	}
}

func choose(m, a, b i16) i16 { return a.And(m).Or(b.AndNot(m)) }

// strongLuma16 is the filter for intra macroblocks.
func strongLuma16(p3, p2, p1, p0, q0, q1, q2, q3 i16, alpha, beta int32) (i16, i16, i16, i16, i16, i16, bool) {
	b := splat(int16(beta))
	on := below(p0, q0, splat(int16(alpha))).And(below(p1, p0, b)).And(below(q1, q0, b))
	if on.IsZero() {
		return p2, p1, p0, q0, q1, q2, false
	}
	near := below(p0, q0, splat(int16(alpha>>2+2))).And(on)
	ap, aq := below(p2, p0, b).And(near), below(q2, q0, b).And(near)
	two, four := splat(2), splat(4)
	s := p0.Add(q0)
	sp, sq := s.Add(p1), s.Add(q1)
	weakP := p1.Add(p1).Add(p0).Add(q1).Add(two).ShiftAllRight(2)
	weakQ := q1.Add(q1).Add(q0).Add(p1).Add(two).ShiftAllRight(2)
	np0 := p2.Add(sp).Add(sp).Add(q1).Add(four).ShiftAllRight(3)
	np1 := p2.Add(sp).Add(two).ShiftAllRight(2)
	np2 := p3.Add(p2).ShiftAllLeft(1).Add(p2).Add(sp).Add(four).ShiftAllRight(3)
	nq0 := q2.Add(sq).Add(sq).Add(p1).Add(four).ShiftAllRight(3)
	nq1 := q2.Add(sq).Add(two).ShiftAllRight(2)
	nq2 := q3.Add(q2).ShiftAllLeft(1).Add(q2).Add(sq).Add(four).ShiftAllRight(3)
	return choose(ap, np2, p2), choose(ap, np1, p1), choose(ap, np0, choose(on, weakP, p0)),
		choose(aq, nq0, choose(on, weakQ, q0)), choose(aq, nq1, q1), choose(aq, nq2, q2), true
}

func strongLumaVector(p []uint8, at, across, along, n int, alpha, beta int32) {
	if n != 16 {
		strongLumaScalar(p, at, across, along, n, alpha, beta)
		return
	}
	if along == 1 {
		s := span(p, at-4*across, across, 16, 8)
		p3, p2, p1, p0 := widen(line16(s, 0)), widen(line16(s, across)), widen(line16(s, 2*across)), widen(line16(s, 3*across))
		q0, q1, q2, q3 := widen(line16(s, 4*across)), widen(line16(s, 5*across)), widen(line16(s, 6*across)), widen(line16(s, 7*across))
		p2, p1, p0, q0, q1, q2, ok := strongLuma16(p3, p2, p1, p0, q0, q1, q2, q3, alpha, beta)
		if ok {
			store2(p2, p1, line16(s, across), line16(s, 2*across))
			store2(p0, q0, line16(s, 3*across), line16(s, 4*across))
			store2(q1, q2, line16(s, 5*across), line16(s, 6*across))
		}
		archsimd.ClearAVXUpperBits()
		return
	}
	var r lines16
	s := span(p, at-4, along, 8, 16)
	r.load(s, along)
	p3, p2, p1, p0, q0, q1, q2, q3 := r.columns()
	p2, p1, p0, q0, q1, q2, ok := strongLuma16(p3, p2, p1, p0, q0, q1, q2, q3, alpha, beta)
	if ok {
		r.setColumns(p3, p2, p1, p0, q0, q1, q2, q3)
	}
	archsimd.ClearAVXUpperBits()
	if ok {
		r.store(s, along)
	}
}

func normalChroma(p1, p0, q0, q1 i16, alpha, beta int32, limit i16) (i16, i16) {
	b := splat(int16(beta))
	on := below(p0, q0, splat(int16(alpha))).And(below(p1, p0, b)).And(below(q1, q0, b)).
		And(limit.Greater(splat(-1)).ToInt16x16())
	t := limit.Add(splat(1)).And(on)
	d := q0.Sub(p0).ShiftAllLeft(2).Add(p1.Sub(q1)).Add(splat(4)).ShiftAllRight(3)
	d = d.Max(i16{}.Sub(t)).Min(t)
	return clampU8(p0.Add(d)), clampU8(q0.Sub(d))
}

func strongChroma8(p1, p0, q0, q1 i16, alpha, beta int32) (i16, i16) {
	b, two := splat(int16(beta)), splat(2)
	on := below(p0, q0, splat(int16(alpha))).And(below(p1, p0, b)).And(below(q1, q0, b))
	np := p1.Add(p1).Add(p0).Add(q1).Add(two).ShiftAllRight(2)
	nq := q1.Add(q1).Add(q0).Add(p1).Add(two).ShiftAllRight(2)
	return choose(on, np, p0), choose(on, nq, q0)
}

// Columns 0 to 3 of four lines of four bytes, as 16-bit lanes.
var column4 = [4][32]int8{column4Mask(0), column4Mask(1), column4Mask(2), column4Mask(3)}

func column4Mask(c int8) [32]int8 {
	return laneMask(c, -1, c+4, -1, c+8, -1, c+12, -1, -1, -1, -1, -1, -1, -1, -1, -1)
}

var limitLanes4 = [32]int8{
	0, 1, 0, 1, 2, 3, 2, 3, -1, -1, -1, -1, -1, -1, -1, -1,
	4, 5, 4, 5, 6, 7, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1,
}

// columns4 loads eight lines of four samples as columns. Each half of the
// registers has four lines.
func columns4(p []uint8, at, stride int) (a, b, c, d i16) {
	s := span(p, at, stride, 4, 8)
	var r [4]uint64
	for i := range r {
		o := 2 * i * stride
		r[i] = uint64(binary.LittleEndian.Uint32(line4(s, o)[:])) | uint64(binary.LittleEndian.Uint32(line4(s, o+stride)[:]))<<32
	}
	v := archsimd.LoadUint64x4Array(&r).ReshapeToUint8s()
	return v.PermuteOrZeroGrouped(mask(&column4[0])).AsInt16x16(), v.PermuteOrZeroGrouped(mask(&column4[1])).AsInt16x16(),
		v.PermuteOrZeroGrouped(mask(&column4[2])).AsInt16x16(), v.PermuteOrZeroGrouped(mask(&column4[3])).AsInt16x16()
}

// storePairs stores two columns made by columns4.
func storePairs(p []uint8, at, stride int, a, b i16) {
	var r [4]uint64
	a.Or(b.ShiftAllLeft(8)).ToBits().ReshapeToUint64s().StoreArray(&r)
	archsimd.ClearAVXUpperBits()
	s := span(p, at, stride, 2, 8)
	for i := range 8 {
		v := uint16(r[i>>2<<1] >> (i & 3 * 16))
		*(*[2]uint8)(unsafe.Add(s, i*stride)) = [2]uint8{uint8(v), uint8(v >> 8)}
	}
}

func edgeChromaVector(p []uint8, at, across, along, seg int, alpha, beta int32, tc *[4]int32, top int32) {
	if seg == 2 && across == 1 {
		p1, p0, q0, q1 := columns4(p, at-2, along)
		p0, q0 = normalChroma(p1, p0, q0, q1, alpha, beta, limits(tc, &limitLanes4))
		storePairs(p, at-1, along, p0, q0)
		return
	}
	if seg != 2 || along != 1 {
		edgeChromaScalar(p, at, across, along, seg, alpha, beta, tc, top)
		return
	}
	limit := limits(tc, &limitLanes2)
	s := span(p, at-2*across, across, 16, 4)
	p1, p0 := widen(line16(s, 0)), widen(line16(s, across))
	q0, q1 := widen(line16(s, 2*across)), widen(line16(s, 3*across))
	p0, q0 = normalChroma(p1, p0, q0, q1, alpha, beta, limit)
	put2(s, across, across, 8, p0, q0)
	archsimd.ClearAVXUpperBits()
}

func strongChromaVector(p []uint8, at, across, along, n int, alpha, beta int32) {
	if n == 8 && across == 1 {
		p1, p0, q0, q1 := columns4(p, at-2, along)
		p0, q0 = strongChroma8(p1, p0, q0, q1, alpha, beta)
		storePairs(p, at-1, along, p0, q0)
		return
	}
	if n != 8 || along != 1 {
		strongChromaScalar(p, at, across, along, n, alpha, beta)
		return
	}
	s := span(p, at-2*across, across, 16, 4)
	p1, p0 := widen(line16(s, 0)), widen(line16(s, across))
	q0, q1 := widen(line16(s, 2*across)), widen(line16(s, 3*across))
	p0, q0 = strongChroma8(p1, p0, q0, q1, alpha, beta)
	put2(s, across, across, 8, p0, q0)
	archsimd.ClearAVXUpperBits()
}

var (
	groupColumns = laneMask(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)
	limitAcross  = laneMask(0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7)
	limitDown    = [32]int8{
		0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3,
		4, 5, 4, 5, 6, 7, 6, 7, 4, 5, 4, 5, 6, 7, 6, 7,
	}
)

func chromaPairVector(u, v []uint8, at, across, along int, alpha, beta int32, tc *[4]int32, top int32) {
	if along == 1 {
		s, t := span(u, at-2*across, across, 8, 4), span(v, at-2*across, across, 8, 4)
		load := func(o int) i16 {
			a := archsimd.BroadcastUint64x2(binary.LittleEndian.Uint64(line8(s, o)[:]))
			b := archsimd.BroadcastUint64x2(binary.LittleEndian.Uint64(line8(t, o)[:]))
			return a.InterleaveLo(b).ReshapeToUint8s().ExtendToUint16().BitsToInt16()
		}
		p0, q0 := chroma16(load(0), load(across), load(2*across), load(3*across), alpha, beta, tc, &limitAcross)
		var r [4]uint64
		p0.Or(q0.ShiftAllLeft(8)).AsUint8x32().PermuteOrZeroGrouped(mask(&evenOdd)).ReshapeToUint64s().StoreArray(&r)
		archsimd.ClearAVXUpperBits()
		binary.LittleEndian.PutUint64(line8(s, across)[:], r[0])
		binary.LittleEndian.PutUint64(line8(s, 2*across)[:], r[1])
		binary.LittleEndian.PutUint64(line8(t, across)[:], r[2])
		binary.LittleEndian.PutUint64(line8(t, 2*across)[:], r[3])
		return
	}
	// Lines 0 to 3 of both planes, then 4 to 7.
	load := func(p []uint8) i32 {
		s := span(p, at-2, along, 4, 8)
		var r [4]uint64
		for i := range &r {
			o := 2 * i * along
			r[i] = uint64(binary.LittleEndian.Uint32(line4(s, o)[:])) | uint64(binary.LittleEndian.Uint32(line4(s, o+along)[:]))<<32
		}
		return archsimd.LoadUint64x4Array(&r).ReshapeToUint8s().PermuteOrZeroGrouped(mask(&groupColumns)).AsInt32x8()
	}
	a, b := load(u), load(v)
	p, q := a.InterleaveLoGrouped(b).AsUint8x32(), a.InterleaveHiGrouped(b).AsUint8x32()
	lo, hi := mask(&spreadLo), mask(&spreadHi)
	p0, q0 := chroma16(p.PermuteOrZeroGrouped(lo).AsInt16x16(), p.PermuteOrZeroGrouped(hi).AsInt16x16(),
		q.PermuteOrZeroGrouped(lo).AsInt16x16(), q.PermuteOrZeroGrouped(hi).AsInt16x16(), alpha, beta, tc, &limitDown)
	var r [4]uint64
	p0.Or(q0.ShiftAllLeft(8)).ToBits().ReshapeToUint64s().StoreArray(&r)
	archsimd.ClearAVXUpperBits()
	s, t := span(u, at-1, along, 2, 8), span(v, at-1, along, 2, 8)
	for i := range 4 {
		o, k := i*along, 16*i&63
		binary.LittleEndian.PutUint16((*[2]uint8)(unsafe.Add(s, o))[:], uint16(r[0]>>k))
		binary.LittleEndian.PutUint16((*[2]uint8)(unsafe.Add(t, o))[:], uint16(r[1]>>k))
		o += 4 * along
		binary.LittleEndian.PutUint16((*[2]uint8)(unsafe.Add(s, o))[:], uint16(r[2]>>k))
		binary.LittleEndian.PutUint16((*[2]uint8)(unsafe.Add(t, o))[:], uint16(r[3]>>k))
	}
}

func chroma16(p1, p0, q0, q1 i16, alpha, beta int32, tc *[4]int32, lanes *[32]int8) (i16, i16) {
	if tc == nil {
		return strongChroma8(p1, p0, q0, q1, alpha, beta)
	}
	return normalChroma(p1, p0, q0, q1, alpha, beta, limits(tc, lanes))
}

// evenOdd takes the first bytes of all pairs, then the second ones.
var evenOdd = laneMask(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15)
