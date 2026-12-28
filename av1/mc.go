package av1

// Predictions that are joined later keep more bits than samples have, and are
// moved into the range of 16 bits.
func pairFormat(depth int) (bits int, bias int32) {
	if depth == 8 {
		return 4, 0
	}
	return 14 - depth, 8192
}

func sum8[T sample](s []T, f *[8]int8) int32 {
	s = s[:8:8]
	return int32(s[0])*int32(f[0]) + int32(s[1])*int32(f[1]) + int32(s[2])*int32(f[2]) + int32(s[3])*int32(f[3]) +
		int32(s[4])*int32(f[4]) + int32(s[5])*int32(f[5]) + int32(s[6])*int32(f[6]) + int32(s[7])*int32(f[7])
}

func column8[T uint8 | uint16 | int16](s []T, o, st int, f *[8]int8) int32 {
	v := int32(0)
	for i, c := range f {
		v += int32(s[o+(i-3)*st]) * int32(c)
	}
	return v
}

// filterAcross runs the horizontal filter over h lines.
func filterAcross[T sample](mid []int16, src []T, o, ss, w, h int, f *[8]int8, bits int) {
	shift := 6 - bits
	round := int32(1) << shift >> 1
	for y := range h {
		s := src[o+y*ss-3:][:w+7]
		out := mid[y*midStride:][:w]
		for x := range out {
			out[x] = int16((sum8(s[x:], f) + round) >> shift)
		}
	}
}

// filterBlock predicts samples from position o of src. fh and fv are the
// filters for the two directions, or nil.
func filterBlock[T sample](dst []T, ds int, src []T, o, ss, w, h int, fh, fv *[8]int8, mid []int16, depth int) {
	bits, _ := pairFormat(depth)
	maxv := int32(1)<<depth - 1
	switch {
	case fh != nil && fv != nil:
		filterAcross(mid, src, o-3*ss, ss, w, h+7, fh, bits)
		round := int32(1) << (6 + bits) >> 1
		for y := range h {
			out := dst[y*ds:][:w]
			for x := range out {
				v := (column8(mid, (y+3)*midStride+x, midStride, fv) + round) >> (6 + bits)
				out[x] = T(min(max(v, 0), maxv))
			}
		}
	case fh != nil:
		round := 32 + int32(1)<<(6-bits)>>1
		for y := range h {
			s := src[o+y*ss-3:][:w+7]
			out := dst[y*ds:][:w]
			for x := range out {
				out[x] = T(min(max((sum8(s[x:], fh)+round)>>6, 0), maxv))
			}
		}
	case fv != nil:
		for y := range h {
			out := dst[y*ds:][:w]
			for x := range out {
				out[x] = T(min(max((column8(src, o+y*ss+x, ss, fv)+32)>>6, 0), maxv))
			}
		}
	default:
		for y := range h {
			copy(dst[y*ds:][:w], src[o+y*ss:])
		}
	}
}

// filterPair is filterBlock for predictions that are joined later.
func filterPair[T sample](dst []int16, src []T, o, ss, w, h int, fh, fv *[8]int8, mid []int16, depth int) {
	bits, bias := pairFormat(depth)
	shift := 6 - bits
	round := int32(1) << shift >> 1
	switch {
	case fh != nil && fv != nil:
		filterAcross(mid, src, o-3*ss, ss, w, h+7, fh, bits)
		for y := range h {
			out := dst[y*w:][:w]
			for x := range out {
				out[x] = int16((column8(mid, (y+3)*midStride+x, midStride, fv)+32)>>6 - bias)
			}
		}
	case fh != nil:
		for y := range h {
			s := src[o+y*ss-3:][:w+7]
			out := dst[y*w:][:w]
			for x := range out {
				out[x] = int16((sum8(s[x:], fh)+round)>>shift - bias)
			}
		}
	case fv != nil:
		for y := range h {
			out := dst[y*w:][:w]
			for x := range out {
				out[x] = int16((column8(src, o+y*ss+x, ss, fv)+round)>>shift - bias)
			}
		}
	default:
		for y := range h {
			s := src[o+y*ss:][:w]
			for x, v := range s {
				dst[y*w+x] = int16(int32(v)<<bits - bias)
			}
		}
	}
}

// filterScaled predicts from a picture of another size. px and py are the
// fractions of the first position, and dx and dy the steps, in units of 1/1024.
func filterScaled[T sample](to target[T], src []T, o, ss, w, h, px, py, dx, dy int, filter [2]uint8, depth int) {
	bits, bias := pairFormat(depth)
	maxv := int32(1)<<depth - 1
	shift := 6 - bits
	var lines [8][128]int16
	next := -3 // the line of src to filter
	for y := range h {
		at := py >> 10
		for ; next <= at+4; next++ {
			s := src[o+next*ss-3:]
			out := lines[next&7][:w]
			pos := px
			for x := range out {
				if f := taps(filter[1], w, pos&0x3ff>>6); f != nil {
					out[x] = int16((sum8(s[pos>>10:], f) + 1<<shift>>1) >> shift)
				} else {
					out[x] = int16(int32(s[pos>>10+3]) << bits)
				}
				pos += dx
			}
		}
		f := taps(filter[0], h, py&0x3ff>>6)
		if f == nil {
			f = &[8]int8{3: 64}
		}
		for x := range w {
			v := int32(0)
			for i, c := range f {
				v += int32(lines[(at+i-3)&7][x]) * int32(c)
			}
			if to.pair != nil {
				to.pair[y*w+x] = int16((v+32)>>6 - bias)
			} else {
				to.dst[y*to.stride+x] = T(min(max((v+1<<(6+bits)>>1)>>(6+bits), 0), maxv))
			}
		}
		py += dy
	}
}

// warpAcross runs the horizontal filters for a part of 8x8 samples.
func warpAcross[T sample](mid *[15 * 8]int16, src []T, o, ss int, a *[4]int16, fx, bits int) {
	shift := 7 - bits
	for y := range 15 {
		s := src[o+(y-3)*ss-3:][:15]
		f := fx
		for x := range 8 {
			mid[y*8+x] = int16((sum8(s[x:], &warpFilters[64+(f+512)>>10]) + 1<<shift>>1) >> shift)
			f += int(a[0])
		}
		fx += int(a[1])
	}
}

func warpBlock[T sample](dst []T, ds int, src []T, o, ss int, a *[4]int16, fx, fy, depth int) {
	bits, _ := pairFormat(depth)
	maxv := int32(1)<<depth - 1
	var mid [15 * 8]int16
	warpAcross(&mid, src, o, ss, a, fx, bits)
	shift := 7 + bits
	for y := range 8 {
		f := fy
		for x := range 8 {
			v := (column8(mid[:], (y+3)*8+x, 8, &warpFilters[64+(f+512)>>10]) + 1<<shift>>1) >> shift
			dst[y*ds+x] = T(min(max(v, 0), maxv))
			f += int(a[2])
		}
		fy += int(a[3])
	}
}

func warpPair[T sample](dst *[64]int16, src []T, o, ss int, a *[4]int16, fx, fy, depth int) {
	bits, bias := pairFormat(depth)
	var mid [15 * 8]int16
	warpAcross(&mid, src, o, ss, a, fx, bits)
	for y := range 8 {
		f := fy
		for x := range 8 {
			dst[y*8+x] = int16((column8(mid[:], (y+3)*8+x, 8, &warpFilters[64+(f+512)>>10])+64)>>7 - bias)
			f += int(a[2])
		}
		fy += int(a[3])
	}
}

func average[T sample](dst []T, ds int, a, b []int16, w, h, depth int) {
	bits, bias := pairFormat(depth)
	maxv := int32(1)<<depth - 1
	round := int32(1)<<bits + 2*bias
	for y := range h {
		out, a, b := dst[y*ds:][:w], a[y*w:][:w], b[y*w:][:w]
		for x := range out {
			out[x] = T(min(max((int32(a[x])+int32(b[x])+round)>>(bits+1), 0), maxv))
		}
	}
}

func weighted[T sample](dst []T, ds int, a, b []int16, w, h int, weight int32, depth int) {
	bits, bias := pairFormat(depth)
	maxv := int32(1)<<depth - 1
	round := int32(8)<<bits + 16*bias
	for y := range h {
		out, a, b := dst[y*ds:][:w], a[y*w:][:w], b[y*w:][:w]
		for x := range out {
			out[x] = T(min(max((int32(a[x])*weight+int32(b[x])*(16-weight)+round)>>(bits+4), 0), maxv))
		}
	}
}

func masked[T sample](dst []T, ds int, a, b []int16, w, h int, mask []uint8, depth int) {
	bits, bias := pairFormat(depth)
	maxv := int32(1)<<depth - 1
	round := int32(32)<<bits + 64*bias
	for y := range h {
		out, a, b, m := dst[y*ds:][:w], a[y*w:][:w], b[y*w:][:w], mask[y*w:][:w]
		for x := range out {
			k := int32(m[x])
			out[x] = T(min(max((int32(a[x])*k+int32(b[x])*(64-k)+round)>>(bits+6), 0), maxv))
		}
	}
}

// differenceMask prefers a where the two differ.
func differenceMask(mask []uint8, a, b []int16, depth int) {
	bits, _ := pairFormat(depth)
	shift := depth + bits - 4
	round := int32(1) << (shift - 5)
	mask, b = mask[:len(a)], b[:len(a)]
	for i, v := range a {
		mask[i] = uint8(min(38+(abs32(int32(v)-int32(b[i]))+round)>>shift, 64))
	}
}

// shrinkMask makes the mask for chroma of a mask of w by h, in place.
func shrinkMask(mask []uint8, w, h, sx, sy, sign int) {
	if sx == 0 {
		return
	}
	o := 0
	for y := 0; y < h; y += 1 + sy {
		m := mask[y*w:]
		for x := 0; x < w; x += 2 {
			v := int(m[x]) + int(m[x+1])
			if sy != 0 {
				v += int(m[w+x]) + int(m[w+x+1]) + 1
			}
			mask[o] = uint8((v + 1 - sign) >> (1 + sy))
			o++
		}
	}
}

func mix[T sample](a, b T, m int32) T { return T((int32(a)*(64-m) + int32(b)*m + 32) >> 6) }

func blend[T sample](dst []T, ds int, src []T, w, h int, mask []uint8) {
	for y := range h {
		out, s, m := dst[y*ds:][:w], src[y*w:][:w], mask[y*w:][:w]
		for x := range out {
			out[x] = mix(out[x], s[x], int32(m[x]))
		}
	}
}

// blendRight mixes in a prediction that fades out to the right.
func blendRight[T sample](dst []T, ds int, src []T, w, h int) {
	mask := overlapMasks[w:][:w*3>>2]
	for y := range h {
		out, s := dst[y*ds:], src[y*w:]
		for x, m := range mask {
			out[x] = mix(out[x], s[x], int32(m))
		}
	}
}

// blendDown mixes in a prediction that fades out downwards.
func blendDown[T sample](dst []T, ds int, src []T, w, h int) {
	for y, m := range overlapMasks[h:][:h*3>>2] {
		out, s := dst[y*ds:][:w], src[y*w:][:w]
		for x := range out {
			out[x] = mix(out[x], s[x], int32(m))
		}
	}
}
