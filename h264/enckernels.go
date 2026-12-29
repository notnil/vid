package h264

// The encoder works on blocks 16 samples wide without gaps between the rows:
// 16x16 for luma, and 16x8 for chroma, with Cb on the left and Cr on the right.
// Rows holds eight rows of them.
type (
	strip = [64]uint8  // four rows, or four 4x4 blocks
	rows  = [128]uint8 // eight rows, or two 8x8 blocks
)

// encKernels are the inner loops of the encoder. Transformed blocks are
// transposed, as in the decoder.
type encKernels struct {
	// sad and satd compare eight rows with a reference. They return the
	// results for the left and the right half. The satd of a block is half of
	// the sum of the transformed differences.
	sad  func(src *rows, ref []uint8, stride int) (l, r int32)
	satd func(src *rows, ref []uint8, stride int) (l, r int32)
	// satd4 returns results for the four blocks of a strip, and satd8 for two
	// blocks with the 8x8 transform.
	satd4 func(a, b *strip, out *[4]int32)
	satd8 func(a, b *rows) (l, r int32)
	ssd   func(a, b *rows) (l, r int32)

	forward4 func(c *[64]int16, src, pred *strip)
	forward8 func(c *[128]int16, src, pred *rows)
	inverse4 func(dst *strip, c *[64]int16)
	inverse8 func(dst *rows, c *[128]int16)
	// quant divides 16 coefficients: |c| + bias times factor / 65536. It
	// reports if any is left.
	quant func(level, c *[16]int16, factor, bias *[16]uint16) bool
	scale func(c, level *[16]int16, factor *[16]int16)

	// average mixes eight rows of two references.
	average func(dst *rows, a []uint8, as int, b []uint8, bs int)
	load    func(dst *rows, a []uint8, as int)
	store   func(dst []uint8, ds int, src *rows)

	// half filters n samples of a row at o of p for the planes of half
	// positions: right, below, and both.
	half func(right, below, both []uint8, p []uint8, o, stride, n int)
	// shrink halves two rows in both directions.
	shrink func(dst, a, b []uint8)
	// variance adds up the samples of eight rows, and their squares, for both
	// halves.
	variance func(p []uint8, stride int) (sum, square [2]uint32)
}

func newEncKernels() encKernels {
	k := encKernels{
		sad: sadScalar, satd: satdScalar, satd4: satd4Scalar, satd8: satd8Scalar, ssd: ssdScalar,
		forward4: forward4Scalar, forward8: forward8Scalar, inverse4: inverse4Scalar, inverse8: inverse8Scalar,
		quant: quantScalar, scale: scaleScalar,
		average: averageScalar, load: loadScalar, store: storeScalar,
		half: halfScalar, shrink: shrinkScalar, variance: varianceScalar,
	}
	vectorizeEnc(&k)
	return k
}

func sadScalar(src *rows, ref []uint8, stride int) (l, r int32) {
	for y := range 8 {
		a, b := src[16*y:][:16], ref[y*stride:][:16]
		for x := range 8 {
			l += abs(int32(a[x]) - int32(b[x]))
			r += abs(int32(a[8+x]) - int32(b[8+x]))
		}
	}
	return l, r
}

func hadamard4(d *[16]int32) (sum int32) {
	for i := range 4 {
		a, b, c, e := d[4*i], d[4*i+1], d[4*i+2], d[4*i+3]
		s, t, u, v := a+b, a-b, c+e, c-e
		d[4*i], d[4*i+1], d[4*i+2], d[4*i+3] = s+u, t+v, s-u, t-v
	}
	for i := range 4 {
		a, b, c, e := d[i], d[4+i], d[8+i], d[12+i]
		s, t, u, v := a+b, a-b, c+e, c-e
		sum += abs(s+u) + abs(t+v) + abs(s-u) + abs(t-v)
	}
	return sum
}

func satd4Scalar(a, b *strip, out *[4]int32) {
	for i := range 4 {
		var d [16]int32
		for k := range d {
			o := k>>2*16 + 4*i + k&3
			d[k] = int32(a[o]) - int32(b[o])
		}
		out[i] = hadamard4(&d) >> 1
	}
}

func satdScalar(src *rows, ref []uint8, stride int) (l, r int32) {
	for i := range 8 {
		var d [16]int32
		x, y := i&3*4, i>>2*4
		for k := range d {
			d[k] = int32(src[16*(y+k>>2)+x+k&3]) - int32(ref[(y+k>>2)*stride+x+k&3])
		}
		if s := hadamard4(&d); x < 8 {
			l += s
		} else {
			r += s
		}
	}
	return l >> 1, r >> 1
}

func satd8Scalar(a, b *rows) (l, r int32) {
	var out [2]int32
	for i := range out {
		var d [64]int32
		for k := range d {
			o := k>>3*16 + 8*i + k&7
			d[k] = int32(a[o]) - int32(b[o])
		}
		for range 2 {
			var t [64]int32
			for y := range 8 {
				v := (*[8]int32)(d[8*y:])
				for s := 4; s > 0; s >>= 1 {
					for x := range 8 {
						if x&s == 0 {
							v[x], v[x+s] = v[x]+v[x+s], v[x]-v[x+s]
						}
					}
				}
				for x := range 8 {
					t[8*x+y] = v[x]
				}
			}
			d = t
		}
		for _, v := range d {
			out[i] += abs(v)
		}
		out[i] = (out[i] + 2) >> 2
	}
	return out[0], out[1]
}

func ssdScalar(a, b *rows) (l, r int32) {
	for i := range a {
		d := int32(a[i]) - int32(b[i])
		if i&8 == 0 {
			l += d * d
		} else {
			r += d * d
		}
	}
	return l, r
}

func forward4Scalar(c *[64]int16, src, pred *strip) {
	for i := range 4 {
		var t [16]int32 // columns
		for x := range 4 {
			var d [4]int32
			for y := range 4 {
				o := 16*y + 4*i + x
				d[y] = int32(src[o]) - int32(pred[o])
			}
			a, b, e, f := d[0]+d[3], d[1]+d[2], d[1]-d[2], d[0]-d[3]
			t[4*x], t[4*x+1], t[4*x+2], t[4*x+3] = a+b, 2*f+e, a-b, f-2*e
		}
		for y := range 4 {
			d := [4]int32{t[y], t[4+y], t[8+y], t[12+y]}
			a, b, e, f := d[0]+d[3], d[1]+d[2], d[1]-d[2], d[0]-d[3]
			o := 16*i + y
			c[o], c[o+4], c[o+8], c[o+12] = int16(a+b), int16(2*f+e), int16(a-b), int16(f-2*e)
		}
	}
}

func dct8(d *[8]int32) {
	a, b, c, e := d[0]+d[7], d[1]+d[6], d[2]+d[5], d[3]+d[4]
	s, t, u, v := a+e, b+c, a-e, b-c
	f, g, h, i := d[0]-d[7], d[1]-d[6], d[2]-d[5], d[3]-d[4]
	j, k := g+h+f+f>>1, f-i-(h+h>>1)
	l, m := f+i-(g+g>>1), g-h+i+i>>1
	*d = [8]int32{s + t, j + m>>2, u + v>>1, k + l>>2, s - t, l - k>>2, u>>1 - v, j>>2 - m}
}

func forward8Scalar(c *[128]int16, src, pred *rows) {
	for i := range 2 {
		var t [64]int32
		for x := range 8 {
			var d [8]int32
			for y := range d {
				o := 16*y + 8*i + x
				d[y] = int32(src[o]) - int32(pred[o])
			}
			dct8(&d)
			copy(t[8*x:], d[:])
		}
		for y := range 8 {
			var d [8]int32
			for x := range d {
				d[x] = t[8*x+y]
			}
			dct8(&d)
			for x, v := range d {
				c[64*i+8*x+y] = int16(v)
			}
		}
	}
}

func inverse4Scalar(dst *strip, c *[64]int16) {
	for i := range 4 {
		var b [16]int32
		for k := range b {
			b[k] = int32(c[16*i+k])
		}
		idct4Scalar(dst[4*i:], 16, &b, 255)
	}
}

func inverse8Scalar(dst *rows, c *[128]int16) {
	for i := range 2 {
		var b [64]int32
		for k := range b {
			b[k] = int32(c[64*i+k])
		}
		idct8Scalar(dst[8*i:], 16, &b, 255)
	}
}

func quantScalar(level, c *[16]int16, factor, bias *[16]uint16) bool {
	any := int16(0)
	for i, v := range c {
		a := uint32(max(v, -v)) + uint32(bias[i])
		q := int16(a * uint32(factor[i]) >> 16)
		if v < 0 {
			q = -q
		} else if v == 0 {
			q = 0
		}
		level[i] = q
		any |= q
	}
	return any != 0
}

func scaleScalar(c, level *[16]int16, factor *[16]int16) {
	for i, v := range level {
		c[i] = v * factor[i]
	}
}

func averageScalar(dst *rows, a []uint8, as int, b []uint8, bs int) {
	for y := range 8 {
		d, s, t := dst[16*y:][:16], a[y*as:][:16], b[y*bs:][:16]
		for x := range d {
			d[x] = uint8((int(s[x]) + int(t[x]) + 1) >> 1)
		}
	}
}

func loadScalar(dst *rows, a []uint8, as int) {
	for y := range 8 {
		*(*[16]uint8)(dst[16*y:]) = *(*[16]uint8)(a[y*as:])
	}
}

func storeScalar(dst []uint8, ds int, src *rows) {
	for y := range 8 {
		*(*[16]uint8)(dst[y*ds:]) = *(*[16]uint8)(src[16*y:])
	}
}

func halfScalar(right, below, both, p []uint8, o, stride, n int) {
	tap := func(a, b, c, d, e, f int32) int32 { return a - 5*b + 20*c + 20*d - 5*e + f }
	for x := range n {
		h := o + x
		at := func(k int) int32 { return int32(p[k]) }
		right[x] = uint8(clip((tap(at(h-2), at(h-1), at(h), at(h+1), at(h+2), at(h+3))+16)>>5, 0, 255))
		var t [6]int32
		for i := range t {
			k := h + i - 2
			t[i] = tap(at(k-2*stride), at(k-stride), at(k), at(k+stride), at(k+2*stride), at(k+3*stride))
		}
		below[x] = uint8(clip((t[2]+16)>>5, 0, 255))
		both[x] = uint8(clip((tap(t[0], t[1], t[2], t[3], t[4], t[5])+512)>>10, 0, 255))
	}
}

func shrinkScalar(dst, a, b []uint8) {
	for x := range dst {
		l, r := (int(a[2*x])+int(b[2*x])+1)>>1, (int(a[2*x+1])+int(b[2*x+1])+1)>>1
		dst[x] = uint8((l + r + 1) >> 1)
	}
}

func varianceScalar(p []uint8, stride int) (sum, square [2]uint32) {
	for y := range 8 {
		for x, v := range p[y*stride:][:16] {
			sum[x>>3] += uint32(v)
			square[x>>3] += uint32(v) * uint32(v)
		}
	}
	return sum, square
}
