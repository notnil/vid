package look

// Rows is a block of 16x8 samples, or two of 8x8.
type Rows = [128]uint8

// Kernels are the inner loops of motion search. They work on eight rows of 16
// samples and return the results for the left and the right half.
type Kernels struct {
	// SAD and SATD compare a block with a reference. The SATD is half of the
	// sum of the differences after transforms of 4x4 samples.
	SAD  func(src *Rows, ref []uint8, stride int) (l, r int32)
	SATD func(src *Rows, ref []uint8, stride int) (l, r int32)
	// Average mixes two references.
	Average func(dst *Rows, a []uint8, as int, b []uint8, bs int)
	// Shrink halves two rows in both directions.
	Shrink func(dst, a, b []uint8)
	// Variance adds up the samples and their squares.
	Variance func(p []uint8, stride int) (sum, square [2]uint32)
}

// NewKernels returns the fastest kernels for the processor.
func NewKernels() Kernels {
	k := Kernels{SAD: sadScalar, SATD: satdScalar, Average: averageScalar, Shrink: shrinkScalar, Variance: varianceScalar}
	vectorize(&k)
	return k
}

func sadScalar(src *Rows, ref []uint8, stride int) (l, r int32) {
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

func satdScalar(src *Rows, ref []uint8, stride int) (l, r int32) {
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

func averageScalar(dst *Rows, a []uint8, as int, b []uint8, bs int) {
	for y := range 8 {
		d, s, t := dst[16*y:][:16], a[y*as:][:16], b[y*bs:][:16]
		for x := range d {
			d[x] = uint8((int(s[x]) + int(t[x]) + 1) >> 1)
		}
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
