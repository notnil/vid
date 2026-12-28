// Package pel has the inner loops that compare and mix blocks of samples. The
// encoders share it.
package pel

// Kernels work on blocks whose sides are multiples of eight. SAD and SATD take
// multiples of four as well.
type Kernels struct {
	SAD func(a []uint8, as int, b []uint8, bs int, w, h int) int32
	// SATD adds up a quarter of the differences after Hadamard transforms of
	// eight samples, or half of those after transforms of four if a side is
	// only that long.
	SATD func(a []uint8, as int, b []uint8, bs int, w, h int) int32
	// SSE adds up the squares of the differences.
	SSE func(a []uint8, as int, b []uint8, bs int, w, h int) int32
	// Average mixes two blocks.
	Average func(dst []uint8, ds int, a []uint8, as int, b []uint8, bs int, w, h int)
}

// Scalar returns the kernels in plain Go.
func Scalar() Kernels {
	return Kernels{SAD: sadScalar, SATD: satdScalar, SSE: sseScalar, Average: averageScalar}
}

// New returns the fastest kernels for the processor.
func New() Kernels {
	k := Scalar()
	vectorize(&k)
	return k
}

func sseScalar(a []uint8, as int, b []uint8, bs int, w, h int) (s int32) {
	for y := range h {
		p, q := a[y*as:][:w], b[y*bs:][:w]
		for x, v := range p {
			d := int32(v) - int32(q[x])
			s += d * d
		}
	}
	return s
}

func sadScalar(a []uint8, as int, b []uint8, bs int, w, h int) (s int32) {
	for y := range h {
		p, q := a[y*as:][:w], b[y*bs:][:w]
		for x, v := range p {
			d := int32(v) - int32(q[x])
			s += max(d, -d)
		}
	}
	return s
}

func satdScalar(a []uint8, as int, b []uint8, bs int, w, h int) (s int32) {
	n := 8
	if min(w, h) == 4 {
		n = 4
	}
	var t [64]int32
	for y := 0; y < h; y += n {
		for x := 0; x < w; x += n {
			for j := range n {
				p, q := a[(y+j)*as+x:][:n], b[(y+j)*bs+x:][:n]
				for i, v := range p {
					t[j*n+i] = int32(v) - int32(q[i])
				}
				hadamard(t[j*n:], n, 1)
			}
			for i := range n {
				hadamard(t[i:], n, n)
			}
			for _, v := range t[:n*n] {
				s += max(v, -v)
			}
		}
	}
	if n == 4 {
		return s >> 1
	}
	return (s + 2) >> 2
}

func hadamard(t []int32, n, step int) {
	for h := 1; h < n; h *= 2 {
		for i := 0; i < n; i += 2 * h {
			for j := i; j < i+h; j++ {
				a, b := t[j*step], t[(j+h)*step]
				t[j*step], t[(j+h)*step] = a+b, a-b
			}
		}
	}
}

func averageScalar(dst []uint8, ds int, a []uint8, as int, b []uint8, bs int, w, h int) {
	for y := range h {
		d, p, q := dst[y*ds:][:w], a[y*as:][:w], b[y*bs:][:w]
		for x := range d {
			d[x] = uint8((int(p[x]) + int(q[x]) + 1) >> 1)
		}
	}
}
