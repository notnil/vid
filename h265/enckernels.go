package h265

import "github.com/notnil/vid/internal/fdct"

// encKernels are the inner loops of the encoder.
type encKernels struct {
	// sad and satd compare blocks. Their sides are multiples of eight, and of
	// four also for satd. The latter adds up a quarter of the differences
	// after Hadamard transforms of eight samples, or half of those after
	// transforms of four if a side is only that long.
	sad  func(a []uint8, as int, b []uint8, bs int, w, h int) int32
	satd func(a []uint8, as int, b []uint8, bs int, w, h int) int32
	// average mixes blocks, whose width is a multiple of eight.
	average func(dst []uint8, ds int, a []uint8, as int, b []uint8, bs int, w, h int)

	// residual subtracts the prediction of a square block from the source and
	// returns the energy of the difference. res has eight columns each.
	residual func(res *[4]fdct.Lanes, src []uint8, ss int, pred []uint8, ps, n int) int32
	// levels multiplies magnitudes and rounds. The number of coefficients is a
	// multiple of eight.
	levels func(out []int32, co []float32, inv float32)

	// half filters n samples of a row at o of p for the planes of half
	// positions: right, below, and both.
	half func(right, below, both []uint8, p []uint8, o, stride, n int)

	// sort compares the samples of a block with the ones at a distance of d on
	// both sides, and adds up how far they are below the source by the kind of
	// edge.
	sort func(t *[5]tally, src []uint8, ss int, p []uint8, o, stride, d, w, h int)
}

func newEncKernels() encKernels {
	k := scalarEncKernels()
	vectorizeEnc(&k)
	return k
}

func scalarEncKernels() encKernels {
	return encKernels{
		sad: sadScalar, satd: satdScalar, average: averageScalar, residual: residualScalar, levels: levelsScalar,
		half: halfScalar, sort: sortScalar,
	}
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

func residualScalar(res *[4]fdct.Lanes, src []uint8, ss int, pred []uint8, ps, n int) (sum int32) {
	for y := range n {
		a, b := src[y*ss:][:n], pred[y*ps:][:n]
		for x, v := range a {
			d := int32(v) - int32(b[x])
			res[x>>3&3][y&63][x&7] = float32(d)
			sum += d * d
		}
	}
	return sum
}

func levelsScalar(out []int32, co []float32, inv float32) {
	for i, x := range co {
		out[i] = int32(float32(max(x, -x)*inv) + 0.5)
	}
}

func halfScalar(right, below, both, p []uint8, o, stride, n int) {
	tap := func(at func(int) int32) (v int32) {
		for i, c := range lumaTaps[2] {
			v += c * at(i-3)
		}
		return v
	}
	round := func(v int32, shift uint) uint8 { return uint8(min(max((v+1<<shift>>1)>>shift, 0), 255)) }
	for x := range n {
		h := o + x
		down := func(i int) int32 {
			return tap(func(k int) int32 { return int32(p[h+i+k*stride]) })
		}
		right[x] = round(tap(func(k int) int32 { return int32(p[h+k]) }), 6)
		below[x] = round(down(0), 6)
		both[x] = round(tap(down), 12)
	}
}

// tally counts samples and adds up how far they are below the source.
type tally struct{ n, sum int32 }

func sortScalar(t *[5]tally, src []uint8, ss int, p []uint8, o, stride, d, w, h int) {
	for y := range h {
		s, v, a, b := src[y*ss:][:w], p[o+y*stride:][:w], p[o+y*stride-d:][:w], p[o+y*stride+d:][:w]
		for x, c := range v {
			k := 2
			if c < a[x] {
				k--
			} else if c > a[x] {
				k++
			}
			if c < b[x] {
				k--
			} else if c > b[x] {
				k++
			}
			t[k].n++
			t[k].sum += int32(s[x]) - int32(c)
		}
	}
}
