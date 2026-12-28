package h265

import (
	"github.com/notnil/vid/internal/pel"
)

// encKernels are the inner loops of the encoder.
type encKernels struct {
	pel.Kernels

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
		Kernels: pel.Scalar(), half: halfScalar, sort: sortScalar,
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
