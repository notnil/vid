package vp9

import (
	"math/rand/v2"
	"slices"
	"testing"
)

// Vector code can write more to the right of a block, but nothing else.
func sameBlock[T sample](t *testing.T, what string, got, want []T, stride, w, h, more int) {
	t.Helper()
	for i := range got {
		x, y := i%stride, i/stride
		if got[i] != want[i] && (y >= h || x < w || x >= more) {
			t.Fatalf("%s: %dx%d: %d instead of %d at (%d, %d)", what, w, h, got[i], want[i], x, y)
		}
	}
}

func testFilters[T sample](t *testing.T, limit int32) {
	rnd := rand.New(rand.NewPCG(1, uint64(limit)))
	const stride = 64 + slack + 8
	src := make([]T, stride*(64+16))
	dst := make([]T, stride*(64+2))
	scalar, vector := scalarKernels[T](), newKernels[T]()
	for round := range 3000 {
		for i := range src {
			switch src[i] = T(rnd.Int32N(limit + 1)); round % 3 {
			case 0:
				src[i] = T(rnd.Int32N(2) * limit)
			case 1:
				src[i] = T(int32(i/stride/4+i%stride/4) & 1 * limit)
			}
		}
		w, h := 4+4*rnd.IntN(16), 4+4*rnd.IntN(16)
		taps := &filters[rnd.IntN(4)][1+rnd.IntN(15)]
		o := 3*stride + 3
		for i := range dst {
			dst[i] = T(rnd.Int32N(limit + 1))
		}
		a, b := slices.Clone(dst), slices.Clone(dst)
		scalar.across(a, stride, src, o, stride, w, h, taps, limit)
		vector.across(b, stride, src, o, stride, w, h, taps, limit)
		sameBlock(t, "across", b, a, stride, w, h, (w+31)&^31)
		a, b = slices.Clone(dst), slices.Clone(dst)
		scalar.down(a, stride, src, o, stride, w, h, taps, limit)
		vector.down(b, stride, src, o, stride, w, h, taps, limit)
		sameBlock(t, "down", b, a, stride, w, h, (w+31)&^31)
		a, b = slices.Clone(dst), slices.Clone(dst)
		scalar.average(a, stride, src, stride, w, h)
		vector.average(b, stride, src, stride, w, h)
		sameBlock(t, "average", b, a, stride, w, h, w)
	}
}

func TestFilters(t *testing.T) {
	t.Run("8", func(t *testing.T) { testFilters[uint8](t, 255) })
	t.Run("10", func(t *testing.T) { testFilters[uint16](t, 1023) })
	t.Run("12", func(t *testing.T) { testFilters[uint16](t, 4095) })
}

func TestTransforms(t *testing.T) {
	rnd := rand.New(rand.NewPCG(1, 2))
	const stride = 64
	var s, v transformSpace
	for range 20000 {
		tx, kind := rnd.IntN(4), rnd.IntN(4)
		if tx == tx32 {
			kind = dctDct
		}
		n := 4 << tx
		var coeffs [1024]int16
		mask := 0
		size := 1 << rnd.IntN(16)
		w, h := 1+rnd.IntN(n), 1+rnd.IntN(n)
		for range 1 + rnd.IntN(w*h) {
			at := rnd.IntN(w)*lineLen + rnd.IntN(h)
			coeffs[at] = int16(rnd.IntN(2*size) - size)
			mask |= at
		}
		a := make([]uint8, stride*(n+1))
		for i := range a {
			a[i] = uint8(rnd.IntN(256))
		}
		b := slices.Clone(a)
		inverseScalar(a, stride, &coeffs, tx, kind, mask, &s)
		inverse(b, stride, &coeffs, tx, kind, mask, &v)
		if !slices.Equal(a, b) {
			t.Fatalf("transform %d of kind %d with %dx%d coefficients below %d", n, kind, w, h, size)
		}
	}
}

func testEdges[T sample](t *testing.T, depth int) {
	rnd := rand.New(rand.NewPCG(1, uint64(depth)))
	const stride = 48
	limit := 1<<depth - 1
	scalar, vector := scalarKernels[T](), newKernels[T]()
	var f filterSpace
	var h header
	h.loop.sharpness = rnd.IntN(8)
	f.prepare(&h)
	for range 50000 {
		a := make([]T, stride*48)
		// Smooth samples with some noise, so that all filters are in use.
		noise, step := 1+rnd.IntN(8)<<(depth-8), rnd.IntN(3)<<(depth-8)
		base := rnd.IntN(limit + 1)
		for i := range a {
			a[i] = T(min(max(base+(i%stride+i/stride)/8*step+rnd.IntN(noise), 0), limit))
		}
		b := slices.Clone(a)
		widths := [4]uint8{0, 4, 8, 16}
		var r [4]run
		for i := range r {
			r[i] = run{widths[rnd.IntN(4)], f.limits[1+rnd.IntN(63)]}
			if i > 0 && rnd.IntN(2) > 0 {
				r[i] = r[0]
			}
		}
		across := rnd.IntN(2) > 0
		o := 8*stride + 8
		o2 := o + 16
		if !across {
			o2 = o + 16*stride
		}
		n, second := 2+2*rnd.IntN(2), 2*rnd.IntN(2)
		scalar.edge(a, a, o, o2, stride, across, &r, n, second, depth)
		vector.edge(b, b, o, o2, stride, across, &r, n, second, depth)
		if !slices.Equal(a, b) {
			t.Fatalf("%v %v, %d runs, %d", across, r, n, second)
		}
	}
}

func TestEdges(t *testing.T) {
	t.Run("8", func(t *testing.T) { testEdges[uint8](t, 8) })
	t.Run("10", func(t *testing.T) { testEdges[uint16](t, 10) })
	t.Run("12", func(t *testing.T) { testEdges[uint16](t, 12) })
}
