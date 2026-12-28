package pel

import (
	"math/rand/v2"
	"slices"
	"testing"
)

// TestKernels compares the vector code with the scalar one.
func TestKernels(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	plain, fast := Scalar(), New()
	const stride = 100
	p, q := make([]uint8, stride*80), make([]uint8, stride*80)
	fill := func(s []uint8) {
		if r.IntN(4) == 0 {
			for i := range s {
				s[i] = uint8(r.IntN(2)) * 255
			}
			return
		}
		c, n := r.IntN(256), 1+r.IntN(128)
		for i := range s {
			s[i] = uint8(min(max(c+r.IntN(2*n)-n, 0), 255))
		}
	}
	check := func(name string, ok bool) {
		t.Helper()
		if !ok {
			t.Fatalf("%s differs", name)
		}
	}
	for range 3000 {
		fill(p)
		fill(q)
		w, h := 8*(1+r.IntN(8)), 8*(1+r.IntN(8))
		a, b := p[r.IntN(20):], q[r.IntN(20):]
		check("sad", plain.SAD(a, stride, b, stride, w, h) == fast.SAD(a, stride, b, stride, w, h))
		check("sse", plain.SSE(a, stride, b, stride, w, h) == fast.SSE(a, stride, b, stride, w, h))
		odd := w - r.IntN(8)
		check("sse of any width", plain.SSE(a, stride, b, stride, odd, h) == fast.SSE(a, stride, b, stride, odd, h))
		check("satd", plain.SATD(a, stride, b, stride, w, h) == fast.SATD(a, stride, b, stride, w, h))
		check("satd4", plain.SATD(a, stride, b, stride, 4, 4) == fast.SATD(a, stride, b, stride, 4, 4))
		check("sad 4x8", plain.SAD(a, stride, b, stride, 4, 8) == fast.SAD(a, stride, b, stride, 4, 8))
		check("sad 8x4", plain.SAD(a, stride, b, stride, 8, 4) == fast.SAD(a, stride, b, stride, 8, 4))
		check("satd 4x8", plain.SATD(a, stride, b, stride, 4, 8) == fast.SATD(a, stride, b, stride, 4, 8))
		check("satd 8x4", plain.SATD(a, stride, b, stride, 8, 4) == fast.SATD(a, stride, b, stride, 8, 4))
		m, n := make([]uint8, 64*64), make([]uint8, 64*64)
		plain.Average(m, 64, a, stride, b, stride, w, h)
		fast.Average(n, 64, a, stride, b, stride, w, h)
		check("average", slices.Equal(m, n))
	}
}
