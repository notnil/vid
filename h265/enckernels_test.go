package h265

import (
	"math/rand/v2"
	"slices"
	"testing"
)

// TestEncKernels compares the vector code with the scalar one.
func TestEncKernels(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	plain, fast := scalarEncKernels(), newEncKernels()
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
		a := p[r.IntN(20):]
		width := 1 + r.IntN(300)
		var f, g [3][]uint8
		for i := range f {
			f[i], g[i] = make([]uint8, width), make([]uint8, width)
		}
		plain.half(f[0], f[1], f[2], p, 4*stride, stride, width)
		fast.half(g[0], g[1], g[2], p, 4*stride, stride, width)
		check("half", slices.Equal(f[0], g[0]) && slices.Equal(f[1], g[1]) && slices.Equal(f[2], g[2]))

		var s, u [5]tally
		w, h := 1+r.IntN(64), 1+r.IntN(64)
		d := [4]int{1, stride, stride + 1, stride - 1}[r.IntN(4)]
		plain.sort(&s, a, stride, q, 2*stride, stride, d, w, h)
		fast.sort(&u, a, stride, q, 2*stride, stride, d, w, h)
		check("sort", s == u)
	}
}
