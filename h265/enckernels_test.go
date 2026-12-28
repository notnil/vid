package h265

import (
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/notnil/vid/internal/fdct"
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
		w, h := 8*(1+r.IntN(8)), 8*(1+r.IntN(8))
		a, b := p[r.IntN(20):], q[r.IntN(20):]
		check("sad", plain.sad(a, stride, b, stride, w, h) == fast.sad(a, stride, b, stride, w, h))
		check("satd", plain.satd(a, stride, b, stride, w, h) == fast.satd(a, stride, b, stride, w, h))
		check("satd4", plain.satd(a, stride, b, stride, 4, 4) == fast.satd(a, stride, b, stride, 4, 4))
		check("sad 4x8", plain.sad(a, stride, b, stride, 4, 8) == fast.sad(a, stride, b, stride, 4, 8))
		check("sad 8x4", plain.sad(a, stride, b, stride, 8, 4) == fast.sad(a, stride, b, stride, 8, 4))
		check("satd 4x8", plain.satd(a, stride, b, stride, 4, 8) == fast.satd(a, stride, b, stride, 4, 8))
		check("satd 8x4", plain.satd(a, stride, b, stride, 8, 4) == fast.satd(a, stride, b, stride, 8, 4))
		m, n := make([]uint8, 64*64), make([]uint8, 64*64)
		plain.average(m, 64, a, stride, b, stride, w, h)
		fast.average(n, 64, a, stride, b, stride, w, h)
		check("average", slices.Equal(m, n))

		size := 4 << r.IntN(4)
		var res, out [4]fdct.Lanes
		check("residual", plain.residual(&res, a, stride, b, stride, size) == fast.residual(&out, a, stride, b, stride, size))
		for y := range size {
			for x := range size {
				check("residual", res[x>>3][y][x&7] == out[x>>3][y][x&7])
			}
		}
		var co [64]float32
		for i := range co {
			co[i] = (r.Float32() - 0.5) * 2000
		}
		var l, k [64]int32
		inv := r.Float32()
		plain.levels(l[:], co[:], inv)
		fast.levels(k[:], co[:], inv)
		check("levels", l == k)

		width := 1 + r.IntN(300)
		var f, g [3][]uint8
		for i := range f {
			f[i], g[i] = make([]uint8, width), make([]uint8, width)
		}
		plain.half(f[0], f[1], f[2], p, 4*stride, stride, width)
		fast.half(g[0], g[1], g[2], p, 4*stride, stride, width)
		check("half", slices.Equal(f[0], g[0]) && slices.Equal(f[1], g[1]) && slices.Equal(f[2], g[2]))

		var s, u [5]tally
		w, h = 1+r.IntN(64), 1+r.IntN(64)
		d := [4]int{1, stride, stride + 1, stride - 1}[r.IntN(4)]
		plain.sort(&s, a, stride, q, 2*stride, stride, d, w, h)
		fast.sort(&u, a, stride, q, 2*stride, stride, d, w, h)
		check("sort", s == u)
	}
}
