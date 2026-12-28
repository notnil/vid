package look

import (
	"math/rand/v2"
	"slices"
	"testing"
)

// TestKernels compares the vector code with the scalar one.
func TestKernels(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	k := NewKernels()
	const stride = 80
	p := make([]uint8, stride*40+64)
	var a, d, e Rows
	fill := func(s []uint8) {
		c, n := r.IntN(256), 1+r.IntN(256)
		for i := range s {
			s[i] = uint8(min(max(c+r.IntN(2*n)-n, 0), 255))
		}
	}
	type pair struct{ l, r int32 }
	two := func(l, r int32) pair { return pair{l, r} }
	check := func(name string, ok bool) {
		t.Helper()
		if !ok {
			t.Fatalf("%s differs", name)
		}
	}
	for range 3000 {
		fill(p)
		fill(a[:])
		o := r.IntN(48) + stride*r.IntN(8)
		check("SAD", two(k.SAD(&a, p[o:], stride)) == two(sadScalar(&a, p[o:], stride)))
		check("SATD", two(k.SATD(&a, p[o:], stride)) == two(satdScalar(&a, p[o:], stride)))
		k.Average(&d, p[o:], stride, a[:], 16)
		averageScalar(&e, p[o:], stride, a[:], 16)
		check("Average", d == e)
		n := 1 + r.IntN(100)
		h, g := make([]uint8, n), make([]uint8, n)
		k.Shrink(h, p, p[stride*4:])
		shrinkScalar(g, p, p[stride*4:])
		check("Shrink", slices.Equal(h, g))
		s0, q0 := k.Variance(p[o:], stride)
		s1, q1 := varianceScalar(p[o:], stride)
		check("Variance", s0 == s1 && q0 == q1)
	}
}
