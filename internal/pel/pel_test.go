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

// TestTight has blocks that end where their slices end.
func TestTight(t *testing.T) {
	plain, fast := Scalar(), New()
	r := rand.New(rand.NewPCG(7, 8))
	for _, size := range [][2]int{{4, 4}, {4, 8}, {8, 4}, {8, 8}, {8, 16}, {16, 8}, {16, 16}, {24, 24}, {32, 32}, {64, 64}} {
		w, h := size[0], size[1]
		a, b := make([]uint8, w*h), make([]uint8, w*h)
		for i := range a {
			a[i], b[i] = uint8(r.Uint32()), uint8(r.Uint32())
		}
		if plain.SAD(a, w, b, w, w, h) != fast.SAD(a, w, b, w, w, h) {
			t.Errorf("sad %dx%d differs", w, h)
		}
		if plain.SATD(a, w, b, w, w, h) != fast.SATD(a, w, b, w, w, h) {
			t.Errorf("satd %dx%d differs", w, h)
		}
		if w%8 != 0 || h%8 != 0 {
			continue
		}
		if plain.SSE(a, w, b, w, w, h) != fast.SSE(a, w, b, w, w, h) {
			t.Errorf("sse %dx%d differs", w, h)
		}
		m, n := make([]uint8, w*h), make([]uint8, w*h)
		plain.Average(m, w, a, w, b, w, w, h)
		fast.Average(n, w, a, w, b, w, w, h)
		if !slices.Equal(m, n) {
			t.Errorf("average %dx%d differs", w, h)
		}
	}
}

func TestAround(t *testing.T) {
	const width, height = 12, 9
	src := make([]uint8, 16*height)
	for i := range src {
		src[i] = uint8(i)
	}
	dst := make([]uint8, 20*20)
	for x := -30; x < 30; x++ {
		for y := -30; y < 30; y += 3 {
			for _, w := range []int{5, 20} {
				Around(dst, 20, src, 16, x, y, w, 20, width, height)
				for j := range 20 {
					for i := range w {
						want := src[min(max(y+j, 0), height-1)*16+min(max(x+i, 0), width-1)]
						if dst[20*j+i] != want {
							t.Fatalf("at %d, %d: sample %d, %d is %d, not %d", x, y, i, j, dst[20*j+i], want)
						}
					}
				}
			}
		}
	}
}

func TestEven(t *testing.T) {
	k := New()
	for _, size := range [][2]int{{8, 8}, {8, 16}, {16, 16}, {32, 16}, {64, 64}} {
		w, h := size[0], size[1]
		a, b := make([]uint8, 80*h), make([]uint8, 80*h)
		for i := range a {
			a[i] = 3
		}
		if !k.Even(a, 80, b, 80, w, h, 1.1) {
			t.Errorf("%dx%d: equal errors are not even", w, h)
		}
		a[80*(h/2)+w/2] = 200
		if k.Even(a, 80, b, 80, w, h, 1.1) {
			t.Errorf("%dx%d: an error in one quarter is even", w, h)
		}
	}
}
