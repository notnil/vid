package h264

import (
	"math/rand/v2"
	"reflect"
	"slices"
	"testing"
)

// TestKernels compares the vector code with the scalar code.
func TestKernels(t *testing.T) {
	fast := newKernels[uint8]()
	if reflect.ValueOf(fast.luma).Pointer() == reflect.ValueOf(lumaScalar[uint8]).Pointer() {
		t.Skip("no vector code")
	}
	r := rand.New(rand.NewPCG(1, 2))
	const stride = 64
	const at = 20*stride + 16
	src := make([]uint8, 64*stride)
	a, b := make([]uint8, 64*stride), make([]uint8, 64*stride)
	fillRandom := func(smooth bool) {
		base := r.IntN(256)
		for i := range src {
			v := r.IntN(400) - 70 // often at the limits
			if smooth {
				v = base + r.IntN(13) - 6
			}
			src[i] = uint8(min(max(v, 0), 255))
			a[i] = uint8(min(max(v+r.IntN(4), 0), 255))
		}
		copy(b, a)
	}
	check := func(name string, args ...any) {
		t.Helper()
		for i := range a {
			if a[i] != b[i] {
				t.Fatalf("%s %v: sample %d, %d is %d, not %d", name, args, i%stride-16, i/stride-20, a[i], b[i])
			}
		}
	}
	for n := range 400 {
		fillRandom(n%4 != 0)
		for _, w := range []int{4, 8, 16} {
			for _, h := range []int{4, 8, 16} {
				for f := range 16 {
					fast.luma(a[at:], stride, src, at, stride, w, h, f&3, f>>2, 255)
					lumaScalar(b[at:], stride, src, at, stride, w, h, f&3, f>>2, 255)
					check("luma", w, h, f&3, f>>2)
				}
				fx, fy := r.IntN(8), r.IntN(8)
				fast.chroma(a[at:], stride, src[at:], stride, w/2, h/2, fx, fy)
				chromaScalar(b[at:], stride, src[at:], stride, w/2, h/2, fx, fy)
				check("chroma", w/2, h/2, fx, fy)
				for _, w := range []int{w, w / 2} {
					fast.mix(a[at:], stride, src[at:], 16, w, h)
					mixScalar(b[at:], stride, src[at:], 16, w, h)
					check("mix", w, h)
					w0, w1, off, d := r.Int32N(256)-128, r.Int32N(256)-128, r.Int32N(256)-128, uint(r.IntN(8))
					fast.weigh(a[at:], stride, w, h, w0, off, d, 255)
					weighScalar(b[at:], stride, w, h, w0, off, d, 255)
					check("weigh", w, h, w0, off, d)
					fast.blend(a[at:], stride, src[at:], 16, w, h, w0, w1, off, d, 255)
					blendScalar(b[at:], stride, src[at:], 16, w, h, w0, w1, off, d, 255)
					check("blend", w, h, w0, w1, off, d)
				}
			}
		}
		amount := []int32{10, 200, 4000}[n%3]
		var c, e [64]int32
		for i := range c {
			if r.IntN(3) == 0 {
				c[i] = r.Int32N(2*amount) - amount
			}
		}
		e = c
		fast.idct8(a[at:], stride, &c, 255)
		idct8Scalar(b[at:], stride, &e, 255)
		check("idct8")
		if c != e {
			t.Fatal("idct8 does not clear the block")
		}
		f := [16]int32(e[:])
		for i := range f {
			f[i] = r.Int32N(2*amount) - amount
		}
		g := f
		fast.idct4(a[at:], stride, &f, 255)
		idct4Scalar(b[at:], stride, &g, 255)
		check("idct4")

		alpha, beta := r.Int32N(256), r.Int32N(19)
		var tc [4]int32
		for i := range tc {
			tc[i] = r.Int32N(27) - 1
		}
		for _, d := range [][2]int{{1, stride}, {stride, 1}} {
			fillRandom(true)
			fast.edgeLuma(a, at, d[0], d[1], 4, alpha, beta, &tc, 255)
			edgeLumaScalar(b, at, d[0], d[1], 4, alpha, beta, &tc, 255)
			check("edgeLuma", d, alpha, beta, tc)
			fillRandom(true)
			fast.strongLuma(a, at, d[0], d[1], 16, alpha, beta)
			strongLumaScalar(b, at, d[0], d[1], 16, alpha, beta)
			check("strongLuma", d, alpha, beta)
			fillRandom(true)
			fast.edgeChroma(a, at, d[0], d[1], 2, alpha, beta, &tc, 255)
			edgeChromaScalar(b, at, d[0], d[1], 2, alpha, beta, &tc, 255)
			check("edgeChroma", d, alpha, beta, tc)
			fillRandom(true)
			fast.strongChroma(a, at, d[0], d[1], 8, alpha, beta)
			strongChromaScalar(b, at, d[0], d[1], 8, alpha, beta)
			check("strongChroma", d, alpha, beta)
			for _, tc := range []*[4]int32{&tc, nil} {
				fillRandom(true)
				a2, b2 := slices.Clone(a), slices.Clone(b)
				slices.Reverse(a2)
				slices.Reverse(b2)
				fast.chromaPair(a, a2, at, d[0], d[1], alpha, beta, tc, 255)
				chromaPairScalar(b, b2, at, d[0], d[1], alpha, beta, tc, 255)
				check("chromaPair", d, alpha, beta, tc)
				copy(a, a2)
				copy(b, b2)
				check("chromaPair, second plane", d, alpha, beta, tc)
			}
		}
	}
}
