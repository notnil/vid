package h264

import (
	"math/rand/v2"
	"slices"
	"testing"
)

// TestEncKernels compares the vector code with the scalar one.
func TestEncKernels(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	k := newEncKernels()
	const stride = 80
	p := make([]uint8, stride*40+64)
	var a, b, d, e rows
	fill := func(s []uint8) {
		switch r.IntN(4) {
		case 0:
			for i := range s {
				s[i] = uint8(r.IntN(2)) * 255
			}
		default:
			c, n := r.IntN(256), 1+r.IntN(128)
			for i := range s {
				s[i] = uint8(min(max(c+r.IntN(2*n)-n, 0), 255))
			}
		}
	}
	type pair struct{ l, r int32 }
	for range 3000 {
		fill(p)
		fill(a[:])
		fill(b[:])
		o := r.IntN(48) + stride*r.IntN(8)
		check := func(name string, ok bool) {
			t.Helper()
			if !ok {
				t.Fatalf("%s differs", name)
			}
		}
		two := func(l, r int32) pair { return pair{l, r} }
		check("sad", two(k.sad(&a, p[o:], stride)) == two(sadScalar(&a, p[o:], stride)))
		check("satd", two(k.satd(&a, p[o:], stride)) == two(satdScalar(&a, p[o:], stride)))
		check("satd8", two(k.satd8(&a, &b)) == two(satd8Scalar(&a, &b)))
		check("ssd", two(k.ssd(&a, &b)) == two(ssdScalar(&a, &b)))
		var s4, t4 [4]int32
		k.satd4((*strip)(a[:]), (*strip)(b[:]), &s4)
		satd4Scalar((*strip)(a[:]), (*strip)(b[:]), &t4)
		check("satd4", s4 == t4)

		var c4, d4 [64]int16
		k.forward4(&c4, (*strip)(a[:]), (*strip)(b[:]))
		forward4Scalar(&d4, (*strip)(a[:]), (*strip)(b[:]))
		check("forward4", c4 == d4)
		var c8, d8 [128]int16
		k.forward8(&c8, &a, &b)
		forward8Scalar(&d8, &a, &b)
		check("forward8", c8 == d8)

		var factor, bias [16]uint16
		var back [16]int16
		for i := range factor {
			factor[i], bias[i], back[i] = uint16(r.IntN(30000)), uint16(r.IntN(3000)), int16(r.IntN(200))
		}
		var l, m [16]int16
		x := k.quant(&l, (*[16]int16)(c8[16:]), &factor, &bias)
		y := quantScalar(&m, (*[16]int16)(c8[16:]), &factor, &bias)
		check("quant", x == y && l == m)
		k.scale(&l, &l, &back)
		scaleScalar(&m, &m, &back)
		check("scale", l == m)

		for i := range c4 {
			c4[i] /= 4
		}
		for i := range c8 {
			c8[i] /= 8
		}
		d, e = b, b
		k.inverse4((*strip)(d[:]), &c4)
		inverse4Scalar((*strip)(e[:]), &c4)
		check("inverse4", d == e)
		d, e = b, b
		k.inverse8(&d, &c8)
		inverse8Scalar(&e, &c8)
		check("inverse8", d == e)

		k.average(&d, p[o:], stride, a[:], 16)
		averageScalar(&e, p[o:], stride, a[:], 16)
		check("average", d == e)
		k.load(&d, p[o:], stride)
		loadScalar(&e, p[o:], stride)
		check("load", d == e)

		n := 1 + r.IntN(300)
		var h, g [3][]uint8
		for i := range h {
			h[i], g[i] = make([]uint8, n), make([]uint8, n)
		}
		at := 2*stride + 2
		k.half(h[0], h[1], h[2], p, at, stride, n)
		halfScalar(g[0], g[1], g[2], p, at, stride, n)
		check("half", slices.Equal(h[0], g[0]) && slices.Equal(h[1], g[1]) && slices.Equal(h[2], g[2]))
		n = 1 + r.IntN(100)
		k.shrink(h[0][:min(n, len(h[0]))], p, p[stride*4:])
		shrinkScalar(g[0][:min(n, len(h[0]))], p, p[stride*4:])
		check("shrink", slices.Equal(h[0], g[0]))
		s0, q0 := k.variance(p[o:], stride)
		s1, q1 := varianceScalar(p[o:], stride)
		check("variance", s0 == s1 && q0 == q1)
	}
}

func BenchmarkEncKernels(b *testing.B) {
	k := newEncKernels()
	var x, y rows
	var c4 [64]int16
	var c8 [128]int16
	var o [4]int32
	var f [16]uint16
	p := make([]uint8, 4096*8)
	for name, fn := range map[string]func(){
		"sad": func() { k.sad(&x, p, 100) }, "satd": func() { k.satd(&x, p, 100) }, "satd8": func() { k.satd8(&x, &y) },
		"satd4": func() { k.satd4((*strip)(x[:]), (*strip)(y[:]), &o) }, "ssd": func() { k.ssd(&x, &y) },
		"forward4": func() { k.forward4(&c4, (*strip)(x[:]), (*strip)(y[:])) }, "forward8": func() { k.forward8(&c8, &x, &y) },
		"inverse4": func() { k.inverse4((*strip)(x[:]), &c4) }, "inverse8": func() { k.inverse8(&x, &c8) },
		"quant":    func() { k.quant((*[16]int16)(c4[:]), (*[16]int16)(c8[:]), &f, &f) },
		"half1024": func() { k.half(p[8192:], p[16384:], p[24576:], p, 2100, 1024, 1024) },
		"average":  func() { k.average(&x, p, 100, y[:], 16) }, "load": func() { k.load(&x, p, 100) },
	} {
		b.Run(name, func(b *testing.B) {
			for b.Loop() {
				fn()
			}
		})
	}
}
