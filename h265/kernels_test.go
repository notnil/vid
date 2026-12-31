package h265

import (
	"math/rand/v2"
	"slices"
	"testing"
)

// TestKernels compares the vector versions of the kernels with the scalar ones.
func TestKernels(t *testing.T) {
	t.Run("8", func(t *testing.T) { testKernels[uint8](t, 8) })
	t.Run("10", func(t *testing.T) { testKernels[uint16](t, 10) })
	t.Run("12", func(t *testing.T) { testKernels[uint16](t, 12) })
}

func testKernels[T sample](t *testing.T, depth int) {
	var plain kernels[T]
	scalarKernels(&plain)
	fast := plain
	vectorize(&fast)
	r := rand.New(rand.NewPCG(1, uint64(depth)))
	top := int32(1)<<depth - 1
	const stride = 96
	fill := func(p []T, kind int) {
		base := r.IntN(int(top) + 1)
		for i := range p {
			switch kind {
			case 0:
				p[i] = T(r.IntN(int(top) + 1))
			case 1:
				p[i] = T(min(max(base+r.IntN(7)-3, 0), int(top)))
			default:
				p[i] = T(r.IntN(2) * int(top))
			}
		}
	}
	src := make([]T, stride*100)
	a, b := make([]T, stride*100), make([]T, stride*100)
	same := func(name string, args ...any) {
		t.Helper()
		if !slices.Equal(a, b) {
			i := 0
			for a[i] == b[i] {
				i++
			}
			t.Fatalf("%s %v: sample %d, %d is %d, want %d", name, args, i%stride, i/stride, b[i], a[i])
		}
	}
	var rows scratch
	pred := func(p []int16) {
		for i := range p {
			p[i] = int16(r.IntN(1<<14+1<<13) - 1<<12)
		}
	}
	for round := range 3000 {
		fill(src, round%3)
		fill(a, round/3%3)
		copy(b, a)
		w, h := []int{2, 4, 6, 8, 12, 16, 24, 32, 48, 64}[r.IntN(10)], 2*(1+r.IntN(32))
		down := uint(depth - 8)
		p, q := make([]int16, 64*64), make([]int16, 64*64)
		o := 4*stride + 4
		fx, fy := r.IntN(4), r.IntN(4)
		check := func(name string) {
			t.Helper()
			for y := range h {
				if !slices.Equal(p[64*y:][:w], q[64*y:][:w]) {
					t.Fatalf("%s %dx%d at %d, %d: line %d is %v, want %v", name, w, h, fx, fy, y, q[64*y:][:w], p[64*y:][:w])
				}
			}
		}
		plain.luma(p, src, o, stride, w, h, fx, fy, down, &rows)
		fast.luma(q, src, o, stride, w, h, fx, fy, down, &rows)
		check("luma")
		fx, fy = r.IntN(8), r.IntN(8)
		plain.chroma(p, src, o, stride, w, h, fx, fy, down, &rows)
		fast.chroma(q, src, o, stride, w, h, fx, fy, down, &rows)
		check("chroma")

		pred(p)
		pred(q)
		plain.put(a[o:], stride, p, w, h, 6-down, top)
		fast.put(b[o:], stride, p, w, h, 6-down, top)
		same("put", w, h)
		plain.mix(a[o:], stride, p, q, w, h, 7-down, top)
		fast.mix(b[o:], stride, p, q, w, h, 7-down, top)
		same("mix", w, h)
		denom := uint(r.IntN(8))
		w0, w1, off := int32(1)<<denom+int32(r.IntN(256)-128), int32(1)<<denom+int32(r.IntN(256)-128), int32(r.IntN(256)-128)<<down
		plain.weigh(a[o:], stride, p, w, h, w0, off, 6-down+denom, top)
		fast.weigh(b[o:], stride, p, w, h, w0, off, 6-down+denom, top)
		same("weigh", w, h, w0, off, denom)
		plain.blend(a[o:], stride, p, q, w, h, w0, w1, off, 6-down+denom, top)
		fast.blend(b[o:], stride, p, q, w, h, w0, w1, off, 6-down+denom, top)
		same("blend", w, h, w0, w1, off, denom)

		fill(a, round%3)
		copy(b, a)
		lg := 2 + r.IntN(4)
		n := 1 << lg
		if n >= 8 {
			lanes := make([]int32, 8*n)
			for i := range lanes {
				lanes[i] = int32(r.IntN(1<<17) - 1<<16)
				if round&1 == 0 {
					lanes[i] >>= 8
				}
			}
			plain.addLanes(a[o:], stride, lanes, n, top)
			fast.addLanes(b[o:], stride, lanes, n, top)
			same("addLanes", n)
		}
		v := int32(r.IntN(600) - 300)
		plain.addFlat(a[o:], stride, n, v, top)
		fast.addFlat(b[o:], stride, n, v, top)
		same("addFlat", n, v)
		var line [113]T
		fill(line[:], round%3)
		plain.planar(a[o:], stride, (*[80]T)(line[:]), (*[80]T)(line[20:]), lg, depth)
		fast.planar(b[o:], stride, (*[80]T)(line[:]), (*[80]T)(line[20:]), lg, depth)
		same("planar", n)
		angle := angles[r.IntN(33)]
		plain.slant(a[o:], stride, &line, n, angle, depth)
		fast.slant(b[o:], stride, &line, n, angle, depth)
		same("slant", n, angle)
		plain.transpose(a[o:], stride, src, n)
		fast.transpose(b[o:], stride, src, n)
		same("transpose", n)

		for range 8 {
			fill(a, 1)
			for i := range a {
				if i%stride >= 40 || i/stride >= 40 {
					a[i] = T(min(int32(a[i])+int32(round&31), top))
				}
			}
			copy(b, a)
			var beta, tc [4]int32
			for i := range beta {
				if r.IntN(4) > 0 {
					beta[i], tc[i] = int32(betaTable[r.IntN(52)])<<(depth-8), int32(tcTable[r.IntN(54)])<<(depth-8)
				}
			}
			at := 40*stride + 40
			across, along := 1, stride
			if r.IntN(2) == 0 {
				across, along = stride, 1
			}
			plain.edgeLuma(a, at, across, along, &beta, &tc, top)
			fast.edgeLuma(b, at, across, along, &beta, &tc, top)
			same("edgeLuma", across, beta, tc)
			lines := 8 << r.IntN(2)
			plain.edgeChroma(a, at, across, along, lines, &tc, top)
			fast.edgeChroma(b, at, across, along, lines, &tc, top)
			same("edgeChroma", across, lines, tc)
		}

		offsets := [5]int16{int16(r.IntN(63) - 31), int16(r.IntN(63) - 31), 0, int16(r.IntN(63) - 31), int16(r.IntN(63) - 31)}
		first := r.IntN(32)
		plain.saoBands(a[o:], stride, src, o, stride, w, h, (*[4]int16)(offsets[:]), first, depth)
		fast.saoBands(b[o:], stride, src, o, stride, w, h, (*[4]int16)(offsets[:]), first, depth)
		same("saoBands", w, offsets, first)
		plain.saoEdges(a[o:], stride, src, o, stride, stride+1, w, h, &offsets, top)
		fast.saoEdges(b[o:], stride, src, o, stride, stride+1, w, h, &offsets, top)
		same("saoEdges", w, offsets)
	}
}

func TestTransform(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for range 20000 {
		lg := 3 + r.IntN(3)
		last := r.IntN(1 << lg)
		src := make([]int32, 32*32)
		for i := range src {
			src[i] = int32(r.IntN(1<<16) - 1<<15)
		}
		shift := []int{7, 12, 10, 8, 4}[r.IntN(5)]
		a, b := make([]int32, 32*32), make([]int32, 32*32)
		inverseLanesScalar(a, 32, src, 32, lg, last, shift)
		inverseLanes(b, 32, src, 32, lg, last, shift)
		if !slices.Equal(a, b) {
			t.Fatal("inverseLanes", lg, last, shift)
		}
		var c, d [64]int32
		turn8Scalar(&c, src, 32)
		turn8(&d, src, 32)
		if c != d {
			t.Fatal("turn8")
		}
	}
}
