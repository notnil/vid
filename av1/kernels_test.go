package av1

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"
)

const testStride = 128 + slack + 8

// sameBlock compares what two kernels wrote. Vector code can write more to
// the right of a block, up to column more, but nothing else.
func sameBlock[T sample | int16 | int32](t *testing.T, what string, got, want []T, stride, w, h, more int) {
	t.Helper()
	for i := range got {
		x, y := i%stride, i/stride
		if got[i] != want[i] && (y >= h || x < w || x >= more) {
			t.Fatalf("%s: %dx%d: %d instead of %d at (%d, %d)", what, w, h, got[i], want[i], x, y)
		}
	}
}

// tester has random input for kernels.
type tester[T sample] struct {
	*testing.T
	rnd            *rand.Rand
	depth          int
	limit          int32
	scalar, vector kernels[T]
	src, dst       []T
}

func forDepths(t *testing.T, a func(*tester[uint8]), b func(*tester[uint16])) {
	t.Run("8", func(t *testing.T) { a(newTester[uint8](t, 8)) })
	t.Run("10", func(t *testing.T) { b(newTester[uint16](t, 10)) })
	t.Run("12", func(t *testing.T) { b(newTester[uint16](t, 12)) })
}

func newTester[T sample](t *testing.T, depth int) *tester[T] {
	return &tester[T]{T: t, rnd: rand.New(rand.NewPCG(1, uint64(depth))), depth: depth, limit: 1<<depth - 1,
		scalar: scalarKernels[T](), vector: newKernels[T](depth),
		src: make([]T, testStride*(128+16)), dst: make([]T, testStride*(128+4))}
}

// fill makes noise, extreme values, or stripes.
func (t *tester[T]) fill(s []T) {
	kind := t.rnd.IntN(3)
	for i := range s {
		switch kind {
		case 0:
			s[i] = T(t.rnd.Int32N(2) * t.limit)
		case 1:
			s[i] = T(int32(i/testStride/4+i%testStride/4) & 1 * t.limit)
		default:
			s[i] = T(t.rnd.Int32N(t.limit + 1))
		}
	}
}

// compare runs both versions of a kernel on copies of the output.
func (t *tester[T]) compare(what string, w, h, more int, run func(k *kernels[T], dst []T)) {
	t.Helper()
	t.fill(t.dst)
	a, b := slices.Clone(t.dst), slices.Clone(t.dst)
	run(&t.scalar, a)
	run(&t.vector, b)
	sameBlock(t.T, what, b, a, testStride, w, h, more)
}

func (t *tester[T]) size(least, most int) (w, h int) {
	for {
		w, h = least<<t.rnd.IntN(8), least<<t.rnd.IntN(8)
		if w <= most && h <= most && w <= 4*h && h <= 4*w {
			return
		}
	}
}

func testMotion[T sample](t *tester[T]) {
	mid := make([]int16, midStride*(128+8))
	pair := func(k *kernels[T], o, w, h int, fh, fv *[8]int8) []int16 {
		p := make([]int16, 128*128+16)
		k.pair(p, t.src, o, testStride, w, h, fh, fv, mid, t.depth)
		return p[:w*h]
	}
	for range t.rounds(300) {
		t.fill(t.src)
		w, h := t.size(2, 128)
		o := 3*testStride + 3
		filter := func(size int) *[8]int8 { return taps(uint8(t.rnd.IntN(4)), size, t.rnd.IntN(4)*t.rnd.IntN(6)) }
		fh, fv := filter(w), filter(h)
		t.compare("block", w, h, w+32, func(k *kernels[T], dst []T) {
			k.block(dst, testStride, t.src, o, testStride, w, h, fh, fv, mid, t.depth)
		})
		if w < 4 || h < 4 {
			continue
		}
		p, q := pair(&t.scalar, o, w, h, fh, fv), pair(&t.vector, o, w, h, fh, fv)
		sameBlock(t.T, "pair", q, p, w, w, h, w)
		t.fill(t.src)
		q = pair(&t.scalar, o, w, h, filter(w), filter(h))
		t.compare("average", w, h, w, func(k *kernels[T], dst []T) { k.average(dst, testStride, p, q, w, h, t.depth) })
		weight := int32(t.rnd.IntN(17))
		t.compare("weighted", w, h, w, func(k *kernels[T], dst []T) { k.weighted(dst, testStride, p, q, w, h, weight, t.depth) })
		m := make([]uint8, w*h)
		for i := range m {
			m[i] = uint8(t.rnd.IntN(65))
		}
		t.compare("masked", w, h, w, func(k *kernels[T], dst []T) { k.masked(dst, testStride, p, q, w, h, m, t.depth) })
		other := make([]T, w*h+32)
		t.fill(other)
		if w <= 32 && h <= 32 {
			t.compare("blend", w, h, w, func(k *kernels[T], dst []T) { k.blend(dst, testStride, other, w, h, m) })
		}
		if w >= 8 && h >= 8 {
			a, b := slices.Clone(m), slices.Clone(m)
			t.scalar.differenceMask(a, p, q, t.depth)
			t.vector.differenceMask(b, p, q, t.depth)
			sameBlock(t.T, "differenceMask", b, a, w, w, h, w)
			sx := t.rnd.IntN(2)
			sy, sign := t.rnd.IntN(1+sx), t.rnd.IntN(2)
			t.scalar.shrinkMask(a, w, h, sx, sy, sign)
			t.vector.shrinkMask(b, w, h, sx, sy, sign)
			sameBlock(t.T, "shrinkMask", b[:w*h>>(sx+sy)], a[:w*h>>(sx+sy)], w>>sx, w>>sx, h>>sy, w>>sx)
		}
	}
	other := make([]T, 64*128)
	for range t.rounds(200) {
		t.fill(other)
		w, h := 2<<t.rnd.IntN(6), 2<<t.rnd.IntN(6)
		if w <= 32 {
			t.compare("blendRight", w, h, w, func(k *kernels[T], dst []T) { k.blendRight(dst, testStride, other, w, h) })
		}
		if h <= 32 {
			t.compare("blendDown", w, h, w, func(k *kernels[T], dst []T) { k.blendDown(dst, testStride, other, w, h) })
		}
	}
	for range t.rounds(800) {
		t.fill(t.src)
		var m [4]int16
		for i := range m {
			m[i] = int16(t.rnd.IntN(2*3500)-3500) &^ 63
		}
		// A warp is only valid if its steps stay small together.
		if 4*abs32(int32(m[0]))+7*abs32(int32(m[1])) >= 1<<16 || 4*abs32(int32(m[2]))+4*abs32(int32(m[3])) >= 1<<16 {
			continue
		}
		start := func(a, b int16, n int) int { return (t.rnd.IntN(1<<16) - 4*int(a) - n*int(b)) &^ 63 }
		fx, fy := start(m[0], m[1], 7), start(m[2], m[3], 4)
		o := 3*testStride + 3
		t.compare("warp", 8, 8, 8, func(k *kernels[T], dst []T) { k.warpBlock(dst, testStride, t.src, o, testStride, &m, fx, fy, t.depth) })
		var a, b [64]int16
		t.scalar.warpPair(&a, t.src, o, testStride, &m, fx, fy, t.depth)
		t.vector.warpPair(&b, t.src, o, testStride, &m, fx, fy, t.depth)
		sameBlock(t.T, "warpPair", b[:], a[:], 8, 8, 8, 8)
	}
}

func TestMotion(t *testing.T) { forDepths(t, testMotion[uint8], testMotion[uint16]) }

func testPrediction[T sample](t *tester[T]) {
	var e edgeBuf
	line := make([]T, len(e))
	index := make([]uint8, 64*64)
	ac := make([]int16, 32*32)
	for range t.rounds(1000) {
		t.fill(line)
		for i, v := range line {
			e[i] = uint16(v)
		}
		w, h := t.size(4, 64)
		t.compare("smooth", w, h, w+16, func(k *kernels[T], dst []T) { k.smooth(dst, testStride, &e, w, h) })
		t.compare("smoothV", w, h, w+16, func(k *kernels[T], dst []T) { k.smoothV(dst, testStride, &e, w, h) })
		t.compare("smoothH", w, h, w+16, func(k *kernels[T], dst []T) { k.smoothH(dst, testStride, &e, w, h) })
		t.compare("paeth", w, h, w+16, func(k *kernels[T], dst []T) { k.paeth(dst, testStride, &e, w, h) })
		up := b2i(w+h <= 16 && t.rnd.IntN(2) > 0)
		last := 40 + t.rnd.IntN(60)
		border := e
		fill(border[80+last:], border[80+last])
		pos, step := t.rnd.IntN(128), t.rnd.IntN(2047)-1023
		t.compare("slant", w, h, w+16, func(k *kernels[T], dst []T) {
			k.slant(dst, testStride, w, h, border[:], 80, last, pos, step, up)
		})
		t.fill(t.src)
		t.compare("transpose", w, h, w+16, func(k *kernels[T], dst []T) { k.transpose(dst, testStride, t.src, 64, w, h) })
		t.compare("choose", w, h, w, func(k *kernels[T], dst []T) { k.choose(dst, testStride, t.src, 64, w, h, pos, -abs(step), up) })
		for i := range index {
			index[i] = uint8(t.rnd.IntN(8))
		}
		t.compare("palette", w, h, w+16, func(k *kernels[T], dst []T) { k.palette(dst, testStride, index, w, h, (*[8]T)(line)) })
		if w > 32 || h > 32 {
			continue
		}
		set := t.rnd.IntN(5)
		t.compare("recursive", w, h, w, func(k *kernels[T], dst []T) { k.recursive(dst, testStride, &e, w, h, set, t.limit) })
		for i := range ac {
			ac[i] = int16(t.rnd.Int32N(16*t.limit+1) - 8*t.limit)
		}
		alpha := int32(t.rnd.IntN(33) - 16)
		t.compare("addAC", w, h, w+16, func(k *kernels[T], dst []T) { k.addAC(dst, testStride, ac, w, h, alpha, t.limit) })
	}
}

func TestPrediction(t *testing.T) { forDepths(t, testPrediction[uint8], testPrediction[uint16]) }

func testTransforms[T sample](t *tester[T]) {
	s := new(txScratch)
	for range t.rounds(1000) {
		tx := t.rnd.IntN(int(nRectTxSizes))
		d := &txDims[tx]
		w, h := int(d.w)*4, int(d.h)*4
		typ := t.rnd.IntN(16)
		if big := max(w, h); big > 32 {
			typ = dctDct
		} else if big > 16 {
			typ = []int{dctDct, idtx}[t.rnd.IntN(2)]
		}
		var coefs []coef
		n := 1 + t.rnd.IntN(12)
		for i := range min(w, 32) * min(h, 32) {
			if t.rnd.IntN(1+i/n) == 0 {
				bits := t.rnd.IntN(t.depth + 7)
				coefs = append(coefs, packCoef(i, t.rnd.Int32N(2<<bits)-1<<bits))
			}
		}
		t.compare(fmt.Sprintf("transform %d of type %d", tx, typ), w, h, w, func(k *kernels[T], dst []T) {
			addTransform(k, dst, testStride, coefs, tx, typ, t.depth, s)
		})
		v := t.rnd.Int32N(2*t.limit) - t.limit
		t.compare("addFlat", w, h, w, func(k *kernels[T], dst []T) { k.addFlat(dst, testStride, w, h, v, t.limit) })
	}
}

func TestTransforms(t *testing.T) { forDepths(t, testTransforms[uint8], testTransforms[uint16]) }

func testFilters[T sample](t *tester[T]) {
	for range t.rounds(4000) {
		// Smooth samples with some noise, so that all filters are in use.
		a := make([]T, testStride*48)
		noise, step := 1+t.rnd.IntN(8)<<(t.depth-8), t.rnd.IntN(3)<<(t.depth-8)
		base := t.rnd.IntN(int(t.limit) + 1)
		for i := range a {
			a[i] = T(min(max(base+(i%testStride+i/testStride)/8*step+t.rnd.IntN(noise), 0), int(t.limit)))
		}
		b := slices.Clone(a)
		l := limitsOf(1+t.rnd.IntN(63), t.rnd.IntN(8), t.depth)
		size, n := []int{4, 6, 8, 14}[t.rnd.IntN(4)], 4+4*t.rnd.IntN(8)
		o := 8*testStride + 16
		if t.rnd.IntN(2) == 0 {
			t.scalar.cols(a, o, testStride, n, size, &l)
			t.vector.cols(b, o, testStride, n, size, &l)
		} else {
			t.scalar.rows(a, o, testStride, n, size, &l)
			t.vector.rows(b, o, testStride, n, size, &l)
		}
		if !slices.Equal(a, b) {
			t.Fatalf("filter of %d taps on %d lines", size, n)
		}
	}
	for range t.rounds(4000) {
		var a, b cdefBlock
		t.fill(t.src[:testStride*13])
		if t.rnd.IntN(2) > 0 {
			for i := range t.src[:testStride*13] {
				t.src[i] = t.src[i]>>5 + T(t.limit>>1) + T(i/9&3)
			}
		}
		w, h := 4+4*t.rnd.IntN(2), 4+4*t.rnd.IntN(2)
		t.scalar.around(&a, t.src, 0, testStride, h)
		t.vector.around(&b, t.src, 0, testStride, h)
		for y := range h + 4 {
			if !slices.Equal(a[y*cdefStride:][:12], b[y*cdefStride:][:12]) {
				t.Fatal("around")
			}
		}
		sh := t.depth - 8
		c := cdefParams{pri: int32(t.rnd.IntN(16) << sh), sec: int32([]int{0, 1, 2, 4}[t.rnd.IntN(4)] << sh), dir: t.rnd.IntN(8), open: true}
		damping := 2 + sh + t.rnd.IntN(5)
		c.priShift = uint8(max(0, damping-log2(uint32(max(c.pri, 1)))))
		c.secShift = uint8(max(0, damping-log2(uint32(max(c.sec, 1)))))
		c.priTap = [][2]int32{{4, 2}, {3, 3}}[t.rnd.IntN(2)]
		if c.pri|c.sec == 0 {
			continue
		}
		if t.rnd.IntN(3) == 0 {
			// Parts of what is around the block do not exist.
			c.open = false
			edges := t.rnd.IntN(16)
			for i := range a {
				x, y := i%cdefStride, i/cdefStride
				if edges&1 != 0 && x < 2 || edges&2 != 0 && x >= w+2 || edges&4 != 0 && y < 2 || edges&8 != 0 && y >= h+2 {
					a[i] = cdefLarge
				}
			}
		}
		t.compare(fmt.Sprintf("cdef with %+v", c), w, h, w, func(k *kernels[T], dst []T) { k.cdef(dst, testStride, &a, w, h, &c) })
		d, v := t.scalar.direction(t.src, testStride, uint(sh))
		d2, v2 := t.vector.direction(t.src, testStride, uint(sh))
		if d != d2 || v != v2 {
			t.Fatalf("direction %d with %d, want %d with %d", d2, v2, d, v)
		}
	}
}

func TestFilters(t *testing.T) { forDepths(t, testFilters[uint8], testFilters[uint16]) }

func testRestoration[T sample](t *tester[T]) {
	var ra, rb builder[T]
	for _, r := range [2]*builder[T]{&ra, &rb} {
		r.depth, r.maxv = t.depth, t.limit
	}
	ra.k, rb.k = t.scalar, t.vector
	s := new(lrScratch)
	src := make([]T, (lrStride+16)*70)
	for i := range t.rounds(60) {
		t.fill(src)
		if i&1 != 0 {
			for i := range src {
				src[i] = src[i]>>4 + T(t.limit>>1)
			}
		}
		w, h := 8+t.rnd.IntN(testStride-8-slack), 1+t.rnd.IntN(64)
		var u lrParams
		for k := range 3 {
			u.h[k] = int8([]int{-5, -23, -17}[k] + t.rnd.IntN([]int{16, 32, 64}[k]))
			u.v[k] = int8([]int{-5, -23, -17}[k] + t.rnd.IntN([]int{16, 32, 64}[k]))
		}
		dst := func(r *builder[T], out []T) {
			if i%3 == 0 {
				r.wiener(out, testStride, src, lrStride+16, w, h, &u, s)
			} else {
				r.selfGuided(out, testStride, src, lrStride+16, w, h, &u, s)
			}
		}
		u.set = uint8(t.rnd.IntN(16))
		u.w = [2]int8{int8(t.rnd.IntN(128) - 96), int8(t.rnd.IntN(128) - 32)}
		t.fill(t.dst)
		a, b := slices.Clone(t.dst), slices.Clone(t.dst)
		dst(&ra, a)
		dst(&rb, b)
		sameBlock(t.T, fmt.Sprintf("restoration %+v", u), b, a, testStride, w, h, w)
	}
}

func TestRestoration(t *testing.T) { forDepths(t, testRestoration[uint8], testRestoration[uint16]) }

// rounds makes short tests of long ones.
func (t *tester[T]) rounds(n int) int {
	if testing.Short() {
		return n / 10
	}
	return n
}
