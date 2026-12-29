//go:build ignore

// This program writes the inverse transforms of AV1. The butterfly networks
// come from section 7.13.2 of the specification; the same description yields
// a scalar version and one for vectors.
package main

import (
	"bytes"
	"fmt"
	"go/format"
	"math"
	"os"
)

// emitter prints single assignment code.
type emitter interface {
	load(i int) string
	store(i int, v string, neg bool)
	// rotate returns x*c-y*s and x*s+y*c in 12 bit fixed point.
	rotate(x, y string, c, s int) (string, string)
	// scale returns x*c in 12 bit fixed point.
	scale(x string, c int) string
	// sum returns x+y and x-y, clamped.
	sum(x, y string) (string, string)
	begin(name string, n int)
	end()
}

func brev(n, x int) int {
	r := 0
	for range n {
		r = r<<1 | x&1
		x >>= 1
	}
	return r
}

func cos128(a int) int { return int(math.Round(4096 * math.Cos(float64(a)*math.Pi/128))) }
func sin128(a int) int { return cos128(a - 64) }

// dct emits the inverse DCT of size 1<<n of which only the first in inputs
// are not zero.
func dct(e emitter, name string, n, in int) {
	size := 1 << n
	e.begin(name, size)
	t := make([]string, size)
	for i := range t {
		if j := brev(n, i); j < in {
			t[i] = e.load(j)
		}
	}
	// An empty string is a zero.
	b := func(a, b, angle, flip int) {
		x, y := t[a], t[b]
		c, s := cos128(angle), sin128(angle)
		switch {
		case x == "" && y == "":
		case y == "":
			t[a], t[b] = e.scale(x, c), e.scale(x, s)
		case x == "":
			t[a], t[b] = e.scale(y, -s), e.scale(y, c)
		default:
			t[a], t[b] = e.rotate(x, y, c, s)
		}
		if flip != 0 {
			t[a], t[b] = t[b], t[a]
		}
	}
	h := func(a, b, flip int) {
		if flip != 0 {
			a, b = b, a
		}
		x, y := t[a], t[b]
		if y == "" {
			t[b] = x
			return
		}
		if x == "" {
			panic("zero minus a value")
		}
		t[a], t[b] = e.sum(x, y)
	}
	if n == 6 {
		for i := range 16 {
			b(32+i, 63-i, 63-4*brev(4, i), 0)
		}
	}
	if n >= 5 {
		for i := range 8 {
			b(16+i, 31-i, 6+brev(3, 7-i)<<3, 0)
		}
	}
	if n == 6 {
		for i := range 16 {
			h(32+i*2, 33+i*2, i&1)
		}
	}
	if n >= 4 {
		for i := range 4 {
			b(8+i, 15-i, 12+brev(2, 3-i)<<4, 0)
		}
	}
	if n >= 5 {
		for i := range 8 {
			h(16+2*i, 17+2*i, i&1)
		}
	}
	if n == 6 {
		for i := range 4 {
			for j := range 2 {
				b(62-i*4-j, 33+i*4+j, 60-16*brev(2, i)+64*j, 1)
			}
		}
	}
	if n >= 3 {
		for i := range 2 {
			b(4+i, 7-i, 56-32*i, 0)
		}
	}
	if n >= 4 {
		for i := range 4 {
			h(8+2*i, 9+2*i, i&1)
		}
	}
	if n >= 5 {
		for i := range 2 {
			for j := range 2 {
				b(30-4*i-j, 17+4*i+j, 24+j<<6+(1-i)<<5, 1)
			}
		}
	}
	if n == 6 {
		for i := range 8 {
			for j := range 2 {
				h(32+i*4+j, 35+i*4-j, i&1)
			}
		}
	}
	for i := range 2 {
		b(2*i, 2*i+1, 32+16*i, 1-i)
	}
	if n >= 3 {
		for i := range 2 {
			h(4+2*i, 5+2*i, i)
		}
	}
	if n >= 4 {
		for i := range 2 {
			b(14-i, 9+i, 48+64*i, 1)
		}
	}
	if n >= 5 {
		for i := range 4 {
			for j := range 2 {
				h(16+4*i+j, 19+4*i-j, i&1)
			}
		}
	}
	if n == 6 {
		for i := range 2 {
			for j := range 4 {
				b(61-i*8-j, 34+i*8+j, 56-i*32+(j>>1)*64, 1)
			}
		}
	}
	for i := range 2 {
		h(i, 3-i, 0)
	}
	if n >= 3 {
		b(6, 5, 32, 1)
	}
	if n >= 4 {
		for i := range 2 {
			for j := range 2 {
				h(8+4*i+j, 11+4*i-j, i)
			}
		}
	}
	if n >= 5 {
		for i := range 4 {
			b(29-i, 18+i, 48+(i>>1)*64, 1)
		}
	}
	if n == 6 {
		for i := range 4 {
			for j := range 4 {
				h(32+8*i+j, 39+8*i-j, i&1)
			}
		}
	}
	if n >= 3 {
		for i := range 4 {
			h(i, 7-i, 0)
		}
	}
	if n >= 4 {
		for i := range 2 {
			b(13-i, 10+i, 32, 1)
		}
	}
	if n >= 5 {
		for i := range 2 {
			for j := range 4 {
				h(16+8*i+j, 23+8*i-j, i)
			}
		}
	}
	if n == 6 {
		for i := range 8 {
			a := 48
			if i >= 4 {
				a = 112
			}
			b(59-i, 36+i, a, 1)
		}
	}
	if n >= 4 {
		for i := range 8 {
			h(i, 15-i, 0)
		}
	}
	if n >= 5 {
		for i := range 4 {
			b(27-i, 20+i, 32, 1)
		}
	}
	if n == 6 {
		for i := range 8 {
			h(32+i, 47-i, 0)
			h(48+i, 63-i, 1)
		}
	}
	if n >= 5 {
		for i := range 16 {
			h(i, 31-i, 0)
		}
	}
	if n == 6 {
		for i := range 8 {
			b(55-i, 40+i, 32, 1)
		}
		for i := range 32 {
			h(i, 63-i, 0)
		}
	}
	for i, v := range t {
		e.store(i, v, false)
	}
	e.end()
}

func adst8(e emitter) {
	e.begin("iadst8", 8)
	var in, t [8]string
	for i := range in {
		in[i] = e.load(i)
	}
	// r returns x*c+y*s and x*s-y*c.
	r := func(x, y string, c, s int) (string, string) {
		q, p := e.rotate(x, y, s, c)
		return p, q
	}
	for i := range 4 {
		a := 60 - 16*i
		t[2*i], t[2*i+1] = r(in[7-2*i], in[2*i], sin128(a), cos128(a))
	}
	for i := range 4 {
		t[i], t[4+i] = e.sum(t[i], t[4+i])
	}
	t[4], t[5] = r(t[4], t[5], 3784, 1567)
	t[7], t[6] = r(t[7], t[6], 1567, 3784)
	for i := range 2 {
		t[i], t[2+i] = e.sum(t[i], t[2+i])
		t[4+i], t[6+i] = e.sum(t[4+i], t[6+i])
	}
	t[2], t[3] = r(t[2], t[3], 2896, 2896)
	t[6], t[7] = r(t[6], t[7], 2896, 2896)
	for i, k := range [8]int{0, 4, 6, 2, 3, 7, 5, 1} {
		e.store(i, t[k], i&1 != 0)
	}
	e.end()
}

func adst16(e emitter) {
	e.begin("iadst16", 16)
	var in, t [16]string
	for i := range in {
		in[i] = e.load(i)
	}
	r := func(a, b, c, s int) {
		q, p := e.rotate(t[a], t[b], s, c)
		t[a], t[b] = p, q
	}
	for i := range 8 {
		t[2*i], t[2*i+1] = in[15-2*i], in[2*i]
	}
	for i := range 8 {
		a := 62 - 8*i
		r(2*i, 2*i+1, sin128(a), cos128(a))
	}
	h := func(a, b int) { t[a], t[b] = e.sum(t[a], t[b]) }
	for i := range 8 {
		h(i, 8+i)
	}
	r(8, 9, 4017, 799)
	r(10, 11, 2276, 3406)
	r(13, 12, 799, 4017)
	r(15, 14, 3406, 2276)
	for i := range 4 {
		h(i, 4+i)
		h(8+i, 12+i)
	}
	for _, o := range [2]int{4, 12} {
		r(o, o+1, 3784, 1567)
		r(o+3, o+2, 1567, 3784)
	}
	for i := range 2 {
		for o := 0; o < 16; o += 4 {
			h(o+i, o+2+i)
		}
	}
	for o := 2; o < 16; o += 4 {
		r(o, o+1, 2896, 2896)
	}
	for i, k := range [16]int{0, 8, 12, 4, 6, 14, 10, 2, 3, 11, 15, 7, 5, 13, 9, 1} {
		e.store(i, t[k], i&1 != 0)
	}
	e.end()
}

type base struct {
	bytes.Buffer
	n int
}

func (b *base) tmp() string { b.n++; return fmt.Sprintf("t%d", b.n) }

// scalar emits code for one of eight lanes.
type scalar struct{ base }

func (s *scalar) begin(name string, n int) {
	s.n = 0
	fmt.Fprintf(s, "func %sScalar(v *[64][8]int32, lane int, lo, hi int32) {\nlane &= 7\n_ = v[%d]\n", name, n-1)
}
func (s *scalar) end() { fmt.Fprintf(s, "}\n\n") }
func (s *scalar) load(i int) string {
	t := s.tmp()
	fmt.Fprintf(s, "%s := v[%d][lane]\n", t, i)
	return t
}
func (s *scalar) store(i int, v string, neg bool) {
	if neg {
		v = "-" + v
	}
	fmt.Fprintf(s, "v[%d][lane] = %s\n", i, v)
}
func (s *scalar) rotate(x, y string, c, n int) (string, string) {
	a, b := s.tmp(), s.tmp()
	fmt.Fprintf(s, "%s := (%s*%d - %s*%d + 2048) >> 12\n", a, x, c, y, n)
	fmt.Fprintf(s, "%s := (%s*%d + %s*%d + 2048) >> 12\n", b, x, n, y, c)
	return a, b
}
func (s *scalar) scale(x string, c int) string {
	a := s.tmp()
	fmt.Fprintf(s, "%s := (%s*%d + 2048) >> 12\n", a, x, c)
	return a
}
func (s *scalar) sum(x, y string) (string, string) {
	a, b := s.tmp(), s.tmp()
	fmt.Fprintf(s, "%s := min(max(%s+%s, lo), hi)\n", a, x, y)
	fmt.Fprintf(s, "%s := min(max(%s-%s, lo), hi)\n", b, x, y)
	return a, b
}

// vector emits code for eight lanes of 32 bits.
type vector struct {
	base
	consts map[int]bool
}

func (s *vector) k(c int) string {
	if c < 0 {
		s.consts[-c] = true
		return fmt.Sprintf("archsimd.LoadInt32x8Array(&km%d)", -c)
	}
	s.consts[c] = true
	return fmt.Sprintf("archsimd.LoadInt32x8Array(&k%d)", c)
}
func (s *vector) begin(name string, n int) {
	s.n = 0
	fmt.Fprintf(s, "func %sVec(v *[64][8]int32, lo, hi archsimd.Int32x8) {\nround := archsimd.LoadInt32x8Array(&k2048)\n", name)
}
func (s *vector) end() { fmt.Fprintf(s, "}\n\n") }
func (s *vector) load(i int) string {
	t := s.tmp()
	fmt.Fprintf(s, "%s := archsimd.LoadInt32x8Array(&v[%d])\n", t, i)
	return t
}
func (s *vector) store(i int, v string, neg bool) {
	if neg {
		v = "archsimd.Int32x8{}.Sub(" + v + ")"
	}
	fmt.Fprintf(s, "%s.StoreArray(&v[%d])\n", v, i)
}
func (s *vector) rotate(x, y string, c, n int) (string, string) {
	a, b := s.tmp(), s.tmp()
	fmt.Fprintf(s, "%s := %s.Mul(%s).Sub(%s.Mul(%s)).Add(round).ShiftAllRight(12)\n", a, x, s.k(c), y, s.k(n))
	fmt.Fprintf(s, "%s := %s.Mul(%s).Add(%s.Mul(%s)).Add(round).ShiftAllRight(12)\n", b, x, s.k(n), y, s.k(c))
	return a, b
}
func (s *vector) scale(x string, c int) string {
	a := s.tmp()
	fmt.Fprintf(s, "%s := %s.Mul(%s).Add(round).ShiftAllRight(12)\n", a, x, s.k(c))
	return a
}
func (s *vector) sum(x, y string) (string, string) {
	a, b := s.tmp(), s.tmp()
	fmt.Fprintf(s, "%s := %s.Add(%s).Max(lo).Min(hi)\n", a, x, y)
	fmt.Fprintf(s, "%s := %s.Sub(%s).Max(lo).Min(hi)\n", b, x, y)
	return a, b
}

func all(e emitter) {
	dct(e, "idct4", 2, 4)
	dct(e, "idct8", 3, 8)
	dct(e, "idct16", 4, 16)
	dct(e, "idct32", 5, 32)
	dct(e, "idct64", 6, 32)
	// Most large transforms carry only low frequencies.
	dct(e, "idct16low", 4, 8)
	dct(e, "idct32low", 5, 8)
	dct(e, "idct64low", 6, 8)
	adst8(e)
	adst16(e)
}

func write(name, head string, body []byte) {
	src, err := format.Source(append([]byte(head), body...))
	if err != nil {
		src = append([]byte(head), body...)
		fmt.Println(err)
	}
	if err := os.WriteFile(name, src, 0o644); err != nil {
		panic(err)
	}
}

func main() {
	s := new(scalar)
	all(s)
	write("transforms.go", "// Code generated by gen/transforms.go. DO NOT EDIT.\n\npackage av1\n\n", s.Bytes())
	v := &vector{consts: map[int]bool{2048: true}}
	all(v)
	var c bytes.Buffer
	c.WriteString("var (\n")
	for k := range 4097 {
		if v.consts[k] {
			fmt.Fprintf(&c, "k%d = [8]int32{%d,%d,%d,%d,%d,%d,%d,%d}\n", k, k, k, k, k, k, k, k, k)
			fmt.Fprintf(&c, "km%d = [8]int32{%d,%d,%d,%d,%d,%d,%d,%d}\n", k, -k, -k, -k, -k, -k, -k, -k, -k)
		}
	}
	c.WriteString(")\n\n")
	write("transforms_simd_amd64.go", "// Code generated by gen/transforms.go. DO NOT EDIT.\n\n//go:build goexperiment.simd && amd64 && !nosimd\n\npackage av1\n\nimport \"simd/archsimd\"\n\n", append(c.Bytes(), v.Bytes()...))
}
