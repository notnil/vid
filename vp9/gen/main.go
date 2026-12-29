// Command gen writes the inverse transforms of VP9 as straight-line code:
// for one line of 16-bit values, for one line of wider ones, and for sixteen
// lines at once with vectors. Variants for few coefficients leave out what is
// known to be zero.
package main

import (
	"bytes"
	"fmt"
	"go/format"
	"math"
	"os"
	"sort"
)

// value is the name of a variable, or empty for zero.
type value string

type target int

const (
	narrow target = iota
	deep
	vector
)

type generator struct {
	bytes.Buffer
	target target
	n      int
	pairs  map[[2]int]string // constants for vectors
}

func (g *generator) name() value {
	g.n++
	return value(fmt.Sprintf("v%d", g.n))
}

func (g *generator) line(f string, args ...any) { fmt.Fprintf(&g.Buffer, f+"\n", args...) }

func (g *generator) add(a, b value) value {
	switch {
	case a == "":
		return b
	case b == "":
		return a
	}
	v := g.name()
	switch g.target {
	case vector:
		g.line("%s := %s.AddSaturated(%s)", v, a, b)
	case narrow:
		g.line("%s := clip16(%s + %s)", v, a, b)
	default:
		g.line("%s := %s + %s", v, a, b)
	}
	return v
}

func (g *generator) sub(a, b value) value {
	if b == "" {
		return a
	}
	v := g.name()
	switch g.target {
	case vector:
		if a == "" {
			a = "zero"
		}
		g.line("%s := %s.SubSaturated(%s)", v, a, b)
	case narrow:
		g.line("%s := clip16(%s - %s)", v, a, b)
	default:
		g.line("%s := %s - %s", v, a, b)
	}
	return v
}

func (g *generator) constant(a, b int) string {
	k := [2]int{a, b}
	if g.pairs[k] == "" {
		g.pairs[k] = fmt.Sprintf("pair%s_%s", number(a), number(b))
	}
	return "load(&" + g.pairs[k] + ")"
}

func number(v int) string {
	if v < 0 {
		return fmt.Sprintf("M%d", -v)
	}
	return fmt.Sprint(v)
}

// pair returns a*w+b*x and a*y+b*z, rounded.
func (g *generator) pair(a, b value, w, x, y, z int) (value, value) {
	if a == "" && b == "" {
		return "", ""
	}
	if a == "" {
		a, b, w, x, y, z = b, a, x, w, z, y
	}
	if g.target == vector {
		g.n++
		c := b
		if c == "" {
			c, x, z = a, 0, 0
		}
		lo, hi := fmt.Sprintf("lo%d", g.n), fmt.Sprintf("hi%d", g.n)
		g.line("%s, %s := %s.InterleaveLoGrouped(%s), %s.InterleaveHiGrouped(%s)", lo, hi, a, c, a, c)
		out := func(w, x int) value {
			v := g.name()
			k := g.constant(w, x)
			g.line("%s := %s.DotProductPairs(%s).Add(half).ShiftAllRight(14).SaturateToInt16ConcatGrouped(%s.DotProductPairs(%s).Add(half).ShiftAllRight(14))",
				v, lo, k, hi, k)
			return v
		}
		return out(w, x), out(y, z)
	}
	out := func(w, x int) value {
		v := g.name()
		if b == "" {
			g.line("%s := round%s(%s*%d)", v, g.suffix(), a, w)
		} else {
			g.line("%s := round%s(%s*%d + %s*%d)", v, g.suffix(), a, w, b, x)
		}
		return v
	}
	return out(w, x), out(y, z)
}

func (g *generator) suffix() string { return [3]string{"16", "Deep", ""}[g.target] }

// cross returns the sum and the difference of a*w+b*x and c*y+d*z, rounded.
func (g *generator) cross(a, b, c, d value, w, x, y, z int) (value, value) {
	sum, diff := g.name(), g.name()
	if g.target == vector {
		g.n++
		n := g.n
		g.line("p%d, q%d := %s.InterleaveLoGrouped(%s).DotProductPairs(%s), %s.InterleaveHiGrouped(%s).DotProductPairs(%s)",
			n, n, a, b, g.constant(w, x), a, b, g.constant(w, x))
		g.line("r%d, s%d := %s.InterleaveLoGrouped(%s).DotProductPairs(%s), %s.InterleaveHiGrouped(%s).DotProductPairs(%s)",
			n, n, c, d, g.constant(y, z), c, d, g.constant(y, z))
		g.line("p%d, q%d = p%d.Add(half), q%d.Add(half)", n, n, n, n)
		g.line("%s := p%d.Add(r%d).ShiftAllRight(14).SaturateToInt16ConcatGrouped(q%d.Add(s%d).ShiftAllRight(14))", sum, n, n, n, n)
		g.line("%s := p%d.Sub(r%d).ShiftAllRight(14).SaturateToInt16ConcatGrouped(q%d.Sub(s%d).ShiftAllRight(14))", diff, n, n, n, n)
	} else {
		g.n++
		g.line("p%d, q%d := %s*%d+%s*%d, %s*%d+%s*%d", g.n, g.n, a, w, b, x, c, y, d, z)
		g.line("%s, %s := round%s(p%d+q%d), round%s(p%d-q%d)", sum, diff, g.suffix(), g.n, g.n, g.suffix(), g.n, g.n)
	}
	g.line("_ = %s", diff)
	return sum, diff
}

// c returns the cosine of i/64 of a half turn, times 1<<14.
func c(i int) int { return int(math.Round(math.Cos(float64(i)*math.Pi/64) * (1 << 14))) }

// butterfly returns the sums and differences of even and odd parts.
func (g *generator) butterfly(e, o []value) []value {
	n := len(e)
	out := make([]value, 2*n)
	for i := range n {
		out[i] = g.add(e[i], o[n-1-i])
		out[2*n-1-i] = g.sub(e[i], o[n-1-i])
	}
	return out
}

func (g *generator) half(a, b value) (value, value) { // (b-a)/√2 and (a+b)/√2
	return g.pair(a, b, -c(16), c(16), c(16), c(16))
}

// spread is (a+b, a-b, d-c, c+d).
func (g *generator) spread(v []value) {
	v[0], v[1], v[2], v[3] = g.add(v[0], v[1]), g.sub(v[0], v[1]), g.sub(v[3], v[2]), g.add(v[2], v[3])
}

func (g *generator) cosine(in []value) []value {
	pick := func(from, step int) (out []value) {
		for i := from; i < len(in); i += step {
			out = append(out, in[i])
		}
		return out
	}
	turn := func(a, b value, x, y int) (value, value) { return g.pair(a, b, c(x), -c(y), c(y), c(x)) }
	switch len(in) {
	case 4:
		a, b := g.pair(in[0], in[2], c(16), c(16), c(16), -c(16))
		d, e := turn(in[1], in[3], 24, 8)
		return g.butterfly([]value{a, b}, []value{d, e})
	case 8:
		o := make([]value, 4)
		o[0], o[3] = turn(in[1], in[7], 28, 4)
		o[1], o[2] = turn(in[5], in[3], 12, 20)
		g.spread(o)
		o[1], o[2] = g.half(o[1], o[2])
		return g.butterfly(g.cosine(pick(0, 2)), o)
	case 16:
		o := make([]value, 8)
		o[0], o[7] = turn(in[1], in[15], 30, 2)
		o[1], o[6] = turn(in[9], in[7], 14, 18)
		o[2], o[5] = turn(in[5], in[11], 22, 10)
		o[3], o[4] = turn(in[13], in[3], 6, 26)
		g.spread(o[:4])
		g.spread(o[4:])
		o[1], o[6] = g.pair(o[1], o[6], -c(8), c(24), c(24), c(8))
		o[2], o[5] = g.pair(o[2], o[5], -c(24), -c(8), -c(8), c(24))
		g.quarter(o)
		o[2], o[5] = g.half(o[2], o[5])
		o[3], o[4] = g.half(o[3], o[4])
		return g.butterfly(g.cosine(pick(0, 2)), o)
	}
	o := make([]value, 16)
	for i, p := range [8][4]int{{1, 31, 31, 1}, {17, 15, 15, 17}, {9, 23, 23, 9}, {25, 7, 7, 25}, {5, 27, 27, 5}, {21, 11, 11, 21}, {13, 19, 19, 13}, {29, 3, 3, 29}} {
		o[i], o[15-i] = turn(in[p[0]], in[p[1]], p[2], p[3])
	}
	for i := 0; i < 16; i += 4 {
		g.spread(o[i : i+4])
	}
	o[1], o[14] = g.pair(o[1], o[14], -c(4), c(28), c(28), c(4))
	o[2], o[13] = g.pair(o[2], o[13], -c(28), -c(4), -c(4), c(28))
	o[5], o[10] = g.pair(o[5], o[10], -c(20), c(12), c(12), c(20))
	o[6], o[9] = g.pair(o[6], o[9], -c(12), -c(20), -c(20), c(12))
	g.quarter(o[:8])
	g.quarter(o[8:])
	for _, i := range [2]int{2, 3} {
		o[i], o[15-i] = g.pair(o[i], o[15-i], -c(8), c(24), c(24), c(8))
	}
	for _, i := range [2]int{4, 5} {
		o[i], o[15-i] = g.pair(o[i], o[15-i], -c(24), -c(8), -c(8), c(24))
	}
	for i := range 4 {
		o[i], o[7-i] = g.add(o[i], o[7-i]), g.sub(o[i], o[7-i])
		o[8+i], o[15-i] = g.sub(o[15-i], o[8+i]), g.add(o[8+i], o[15-i])
	}
	for i := 4; i < 8; i++ {
		o[i], o[15-i] = g.half(o[i], o[15-i])
	}
	return g.butterfly(g.cosine(pick(0, 2)), o)
}

// quarter is the step that combines the halves of eight values.
func (g *generator) quarter(o []value) {
	o[0], o[1], o[2], o[3] = g.add(o[0], o[3]), g.add(o[1], o[2]), g.sub(o[1], o[2]), g.sub(o[0], o[3])
	o[4], o[5], o[6], o[7] = g.sub(o[7], o[4]), g.sub(o[6], o[5]), g.add(o[5], o[6]), g.add(o[4], o[7])
}

func (g *generator) sine(in []value) []value {
	neg := func(v value) value { return g.sub("", v) }
	switch len(in) {
	case 4:
		const s1, s2, s3, s4 = 5283, 9929, 13377, 15212
		a, _ := g.cross(in[0], in[1], in[2], in[3], s1, s3, s4, s2)
		b, _ := g.cross(in[0], in[1], in[2], in[3], s2, s3, -s1, -s4)
		d, _ := g.cross(in[0], in[1], in[2], in[3], s3, 0, -s3, s3)
		e, _ := g.cross(in[0], in[1], in[2], in[3], s4, -s3, s2, -s1)
		return []value{a, b, d, e}
	case 8:
		x := []value{in[7], in[0], in[5], in[2], in[3], in[4], in[1], in[6]}
		var y [8]value
		y[0], y[4] = g.cross(x[0], x[1], x[4], x[5], c(2), c(30), c(18), c(14))
		y[1], y[5] = g.cross(x[0], x[1], x[4], x[5], c(30), -c(2), c(14), -c(18))
		y[2], y[6] = g.cross(x[2], x[3], x[6], x[7], c(10), c(22), c(26), c(6))
		y[3], y[7] = g.cross(x[2], x[3], x[6], x[7], c(22), -c(10), c(6), -c(26))
		z := g.last(y[:])
		return []value{z[0], neg(z[4]), z[6], neg(z[2]), z[3], neg(z[7]), z[5], neg(z[1])}
	}
	x := make([]value, 16)
	for i := range 8 {
		x[2*i], x[2*i+1] = in[15-2*i], in[2*i]
	}
	y := make([]value, 16)
	for i := range 4 {
		p, q := 1+4*i, 17+4*i
		a, b, d, e := x[2*i], x[2*i+1], x[8+2*i], x[9+2*i]
		y[2*i], y[8+2*i] = g.cross(a, b, d, e, c(p), c(32-p), c(q), c(32-q))
		y[2*i+1], y[9+2*i] = g.cross(a, b, d, e, c(32-p), -c(p), c(32-q), -c(q))
	}
	for i := range 4 {
		x[i], x[4+i] = g.add(y[i], y[4+i]), g.sub(y[i], y[4+i])
	}
	x[8], x[12] = g.cross(y[8], y[9], y[12], y[13], c(4), c(28), -c(28), c(4))
	x[9], x[13] = g.cross(y[8], y[9], y[12], y[13], c(28), -c(4), c(4), c(28))
	x[10], x[14] = g.cross(y[10], y[11], y[14], y[15], c(20), c(12), -c(12), c(20))
	x[11], x[15] = g.cross(y[10], y[11], y[14], y[15], c(12), -c(20), c(20), c(12))
	for i := 0; i < 16; i += 8 {
		v := x[i : i+8]
		var w [8]value
		w[0], w[1], w[2], w[3] = g.add(v[0], v[2]), g.add(v[1], v[3]), g.sub(v[0], v[2]), g.sub(v[1], v[3])
		w[4], w[6] = g.cross(v[4], v[5], v[6], v[7], c(8), c(24), -c(24), c(8))
		w[5], w[7] = g.cross(v[4], v[5], v[6], v[7], c(24), -c(8), c(8), c(24))
		copy(v, w[:])
	}
	k := c(16)
	x[2], x[3] = g.pair(x[2], x[3], -k, -k, k, -k)
	x[6], x[7] = g.pair(x[6], x[7], k, k, -k, k)
	x[10], x[11] = g.pair(x[10], x[11], k, k, -k, k)
	x[14], x[15] = g.pair(x[14], x[15], -k, -k, k, -k)
	return []value{x[0], neg(x[8]), x[12], neg(x[4]), x[6], x[14], x[10], x[2], x[3], x[11], x[15], x[7], x[5], neg(x[13]), x[9], neg(x[1])}
}

// last is the end of the sine transform of eight values.
func (g *generator) last(v []value) (w [8]value) {
	k := c(16)
	w[0], w[1], w[2], w[3] = g.add(v[0], v[2]), g.add(v[1], v[3]), g.sub(v[0], v[2]), g.sub(v[1], v[3])
	w[4], w[6] = g.cross(v[4], v[5], v[6], v[7], c(8), c(24), -c(24), c(8))
	w[5], w[7] = g.cross(v[4], v[5], v[6], v[7], c(24), -c(8), c(8), c(24))
	w[2], w[3] = g.pair(w[2], w[3], k, k, k, -k)
	w[6], w[7] = g.pair(w[6], w[7], k, k, k, -k)
	return w
}

func (g *generator) function(kind string, n, used int) {
	g.n = 0
	name := fmt.Sprintf("%s%d%s", kind, n, [3]string{"", "Deep", "Vector"}[g.target])
	if used < n {
		name = fmt.Sprintf("%s%dof%d%s", kind, used, n, [3]string{"", "Deep", "Vector"}[g.target])
	}
	word := [3]string{"int16", "int32", "int16"}[g.target]
	g.line("func %s(out, in *[1024]%s, o int) {", name, word)
	if g.target == vector {
		g.line("half := archsimd.BroadcastInt32x8(1 << 13)")
		if kind == "sine" && n > 4 {
			g.line("var zero i16")
		}
	}
	in := make([]value, n)
	for i := range used {
		in[i] = value(fmt.Sprintf("x%d", i))
		switch g.target {
		case vector:
			g.line("x%d := load((*[16]int16)(in[%d+o:]))", i, 32*i)
		case narrow:
			g.line("x%d := int32(in[(%d+o)&1023])", i, 32*i)
		default:
			g.line("x%d := int64(in[(%d+o)&1023])", i, 32*i)
		}
	}
	var out []value
	if kind == "sine" {
		out = g.sine(in)
	} else {
		out = g.cosine(in)
	}
	for i, v := range out {
		if g.target == vector {
			g.line("%s.StoreArray((*[16]int16)(out[%d+o:]))", v, 32*i)
		} else {
			g.line("out[(%d+o)&1023] = %s(%s)", 32*i, word, v)
		}
	}
	g.line("}\n")
}

func main() {
	write := func(file, head string, targets ...target) {
		g := &generator{pairs: map[[2]int]string{}}
		g.WriteString(head)
		for _, t := range targets {
			g.target = t
			for _, n := range []int{4, 8, 16} {
				g.function("sine", n, n)
			}
			for _, n := range []int{4, 8, 16, 32} {
				for used := n; used >= 4 && used >= n/4; used /= 2 {
					g.function("cosine", n, used)
				}
			}
		}
		keys := make([][2]int, 0, len(g.pairs))
		for k := range g.pairs {
			keys = append(keys, k)
		}
		sort.Slice(keys, func(i, j int) bool {
			return keys[i][0] < keys[j][0] || keys[i][0] == keys[j][0] && keys[i][1] < keys[j][1]
		})
		if len(keys) > 0 {
			g.line("var (")
			for _, k := range keys {
				g.line("%s = twice(%d, %d)", g.pairs[k], k[0], k[1])
			}
			g.line(")")
		}
		src, err := format.Source(g.Bytes())
		if err != nil {
			src = g.Bytes()
			fmt.Fprintln(os.Stderr, err)
		}
		if err := os.WriteFile(file, src, 0o644); err != nil {
			panic(err)
		}
	}
	const note = "// Code generated by gen. DO NOT EDIT.\n\n"
	write("lanes.go", note+"package vp9\n\n", narrow, deep)
	write("lanes_amd64.go", note+"//go:build goexperiment.simd && amd64 && !nosimd\n\npackage vp9\n\nimport \"simd/archsimd\"\n\n", vector)
}
