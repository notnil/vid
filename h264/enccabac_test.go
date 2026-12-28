package h264

import (
	"math/rand/v2"
	"testing"
)

func TestBinEncoder(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for range 2000 {
		type op struct{ kind, ctx, bit int }
		var e binEncoder
		var d cabac
		d.contexts(r.IntN(4), 20+r.IntN(20))
		e.state = d.state
		e.start(nil)
		ops := make([]op, r.IntN(400))
		skew := r.IntN(10)
		for i := range ops {
			o := op{r.IntN(8), r.IntN(460), 0}
			if r.IntN(10) > skew {
				o.bit = 1
			}
			ops[i] = o
			switch {
			case o.kind == 0:
				e.bypass(o.bit)
			case o.kind == 1:
				e.end(false)
			default:
				e.bit(o.ctx, o.bit)
			}
		}
		e.end(true)
		if len(e.out) == 0 || e.out[len(e.out)-1] == 0 {
			t.Fatal("no stop bit at the end")
		}
		d.init(e.out)
		for i, o := range ops {
			var b int
			switch {
			case o.kind == 0:
				b = d.bypass()
			case o.kind == 1:
				if d.end() {
					t.Fatalf("end at %d", i)
				}
				continue
			default:
				b = d.bit(o.ctx)
			}
			if b != o.bit {
				t.Fatalf("symbol %d of %d differs", i, len(ops))
			}
		}
		if !d.end() {
			t.Fatal("no end")
		}
	}
}

func TestBinEncoderResidual(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	for range 3000 {
		cat := []int{0, 1, 2, 3, 4, 5}[r.IntN(6)]
		n := []int{16, 15, 16, 4, 15, 64}[cat]
		level := make([]int16, n)
		amount := 1 << r.IntN(12)
		for i := range level {
			if r.IntN(3) == 0 {
				level[i] = int16(r.IntN(2*amount+1) - amount)
			}
		}
		level[r.IntN(n)] = 1
		var e binEncoder
		var d cabac
		d.contexts(1, 26)
		e.state = d.state
		e.start(nil)
		e.residual(level, cat)
		e.end(true)
		d.init(e.out)
		scan := make([]uint8, n)
		for i := range scan {
			scan[i] = uint8(i)
		}
		var out [64]int32
		d.residual(out[:], scan, nil, 0, 0, cat)
		for i := range level {
			if out[i] != int32(level[i]) {
				t.Fatalf("category %d: got %v, want %v", cat, out[:n], level)
			}
		}
		if !d.end() {
			t.Fatal("no end")
		}
	}
}
