package h265

import (
	"math/rand/v2"
	"testing"
)

// TestCoder reads back what the arithmetic coder writes.
func TestCoder(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for range 300 {
		type op struct {
			kind, ctx, n int
			v            uint32
		}
		var ops []op
		var c coder
		var r recorder
		r.ctx.init(1, 30)
		c.ctx = r.ctx
		var d arith
		d.ctx = r.ctx
		skew := rng.IntN(20) + 1
		for range rng.IntN(3000) {
			o := op{kind: rng.IntN(8), ctx: rng.IntN(numContexts), n: 1 + rng.IntN(32)}
			switch o.kind {
			case 0:
				o.v = rng.Uint32() >> (32 - o.n)
				if rng.IntN(3) == 0 {
					o.v = 1<<o.n - 1
				}
				r.raw(o.v, o.n)
			case 1:
				r.terminate(false)
			default:
				o.v = b2u(rng.IntN(skew) == 0)
				r.bin(o.ctx, o.v)
			}
			ops = append(ops, o)
		}
		r.terminate(true)
		c.start()
		c.play(r.bins, nil)
		if c.ctx != r.ctx {
			t.Fatal("contexts differ")
		}
		d.start(c.out, 0)
		for i, o := range ops {
			switch o.kind {
			case 0:
				if v := d.bypassBits(o.n); v != o.v {
					t.Fatalf("op %d: got %x, want %x", i, v, o.v)
				}
			case 1:
				if d.terminate() {
					t.Fatalf("op %d: early end", i)
				}
			default:
				if v := d.bin(o.ctx); v != o.v {
					t.Fatalf("op %d: got %d, want %d", i, v, o.v)
				}
			}
		}
		if !d.terminate() {
			t.Fatal("no end")
		}
		if c.out[len(c.out)-1] == 0 {
			t.Fatal("the last byte is zero")
		}
	}
}
