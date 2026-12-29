package arith

import (
	"math/rand/v2"
	"testing"
)

// TestFill reads back what a Writer wrote, with calls of Fill at any time.
func TestFill(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for range 200 {
		var w Writer
		w.Reset()
		bits, probs := make([]bool, 3000), make([]uint8, 3000)
		for i := range bits {
			probs[i] = uint8(1 + r.IntN(255))
			bits[i] = w.Bit(r.IntN(256) >= int(probs[i]), probs[i])
		}
		var b Reader
		b.Init(w.Finish())
		for i := range bits {
			if r.IntN(4) == 0 {
				b.Fill()
			}
			if b.Bit(probs[i]) != bits[i] {
				t.Fatalf("bit %d is wrong", i)
			}
		}
	}
}
