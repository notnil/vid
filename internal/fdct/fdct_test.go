package fdct

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestTransforms(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for lg := 1; lg <= 6; lg++ {
		n := 1 << lg
		var x, y, z Lanes
		for i := range x {
			for l := range x[i] {
				x[i][l] = float32(rng.IntN(511) - 255)
			}
		}
		y = x
		Forward(&y, lg, 8)
		z = x
		forwardScalar(&z, lg, 8)
		if y != z {
			t.Errorf("size %d: forward differs from scalar", n)
		}
		for l := range 8 {
			for k := range n {
				sum := 0.0
				for i := range n {
					sum += float64(x[i][l]) * math.Cos(math.Pi*(float64(i)+0.5)*float64(k)/float64(n))
				}
				sum *= math.Sqrt(2 / float64(n))
				if k == 0 {
					sum *= math.Sqrt2 / 2
				}
				if d := math.Abs(sum - float64(y[k][l])); d > 2e-3 {
					t.Fatalf("size %d: coefficient %d is off by %g", n, k, d)
				}
			}
		}
		Inverse(&y, lg, 8)
		inverseScalar(&z, lg, 8)
		if y != z {
			t.Errorf("size %d: inverse differs from scalar", n)
		}
		for i := range n {
			for l := range 8 {
				if d := math.Abs(float64(x[i][l] - y[i][l])); d > 2e-3 {
					t.Fatalf("size %d: round trip is off by %g", n, d)
				}
			}
		}
		Turn((*[8][8]float32)(y[:]), (*[8][8]float32)(x[:]))
		turnScalar((*[8][8]float32)(z[:]), (*[8][8]float32)(x[:]))
		if y != z {
			t.Error("transposition differs from scalar")
		}
	}
}

func BenchmarkForward(b *testing.B) {
	var v Lanes
	for _, lg := range []int{3, 4, 5} {
		b.Run(string('0'+rune(lg)), func(b *testing.B) {
			for b.Loop() {
				Forward(&v, lg, 8)
			}
		})
	}
}

func TestSine(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for lg := 2; lg <= 4; lg++ {
		var x Lanes
		for i := range x {
			for l := range x[i] {
				x[i][l] = float32(rng.IntN(511) - 255)
			}
		}
		y, in := x, x
		Sine(&x, lg, 8)
		sineScalar(&y, lg, 8)
		if x != y {
			t.Errorf("size %d: differs from scalar", 1<<lg)
		}
		size := 1 << lg
		for k := range size {
			sum := 0.0
			for i := range size {
				c := math.Sqrt(2/float64(size)) * math.Sin(math.Pi*float64((2*i+1)*(2*k+1))/float64(4*size))
				if lg == 2 {
					c = 2.0 / 3 * math.Sin(math.Pi*float64((i+1)*(2*k+1))/9)
				}
				sum += c * float64(in[i][3])
			}
			if d := sum - float64(x[k][3]); math.Abs(d) > 1e-3 {
				t.Errorf("size %d: coefficient %d is off by %v", size, k, d)
			}
		}
	}
}

func TestResidual(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	const stride = 80
	a, b := make([]uint8, stride*66), make([]uint8, stride*66)
	for range 1000 {
		for i := range a {
			a[i], b[i] = uint8(r.Uint32()), uint8(r.Uint32())
		}
		w, h := 4<<r.IntN(5), 4<<r.IntN(5)
		var x, y [8]Lanes
		if residualScalar(x[:], a, stride, b, stride, w, h) != Residual(y[:], a, stride, b, stride, w, h) {
			t.Fatal("another energy")
		}
		for v := range h {
			for u := range w {
				if x[u>>3][v][u&7] != y[u>>3][v][u&7] {
					t.Fatal("another difference")
				}
			}
		}
		var co [64]float32
		for i := range co {
			co[i] = (r.Float32() - 0.5) * 2000
		}
		var l, k [64]int32
		inv := r.Float32()
		levelsScalar(l[:], co[:], inv)
		Levels(k[:], co[:], inv)
		if l != k {
			t.Fatal("other levels")
		}
	}
}

func TestNorm(t *testing.T) {
	r := rand.New(rand.NewPCG(7, 8))
	co := make([]float32, 1024)
	for i := range co {
		co[i] = r.Float32()*1000 - 500
	}
	for n := 16; n <= len(co); n *= 2 {
		if a, b := normScalar(co[:n]), Norm(co[:n]); a != b {
			t.Errorf("%d values: %v and %v", n, a, b)
		}
	}
}
