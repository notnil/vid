// Package fdct holds orthonormal cosine transforms in floating point, eight
// at a time. Every build gives the same results to the last bit.
package fdct

import "math"

//go:generate go run gen/main.go

// Lanes holds up to 64 values for each of eight parallel transforms.
type Lanes = [64][8]float32

// Forward applies the DCT of size 1<<lg, for lg from 1 to 6, to the first n
// lanes. The other lanes may change.
func Forward(v *Lanes, lg, n int) { forward(v, lg, n) }

// Inverse undoes Forward.
func Inverse(v *Lanes, lg, n int) { inverse(v, lg, n) }

func forwardScalar(v *Lanes, lg, n int) {
	f := forward64
	switch lg {
	case 1:
		f = forward2
	case 2:
		f = forward4
	case 3:
		f = forward8
	case 4:
		f = forward16
	case 5:
		f = forward32
	}
	for l := range n {
		f(v, l)
	}
}

func inverseScalar(v *Lanes, lg, n int) {
	f := inverse64
	switch lg {
	case 1:
		f = inverse2
	case 2:
		f = inverse4
	case 3:
		f = inverse8
	case 4:
		f = inverse16
	case 5:
		f = inverse32
	}
	for l := range n {
		f(v, l)
	}
}

func turnScalar(out, in *[8][8]float32) {
	for y := range in {
		for x, v := range in[y] {
			out[x][y] = v
		}
	}
}

func residualScalar(res []Lanes, src []uint8, ss int, pred []uint8, ps, w, h int) (sum int32) {
	for y := range h {
		a, b := src[y*ss:][:w], pred[y*ps:][:w]
		for x, v := range a {
			d := int32(v) - int32(b[x])
			res[x>>3][y&63][x&7] = float32(d)
			sum += d * d
		}
	}
	return sum
}

func levelsScalar(out []int32, co []float32, inv float32) {
	for i, x := range co {
		out[i] = int32(float32(max(x, -x)*inv) + 0.5)
	}
}

func normScalar(co []float32) float32 {
	var a, b, t [8]float32
	for len(co) >= 16 {
		for i := range 8 {
			a[i] += float32(math.Abs(float64(co[i])))
			b[i] += float32(math.Abs(float64(co[8+i])))
		}
		co = co[16:]
	}
	for i := range t {
		t[i] = a[i] + b[i]
	}
	return sum8(&t)
}

func sum8(t *[8]float32) float32 {
	return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7]
}
