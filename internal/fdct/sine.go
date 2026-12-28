package fdct

import "math"

// sines holds the bases of the asymmetric sine transforms of 4, 8 and 16
// values, by coefficient and then position.
var sines = func() (t [3][16][16]float32) {
	for k := range 4 {
		for n := range 4 {
			t[0][k][n] = float32(2.0 / 3 * math.Sin(math.Pi*float64((n+1)*(2*k+1))/9))
		}
	}
	for i, size := range []int{8, 16} {
		for k := range size {
			for n := range size {
				t[1+i][k][n] = float32(math.Sqrt(2/float64(size)) * math.Sin(math.Pi*float64((2*n+1)*(2*k+1))/float64(4*size)))
			}
		}
	}
	return
}()

func sineScalar(v *Lanes, lg, n int) {
	size := 1 << lg
	in := *v
	for k := range size {
		row := &sines[lg-2][k]
		for l := range n {
			sum := float32(0)
			for i := range size {
				sum += float32(in[i][l] * row[i])
			}
			v[k][l] = sum
		}
	}
}
