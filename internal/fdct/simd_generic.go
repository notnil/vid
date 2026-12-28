//go:build !(goexperiment.simd && amd64) || nosimd

package fdct

func forward(v *Lanes, lg, n int) { forwardScalar(v, lg, n) }
func inverse(v *Lanes, lg, n int) { inverseScalar(v, lg, n) }

// Turn transposes eight rows of eight values.
func Turn(out, in *[8][8]float32) { turnScalar(out, in) }

// Sine applies the sine transform of size 1<<lg, for lg from 2 to 4, to the
// first n lanes. Its bases start near zero and grow.
func Sine(v *Lanes, lg, n int) { sineScalar(v, lg, n) }
