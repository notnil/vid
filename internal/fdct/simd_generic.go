//go:build !(goexperiment.simd && amd64) || nosimd

package fdct

func forward(v *Lanes, lg, n int) { forwardScalar(v, lg, n) }
func inverse(v *Lanes, lg, n int) { inverseScalar(v, lg, n) }

// Turn transposes eight rows of eight values.
func Turn(out, in *[8][8]float32) { turnScalar(out, in) }

// Sine applies the sine transform of size 1<<lg, for lg from 2 to 4, to the
// first n lanes. Its bases start near zero and grow.
func Sine(v *Lanes, lg, n int) { sineScalar(v, lg, n) }

// Residual subtracts the prediction of a square block of n samples a side from
// the source and returns the energy of the difference. Each element of res has
// eight columns. The slices must reach 16 samples past the start of the last
// row.
func Residual(res *[4]Lanes, src []uint8, ss int, pred []uint8, ps, n int) int32 {
	return residualScalar(res, src, ss, pred, ps, n)
}

// Levels multiplies magnitudes and rounds. The number of coefficients is a
// multiple of eight.
func Levels(out []int32, co []float32, inv float32) { levelsScalar(out, co, inv) }
