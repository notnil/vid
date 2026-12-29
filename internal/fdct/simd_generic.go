//go:build !(goexperiment.simd && amd64) || nosimd

package fdct

func forward(v *Lanes, lg, n int) { forwardScalar(v, lg, n) }
func inverse(v *Lanes, lg, n int) { inverseScalar(v, lg, n) }

// Turn transposes eight rows of eight values.
func Turn(out, in *[8][8]float32) { turnScalar(out, in) }

// Sine applies the sine transform of size 1<<lg, for lg from 2 to 4, to the
// first n lanes. Its bases start near zero and grow.
func Sine(v *Lanes, lg, n int) { sineScalar(v, lg, n) }

// Residual subtracts the prediction of a block of w by h samples from the source
// and returns the energy of the difference. Each element of res has eight
// columns. The slices must reach 16 samples past the start of the last row.
func Residual(res []Lanes, src []uint8, ss int, pred []uint8, ps, w, h int) int32 {
	return residualScalar(res, src, ss, pred, ps, w, h)
}

// Levels multiplies magnitudes and rounds. The number of coefficients is a
// multiple of eight.
func Levels(out []int32, co []float32, inv float32) { levelsScalar(out, co, inv) }

// Norm returns the sum of the magnitudes. The number of coefficients is a
// multiple of sixteen.
func Norm(co []float32) float32 { return normScalar(co) }
