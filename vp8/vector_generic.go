//go:build !(goexperiment.simd && amd64) || nosimd

package vp8

func trueMotion(b *workspace, n int) { trueMotionScalar(b, n) }

func inverseStrip(b []uint8, o, stride int, c *[stripLen]int16) {
	inverseStripScalar(b, o, stride, c)
}

// filterV filters across a vertical edge between columns 3 and 4 of the eight
// rows at a and at b; filterH does the same for rows.
func filterV(a, b []uint8, stride int, f filterParam, strong bool) {
	filterVScalar(a, b, stride, f, strong)
}
func filterH(a, b []uint8, stride int, f filterParam, strong bool) {
	filterHScalar(a, b, stride, f, strong)
}

// innerV filters the three vertical edges inside a macroblock of luma.
func innerV(p []uint8, o, stride int, f filterParam) { innerVScalar(p, o, stride, f) }

// filterAcross runs an interpolation filter over h rows of 16 samples. It may
// write one more row if h is odd.
func filterAcross(dst []uint8, ds int, src []uint8, o, stride, h int, t *taps) {
	filterAcrossScalar(dst, ds, src, o, stride, h, t)
}

// filterDown is filterAcross for a filter from top to bottom. The number of
// rows is even.
func filterDown(dst []uint8, ds int, src []uint8, o, stride, h int, t *taps) {
	filterDownScalar(dst, ds, src, o, stride, h, t)
}

// forwardStrip transforms the difference between four blocks in a row and
// their prediction.
func forwardStrip(src []uint8, ss int, pred []uint8, ps int, out *[stripLen]int16) {
	forwardStripScalar(src, ss, pred, ps, out)
}

// rankModes returns for each prediction of a block half of the sum of the
// differences after a Hadamard transform.
func rankModes(src []uint8, preds *[nPred + 2][16]uint8, out *[nPred + 2]int32) {
	rankModesScalar(src, preds, out)
}

// copyBlock copies h rows of w samples.
func copyBlock(dst []uint8, ds int, src []uint8, ss, w, h int) {
	for y := range h {
		copy(dst[y*ds:][:w], src[y*ss:])
	}
}

const hasAVX2 = false

func narrowAcross(dst []uint8, ds int, src []uint8, o, stride, w, h int, t *taps) {}

func narrowDown(dst []uint8, ds int, src []uint8, o, stride, w, h int, t *taps) {}
