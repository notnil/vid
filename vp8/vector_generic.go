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
