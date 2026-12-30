package av1

// kernels are the inner loops for one kind of samples. There is a version of
// each in plain Go, and vector code for most of them where the processor has
// what it takes. Both give the same samples.
type kernels[T sample] struct {
	block          func(dst []T, ds int, src []T, o, ss, w, h int, fh, fv *[8]int8, mid []int16, depth int)
	pair           func(dst []int16, src []T, o, ss, w, h int, fh, fv *[8]int8, mid []int16, depth int)
	warpBlock      func(dst []T, ds int, src []T, o, ss int, m *[4]int16, fx, fy, depth int)
	warpPair       func(dst *[64]int16, src []T, o, ss int, m *[4]int16, fx, fy, depth int)
	average        func(dst []T, ds int, a, b []int16, w, h, depth int)
	weighted       func(dst []T, ds int, a, b []int16, w, h int, weight int32, depth int)
	masked         func(dst []T, ds int, a, b []int16, w, h int, mask []uint8, depth int)
	differenceMask func(mask []uint8, a, b []int16, depth int)
	shrinkMask     func(mask []uint8, w, h, sx, sy, sign int)
	blend          func(dst []T, ds int, src []T, w, h int, mask []uint8)
	blendRight     func(dst []T, ds int, src []T, w, h int)
	blendDown      func(dst []T, ds int, src []T, w, h int)

	smooth    func(dst []T, st int, e *edgeBuf, w, h int)
	smoothV   func(dst []T, st int, e *edgeBuf, w, h int)
	smoothH   func(dst []T, st int, e *edgeBuf, w, h int)
	paeth     func(dst []T, st int, e *edgeBuf, w, h int)
	recursive func(dst []T, st int, e *edgeBuf, w, h, set int, maxv int32)
	slant     func(dst []T, st, w, h int, side []uint16, zero, last, pos, step, up int)
	transpose func(dst []T, st int, src []T, ss, w, h int)
	choose    func(dst []T, st int, src []T, ss, w, h, pos, step, up int)
	addAC     func(dst []T, st int, ac []int16, w, h int, alpha, maxv int32)
	palette   func(dst []T, st int, index []uint8, w, h int, colors *[8]T)

	inverse    func(v *lanes, kind, lg, n int, low bool, limit int32)
	turn8      func(in, out *[8][8]int32, round int32, shift uint8, limit int32)
	addResidue func(dst []T, st, w, h int, c *[8]lanes, maxv int32)
	addFlat    func(dst []T, st, w, h int, v, maxv int32)

	cols      func(pix []T, o, st, n, taps int, l *limits)
	rows      func(pix []T, o, st, n, taps int, l *limits)
	cdef      func(dst []T, st int, tmp *cdefBlock, w, h int, c *cdefParams)
	cdefOpen  func(dst []T, st int, src []T, o, ss, w, h int, c *cdefParams, tmp *cdefBlock)
	direction func(img []T, st int, depth uint) (int, uint32)
	wienerH   func(dst []uint16, src []T, f *[4]int32, round, limit int32, shift uint8)
	wienerV   func(dst []T, mid []uint16, f *[4]int32, round, limit int32, shift uint8)
	sgrStats  func(a, b []int32, src []T, st, r int, scale uint32, depth uint8, sum *[2][lrStride]int32)
	sgrEven   func(t []int32, src []T, a0, a1, b0, b1 []int32)
	sgrOdd    func(t []int32, src []T, a, b []int32)
	sgrFull   func(t []int32, src []T, a0, a1, a2, b0, b1, b2 []int32)
	sgrMix    func(dst, src []T, t0, t1 []int32, w0, w1, maxv int32)
}

func scalarKernels[T sample]() kernels[T] {
	return kernels[T]{
		filterBlock[T], filterPair[T], warpBlock[T], warpPair[T], average[T], weighted[T], masked[T],
		differenceMask, shrinkMask, blend[T], blendRight[T], blendDown[T],
		predSmooth[T], predSmoothV[T], predSmoothH[T], predPaeth[T], predFilter[T],
		slant[T], transpose[T], chooseBefore[T], addAC[T], putPalette[T],
		inverse, turn8, addResidue[T], addFlat[T],
		filterCols[T], filterRows[T], cdefFilter[T], cdefOpen[T], cdefDirection[T],
		wienerH[T], wienerV[T], sgrStats[T], sgrEven[T], sgrOdd[T], sgrFull[T], sgrMix[T],
	}
}

func newKernels[T sample](depth int) kernels[T] {
	k := scalarKernels[T]()
	vectorize(&k, depth)
	return k
}
