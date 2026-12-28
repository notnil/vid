package vp9

func newKernels[T sample]() kernels[T] { return scalarKernels[T]() }

func inverse(dst []uint8, stride int, coeffs *[1024]int16, tx, kind, mask int) {
	inverseScalar(dst, stride, coeffs, tx, kind, mask)
}
