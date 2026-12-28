//go:build !goexperiment.simd || !amd64 || nosimd

package vp9

func newKernels[T sample]() kernels[T] { return scalarKernels[T]() }

func inverse(dst []uint8, stride int, coeffs *[1024]int16, tx, kind, mask int, s *transformSpace) {
	inverseScalar(dst, stride, coeffs, tx, kind, mask, s)
}
