//go:build !(goexperiment.simd && amd64) || nosimd

package h265

func vectorize[T sample](*kernels[T]) {}

func inverseLanes(dst []int32, ds int, src []int32, ss, lg, last, shift int) {
	inverseLanesScalar(dst, ds, src, ss, lg, last, shift)
}

func turn8(dst *[64]int32, src []int32, stride int) { turn8Scalar(dst, src, stride) }

func vectorizeEnc(*encKernels) {}
