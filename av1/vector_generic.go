//go:build !goexperiment.simd || !amd64 || nosimd

package av1

func vectorize[T sample](*kernels[T], int) {}
