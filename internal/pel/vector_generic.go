//go:build !(goexperiment.simd && amd64) || nosimd

package pel

func vectorize(*Kernels) {}
