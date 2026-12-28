//go:build !(goexperiment.simd && amd64) || nosimd

package look

func vectorize(*Kernels) {}
