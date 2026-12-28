//go:build !(goexperiment.simd && amd64) || nosimd

package h264

func vectorize(k *kernels[uint8]) {}

func vectorizeEnc(k *encKernels) {}
