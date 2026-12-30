//go:build !goexperiment.simd || !amd64 || nosimd

package av1

func vectorize[T sample](*kernels[T], int) {}

const hasAVX2 = false

func (s *symDecoder) symbolVector(cdf []uint16, n int) int { panic("no vector code") }
