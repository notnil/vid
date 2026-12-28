//go:build goexperiment.simd && amd64 && !nosimd

package vp9

import "simd/archsimd"

var hasAVX2 = archsimd.X86.AVX2()

type i16 = archsimd.Int16x16

func load(p *[16]int16) i16 { return archsimd.LoadInt16x16Array(p) }

// twice repeats two values.
func twice(a, b int16) (t [16]int16) {
	for i := 0; i < 16; i += 2 {
		t[i], t[i+1] = a, b
	}
	return t
}
