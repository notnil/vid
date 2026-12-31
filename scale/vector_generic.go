//go:build !(goexperiment.simd && amd64) || nosimd

package scale

// vector is a variable for the tests only.
var vector = false

func downVector[T uint8 | uint16]([]int16, []T, int, []int16, int) int { return 0 }

func acrossVector[T uint8 | uint16]([]T, []int16, *axis, int) int { return 0 }
