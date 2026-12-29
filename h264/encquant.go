package h264

import "math"

// quantizer has the factors for one value of QP.
type quantizer struct {
	factor4 [16]uint16
	back4   [16]int16
	factor8 [64]uint16
	back8   [64]int16
	// Bias for intra and inter blocks: how far from zero rounding is.
	bias4 [2][16]uint16
	bias8 [2][64]uint16
	half4 [16]uint16
	half8 [64]uint16

	lambda  int32  // for sums of differences, in 1/256
	lambda2 uint64 // for squares, in 1/256
}

var quantizers = func() *[52]quantizer {
	t := new([52]quantizer)
	scale4 := [6][3]int{{13107, 5243, 8066}, {11916, 4660, 7490}, {10082, 4194, 6554}, {9362, 3647, 5825}, {8192, 3355, 5243}, {7282, 2893, 4559}}
	scale8 := [6][6]int{
		{13107, 11428, 20972, 12222, 16777, 15481}, {11916, 10826, 19174, 11058, 14980, 14290},
		{10082, 8943, 15978, 9675, 12710, 11985}, {9362, 8228, 14913, 8931, 11984, 11259},
		{8192, 7346, 13159, 7740, 10486, 9777}, {7282, 6428, 11570, 6830, 9118, 8640},
	}
	for qp := range t {
		q := &t[qp]
		m, s := qp%6, qp/6
		bias := func(f uint16, share float64) uint16 { return uint16(min(share*65536/float64(f), 32767)) }
		for i := range 16 {
			k := 2
			if x, y := i&3, i>>2; x&1 == 0 && y&1 == 0 {
				k = 0
			} else if x&1 == 1 && y&1 == 1 {
				k = 1
			}
			q.factor4[i] = uint16((2*scale4[m][k] + 1<<s>>1) >> s)
			q.back4[i] = int16(norm4(m, i) << s)
			q.bias4[0][i], q.bias4[1][i] = bias(q.factor4[i], 0.333), bias(q.factor4[i], 0.167)
			q.half4[i] = bias(q.factor4[i], 0.5)
		}
		for i := range 64 {
			k := 0
			for norm8(0, i) != normAdjust8[0][k] {
				k++
			}
			q.factor8[i] = uint16((scale8[m][k] + 1<<s>>1) >> s)
			q.back8[i] = int16(norm8(m, i) << max(s-2, 0))
			q.bias8[0][i], q.bias8[1][i] = bias(q.factor8[i], 0.333), bias(q.factor8[i], 0.167)
			q.half8[i] = bias(q.factor8[i], 0.5)
		}
		q.lambda = int32(math.Round(256 * math.Exp2(float64(qp-12)/6)))
		q.lambda2 = uint64(math.Round(256 * 0.85 * math.Exp2(float64(qp-12)/3)))
	}
	return t
}()

// scale8 finds the coefficients for two blocks of levels.
func (k *encKernels) scale8(c, level *[128]int16, qp int) {
	q := &quantizers[qp]
	if qp >= 12 {
		for i := 0; i < 128; i += 16 {
			k.scale((*[16]int16)(c[i:]), (*[16]int16)(level[i:]), (*[16]int16)(q.back8[i&63:]))
		}
		return
	}
	for i, v := range level {
		c[i] = int16((int32(v)*int32(q.back8[i&63])<<(qp/6) + 2) >> 2)
	}
}
