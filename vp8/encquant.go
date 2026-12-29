package vp8

import "math"

// quantizer has the steps of one kind of coefficients: the first one and the
// others.
type quantizer struct {
	step  [2]int32
	inv   [2]float32
	round float32 // for the choice without a search
	scale float32 // squared errors of samples for those of coefficients
}

func newQuantizer(step [2]int32, scale float32) quantizer {
	return quantizer{step: step, inv: [2]float32{1 / float32(step[0]), 1 / float32(step[1])}, scale: scale}
}

// scaling has what depends on the quantizer of a segment.
type scaling struct {
	y1, y2, uv quantizer
	lambda     float32 // squared error that is worth 1/256 bits
	sad        int32   // sum of differences that is worth a bit, in 1/256
}

// lambdaScale is the price of a bit in squared steps.
const lambdaScale = 0.022

func newScaling(q *quant) *scaling {
	s := &scaling{y1: newQuantizer(q.y1, 1.0/4), y2: newQuantizer(q.y2, 1.0/16), uv: newQuantizer(q.uv, 1.0/4)}
	bit := lambdaScale * float64(q.y1[1]) * float64(q.y1[1])
	s.lambda = float32(bit / 256)
	s.sad = int32(math.Round(256 * math.Sqrt(bit)))
	return s
}

// quantize chooses the levels of a block. c and levels are in strip layout.
// Besides the position after the last level that is not zero it returns the
// cost, and the change of the squared error compared to a block of zeros.
func (x *encWorker) quantize(c, levels []int16, q *quantizer, plane, ctx, first int) (end, bits int, gain float32) {
	_, _ = c[51], levels[51]
	// The last coefficient that may be worth a level.
	last := -1
	k := min(first, 1)
	for n := first; n < 16; n++ {
		at := scan[n]
		v := int32(c[at])
		levels[at] = 0
		if 2*max(v, -v) > q.step[k] {
			last = n
		}
		k = 1
	}
	if last < 0 {
		return first, int(x.price.more[plane][bands[first]&7][ctx][0]), 0
	}
	if x.tune.trellis {
		return x.trellis(c, levels, q, plane, ctx, first, last)
	}
	price := x.price
	check := true
	end = first
	kept := 0
	k = min(first, 1)
	for n := first; n <= last; n++ {
		at := scan[n&15]
		v := int32(c[at])
		a := max(v, -v)
		l := min(int32(float32(float32(a)*q.inv[k])+q.round), 2047)
		b := bands[n] & 7
		if check {
			bits += int(price.more[plane][b][ctx][1])
		}
		bits += int(price.level[plane][b][ctx][min(l, maxCost-1)]) + int(extraCosts[l])
		check = l != 0
		ctx = int(min(l, 2))
		if l != 0 {
			d := a - l*q.step[k]
			gain += float32(d*d - a*a)
			end = n + 1
			kept = bits
			if end < 16 {
				kept += int(price.more[plane][bands[end]&7][ctx][0])
			}
			if v < 0 {
				l = -l
			}
			levels[at] = int16(l)
		}
		k = 1
	}
	if end == first {
		return first, int(price.more[plane][bands[first]&7][ctx][0]), 0
	}
	return end, kept, gain * q.scale
}

// trellis finds the best levels up to a position with a search over all
// contexts.
func (x *encWorker) trellis(c, levels []int16, q *quantizer, plane, ctx, first, last int) (end, bits int, gain float32) {
	const inf = 1e30
	type step struct {
		from  [3]uint8
		level [3]int16
	}
	var steps [16]step
	price := x.price
	lambda := x.sc.lambda / q.scale
	cost := [3]float32{inf, inf, inf}
	cost[ctx&3] = 0
	most := lambda * float32(price.more[plane][bands[first]&7][ctx][0])
	end = first
	var class int
	fresh := true
	k := min(first, 1)
	for n := first; n <= last; n++ {
		v := int32(c[scan[n&15]])
		a := max(v, -v)
		b := bands[n] & 7
		s := &steps[n&15]
		size := q.step[k]
		lo := min(int32(float32(a)*q.inv[k]), 2046)
		// Candidates besides zero, with what they do to the error.
		var cand [2]int32
		var change [2]float32
		count := 0
		if lo > 0 {
			d := a - lo*size
			cand[0], change[0] = lo, float32(d*d-a*a)
			count = 1
		}
		if d := a - lo*size; 5*d > 2*size {
			d -= size
			cand[count&1], change[count&1] = lo+1, float32(d*d-a*a)
			count++
		}
		next := [3]float32{inf, inf, inf}
		for from, base := range cost {
			if base == inf {
				continue
			}
			t := &price.level[plane][b][from]
			if fresh || from > 0 {
				base += lambda * float32(price.more[plane][b][from][1])
			}
			if v := base + lambda*float32(t[0]); v < next[0] {
				next[0], s.from[0] = v, uint8(from)
			}
			for i, l := range cand[:count] {
				v := base + lambda*float32(int(t[min(l, maxCost-1)])+int(extraCosts[l&2047])) + change[i]
				to := min(l, 2)
				if v < next[to] {
					next[to], s.from[to], s.level[to] = v, uint8(from), int16(l)
				}
			}
		}
		fresh = false
		k = 1
		cost = next
		for to := 1; to < 3; to++ {
			v := next[to]
			if v == inf {
				continue
			}
			if n < 15 {
				v += lambda * float32(price.more[plane][bands[n+1]&7][to][0])
			}
			if v < most {
				most, end, class = v, n+1, to
			}
		}
	}
	if end == first {
		return first, int(price.more[plane][bands[first]&7][ctx][0]), 0
	}
	sum := int32(0)
	wide := float32(0)
	for n := end - 1; n >= first; n-- {
		s := &steps[n&15]
		at := scan[n&15]
		from := int(s.from[class])
		var l int32
		if class > 0 {
			l = int32(s.level[class])
			v := int32(c[at])
			a := max(v, -v)
			d := a - l*q.step[min(n, 1)]
			if a < 1<<14 {
				sum += d*d - a*a
			} else {
				wide += float32(d)*float32(d) - float32(a)*float32(a)
			}
			if v < 0 {
				levels[at] = int16(-l)
			} else {
				levels[at] = int16(l)
			}
		}
		b := bands[n] & 7
		if from > 0 || n == first {
			bits += int(price.more[plane][b][from][1])
		}
		bits += int(price.level[plane][b][from][min(l, maxCost-1)]) + int(extraCosts[l&2047])
		class = from
	}
	if end < 16 {
		v := levels[scan[end-1]]
		bits += int(price.more[plane][bands[end]&7][min(max(v, -v), 2)][0])
	}
	return end, bits, (float32(sum) + wide) * q.scale
}

// energy adds up a quarter of the squared coefficients of a block from a position
// on.
func energy(c []int16, first int) float32 {
	_ = c[51]
	s := int32(0)
	for j := range 4 {
		r := (*[4]int16)(c[16*j:])
		s += int32(r[0])*int32(r[0])>>2 + int32(r[1])*int32(r[1])>>2 + int32(r[2])*int32(r[2])>>2 + int32(r[3])*int32(r[3])>>2
	}
	if first > 0 {
		s -= int32(c[0]) * int32(c[0]) >> 2
	}
	return float32(s)
}

// forwardDCT transforms the difference between a 4x4 block and its prediction.
// The result has strip layout.
func forwardDCT(src []uint8, ss int, pred []uint8, ps int, out []int16) {
	_, _, _ = src[3*ss+3], pred[3*ps+3], out[51]
	var t [16]int32
	for i := range 4 {
		s, p := (*[4]uint8)(src[ss*i:]), (*[4]uint8)(pred[ps*i:])
		d0, d1, d2, d3 := int32(s[0])-int32(p[0]), int32(s[1])-int32(p[1]), int32(s[2])-int32(p[2]), int32(s[3])-int32(p[3])
		a0, a1, a2, a3 := d0+d3, d1+d2, d1-d2, d0-d3
		t[4*i] = (a0 + a1) * 8
		t[4*i+1] = (a2*2217 + a3*5352 + 1812) >> 9
		t[4*i+2] = (a0 - a1) * 8
		t[4*i+3] = (a3*2217 - a2*5352 + 937) >> 9
	}
	for i := range 4 {
		a0, a1, a2, a3 := t[i]+t[12+i], t[4+i]+t[8+i], t[4+i]-t[8+i], t[i]-t[12+i]
		out[i] = int16((a0 + a1 + 7) >> 4)
		v := (a2*2217 + a3*5352 + 12000) >> 16
		if a3 != 0 {
			v++
		}
		out[16+i] = int16(v)
		out[32+i] = int16((a0 - a1 + 7) >> 4)
		out[48+i] = int16((a3*2217 - a2*5352 + 51000) >> 16)
	}
}

func forwardStripScalar(src []uint8, ss int, pred []uint8, ps int, out *[stripLen]int16) {
	for i := 0; i < 16; i += 4 {
		forwardDCT(src[i:], ss, pred[i:], ps, out[i:])
	}
}

// forwardWHT transforms the first coefficients of the luma blocks.
func forwardWHT(c *[mbCoeffs]int16, out *[stripLen]int16) {
	var t [16]int32
	for i := range 4 {
		r := c[i*stripLen:]
		v0, v1, v2, v3 := int32(r[0]), int32(r[4]), int32(r[8]), int32(r[12])
		a0, a1, a2, a3 := v0+v2, v1+v3, v1-v3, v0-v2
		t[4*i], t[4*i+1], t[4*i+2], t[4*i+3] = a0+a1, a3+a2, a3-a2, a0-a1
	}
	for i := range 4 {
		a0, a1, a2, a3 := t[i]+t[8+i], t[4+i]+t[12+i], t[4+i]-t[12+i], t[i]-t[8+i]
		out[i], out[16+i], out[32+i], out[48+i] = int16((a0+a1)>>1), int16((a3+a2)>>1), int16((a3-a2)>>1), int16((a0-a1)>>1)
	}
}

func rankModesScalar(src []uint8, preds *[nPred + 2][16]uint8, out *[nPred + 2]int32) {
	for i := range preds {
		out[i] = kernels.SATD(src, 16, preds[i][:], 4, 4, 4)
	}
}
