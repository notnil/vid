package h264

import (
	"math"
	"math/bits"
)

// Quantization by rate and distortion: a coefficient may get a level next to
// its own if that saves enough bits. The bits depend on what comes later in the
// scan: levels are written backwards, and the contexts count the ones and the
// larger levels so far. So the search goes through the scan backwards as well
// and keeps the best way to each of the eight states of these counters.

// energy4 and energy8 turn squared errors of coefficients into those of
// samples, in units of 1/65536. Coefficients are in the order of the scan.
var energy4, energy8 = func() (four [16]int64, eight [64]int64) {
	n4 := [2]float64{4, 10}
	for i, s := range scans4[0] {
		four[i] = int64(math.Round(65536 / (n4[s&1] * n4[s>>2&1])))
	}
	n8 := [4]float64{8, 9.03125, 5, 9.03125}
	for i, s := range scans8[0] {
		eight[i] = int64(math.Round(65536 / (n8[s&3] * n8[s>>3&3])))
	}
	return four, eight
}()

// step is a way to a state: the state before, and the level.
type step struct {
	from  uint8
	level int16
}

const never = math.MaxInt64 / 4

// trellis chooses the levels of n coefficients, which are in the order of the
// scan, as are the factors. It returns false if all are zero.
func (x *encWorker) trellis(level, c []int16, factor []uint16, energy []int64, cat, first int, lambda int64) bool {
	n := len(c)
	state := &x.e.state
	bin := func(ctx, b int) int64 { return int64(binCost[(state[ctx&1023]^uint8(b))&127]) }
	last := n - 1
	for ; last >= first; last-- {
		v := int32(c[last])
		if uint32(abs(v))*uint32(factor[last])+32768 >= 65536 {
			break
		}
	}
	if last < first {
		return false
	}
	base := int(levelOffset[cat])
	// What the first bin costs in each state, and the ones after it.
	var one, more, again, stop [8]int64
	for s := range 8 {
		ctx, big := s+1, 5
		if s > 3 {
			ctx, big = 0, s+2
		}
		one[s] = bin(base+ctx, 0) + 256
		more[s] = bin(base+ctx, 1) + 256
		again[s], stop[s] = bin(base+big, 1), bin(base+big, 0)
	}
	sig, lastAt := int(sigOffset[0][cat]), int(lastOffset[0][cat])
	wide := cat == 5
	var cost [8]int64
	for i := range cost {
		cost[i] = never
	}
	var path [64][8]step
	// No level so far. This is not a state, as it has no way back.
	none := int64(0)
	for i := last; i >= first; i-- {
		si, li := i-first, i-first
		if wide {
			si, li = int(sigOffset8x8[0][min(i, 62)]), int(lastOffset8x8[min(i, 62)])
		}
		zero, some, end, on := int64(0), int64(0), int64(0), int64(0)
		if i < n-1 { // the flags of the last position are implied
			zero, some = bin(sig+si, 0), bin(sig+si, 1)
			end, on = some+bin(lastAt+li, 1), some+bin(lastAt+li, 0)
		}
		a := int64(abs(int32(c[i])))
		f := int64(factor[i])
		loss := func(q int64) int64 {
			d := a - (q<<16+f/2)/f
			return (d * d * energy[i]) >> 8
		}
		q := (a*f + 32768) >> 16
		way := &path[i&63]
		at0 := loss(0)
		if q == 0 {
			for s := range cost {
				if cost[s] < never {
					cost[s] += at0 + (lambda*zero)>>8
				}
				way[s] = step{uint8(s), 0}
			}
			none += at0
			continue
		}
		var next [8]int64
		for s := range cost {
			next[s] = never
			if cost[s] < never {
				next[s] = cost[s] + at0 + (lambda*zero)>>8
			}
			way[s] = step{uint8(s), 0}
		}
		for l := max(q-1, 1); l <= q; l++ {
			d := loss(l)
			tail := int64(0)
			if l >= 15 {
				tail = int64(2*bits.Len64(uint64(l-14))-1) * 256
			}
			price := func(s int) int64 {
				if l == 1 {
					return one[s]
				}
				r := more[s] + (min(l, 15)-2)*again[s] + tail
				if l < 15 {
					r += stop[s]
				}
				return r
			}
			enter := func(from, to int, v int64) {
				if v < next[to] {
					next[to] = v
					way[to] = step{uint8(from), int16(l)}
				}
			}
			// The first in this direction.
			to := 1
			if l > 1 {
				to = 4
			}
			enter(8, to, none+d+(lambda*(end+price(0)))>>8)
			for s := range cost {
				if cost[s] == never {
					continue
				}
				to := s
				if l == 1 {
					if s < 3 {
						to = s + 1
					}
				} else if s < 4 {
					to = 4
				} else if s < 7 {
					to = s + 1
				}
				enter(s, to, cost[s]+d+(lambda*(on+price(s)))>>8)
			}
		}
		none += at0
		cost = next
	}
	best := 0
	for s := range cost {
		if cost[s] < cost[best] {
			best = s
		}
	}
	// A block without levels needs no flags.
	saved := int64(0)
	if cat != 5 {
		o := codedOffset[cat] + 1
		saved = bin(o, 1) - bin(o, 0)
	}
	if none <= cost[best]+(lambda*saved)>>8 {
		return false
	}
	clear(level)
	s := best
	for i := first; i <= last && s < 8; i++ {
		w := path[i][s]
		v := w.level
		if c[i] < 0 {
			v = -v
		}
		level[i] = v
		s = int(w.from)
	}
	return true
}

func (x *encWorker) trellis4(out, c, level *[16]int16, list, cat int) bool {
	q := x.q
	if !x.k.quant(out, c, &q.factor4, &q.half4) {
		return false
	}
	in, factor := (*[16]int16)(x.work.in[:]), (*[16]uint16)(x.work.factor[:])
	for i, s := range &scans4[0] {
		in[i], factor[i] = c[s&15], q.factor4[s&15]
	}
	first := 0
	if cat == 1 || cat == 4 {
		first = 1
	}
	if !x.trellis(level[:], in[:], factor[:], energy4[:], cat, first, int64(x.lam2)) {
		*out = [16]int16{}
		return false
	}
	*out = [16]int16{}
	for i, s := range &scans4[0] {
		out[s&15] = level[i]
	}
	return true
}

func (x *encWorker) trellis8(out, c, level *[64]int16, list int) bool {
	q := x.q
	any := false
	for i := 0; i < 64; i += 16 {
		if x.k.quant((*[16]int16)(out[i:]), (*[16]int16)(c[i:]), (*[16]uint16)(q.factor8[i:]), (*[16]uint16)(q.half8[i:])) {
			any = true
		}
	}
	if !any {
		return false
	}
	in, factor := &x.work.in, &x.work.factor
	for i, s := range &scans8[0] {
		in[i], factor[i] = c[s&63], q.factor8[s&63]
	}
	if !x.trellis(level[:], in[:], factor[:], energy8[:], 5, 0, int64(x.lam2)) {
		*out = [64]int16{}
		return false
	}
	*out = [64]int16{}
	for i, s := range &scans8[0] {
		out[s&63] = level[i]
	}
	return true
}
