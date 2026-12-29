package vp9

import (
	"github.com/notnil/vid/internal/look"
)

// area is a block of luma samples in the picture.
type area struct{ x, y, w, h int }

// quarterAt says where to find an estimate for the samples of a quarter
// position: two planes to average, and whether to go right or down by one
// sample in each.
var quarterAt = [16]struct {
	a, b                  uint8
	both                  bool
	right, belowA, belowB uint8 // right is for the second
}{
	// x is in the lower two bits
	0:  {a: 0},
	1:  {a: 0, b: 1, both: true},
	2:  {a: 1},
	3:  {a: 1, b: 0, right: 1, both: true},
	4:  {a: 0, b: 2, both: true},
	5:  {a: 1, b: 2, both: true},
	6:  {a: 1, b: 3, both: true},
	7:  {a: 1, b: 2, right: 1, both: true},
	8:  {a: 2},
	9:  {a: 2, b: 3, both: true},
	10: {a: 3},
	11: {a: 3, b: 2, right: 1, both: true},
	12: {a: 2, b: 0, belowB: 1, both: true},
	13: {a: 1, b: 2, belowA: 1, both: true},
	14: {a: 1, b: 3, belowA: 1, both: true},
	15: {a: 1, b: 2, belowA: 1, right: 1, both: true},
}

// limitMV keeps a block close enough to the picture for the samples around it.
// Beyond that all samples are the same, so the prediction does not change.
func (x *encWorker) limitMV(b area, v mv) mv {
	const far = border - reach - 1
	return mv{x: int16(min(max(int(v.x), -8*(b.x+min(b.w+reach, far))), 8*(x.p.w+reach-b.x))),
		y: int16(min(max(int(v.y), -8*(b.y+min(b.h+reach, far))), 8*(x.p.h+reach-b.y)))}
}

// at finds samples close to the prediction from a reference, or fills tmp with
// them. The vector must be within limitMV.
func (x *encWorker) at(tmp *block64, r *surface, b area, v mv) ([]uint8, int) {
	if (v.x|v.y)&1 != 0 {
		x.exact(tmp[:], r, b, v, &regularTaps, false)
		return tmp[:], 64
	}
	o := r.zero + (b.y+int(v.y)>>3)*r.line + b.x + int(v.x)>>3
	q := &quarterAt[int(v.y)>>1&3<<2|int(v.x)>>1&3]
	p := r.luma[q.a&3][o+int(q.belowA)*r.line:]
	if !q.both {
		return p, r.line
	}
	x.k.Average(tmp[:], 64, p, r.line, r.luma[q.b&3][o+int(q.right)+int(q.belowB)*r.line:], r.line, b.w, b.h)
	return tmp[:], 64
}

// exact makes a prediction of luma.
func (x *encWorker) exact(dst []uint8, r *surface, b area, v mv, taps *[16][8]int16, second bool) {
	src := reference[uint8]{r.p8[0], r.stride[0], r.w, r.h}
	x.b.predict(dst, 64, &src, b.x, b.y, b.w, b.h, 2*int(v.x), 2*int(v.y), taps, second)
}

// source returns the samples to encode at a position of luma.
func (x *encWorker) source(c, px, py int) ([]uint8, int) {
	s := min(c, 1)
	ss := x.src.stride[c]
	return x.src.p[c][py>>s*ss+px>>s:], ss
}

// costMV is the price of a vector difference in sums of differences.
func (x *encWorker) costMV(v, pred mv) int32 {
	bits := look.BitsMV((int32(v.x)-int32(pred.x))/2) + look.BitsMV((int32(v.y)-int32(pred.y))/2)
	return (x.lambda*bits + 2048) >> 12
}

// price is the cost of a number of bits in sums of differences.
func (x *encWorker) price(bits float32) int32 { return int32(bits*x.sc.lambda + 0.5) }

var hexagon = [6][2]int{{-2, 0}, {-1, -2}, {1, -2}, {2, 0}, {1, 2}, {-1, 2}}
var square = [8][2]int{{0, -1}, {-1, 0}, {1, 0}, {0, 1}, {-1, -1}, {1, -1}, {-1, 1}, {1, 1}}

// search finds a vector for a block, starting from the candidates.
func (x *encWorker) search(r *surface, b area, pred mv, candidates []mv, fine bool) (mv, int32) {
	lo, hi := x.limitMV(b, mv{-32768, -32768}), x.limitMV(b, mv{32767, 32767})
	const far = 2000
	loX, hiX := max(int(lo.x)>>3, -far), min(int(hi.x)>>3, far)
	loY, hiY := max(int(lo.y)>>3, -far), min(int(hi.y)>>3, far)
	src, ss := x.source(0, b.x, b.y)
	base := r.zero + b.y*r.line + b.x
	cost := func(vx, vy int) int32 {
		return x.k.SAD(src, ss, r.luma[0][base+vy*r.line+vx:], r.line, b.w, b.h) + x.costMV(mv{x: int16(8 * vx), y: int16(8 * vy)}, pred)
	}
	bx, by, best := 0, 0, int32(1<<30)
	var tried [12][2]int
	n := 0
	for i := -1; i < min(len(candidates), 10); i++ {
		v := pred
		if i >= 0 {
			v = candidates[i]
		}
		c := [2]int{min(max((int(v.x)+4)>>3, loX), hiX), min(max((int(v.y)+4)>>3, loY), hiY)}
		seen := false
		for _, t := range tried[:n] {
			seen = seen || t == c
		}
		if seen {
			continue
		}
		tried[n] = c
		n++
		if k := cost(c[0], c[1]); k < best {
			bx, by, best = c[0], c[1], k
		}
	}
	// Hexagon, then the square around the center.
	last := -1
	for range x.tune.span {
		dir := -1
		cx, cy := bx, by
		for i, h := range hexagon {
			if last >= 0 && (i-last+6)%6 > 1 && (i-last+6)%6 < 5 {
				continue // tried before
			}
			vx, vy := cx+h[0], cy+h[1]
			if vx < loX || vx > hiX || vy < loY || vy > hiY {
				continue
			}
			if c := cost(vx, vy); c < best {
				bx, by, best, dir = vx, vy, c, i
			}
		}
		if dir < 0 {
			break
		}
		last = dir
	}
	cx, cy := bx, by
	for _, h := range square {
		vx, vy := cx+h[0], cy+h[1]
		if vx < loX || vx > hiX || vy < loY || vy > hiY {
			continue
		}
		if c := cost(vx, vy); c < best {
			bx, by, best = vx, vy, c
		}
	}
	return x.refine(r, b, mv{x: int16(8 * bx), y: int16(8 * by)}, pred, fine)
}

// refine moves a vector by halves, quarters and eighths.
func (x *encWorker) refine(r *surface, b area, v, pred mv, fine bool) (mv, int32) {
	src, ss := x.source(0, b.x, b.y)
	cost := func(v mv) int32 {
		p, stride := x.at(&x.view[0], r, b, v)
		return x.k.SATD(src, ss, p, stride, b.w, b.h) + x.costMV(v, pred)
	}
	best := cost(v)
	try := func(step int16, n int) {
		last := -1
		for range n {
			c, dir := v, -1
			for i := range 4 {
				if last >= 0 && i == 3-last {
					continue // where it came from
				}
				u := mv{x: c.x + int16(square[i][0])*step, y: c.y + int16(square[i][1])*step}
				if x.limitMV(b, u) != u {
					continue
				}
				if k := cost(u); k < best {
					v, best, dir = u, k, i
				}
			}
			if dir < 0 {
				return
			}
			last = dir
		}
	}
	try(4, x.tune.half)
	try(2, x.tune.quarter)
	if fine {
		try(1, x.tune.eighth)
	}
	return v, best
}
