package h265

import (
	"math/bits"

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
	return mv{int16(min(max(int(v.x), -4*(b.x+min(b.w+reach, far))), 4*(x.sps.w+reach-b.x))),
		int16(min(max(int(v.y), -4*(b.y+min(b.h+reach, far))), 4*(x.sps.h+reach-b.y)))}
}

type block64 = [64 * 64]uint8

// at finds samples close to the prediction from a reference, or fills tmp with
// them. The vector must be within limitMV.
func (x *encWorker) at(tmp *block64, r *surface, b area, v mv) ([]uint8, int) {
	x.await(&r.Gate, min(b.y+b.h+int(v.y)>>2+1, x.sps.h+reach))
	o := r.zero + (b.y+int(v.y)>>2)*r.line + b.x + int(v.x)>>2
	q := &quarterAt[int(v.y)&3<<2|int(v.x)&3]
	p := r.luma[q.a&3][o+int(q.belowA)*r.line:]
	if !q.both {
		return p, r.line
	}
	x.k.average(tmp[:], 64, p, r.line, r.luma[q.b&3][o+int(q.right)+int(q.belowB)*r.line:], r.line, b.w, b.h)
	return tmp[:], 64
}

// source returns the samples to encode at a block.
func (x *encWorker) source(b area) ([]uint8, int) {
	w := 16 * x.src.W
	return x.src.Y[b.y*w+b.x:], w
}

// costMV is the price of a vector difference, in sums of differences.
func (x *encWorker) costMV(v, pred mv) int32 {
	return (x.lambda*(look.BitsMV(int32(v.x)-int32(pred.x))+look.BitsMV(int32(v.y)-int32(pred.y))) + 2048) >> 12
}

// price is the cost of a number of bits.
func (x *encWorker) price(bits int32) int32 { return (x.lambda*bits + 128) >> 8 }

func bitsRef(r, count int) int32 {
	if count < 2 {
		return 0
	}
	return int32(2*bits.Len(uint(r+1)) - 1)
}

var hexagon = [6][2]int{{-2, 0}, {-1, -2}, {1, -2}, {2, 0}, {1, 2}, {-1, 2}}
var square = [8][2]int{{0, -1}, {-1, 0}, {1, 0}, {0, 1}, {-1, -1}, {1, -1}, {-1, 1}, {1, 1}}

// search finds a vector for a block, starting from the candidates. The
// returned cost has the bits of the vector, but not of the reference.
func (x *encWorker) search(r *surface, b area, pred mv, candidates []mv) (mv, int32) {
	lo, hi := x.limitMV(b, mv{-32768, -32768}), x.limitMV(b, mv{32767, 32767})
	loX, hiX := max(int(lo.x)>>2, -2000), min(int(hi.x)>>2, 2000)
	// Leave room for the fraction below.
	loY, hiY := max(int(lo.y)>>2, -500), min(int(hi.y)>>2, look.MaxDown-1)
	x.await(&r.Gate, min(b.y+b.h+max(hiY, 0)+1, x.sps.h+reach))
	src, ss := x.source(b)
	base := r.zero + b.y*r.line + b.x
	cost := func(vx, vy int) int32 {
		return x.k.sad(src, ss, r.luma[0][base+vy*r.line+vx:], r.line, b.w, b.h) + x.costMV(mv{int16(4 * vx), int16(4 * vy)}, pred)
	}
	bx, by, best := 0, 0, int32(1<<30)
	var tried [12][2]int
	n := 0
	for i := -1; i < len(candidates); i++ {
		v := pred
		if i >= 0 {
			v = candidates[i]
		}
		c := [2]int{min(max((int(v.x)+2)>>2, loX), hiX), min(max((int(v.y)+2)>>2, loY), hiY)}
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
	return x.refine(r, b, mv{int16(4 * bx), int16(4 * by)}, pred, x.tune.half, x.tune.quarter)
}

// refine moves a vector by halves and quarters.
func (x *encWorker) refine(r *surface, b area, v, pred mv, half, quarter int) (mv, int32) {
	src, ss := x.source(b)
	cost := func(v mv) int32 {
		p, stride := x.at(&x.view[0], r, b, v)
		return x.k.satd(src, ss, p, stride, b.w, b.h) + x.costMV(v, pred)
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
				u := mv{c.x + int16(square[i][0])*step, c.y + int16(square[i][1])*step}
				if u.y > 4*look.MaxDown || x.limitMV(b, u) != u {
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
	try(2, half)
	try(1, quarter)
	return v, best
}

// compare returns how far a block is from an estimate of its prediction.
func (x *encWorker) compare(b area, m *motion) int32 {
	src, ss := x.source(b)
	var p [2][]uint8
	var st [2]int
	n := 0
	for l, r := range m.ref {
		if r >= 0 {
			p[n], st[n] = x.at(&x.view[l], x.refs[l][r], b, x.limitMV(b, m.mv[l]))
			n++
		}
	}
	if n == 2 {
		x.k.average(x.view[2][:], 64, p[0], st[0], p[1], st[1], b.w, b.h)
		p[0], st[0] = x.view[2][:], 64
	}
	return x.k.satd(src, ss, p[0], st[0], b.w, b.h)
}
