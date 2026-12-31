package h264

import (
	"encoding/binary"

	"github.com/notnil/vid/internal/look"
)

// part is a partition in units of eight samples.
type part struct{ x, y, w, h int }

// quarterAt says where to find the samples of a quarter position: two planes to
// average, and whether to go right or down by one sample in each.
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
func (x *encWorker) limitMV(p part, v mv) mv {
	px, py := 16*x.mbx+8*p.x, 16*x.mby+8*p.y
	const far = border - reach
	return mv{int16(min(max(int(v.x), -4*(px+far)), 4*(16*x.mbw+reach-px))),
		int16(min(max(int(v.y), -4*(py+far)), 4*(16*x.mbh+reach-py)))}
}

// at finds the samples of a reference for the macroblock moved by v, or fills
// tmp with them. The vector must be within limitMV for the partition.
func (x *encWorker) at(r *surface, p part, v mv) ([]uint8, int) {
	o := r.zero + (16*x.mby+int(v.y)>>2)*r.line + 16*x.mbx + int(v.x)>>2
	q := &quarterAt[int(v.y)&3<<2|int(v.x)&3]
	a := r.luma[q.a&3][o+int(q.belowA)*r.line:]
	if !q.both {
		return a, r.line
	}
	b := r.luma[q.b&3][o+int(q.right)+int(q.belowB)*r.line:]
	for y := p.y; y < p.y+p.h; y++ {
		x.k.average((*rows)(x.tmp[128*y:]), a[8*y*r.line:], r.line, b[8*y*r.line:], r.line)
	}
	return x.tmp[:], 16
}

// sad compares a partition with a reference at a whole position.
func (x *encWorker) sad(r *surface, p part, vx, vy int) int32 {
	o := r.zero + (16*x.mby+vy)*r.line + 16*x.mbx + vx
	s := int32(0)
	for y := p.y; y < p.y+p.h; y++ {
		l, t := x.k.sad((*rows)(x.srcY[128*y:]), r.luma[0][o+8*y*r.line:], r.line)
		if p.x == 0 {
			s += l
		}
		if p.x+p.w == 2 {
			s += t
		}
	}
	return s
}

func (x *encWorker) satd(p part, a []uint8, stride int) int32 {
	s := int32(0)
	for y := p.y; y < p.y+p.h; y++ {
		l, t := x.k.satd((*rows)(x.srcY[128*y:]), a[8*y*stride:], stride)
		if p.x == 0 {
			s += l
		}
		if p.x+p.w == 2 {
			s += t
		}
	}
	return s
}

func (x *encWorker) costMV(v, pred mv) int32 {
	return (x.lambda*(look.BitsMV(int32(v.x)-int32(pred.x))+look.BitsMV(int32(v.y)-int32(pred.y))) + 2048) >> 12
}

// price is the cost of a number of bits.
func (x *encWorker) price(bits int32) int32 { return (x.lambda*bits + 128) >> 8 }

var hexagon = [6][2]int{{-2, 0}, {-1, -2}, {1, -2}, {2, 0}, {1, 2}, {-1, 2}}
var square = [8][2]int{{0, -1}, {-1, 0}, {1, 0}, {0, 1}, {-1, -1}, {1, -1}, {-1, 1}, {1, 1}}

// search finds a vector for a partition. The first candidate is the prediction.
// The returned cost has the bits of the vector, but not of the reference. It is
// very large if the reference is much worse than another.
func (x *encWorker) search(r *surface, p part, pred mv, candidates []mv) (mv, int32) {
	px, py := 16*x.mbx+8*p.x, 16*x.mby+8*p.y
	const far = border - reach
	loX, hiX := max(-px-far, -2000), min(16*x.mbw+reach-px, 2000)
	loY, hiY := max(-py-far, -500), min(16*x.mbh+reach-py, maxDown)
	if hiY == maxDown {
		hiY-- // room for the fraction
	}
	cost := func(vx, vy int) int32 {
		return x.sad(r, p, vx, vy) + x.costMV(mv{int16(4 * vx), int16(4 * vy)}, pred)
	}
	bx, by, best := 0, 0, int32(1<<30)
	for i := -1; i < len(candidates); i++ {
		v := pred
		if i >= 0 {
			v = candidates[i]
		}
		vx, vy := min(max((int(v.x)+2)>>2, loX), hiX), min(max((int(v.y)+2)>>2, loY), hiY)
		if i >= 0 && vx == bx && vy == by {
			continue
		}
		if c := cost(vx, vy); c < best {
			bx, by, best = vx, vy, c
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
	if !x.tune.thorough {
		// Another reference that is this much better already stays ahead.
		if x.whole != 0 && best > x.whole+x.whole>>4 {
			return mv{int16(4 * bx), int16(4 * by)}, 1 << 29
		}
		if x.whole == 0 || best < x.whole {
			x.whole = best
		}
	}
	return x.refine(r, p, mv{int16(4 * bx), int16(4 * by)}, pred, x.tune.half, x.tune.quarter)
}

// refine moves a vector by halves and quarters.
func (x *encWorker) refine(r *surface, p part, v, pred mv, half, quarter int) (mv, int32) {
	cost := func(v mv) int32 {
		a, stride := x.at(r, p, v)
		return x.satd(p, a, stride) + x.costMV(v, pred)
	}
	best := cost(v)
	low := int16(4 * maxDown)
	try := func(step int16, n int) {
		last := -1
		for range n {
			c, dir := v, -1
			for i := range 4 {
				if last >= 0 && i == 3-last {
					continue // where it came from
				}
				u := mv{c.x + int16(square[i][0])*step, c.y + int16(square[i][1])*step}
				if u.y > low || x.limitMV(p, u) != u {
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
	if v.x&1|v.y&1 == 0 {
		try(2, half)
	}
	try(1, quarter)
	return v, best
}

// predictLuma writes the prediction of a partition to dst.
func (x *encWorker) predictLuma(dst *[256]uint8, r *surface, p part, v mv) {
	v = x.limitMV(p, v)
	a, stride := x.at(r, p, v)
	for y := p.y; y < p.y+p.h; y++ {
		if p.w == 2 {
			x.k.load((*rows)(dst[128*y:]), a[8*y*stride:], stride)
			continue
		}
		for j := range 8 {
			o := 128*y + 16*j + 8*p.x
			*(*[8]uint8)(dst[o:]) = *(*[8]uint8)(a[(8*y+j)*stride+8*p.x:])
		}
	}
}

func (x *encWorker) predictChroma(dst *[128]uint8, r *surface, p part, v mv) {
	v = x.limitMV(p, v)
	o := r.zeroC + (8*x.mby+4*p.y+int(v.y)>>3)*r.lineC + 8*x.mbx + 4*p.x + int(v.x)>>3
	for i := range 2 {
		x.rec.kernels.chroma(dst[64*p.y+4*p.x+8*i:], 16, r.chroma[i][o:], r.lineC, 4*p.w, 4*p.h, int(v.x)&7, int(v.y)&7)
	}
}

// predictBoth predicts luma and chroma with one or two references.
func (x *encWorker) predictBoth(y *[256]uint8, c *[128]uint8, p part, lists uint8, refs [2]int8, v [2]mv) {
	if lists != 3 {
		l := int(lists >> 1)
		r := x.refs[l][refs[l]]
		x.predictLuma(y, r, p, v[l])
		x.predictChroma(c, r, p, v[l])
		return
	}
	for l := range 2 {
		x.predictLuma(&x.twoY[l], x.refs[l][refs[l]], p, v[l])
		x.predictChroma(&x.twoC[l], x.refs[l][refs[l]], p, v[l])
	}
	m := &x.work.src8
	for j := p.y; j < p.y+p.h; j++ {
		x.k.average(m, x.twoY[0][128*j:], 16, x.twoY[1][128*j:], 16)
		copyPart((*rows)(y[128*j:]), m, 0, 8, 8*p.x, 8*p.w)
	}
	x.k.average(m, x.twoC[0][:], 16, x.twoC[1][:], 16)
	copyPart(c, m, 4*p.y, 4*p.h, 4*p.x, 4*p.w)
	copyPart(c, m, 4*p.y, 4*p.h, 8+4*p.x, 4*p.w)
}

// copyPart copies w columns of n rows. The width is 4, 8 or 16.
func copyPart(dst, src *rows, from, n, x, w int) {
	for y := from; y < from+n; y++ {
		o := 16*y + x
		switch w {
		case 16:
			*(*[16]uint8)(dst[o:]) = *(*[16]uint8)(src[o:])
		case 8:
			*(*[8]uint8)(dst[o:]) = *(*[8]uint8)(src[o:])
		default:
			binary.LittleEndian.PutUint32(dst[o:], binary.LittleEndian.Uint32(src[o:]))
		}
	}
}
