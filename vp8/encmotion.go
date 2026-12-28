package vp8

import (
	"github.com/notnil/vid/internal/look"
	"github.com/notnil/vid/internal/mem"
	"github.com/notnil/vid/internal/pel"
)

// Reference pictures have this many samples around them, copies of the nearest
// ones. The filters for half positions reach a few samples over the edge, so
// only the outer ones are plain copies there.
const (
	border = 80
	reach  = 16
)

// surface is a picture that the encoder made. It is what the decoder will
// have, with the planes for motion search.
type surface struct {
	picture
	luma   [4][]uint8 // whole, right, below, both; with the border
	zero   int        // index of the first sample of the picture in them
	line   int        // stride of luma
	number int        // of the frame
}

func newSurface(mbw, mbh int) *surface {
	s := &surface{}
	w, h := 16*mbw, 16*mbh
	s.w, s.h = w, h
	s.line = w + 2*border
	s.zero = border*s.line + border
	for i := range s.luma {
		s.luma[i] = mem.Bytes.Get(s.line*(h+2*border) + margin)
	}
	s.stride = [3]int{s.line, w / 2, w / 2}
	s.rows = [3]int{h, h / 2, h / 2}
	s.pix[0] = s.luma[0][s.zero:]
	for c := 1; c < 3; c++ {
		s.pix[c] = mem.Bytes.Get(w/2*h/2 + margin)
	}
	s.Open()
	s.Advance(1 << 30)
	s.users.Store(1)
	return s
}

func (s *surface) release() {
	if s == nil || s.users.Add(-1) != 0 {
		return
	}
	for i := range s.luma {
		mem.Bytes.Put(s.luma[i])
	}
	mem.Bytes.Put(s.pix[1])
	mem.Bytes.Put(s.pix[2])
	*s = surface{}
}

// surround copies the edges of the picture to the border.
func (s *surface) surround() {
	look.Extend(s.luma[0], s.zero, s.line, s.w, border, 0, s.h)
	look.Repeat(s.luma[0], s.zero, s.line, 0, -1, border)
	look.Repeat(s.luma[0], s.zero, s.line, s.h-1, 1, border)
}

// half makes rows of the planes for half positions. They begin at -reach and
// are an even number.
func (s *surface) half(from, to int) {
	t := &sixTap[4]
	w := s.w + 2*reach
	o := s.zero + from*s.line - reach
	for x := 0; x < w; x += 16 {
		// The rows above and below are only there for the filter that follows.
		filterAcross(s.luma[1][o+x:], s.line, s.luma[0], o+x, s.line, to-from, t)
		filterDown(s.luma[2][o+x:], s.line, s.luma[0], o+x, s.line, to-from, t)
	}
}

// both makes rows of the plane for the positions between four samples, from
// the one between two.
func (s *surface) both(from, to int) {
	o := s.zero + from*s.line - reach
	for x := 0; x < s.w+2*reach; x += 16 {
		filterDown(s.luma[3][o+x:], s.line, s.luma[1], o+x, s.line, to-from, &sixTap[4])
	}
}

// finish extends the planes for half positions.
func (s *surface) finish() {
	for _, p := range s.luma[1:] {
		look.Extend(p, s.zero-reach, s.line, s.w+2*reach, border-reach, -reach, s.h+reach)
		look.Repeat(p, s.zero, s.line, -reach, -1, border-reach)
		look.Repeat(p, s.zero, s.line, s.h+reach-1, 1, border-reach)
	}
}

// quarterAt says where to find an estimate for the samples at a quarter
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

// area is a block of luma samples in the picture.
type area struct{ x, y, w, h int }

// limitMV keeps a block close enough to the picture for the samples around it.
// Beyond that all samples are the same, so the prediction does not change.
func (x *encWorker) limitMV(b area, v mv) mv {
	const far = border - reach - 4
	return mv{int16(min(max(int(v.x), -4*(b.x+min(b.w+8, far))), 4*(16*x.mbw+8-b.x))),
		int16(min(max(int(v.y), -4*(b.y+min(b.h+8, far))), 4*(16*x.mbh+8-b.y)))}
}

// at finds samples close to the prediction from a reference, or fills tmp with
// them. The vector must be within limitMV.
func (x *encWorker) at(tmp *[256]uint8, r *surface, b area, v mv) ([]uint8, int) {
	o := r.zero + (b.y+int(v.y)>>2)*r.line + b.x + int(v.x)>>2
	q := &quarterAt[int(v.y)&3<<2|int(v.x)&3]
	p := r.luma[q.a&3][o+int(q.belowA)*r.line:]
	if !q.both {
		return p, r.line
	}
	s := r.luma[q.b&3][o+int(q.right)+int(q.belowB)*r.line:]
	if b.w == 4 {
		for y := range b.h {
			d, e, f := (*[4]uint8)(tmp[16*y:]), (*[4]uint8)(p[y*r.line:]), (*[4]uint8)(s[y*r.line:])
			for i := range d {
				d[i] = uint8((int(e[i]) + int(f[i]) + 1) >> 1)
			}
		}
		return tmp[:], 16
	}
	x.k.Average(tmp[:], 16, p, r.line, s, r.line, b.w, b.h)
	return tmp[:], 16
}

// source returns the samples to encode at a block.
func (x *encWorker) source(b area) []uint8 {
	return x.srcY[b.y&15*16+b.x&15:]
}

// price is what a cost in 1/256 bits is worth in sums of differences.
func (x *encWorker) worth(bits int) int32 { return int32((int64(x.sc.sad)*int64(bits) + 1<<15) >> 16) }

func (x *encWorker) costMV(v, pred mv) int32 { return x.worth(x.price.of(v, pred)) }

var hexagon = [6][2]int{{-2, 0}, {-1, -2}, {1, -2}, {2, 0}, {1, 2}, {-1, 2}}
var square = [8][2]int{{0, -1}, {-1, 0}, {1, 0}, {0, 1}, {-1, -1}, {1, -1}, {-1, 1}, {1, 1}}

// search finds a vector for a block, starting from the candidates. The
// returned cost has the bits of the vector.
func (x *encWorker) search(r *surface, b area, pred mv, candidates []mv, span int) (mv, int32) {
	lo, hi := x.limitMV(b, mv{-32768, -32768}), x.limitMV(b, mv{32767, 32767})
	// Vectors may only be this far from their prediction.
	loX, hiX := max(int(lo.x), int(pred.x)-maxMV+3)>>2+1, min(int(hi.x), int(pred.x)+maxMV-3)>>2
	loY, hiY := max(int(lo.y), int(pred.y)-maxMV+3)>>2+1, min(int(hi.y), int(pred.y)+maxMV-3)>>2
	src := x.source(b)
	base := r.zero + b.y*r.line + b.x
	whole := r.luma[0]
	cost := func(vx, vy int) int32 {
		return x.k.SAD(src, 16, whole[base+vy*r.line+vx:], r.line, b.w, b.h) + x.costMV(mv{int16(4 * vx), int16(4 * vy)}, pred)
	}
	bx, by, best := 0, 0, int32(1<<30)
	var tried [16][2]int
	n := 0
	for i := -1; i < len(candidates) && n < len(tried); i++ {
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
	inside := func(vx, vy int) bool { return vx >= loX && vx <= hiX && vy >= loY && vy <= hiY }
	last := -1
	for range span {
		dir := -1
		cx, cy := bx, by
		for i, h := range hexagon {
			if last >= 0 && (i-last+6)%6 > 1 && (i-last+6)%6 < 5 {
				continue // tried before
			}
			if vx, vy := cx+h[0], cy+h[1]; inside(vx, vy) {
				if c := cost(vx, vy); c < best {
					bx, by, best, dir = vx, vy, c, i
				}
			}
		}
		if dir < 0 {
			break
		}
		last = dir
	}
	cx, cy := bx, by
	for _, h := range square {
		if vx, vy := cx+h[0], cy+h[1]; inside(vx, vy) {
			if c := cost(vx, vy); c < best {
				bx, by, best = vx, vy, c
			}
		}
	}
	return x.refine(r, b, mv{int16(4 * bx), int16(4 * by)}, pred, x.tune.half, x.tune.quarter)
}

// refine moves a vector by halves and quarters.
func (x *encWorker) refine(r *surface, b area, v, pred mv, half, quarter int) (mv, int32) {
	src := x.source(b)
	cost := func(v mv) int32 {
		p, stride := x.at(&x.view, r, b, v)
		return x.k.SATD(src, 16, p, stride, b.w, b.h) + x.costMV(v, pred)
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
				if x.limitMV(b, u) != u || max(u.x-pred.x, pred.x-u.x, u.y-pred.y, pred.y-u.y) > maxMV {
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
func (x *encWorker) compare(r *surface, b area, v mv) int32 {
	p, stride := x.at(&x.view, r, b, x.limitMV(b, v))
	return x.k.SATD(x.source(b), 16, p, stride, b.w, b.h)
}

var kernels = pel.New()
