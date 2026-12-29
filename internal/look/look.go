// Package look analyzes frames before an encoder codes them. It decides which
// kinds of pictures they become and how to spread quality, by motion search at
// half the size. The encoders of all codecs share it.
package look

import (
	"math"
	"math/bits"
	"sync/atomic"
	"time"

	"github.com/notnil/vid/internal/mem"
)

// lowres is a frame at half the size, and what motion search at that size
// says about it. A block of 8x8 samples stands for a block.
type lowres struct {
	users  atomic.Int32
	ready  chan struct{} // closed once the samples are there
	done   chan struct{} // closed once all is there
	pixels []uint8
	stride int
	zero   int
	w, h   int // in blocks

	intra      []uint16 // cost of intra prediction
	intraSum   int64    // of all blocks, adjusted for the quantizer
	intraPlain int64
	adjust     []float32 // change of QP by the texture
	scale      []float32 // of costs, by that change
	tree       []float32 // what later frames take from each block

	// Motion from earlier frames and from later ones, by distance less one.
	from [2][]motion
	// Cost with both, by the distances.
	both map[[2]int]*pairCost
}

type motion struct {
	MVs   []MV // in quarter samples of the full size
	cost  []uint16
	sum   int64 // of all blocks, adjusted for the quantizer
	plain int64
}

// pairCost has the lower ones of the costs of a B frame.
type pairCost struct {
	cost []uint16
	use  []uint8 // lists
	sum  int64
}

// MaxDown is how far below its place a block may point, in samples. Encoders
// work on several frames at once, and one can only use the finished rows of
// another.
const MaxDown = 64

const lowBorder = 24

var (
	costPool  mem.Pool[uint16]
	mvPool    mem.Pool[MV]
	floatPool mem.Pool[float32]
)

func (l *lowres) release() {
	if l == nil || l.users.Add(-1) != 0 {
		return
	}
	mem.Bytes.Put(l.pixels)
	costPool.Put(l.intra)
	floatPool.Put(l.adjust)
	floatPool.Put(l.scale)
	floatPool.Put(l.tree)
	for _, from := range l.from {
		for _, m := range from {
			mvPool.Put(m.MVs)
			costPool.Put(m.cost)
		}
	}
	for _, p := range l.both {
		costPool.Put(p.cost)
		mem.Bytes.Put(p.use)
	}
	l.pixels, l.intra, l.adjust, l.scale, l.tree, l.from, l.both = nil, nil, nil, nil, nil, [2][]motion{}, nil
}

// Hints returns the motion of each block of 16x16 samples from the frame at a
// distance before it, or after it for list 1. It returns nil if that is not
// known.
func (f *Frame) Hints(list, distance int) []MV {
	if distance < 1 || distance > len(f.look.from[list]) {
		return nil
	}
	return f.look.from[list][distance-1].MVs
}

// Options tell a Lookahead what the encoder does.
type Options struct {
	Workers     int
	BFrames     int // the largest number in a row
	Ahead       int // frames to see before a decision
	KeyInterval int

	// Long is the length of groups that begin with their last frame, for
	// formats that can send it ahead of time without showing it. The others
	// refer to it. There are no B frames then.
	Long int
	// Loose is how many frames shorter, at most and plus one, they may be.
	Loose int
	// Around is how many frames After returns.
	Around int

	// Tree is how much to lower the quantizer where later frames profit.
	Tree float32
	// Spread, if it is not zero, is how much the quantizer follows the texture
	// compared to the rest of the frame. It follows the texture alone
	// otherwise.
	Spread float64
}

// Lookahead decides about frames in the order in which they are shown.
type Lookahead struct {
	o      Options
	k      Kernels
	count  int // frames so far, with their times
	first  time.Duration
	last   time.Duration
	recent []*Frame // the last frames that came in, the newest at the end
	queue  []*Frame
	anchor *Frame // the last frame before the queue that is not a B frame
	since  int    // frames since the last key frame
	slots  chan struct{}
	reach  int
	after  []*Frame
}

// After returns some of the frames that follow the group that Next returned,
// if there is no cut in between.
func (l *Lookahead) After() []*Frame { return l.after }

// Init prepares a Lookahead for its first frame.
func (l *Lookahead) Init(o Options) {
	l.o = o
	l.k = NewKernels()
	l.reach = o.BFrames + 1
	if o.Workers > 1 {
		l.slots = make(chan struct{}, o.Workers)
	}
}

// Reset forgets the frames so far, once Next has returned them all.
func (l *Lookahead) Reset() {
	for _, f := range l.recent {
		f.look.release()
	}
	l.recent = nil
	if l.anchor != nil {
		l.anchor.look.release()
		l.anchor = nil
	}
}

// Push adds a frame and starts to analyze it.
func (l *Lookahead) Push(f *Frame) {
	if l.count == 0 {
		l.first = f.PTS
	}
	l.last = f.PTS
	f.Number = l.count
	l.count++
	x := &lowres{w: f.W, h: f.H, ready: make(chan struct{}), done: make(chan struct{})}
	x.users.Store(1)
	f.look, f.Tree = x, l.o.Tree
	n := min(l.reach, len(l.recent))
	past := make([]*lowres, n) // nearest first
	for i := range past {
		past[i] = l.recent[len(l.recent)-1-i].look
		past[i].users.Add(1)
	}
	for i := range x.from {
		x.from[i] = make([]motion, l.reach)
	}
	x.users.Add(2) // for the list of recent frames and the analysis
	l.recent = append(l.recent, f)
	if len(l.recent) > l.reach {
		l.recent[0].look.release()
		l.recent = append(l.recent[:0], l.recent[1:]...)
	}
	l.queue = append(l.queue, f)
	search := func() {
		var s lowSearch
		s.k = &l.k
		for i, p := range past {
			x.from[0][i] = s.motion(x, p)
			if i < l.o.BFrames {
				p.from[1][i] = s.motion(p, x)
			}
		}
		close(x.done)
		for _, p := range past {
			p.release()
		}
		x.release()
	}
	spread := l.o.Spread
	if l.slots == nil {
		x.prepare(&l.k, f, spread)
		search()
		return
	}
	go func() {
		l.slots <- struct{}{}
		x.prepare(&l.k, f, spread)
		close(x.ready)
		<-l.slots
		for _, p := range past {
			<-p.ready
		}
		l.slots <- struct{}{}
		search()
		<-l.slots
	}()
}

// prepare makes the small picture and the costs that need no other frame.
func (x *lowres) prepare(k *Kernels, f *Frame, spread float64) {
	w, h := 8*x.w, 8*x.h
	x.stride = w + 2*lowBorder
	x.zero = lowBorder*x.stride + lowBorder
	x.pixels = mem.Bytes.Get(x.stride*(h+2*lowBorder) + margin)
	for y := range h {
		o := x.zero + y*x.stride
		k.Shrink(x.pixels[o:][:w], f.Y[2*y*2*w:], f.Y[(2*y+1)*2*w:])
	}
	Extend(x.pixels, x.zero, x.stride, w, lowBorder, 0, h)
	Repeat(x.pixels, x.zero, x.stride, 0, -1, lowBorder)
	Repeat(x.pixels, x.zero, x.stride, h-1, 1, lowBorder)

	n := x.w * x.h
	x.adjust, x.scale, x.tree = floatPool.Get(n), floatPool.Get(n), floatPool.Get(n)
	x.intra = costPool.Get(n)
	x.both = map[[2]int]*pairCost{}
	var both Rows
	for y := range x.h {
		for i := range x.w {
			o := 16*y*2*w + 16*i
			s0, q0 := k.Variance(f.Y[o:], 2*w)
			s1, q1 := k.Variance(f.Y[o+16*w:], 2*w)
			for j := range 8 {
				p := (8*y+j)*w + 8*i
				*(*[8]uint8)(both[16*j:]) = *(*[8]uint8)(f.U[p:])
				*(*[8]uint8)(both[16*j+8:]) = *(*[8]uint8)(f.V[p:])
			}
			c, q := k.Variance(both[:], 16)
			sum := uint64(s0[0]) + uint64(s0[1]) + uint64(s1[0]) + uint64(s1[1])
			square := uint64(q0[0]) + uint64(q0[1]) + uint64(q1[0]) + uint64(q1[1])
			energy := square - sum*sum>>8
			for p := range 2 {
				energy += uint64(q[p]) - uint64(c[p])*uint64(c[p])>>6
			}
			a := float32(textureStrength * (math.Log2(float64(max(energy, 1))) - 14.427))
			x.adjust[y*x.w+i] = a
			x.scale[y*x.w+i] = float32(math.Exp2(float64(-a) / 6))
		}
	}
	if spread > 0 {
		x.even(spread)
	}
	x.intraCosts(k)
}

// even adapts the changes of the quantizer to the range of textures in the
// frame. A frame with similar textures everywhere then has similar quantizers.
func (x *lowres) even(spread float64) {
	sum, square := 0.0, 0.0
	for i, a := range x.adjust {
		e := math.Exp2(float64(a)/textureStrength + 14.427)
		v := math.Pow(e+1, 0.1)
		x.adjust[i] = float32(v)
		sum += v
		square += v * v
	}
	n := float64(len(x.adjust))
	avg := sum / n
	strength := spread * avg / textureShare
	// Part of the level of texture remains, relative to a usual frame.
	const evenAt = 11
	avg -= 0.5 * (square/n - evenAt) / avg
	for i, v := range x.adjust {
		a := strength * (float64(v) - avg)
		x.adjust[i] = float32(a)
		x.scale[i] = float32(math.Exp2(-a / 6))
	}
}

// textureStrength is how much the quantizer follows the texture. Errors are
// less visible where there is a lot of it.
const textureStrength = 1.0397

// textureShare is the part of it that goes into the quantizers.
const textureShare = 0.85

// pairWeight is what a B frame costs relative to a P frame, as its quantizer is
// higher.
const pairWeight = 0.6

// block copies a small block to the left half of the buffer.
func (x *lowres) block(dst *Rows, bx, by int) {
	o := x.zero + 8*by*x.stride + 8*bx
	for y := range 8 {
		*(*[8]uint8)(dst[16*y:]) = *(*[8]uint8)(x.pixels[o+y*x.stride:])
	}
}

func (x *lowres) intraCosts(k *Kernels) {
	var src, a, b Rows
	p, s := x.pixels, x.stride
	for by := range x.h {
		for bx := range x.w {
			o := x.zero + 8*by*s + 8*bx
			// Twice the same block, against two modes at once.
			sum := 0
			right, low := int(p[o-s+7]), int(p[o+7*s-1])
			for y := range 8 {
				v := *(*[8]uint8)(p[o+y*s:])
				*(*[8]uint8)(src[16*y:]), *(*[8]uint8)(src[16*y+8:]) = v, v
				l := p[o+y*s-1]
				*(*[8]uint8)(a[16*y:]) = *(*[8]uint8)(p[o-s:])
				fill(a[16*y+8:][:8], l)
				sum += int(l) + int(p[o-s+y])
			}
			for y := range 8 {
				fill(b[16*y:][:8], uint8((sum+8)>>4))
				for i := range 8 {
					// A slope through the samples around.
					v := (int(p[o-s+i])*(7-y) + low*(y+1) + int(p[o+y*s-1])*(7-i) + right*(i+1) + 8) >> 4
					b[16*y+8+i] = uint8(v)
				}
			}
			c0, c1 := k.SATD(&src, a[:], 16)
			c2, c3 := k.SATD(&src, b[:], 16)
			c := uint16(min(min(c0, c1, c2, c3)+6, 65535))
			at := by*x.w + bx
			x.intra[at] = c
			x.intraPlain += int64(c)
			x.intraSum += int64(float32(c) * x.scale[at])
		}
	}
}

// lowSearch looks for motion in small pictures.
type lowSearch struct {
	k    *Kernels
	src  Rows
	tmp  Rows
	tmp2 Rows
}

// ref returns the samples at a position in halves of the small picture.
func (s *lowSearch) ref(tmp *Rows, r *lowres, bx, by, x, y int) ([]uint8, int) {
	o := r.zero + (8*by+y>>1)*r.stride + 8*bx + x>>1
	if (x|y)&1 == 0 {
		return r.pixels[o:], r.stride
	}
	s.k.Average(tmp, r.pixels[o:], r.stride, r.pixels[o+y&1*r.stride+x&1:], r.stride)
	return tmp[:], 16
}

// motion finds the motion of f from r.
func (s *lowSearch) motion(f, r *lowres) motion {
	n := f.w * f.h
	m := motion{MVs: mvPool.Get(n), cost: costPool.Get(n)}
	for by := range f.h {
		for bx := range f.w {
			i := by*f.w + bx
			f.block(&s.src, bx, by)
			loX, hiX := -8*bx-lowBorder+8, 8*(f.w-bx)+lowBorder-18
			loY, hiY := max(-8*by-lowBorder+8, -100), min(8*(f.h-by)+lowBorder-10, MaxDown/2-2)
			var pred, a, b, c MV
			if bx > 0 {
				a = m.MVs[i-1]
			}
			if by > 0 {
				b = m.MVs[i-f.w]
				if bx+1 < f.w {
					c = m.MVs[i-f.w+1]
				}
			}
			pred = MV{median(a.X, b.X, c.X), median(a.Y, b.Y, c.Y)}
			price := func(x, y int) int32 {
				return (BitsMV(int32(8*x-int(pred.X))) + BitsMV(int32(8*y-int(pred.Y)))) >> 4
			}
			cost := func(x, y int) int32 {
				l, _ := s.k.SAD(&s.src, r.pixels[r.zero+(8*by+y)*r.stride+8*bx+x:], r.stride)
				return l + price(x, y)
			}
			x, y, best := 0, 0, cost(0, 0)
			for _, v := range [4]MV{pred, a, b, c} {
				vx, vy := min(max((int(v.X)+4)>>3, loX), hiX), min(max((int(v.Y)+4)>>3, loY), hiY)
				if vx|vy == 0 || vx == x && vy == y {
					continue
				}
				if k := cost(vx, vy); k < best {
					x, y, best = vx, vy, k
				}
			}
			if best > 16 {
				for range 8 {
					cx, cy := x, y
					for _, h := range square {
						vx, vy := cx+h[0], cy+h[1]
						if vx < loX || vx > hiX || vy < loY || vy > hiY {
							continue
						}
						if k := cost(vx, vy); k < best {
							x, y, best = vx, vy, k
						}
					}
					if x == cx && y == cy {
						break
					}
				}
			}
			// Halves.
			half := func(x, y int) int32 {
				p, stride := s.ref(&s.tmp, r, bx, by, x, y)
				l, _ := s.k.SATD(&s.src, p, stride)
				return l + (BitsMV(int32(4*x-int(pred.X)))+BitsMV(int32(4*y-int(pred.Y))))>>4
			}
			hx, hy := 2*x, 2*y
			best = half(hx, hy)
			if best > 16 {
				for _, h := range square {
					if k := half(2*x+h[0], 2*y+h[1]); k < best {
						hx, hy, best = 2*x+h[0], 2*y+h[1], k
					}
				}
			}
			m.MVs[i] = MV{int16(4 * hx), int16(4 * hy)}
			k := uint16(min(best, 65535))
			m.cost[i] = k
			k = min(k, f.intra[i])
			m.plain += int64(k)
			m.sum += int64(float32(k) * f.scale[i])
		}
	}
	return m
}

// pair returns the cost of f between references at the distances d0 before
// and d1 after it.
func (l *Lookahead) pair(f, before, after *lowres, d0, d1 int) *pairCost {
	key := [2]int{d0, d1}
	if p := f.both[key]; p != nil {
		return p
	}
	n := f.w * f.h
	p := &pairCost{cost: costPool.Get(n), use: mem.Bytes.Get(n)}
	a, b := &f.from[0][d0-1], &f.from[1][d1-1]
	s := lowSearch{k: &l.k}
	var m Rows
	for by := range f.h {
		for bx := range f.w {
			i := by*f.w + bx
			c, use := a.cost[i], uint8(1)
			if b.cost[i] < c {
				c, use = b.cost[i], 2
			}
			if c > 16 {
				f.block(&s.src, bx, by)
				p0, s0 := s.ref(&s.tmp, before, bx, by, int(a.MVs[i].X)/4, int(a.MVs[i].Y)/4)
				p1, s1 := s.ref(&s.tmp2, after, bx, by, int(b.MVs[i].X)/4, int(b.MVs[i].Y)/4)
				l.k.Average(&m, p0, s0, p1, s1)
				v, _ := l.k.SATD(&s.src, m[:], 16)
				if v += 4; v < int32(c) {
					c, use = uint16(v), 3
				}
			}
			if f.intra[i] < c {
				c, use = f.intra[i], 0
			}
			p.cost[i], p.use[i] = c, use
			p.sum += int64(float32(c) * f.scale[i])
		}
	}
	f.both[key] = p
	return p
}

// Next returns the frames to encode, in that order, or nil if it needs to see
// more of them first.
func (l *Lookahead) Next(flush bool) []*Frame {
	if len(l.queue) == 0 || !flush && len(l.queue) <= l.o.Ahead {
		return nil
	}
	for _, f := range l.queue {
		<-f.look.done
	}
	key := l.o.KeyInterval
	first := l.queue[0]
	if l.anchor == nil || first.Force || l.since >= key || l.cut(first, l.anchor, 1) {
		first.Kind, first.Key, first.Refer = KindI, true, true
		l.since = 1
		l.settle(1)
		l.plan(first, nil)
		return []*Frame{first}
	}
	// Groups that end with a P frame, over all that is known.
	limit := min(len(l.queue), key-l.since)
	for i := 1; i < limit; i++ {
		if l.queue[i].Force || l.cut(l.queue[i], l.queue[i-1], 1) {
			limit = i
			break
		}
	}
	if l.o.Long > 1 {
		return l.long(limit, flush || limit < len(l.queue))
	}
	n := l.group(limit)
	g := l.queue[:n:n]
	l.since += n
	prev := l.anchor
	last := g[n-1]
	last.Kind, last.Refer = KindP, true
	out := []*Frame{last}
	middle := -1
	if n > 2 {
		middle = (n - 1) / 2
		g[middle].Kind, g[middle].Refer = KindB, true
		out = append(out, g[middle])
	}
	for i, f := range g[:n-1] {
		if i != middle {
			f.Kind = KindB
			out = append(out, f)
		}
	}
	prev.look.users.Add(1)
	l.settle(n)
	l.plan(prev, g)
	prev.look.release()
	return out
}

// long returns a group of up to n frames whose last one comes first. If there
// are only n until a key frame or the end, the groups up to there get about the
// same length.
func (l *Lookahead) long(n int, all bool) []*Frame {
	if count := (n + l.o.Long - 1) / l.o.Long; all {
		n = (n + count - 1) / count
	}
	n = l.end(min(n, l.o.Long))
	g := l.queue[:n:n]
	l.since += n
	for _, f := range g {
		f.Kind, f.Refer = KindP, true
	}
	prev := l.anchor
	prev.look.users.Add(1)
	l.settle(n)
	l.plan(prev, g)
	prev.look.release()
	if n > 1 {
		g[n-1].Early = true
	}
	// Frames that go on from the last one without a cut help to filter it.
	l.after = l.after[:0]
	for i, f := range l.queue {
		before := g[n-1]
		if i > 0 {
			before = l.queue[i-1]
		}
		if f.Force || l.cut(f, before, 1) || i == l.o.Around {
			break
		}
		l.after = append(l.after, f)
	}
	return append([]*Frame{g[n-1]}, g[:n-1]...)
}

// end returns the length of a group of up to n frames. Many frames refer to the
// last one, so it should not be one that differs from those next to it.
func (l *Lookahead) end(n int) int {
	if l.o.Loose < 2 {
		return n
	}
	best, at := math.Inf(1), n
	for i := n; i > n-l.o.Loose && i > n/2; i-- {
		cost := float64(l.queue[i-1].look.from[0][0].plain)
		if i < len(l.queue) {
			cost += float64(l.queue[i].look.from[0][0].plain)
		} else {
			cost *= 2
		}
		if cost *= 1 + looseBias*float64(n-i); cost < best {
			best, at = cost, i
		}
	}
	return at
}

const looseBias = 0.02

// settle removes frames from the queue. The last one is the next anchor.
func (l *Lookahead) settle(n int) {
	if l.anchor != nil {
		l.anchor.look.release()
	}
	l.anchor = l.queue[n-1]
	l.anchor.look.users.Add(1)
	l.queue = append(l.queue[:0:0], l.queue[n:]...)
}

// cut reports if a new scene starts at f, which is d frames after the other
// one.
func (l *Lookahead) cut(f, before *Frame, d int) bool {
	inter, intra := f.look.from[0][d-1].plain, f.look.intraPlain
	// Right after a key frame it takes more to start another.
	since, key := float64(f.Number-before.Number+l.since), float64(l.o.KeyInterval)
	bias, few := 0.1, max(key/10, 1)
	if since < few {
		bias = max(bias*since/few, 0.025)
	} else if key > few {
		bias += 0.3 * (since - few) / (key - few)
	}
	return float64(inter) >= (1-bias)*float64(intra)
}

// group chooses the length of the next group among the first n frames of the
// queue: the first step of the cheapest way through all of them.
func (l *Lookahead) group(n int) int {
	most := min(l.reach, n)
	if most == 1 {
		return 1
	}
	n = min(n, 4*l.reach)
	at := func(i int) *lowres {
		if i < 0 {
			return l.anchor.look
		}
		return l.queue[i].look
	}
	best, step := make([]int64, n+1), make([]int, n+1)
	for i := 1; i <= n; i++ {
		best[i] = math.MaxInt64
		for k := 1; k <= min(l.reach, i); k++ {
			from := i - k - 1 // index of the anchor
			sum := best[i-k] + at(i - 1).from[0][k-1].sum
			for b := 1; b < k; b++ {
				sum += int64(pairWeight * float64(l.pair(at(from+b), at(from), at(i-1), b, k-b).sum))
			}
			if sum < best[i] {
				best[i], step[i] = sum, k
			}
		}
	}
	i := n
	for i-step[i] > 0 {
		i -= step[i]
	}
	return i
}

// plan sets the quantizers of the blocks of frames that are about to be
// encoded: lower ones where later frames refer to them.
func (l *Lookahead) plan(prev *Frame, group []*Frame) {
	frames := append([]*Frame{prev}, group...)
	have := len(frames)
	frames = append(frames, l.queue...)
	limit := len(frames)
	for i := have; i < limit; i++ {
		if frames[i].Force || l.cut(frames[i], frames[i-1], 1) {
			limit = i
		}
	}
	for _, f := range frames[:limit] {
		clear(f.look.tree)
	}
	// Groups after the ones that are decided have the usual length.
	ends := []int{0}
	if l.o.Long > 1 {
		// Each frame follows the one before.
		for i := 1; i < have; i++ {
			ends = append(ends, i)
		}
	} else if have > 1 {
		ends = append(ends, have-1)
	}
	for i := have - 1; i < limit-1; {
		i = min(i+l.reach, limit-1)
		ends = append(ends, i)
	}
	for g := len(ends) - 1; g > 0; g-- {
		from, to := ends[g-1], ends[g]
		a, b := frames[from].look, frames[to].look
		n := to - from
		middle := 0
		if n > 2 {
			middle = from + 1 + (n-1)/2
		}
		for i := from + 1; i < to; i++ {
			if i == middle {
				continue
			}
			// The nearest references.
			lo, hi := from, to
			if middle > 0 && i < middle {
				hi = middle
			} else if middle > 0 {
				lo = middle
			}
			p := l.pair(frames[i].look, frames[lo].look, frames[hi].look, i-lo, hi-i)
			frames[i].look.share(p.cost, p.use, frames[lo].look, frames[hi].look, i-lo, hi-i, false)
		}
		if middle > 0 {
			f := frames[middle].look
			p := l.pair(f, a, b, middle-from, to-middle)
			f.share(p.cost, p.use, a, b, middle-from, to-middle, true)
		}
		b.share(b.from[0][n-1].cost, nil, a, nil, n, 0, true)
	}
}

// share passes the value of a frame on to its references.
func (x *lowres) share(cost []uint16, use []uint8, before, after *lowres, d0, d1 int, refer bool) {
	refs := [2]*lowres{before, after}
	dist := [2]int{d0, d1}
	for i, c := range cost {
		intra := x.intra[i]
		if c >= intra {
			continue
		}
		value := float32(intra) * x.scale[i]
		if refer {
			value += x.tree[i]
		}
		value *= float32(intra-c) / float32(intra)
		u := uint8(1)
		if use != nil {
			u = use[i]
		}
		if u == 3 {
			value /= 2
		}
		bx, by := i%x.w, i/x.w
		for l, r := range refs {
			if u>>l&1 == 0 {
				continue
			}
			v := x.from[l][dist[l]-1].MVs[i]
			// Where the block comes from, in 1/64 blocks.
			px, py := 64*bx+int(v.X), 64*by+int(v.Y)
			qx, qy := px>>6, py>>6
			fx, fy := float32(px&63)/64, float32(py&63)/64
			put := func(qx, qy int, s float32) {
				if s > 0 && qx >= 0 && qx < x.w && qy >= 0 && qy < x.h {
					r.tree[qy*x.w+qx] += s * value
				}
			}
			put(qx, qy, (1-fx)*(1-fy))
			put(qx+1, qy, fx*(1-fy))
			put(qx, qy+1, (1-fx)*fy)
			put(qx+1, qy+1, fx*fy)
		}
	}
}

// Quantizers returns the quantizer of each block of 16x16 samples, around qp
// and between 1 and 51, on the scale of H.264. It comes from mem.Int8.
func (f *Frame) Quantizers(qp float64) []int8 {
	x := f.look
	q := mem.Int8.Get(x.w * x.h)
	for i := range q {
		v := float32(qp) + textureShare*x.adjust[i]
		if x.tree[i] > 0 {
			own := float32(x.intra[i]) * x.scale[i]
			v -= f.Tree * log2(1+x.tree[i]/own)
		}
		q[i] = int8(min(max(int(v+100.5)-100, 1), 51))
	}
	return q
}

// log2 is good to about 0.01.
func log2(v float32) float32 {
	b := math.Float32bits(v)
	e := int(b>>23) - 127
	m := math.Float32frombits(b&(1<<23-1) | 127<<23)
	return float32(e) + (-0.33582878*m+2)*m - 1.65871022
}

func abs(v int32) int32 { return max(v, -v) }

func median(a, b, c int16) int16 { return max(min(a, b), min(max(a, b), c)) }

// BitsMV estimates the bits of a vector difference, in 1/16.
func BitsMV(d int32) int32 {
	d = abs(d)
	if d == 0 {
		return 12
	}
	n := bits.Len32(uint32(d))
	// Between powers of two, interpolate the logarithm.
	return int32(40+32*(n-1)) + (d<<5>>(n-1) - 32)
}

var square = [4][2]int{{0, -1}, {-1, 0}, {1, 0}, {0, 1}}
