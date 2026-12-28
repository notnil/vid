package vp9

import (
	"image"
	"sync/atomic"

	"github.com/notnil/vid"
	"github.com/notnil/vid/internal/mem"
	"github.com/notnil/vid/internal/par"
)

// Vector code may read this far past the end of a plane.
const margin = 64

// Vector code may write this far to the right of a block.
const slack = 32

// sample is how the samples of a picture are stored.
type sample interface{ uint8 | uint16 }

// picture is a decoded picture. Its planes hold whole blocks of 64 samples.
type picture struct {
	w, h int // of the visible part
	format
	p8     [3][]uint8  // samples of 8 bits
	p16    [3][]uint16 // or of more
	stride [3]int
	rows   [3]int

	// motion is that of units of 8x8 samples; nil if nothing moves. It is
	// complete once parsed is closed.
	motion []motion
	parsed chan struct{}

	key      bool
	damaged  atomic.Bool
	done     chan struct{}
	users    atomic.Int32
	par.Gate // rows of luma that are final, chroma included
}

var motionPool mem.Pool[motion]

func newPicture(w, h int, f format, moves bool) *picture {
	p := &picture{w: w, h: h, format: f, done: make(chan struct{}), parsed: make(chan struct{})}
	aw, ah := (w+63)&^63, (h+63)&^63
	for c := range 3 {
		if c > 0 {
			aw, ah = (w+63)&^63>>f.ssx, (h+63)&^63>>f.ssy
		}
		aw += slack
		p.stride[c], p.rows[c] = aw, ah
		if f.depth > 8 {
			p.p16[c] = mem.Uint16.Get(aw*ah + margin)
		} else {
			p.p8[c] = mem.Bytes.Get(aw*ah + margin)
		}
	}
	if moves {
		p.motion = motionPool.Get((w + 7) >> 3 * ((h + 7) >> 3))
	}
	p.Open()
	p.users.Store(1)
	return p
}

func (p *picture) retain() { p.users.Add(1) }

func (p *picture) release() {
	if p.users.Add(-1) != 0 {
		return
	}
	for c := range 3 {
		mem.Bytes.Put(p.p8[c])
		mem.Uint16.Put(p.p16[c])
		p.p8[c], p.p16[c] = nil, nil
	}
	motionPool.Put(p.motion)
	p.motion = nil
}

func (p *picture) image() image.Image {
	ratio := [2][2]image.YCbCrSubsampleRatio{
		{image.YCbCrSubsampleRatio444, image.YCbCrSubsampleRatio440},
		{image.YCbCrSubsampleRatio422, image.YCbCrSubsampleRatio420},
	}[p.ssx][p.ssy]
	r := image.Rect(0, 0, p.w, p.h)
	if p.depth > 8 {
		return &vid.YCbCr16{Y: p.p16[0], Cb: p.p16[1], Cr: p.p16[2], YStride: p.stride[0], CStride: p.stride[1],
			SubsampleRatio: ratio, Rect: r, Depth: p.depth}
	}
	return &image.YCbCr{Y: p.p8[0], Cb: p.p8[1], Cr: p.p8[2], YStride: p.stride[0], CStride: p.stride[1],
		SubsampleRatio: ratio, Rect: r}
}

// segmentMap has the segment of each unit of 8x8 samples. It is complete once
// done is closed.
type segmentMap struct {
	of    []uint8
	users atomic.Int32
	done  chan struct{}
}

func newSegmentMap(n int) *segmentMap {
	s := &segmentMap{of: mem.Bytes.Get(n), done: make(chan struct{})}
	s.users.Store(1)
	return s
}

func (s *segmentMap) release() {
	if s.users.Add(-1) == 0 {
		mem.Bytes.Put(s.of)
		s.of = nil
	}
}

// saved is a set of probabilities. It is complete once done is closed.
type saved struct {
	probs
	done chan struct{}
}
