package h265

import (
	"sync/atomic"

	"github.com/notnil/vid/internal/look"
	"github.com/notnil/vid/internal/mem"
)

// Reference pictures have this many samples around them, copies of the nearest
// ones. Only the outer ones are plain copies for the planes of half positions:
// the filters reach a few samples over the edge.
const (
	border = 80
	reach  = 8
)

// surface is a picture that the encoder made, with the planes for motion
// search. It is what the decoder will have.
type surface struct {
	*picture
	luma  [4][]uint8 // whole, right, below, both; with the border
	zero  int        // index of the first sample of the picture in them
	line  int        // stride of luma
	known int        // rows of luma that are final
	half  int        // rows with half positions
	users atomic.Int32
}

func newSurface(s *sps, reference bool) *surface {
	p := &picture{sps: s, done: make(chan struct{})}
	p.cond.L = &p.mu
	x := &surface{picture: p}
	x.line = s.w + 2*border
	x.zero = border*x.line + border
	planes := 4
	if !reference {
		planes = 1
	}
	for i := range planes {
		x.luma[i] = mem.Bytes.Get(x.line*(s.h+2*border) + margin)
	}
	p.p8[0], p.stride[0] = x.luma[0][x.zero:], x.line
	for i := 1; i < 3; i++ {
		p.stride[i] = s.w / 2
		p.p8[i] = mem.Bytes.Get(s.w/2*s.h/2 + margin)
	}
	p.motion = keptPool.Get(((s.w + 15) >> 4) * ((s.h + 15) >> 4))
	x.users.Store(1)
	return x
}

func (x *surface) retain() { x.users.Add(1) }

func (x *surface) release() {
	if x.users.Add(-1) != 0 {
		return
	}
	for i := range x.luma {
		mem.Bytes.Put(x.luma[i])
	}
	mem.Bytes.Put(x.p8[1])
	mem.Bytes.Put(x.p8[2])
	keptPool.Put(x.motion)
	*x = surface{}
}

// complete prepares the rows of samples up to known for use as a reference.
func (x *surface) complete(k *encKernels, known int) {
	w, h := x.sps.w, x.sps.h
	first, last := x.known == 0, known == h
	half := known - 4
	if last {
		half = h + reach
	}
	look.Extend(x.luma[0], x.zero, x.line, w, border, x.known, known)
	if first {
		look.Repeat(x.luma[0], x.zero, x.line, 0, -1, border)
		x.half = -reach
	}
	if last {
		look.Repeat(x.luma[0], x.zero, x.line, h-1, 1, border)
	}
	for y := x.half; y < half; y++ {
		o := x.zero + y*x.line - reach
		k.half(x.luma[1][o:], x.luma[2][o:], x.luma[3][o:], x.luma[0], o, x.line, w+2*reach)
	}
	for _, p := range x.luma[1:] {
		look.Extend(p, x.zero-reach, x.line, w+2*reach, border-reach, x.half, half)
		if first {
			look.Repeat(p, x.zero, x.line, -reach, -1, border-reach)
		}
		if last {
			look.Repeat(p, x.zero, x.line, h+reach-1, 1, border-reach)
		}
	}
	x.known, x.half = known, half
	x.advance(half)
}
