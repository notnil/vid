package vp8

import (
	"image"
	"sync/atomic"

	"github.com/notnil/vid/internal/mem"
	"github.com/notnil/vid/internal/par"
)

// Vector code may read this far past the end of a plane.
const margin = 64

// picture is a decoded picture. Its size is a multiple of 16.
type picture struct {
	w, h   int // of the visible part
	pix    [3][]uint8
	stride [3]int
	rows   [3]int

	key      bool
	damaged  atomic.Bool
	done     chan struct{}
	users    atomic.Int32
	par.Gate // rows of luma that are final, chroma included
}

func newPicture(w, h int) *picture {
	p := &picture{w: w, h: h, done: make(chan struct{})}
	mbw, mbh := (w+15)/16, (h+15)/16
	p.stride = [3]int{16 * mbw, 8 * mbw, 8 * mbw}
	p.rows = [3]int{16 * mbh, 8 * mbh, 8 * mbh}
	for c := range p.pix {
		p.pix[c] = mem.Bytes.Get(p.stride[c]*p.rows[c] + margin)
	}
	p.Open()
	p.users.Store(1)
	return p
}

func (p *picture) retain() { p.users.Add(1) }

func (p *picture) release() {
	if p.users.Add(-1) == 0 {
		for c := range p.pix {
			mem.Bytes.Put(p.pix[c])
			p.pix[c] = nil
		}
	}
}

func (p *picture) image() image.Image {
	return &image.YCbCr{Y: p.pix[0], Cb: p.pix[1], Cr: p.pix[2], YStride: p.stride[0], CStride: p.stride[1],
		SubsampleRatio: image.YCbCrSubsampleRatio420, Rect: image.Rect(0, 0, p.w, p.h)}
}

// segmentMap has the segment of each macroblock. Pictures can take it over
// from the one before.
type segmentMap struct {
	of    []uint8
	users atomic.Int32
	par.Gate
}

func newSegmentMap(n int) *segmentMap {
	s := &segmentMap{of: mem.Bytes.Zeroed(n)}
	s.Open()
	s.users.Store(1)
	return s
}

func (s *segmentMap) release() {
	if s.users.Add(-1) == 0 {
		mem.Bytes.Put(s.of)
		s.of = nil
	}
}
