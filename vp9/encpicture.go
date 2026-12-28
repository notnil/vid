package vp9

import (
	"math"

	"github.com/notnil/vid/internal/look"
	"github.com/notnil/vid/internal/mem"
)

// Reference pictures have this many samples of luma around them, copies of the
// nearest ones. Only the outer ones are plain copies in the planes of half
// positions: the filters reach a few samples over the edge.
const (
	border = 80
	reach  = 8
)

// surface is a picture that the encoder made. It is what the decoder will
// have, with the planes for motion search.
type surface struct {
	*picture
	luma   [4][]uint8 // whole, right, below, both; with the border
	zero   int        // index of the first sample of the picture in them
	line   int        // stride of luma
	number int        // of the frame
	top    bool       // the end of a group, or a key frame
	uses   int
}

func newSurface(w, h int) *surface {
	p := &picture{w: w, h: h, format: format{8, 1, 1}}
	s := &surface{picture: p, uses: 1}
	aw, ah := (w+63)&^63, (h+63)&^63
	s.line = (w + 2*border + 63) &^ 63
	s.zero = border*s.line + border
	for i := range s.luma {
		s.luma[i] = mem.Bytes.Get(s.line*(h+2*border) + margin)
	}
	p.stride = [3]int{s.line, aw/2 + slack, aw/2 + slack}
	p.rows = [3]int{ah, ah / 2, ah / 2}
	p.p8[0] = s.luma[0][s.zero:]
	for c := 1; c < 3; c++ {
		p.p8[c] = mem.Bytes.Get(p.stride[c]*p.rows[c] + margin)
	}
	p.motion = motionPool.Get((w + 7) >> 3 * ((h + 7) >> 3))
	p.Open()
	p.Advance(math.MaxInt32)
	return s
}

func (s *surface) retain() { s.uses++ }

func (s *surface) release() {
	if s == nil {
		return
	}
	if s.uses--; s.uses != 0 {
		return
	}
	for i := range s.luma {
		mem.Bytes.Put(s.luma[i])
	}
	mem.Bytes.Put(s.p8[1])
	mem.Bytes.Put(s.p8[2])
	motionPool.Put(s.motion)
	*s = surface{}
}

// surround copies the edges of the picture to the border.
func (s *surface) surround() {
	look.Extend(s.luma[0], s.zero, s.line, s.w, border, 0, s.h)
	look.Repeat(s.luma[0], s.zero, s.line, 0, -1, border)
	look.Repeat(s.luma[0], s.zero, s.line, s.h-1, 1, border)
}

// half makes rows of the planes for half positions. rows is memory for the
// first of the two filters.
func (s *surface) half(k *kernels[uint8], from, to int) {
	const wide = 64
	var rows [wide * (64 + 8)]uint8
	taps := &regularTaps[8]
	n := to - from
	o := s.zero + from*s.line - reach
	for x := 0; x < s.w+2*reach; x += wide {
		w := min(s.w+2*reach-x+3, wide) &^ 3
		k.across(rows[:], wide, s.luma[0], o+x-3*s.line, s.line, w, n+7, taps, 255)
		k.down(s.luma[2][o+x:], s.line, s.luma[0], o+x, s.line, w, n, taps, 255)
		k.down(s.luma[3][o+x:], s.line, rows[:], 3*wide, wide, w, n, taps, 255)
		for y := range n {
			copy(s.luma[1][o+x+y*s.line:][:w], rows[(y+3)*wide:])
		}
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

// source is the frame to encode, in planes of whole superblocks.
type source struct {
	p      [3][]uint8
	stride [3]int
}

// set copies a frame of w by h samples and repeats its last ones.
func (s *source) set(f *look.Frame, w, h int) {
	fw := 16 * f.W
	for c, from := range [3][]uint8{f.Y, f.U, f.V} {
		if c == 1 {
			fw, w, h = fw/2, (w+1)/2, (h+1)/2
		}
		unit := 64 >> min(c, 1)
		aw, ah := (w+unit-1)&^(unit-1), (h+unit-1)&^(unit-1)
		s.stride[c] = aw
		s.p[c] = resize(s.p[c], aw*ah+margin)
		for y := range ah {
			row := s.p[c][y*aw:][:aw]
			n := copy(row, from[min(y, h-1)*fw:][:w])
			fill(row[n:], row[n-1])
		}
	}
}
