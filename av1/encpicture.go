package av1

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
	level  int        // in the pyramid of a group
	rows   [3]int
	uses   int
}

func newSurface(s8 *seqHeader, h8 *frameHeader) *surface {
	w, h := h8.w, h8.h
	p := &picture{w: w, format: s8.format(), h: h8, cdf: cdfPool.Get().(*cdfs)}
	s := &surface{picture: p, uses: 1}
	aw, ah := (w+63)&^63, (h+63)&^63
	s.line = (w + 2*border + 63) &^ 63
	s.zero = border*s.line + border
	for i := range s.luma {
		s.luma[i] = mem.Bytes.Get(s.line*(h+2*border) + margin)
	}
	p.stride = [3]int{s.line, aw/2 + slack, aw/2 + slack}
	s.rows = [3]int{ah, ah / 2, ah / 2}
	p.p8[0] = s.luma[0][s.zero:]
	for c := 1; c < 3; c++ {
		p.p8[c] = mem.Bytes.Get(p.stride[c]*s.rows[c] + margin)
	}
	p.parsed, p.moved, p.done = make(chan struct{}), make(chan struct{}), make(chan struct{})
	close(p.parsed)
	close(p.moved)
	close(p.done)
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
	if s.segs != nil {
		s.segs.release()
	}
	cdfPool.Put(s.cdf)
	*s = surface{}
}

// surround copies the edges of the picture to the border.
func (s *surface) surround() {
	look.Extend(s.luma[0], s.zero, s.line, s.w, border, 0, s.h.h)
	look.Repeat(s.luma[0], s.zero, s.line, 0, -1, border)
	look.Repeat(s.luma[0], s.zero, s.line, s.h.h-1, 1, border)
}

// half makes rows of the planes for half positions.
func (s *surface) half(k *kernels[uint8], mid []int16, from, to int) {
	const wide = 64
	f := &subpelFilters[filterRegular][7]
	n := (to - from + 1) &^ 1
	o := s.zero + from*s.line - reach
	for x := 0; x < s.w+2*reach; x += wide {
		w := min((s.w+2*reach-x+15)&^15, wide)
		k.block(s.luma[1][o+x:], s.line, s.luma[0], o+x, s.line, w, n, f, nil, mid, 8)
		k.block(s.luma[2][o+x:], s.line, s.luma[0], o+x, s.line, w, n, nil, f, mid, 8)
		k.block(s.luma[3][o+x:], s.line, s.luma[0], o+x, s.line, w, n, f, f, mid, 8)
	}
}

// finish extends the planes for half positions.
func (s *surface) finish() {
	h := s.h.h
	for _, p := range s.luma[1:] {
		look.Extend(p, s.zero-reach, s.line, s.w+2*reach, border-reach, -reach, h+reach)
		look.Repeat(p, s.zero, s.line, -reach, -1, border-reach)
		look.Repeat(p, s.zero, s.line, h+reach-1, 1, border-reach)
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

// movePlain predicts a block from planes that need not belong to a picture,
// with the sharp filter and vectors in units of 1/16.
func movePlain(k *kernels[uint8], dst, p []uint8, stride, pw, ph, x, y, w, h, vx, vy int, mid []int16, border []uint8) {
	pl := plane[uint8]{p, stride, pw, ph}
	x += vx >> 4
	y += vy >> 4
	src, o := p, y*stride+x
	if x < 3 || y < 3 || x+w+4 > pw || y+h+4 > ph {
		copyBorder(border, &pl, x-3, y-3, w+7, h+7)
		src, stride, o = border, borderStride, 3*borderStride+3
	}
	k.block(dst, 16, src, o, stride, w, h, taps(filterSharp, w, vx&15), taps(filterSharp, h, vy&15), mid, 8)
}
