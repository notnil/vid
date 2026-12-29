package h264

import (
	"sync/atomic"

	"github.com/notnil/vid/internal/look"
	"github.com/notnil/vid/internal/mem"
)

// Reference pictures have this many samples around them, copies of the nearest
// ones. Only the outer ones are plain copies for the planes of half positions:
// the filters reach a few samples over the edge.
const (
	border = 32
	reach  = 8
)

const maxDown = look.MaxDown

// surface is a picture that the encoder made, with the planes for motion
// search. It is what the decoder will have.
type surface struct {
	*picture
	luma   [4][]uint8 // whole, right, below, both; with the border
	zero   int        // index of the first sample of the picture in them
	chroma [2][]uint8
	zeroC  int
	line   int // stride of luma
	lineC  int
	known  int // rows of luma that are final
	half   int // rows with half positions
	users  atomic.Int32
}

func newSurface(s *sps, id int32, reference bool) *surface {
	p := &picture{sps: s, id: id, coded: whole}
	p.cond.L = &p.mu
	x := &surface{picture: p}
	w, h := 16*s.mbw, 16*s.mbh
	x.line, x.lineC = w+2*border, w/2+border
	x.zero, x.zeroC = border*x.line+border, border/2*x.lineC+border/2
	planes := 4
	if !reference && inspect == nil {
		planes = 1
	}
	for i := range planes {
		x.luma[i] = mem.Bytes.Get(x.line*(h+2*border) + margin)
	}
	for i := range 2 {
		x.chroma[i] = mem.Bytes.Get(x.lineC*(h/2+border) + margin)
	}
	p.p8 = [3][]uint8{x.luma[0][x.zero:], x.chroma[0][x.zeroC:], x.chroma[1][x.zeroC:]}
	p.stride = [3]int{x.line, x.lineC, x.lineC}
	mbs := s.mbw * s.mbh
	for l := range 2 {
		p.mvs[l] = mvPool.Get(16 * mbs)
		p.refIdx[l] = refPool.Get(4 * mbs)
		p.refIDs[l] = idPool.Get(4 * mbs)
	}
	p.kept = mem.Bytes.Zeroed(mbs)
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
	for i := range x.chroma {
		mem.Bytes.Put(x.chroma[i])
	}
	p := x.picture
	for l := range 2 {
		mvPool.Put(p.mvs[l])
		refPool.Put(p.refIdx[l])
		idPool.Put(p.refIDs[l])
	}
	mem.Bytes.Put(p.kept)
	*x = surface{}
}

// complete prepares the samples that became final for use as a reference: n
// rows of macroblocks are encoded and filtered.
func (x *surface) complete(k *encKernels, n int) {
	w, h := 16*x.sps.mbw, 16*x.sps.mbh
	first, last := x.known == 0, n == x.sps.mbh
	// Filtering the next row changes three rows of samples above it.
	known, half := 16*n-4, 16*n-8
	if last {
		known, half = h, h+reach
	}
	look.Extend(x.luma[0], x.zero, x.line, w, border, x.known, known)
	for _, p := range x.chroma {
		look.Extend(p, x.zeroC, x.lineC, w/2, border/2, x.known/2, known/2)
	}
	if first {
		look.Repeat(x.luma[0], x.zero, x.line, 0, -1, border)
		look.Repeat(x.chroma[0], x.zeroC, x.lineC, 0, -1, border/2)
		look.Repeat(x.chroma[1], x.zeroC, x.lineC, 0, -1, border/2)
		x.half = -reach
	}
	if last {
		look.Repeat(x.luma[0], x.zero, x.line, h-1, 1, border)
		look.Repeat(x.chroma[0], x.zeroC, x.lineC, h/2-1, 1, border/2)
		look.Repeat(x.chroma[1], x.zeroC, x.lineC, h/2-1, 1, border/2)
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
