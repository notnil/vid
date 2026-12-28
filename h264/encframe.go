package h264

import (
	"image"
	"sync/atomic"
	"time"

	"github.com/notnil/vid/internal/mem"
)

// Reference pictures have this many samples around them, copies of the nearest
// ones. Only the outer ones are plain copies for the planes of half positions:
// the filters reach a few samples over the edge.
const (
	border = 32
	reach  = 8
)

// How far below its place a block may point, in samples. Several frames are
// encoded at once, and one can only use the finished rows of another.
const maxDown = 64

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
	extend(x.luma[0], x.zero, x.line, w, border, x.known, known)
	for _, p := range x.chroma {
		extend(p, x.zeroC, x.lineC, w/2, border/2, x.known/2, known/2)
	}
	if first {
		repeat(x.luma[0], x.zero, x.line, 0, -1, border)
		repeat(x.chroma[0], x.zeroC, x.lineC, 0, -1, border/2)
		repeat(x.chroma[1], x.zeroC, x.lineC, 0, -1, border/2)
		x.half = -reach
	}
	if last {
		repeat(x.luma[0], x.zero, x.line, h-1, 1, border)
		repeat(x.chroma[0], x.zeroC, x.lineC, h/2-1, 1, border/2)
		repeat(x.chroma[1], x.zeroC, x.lineC, h/2-1, 1, border/2)
	}
	for y := x.half; y < half; y++ {
		o := x.zero + y*x.line - reach
		k.half(x.luma[1][o:], x.luma[2][o:], x.luma[3][o:], x.luma[0], o, x.line, w+2*reach)
	}
	for _, p := range x.luma[1:] {
		extend(p, x.zero-reach, x.line, w+2*reach, border-reach, x.half, half)
		if first {
			repeat(p, x.zero, x.line, -reach, -1, border-reach)
		}
		if last {
			repeat(p, x.zero, x.line, h+reach-1, 1, border-reach)
		}
	}
	x.known, x.half = known, half
	x.advance(half)
}

// extend repeats the first and last of the w samples of rows n times.
func extend(p []uint8, zero, stride, w, n, from, to int) {
	for y := from; y < to; y++ {
		o := zero + y*stride
		fill(p[o-n:o], p[o])
		fill(p[o+w:o+w+n], p[o+w-1])
	}
}

// repeat copies row y to n rows in direction d.
func repeat(p []uint8, zero, stride, y, d, n int) {
	left := zero % stride
	src := p[zero+y*stride-left:][:stride]
	for i := 1; i <= n; i++ {
		copy(p[zero+(y+i*d)*stride-left:][:stride], src)
	}
}

// source is a frame to encode, with what the lookahead knows about it.
type source struct {
	y, uv    []uint8 // Cb and Cr samples of a macroblock row side by side
	mbw, mbh int
	pts, dur time.Duration
	force    bool // a key frame was asked for
	number   int  // in the order of display

	look  *lowres
	kind  int
	idr   bool
	refer bool // other frames refer to this one
	qp    float64
}

// Sources keep luma as is, padded to whole macroblocks. Chroma has rows of
// eight samples of Cb and then eight of Cr, so that it can be read 16 samples
// at a time.
func newSource(m *image.YCbCr, mbw, mbh int) *source {
	w, h := 16*mbw, 16*mbh
	f := &source{mbw: mbw, mbh: mbh, y: mem.Bytes.Get(w*h + margin), uv: mem.Bytes.Get(w*h/2 + margin)}
	b := m.Rect
	bw, bh := b.Dx(), b.Dy()
	o := m.YOffset(b.Min.X, b.Min.Y)
	for y := range h {
		row := f.y[y*w:][:w]
		copy(row, m.Y[o+min(y, bh-1)*m.YStride:][:bw])
		if bw < w {
			fill(row[bw:], row[bw-1])
		}
	}
	o = m.COffset(b.Min.X, b.Min.Y)
	cw, ch := (bw+1)/2, (bh+1)/2
	for y := range h / 2 {
		s := o + min(y, ch-1)*m.CStride
		cb, cr := m.Cb[s:][:cw], m.Cr[s:][:cw]
		row := f.uv[y*w:][:w]
		n := cw / 8
		for i := range n {
			*(*[8]uint8)(row[16*i:]) = *(*[8]uint8)(cb[8*i:])
			*(*[8]uint8)(row[16*i+8:]) = *(*[8]uint8)(cr[8*i:])
		}
		for x := 8 * n; x < w/2; x++ {
			row[x>>3<<4+x&7], row[x>>3<<4+8+x&7] = cb[min(x, cw-1)], cr[min(x, cw-1)]
		}
	}
	return f
}

func (f *source) release() {
	mem.Bytes.Put(f.y)
	mem.Bytes.Put(f.uv)
	f.y, f.uv = nil, nil
	f.look.release()
}
