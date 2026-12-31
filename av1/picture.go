package av1

import (
	"image"
	"sync"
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

// format is what a picture must have in common with its references.
type format struct {
	depth, ssx, ssy int
	mono            bool
}

func (h *seqHeader) format() format { return format{h.bitDepth, h.subX, h.subY, h.mono} }

func (f format) planes() int {
	if f.mono {
		return 1
	}
	return 3
}

// picture is a decoded picture, with what later frames continue from. Its
// planes hold whole superblocks.
type picture struct {
	w int // of the visible part; the height is in the header
	format
	s        *seqHeader
	h        *frameHeader
	refHints [7]int // positions of its references in the order of output

	p8     [3][]uint8  // samples of 8 bits
	p16    [3][]uint16 // or of more
	stride [3]int

	// These are complete once parsed is closed.
	cdf    *cdfs
	segs   *segmentMap // nil if all are 0
	parsed chan struct{}

	motion []temporal    // of units of 8x8 samples; nil if nothing moves
	moved  chan struct{} // closed once motion is complete

	identity bool // the planes are green, blue and red
	damaged  atomic.Bool
	suspect  bool // depends on a picture that is damaged or lost; to be read once done
	done     chan struct{}
	users    atomic.Int32
	par.Gate // rows of luma that are final, chroma included
}

var (
	motionPool mem.Pool[temporal]
	cdfPool    = sync.Pool{New: func() any { return new(cdfs) }}
)

func newPicture(s *seqHeader, h *frameHeader) *picture {
	p := &picture{w: h.upW, format: s.format(), s: s, h: h, done: make(chan struct{}), parsed: make(chan struct{}), moved: make(chan struct{}), identity: s.mtrx == 0}
	size := 64 << b2i(s.sb128)
	aw, ah := (h.upW+size-1)&^(size-1), (h.h+size-1)&^(size-1)
	for c := range p.planes() {
		p.stride[c] = aw>>subOf(c, p.ssx) + slack
		n := p.stride[c]*(ah>>subOf(c, p.ssy)) + margin
		if p.depth > 8 {
			p.p16[c] = mem.Uint16.Get(n)
		} else {
			p.p8[c] = mem.Bytes.Get(n)
		}
	}
	p.cdf = cdfPool.Get().(*cdfs)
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
	if p.segs != nil {
		p.segs.release()
		p.segs = nil
	}
	cdfPool.Put(p.cdf)
	p.cdf = nil
}

// plane is one component of a picture.
type plane[T sample] struct {
	pix          []T
	stride, w, h int // w and h are those of the visible part
}

func planesOf[T sample](p *picture) (pl [3]plane[T]) {
	for c := range p.planes() {
		pl[c] = planeOf[T](p, c)
	}
	return
}

func planeOf[T sample](p *picture, c int) (pl plane[T]) {
	setPlane(&pl, p, c)
	return pl
}

// setPlane is planeOf without a copy of the whole, which would stall.
func setPlane[T sample](pl *plane[T], p *picture, c int) {
	q, ok := any(&p.p8).(*[3][]T)
	if !ok {
		q = any(&p.p16).(*[3][]T)
	}
	sx, sy := subOf(c, p.ssx), subOf(c, p.ssy)
	pl.pix, pl.stride = q[c], p.stride[c]
	pl.w, pl.h = (p.w+sx)>>sx, (p.h.h+sy)>>sy
}

func (p *picture) image() image.Image {
	r := image.Rect(0, 0, p.w, p.h.h)
	ratio := image.YCbCrSubsampleRatio444
	if p.ssy > 0 {
		ratio = image.YCbCrSubsampleRatio420
	} else if p.ssx > 0 {
		ratio = image.YCbCrSubsampleRatio422
	}
	switch {
	case p.depth > 8:
		return &vid.YCbCr16{Y: p.p16[0], Cb: p.p16[1], Cr: p.p16[2], YStride: p.stride[0], CStride: p.stride[1],
			SubsampleRatio: ratio, Rect: r, Depth: p.depth, Mono: p.mono}
	case p.mono:
		return &image.Gray{Pix: p.p8[0], Stride: p.stride[0], Rect: r}
	}
	return &image.YCbCr{Y: p.p8[0], Cb: p.p8[1], Cr: p.p8[2], YStride: p.stride[0], CStride: p.stride[1],
		SubsampleRatio: ratio, Rect: r}
}

// segmentMap has the segment of each unit of 4x4 samples.
type segmentMap struct {
	of    []uint8
	users atomic.Int32
}

func newSegmentMap(n int) *segmentMap {
	s := &segmentMap{of: mem.Bytes.Zeroed(n)}
	s.users.Store(1)
	return s
}

func (s *segmentMap) release() {
	if s.users.Add(-1) == 0 {
		mem.Bytes.Put(s.of)
		s.of = nil
	}
}
