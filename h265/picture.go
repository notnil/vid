package h265

import (
	"image"
	"math"
	"sync"
	"sync/atomic"
	"time"

	"github.com/notnil/vid"
	"github.com/notnil/vid/internal/mem"
)

// mv is a motion vector in quarter samples.
type mv struct{ x, y int16 }

// kept is the motion of a 16x16 block as later pictures need it.
type kept struct {
	mv  [2]mv
	poc [2]int32 // of the references
	// Bit l is set if list l is in use.
	lists, long uint8
}

// picture is a decoded picture with what later ones need of it.
//
// The goroutine that feeds the decoder owns the fields for reference marking
// and output. Another goroutine fills in the samples and motion; it announces
// finished rows through progress.
type picture struct {
	sps *sps

	p8     [3][]uint8  // samples of 8 bits
	p16    [3][]uint16 // or of more
	stride [3]int
	motion []kept

	poc         int32
	short, long bool // in use for reference
	wanted      bool // while the references are sorted
	toLong      bool
	waiting     bool // to be output
	latency     int  // pictures that came after this one
	key         bool
	damaged     atomic.Bool
	pts, dur    time.Duration

	slices []*slice
	refs   []*picture // that the slices use
	done   chan struct{}

	users    atomic.Int32
	progress atomic.Int32
	waiters  atomic.Int32
	mu       sync.Mutex
	cond     sync.Cond
}

func (p *picture) reference() bool { return p.short || p.long }

// wait returns once the rows of luma samples above row are final.
func (p *picture) wait(row int) {
	if p.progress.Load() >= int32(row) {
		return
	}
	p.waiters.Add(1)
	p.mu.Lock()
	for p.progress.Load() < int32(row) {
		p.cond.Wait()
	}
	p.mu.Unlock()
	p.waiters.Add(-1)
}

func (p *picture) advance(row int) {
	p.progress.Store(int32(row))
	if p.waiters.Load() > 0 {
		p.mu.Lock()
		p.mu.Unlock() //lint:ignore SA2001 waiters are between their check and Wait
		p.cond.Broadcast()
	}
}

func (p *picture) finish() { p.advance(math.MaxInt32) }

// Margin after the planes, so that vector code may read past the last sample.
const margin = 64

var keptPool mem.Pool[kept]

func newPicture(s *sps) *picture {
	p := &picture{sps: s, done: make(chan struct{})}
	p.cond.L = &p.mu
	p.users.Store(1)
	w, h := s.w, s.h
	for i := range 3 {
		if i > 0 {
			if s.arrayType() == 0 {
				break
			}
			w, h = s.w>>s.subX, s.h>>s.subY
		}
		p.stride[i] = w
		if s.deep() {
			p.p16[i] = mem.Uint16.Get(w*h + margin)
		} else {
			p.p8[i] = mem.Bytes.Get(w*h + margin)
		}
	}
	p.motion = keptPool.Get(((s.w + 15) >> 4) * ((s.h + 15) >> 4))
	return p
}

// deep reports if samples take more than a byte.
func (s *sps) deep() bool { return s.depth[0] > 8 || s.depth[1] > 8 }

// blank makes the picture gray, without motion.
func (p *picture) blank() {
	for i := range 3 {
		v := 1 << (p.sps.depth[min(i, 1)] - 1)
		spread(p.p8[i], uint8(v))
		spread(p.p16[i], uint16(v))
	}
	clear(p.motion)
	p.finish()
	close(p.done)
}

func (p *picture) retain() { p.users.Add(1) }

func (p *picture) release() {
	if p.users.Add(-1) != 0 {
		return
	}
	for i := range 3 {
		mem.Bytes.Put(p.p8[i])
		mem.Uint16.Put(p.p16[i])
		p.p8[i], p.p16[i] = nil, nil
	}
	keptPool.Put(p.motion)
	p.motion = nil
}

// image is the visible part of the picture.
func (p *picture) image() image.Image {
	s := p.sps
	c := s.crop
	r := image.Rect(0, 0, c.Dx(), c.Dy())
	at := c.Min.Y*p.stride[0] + c.Min.X
	ct := c.Min.Y>>s.subY*p.stride[1] + c.Min.X>>s.subX
	ratio := [4]image.YCbCrSubsampleRatio{image.YCbCrSubsampleRatio420, image.YCbCrSubsampleRatio420,
		image.YCbCrSubsampleRatio422, image.YCbCrSubsampleRatio444}[s.chroma]
	mono := s.arrayType() == 0
	switch {
	case p.p16[0] != nil:
		m := &vid.YCbCr16{Y: p.p16[0][at:], YStride: p.stride[0], CStride: p.stride[1], SubsampleRatio: ratio,
			Rect: r, Depth: max(s.depth[0], s.depth[1]), Mono: mono}
		if !mono {
			m.Cb, m.Cr = p.p16[1][ct:], p.p16[2][ct:]
		}
		if s.depth[0] != s.depth[1] {
			// Images have one depth, so scale a copy of the shallow planes.
			for i, pix := range [3]*[]uint16{&m.Y, &m.Cb, &m.Cr} {
				if up := m.Depth - s.depth[min(i, 1)]; up > 0 {
					q := make([]uint16, len(*pix))
					for k, v := range *pix {
						q[k] = v << up
					}
					*pix = q
				}
			}
		}
		return m
	case mono:
		return &image.Gray{Pix: p.p8[0][at:], Stride: p.stride[0], Rect: r}
	}
	return &image.YCbCr{Y: p.p8[0][at:], Cb: p.p8[1][ct:], Cr: p.p8[2][ct:], YStride: p.stride[0], CStride: p.stride[1],
		SubsampleRatio: ratio, Rect: r}
}

// sample is the type of a sample in memory.
type sample interface{ uint8 | uint16 }

func planes[T sample](p *picture) (t [3][]T) {
	switch v := any(&t).(type) {
	case *[3][]uint8:
		*v = p.p8
	case *[3][]uint16:
		*v = p.p16
	}
	return t
}
