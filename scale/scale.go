// Package scale changes the size of video frames, such as for the smaller
// versions of a stream that players can choose from:
//
//	s, err := scale.New(scale.Options{Width: 640, Height: 360})
//	small, err := s.Scale(frame)
//	packets, err := encoder.Encode(small)
//	small.Release()
//
// It works on the samples as they are, without converting colors, and keeps
// their number of bits and the resolution of the color planes.
package scale

import (
	"fmt"
	"image"
	"sync"

	"github.com/notnil/vid"
	"github.com/notnil/vid/internal/mem"
	"github.com/notnil/vid/internal/par"
)

// Filter is how to compute samples from those around them. All filters take
// more samples into account to make a picture smaller, so that no detail turns
// into patterns that were not there.
type Filter int

const (
	// Bicubic is sharp and has little ringing at edges. It is the default.
	Bicubic Filter = iota
	// Lanczos keeps a little more detail, with more ringing, and takes longer.
	Lanczos
	// Bilinear is soft and the fastest.
	Bilinear
)

// Options configure a Scaler. Width and Height are required.
type Options struct {
	// Width and Height are the size of the result. See Fit.
	Width, Height int

	Filter Filter

	// Workers limits the number of goroutines for a frame. The default is
	// GOMAXPROCS. The output does not depend on it.
	Workers int
}

// Scaler scales frames. It can be used by several goroutines at once.
type Scaler struct {
	o    Options
	mu   sync.Mutex
	last map[shape]*axis // for the size of the latest frame
	size image.Point
}

// New returns a scaler.
func New(o Options) (*Scaler, error) {
	if o.Width <= 0 || o.Height <= 0 || o.Width > 65535 || o.Height > 65535 {
		return nil, fmt.Errorf("scale: invalid size %dx%d", o.Width, o.Height)
	}
	if o.Filter < Bicubic || o.Filter > Bilinear {
		return nil, fmt.Errorf("scale: unknown filter %d", o.Filter)
	}
	return &Scaler{o: o}, nil
}

// Fit returns the largest size for a picture of w by h samples that is within
// maxW by maxH, has its proportions, and is not larger than the picture itself.
// Both numbers are even, as encoders like them, and at least two.
func Fit(w, h, maxW, maxH int) (int, int) {
	if w <= 0 || h <= 0 {
		return 2, 2
	}
	maxW, maxH = min(maxW, w), min(maxH, h)
	even := func(a, b, c int) int { // a*b/c, to the closest even number
		return int((int64(a)*int64(b) + int64(c)) / (2 * int64(c)) * 2)
	}
	if int64(maxW)*int64(h) <= int64(maxH)*int64(w) {
		return max(maxW&^1, 2), max(min(even(maxW, h, w), maxH&^1), 2)
	}
	return max(min(even(maxH, w, h), maxW&^1), 2), max(maxH&^1, 2)
}

// Scale returns a frame with the picture of f in the new size, and all else as
// in f. The picture must be an *image.YCbCr, an *image.Gray, or a *vid.YCbCr16
// with up to 14 bits, and the result has the same type. Releasing the result
// lets the scaler use its memory again. Scale does not release f.
func (s *Scaler) Scale(f *vid.Frame) (*vid.Frame, error) {
	if f.Image == nil {
		return nil, fmt.Errorf("scale: frame without an image")
	}
	b := f.Image.Bounds()
	if b.Empty() || b.Dx() > 65535 || b.Dy() > 65535 {
		return nil, fmt.Errorf("scale: invalid size %dx%d", b.Dx(), b.Dy())
	}
	out := *f
	r := image.Rect(0, 0, s.o.Width, s.o.Height)
	switch m := f.Image.(type) {
	case *image.Gray:
		p := mem.Bytes.Get(r.Dx() * r.Dy())
		resize(s, p, r.Dx(), m.Pix[m.PixOffset(b.Min.X, b.Min.Y):], m.Stride, s.axes(b, 1, 1), 8)
		out.Image = &image.Gray{Pix: p, Stride: r.Dx(), Rect: r}
		out.OnRelease = func() { mem.Bytes.Put(p) }
	case *image.YCbCr:
		sx, sy, err := steps(m.SubsampleRatio)
		if err != nil {
			return nil, err
		}
		n := &image.YCbCr{SubsampleRatio: m.SubsampleRatio, Rect: r}
		var p []uint8
		p, n.Y, n.Cb, n.Cr, n.YStride, n.CStride = planes(&mem.Bytes, r, sx, sy)
		resize(s, n.Y, n.YStride, m.Y[m.YOffset(b.Min.X, b.Min.Y):], m.YStride, s.axes(b, 1, 1), 8)
		c, a := m.COffset(b.Min.X, b.Min.Y), s.axes(b, sx, sy)
		resize(s, n.Cb, n.CStride, m.Cb[c:], m.CStride, a, 8)
		resize(s, n.Cr, n.CStride, m.Cr[c:], m.CStride, a, 8)
		out.Image = n
		out.OnRelease = func() { mem.Bytes.Put(p) }
	case *vid.YCbCr16:
		if m.Depth < 8 || m.Depth > 14 {
			return nil, fmt.Errorf("scale: %w: %d bits", vid.ErrUnsupported, m.Depth)
		}
		sx, sy, err := steps(m.SubsampleRatio)
		if err != nil {
			return nil, err
		}
		n := &vid.YCbCr16{SubsampleRatio: m.SubsampleRatio, Rect: r, Depth: m.Depth, Mono: m.Mono}
		var p []uint16
		p, n.Y, n.Cb, n.Cr, n.YStride, n.CStride = planes(&mem.Uint16, r, sx, sy)
		resize(s, n.Y, n.YStride, m.Y[m.YOffset(b.Min.X, b.Min.Y):], m.YStride, s.axes(b, 1, 1), m.Depth)
		if m.Mono {
			n.Cb, n.Cr = nil, nil
		} else {
			c, a := m.COffset(b.Min.X, b.Min.Y), s.axes(b, sx, sy)
			resize(s, n.Cb, n.CStride, m.Cb[c:], m.CStride, a, m.Depth)
			resize(s, n.Cr, n.CStride, m.Cr[c:], m.CStride, a, m.Depth)
		}
		out.Image = n
		out.OnRelease = func() { mem.Uint16.Put(p) }
	default:
		return nil, fmt.Errorf("scale: %w: image of type %T", vid.ErrUnsupported, m)
	}
	return &out, nil
}

// steps returns how many samples of luma there are for one of chroma.
func steps(r image.YCbCrSubsampleRatio) (x, y int, err error) {
	switch r {
	case image.YCbCrSubsampleRatio444:
		return 1, 1, nil
	case image.YCbCrSubsampleRatio422:
		return 2, 1, nil
	case image.YCbCrSubsampleRatio420:
		return 2, 2, nil
	case image.YCbCrSubsampleRatio440:
		return 1, 2, nil
	case image.YCbCrSubsampleRatio411:
		return 4, 1, nil
	case image.YCbCrSubsampleRatio410:
		return 4, 2, nil
	}
	return 0, 0, fmt.Errorf("scale: %w: subsampling %v", vid.ErrUnsupported, r)
}

// planes returns memory for the planes of an image, and its parts.
func planes[T uint8 | uint16](pool *mem.Pool[T], r image.Rectangle, sx, sy int) (all, y, cb, cr []T, ys, cs int) {
	w, h := r.Dx(), r.Dy()
	cw, ch := (w+sx-1)/sx, (h+sy-1)/sy
	all = pool.Get(w*h + 2*cw*ch)
	l, c := w*h, cw*ch
	return all, all[:l:l], all[l : l+c : l+c], all[l+c:], w, cw
}

// axes returns the filters for the planes of an image with a sample for every
// sx by sy of luma.
func (s *Scaler) axes(b image.Rectangle, sx, sy int) [2]*axis {
	s.mu.Lock()
	defer s.mu.Unlock()
	if size := b.Size(); s.last == nil || size != s.size {
		s.size, s.last = size, map[shape]*axis{}
	}
	get := func(k shape) *axis {
		a := s.last[k]
		if a == nil {
			a = newAxis(k, s.o.Filter)
			s.last[k] = a
		}
		return a
	}
	return [2]*axis{
		get(shape{from: b.Dx(), to: s.o.Width, step: sx, across: true}),
		get(shape{from: b.Dy(), to: s.o.Height, step: sy}),
	}
}

// resize scales a plane. Each row of the result is computed from the rows of the
// source, first downwards and then across.
func resize[T uint8 | uint16](s *Scaler, dst []T, ds int, src []T, ss int, a [2]*axis, depth int) {
	x, y := a[0], a[1]
	if x.same && y.same {
		for i := range y.n {
			copy(dst[i*ds:][:x.n], src[i*ss:])
		}
		return
	}
	par.Rows(y.n, max(1<<15/x.n, 1), s.o.Workers, func(from, to int) {
		row := mem.Int16.Get(x.source + x.taps + 16)
		clear(row[x.source:])
		for i := from; i < to; i++ {
			down(row[:x.source], src[int(y.at[i])*ss:], ss, y.coef[i*y.taps:][:y.taps], depth)
			across(dst[i*ds:][:x.n], row, x, depth)
		}
		mem.Int16.Put(row)
	})
}
