package look

import (
	"image"
	"image/color"
	"time"

	"github.com/notnil/vid/internal/mem"
)

// Kinds of pictures.
const (
	KindI = iota
	KindP
	KindB
)

// MV is a motion vector in quarter samples.
type MV struct{ X, Y int16 }

// Frame is a frame to encode, with what the lookahead knows about it. Its
// planes have whole blocks of 16x16 samples without gaps between the rows.
type Frame struct {
	Y, U, V  []uint8
	W, H     int // in blocks
	PTS, Dur time.Duration
	Force    bool // a key frame was asked for
	Number   int  // in the order of display

	Kind  int
	Key   bool
	Refer bool // other frames refer to this one
	Early bool // comes before the frames that are shown before it

	// Tree is how much the use of a block for later frames lowers its
	// quantizer.
	Tree float32

	look *lowres
}

// Margin after the planes, so that vector code may read past the last sample.
const margin = 64

// NewFrame copies an image with 4:2:0 subsampling.
func NewFrame(m *image.YCbCr) *Frame {
	b := m.Rect
	bw, bh := b.Dx(), b.Dy()
	f := &Frame{W: (bw + 15) / 16, H: (bh + 15) / 16}
	w, h := 16*f.W, 16*f.H
	plane := func(p []uint8, stride, w, h, bw, bh int) []uint8 {
		out := mem.Bytes.Get(w*h + margin)
		for y := range h {
			row := out[y*w:][:w]
			copy(row, p[min(y, bh-1)*stride:][:bw])
			if bw < w {
				fill(row[bw:], row[bw-1])
			}
		}
		return out
	}
	f.Y = plane(m.Y[m.YOffset(b.Min.X, b.Min.Y):], m.YStride, w, h, bw, bh)
	o := m.COffset(b.Min.X, b.Min.Y)
	f.U = plane(m.Cb[o:], m.CStride, w/2, h/2, (bw+1)/2, (bh+1)/2)
	f.V = plane(m.Cr[o:], m.CStride, w/2, h/2, (bw+1)/2, (bh+1)/2)
	return f
}

// Release gives back the memory of the frame.
func (f *Frame) Release() {
	mem.Bytes.Put(f.Y)
	mem.Bytes.Put(f.U)
	mem.Bytes.Put(f.V)
	f.Y, f.U, f.V = nil, nil, nil
	f.look.release()
}

// Extend repeats the first and last of the w samples of rows n times.
func Extend(p []uint8, zero, stride, w, n, from, to int) {
	for y := from; y < to; y++ {
		o := zero + y*stride
		fill(p[o-n:o], p[o])
		fill(p[o+w:o+w+n], p[o+w-1])
	}
}

// Repeat copies row y to n rows in direction d.
func Repeat(p []uint8, zero, stride, y, d, n int) {
	left := zero % stride
	src := p[zero+y*stride-left:][:stride]
	for i := 1; i <= n; i++ {
		copy(p[zero+(y+i*d)*stride-left:][:stride], src)
	}
}

func fill(p []uint8, v uint8) {
	for i := range p {
		p[i] = v
	}
}

// Convert fills a 4:2:0 image.
func Convert(dst *image.YCbCr, m image.Image) {
	b := m.Bounds()
	w, h := b.Dx(), b.Dy()
	if s, ok := m.(*image.YCbCr); ok {
		for y := range h {
			copy(dst.Y[y*dst.YStride:][:w], s.Y[s.YOffset(b.Min.X, b.Min.Y+y):])
		}
		for y := range (h + 1) / 2 {
			for x := range (w + 1) / 2 {
				x0, y0 := b.Min.X+2*x, b.Min.Y+2*y
				x1, y1 := min(x0+1, b.Max.X-1), min(y0+1, b.Max.Y-1)
				o := [4]int{s.COffset(x0, y0), s.COffset(x1, y0), s.COffset(x0, y1), s.COffset(x1, y1)}
				cb, cr := 2, 2
				for _, i := range o {
					cb += int(s.Cb[i])
					cr += int(s.Cr[i])
				}
				k := y*dst.CStride + x
				dst.Cb[k], dst.Cr[k] = uint8(cb>>2), uint8(cr>>2)
			}
		}
		return
	}
	at := func(x, y int) (r, g, b uint8) {
		c := color.RGBAModel.Convert(m.At(x, y)).(color.RGBA)
		return c.R, c.G, c.B
	}
	switch s := m.(type) {
	case *image.RGBA:
		at = func(x, y int) (r, g, b uint8) {
			p := s.Pix[s.PixOffset(x, y):][:3]
			return p[0], p[1], p[2]
		}
	case *image.NRGBA:
		if s.Opaque() {
			at = func(x, y int) (r, g, b uint8) {
				p := s.Pix[s.PixOffset(x, y):][:3]
				return p[0], p[1], p[2]
			}
		}
	}
	for y := 0; y < h; y += 2 {
		for x := 0; x < w; x += 2 {
			cb, cr, n := 0, 0, 0
			for i := range 4 {
				px, py := x+i&1, y+i>>1
				if px >= w || py >= h {
					continue
				}
				l, u, v := color.RGBToYCbCr(at(b.Min.X+px, b.Min.Y+py))
				dst.Y[py*dst.YStride+px] = l
				cb, cr, n = cb+int(u), cr+int(v), n+1
			}
			k := y/2*dst.CStride + x/2
			dst.Cb[k], dst.Cr[k] = uint8((cb+n/2)/n), uint8((cr+n/2)/n)
		}
	}
}
