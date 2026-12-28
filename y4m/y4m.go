// Package y4m reads and writes YUV4MPEG2 files, which hold uncompressed video.
// Tools such as FFmpeg and most encoders exchange pictures in this format.
package y4m

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"fmt"
	"image"
	"io"
	"math"
	"math/bits"
	"strconv"
	"strings"
	"time"

	"github.com/notnil/vid"
)

func broken(format string, args ...any) error {
	return &vid.FormatError{Format: "y4m", Reason: fmt.Sprintf(format, args...)}
}

// Header describes the pictures of a file.
type Header struct {
	Width, Height int

	// RateNum and RateDen are the frames per second as a fraction.
	RateNum, RateDen int

	// Subsampling is the format of the chroma planes, unless Mono is set.
	Subsampling image.YCbCrSubsampleRatio
	Mono        bool

	// Depth is the number of bits per sample, from 8 to 16.
	Depth int
}

var ratios = map[string]image.YCbCrSubsampleRatio{
	"420": image.YCbCrSubsampleRatio420, "422": image.YCbCrSubsampleRatio422, "444": image.YCbCrSubsampleRatio444,
	"411": image.YCbCrSubsampleRatio411, "440": image.YCbCrSubsampleRatio440,
}

// chroma returns the size of the chroma planes.
func (h *Header) chroma() (w, ht int) {
	if h.Mono {
		return 0, 0
	}
	switch h.Subsampling {
	case image.YCbCrSubsampleRatio420:
		return (h.Width + 1) / 2, (h.Height + 1) / 2
	case image.YCbCrSubsampleRatio422:
		return (h.Width + 1) / 2, h.Height
	case image.YCbCrSubsampleRatio440:
		return h.Width, (h.Height + 1) / 2
	case image.YCbCrSubsampleRatio411:
		return (h.Width + 3) / 4, h.Height
	}
	return h.Width, h.Height
}

// time returns when frame n is shown.
func (h *Header) time(n int) time.Duration {
	hi, lo := bits.Mul64(uint64(n), uint64(h.RateDen)*uint64(time.Second))
	if hi >= uint64(h.RateNum) {
		return math.MaxInt64
	}
	q, _ := bits.Div64(hi, lo, uint64(h.RateNum))
	return time.Duration(q)
}

// Reader returns the frames of a file.
type Reader struct {
	Header Header

	r    *bufio.Reader
	n    int
	raw  []byte
	pool []image.Image
}

// maxPixels limits the size of pictures.
const maxPixels = 1 << 28

// NewReader reads the header of a file.
func NewReader(r io.Reader) (*Reader, error) {
	x := &Reader{r: bufio.NewReaderSize(r, 1<<16)}
	line, err := x.line()
	if err != nil {
		return nil, err
	}
	fields := strings.Fields(line)
	if len(fields) == 0 || fields[0] != "YUV4MPEG2" {
		return nil, broken("no YUV4MPEG2 at the start")
	}
	h := &x.Header
	*h = Header{RateNum: 25, RateDen: 1, Depth: 8, Subsampling: image.YCbCrSubsampleRatio420}
	for _, f := range fields[1:] {
		v := f[1:]
		switch f[0] {
		case 'W':
			h.Width, err = strconv.Atoi(v)
		case 'H':
			h.Height, err = strconv.Atoi(v)
		case 'F':
			a, b, _ := strings.Cut(v, ":")
			n, e1 := strconv.Atoi(a)
			d, e2 := strconv.Atoi(b)
			if e1 != nil || e2 != nil || n < 0 || d < 0 || n > math.MaxInt32 || d > math.MaxInt32 {
				return nil, broken("frame rate %q", v)
			}
			if n > 0 && d > 0 {
				h.RateNum, h.RateDen = n, d
			}
		case 'C':
			err = h.colors(v)
		}
		if err != nil {
			return nil, broken("parameter %q", f)
		}
	}
	if h.Width <= 0 || h.Height <= 0 || h.Width > maxPixels/h.Height {
		return nil, broken("size of %dx%d", h.Width, h.Height)
	}
	return x, nil
}

func (h *Header) colors(v string) error {
	if rest, ok := strings.CutPrefix(v, "mono"); ok {
		h.Mono = true
		if rest != "" {
			return h.depth(rest)
		}
		return nil
	}
	if len(v) < 3 {
		return broken("color format %q", v)
	}
	r, ok := ratios[v[:3]]
	if !ok || strings.HasPrefix(v, "444alpha") {
		return broken("color format %q", v)
	}
	h.Subsampling = r
	if rest, ok := strings.CutPrefix(v[3:], "p"); ok && rest != "" && rest[0] >= '0' && rest[0] <= '9' {
		return h.depth(rest)
	}
	return nil
}

func (h *Header) depth(s string) error {
	n, err := strconv.Atoi(s)
	if err != nil || n < 8 || n > 16 {
		return broken("depth %q", s)
	}
	h.Depth = n
	return nil
}

// line reads up to a newline.
func (x *Reader) line() (string, error) {
	b, err := x.r.ReadSlice('\n')
	if err == bufio.ErrBufferFull {
		return "", broken("long header")
	}
	if err == io.EOF && len(b) > 0 {
		err = io.ErrUnexpectedEOF
	}
	if err != nil {
		return "", err
	}
	return string(b[:len(b)-1]), nil
}

// Next returns the next frame, or io.EOF after the last one. Every frame is a
// key frame.
func (x *Reader) Next() (*vid.Frame, error) {
	line, err := x.line()
	if err != nil {
		return nil, err
	}
	if !strings.HasPrefix(line, "FRAME") {
		return nil, broken("no FRAME before a picture")
	}
	h := &x.Header
	cw, ch := h.chroma()
	var m image.Image
	if n := len(x.pool); n > 0 {
		m, x.pool = x.pool[n-1], x.pool[:n-1]
	} else {
		// Huge headers in short files should not take much memory.
		if h.Width*h.Height > 1<<24 {
			if _, err := x.r.Peek(min(h.Width*h.Height, 1<<16)); err != nil {
				return nil, io.ErrUnexpectedEOF
			}
		}
		m = h.image(cw, ch)
	}
	read := func(b []byte) {
		if err == nil {
			_, err = io.ReadFull(x.r, b)
		}
	}
	switch m := m.(type) {
	case *image.Gray:
		read(m.Pix)
	case *image.YCbCr:
		read(m.Y)
		read(m.Cb)
		read(m.Cr)
	case *vid.YCbCr16:
		for _, p := range [][]uint16{m.Y, m.Cb, m.Cr} {
			for len(p) > 0 && err == nil {
				n := min(len(p), 1<<15)
				if x.raw == nil {
					x.raw = make([]byte, 1<<16)
				}
				read(x.raw[:2*n])
				for i := range p[:n] {
					p[i] = binary.LittleEndian.Uint16(x.raw[2*i:])
				}
				p = p[n:]
			}
		}
	}
	if err != nil {
		if err == io.EOF {
			err = io.ErrUnexpectedEOF
		}
		return nil, err
	}
	f := &vid.Frame{Image: m, PTS: h.time(x.n), Duration: h.time(x.n+1) - h.time(x.n), Key: true}
	f.OnRelease = func() { x.pool = append(x.pool, m) }
	x.n++
	return f, nil
}

func (h *Header) image(cw, ch int) image.Image {
	r := image.Rect(0, 0, h.Width, h.Height)
	n, c := h.Width*h.Height, cw*ch
	if h.Depth > 8 {
		b := make([]uint16, n+2*c)
		return &vid.YCbCr16{Y: b[:n:n], Cb: b[n : n+c : n+c], Cr: b[n+c:], YStride: h.Width, CStride: cw,
			SubsampleRatio: h.Subsampling, Rect: r, Depth: h.Depth, Mono: h.Mono}
	}
	b := make([]byte, n+2*c)
	if h.Mono {
		return &image.Gray{Pix: b, Stride: h.Width, Rect: r}
	}
	return &image.YCbCr{Y: b[:n:n], Cb: b[n : n+c : n+c], Cr: b[n+c:], YStride: h.Width, CStride: cw,
		SubsampleRatio: h.Subsampling, Rect: r}
}

// Writer writes frames to a file.
type Writer struct {
	w      io.Writer
	h      Header
	header bool
	line   []byte
}

// NewWriter returns a writer. The first frame decides about the format of the
// pictures; from the header only the frame rate is used.
func NewWriter(w io.Writer, h Header) *Writer {
	if h.RateNum <= 0 || h.RateDen <= 0 {
		h.RateNum, h.RateDen = 25, 1
	}
	return &Writer{w: w, h: h}
}

// Write adds a frame. Its image must be an *image.YCbCr, an *image.Gray or a
// *vid.YCbCr16, of the same format in each frame.
func (x *Writer) Write(f *vid.Frame) error {
	h := x.h
	switch m := f.Image.(type) {
	case *image.YCbCr:
		h.Subsampling, h.Mono, h.Depth = m.SubsampleRatio, false, 8
	case *image.Gray:
		h.Mono, h.Depth = true, 8
	case *vid.YCbCr16:
		h.Subsampling, h.Mono, h.Depth = m.SubsampleRatio, m.Mono, m.Depth
	default:
		return fmt.Errorf("y4m: cannot write a %T", f.Image)
	}
	b := f.Image.Bounds()
	h.Width, h.Height = b.Dx(), b.Dy()
	var out bytes.Buffer
	if !x.header {
		x.h, x.header = h, true
		name := "mono"
		if !h.Mono {
			name = ""
			for k, r := range ratios {
				if r == h.Subsampling {
					name = k
				}
			}
			if name == "" {
				return fmt.Errorf("y4m: cannot write %v", h.Subsampling)
			}
		}
		if h.Depth > 8 {
			if !h.Mono {
				name += "p"
			}
			name += strconv.Itoa(h.Depth)
		}
		fmt.Fprintf(&out, "YUV4MPEG2 W%d H%d F%d:%d Ip C%s\n", h.Width, h.Height, h.RateNum, h.RateDen, name)
	} else if h != x.h {
		return broken("the format of the pictures changes")
	}
	out.WriteString("FRAME\n")
	if _, err := x.w.Write(out.Bytes()); err != nil {
		return err
	}
	cw, ch := h.chroma()
	switch m := f.Image.(type) {
	case *image.Gray:
		return x.plane(m.Pix[m.PixOffset(b.Min.X, b.Min.Y):], m.Stride, h.Width, h.Height)
	case *image.YCbCr:
		if err := x.plane(m.Y[m.YOffset(b.Min.X, b.Min.Y):], m.YStride, h.Width, h.Height); err != nil {
			return err
		}
		c := m.COffset(b.Min.X, b.Min.Y)
		if err := x.plane(m.Cb[c:], m.CStride, cw, ch); err != nil {
			return err
		}
		return x.plane(m.Cr[c:], m.CStride, cw, ch)
	case *vid.YCbCr16:
		if err := x.deep(m.Y, m.YStride, h.Width, h.Height); err != nil || h.Mono {
			return err
		}
		if err := x.deep(m.Cb, m.CStride, cw, ch); err != nil {
			return err
		}
		return x.deep(m.Cr, m.CStride, cw, ch)
	}
	return nil
}

func (x *Writer) plane(p []byte, stride, w, h int) error {
	if stride == w {
		_, err := x.w.Write(p[:w*h])
		return err
	}
	// One write for several rows.
	for y := 0; y < h; {
		x.line = x.line[:0]
		for ; y < h && (len(x.line) == 0 || len(x.line)+w <= 1<<16); y++ {
			x.line = append(x.line, p[y*stride:][:w]...)
		}
		if _, err := x.w.Write(x.line); err != nil {
			return err
		}
	}
	return nil
}

func (x *Writer) deep(p []uint16, stride, w, h int) error {
	for y := range h {
		x.line = x.line[:0]
		for _, v := range p[y*stride:][:w] {
			x.line = binary.LittleEndian.AppendUint16(x.line, v)
		}
		if _, err := x.w.Write(x.line); err != nil {
			return err
		}
	}
	return nil
}
