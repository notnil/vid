package vp8

import (
	"bytes"
	"image"
	"math"
	"testing"
	"time"

	"github.com/notnil/vid"
)

// scene draws a frame of a moving texture with an object in front.
func scene(w, h, n int) *image.YCbCr {
	m := image.NewYCbCr(image.Rect(0, 0, w, h), image.YCbCrSubsampleRatio420)
	for y := range h {
		for x := range w {
			u, v := float64(x)+1.75*float64(n), float64(y)+0.5*float64(n)
			c := 120 + 50*math.Sin(u/9) + 40*math.Cos(v/7+u/31) + 12*math.Sin(u*1.3)*math.Cos(v*1.1)
			if dx, dy := x-w/2-3*n, y-h/2+n; dx*dx+dy*dy < h*h/16 {
				c = 200 - float64(dx*dy%23)*3
			}
			m.Y[y*m.YStride+x] = uint8(min(max(c, 0), 255))
		}
	}
	for y := range (h + 1) / 2 {
		for x := range (w + 1) / 2 {
			m.Cb[y*m.CStride+x] = uint8(128 + 40*math.Sin(float64(x+n)/11))
			m.Cr[y*m.CStride+x] = uint8(128 + 40*math.Cos(float64(y+n)/13))
		}
	}
	return m
}

func scenes(w, h, n int) (frames []image.Image) {
	for i := range n {
		frames = append(frames, scene(w, h, i))
	}
	return frames
}

// stream encodes frames and returns the packets.
func stream(t testing.TB, o EncoderOptions, frames []image.Image) (all []vid.Packet) {
	t.Helper()
	b := frames[0].Bounds()
	o.Width, o.Height = b.Dx(), b.Dy()
	e, err := NewEncoder(o)
	if err != nil {
		t.Fatal(err)
	}
	for i, m := range frames {
		p, err := e.Encode(&vid.Frame{Image: m, PTS: time.Duration(i) * 40 * time.Millisecond, Duration: 40 * time.Millisecond})
		if err != nil {
			t.Fatal(err)
		}
		all = append(all, p...)
	}
	p, err := e.Flush()
	if err != nil {
		t.Fatal(err)
	}
	return append(all, p...)
}

func psnr(a, b *image.YCbCr) float64 {
	s := 0.0
	r := a.Rect
	for y := range r.Dy() {
		for x := range r.Dx() {
			d := float64(a.Y[y*a.YStride+x]) - float64(b.Y[y*b.YStride+x])
			s += d * d
		}
	}
	return 10 * math.Log10(255*255*float64(r.Dx()*r.Dy())/(s+1e-9))
}

// TestEncode checks that the decoder makes the pictures that the encoder has,
// for all levels of effort, and that they look like the source.
func TestEncode(t *testing.T) {
	frames := scenes(150, 98, 12)
	for effort := 1; effort <= 9; effort++ {
		var made [][]byte
		inspect = func(m *image.YCbCr) { made = append(made, raw(nil, m)) }
		packets := stream(t, EncoderOptions{Effort: effort}, frames)
		inspect = nil
		d := NewDecoder(nil)
		size, n := 0, 0
		low := 100.0
		check := func(fs []*vid.Frame, err error) {
			if err != nil {
				t.Fatal(err)
			}
			for _, f := range fs {
				m := f.Image.(*image.YCbCr)
				if f.Damaged {
					t.Errorf("effort %d: frame %d is damaged", effort, n)
				}
				if !bytes.Equal(raw(nil, m), made[n]) {
					t.Fatalf("effort %d: frame %d is not what the encoder has", effort, n)
				}
				low = min(low, psnr(m, frames[n].(*image.YCbCr)))
				n++
				f.Release()
			}
		}
		for _, p := range packets {
			size += len(p.Data)
			check(d.Decode(p))
		}
		check(d.Flush())
		t.Logf("effort %d: %d bytes, at least %.1f dB", effort, size, low)
		if n != len(frames) || low < 28 {
			t.Errorf("effort %d: %d frames, at least %.1f dB", effort, n, low)
		}
	}
}
