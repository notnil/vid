package h265

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"image"
	"image/color"
	"runtime"
	"testing"
	"time"

	"github.com/notnil/vid"
)

func scenes(w, h, n int) (frames []image.Image) {
	for i := range n {
		frames = append(frames, scene(w, h, i))
	}
	return frames
}

// stream encodes frames and returns the packets.
func stream(t testing.TB, o EncoderOptions, frames []image.Image, keys ...int) (all []vid.Packet) {
	t.Helper()
	b := frames[0].Bounds()
	o.Width, o.Height = b.Dx(), b.Dy()
	e, err := NewEncoder(o)
	if err != nil {
		t.Fatal(err)
	}
	add := func(p []vid.Packet, err error) {
		if err != nil {
			t.Fatal(err)
		}
		all = append(all, p...)
	}
	for i, m := range frames {
		f := &vid.Frame{Image: m, PTS: time.Duration(i) * 40 * time.Millisecond, Duration: 40 * time.Millisecond}
		for _, k := range keys {
			f.Key = f.Key || k == i
		}
		add(e.Encode(f))
		if o.LowLatency && len(all) != i+1 {
			t.Fatalf("%d packets after %d frames", len(all), i+1)
		}
	}
	add(e.Flush())
	if len(all) != len(frames) {
		t.Fatalf("%d packets for %d frames", len(all), len(frames))
	}
	return all
}

func sum(list []vid.Packet) string {
	h := sha256.New()
	for _, p := range list {
		fmt.Fprintln(h, p.PTS, p.DTS, p.Key, len(p.Data))
		h.Write(p.Data)
	}
	return fmt.Sprintf("%x", h.Sum(nil)[:8])
}

// The output must not depend on the number of workers, nor on the processor.
func TestEncodeSame(t *testing.T) {
	small, large := scenes(130, 98, 40), scenes(400, 330, 6)
	for _, o := range []struct {
		EncoderOptions
		want string
	}{
		{EncoderOptions{Effort: 1}, "c1944316a6d571dc"},
		{EncoderOptions{Effort: 5}, "bd1ba9298a41acd0"},
		{EncoderOptions{Effort: 8, Quality: 14}, "60e151e42e59f112"},
		{EncoderOptions{Effort: 4, Bitrate: 300_000, RateNum: 25, RateDen: 1}, "db42b8b64efca419"},
		{EncoderOptions{Effort: 3, Width: 400}, "f5b46b649dd34f6c"},
		{EncoderOptions{Effort: 5, Width: 400, LowLatency: true}, "b9ab240a86e20d2b"},
	} {
		frames := small
		if o.Width > 0 {
			frames = large
		}
		// Go may fuse multiplications and additions on other processors, which
		// changes some decisions.
		if runtime.GOARCH != "amd64" && runtime.GOARCH != "386" {
			o.want = sum(stream(t, o.EncoderOptions, frames))
		}
		for _, w := range []int{1, 2, 7} {
			o.Workers = w
			if got := sum(stream(t, o.EncoderOptions, frames)); got != o.want {
				t.Errorf("effort %d, %d workers: %s, not %s", o.Effort, w, got, o.want)
			}
		}
	}
}

func TestEncodeSizes(t *testing.T) {
	for _, s := range [][2]int{{1, 1}, {2, 2}, {15, 17}, {16, 16}, {64, 64}, {65, 129}, {17, 33}, {31, 160}, {200, 9}} {
		check(t, EncoderOptions{}, scenes(s[0], s[1], 9))
		check(t, EncoderOptions{Effort: 1, Quality: 40}, scenes(s[0], s[1], 5))
	}
}

func TestEncodeQualities(t *testing.T) {
	frames := scenes(66, 50, 8)
	last := 1 << 30
	for _, q := range []int{1, 4, 10, 20, 30, 40, 51} {
		n := check(t, EncoderOptions{Quality: q}, frames)
		if n > last {
			t.Errorf("quality %d takes %d bytes, more than %d", q, n, last)
		}
		last = n
	}
}

// Noise at the best quality has the largest coefficients there are.
func TestEncodeNoise(t *testing.T) {
	var frames []image.Image
	seed := uint32(1)
	for i := range 6 {
		m := image.NewYCbCr(image.Rect(0, 0, 80, 64), image.YCbCrSubsampleRatio420)
		for _, p := range [][]uint8{m.Y, m.Cb, m.Cr} {
			for k := range p {
				seed = seed*1664525 + 1013904223
				p[k] = uint8(seed >> 24)
				if i&1 == 1 { // only the extremes
					p[k] = uint8(int8(p[k]) >> 7)
				}
			}
		}
		frames = append(frames, m)
	}
	for _, effort := range []int{1, 5, 9} {
		for _, q := range []int{1, 25} {
			check(t, EncoderOptions{Quality: q, Effort: effort}, frames)
		}
	}
}

func TestEncodeLowLatency(t *testing.T) {
	frames := scenes(98, 82, 20)
	check(t, EncoderOptions{LowLatency: true}, frames)
	for _, p := range stream(t, EncoderOptions{LowLatency: true, Bitrate: 200_000}, frames) {
		if p.DTS != p.PTS {
			t.Fatalf("DTS %v with PTS %v", p.DTS, p.PTS)
		}
	}
}

func TestEncodeKeys(t *testing.T) {
	keys := map[time.Duration]bool{}
	for _, p := range stream(t, EncoderOptions{KeyInterval: 12}, scenes(98, 82, 40), 7) {
		if p.Key {
			keys[p.PTS/(40*time.Millisecond)] = true
		}
	}
	for _, k := range []time.Duration{0, 7, 19, 31} {
		if !keys[k] {
			t.Errorf("frame %d is not a key frame, but %v are", k, keys)
		}
	}
}

func TestEncodeStartCodes(t *testing.T) {
	frames := scenes(98, 82, 12)
	var raw []byte
	for _, p := range stream(t, EncoderOptions{StartCodes: true}, frames) {
		raw = append(raw, p.Data...)
	}
	r, err := NewReader(bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	d, err := NewDecoder(r.Streams()[0].Config, nil)
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for {
		p, err := r.Next()
		if err != nil {
			break
		}
		list, err := d.Decode(p)
		if err != nil {
			t.Fatal(err)
		}
		n += len(list)
	}
	list, err := d.Flush()
	if err != nil {
		t.Fatal(err)
	}
	if n += len(list); n != len(frames) {
		t.Fatalf("%d frames, not %d", n, len(frames))
	}
}

// Other kinds of images are converted.
func TestEncodeImages(t *testing.T) {
	b := image.Rect(3, 5, 53, 45)
	gray, rgba := image.NewGray(b), image.NewRGBA(b)
	yuv := image.NewYCbCr(b, image.YCbCrSubsampleRatio444)
	c := color.YCbCr{Y: 120, Cb: 90, Cr: 170}
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			gray.SetGray(x, y, color.Gray{120})
			rgba.Set(x, y, c)
			yuv.Y[yuv.YOffset(x, y)], yuv.Cb[yuv.COffset(x, y)], yuv.Cr[yuv.COffset(x, y)] = c.Y, c.Cb, c.Cr
		}
	}
	for _, m := range []image.Image{gray, rgba, yuv} {
		p := stream(t, EncoderOptions{Quality: 5}, []image.Image{m})
		e, _ := NewEncoder(EncoderOptions{Width: b.Dx(), Height: b.Dy()})
		d, err := NewDecoder(e.Stream().Config, nil)
		if err != nil {
			t.Fatal(err)
		}
		list, err := d.Decode(p[0])
		if err != nil {
			t.Fatal(err)
		}
		more, err := d.Flush()
		if err != nil {
			t.Fatal(err)
		}
		got := append(list, more...)[0].Image.(*image.YCbCr)
		want := c
		if m == gray {
			want = color.YCbCr{Y: 120, Cb: 128, Cr: 128}
		}
		g := got.YCbCrAt(got.Rect.Min.X+20, got.Rect.Min.Y+20)
		near := func(a, b uint8) bool { return max(a, b)-min(a, b) <= 2 }
		if !near(g.Y, want.Y) || !near(g.Cb, want.Cb) || !near(g.Cr, want.Cr) {
			t.Errorf("%T: %v, not %v", m, g, want)
		}
	}
}

func TestEncodeErrors(t *testing.T) {
	for _, o := range []EncoderOptions{{}, {Width: 16}, {Width: 1 << 20, Height: 16}, {Width: 16, Height: 16, Effort: 10}, {Width: 16, Height: 16, Quality: 52}} {
		if _, err := NewEncoder(o); err == nil {
			t.Errorf("%+v: no error", o)
		}
	}
	e, _ := NewEncoder(EncoderOptions{Width: 16, Height: 16})
	if _, err := e.Encode(&vid.Frame{Image: scene(17, 16, 0)}); err == nil {
		t.Error("no error for a wrong size")
	}
	if _, err := e.Encode(&vid.Frame{Image: scene(16, 16, 0), PTS: 5}); err != nil {
		t.Error(err)
	}
	if _, err := e.Encode(&vid.Frame{Image: scene(16, 16, 0), PTS: 5}); err == nil {
		t.Error("no error for a time that repeats")
	}
}
