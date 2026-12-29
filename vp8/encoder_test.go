package vp8

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"image"
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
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

// check encodes frames and checks that the decoder makes the pictures that the
// encoder has, and that they look like the source. It returns the stream.
func check(t testing.TB, o EncoderOptions, frames []image.Image, least float64) []vid.Packet {
	t.Helper()
	var made [][]byte
	inspect = func(m *image.YCbCr) { made = append(made, raw(nil, m)) }
	packets := stream(t, o, frames)
	inspect = nil
	d := NewDecoder(nil)
	n, size, low := 0, 0, 100.0
	look := func(fs []*vid.Frame, err error) {
		if err != nil {
			t.Fatal(err)
		}
		for _, f := range fs {
			m := f.Image.(*image.YCbCr)
			if f.Damaged {
				t.Errorf("%+v: frame %d is damaged", o, n)
			}
			if !bytes.Equal(raw(nil, m), made[n]) {
				t.Fatalf("%+v: frame %d is not what the encoder has", o, n)
			}
			if want := time.Duration(n) * 40 * time.Millisecond; f.PTS != want {
				t.Errorf("%+v: frame %d is at %v, not at %v", o, n, f.PTS, want)
			}
			if src, ok := frames[n].(*image.YCbCr); ok {
				low = min(low, psnr(m, src))
			}
			n++
			f.Release()
		}
	}
	for _, p := range packets {
		size += len(p.Data)
		look(d.Decode(p))
	}
	look(d.Flush())
	if n != len(frames) || low < least {
		t.Errorf("%+v: %d frames, at least %.1f dB", o, n, low)
	}
	t.Logf("%+v: %d bytes, at least %.1f dB", o, size, low)
	return packets
}

func join(packets []vid.Packet) (all []byte) {
	for _, p := range packets {
		all = append(all, p.Data...)
	}
	return all
}

func TestEncode(t *testing.T) {
	frames := scenes(150, 98, 14)
	for effort := 1; effort <= 9; effort++ {
		if testing.Short() && effort%4 != 1 {
			continue
		}
		check(t, EncoderOptions{Effort: effort}, frames, 28)
	}
	for _, q := range []int{1, 10, 50, 63} {
		check(t, EncoderOptions{Quality: q}, frames, 45-0.4*float64(q))
	}
}

// TestEncodeSizes checks pictures with parts of macroblocks at the edges, and
// ones that are smaller than a macroblock.
func TestEncodeSizes(t *testing.T) {
	for _, s := range [][2]int{{1, 1}, {2, 3}, {15, 17}, {16, 16}, {33, 8}, {8, 70}, {175, 143}, {40, 530}} {
		check(t, EncoderOptions{Effort: 7}, scenes(s[0], s[1], 5), 25)
		check(t, EncoderOptions{Effort: 1, LowLatency: true}, scenes(s[0], s[1], 3), 25)
	}
}

// TestEncodeNoise uses pictures that nothing can be predicted from.
func TestEncodeNoise(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	var frames []image.Image
	for range 4 {
		m := image.NewYCbCr(image.Rect(0, 0, 90, 70), image.YCbCrSubsampleRatio420)
		for _, p := range [][]byte{m.Y, m.Cb, m.Cr} {
			for i := range p {
				p[i] = uint8(r.IntN(2) * 255)
			}
		}
		frames = append(frames, m)
	}
	for _, q := range []int{1, 63} {
		check(t, EncoderOptions{Quality: q, Effort: 6}, frames, 5)
	}
}

// TestSame checks that the output does not depend on the number of workers, or
// on the instructions of the processor.
func TestSame(t *testing.T) {
	frames := scenes(200, 180, 16)
	for _, o := range []EncoderOptions{{Effort: 1}, {Effort: 5}, {Effort: 9}, {Bitrate: 300000, Effort: 3}, {LowLatency: true, Bitrate: 300000}} {
		o.Workers = 1
		want := join(stream(t, o, frames))
		o.Workers = 5
		if !bytes.Equal(want, join(stream(t, o, frames))) {
			t.Errorf("%+v: the output depends on the number of workers", o)
		}
	}
}

// TestGolden checks that the output is the same with and without SIMD. The
// lookahead calculates with floats, which some processors round differently.
func TestGolden(t *testing.T) {
	if runtime.GOARCH != "amd64" && runtime.GOARCH != "386" {
		t.Skip("floats may be fused")
	}
	h := sha256.New()
	for effort := 1; effort <= 9; effort += 2 {
		h.Write(join(stream(t, EncoderOptions{Effort: effort}, scenes(150, 98, 14))))
	}
	const want = "d18d624f3f3c1daa"
	if got := hex.EncodeToString(h.Sum(nil)[:8]); got != want {
		t.Errorf("the output has changed: %s, not %s", got, want)
	}
}

func TestEncodeOptions(t *testing.T) {
	for _, o := range []EncoderOptions{{}, {Width: 16384, Height: 10}, {Width: 10, Height: -1}, {Width: 10, Height: 10, Quality: 64},
		{Width: 10, Height: 10, Effort: 10}, {Width: 10, Height: 10, Bitrate: -1}} {
		if _, err := NewEncoder(o); err == nil {
			t.Errorf("%+v: no error", o)
		}
	}
	e, err := NewEncoder(EncoderOptions{Width: 32, Height: 32, LowLatency: true})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := e.Encode(&vid.Frame{Image: scene(32, 30, 0)}); err == nil {
		t.Error("no error for a frame of another size")
	}
	for i := range 3 {
		p, err := e.Encode(&vid.Frame{Image: scene(32, 32, i), PTS: time.Duration(i + 1), Key: i == 2})
		if err != nil || len(p) != 1 || p[0].Key != (i != 1) {
			t.Errorf("frame %d: %v, %d packets", i, err, len(p))
		}
	}
	if _, err := e.Encode(&vid.Frame{Image: scene(32, 32, 0), PTS: 1}); err == nil {
		t.Error("no error for a time that goes back")
	}
	if p, err := e.Flush(); err != nil || len(p) != 0 {
		t.Errorf("flush: %v, %d packets", err, len(p))
	}
	// After a flush, the encoder starts anew.
	p, err := e.Encode(&vid.Frame{Image: scene(32, 32, 0), PTS: 9})
	if err != nil || len(p) != 1 || !p[0].Key {
		t.Errorf("after a flush: %v, %d packets", err, len(p))
	}
	// Other images are converted.
	m := image.NewRGBA(image.Rect(0, 0, 40, 40))
	for i := range m.Pix {
		m.Pix[i] = uint8(i / 40)
	}
	check(t, EncoderOptions{}, []image.Image{m, m}, 0)
}

func TestKeys(t *testing.T) {
	keys := func(o EncoderOptions, frames []image.Image) (at []int) {
		for _, p := range check(t, o, frames, 20) {
			if p.Key {
				at = append(at, int(p.PTS/(40*time.Millisecond)))
			}
		}
		return at
	}
	if got := keys(EncoderOptions{KeyInterval: 6}, scenes(64, 64, 15)); !slices.Equal(got, []int{0, 6, 12}) {
		t.Errorf("key frames at %v", got)
	}
	// A cut to a scene that has nothing in common with the one before.
	frames := scenes(128, 96, 20)
	for i := range 11 {
		m := frames[9+i].(*image.YCbCr)
		for k := range m.Y {
			m.Y[k] = 255 - m.Y[k]/2 ^ uint8(k/m.YStride*9)
		}
	}
	if got := keys(EncoderOptions{}, frames); !slices.Equal(got, []int{0, 9}) {
		t.Errorf("key frames at %v", got)
	}
}

func TestBitrate(t *testing.T) {
	if testing.Short() {
		t.Skip("takes long with the race detector")
	}
	frames := scenes(160, 128, 250)
	for _, low := range []bool{false, true} {
		for _, rate := range []int{100000, 400000} {
			size := len(join(check(t, EncoderOptions{Bitrate: rate, RateNum: 25, RateDen: 1, Effort: 2, LowLatency: low}, frames, 15)))
			if got := size * 8 / 10; got < rate*85/100 || got > rate*115/100 {
				t.Errorf("%d bits per second instead of %d", got, rate)
			}
		}
	}
}

// TestFirstPartition checks what happens when the modes take more space than
// the format allows.
func TestFirstPartition(t *testing.T) {
	defer func(n int) { maxFirst = n }(maxFirst)
	frames := scenes(160, 128, 6)
	largest := 0
	for _, p := range check(t, EncoderOptions{Quality: 4}, frames, 30) {
		largest = max(largest, (int(p.Data[0])|int(p.Data[1])<<8|int(p.Data[2])<<16)>>5)
	}
	maxFirst = largest * 3 / 4
	for _, p := range check(t, EncoderOptions{Quality: 4}, frames, 30) {
		if n := (int(p.Data[0]) | int(p.Data[1])<<8 | int(p.Data[2])<<16) >> 5; n > maxFirst {
			t.Errorf("%d bytes of modes instead of %d", n, maxFirst)
		}
	}
	maxFirst = 20
	e, err := NewEncoder(EncoderOptions{Width: 160, Height: 128, LowLatency: true})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := e.Encode(&vid.Frame{Image: frames[0]}); err != errLarge {
		t.Errorf("the error is %v", err)
	}
}

func FuzzEncode(f *testing.F) {
	f.Add([]byte("some samples that make a picture"), uint8(20), uint8(17), uint8(30), uint8(5), uint16(0))
	f.Add([]byte{0, 255, 0, 255, 255}, uint8(33), uint8(3), uint8(1), uint8(9), uint16(1))
	f.Add([]byte{7, 9, 200}, uint8(16), uint8(48), uint8(63), uint8(1), uint16(900))
	f.Fuzz(func(t *testing.T, data []byte, w, h, quality, effort uint8, more uint16) {
		if len(data) == 0 {
			return
		}
		o := EncoderOptions{Quality: 1 + int(quality)%63, Effort: 1 + int(effort)%9, LowLatency: more&1 != 0, Workers: 1 + int(more>>1&1)}
		if more&4 != 0 {
			o.Bitrate = 1 + int(more)*50
		}
		var frames []image.Image
		k := 0
		for range 4 {
			m := image.NewYCbCr(image.Rect(0, 0, 1+int(w)%50, 1+int(h)%50), image.YCbCrSubsampleRatio420)
			for _, p := range [][]byte{m.Y, m.Cb, m.Cr} {
				for i := range p {
					p[i] = data[k%len(data)] + uint8(k/len(data))
					k++
				}
			}
			frames = append(frames, m)
		}
		check(t, o, frames, 0)
	})
}
