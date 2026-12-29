package webm

import (
	"bytes"
	"crypto/md5"
	"fmt"
	"image"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/notnil/vid"
	"github.com/notnil/vid/av1"
	"github.com/notnil/vid/mp4"
	"github.com/notnil/vid/vp8"
	"github.com/notnil/vid/vp9"
)

// TestEncoders writes the output of our encoders, which has packets with
// hidden frames and some that only show one again. This module and FFmpeg must
// read the same pictures from it, at the right times.
func TestEncoders(t *testing.T) {
	const w, h, n = 98, 82, 40
	frame := func(i int) *vid.Frame {
		m := image.NewYCbCr(image.Rect(0, 0, w, h), image.YCbCrSubsampleRatio420)
		for y := range h {
			for x := range w {
				m.Y[y*m.YStride+x] = uint8(x*3 + 2*i + (x*y)>>4)
				m.Cb[y/2*m.CStride+x/2] = uint8(100 + y/2)
				m.Cr[y/2*m.CStride+x/2] = uint8(120 + (x+i)/4)
			}
		}
		return &vid.Frame{Image: m, PTS: time.Duration(i) * 40 * time.Millisecond, Duration: 40 * time.Millisecond}
	}
	for i, codec := range []vid.Codec{vid.VP8, vid.VP9, vid.AV1, vid.VP9, vid.AV1} {
		var e vid.Encoder
		var err error
		switch codec {
		case vid.VP8:
			e, err = vp8.NewEncoder(vp8.EncoderOptions{Width: w, Height: h, RateNum: 25, RateDen: 1})
		case vid.VP9:
			e, err = vp9.NewEncoder(vp9.EncoderOptions{Width: w, Height: h, RateNum: 25, RateDen: 1})
		default:
			e, err = av1.NewEncoder(av1.EncoderOptions{Width: w, Height: h, RateNum: 25, RateDen: 1})
		}
		if err != nil {
			t.Fatal(err)
		}
		name := filepath.Join(t.TempDir(), "x.webm")
		f, err := os.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		var out vid.Muxer
		if i > 2 {
			out, err = mp4.NewWriter(f, e.Stream())
		} else {
			out, err = NewWriter(f, e.Stream())
		}
		if err != nil {
			t.Fatal(err)
		}
		write := func(packets []vid.Packet, err error) {
			for _, p := range packets {
				if err == nil {
					err = out.Write(p)
				}
			}
			if err != nil {
				t.Fatal(err)
			}
		}
		for i := range n {
			write(e.Encode(frame(i)))
		}
		write(e.Flush())
		if err := out.Close(); err != nil {
			t.Fatal(err)
		}
		f.Close()

		data, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		r, err := vid.Open(bytes.NewReader(data))
		if err != nil {
			t.Fatal(err)
		}
		var sums []string
		for i := 0; ; i++ {
			f, err := r.Next()
			if err == io.EOF {
				break
			}
			if err != nil {
				t.Fatal(err)
			}
			if want := time.Duration(i) * 40 * time.Millisecond; f.PTS != want {
				t.Errorf("%s: frame %d is at %v", codec, i, f.PTS)
			}
			m := f.Image.(*image.YCbCr)
			sum := md5.New()
			for y := range h {
				sum.Write(m.Y[y*m.YStride:][:w])
			}
			for _, p := range [][]uint8{m.Cb, m.Cr} {
				for y := range h / 2 {
					sum.Write(p[y*m.CStride:][:w/2])
				}
			}
			sums = append(sums, fmt.Sprintf("%x", sum.Sum(nil)))
			f.Release()
		}
		if len(sums) != n {
			t.Errorf("%s: %d frames instead of %d", codec, len(sums), n)
		}
		if _, err := exec.LookPath("ffmpeg"); err != nil {
			continue
		}
		raw, err := exec.Command("ffmpeg", "-v", "error", "-xerror", "-i", name, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-").Output()
		if err != nil {
			t.Fatalf("%s: FFmpeg: %v", codec, err)
		}
		var theirs []string
		for p := range slices.Chunk(raw, w*h*3/2) {
			theirs = append(theirs, fmt.Sprintf("%x", md5.Sum(p)))
		}
		if !slices.Equal(sums, theirs) {
			t.Errorf("%s: FFmpeg decodes other frames", codec)
		}
	}
}
