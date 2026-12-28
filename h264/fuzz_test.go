package h264

import (
	"bytes"
	"image"
	"os"
	"path/filepath"
	"testing"

	"github.com/notnil/vid"
)

// FuzzDecode decodes damaged streams, with one worker and with several, which
// must agree.
func FuzzDecode(f *testing.F) {
	files, _ := filepath.Glob("testdata/*.264")
	for _, name := range files {
		data, err := os.ReadFile(name)
		if err != nil {
			f.Fatal(err)
		}
		f.Add(data)
	}
	if dir := os.Getenv("H264_STREAMS"); dir != "" {
		files, _ := filepath.Glob(filepath.Join(dir, "*", "*.264"))
		for _, name := range files {
			if data, err := os.ReadFile(name); err == nil && len(data) < 40_000 {
				f.Add(data)
			}
		}
	}
	for _, o := range []EncoderOptions{{Effort: 1, StartCodes: true}, {Effort: 6, StartCodes: true}} {
		var data []byte
		for _, p := range stream(f, o, scenes(50, 34, 8)) {
			data = append(data, p.Data...)
		}
		f.Add(data)
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		var sums [2][]byte
		for i, workers := range []int{1, 3} {
			n := 0
			r, err := NewReader(bytes.NewReader(data))
			if err != nil {
				return
			}
			d, _ := NewDecoder(nil, &DecoderOptions{Workers: workers})
			for more := true; more; {
				// Players go on after errors.
				p, err := r.Next()
				var frames []*vid.Frame
				if more = err == nil; more {
					frames, _ = d.Decode(p)
				} else {
					frames, _ = d.Flush()
				}
				for _, f := range frames {
					b := f.Image.Bounds()
					if n += b.Dx() * b.Dy(); n < 1<<21 {
						sums[i] = raw(sums[i], f.Image)
						sums[i] = append(sums[i], byte(flag(f.Damaged)))
					}
					f.Release()
				}
				more = more && n < 1<<23
			}
		}
		if !bytes.Equal(sums[0], sums[1]) {
			i := 0
			for i < min(len(sums[0]), len(sums[1])) && sums[0][i] == sums[1][i] {
				i++
			}
			t.Logf("they differ from byte %d", i)
			t.Fatalf("%d bytes with one worker, %d with three", len(sums[0]), len(sums[1]))
		}
	})
}

// FuzzEncode encodes any small pictures with any options. The decoder must
// make the pictures that the encoder has.
func FuzzEncode(f *testing.F) {
	f.Add([]byte("some pictures, or what goes for them"), uint8(20), uint8(20), uint8(5), uint8(25), false)
	f.Add(bytes.Repeat([]byte{0, 255, 3}, 700), uint8(33), uint8(18), uint8(9), uint8(1), false)
	f.Add([]byte{255}, uint8(33), uint8(18), uint8(2), uint8(1), true)
	f.Fuzz(func(t *testing.T, data []byte, w, h, effort, quality uint8, low bool) {
		o := EncoderOptions{Effort: 1 + int(effort)%9, Quality: 1 + int(quality)%51, LowLatency: low}
		var frames []image.Image
		at := 0
		for range 6 {
			m := image.NewYCbCr(image.Rect(0, 0, 1+int(w)%64, 1+int(h)%64), image.YCbCrSubsampleRatio420)
			for _, p := range [][]uint8{m.Y, m.Cb, m.Cr} {
				for i := range p {
					if len(data) > 0 {
						p[i] = data[at%len(data)] + uint8(at/len(data))
						at++
					}
				}
			}
			frames = append(frames, m)
		}
		check(t, o, frames)
	})
}
