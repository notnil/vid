package h265

import (
	"image"
	"os"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/notnil/vid"
	"github.com/notnil/vid/y4m"
)

// scene draws moving shapes and noise.
func scene(w, h, n int) *image.YCbCr {
	m := image.NewYCbCr(image.Rect(0, 0, w, h), image.YCbCrSubsampleRatio420)
	seed := uint32(n + 1)
	for y := range h {
		for x := range w {
			v := (x+2*n)*3/2 + (y-n)*2
			if dx, dy := x-w/2-n*3, y-h/2+n; dx*dx+dy*dy < h*h/9 {
				v = 200 - (dx*dy)>>4
			}
			if x > 3*w/4 {
				seed = seed*1664525 + 1013904223
				v += int(seed >> 28)
			}
			m.Y[y*m.YStride+x] = uint8(v)
		}
	}
	for y := range (h + 1) / 2 {
		for x := range (w + 1) / 2 {
			m.Cb[y*m.CStride+x], m.Cr[y*m.CStride+x] = uint8(100+(x+n)/4), uint8(150-(y+n)/3)
		}
	}
	return m
}

// check encodes frames, decodes the packets and compares the pictures with
// those that the encoder has.
func check(t *testing.T, o EncoderOptions, frames []image.Image) (size int) {
	t.Helper()
	made := map[time.Duration]*image.YCbCr{}
	var mu sync.Mutex
	inspect = func(j *job) {
		m := j.cur.image().(*image.YCbCr)
		c := *m
		c.Y, c.Cb, c.Cr = slices.Clone(m.Y), slices.Clone(m.Cb), slices.Clone(m.Cr)
		mu.Lock()
		made[j.src.PTS] = &c
		mu.Unlock()
	}
	defer func() { inspect = nil }()
	b := frames[0].Bounds()
	o.Width, o.Height = b.Dx(), b.Dy()
	e, err := NewEncoder(o)
	if err != nil {
		t.Fatal(err)
	}
	s := e.Stream()
	d, err := NewDecoder(s.Config, nil)
	if err != nil {
		t.Fatal(err)
	}
	shown := 0
	last := time.Duration(-1 << 62)
	decode := func(list []vid.Packet, err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		show := func(list []*vid.Frame, err error) {
			t.Helper()
			if err != nil {
				t.Fatal(err)
			}
			for _, f := range list {
				if f.Damaged {
					t.Fatalf("the frame at %v is damaged", f.PTS)
				}
				if want := time.Duration(shown) * 40 * time.Millisecond; f.PTS != want {
					t.Fatalf("frame at %v, want %v", f.PTS, want)
				}
				shown++
				mu.Lock()
				w := made[f.PTS]
				delete(made, f.PTS)
				mu.Unlock()
				g := f.Image.(*image.YCbCr)
				for p := range 3 {
					ga, wa, gs, ws, n := g.Y, w.Y, g.YStride, w.YStride, 16
					if p > 0 {
						ga, wa, gs, ws, n = [][]uint8{g.Cb, g.Cr}[p-1], [][]uint8{w.Cb, w.Cr}[p-1], g.CStride, w.CStride, 8
					}
					bw, bh := (b.Dx()*n+15)/16, (b.Dy()*n+15)/16
					for y := range bh {
						for x := range bw {
							if ga[y*gs+x] != wa[y*ws+x] {
								t.Fatalf("frame at %v, plane %d: sample %d,%d (macroblock %d,%d) is %d, not %d", f.PTS, p, x, y, x/n, y/n, ga[y*gs+x], wa[y*ws+x])
							}
						}
					}
				}
				f.Release()
			}
		}
		for _, p := range list {
			size += len(p.Data)
			if p.DTS < last || p.DTS > p.PTS {
				t.Fatalf("DTS %v after %v with PTS %v", p.DTS, last, p.PTS)
			}
			last = p.DTS
			show(d.Decode(p))
		}
		if list == nil {
			show(d.Flush())
		}
	}
	for i, m := range frames {
		decode(e.Encode(&vid.Frame{Image: m, PTS: time.Duration(i) * 40 * time.Millisecond, Duration: 40 * time.Millisecond}))
	}
	decode(e.Flush())
	decode(nil, nil)
	if shown != len(frames) {
		t.Fatalf("%d of %d frames", shown, len(frames))
	}
	return size
}

func TestEncode(t *testing.T) {
	var frames []image.Image
	for i := range 20 {
		frames = append(frames, scene(98, 82, i))
	}
	for effort := 1; effort <= 9; effort++ {
		t.Logf("effort %d: %d bytes", effort, check(t, EncoderOptions{Effort: effort}, frames))
	}
}

// TestEncodeFile does the same with the file named by Y4M_FILE.
func TestEncodeFile(t *testing.T) {
	f, err := os.Open(os.Getenv("Y4M_FILE"))
	if err != nil {
		t.Skip("Y4M_FILE is not set")
	}
	r, err := y4m.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	var frames []image.Image
	for range 20 {
		f, err := r.Next()
		if err != nil {
			break
		}
		frames = append(frames, f.Image)
	}
	for _, effort := range []int{1, 2, 3, 5, 9} {
		t.Logf("effort %d: %d bytes", effort, check(t, EncoderOptions{Effort: effort}, frames))
	}
}
