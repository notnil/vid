package y4m

import (
	"bytes"
	"image"
	"io"
	"os/exec"
	"reflect"
	"testing"
	"time"

	"github.com/notnil/vid"
)

func TestRoundTrip(t *testing.T) {
	r := image.Rect(0, 0, 5, 3)
	var images []image.Image
	fill := func(b []byte) {
		for i := range b {
			b[i] = byte(i*37 + 5)
		}
	}
	for _, s := range ratios {
		m := image.NewYCbCr(r, s)
		fill(m.Y)
		fill(m.Cb)
		fill(m.Cr)
		images = append(images, m)
		h := Header{Width: 5, Height: 3, Subsampling: s, Depth: 10}
		d := h.image(h.chroma()).(*vid.YCbCr16)
		for i := range d.Y {
			d.Y[i] = uint16(i * 13)
		}
		images = append(images, d)
	}
	g := image.NewGray(r)
	fill(g.Pix)
	images = append(images, g)
	for _, m := range images {
		var b bytes.Buffer
		w := NewWriter(&b, Header{RateNum: 30000, RateDen: 1001})
		for range 3 {
			if err := w.Write(&vid.Frame{Image: m}); err != nil {
				t.Fatal(err)
			}
		}
		x, err := NewReader(&b)
		if err != nil {
			t.Fatal(err)
		}
		for i := range 4 {
			f, err := x.Next()
			if i == 3 {
				if err != io.EOF {
					t.Fatalf("error %v at the end", err)
				}
				break
			}
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(f.Image, m) {
				t.Fatalf("%T differs: %+v, want %+v", m, f.Image, m)
			}
			if want := time.Duration(i) * time.Second * 1001 / 30000; f.PTS != want {
				t.Errorf("PTS %v, want %v", f.PTS, want)
			}
			f.Release()
		}
	}
}

func TestFFmpeg(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg is not installed")
	}
	for _, format := range []string{"yuv420p", "yuv422p", "yuv444p", "gray", "yuv420p10le", "yuv444p12le", "gray10le"} {
		in, err := exec.Command("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=34x18:d=0.2", "-pix_fmt", format, "-strict", "-1", "-f", "yuv4mpegpipe", "-").Output()
		if err != nil {
			t.Fatal(err)
		}
		r, err := NewReader(bytes.NewReader(in))
		if err != nil {
			t.Fatal(format, err)
		}
		var out bytes.Buffer
		w := NewWriter(&out, r.Header)
		n := 0
		for ; ; n++ {
			f, err := r.Next()
			if err == io.EOF {
				break
			}
			if err != nil {
				t.Fatal(format, err)
			}
			if err := w.Write(f); err != nil {
				t.Fatal(err)
			}
		}
		_, a, _ := bytes.Cut(in, []byte("\n"))
		_, b, _ := bytes.Cut(out.Bytes(), []byte("\n"))
		if n != 5 || !bytes.Equal(a, b) {
			t.Errorf("%s: %d frames, or they differ", format, n)
		}
	}
}

func FuzzRead(f *testing.F) {
	f.Add([]byte("YUV4MPEG2 W4 H2 F30:1 Ip C420jpeg\nFRAME\n0123456789ab"))
	f.Add([]byte("YUV4MPEG2 W4 H2 F30:1 Cmono10\nFRAME\n0123456789abcdef"))
	f.Fuzz(func(t *testing.T, data []byte) {
		r, err := NewReader(bytes.NewReader(data))
		if err != nil {
			return
		}
		for {
			f, err := r.Next()
			if err != nil {
				return
			}
			f.Release()
		}
	})
}
