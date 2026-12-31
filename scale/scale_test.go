package scale

import (
	"errors"
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
	"time"

	"github.com/notnil/vid"
)

func noise(w, h int, r image.YCbCrSubsampleRatio) *image.YCbCr {
	rnd := rand.New(rand.NewPCG(uint64(w), uint64(h)))
	m := image.NewYCbCr(image.Rect(0, 0, w, h), r)
	for _, p := range [][]uint8{m.Y, m.Cb, m.Cr} {
		for i := range p {
			// Black and white make the most of overshoot.
			switch v := rnd.Uint32(); {
			case v>>30 == 0:
				p[i] = 0
			case v>>30 == 1:
				p[i] = 255
			default:
				p[i] = uint8(v)
			}
		}
	}
	return m
}

// exact scales a plane with floating point numbers and without any tables.
func exact(p []float64, w, h, dw, dh int, f Filter, step int) []float64 {
	line := func(get func(int) float64, n, dn int, center float64) []float64 {
		// Sizes in samples of luma are multiples of step here.
		ratio := float64(n) / float64(dn)
		wide := max(ratio, 1)
		out := make([]float64, dn)
		for i := range out {
			pos := ((float64(i)*float64(step)+center)*ratio - center) / float64(step)
			sum, all := 0.0, 0.0
			for j := int(pos - 4*wide - 1); j <= int(pos+4*wide+1); j++ {
				c := f.weight((float64(j) - pos) / wide)
				sum += c * get(min(max(j, 0), n-1))
				all += c
			}
			out[i] = sum / all
		}
		return out
	}
	mid := make([]float64, w*dh)
	for x := range w {
		for y, v := range line(func(i int) float64 { return p[i*w+x] }, h, dh, float64(step)/2) {
			mid[y*w+x] = v
		}
	}
	var out []float64
	for y := range dh {
		out = append(out, line(func(i int) float64 { return mid[y*w+i] }, w, dw, 0.5)...)
	}
	return out
}

func floats[T uint8 | uint16](p []T) (f []float64) {
	for _, v := range p {
		f = append(f, float64(v))
	}
	return f
}

func compare[T uint8 | uint16](t *testing.T, what string, got []T, want []float64, top, limit float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d samples, want %d", what, len(got), len(want))
	}
	for i, g := range got {
		if w := min(max(want[i], 0), top); math.Abs(float64(g)-w) > limit {
			t.Fatalf("%s: sample %d is %d, want %.2f", what, i, g, w)
		}
	}
}

func deep(m *image.YCbCr, depth int) *vid.YCbCr16 {
	n := &vid.YCbCr16{YStride: m.YStride, CStride: m.CStride, SubsampleRatio: m.SubsampleRatio, Rect: m.Rect, Depth: depth}
	wide := func(p []uint8) (q []uint16) {
		for _, v := range p {
			q = append(q, uint16(int(v)*(1<<depth-1)/255))
		}
		return q
	}
	n.Y, n.Cb, n.Cr = wide(m.Y), wide(m.Cb), wide(m.Cr)
	return n
}

func TestExact(t *testing.T) {
	for _, c := range [][4]int{{64, 48, 32, 24}, {100, 60, 66, 42}, {160, 90, 34, 18}, {40, 30, 100, 50}, {6, 4, 38, 22}, {200, 10, 10, 30}, {2, 2, 18, 34}, {48, 48, 48, 24}, {48, 24, 24, 24}} {
		for _, f := range []Filter{Bicubic, Lanczos, Bilinear} {
			name := fmt.Sprint(c, f)
			m := noise(c[0], c[1], image.YCbCrSubsampleRatio420)
			s, err := New(Options{Width: c[2], Height: c[3], Filter: f})
			if err != nil {
				t.Fatal(err)
			}
			g, err := s.Scale(&vid.Frame{Image: m})
			if err != nil {
				t.Fatal(err)
			}
			n := g.Image.(*image.YCbCr)
			compare(t, name+" Y", n.Y, exact(floats(m.Y), c[0], c[1], c[2], c[3], f, 1), 255, 0.6)
			compare(t, name+" Cb", n.Cb, exact(floats(m.Cb), c[0]/2, c[1]/2, c[2]/2, c[3]/2, f, 2), 255, 0.6)
			compare(t, name+" Cr", n.Cr, exact(floats(m.Cr), c[0]/2, c[1]/2, c[2]/2, c[3]/2, f, 2), 255, 0.6)
			for _, depth := range []int{10, 14} {
				d := deep(m, depth)
				g, err := s.Scale(&vid.Frame{Image: d})
				if err != nil {
					t.Fatal(err)
				}
				n := g.Image.(*vid.YCbCr16)
				limit := map[int]float64{10: 0.75, 14: 6}[depth]
				compare(t, fmt.Sprint(name, " Y ", depth), n.Y, exact(floats(d.Y), c[0], c[1], c[2], c[3], f, 1), float64(int(1)<<depth-1), limit)
				compare(t, fmt.Sprint(name, " Cr ", depth), n.Cr, exact(floats(d.Cr), c[0]/2, c[1]/2, c[2]/2, c[3]/2, f, 2), float64(int(1)<<depth-1), limit)
			}
		}
	}
}

// TestVector compares the vector code with the plain code, also for widths that
// are not multiples of anything.
func TestVector(t *testing.T) {
	if !vector {
		t.Skip("there is no vector code")
	}
	for _, c := range [][4]int{{33, 17, 15, 9}, {131, 71, 70, 33}, {129, 5, 9, 3}, {16, 16, 7, 7}, {47, 9, 111, 31}, {31, 3, 23, 1}, {1000, 40, 17, 7}} {
		for f := range 3 {
			m := noise(c[0], c[1], image.YCbCrSubsampleRatio444)
			d := deep(m, 10)
			x := newAxis(shape{c[0], c[2], 1, true}, Filter(f))
			y := newAxis(shape{c[1], c[3], 1, false}, Filter(f))
			for i := range y.n {
				coef := y.coef[i*y.taps:][:y.taps]
				var rows [4][]int16
				for k := range rows {
					rows[k] = make([]int16, x.source+x.taps)
				}
				at := int(y.at[i]) * m.YStride
				if n := downVector(rows[0][:x.source], m.Y[at:], m.YStride, coef, 8); n != x.source && n != 0 {
					t.Fatal(n)
				}
				downVector(rows[1][:x.source], d.Y[at:], m.YStride, coef, 10)
				vector = false
				down(rows[2][:x.source], m.Y[at:], m.YStride, coef, 8)
				down(rows[3][:x.source], d.Y[at:], m.YStride, coef, 10)
				a, b := make([]uint8, x.n), make([]uint16, x.n)
				across(a, rows[2], x, 8)
				across(b, rows[3], x, 10)
				vector = true
				if x.source >= 16 && (!slices.Equal(rows[0], rows[2]) || !slices.Equal(rows[1], rows[3])) {
					t.Fatalf("%v %d: row %d differs", c, f, i)
				}
				p, q := make([]uint8, x.n), make([]uint16, x.n)
				across(p, rows[2], x, 8)
				across(q, rows[3], x, 10)
				if !slices.Equal(a, p) || !slices.Equal(b, q) {
					t.Fatalf("%v %d: line %d differs", c, f, i)
				}
			}
		}
	}
}

func TestFormats(t *testing.T) {
	for _, r := range []image.YCbCrSubsampleRatio{image.YCbCrSubsampleRatio444, image.YCbCrSubsampleRatio422, image.YCbCrSubsampleRatio420,
		image.YCbCrSubsampleRatio440, image.YCbCrSubsampleRatio411, image.YCbCrSubsampleRatio410} {
		big := noise(80, 60, r)
		for i := range big.Cb {
			big.Cb[i], big.Cr[i] = 90, 200
		}
		// The part of an image, with an odd size.
		m := big.SubImage(image.Rect(8, 4, 71, 41)).(*image.YCbCr)
		s, _ := New(Options{Width: 35, Height: 21})
		for _, in := range []image.Image{m, deep(m, 10)} {
			f, err := s.Scale(&vid.Frame{Image: in, PTS: time.Second, Duration: 3, Key: true, Damaged: true})
			if err != nil {
				t.Fatal(err)
			}
			if f.PTS != time.Second || f.Duration != 3 || !f.Key || !f.Damaged || f.Image.Bounds() != image.Rect(0, 0, 35, 21) {
				t.Errorf("%+v", f)
			}
			want := image.NewYCbCr(image.Rect(0, 0, 35, 21), r)
			switch n := f.Image.(type) {
			case *image.YCbCr:
				if len(n.Cb) != len(want.Cb) || len(n.Y) != len(want.Y) || n.CStride != want.CStride {
					t.Errorf("%v: planes of %d and %d samples", r, len(n.Y), len(n.Cb))
				}
				// A color stays exactly the same.
				for i := range n.Cb {
					if n.Cb[i] != 90 || n.Cr[i] != 200 {
						t.Fatalf("%v: color %d %d", r, n.Cb[i], n.Cr[i])
					}
				}
			case *vid.YCbCr16:
				if n.Depth != 10 || n.SubsampleRatio != r || len(n.Cr) != len(want.Cr) || n.Cr[5] != 200*1023/255 {
					t.Errorf("%v: %d bits", r, n.Depth)
				}
			}
			f.Release()
		}
	}
	s, _ := New(Options{Width: 8, Height: 8})
	g := image.NewGray(image.Rect(-3, -3, 20, 20))
	for i := range g.Pix {
		g.Pix[i] = 77
	}
	f, err := s.Scale(&vid.Frame{Image: g})
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range f.Image.(*image.Gray).Pix {
		if v != 77 {
			t.Fatal(v)
		}
	}
	mono := &vid.YCbCr16{Y: make([]uint16, 100), YStride: 10, Rect: image.Rect(0, 0, 10, 10), Depth: 12, Mono: true}
	if f, err := s.Scale(&vid.Frame{Image: mono}); err != nil || !f.Image.(*vid.YCbCr16).Mono || f.Image.(*vid.YCbCr16).Cb != nil {
		t.Error(f, err)
	}
	mono.Depth = 16
	for _, m := range []image.Image{mono, image.NewRGBA(image.Rect(0, 0, 4, 4))} {
		if _, err := s.Scale(&vid.Frame{Image: m}); !errors.Is(err, vid.ErrUnsupported) {
			t.Error(err)
		}
	}
	for _, m := range []image.Image{nil, image.NewGray(image.Rectangle{})} {
		if _, err := s.Scale(&vid.Frame{Image: m}); err == nil {
			t.Error("no error for an empty frame")
		}
	}
	for _, o := range []Options{{}, {Width: 1}, {Width: 1 << 20, Height: 1}, {Width: 1, Height: 1, Filter: 9}} {
		if _, err := New(o); err == nil {
			t.Errorf("no error for %+v", o)
		}
	}
}

func TestWorkers(t *testing.T) {
	m := noise(1280, 720, image.YCbCrSubsampleRatio420)
	var want *image.YCbCr
	for _, workers := range []int{1, 2, 7} {
		s, _ := New(Options{Width: 854, Height: 480, Workers: workers})
		f, err := s.Scale(&vid.Frame{Image: m})
		if err != nil {
			t.Fatal(err)
		}
		n := f.Image.(*image.YCbCr)
		if want == nil {
			want = n
		} else if !slices.Equal(n.Y, want.Y) || !slices.Equal(n.Cr, want.Cr) {
			t.Errorf("another result with %d workers", workers)
		}
	}
}

func TestFit(t *testing.T) {
	for _, c := range [][6]int{
		{1920, 1080, 1280, 720, 1280, 720}, {1920, 1080, 854, 480, 854, 480}, {1920, 1080, 640, 9999, 640, 360},
		{1080, 1920, 1280, 720, 406, 720}, {640, 360, 1280, 720, 640, 360}, {641, 361, 1280, 720, 640, 360},
		{1920, 800, 1280, 720, 1280, 534}, {4000, 3, 100, 100, 100, 2}, {0, 0, 5, 5, 2, 2},
	} {
		if w, h := Fit(c[0], c[1], c[2], c[3]); w != c[4] || h != c[5] {
			t.Errorf("Fit(%v) = %d, %d, want %v", c[:4], w, h, c[4:])
		}
	}
}

func BenchmarkScale(b *testing.B) {
	for _, c := range [][4]int{{1920, 1080, 1280, 720}, {1920, 1080, 960, 540}, {1920, 1080, 640, 360}, {640, 360, 1280, 720}} {
		for f, name := range []string{"bicubic", "lanczos", "bilinear"} {
			b.Run(fmt.Sprintf("%dto%d/%s", c[1], c[3], name), func(b *testing.B) {
				m := noise(c[0], c[1], image.YCbCrSubsampleRatio420)
				s, _ := New(Options{Width: c[2], Height: c[3], Filter: Filter(f)})
				b.ReportAllocs()
				for b.Loop() {
					f, err := s.Scale(&vid.Frame{Image: m})
					if err != nil {
						b.Fatal(err)
					}
					f.Release()
				}
			})
		}
	}
}
