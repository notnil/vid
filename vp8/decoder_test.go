package vp8

import (
	"bytes"
	"crypto/md5"
	"fmt"
	"image"
	"io"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/notnil/vid"
	"github.com/notnil/vid/ivf"
)

// TestDecode compares the output for small streams, which libvpx made, with
// the checksum of what FFmpeg makes of them.
func TestDecode(t *testing.T) {
	files, _ := filepath.Glob("testdata/*.ivf")
	if len(files) == 0 {
		t.Fatal("no files")
	}
	for _, name := range files {
		data, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		want, err := os.ReadFile(strings.TrimSuffix(name, ".ivf") + ".md5")
		if err != nil {
			t.Fatal(err)
		}
		for _, workers := range []int{1, 2, 4} {
			sum := md5.New()
			err := decodeAll(data, workers, func(f *vid.Frame) error {
				sum.Write(raw(nil, f.Image.(*image.YCbCr)))
				return nil
			})
			if got := fmt.Sprintf("%x\n", sum.Sum(nil)); err != nil || got != string(want) {
				t.Errorf("%s with %d workers: got %s, want %s, error %v", name, workers, got, want, err)
			}
		}
	}
}

// TestOpen goes through the registry.
func TestOpen(t *testing.T) {
	file, err := os.Open("testdata/long.ivf")
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	r, err := vid.Open(file)
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for {
		f, err := r.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		if f.Key != (n == 0) {
			t.Errorf("frame %d: key is %v", n, f.Key)
		}
		n++
		f.Release()
	}
	if n != 40 {
		t.Errorf("%d frames, want 40", n)
	}
}

// TestKernels compares the vector versions of the kernels with the scalar
// ones.
func TestKernels(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	const stride = 48
	src := make([]uint8, stride*32)
	a, b := make([]uint8, stride*32), make([]uint8, stride*32)
	fill := func(p []uint8, kind int) {
		base := r.IntN(256)
		for i := range p {
			switch kind {
			case 0:
				p[i] = uint8(r.IntN(256))
			case 1:
				p[i] = uint8(min(max(base+r.IntN(9)-4, 0), 255))
			case 2:
				p[i] = uint8(min(max(base+r.IntN(2)*20, 0), 255))
			default:
				p[i] = uint8(r.IntN(2) * 255)
			}
		}
	}
	same := func(name string, args ...any) {
		t.Helper()
		if i := 0; !slices.Equal(a, b) {
			for a[i] == b[i] {
				i++
			}
			t.Fatalf("%s %v: sample %d, %d is %d, want %d", name, args, i%stride, i/stride, b[i], a[i])
		}
	}
	for round := range 5000 {
		fill(src, round%4)
		fill(a, round/4%4)
		copy(b, a)
		f := filterParam{}
		f.limit, f.ilimit, f.hev = uint8(1+r.IntN(130)), uint8(1+r.IntN(63)), uint8(r.IntN(4))
		strong := r.IntN(2) == 0
		o := 4*stride + 8
		filterVScalar(a[o:], a[o+20:], stride, f, strong)
		filterV(b[o:], b[o+20:], stride, f, strong)
		same("filterV", f, strong)
		filterVScalar(a[o:], a[o+8*stride:], stride, f, strong)
		filterV(b[o:], b[o+8*stride:], stride, f, strong)
		same("filterV, joined", f, strong)
		filterHScalar(a[o:], a[o+20:], stride, f, strong)
		filterH(b[o:], b[o+20:], stride, f, strong)
		same("filterH", f, strong)
		filterHScalar(a[o:], a[o+8:], stride, f, strong)
		filterH(b[o:], b[o+8:], stride, f, strong)
		same("filterH, joined", f, strong)
		innerVScalar(a, o, stride, f)
		innerV(b, o, stride, f)
		same("innerV", f)

		tp := &[2]*[8]taps{&sixTap, &twoTap}[r.IntN(2)][1+r.IntN(7)]
		h := 2 * (1 + r.IntN(8))
		filterAcrossScalar(a, stride, src, o, stride, h, tp)
		filterAcross(b, stride, src, o, stride, h, tp)
		same("filterAcross", h)
		filterDownScalar(a, stride, src, o, stride, h, tp)
		filterDown(b, stride, src, o, stride, h, tp)
		same("filterDown", h)
		if hasAVX2 {
			w := 4 + 4*r.IntN(2)
			var wide [16 * 16]uint8
			narrow := func(name string, wanted, fast func(dst []uint8)) {
				copy(b, a)
				wanted(wide[:])
				fast(b[o:])
				for y := range h {
					copy(a[o+y*stride:][:w], wide[16*y:])
				}
				same(name, w, h)
			}
			narrow("narrowAcross", func(d []uint8) { filterAcrossScalar(d, 16, src, o, stride, h, tp) },
				func(d []uint8) { narrowAcross(d, stride, src, o, stride, w, h, tp) })
			narrow("narrowDown", func(d []uint8) { filterDownScalar(d, 16, src, o, stride, h, tp) },
				func(d []uint8) { narrowDown(d, stride, src, o, stride, w, h, tp) })
		}

		var c, d [stripLen]int16
		for i := range c {
			switch round % 3 {
			case 0:
				c[i] = int16(r.IntN(1<<16) - 1<<15)
			case 1:
				c[i] = int16(r.IntN(401) - 200)
			default:
				if i%16 == 0 {
					c[i] = int16(r.IntN(4001) - 2000)
				}
			}
		}
		d = c
		inverseStripScalar(a, o, stride, &c)
		inverseStrip(b, o, stride, &d)
		same("inverseStrip", round%3)
		if c != d {
			t.Fatal("inverseStrip leaves different coefficients")
		}
		forwardStripScalar(src[o:], 16, a[o:], stride, &c)
		forwardStrip(src[o:], 16, a[o:], stride, &d)
		if c != d {
			t.Fatal("forwardStrip differs")
		}
		var preds [nPred + 2][16]uint8
		for i := range preds {
			fill(preds[i][:], r.IntN(4))
		}
		var x, y [nPred + 2]int32
		rankModesScalar(src[o:], &preds, &x)
		rankModes(src[o:], &preds, &y)
		if x != y {
			t.Fatal("rankModes differs")
		}
	}
}

// TestDamaged cuts packets short and drops some. The decoder must go on, and
// say which pictures are not right.
func TestDamaged(t *testing.T) {
	data, err := os.ReadFile("testdata/long.ivf")
	if err != nil {
		t.Fatal(err)
	}
	r, err := ivf.NewReader(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	d := NewDecoder(nil)
	if _, err := d.Decode(vid.Packet{}); err == nil {
		t.Error("no error for an empty packet at the start")
	}
	if _, err := d.Decode(vid.Packet{Data: []byte{1, 0, 0, 0}}); err == nil {
		t.Error("no error for a stream without a key frame")
	}
	total, damaged := 0, 0
	count := func(fs []*vid.Frame) {
		for _, f := range fs {
			total++
			if f.Damaged {
				damaged++
			}
			f.Release()
		}
	}
	for i := 0; ; i++ {
		p, err := r.Next()
		if err != nil {
			break
		}
		if i == 20 {
			p.Data = p.Data[:len(p.Data)/2]
		}
		fs, _ := d.Decode(p)
		count(fs)
	}
	fs, err := d.Flush()
	if err != nil {
		t.Error(err)
	}
	count(fs)
	if total < 39 || damaged == 0 {
		t.Errorf("%d frames, %d of them damaged", total, damaged)
	}
}

// FuzzDecode decodes damaged streams, with one worker and with several, which
// must agree.
func FuzzDecode(f *testing.F) {
	files, _ := filepath.Glob("testdata/*.ivf")
	if dir := os.Getenv("VP8_STREAMS"); dir != "" {
		more, _ := filepath.Glob(filepath.Join(dir, "*.ivf"))
		files = append(files, more...)
	}
	for _, name := range files {
		if data, err := os.ReadFile(name); err == nil && len(data) < 40_000 {
			f.Add(data)
		}
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		var sums [2][]byte
		for i, workers := range []int{1, 3} {
			r, err := ivf.NewReader(bytes.NewReader(data))
			if err != nil {
				return
			}
			d := NewDecoder(&DecoderOptions{Workers: workers})
			n := 0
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
						sums[i] = raw(sums[i], f.Image.(*image.YCbCr))
						if f.Damaged {
							sums[i] = append(sums[i], 1)
						}
					}
					f.Release()
				}
				more = more && n < 1<<23
			}
			if n >= 1<<23 {
				return
			}
		}
		if !bytes.Equal(sums[0], sums[1]) {
			t.Fatalf("%d bytes with one worker, %d with three, and they differ", len(sums[0]), len(sums[1]))
		}
	})
}
