package av1

import (
	"bytes"
	"crypto/md5"
	"fmt"
	"image"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/notnil/vid"
	"github.com/notnil/vid/ivf"
	"github.com/notnil/vid/webm"
)

// raw appends the samples of an image, plane by plane.
func raw(dst []byte, m image.Image) []byte {
	r := m.Bounds()
	w, h := r.Dx(), r.Dy()
	size := func(ratio image.YCbCrSubsampleRatio) (int, int) {
		switch ratio {
		case image.YCbCrSubsampleRatio420:
			return (w + 1) / 2, (h + 1) / 2
		case image.YCbCrSubsampleRatio422:
			return (w + 1) / 2, h
		case image.YCbCrSubsampleRatio440:
			return w, (h + 1) / 2
		}
		return w, h
	}
	switch m := m.(type) {
	case *image.Gray:
		for y := range h {
			dst = append(dst, m.Pix[y*m.Stride:][:w]...)
		}
		dst = append(dst, bytes.Repeat([]byte{128}, (w+1)/2*((h+1)/2)*2)...)
	case *image.YCbCr:
		for y := range h {
			dst = append(dst, m.Y[y*m.YStride:][:w]...)
		}
		cw, ch := size(m.SubsampleRatio)
		for _, p := range [2][]byte{m.Cb, m.Cr} {
			for y := range ch {
				dst = append(dst, p[y*m.CStride:][:cw]...)
			}
		}
	case *vid.YCbCr16:
		add := func(p []uint16) {
			for _, v := range p {
				dst = append(dst, uint8(v), uint8(v>>8))
			}
		}
		for y := range h {
			add(m.Y[y*m.YStride:][:w])
		}
		if m.Mono {
			for range (w + 1) / 2 * ((h + 1) / 2) * 2 {
				dst = append(dst, 0, 1<<(m.Depth-9))
			}
			break
		}
		cw, ch := size(m.SubsampleRatio)
		for _, p := range [2][]uint16{m.Cb, m.Cr} {
			for y := range ch {
				add(p[y*m.CStride:][:cw])
			}
		}
	}
	return dst
}

// decodeAll calls fn for each frame of a WebM or IVF file.
func decodeAll(data []byte, workers int, fn func(f *vid.Frame) error) error {
	var r vid.Demuxer
	var err error
	if bytes.HasPrefix(data, []byte("DKIF")) {
		r, err = ivf.NewReader(bytes.NewReader(data))
	} else {
		r, err = webm.NewReader(bytes.NewReader(data))
	}
	if err != nil {
		return err
	}
	d := NewDecoder(&DecoderOptions{Workers: workers})
	each := func(fs []*vid.Frame, err error) error {
		for _, f := range fs {
			if e := fn(f); e != nil && err == nil {
				err = e
			}
			f.Release()
		}
		return err
	}
	for {
		p, err := r.Next()
		if err == io.EOF {
			return each(d.Flush())
		}
		if err != nil {
			return err
		}
		if err := each(d.Decode(p)); err != nil {
			return err
		}
	}
}

// TestConformance decodes the test vectors for AV1, which have the MD5 of the
// output in a file next to them: of each frame, or of all. They are in the
// directory AV1_STREAMS.
func TestConformance(t *testing.T) {
	dir := os.Getenv("AV1_STREAMS")
	if dir == "" {
		t.Skip("AV1_STREAMS is not set")
	}
	files, _ := filepath.Glob(filepath.Join(dir, "*.md5"))
	for i, name := range files {
		name = strings.TrimSuffix(name, ".md5")
		t.Run(filepath.Base(name), func(t *testing.T) {
			t.Parallel()
			data, err := os.ReadFile(name)
			if err != nil {
				t.Fatal(err)
			}
			want, err := os.ReadFile(name + ".md5")
			if err != nil {
				t.Fatal(err)
			}
			lines := strings.Split(strings.TrimSpace(string(want)), "\n")
			n := 0
			var buf []byte
			whole := md5.New()
			err = decodeAll(data, 1+i%4, func(f *vid.Frame) error {
				buf = raw(buf[:0], f.Image)
				whole.Write(buf)
				if f.Damaged {
					return fmt.Errorf("frame %d is damaged", n)
				}
				if len(lines) > 1 {
					got := fmt.Sprintf("%x", md5.Sum(buf))
					if n >= len(lines) || !strings.HasPrefix(lines[n], got) {
						return fmt.Errorf("frame %d is different", n)
					}
				}
				n++
				return nil
			})
			if err != nil {
				t.Fatal(err)
			}
			if len(lines) > 1 && n != len(lines) {
				t.Errorf("only %d frames of %d", n, len(lines))
			}
			if got := fmt.Sprintf("%x", whole.Sum(nil)); len(lines) == 1 && !strings.HasPrefix(lines[0], got) {
				t.Errorf("the output is different")
			}
		})
	}
}
