package vp8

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
)

// raw appends the samples of an image, plane by plane.
func raw(dst []byte, m *image.YCbCr) []byte {
	w, h := m.Rect.Dx(), m.Rect.Dy()
	for y := range h {
		dst = append(dst, m.Y[y*m.YStride:][:w]...)
	}
	for _, p := range [2][]byte{m.Cb, m.Cr} {
		for y := range (h + 1) / 2 {
			dst = append(dst, p[y*m.CStride:][:(w+1)/2]...)
		}
	}
	return dst
}

// decodeAll calls fn for each frame of an IVF file.
func decodeAll(data []byte, workers int, fn func(f *vid.Frame) error) error {
	r, err := ivf.NewReader(bytes.NewReader(data))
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

// TestConformance decodes the test vectors for VP8, which have the MD5 of the
// output in a file next to them. They are in the directory VP8_STREAMS.
func TestConformance(t *testing.T) {
	dir := os.Getenv("VP8_STREAMS")
	if dir == "" {
		t.Skip("VP8_STREAMS is not set")
	}
	files, _ := filepath.Glob(filepath.Join(dir, "*.ivf"))
	for i, name := range files {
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
			lines := strings.Split(string(want), "\n")
			n := 0
			var buf []byte
			err = decodeAll(data, 1+i%4, func(f *vid.Frame) error {
				buf = raw(buf[:0], f.Image.(*image.YCbCr))
				got := fmt.Sprintf("%x", md5.Sum(buf))
				if n >= len(lines) || !strings.HasPrefix(lines[n], got) {
					return fmt.Errorf("frame %d is different", n)
				}
				if f.Damaged {
					return fmt.Errorf("frame %d is damaged", n)
				}
				n++
				return nil
			})
			if err != nil {
				t.Fatal(err)
			}
			if n != len(strings.Fields(string(want)))/2 {
				t.Errorf("only %d frames", n)
			}
		})
	}
}
