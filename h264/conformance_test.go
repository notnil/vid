package h264

import (
	"bufio"
	"bytes"
	"errors"
	"fmt"
	"image"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/notnil/vid"
)

// raw appends the samples of a frame as FFmpeg writes them.
func raw(dst []byte, m image.Image) []byte {
	b := m.Bounds()
	w, h := b.Dx(), b.Dy()
	plane := func(p []uint8, stride, w, h int) {
		for y := range h {
			dst = append(dst, p[y*stride:][:w]...)
		}
	}
	switch m := m.(type) {
	case *image.Gray:
		plane(m.Pix, m.Stride, w, h)
		dst = append(dst, bytes.Repeat([]byte{128}, w*h/2)...) // FFmpeg adds chroma
	case *image.YCbCr:
		cw, ch := chromaBounds(m.SubsampleRatio, w, h)
		plane(m.Y, m.YStride, w, h)
		plane(m.Cb, m.CStride, cw, ch)
		plane(m.Cr, m.CStride, cw, ch)
	case *vid.YCbCr16:
		deep := func(p []uint16, stride, w, h int) {
			for y := range h {
				for _, v := range p[y*stride:][:w] {
					dst = append(dst, byte(v), byte(v>>8))
				}
			}
		}
		deep(m.Y, m.YStride, w, h)
		if !m.Mono {
			cw, ch := chromaBounds(m.SubsampleRatio, w, h)
			deep(m.Cb, m.CStride, cw, ch)
			deep(m.Cr, m.CStride, cw, ch)
		} else {
			dst = append(dst, bytes.Repeat([]byte{0, 1 << (m.Depth - 9)}, w*h/2)...)
		}
	}
	return dst
}

func chromaBounds(r image.YCbCrSubsampleRatio, w, h int) (int, int) {
	switch r {
	case image.YCbCrSubsampleRatio420:
		return (w + 1) / 2, (h + 1) / 2
	case image.YCbCrSubsampleRatio422:
		return (w + 1) / 2, h
	}
	return w, h
}

// decodeAll calls fn for each frame of a stream.
func decodeAll(data []byte, workers int, fn func(*vid.Frame) error) error {
	r, err := NewReader(bytes.NewReader(data))
	if err != nil {
		return err
	}
	d, _ := NewDecoder(nil, &DecoderOptions{Workers: workers})
	for {
		p, err := r.Next()
		var frames []*vid.Frame
		if err == io.EOF {
			frames, _ = d.Flush()
		} else if err != nil {
			return err
		} else if frames, err = d.Decode(p); err != nil {
			return err
		}
		for _, f := range frames {
			if err := fn(f); err != nil {
				return err
			}
			f.Release()
		}
		if err == io.EOF {
			return nil
		}
	}
}

// compare decodes a file and compares it with the output of FFmpeg.
func compare(path string, workers int) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	cmd := exec.Command("ffmpeg", "-v", "error", "-flags", "unaligned", "-i", path, "-fps_mode", "passthrough", "-f", "rawvideo", "-")
	out, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	if err := cmd.Start(); err != nil {
		return err
	}
	defer cmd.Wait()
	defer out.Close()
	in := bufio.NewReaderSize(out, 1<<20)
	n := 0
	var got, want []byte
	err = decodeAll(data, workers, func(f *vid.Frame) error {
		got = raw(got[:0], f.Image)
		want = append(want[:0], got...)
		if _, err := io.ReadFull(in, want); err != nil {
			return fmt.Errorf("FFmpeg has %d frames", n)
		}
		if !bytes.Equal(got, want) {
			i := 0
			for got[i] == want[i] {
				i++
			}
			b := f.Image.Bounds()
			return fmt.Errorf("frame %d differs from byte %d (x %d, y %d) of %v, damaged %v", n, i, i%b.Dx(), i/b.Dx(), b, f.Damaged)
		}
		if f.Damaged {
			return fmt.Errorf("frame %d is damaged", n)
		}
		n++
		return nil
	})
	if err != nil {
		return err
	}
	if k, _ := io.Copy(io.Discard, in); k > 0 {
		return fmt.Errorf("FFmpeg has more than %d frames", n)
	}
	return nil
}

// Streams with switching slices, which the decoder does not support.
var unsupportedStreams = map[string]bool{"SP1_BT_A.264": true, "sp2_bt_b.264": true}

// Streams with slice groups. FFmpeg does not decode them, so that all there is
// to see is whether every macroblock is there.
var alone = map[string]bool{"FM1_BT_B.264": true, "FM1_FT_E.264": true, "FM2_SVA_C.264": true}

// TestConformance decodes the streams of ITU-T H.264.1, which are at
// github.com/traffaillac/h264-conformance-bitstreams. It needs FFmpeg and the
// directory of the streams in H264_STREAMS.
func TestConformance(t *testing.T) {
	dir := os.Getenv("H264_STREAMS")
	if dir == "" {
		t.Skip("H264_STREAMS is not set")
	}
	files, _ := filepath.Glob(filepath.Join(dir, "*", "*.264"))
	for _, f := range files {
		name := filepath.Base(f)
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			if alone[name] || unsupportedStreams[name] {
				data, err := os.ReadFile(f)
				if err != nil {
					t.Fatal(err)
				}
				err = decodeAll(data, 2, func(f *vid.Frame) error {
					if f.Damaged {
						return errors.New("damaged")
					}
					return nil
				})
				if err != nil && !(unsupportedStreams[name] && errors.Is(err, vid.ErrUnsupported)) {
					t.Error(err)
				}
				return
			}
			if err := compare(f, 1+len(name)%3); err != nil {
				t.Error(err)
			}
		})
	}
}
