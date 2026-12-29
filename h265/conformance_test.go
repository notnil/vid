package h265

import (
	"bufio"
	"bytes"
	"crypto/md5"
	"encoding/binary"
	"fmt"
	"image"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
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
func decodeAll(data []byte, workers int, fn func(*vid.Frame) error, setup ...func(*Decoder)) error {
	r, err := NewReader(bytes.NewReader(data))
	if err != nil {
		return err
	}
	d, _ := NewDecoder(nil, &DecoderOptions{Workers: workers})
	for _, fn := range setup {
		fn(d)
	}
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
	cmd := exec.Command("ffmpeg", "-v", "error", "-f", "hevc", "-flags", "unaligned", "-i", path, "-fps_mode", "passthrough", "-f", "rawvideo", "-")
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

// checkHashes compares every picture with the hash that follows it in the
// stream. Wait returns how many there were, and the first error.
func checkHashes(d *Decoder) (wait func() (int, error)) {
	var mu sync.Mutex
	var wg sync.WaitGroup
	var first error
	n := 0
	limit := make(chan struct{}, 8)
	d.onSuffix = func(p *picture, nal []byte) {
		b := unescape(nil, nal[2:])
		kind, size := 0, 0
		for len(b) > 0 && b[0] == 255 {
			kind, b = kind+255, b[1:]
		}
		if len(b) < 3 {
			return
		}
		kind, b = kind+int(b[0]), b[1:]
		size, b = int(b[0]), b[1:]
		if kind != 132 || len(b) < size {
			return
		}
		n++
		want := bytes.Clone(b[1:size])
		method := b[0]
		p.retain()
		limit <- struct{}{}
		index := n
		wg.Go(func() {
			<-p.done
			got := p.hash(int(method))
			if !bytes.HasPrefix(want, got) {
				c := 0
				for bytes.HasPrefix(want, got[:len(got)/3*(c+1)]) {
					c++
				}
				mu.Lock()
				if first == nil {
					first = fmt.Errorf("the hash of plane %d of picture %d (order %d) does not match", c, index, p.poc)
				}
				mu.Unlock()
			}
			p.release()
			<-limit
		})
	}
	return func() (int, error) {
		wg.Wait()
		return n, first
	}
}

// hash is the MD5 sum, the CRC or the checksum of the planes.
func (p *picture) hash(method int) (h []byte) {
	for c := range 3 {
		if c > 0 && p.sps.arrayType() == 0 {
			break
		}
		sx, sy := p.sps.scales(c)
		w, ht := p.sps.w>>sx, p.sps.h>>sy
		deep := p.sps.depth[min(c, 1)] > 8
		at := func(i int) uint16 {
			if p.p16[c] != nil {
				return p.p16[c][i]
			}
			return uint16(p.p8[c][i])
		}
		switch method {
		case 0:
			var b []byte
			for i := range w * ht {
				v := at(i)
				b = append(b, byte(v))
				if deep {
					b = append(b, byte(v>>8))
				}
			}
			m := md5.Sum(b)
			h = append(h, m[:]...)
		case 1:
			crc := uint32(0xFFFF)
			feed := func(v uint16) {
				for k := 7; k >= 0; k-- {
					top := crc >> 15 & 1
					crc = (crc<<1 | uint32(v>>k&1)) & 0xFFFF
					crc ^= top * 0x1021
				}
			}
			for i := range w * ht {
				v := at(i)
				feed(v & 255)
				if deep {
					feed(v >> 8)
				}
			}
			for range 16 {
				top := crc >> 15 & 1
				crc = crc << 1 & 0xFFFF
				crc ^= top * 0x1021
			}
			h = append(h, byte(crc>>8), byte(crc))
		case 2:
			sum := uint32(0)
			for i := range w * ht {
				x, y := i%w, i/w
				mask := byte(x) ^ byte(y) ^ byte(x>>8) ^ byte(y>>8)
				v := at(i)
				sum += uint32(byte(v) ^ mask)
				if deep {
					sum += uint32(byte(v>>8) ^ mask)
				}
			}
			h = binary.BigEndian.AppendUint32(h, sum)
		}
	}
	return h
}

// TestConformance decodes the streams of ITU-T H.265.1. It compares each
// picture with the hash in the stream, and the output with the MD5 sum in a
// file next to it. The streams are in the directory H265_STREAMS.
func TestConformance(t *testing.T) {
	dir := os.Getenv("H265_STREAMS")
	if dir == "" {
		t.Skip("H265_STREAMS is not set")
	}
	files, _ := filepath.Glob(filepath.Join(dir, "*.bit"))
	for _, f := range files {
		name := strings.TrimSuffix(filepath.Base(f), ".bit")
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			data, err := os.ReadFile(f)
			if err != nil {
				t.Fatal(err)
			}
			sums, _ := os.ReadFile(strings.TrimSuffix(f, ".bit") + ".md5")
			h := md5.New()
			var buf []byte
			var wait func() (int, error)
			frames := 0
			err = decodeAll(data, 1+len(name)%3, func(f *vid.Frame) error {
				buf = raw(buf[:0], f.Image)
				h.Write(buf)
				if f.Damaged {
					return fmt.Errorf("frame %d is damaged", frames)
				}
				frames++
				return nil
			}, func(d *Decoder) { wait = checkHashes(d) })
			n, bad := wait()
			if bad != nil {
				t.Error(bad)
			}
			if err != nil {
				t.Fatal(err)
			}
			sum := fmt.Sprintf("%x", h.Sum(nil))
			ok := strings.Contains(string(sums), sum)
			t.Logf("%d frames, %d hashes, sum of output matches: %v", frames, n, ok)
			if !ok {
				if n == 0 {
					t.Error("nothing to compare with")
				}
			}
		})
	}
}

// TestAgainstFFmpeg compares the output for the files in H265_COMPARE with
// that of FFmpeg.
func TestAgainstFFmpeg(t *testing.T) {
	for _, f := range strings.Fields(os.Getenv("H265_COMPARE")) {
		t.Run(filepath.Base(f), func(t *testing.T) {
			t.Parallel()
			if err := compare(f, 2); err != nil {
				t.Error(err)
			}
		})
	}
}
