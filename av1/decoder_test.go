package av1

import (
	"bytes"
	"crypto/md5"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/notnil/vid"
	"github.com/notnil/vid/ivf"
)

// TestDecode compares the output for small streams, which libaom and SVT-AV1
// made, with the checksum of what dav1d makes of them.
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
				sum.Write(raw(nil, f.Image))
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
	if n != 24 {
		t.Errorf("%d frames, want 24", n)
	}
}

// TestDamaged cuts packets short and drops some. The decoder must go on, and
// say which pictures are not right.
func TestDamaged(t *testing.T) {
	data, err := os.ReadFile("testdata/tools.ivf")
	if err != nil {
		t.Fatal(err)
	}
	r, err := ivf.NewReader(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	d := NewDecoder(nil)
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
		if i == 3 {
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
	if total < 10 || damaged == 0 {
		t.Errorf("%d frames, %d of them damaged", total, damaged)
	}
}

// FuzzDecode decodes damaged streams, with one worker and with several, which
// must agree.
func FuzzDecode(f *testing.F) {
	files, _ := filepath.Glob("testdata/*.ivf")
	if dir := os.Getenv("AV1_STREAMS"); dir != "" {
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
					if n += b.Dx() * b.Dy(); n < 1<<20 {
						sums[i] = raw(sums[i], f.Image)
						if f.Damaged {
							sums[i] = append(sums[i], 1)
						}
					}
					f.Release()
				}
				more = more && n < 1<<22
			}
			if n >= 1<<22 {
				return
			}
		}
		if !bytes.Equal(sums[0], sums[1]) {
			t.Fatalf("%d bytes with one worker, %d with three, and they differ", len(sums[0]), len(sums[1]))
		}
	})
}
