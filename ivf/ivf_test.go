package ivf

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/notnil/vid"
)

// TestRoundTrip writes packets and reads them back.
func TestRoundTrip(t *testing.T) {
	file, err := os.Create(filepath.Join(t.TempDir(), "a.ivf"))
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	s := vid.Stream{Codec: vid.VP8, Width: 640, Height: 360}
	w, err := NewWriter(file, s, 30000, 1001)
	if err != nil {
		t.Fatal(err)
	}
	unit := time.Second * 1001 / 30000
	want := [][]byte{{0, 1, 2}, {}, {1}, bytes.Repeat([]byte{1, 2}, 100_000)}
	for i, b := range want {
		if err := w.Write(vid.Packet{Data: b, PTS: time.Duration(i) * unit}); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := file.Seek(0, io.SeekStart); err != nil {
		t.Fatal(err)
	}
	d, name, err := vid.OpenDemuxer(file)
	if err != nil || name != "ivf" {
		t.Fatal(name, err)
	}
	got := d.Streams()[0]
	if got.Codec != s.Codec || got.Width != s.Width || got.Height != s.Height || (got.Duration-4*unit).Abs() > time.Microsecond {
		t.Errorf("stream is %+v", got)
	}
	for i, b := range want {
		p, err := d.Next()
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(p.Data, b) || (p.PTS-time.Duration(i)*unit).Abs() > time.Microsecond || p.Key != (i == 0) {
			t.Errorf("packet %d: %d bytes at %v, key %v", i, len(p.Data), p.PTS, p.Key)
		}
	}
	if _, err := d.Next(); err != io.EOF {
		t.Errorf("at the end: %v", err)
	}
}

// TestKeyVP9 checks the first byte of VP9 frames.
func TestKeyVP9(t *testing.T) {
	for b, want := range map[byte]bool{0x82: true, 0x86: false, 0x8a: false, 0xa2: true, 0xb1: true, 0xb3: false, 0x00: false} {
		if keyVP9([]byte{b}) != want {
			t.Errorf("%#x: want %v", b, want)
		}
	}
}

func TestDamaged(t *testing.T) {
	var b bytes.Buffer
	w, err := NewWriter(&b, vid.Stream{Codec: vid.VP9, Width: 16, Height: 16}, 25, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := w.Write(vid.Packet{Data: make([]byte, 50)}); err != nil {
		t.Fatal(err)
	}
	for n := range b.Len() {
		r, err := NewReader(bytes.NewReader(b.Bytes()[:n]))
		if err == nil {
			_, err = r.Next()
		}
		if err == nil || err == io.EOF && n != 32 {
			t.Errorf("no error for %d bytes: %v", n, err)
		}
	}
	for _, s := range []vid.Stream{{Codec: vid.H264, Width: 16, Height: 16}, {Codec: vid.VP8}, {Codec: vid.VP8, Width: 70000, Height: 16}} {
		if _, err := NewWriter(io.Discard, s, 25, 1); err == nil {
			t.Errorf("no error for %+v", s)
		}
	}
}

func FuzzRead(f *testing.F) {
	var b bytes.Buffer
	w, _ := NewWriter(&b, vid.Stream{Codec: vid.VP9, Width: 16, Height: 16}, 25, 1)
	w.Write(vid.Packet{Data: []byte{0x82, 1, 2, 3}})
	f.Add(b.Bytes())
	f.Fuzz(func(t *testing.T, data []byte) {
		r, err := NewReader(bytes.NewReader(data))
		for err == nil {
			_, err = r.Next()
		}
	})
}
