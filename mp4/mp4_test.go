package mp4

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/notnil/vid"
)

type packet struct {
	vid.Packet
	data string
}

func readAll(t testing.TB, data []byte) (*Reader, []packet) {
	t.Helper()
	r, err := NewReader(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	return r, rest(t, r)
}

func rest(t testing.TB, r *Reader) (list []packet) {
	t.Helper()
	for {
		p, err := r.Next()
		if err == io.EOF {
			return list
		}
		if err != nil {
			t.Fatal(err)
		}
		q := packet{p, string(p.Data)}
		q.Data = nil
		list = append(list, q)
	}
}

// probe compares packets with lines from ffprobe: stream, PTS, DTS, size,
// flags. The order of the streams may differ.
func probe(t *testing.T, list []packet, text string) {
	t.Helper()
	var byStream [8][]packet
	for _, p := range list {
		byStream[p.Stream] = append(byStream[p.Stream], p)
	}
	n := 0
	for line := range strings.Lines(text) {
		f := strings.Split(strings.TrimSpace(line), ",")
		if len(f) < 5 {
			continue
		}
		n++
		i, _ := strconv.Atoi(f[0])
		if len(byStream[i]) == 0 {
			t.Fatalf("missing packet %s", line)
		}
		p := byStream[i][0]
		byStream[i] = byStream[i][1:]
		pts, _ := strconv.ParseFloat(f[1], 64)
		dts, _ := strconv.ParseFloat(f[2], 64)
		if math.Abs(p.PTS.Seconds()-pts) > 2e-5 || math.Abs(p.DTS.Seconds()-dts) > 2e-5 ||
			strconv.Itoa(len(p.data)) != f[3] || p.Key != strings.Contains(f[4], "K") {
			t.Fatalf("packet %v %v %d %v, want %s", p.PTS, p.DTS, len(p.data), p.Key, line)
		}
	}
	if n != len(list) {
		t.Fatalf("%d packets, want %d", len(list), n)
	}
}

func TestRead(t *testing.T) {
	files, _ := filepath.Glob("testdata/*.m*")
	for _, f := range files {
		if strings.HasSuffix(f, ".txt") {
			continue
		}
		t.Run(filepath.Base(f), func(t *testing.T) {
			data, _ := os.ReadFile(f)
			want, err := os.ReadFile(f + ".txt")
			if err != nil {
				t.Fatal(err)
			}
			r, list := readAll(t, data)
			s := r.Streams()[0]
			if s.Codec != vid.H264 || s.Width != 96 || s.Height != 64 || len(s.Config) == 0 {
				t.Errorf("stream %+v", s)
			}
			if len(r.Streams()) > 1 {
				if a := r.Streams()[1]; a.Codec != vid.AAC || a.SampleRate != 44100 || a.Channels != 1 || len(a.Config) < 2 {
					t.Errorf("stream %+v", a)
				}
			}
			probe(t, list, string(want))
		})
	}
}

// buffer is a file in memory.
type buffer struct {
	b  []byte
	at int
}

func (b *buffer) Write(p []byte) (int, error) {
	if n := b.at + len(p); n > len(b.b) {
		b.b = append(b.b, make([]byte, n-len(b.b))...)
	}
	b.at += copy(b.b[b.at:], p)
	return len(p), nil
}

func (b *buffer) Seek(o int64, whence int) (int64, error) {
	switch whence {
	case io.SeekCurrent:
		o += int64(b.at)
	case io.SeekEnd:
		o += int64(len(b.b))
	}
	b.at = int(o)
	return o, nil
}

func TestWrite(t *testing.T) {
	data, _ := os.ReadFile("testdata/index.mp4")
	r, list := readAll(t, data)
	for _, shift := range []time.Duration{0, 1500 * time.Millisecond, -time.Second} {
		for _, fragments := range []bool{false, true} {
			t.Run(fmt.Sprint(shift, fragments), func(t *testing.T) {
				b := &buffer{}
				var w *Writer
				var err error
				streams := append([]vid.Stream(nil), r.Streams()...)
				streams[0].Rotation = 90
				if fragments {
					w, err = NewFragmentedWriter(struct{ io.Writer }{b}, 700*time.Millisecond, streams...)
				} else {
					w, err = NewWriter(b, streams...)
				}
				if err != nil {
					t.Fatal(err)
				}
				for _, p := range list {
					q := p.Packet
					q.PTS, q.DTS, q.Data = q.PTS+shift, q.DTS+shift, []byte(p.data)
					if err := w.Write(q); err != nil {
						t.Fatal(err)
					}
				}
				if err := w.Close(); err != nil {
					t.Fatal(err)
				}
				if w.Write(vid.Packet{}) == nil {
					t.Error("writing after Close works")
				}
				r2, got := readAll(t, b.b)
				var lines strings.Builder
				for _, p := range list {
					key := "_"
					if p.Key {
						key = "K"
					}
					fmt.Fprintf(&lines, "%d,%f,%f,%d,%s\n", p.Stream, (p.PTS + shift).Seconds(), (p.DTS + shift).Seconds(), len(p.data), key)
				}
				probe(t, got, lines.String())
				for i, s := range r2.Streams() {
					w := streams[i]
					if s.Codec != w.Codec || !bytes.Equal(s.Config, w.Config) || s.Rotation != w.Rotation || s.Width != w.Width || s.SampleRate != w.SampleRate || s.Channels != w.Channels {
						t.Errorf("stream %+v, want %+v", s, w)
					}
				}
				if shift < 0 {
					return // FFmpeg drops packets before the first edit
				}
				if _, err := exec.LookPath("ffprobe"); err != nil {
					t.Skip("ffprobe is not installed")
				}
				name := filepath.Join(t.TempDir(), "x.mp4")
				os.WriteFile(name, b.b, 0o666)
				out, err := exec.Command("ffprobe", "-v", "warning", "-show_entries", "packet=stream_index,pts_time,dts_time,size,flags", "-of", "csv=p=0", name).CombinedOutput()
				if err != nil {
					t.Fatalf("%v: %s", err, out)
				}
				probe(t, got, string(out))
			})
		}
	}
}

func TestSeek(t *testing.T) {
	data, _ := os.ReadFile("testdata/index.mp4")
	r, list := readAll(t, data)
	for _, c := range []struct{ to, want time.Duration }{
		{0, 0}, {790 * time.Millisecond, 0}, {800 * time.Millisecond, 800 * time.Millisecond}, {time.Hour, 1600 * time.Millisecond}, {-time.Hour, 0},
	} {
		if err := r.Seek(c.to); err != nil {
			t.Fatal(err)
		}
		got := rest(t, r)
		for _, p := range got {
			if p.Stream == 0 {
				if p.PTS != c.want || !p.Key {
					t.Errorf("Seek(%v) moves to %v", c.to, p.PTS)
				}
				break
			}
		}
		if c.want == 0 && len(got) < len(list)-2 {
			t.Errorf("%d of %d packets after Seek(%v)", len(got), len(list), c.to)
		}
	}
	data, _ = os.ReadFile("testdata/fragments.mp4")
	r, _ = NewReader(bytes.NewReader(data))
	if err := r.Seek(0); !errors.Is(err, vid.ErrUnsupported) {
		t.Errorf("Seek in fragments: %v", err)
	}
}

func FuzzRead(f *testing.F) {
	files, _ := filepath.Glob("testdata/*.m*")
	for _, name := range files {
		if data, _ := os.ReadFile(name); !strings.HasSuffix(name, ".txt") {
			f.Add(data)
		}
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		r, err := NewReader(bytes.NewReader(data))
		if err != nil {
			return
		}
		for range 2 {
			for range 10000 {
				if _, err := r.Next(); err != nil {
					break
				}
			}
			if r.Seek(time.Second/2) != nil {
				break
			}
		}
	})
}
