package mp4

import (
	"bytes"
	"encoding/binary"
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

func (b *buffer) Read(p []byte) (int, error) {
	if b.at >= len(b.b) {
		return 0, io.EOF
	}
	n := copy(p, b.b[b.at:])
	b.at += n
	return n, nil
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
		for _, kind := range []string{"plain", "fast start", "fragments"} {
			t.Run(fmt.Sprint(shift, " ", kind), func(t *testing.T) {
				b := &buffer{}
				var w *Writer
				var err error
				streams := append([]vid.Stream(nil), r.Streams()...)
				streams[0].Rotation = 90
				switch kind {
				case "fast start":
					w, err = NewFastStartWriter(b, streams...)
				case "fragments":
					w, err = NewFragmentedWriter(struct{ io.Writer }{b}, 700*time.Millisecond, streams...)
				default:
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

func layout(t *testing.T, data []byte) (kinds string) {
	t.Helper()
	children(data, func(kind string, _ []byte) error {
		kinds += kind + " "
		return nil
	})
	return kinds
}

// TestFastStart writes more than the buffer that moves the data holds, after
// something else in a file.
func TestFastStart(t *testing.T) {
	data, _ := os.ReadFile("testdata/index.mp4")
	r, _ := readAll(t, data)
	const prefix = "something else"
	for _, sizes := range [][]int{nil, {1}, {1<<20 - 16}, {1<<20 - 15}, {700000, 3, 900000, 5, 1200001}} {
		f, err := os.Create(filepath.Join(t.TempDir(), "x.mp4"))
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		io.WriteString(f, prefix)
		w, err := NewFastStartWriter(f, r.Streams()...)
		if err != nil {
			t.Fatal(err)
		}
		var want []string
		for i, n := range sizes {
			p := make([]byte, n)
			for j := range p {
				p[j] = byte(j*j>>7 + j + i)
			}
			want = append(want, string(p))
			at := time.Duration(i) * time.Second
			if err := w.Write(vid.Packet{Stream: i % 2, Data: p, PTS: at, DTS: at, Duration: time.Second, Key: true}); err != nil {
				t.Fatal(err)
			}
		}
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
		end, _ := f.Seek(0, io.SeekCurrent)
		got, _ := os.ReadFile(f.Name())
		if int(end) != len(got) || string(got[:len(prefix)]) != prefix {
			t.Fatalf("%v: position %d of %d, start %q", sizes, end, len(got), got[:len(prefix)])
		}
		got = got[len(prefix):]
		if l := layout(t, got); l != "ftyp moov mdat " {
			t.Fatalf("%v: boxes %s", sizes, l)
		}
		_, list := readAll(t, got)
		if len(list) != len(want) {
			t.Fatalf("%v: %d packets", sizes, len(list))
		}
		for i, p := range list {
			if p.data != want[i] {
				t.Errorf("%v: packet %d differs", sizes, i)
			}
		}
	}
}

// TestFastStartUnreadable checks that a file that cannot be read back is an
// error, and that the data stays in place.
func TestFastStartUnreadable(t *testing.T) {
	data, _ := os.ReadFile("testdata/index.mp4")
	r, _ := readAll(t, data)
	f, err := os.OpenFile(filepath.Join(t.TempDir(), "x.mp4"), os.O_CREATE|os.O_WRONLY, 0o666)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	w, err := NewFastStartWriter(f, r.Streams()...)
	if err != nil {
		t.Fatal(err)
	}
	if err := w.Write(vid.Packet{Data: []byte("data"), Key: true}); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if w.Close() == nil {
			t.Fatal("Close works")
		}
	}
	if got, _ := os.ReadFile(f.Name()); !bytes.HasSuffix(got, []byte("data")) {
		t.Error("the data is gone")
	}
}

// TestFrontIndex checks offsets that need 64 bits only because of the index.
func TestFrontIndex(t *testing.T) {
	data, _ := os.ReadFile("testdata/index.mp4")
	r, _ := readAll(t, data)
	var streams []*output
	for i, s := range r.Streams() {
		streams = append(streams, &output{Stream: s, scale: 90000, sizes: []uint32{1}, keys: []uint32{1},
			chunks: []chunk{{math.MaxUint32 - 100 - 700*int64(i), 1}}})
	}
	b := frontIndex(streams)
	if n := bytes.Count(b, []byte("co64")); n != 2 {
		t.Errorf("%d tables with 64 bits", n)
	}
	for i, o := range streams {
		want := math.MaxUint32 - 100 - 700*int64(i) + int64(len(b))
		if o.chunks[0].at != want || !bytes.Contains(b, binary.BigEndian.AppendUint64(nil, uint64(want))) {
			t.Errorf("stream %d at %d, want %d", i, o.chunks[0].at, want)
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

func TestSegmenter(t *testing.T) {
	data, _ := os.ReadFile("testdata/index.mp4")
	r, list := readAll(t, data)
	s, err := NewSegmenter(r.Streams()...)
	if err != nil {
		t.Fatal(err)
	}
	var packets []vid.Packet
	for _, p := range list {
		p.Data = []byte(p.data)
		p.PTS, p.DTS = p.PTS+time.Hour, p.DTS+time.Hour
		packets = append(packets, p.Packet)
	}
	// Each segment must play after the header alone, at the right time.
	for _, part := range [][]vid.Packet{packets[:30], packets[30:]} {
		b, err := s.Segment(part)
		if err != nil {
			t.Fatal(err)
		}
		_, got := readAll(t, append(s.Header(), b...))
		if len(got) != len(part) {
			t.Fatalf("%d packets, want %d", len(got), len(part))
		}
		var at [2][]packet
		for _, p := range got {
			at[p.Stream] = append(at[p.Stream], p)
		}
		for _, w := range part {
			g := at[w.Stream][0]
			at[w.Stream] = at[w.Stream][1:]
			if (g.PTS-w.PTS).Abs() > 20*time.Microsecond || (g.DTS-w.DTS).Abs() > 20*time.Microsecond || g.data != string(w.Data) || g.Key != w.Key {
				t.Fatalf("packet at %v %v, want %v %v", g.PTS, g.DTS, w.PTS, w.DTS)
			}
		}
	}
	for _, bad := range [][]vid.Packet{
		nil, {{Stream: 2}}, {{DTS: -1e9}}, {{DTS: 1e9}}, {{Duration: -1e9}},
		{{DTS: 2e9, PTS: 2e9}, {DTS: 1e9, PTS: 1e9}}, {{}, {DTS: 100 * time.Hour, PTS: 100 * time.Hour}},
	} {
		if _, err := s.Segment(bad); err == nil {
			t.Errorf("no error for %+v", bad)
		}
	}
}

func TestCodecString(t *testing.T) {
	for _, c := range []struct {
		codec  vid.Codec
		config []byte
		want   string
	}{
		{vid.H264, []byte{1, 0x64, 0, 0x28}, "avc1.640028"},
		{vid.H265, []byte{1, 1, 0x60, 0, 0, 0, 0x90, 0, 0, 0, 0, 0, 93}, "hvc1.1.6.L93.90"},
		{vid.H265, []byte{1, 0x22, 0x20, 0, 0, 0, 0xB0, 0, 0, 0, 0, 0, 150}, "hvc1.2.4.H150.B0"},
		{vid.H265, []byte{1, 0x44, 0x08, 0, 0, 0, 0, 0, 0, 0, 0, 0, 120}, "hvc1.A4.10.L120"},
		{vid.VP9, []byte{0, 31, 0x82, 2, 2, 2, 0, 0}, "vp09.00.31.08"},
		{vid.VP9, []byte{2, 51, 0xA2, 9, 16, 9, 0, 0}, "vp09.02.51.10.01.09.16.09.00"},
		{vid.AV1, []byte{0x81, 8, 0x0C, 0}, "av01.0.08M.08"},
		{vid.AV1, []byte{0x81, 0x2D, 0xEC, 0}, "av01.1.13H.12"},
		{vid.AAC, []byte{0x11, 0x90}, "mp4a.40.2"},
		{vid.AAC, []byte{0xF9, 0x40}, "mp4a.40.42"},
		{vid.MP3, nil, "mp4a.40.34"},
		{vid.Opus, []byte{0}, "opus"},
		{vid.H264, []byte{1}, ""},
		{"theora", []byte{1, 2, 3, 4}, ""},
	} {
		got, err := CodecString(vid.Stream{Codec: c.codec, Config: c.config})
		if got != c.want || (err == nil) != (c.want != "") {
			t.Errorf("%s %x: %q, %v, want %q", c.codec, c.config, got, err, c.want)
		}
	}
}
