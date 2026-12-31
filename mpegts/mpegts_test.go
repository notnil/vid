package mpegts

import (
	"bytes"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/notnil/vid"
	_ "github.com/notnil/vid/h264"
	_ "github.com/notnil/vid/h265"
	"github.com/notnil/vid/mp4"
)

func read(t testing.TB, data []byte) (*Reader, []vid.Packet) {
	t.Helper()
	// A reader without Seek, which gives a few bytes at a time.
	r, err := NewReader(struct{ io.Reader }{bytes.NewReader(data)})
	if err != nil {
		t.Fatal(err)
	}
	var l []vid.Packet
	for {
		p, err := r.Next()
		if err == io.EOF {
			return r, l
		}
		if err != nil {
			t.Fatal(err)
		}
		l = append(l, p)
	}
}

func files(t testing.TB) []string {
	l, _ := filepath.Glob("testdata/*ts")
	if len(l) != 4 {
		t.Fatal("test data is missing")
	}
	return l
}

func TestRead(t *testing.T) {
	want := map[string][]vid.Stream{
		"h264.ts":  {{Codec: vid.H264, Width: 96, Height: 64}, {Codec: vid.AAC, SampleRate: 44100, Channels: 1, Config: []byte{0x12, 0x08}}},
		"h265.ts":  {{Codec: vid.H265, Width: 96, Height: 64}, {Codec: vid.MP3, SampleRate: 44100, Channels: 1}},
		"blu.m2ts": {{Codec: vid.H264, Width: 96, Height: 64}},
		"audio.ts": {{Codec: vid.AAC, SampleRate: 44100, Channels: 2, Config: []byte{0x12, 0x10}}},
	}
	for _, name := range files(t) {
		t.Run(filepath.Base(name), func(t *testing.T) {
			data, _ := os.ReadFile(name)
			r, list := read(t, data)
			for i, w := range want[filepath.Base(name)] {
				if i >= len(r.Streams()) {
					t.Fatalf("streams %+v", r.Streams())
				}
				s := r.Streams()[i]
				if s.Video() {
					w.Config = s.Config
				}
				if s.Codec != w.Codec || s.Width != w.Width || s.Height != w.Height || s.SampleRate != w.SampleRate || s.Channels != w.Channels || !bytes.Equal(s.Config, w.Config) {
					t.Errorf("stream %+v, want %+v", s, w)
				}
			}
			text, err := os.ReadFile(name + ".txt")
			if err != nil {
				t.Fatal(err)
			}
			// Lines of ffprobe have the stream, PTS, DTS, size and flags.
			var probe [2][][]string
			for line := range strings.Lines(string(text)) {
				if f := strings.Split(strings.TrimSpace(line), ","); len(f) >= 5 {
					probe[f[0][0]-'0'] = append(probe[f[0][0]-'0'], f)
				}
			}
			n := 0
			shift := math.NaN()
			for _, p := range list {
				if len(probe[p.Stream]) == 0 {
					t.Fatal("too many packets")
				}
				f := probe[p.Stream][0]
				probe[p.Stream] = probe[p.Stream][1:]
				pts, _ := strconv.ParseFloat(f[1], 64)
				dts, _ := strconv.ParseFloat(f[2], 64)
				if math.IsNaN(shift) {
					shift = pts - p.PTS.Seconds()
				}
				if math.Abs(p.PTS.Seconds()+shift-pts) > 1e-4 || math.Abs(p.DTS.Seconds()+shift-dts) > 1e-4 || p.Key != strings.Contains(f[4], "K") {
					t.Fatalf("packet %d of %d at %v %v key %v, want %v", n, p.Stream, p.PTS, p.DTS, p.Key, f)
				}
				if s := r.Streams()[p.Stream]; s.Video() && p.Duration != 40*time.Millisecond {
					t.Errorf("duration %v", p.Duration)
				} else if size, _ := strconv.Atoi(f[3]); s.Codec == vid.MP3 && len(p.Data) != size {
					t.Errorf("%d bytes, want %d", len(p.Data), size)
				}
				n++
			}
			if len(probe[0])+len(probe[1]) != 0 {
				t.Errorf("%d and %d packets are missing", len(probe[0]), len(probe[1]))
			}
			if name == "testdata/h264.ts" && (r.Start() < 1400*time.Millisecond || r.Start() > 1500*time.Millisecond) {
				t.Errorf("start %v", r.Start())
			}
		})
	}
}

// TestDecode decodes the video with this library, and what is left of it in an
// MP4 file with FFmpeg.
func TestDecode(t *testing.T) {
	for _, name := range files(t)[1:] {
		f, err := os.Open(name)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		r, err := vid.Open(f)
		if err != nil {
			t.Fatal(err)
		}
		n := 0
		for {
			g, err := r.Next()
			if err == io.EOF {
				break
			}
			if err != nil || g.Damaged {
				t.Fatal(err, g)
			}
			g.Release()
			n++
		}
		if n != 50 {
			t.Errorf("%s: %d frames", name, n)
		}
		if _, err := exec.LookPath("ffmpeg"); err != nil {
			continue
		}
		data, _ := os.ReadFile(name)
		s, list := read(t, data)
		file, err := os.Create(filepath.Join(t.TempDir(), "x.mp4"))
		if err != nil {
			t.Fatal(err)
		}
		defer file.Close()
		w, err := mp4.NewWriter(file, s.Streams()...)
		if err != nil {
			t.Fatal(err)
		}
		for _, p := range list {
			if err := w.Write(p); err != nil {
				t.Fatal(err)
			}
		}
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
		hashes := func(name string) (l []string) {
			for _, kind := range []string{"v", "a?"} {
				if kind != "v" && !strings.Contains(name, "26") {
					continue
				}
				out, err := exec.Command("ffmpeg", "-v", "warning", "-i", name, "-map", "0:"+kind, "-f", "framemd5", "-").CombinedOutput()
				if err != nil {
					t.Fatalf("%v: %s", err, out)
				}
				for line := range strings.Lines(string(out)) {
					if line[0] != '#' {
						l = append(l, line[strings.LastIndex(line, ",")+1:])
					}
				}
			}
			return l
		}
		if a, b := hashes(name), hashes(file.Name()); len(b) < 50 || !slices.Equal(a[:50], b[:50]) {
			t.Errorf("%s: FFmpeg decodes something else from MP4: %d and %d frames", name, len(a), len(b))
		}
	}
}

// TestDamage loses, repeats and breaks packets.
func TestDamage(t *testing.T) {
	data, _ := os.ReadFile("testdata/h264.ts")
	_, all := read(t, data)
	part := func(from, to int) []byte { return slices.Clone(data[from*188 : to*188]) }
	n := len(data) / 188

	twice := part(0, n)
	twice = slices.Insert(twice, 60*188, part(59, 60)...)
	if _, l := read(t, twice); len(l) != len(all) {
		t.Errorf("%d packets of %d with one twice", len(l), len(all))
	}
	junk := slices.Concat([]byte("junk"), part(0, 50), []byte("more junk"), part(50, n), []byte("end"))
	if _, l := read(t, junk); len(l) != len(all) {
		t.Errorf("%d packets of %d with junk", len(l), len(all))
	}
	gap := slices.Concat(part(0, 80), part(85, n))
	if _, l := read(t, gap); len(l) < len(all)-14 || len(l) == len(all) {
		t.Errorf("%d packets of %d with a gap", len(l), len(all))
	} else {
		for i, p := range l {
			if p.Stream == 1 && i > 0 && p.Duration > 24*time.Millisecond {
				t.Errorf("audio of %v", p.Duration)
			}
		}
	}
	// A recording starts anywhere: video starts at a key frame then.
	tables := part(0, 3)
	if _, l := read(t, slices.Concat(tables, part(20, n))); len(l) == 0 {
		t.Error("nothing")
	} else {
		for _, p := range l {
			if p.Stream == 0 {
				if !p.Key {
					t.Error("video starts without a key frame")
				}
				break
			}
		}
	}
	for _, bad := range [][]byte{nil, []byte("hello"), make([]byte, 10000), bytes.Repeat([]byte{0x47, 0, 0, 0}, 5000)} {
		if _, err := NewReader(bytes.NewReader(bad)); err == nil {
			t.Error("no error for something else")
		}
	}
}

func FuzzRead(f *testing.F) {
	for _, name := range files(f) {
		data, _ := os.ReadFile(name)
		f.Add(data[:min(len(data), 188*60)])
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		r, err := NewReader(bytes.NewReader(data))
		if err != nil {
			return
		}
		for {
			p, err := r.Next()
			if err != nil {
				return
			}
			if p.Stream >= len(r.Streams()) || p.PTS < p.DTS || p.Duration < 0 {
				t.Fatalf("%+v", p)
			}
		}
	})
}
