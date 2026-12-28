package webm

import (
	"bytes"
	"compress/zlib"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/notnil/vid"
)

func readAll(t testing.TB, data []byte) (*Reader, []vid.Packet) {
	t.Helper()
	r, err := NewReader(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	return r, rest(t, r)
}

func rest(t testing.TB, r vid.Demuxer) (list []vid.Packet) {
	t.Helper()
	last := map[int]time.Duration{}
	for {
		p, err := r.Next()
		if err == io.EOF {
			return list
		}
		if err != nil {
			t.Fatal(err)
		}
		if d, ok := last[p.Stream]; p.DTS > p.PTS || ok && p.DTS < d {
			t.Errorf("stream %d: DTS %v after %v, PTS %v", p.Stream, p.DTS, d, p.PTS)
		}
		last[p.Stream] = p.DTS
		p.Data = bytes.Clone(p.Data)
		list = append(list, p)
	}
}

// probe compares packets with lines from ffprobe: stream, PTS, duration, size
// and flags.
func probe(t *testing.T, list []vid.Packet, text string) {
	t.Helper()
	var byStream [8][]vid.Packet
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
		if math.Abs(p.PTS.Seconds()-pts) > 1.1e-3 || strconv.Itoa(len(p.Data)) != f[3] || p.Key != strings.Contains(f[4], "K") {
			t.Fatalf("packet %v %d %v, want %s", p.PTS, len(p.Data), p.Key, line)
		}
	}
	if n != len(list) {
		t.Fatalf("%d packets, want %d", len(list), n)
	}
}

func files() (list []string) {
	for _, p := range []string{"testdata/*.webm", "testdata/*.mkv"} {
		m, _ := filepath.Glob(p)
		list = append(list, m...)
	}
	return list
}

func TestRead(t *testing.T) {
	codecs := map[string][2]vid.Codec{"vp8.webm": {vid.VP8, vid.Opus}, "live.webm": {vid.VP9, "A_VORBIS"}, "h264.mkv": {vid.H264, vid.AAC}, "h265.mkv": {vid.H265, vid.MP3}}
	for _, f := range files() {
		t.Run(filepath.Base(f), func(t *testing.T) {
			data, _ := os.ReadFile(f)
			want, err := os.ReadFile(f + ".txt")
			if err != nil {
				t.Fatal(err)
			}
			r, list := readAll(t, data)
			s := r.Streams()
			if len(s) != 2 || s[0].Codec != codecs[filepath.Base(f)][0] || s[0].Width != 96 || s[0].Height != 64 ||
				s[1].Codec != codecs[filepath.Base(f)][1] || s[1].SampleRate != 48000 || s[1].Channels != 1 {
				t.Errorf("streams %+v", s)
			}
			if d := s[0].Duration; !strings.Contains(f, "live") && (d < 2*time.Second || d > 2100*time.Millisecond) {
				t.Errorf("the duration is %v", d)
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
	for _, f := range files() {
		data, _ := os.ReadFile(f)
		r, list := readAll(t, data)
		for _, shift := range []time.Duration{0, 700 * time.Second, -time.Second} {
			for _, live := range []bool{false, true} {
				t.Run(fmt.Sprint(filepath.Base(f), shift, live), func(t *testing.T) {
					b := &buffer{}
					b.Write([]byte("something")) // files may start anywhere
					streams := append([]vid.Stream(nil), r.Streams()...)
					streams[0].Rotation = 90
					var w *Writer
					var err error
					if live {
						w, err = NewStreamWriter(struct{ io.Writer }{b}, streams...)
					} else {
						w, err = NewWriter(b, streams...)
					}
					if err != nil {
						t.Fatal(err)
					}
					first := time.Duration(math.MaxInt64)
					for _, p := range list {
						p.PTS, p.DTS = p.PTS+shift, p.DTS+shift
						first = min(first, p.DTS)
						if err := w.Write(p); err != nil {
							t.Fatal(err)
						}
					}
					if err := w.Close(); err != nil {
						t.Fatal(err)
					}
					if w.Write(vid.Packet{}) == nil {
						t.Error("writing after Close works")
					}
					if w.Close() != nil {
						t.Error("closing twice fails")
					}
					r2, got := readAll(t, b.b[9:])
					if len(got) != len(list) {
						t.Fatalf("%d packets, want %d", len(got), len(list))
					}
					offset := got[0].PTS - list[0].PTS
					if first >= 0 && (offset-shift).Abs() > time.Millisecond {
						t.Errorf("the times have moved by %v", offset-shift)
					}
					var lines strings.Builder
					for i, p := range got {
						w := list[i]
						if p.Stream != w.Stream || p.Key != w.Key || !bytes.Equal(p.Data, w.Data) || (p.PTS-w.PTS-offset).Abs() > 2*time.Millisecond {
							t.Fatalf("packet %d: %v %v %v, want %v %v %v", i, p.Stream, p.Key, p.PTS, w.Stream, w.Key, w.PTS+offset)
						}
						key := "_"
						if p.Key {
							key = "K"
						}
						fmt.Fprintf(&lines, "%d,%f,,%d,%s\n", p.Stream, p.PTS.Seconds(), len(p.Data), key)
					}
					for i, s := range r2.Streams() {
						w := streams[i]
						if live != (s.Duration == 0) {
							t.Errorf("the duration is %v", s.Duration)
						}
						s.Duration, w.Duration = 0, 0
						if !reflect.DeepEqual(s, w) {
							t.Errorf("stream %+v, want %+v", s, w)
						}
					}
					if _, err := exec.LookPath("ffprobe"); err != nil {
						t.Skip("ffprobe is not installed")
					}
					name := filepath.Join(t.TempDir(), "x.mkv")
					os.WriteFile(name, b.b[9:], 0o666)
					out, err := exec.Command("ffprobe", "-v", "warning", "-show_entries", "packet=stream_index,pts_time,duration_time,size,flags", "-of", "csv=p=0", name).CombinedOutput()
					if err != nil {
						t.Fatalf("%v: %s", err, out)
					}
					probe(t, got, string(out))
					out, _ = exec.Command("ffprobe", "-v", "warning", "-show_entries", "side_data=rotation", "-of", "csv=p=0", name).CombinedOutput()
					if !strings.Contains(string(out), "-90") { // it counts counterclockwise
						t.Errorf("ffprobe finds the rotation %q", out)
					}
				})
			}
		}
	}
}

func TestWriterErrors(t *testing.T) {
	for _, s := range [][]vid.Stream{nil, {{Codec: vid.H264, Width: 9, Height: 9}}, {{Codec: "x", Width: 9, Height: 9}}, {{Codec: vid.VP8}},
		{{Codec: vid.Opus, SampleRate: 48000, Channels: 2, Config: []byte{1}}}} {
		if _, err := NewWriter(&buffer{}, s...); err == nil {
			t.Errorf("%+v: no error", s)
		}
	}
}

func TestSeek(t *testing.T) {
	for _, f := range files() {
		data, _ := os.ReadFile(f)
		r, list := readAll(t, data)
		for ms := -500; ms < 2500; ms += 130 {
			to := time.Duration(ms) * time.Millisecond
			want := -1
			for i, p := range list {
				if p.Stream == 0 && p.Key && (p.PTS <= to || want < 0) {
					want = i
				}
			}
			if err := r.Seek(to); err != nil {
				t.Fatal(err)
			}
			got := rest(t, r)
			if want == 0 || to < 0 {
				if len(got) != len(list) {
					t.Errorf("%s: %d of %d packets after Seek(%v)", f, len(got), len(list), to)
				}
				continue
			}
			for len(got) > 0 && got[0].Stream != 0 {
				got = got[1:]
			}
			if got[0].PTS != list[want].PTS || !bytes.Equal(got[len(got)-1].Data, list[len(list)-1].Data) {
				t.Errorf("%s: Seek(%v) moves to %v, not %v", f, to, got[0].PTS, list[want].PTS)
			}
		}
	}
}

func TestLacing(t *testing.T) {
	long := bytes.Repeat([]byte{7}, 300)
	parts := [][]byte{long, []byte("abc"), []byte("de"), []byte("f")}
	all := bytes.Join(parts, nil)
	xiph := append([]byte{3, 255, 45, 3, 2}, all...)
	// 300, then differences of -297 and -1.
	ebml := append([]byte{3, 0x41, 0x2C, 0x40 | byte((8191-297)>>8), byte((8191 - 297) & 255), 0x80 | 62}, all...)
	for kind, b := range map[byte][]byte{1: xiph, 3: ebml} {
		got, err := unlace(b, kind)
		if err != nil || !reflect.DeepEqual(got, parts) {
			t.Errorf("lacing %d: %v, %d parts", kind, err, len(got))
		}
		for n := range len(b) - len(all) {
			if _, err := unlace(b[:n], kind); err == nil {
				t.Errorf("lacing %d: no error for %d bytes", kind, n)
			}
		}
	}
	got, err := unlace([]byte("\x02aabbcc"), 2)
	if err != nil || len(got) != 3 || string(got[1]) != "bb" {
		t.Errorf("fixed lacing: %v, %q", err, got)
	}
	if _, err := unlace([]byte("\x02aabbc"), 2); err == nil {
		t.Error("fixed lacing: no error for a wrong size")
	}
}

// TestCompression reads frames without their common start, and compressed ones.
func TestCompression(t *testing.T) {
	file := func(encoding []byte, frame []byte) []byte {
		v := appendNumber(appendNumber(nil, idWidth, 8), idHeight, 8)
		k := appendNumber(appendNumber(nil, idNumber, 1), idType, 1)
		k = appendBytes(appendBytes(k, idCodec, "V_VP8"), idVideo, v)
		k = appendBytes(k, idEncodings, appendBytes(nil, idEncoding, encoding))
		c := appendBytes(appendNumber(nil, idTime, 5), idSimpleBlock, append([]byte{0x81, 0, 1, 0x80}, frame...))
		s := appendBytes(nil, idTracks, appendBytes(nil, idTrack, k))
		s = appendBytes(s, idCluster, c)
		b := appendBytes(nil, idHeader, appendBytes(nil, idDocType, "matroska"))
		return appendBytes(b, idSegment, s)
	}
	strip := appendBytes(nil, idCompression, appendBytes(appendNumber(nil, idAlgorithm, 3), idSettings, "ab"))
	if _, got := readAll(t, file(strip, []byte("cd"))); len(got) != 1 || string(got[0].Data) != "abcd" || got[0].PTS != 6*time.Millisecond {
		t.Errorf("stripped: %v", got)
	}
	var z bytes.Buffer
	d := zlib.NewWriter(&z)
	d.Write([]byte("a frame"))
	d.Close()
	if _, got := readAll(t, file(appendBytes(nil, idCompression, []byte{}), z.Bytes())); len(got) != 1 || string(got[0].Data) != "a frame" {
		t.Errorf("deflated: %v", got)
	}
	r, err := NewReader(bytes.NewReader(file(appendNumber(nil, idEncodingType, 1), nil)))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.Next(); err == nil {
		t.Error("no error for an encrypted stream")
	}
}

// TestDamaged cuts files and changes bytes: there may be errors, but no
// panics, and no packets after the cut.
func TestDamaged(t *testing.T) {
	for _, f := range files() {
		data, _ := os.ReadFile(f)
		_, list := readAll(t, data)
		for n := 0; n < len(data); n += 97 {
			got := try(data[:n])
			if got > len(list) {
				t.Errorf("%s: %d packets from %d bytes", f, got, n)
			}
			b := bytes.Clone(data)
			b[n] ^= 0x55
			try(b)
		}
	}
}

func try(data []byte) (n int) {
	r, err := NewReader(bytes.NewReader(data))
	if err != nil {
		return 0
	}
	for i := range 2 {
		for range 10000 {
			if _, err := r.Next(); err != nil {
				break
			}
			if i == 0 {
				n++
			}
		}
		if r.Seek(time.Second) != nil {
			break
		}
	}
	return n
}

func FuzzRead(f *testing.F) {
	for _, name := range files() {
		data, _ := os.ReadFile(name)
		f.Add(data)
	}
	f.Fuzz(func(t *testing.T, data []byte) { try(data) })
}

func TestNumbers(t *testing.T) {
	for _, v := range []int{0, 1, 126, 127, 128, 16382, 16383, 1 << 20, 1 << 30} {
		b := appendSize(nil, v)
		if got, n := vint(b, false); got != uint64(v) || n != len(b) {
			t.Errorf("%d turns into %d", v, got)
		}
	}
	if got, _ := vint(appendSize8(nil, unknownSize), false); got != unknownSize {
		t.Errorf("the unknown size turns into %x", got)
	}
	if v := number(binary.BigEndian.AppendUint32(nil, 70000)); v != 70000 {
		t.Error(v)
	}
}
