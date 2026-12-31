package hls

import (
	"bytes"
	"cmp"
	"errors"
	"fmt"
	"image"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/notnil/vid"
	"github.com/notnil/vid/h264"
	"github.com/notnil/vid/mp4"
)

var (
	avc = vid.Stream{Codec: vid.H264, Config: []byte{1, 0x64, 0, 0x28, 0xFF}, Width: 1280, Height: 720}
	aac = vid.Stream{Codec: vid.AAC, Config: []byte{0x11, 0x90}, SampleRate: 48000, Channels: 2}
)

// media is a playlist of a track, and the packets of its segments.
type media struct {
	target, first int
	lengths       []time.Duration
	clock         []string
	packets       [][]vid.Packet
	ended         bool
	kind          string
}

// play reads a track as a player does, and checks the rules of the format.
func play(t *testing.T, m *Memory, name string) (p media) {
	t.Helper()
	header := m.files[name+"/init.mp4"]
	for line := range strings.Lines(string(m.files[name+"/index.m3u8"])) {
		line = strings.TrimSpace(line)
		tag, value, _ := strings.Cut(line, ":")
		switch tag {
		case "#EXT-X-TARGETDURATION":
			p.target, _ = strconv.Atoi(value)
		case "#EXT-X-MEDIA-SEQUENCE":
			p.first, _ = strconv.Atoi(value)
		case "#EXT-X-PLAYLIST-TYPE":
			p.kind = value
		case "#EXT-X-PROGRAM-DATE-TIME":
			p.clock = append(p.clock, value)
		case "#EXT-X-ENDLIST":
			p.ended = true
		case "#EXTINF":
			f, err := strconv.ParseFloat(strings.TrimSuffix(value, ","), 64)
			if err != nil {
				t.Fatal(err)
			}
			d := time.Duration(f * 1e9)
			if seconds(d) > p.target {
				t.Errorf("%s: a segment of %v with target duration %d", name, d, p.target)
			}
			p.lengths = append(p.lengths, d)
		}
		if line == "" || line[0] == '#' {
			continue
		}
		data, ok := m.files[name+"/"+line]
		if !ok {
			t.Fatalf("%s: segment %s is missing", name, line)
		}
		r, err := mp4.NewReader(bytes.NewReader(append(slices.Clone(header), data...)))
		if err != nil {
			t.Fatal(err)
		}
		var list []vid.Packet
		for {
			q, err := r.Next()
			if err != nil {
				break
			}
			q.Data = bytes.Clone(q.Data)
			q.PTS, q.DTS = q.PTS-shift, q.DTS-shift
			list = append(list, q)
		}
		if len(list) == 0 || !list[0].Key {
			t.Fatalf("%s: segment %s does not start with a key frame", name, line)
		}
		p.packets = append(p.packets, list)
	}
	if len(p.packets) != len(p.lengths) || p.target == 0 {
		t.Fatalf("%s: bad playlist", name)
	}
	return p
}

func near(a, b time.Duration) bool { return (a - b).Abs() < 30*time.Microsecond }

func (p media) starts() (l []time.Duration) {
	for _, s := range p.packets {
		l = append(l, s[0].PTS.Round(time.Millisecond))
	}
	return l
}

// video makes frames with 25 per second and a key frame at the times in keys,
// and B frames.
func video(stream, seconds, size int, key func(i int) bool) (l []vid.Packet) {
	const frame = time.Second / 25
	for i := range seconds * 25 {
		pts := time.Duration(i) * frame
		if !key(i) && i%2 == 1 && i+1 < seconds*25 && !key(i+1) {
			pts += frame
		} else if !key(i) && i > 0 && i%2 == 0 && !key(i-1) {
			pts -= frame
		}
		l = append(l, vid.Packet{Stream: stream, Data: bytes.Repeat([]byte{byte(i)}, size), PTS: pts,
			DTS: time.Duration(i-1) * frame, Duration: frame, Key: key(i)})
	}
	return l
}

func audio(stream, seconds, size int) (l []vid.Packet) {
	for i := range seconds*48000/1024 + 1 {
		at := time.Duration(i-1) * 1024 * time.Second / 48000
		l = append(l, vid.Packet{Stream: stream, Data: bytes.Repeat([]byte{byte(i)}, size), PTS: at, DTS: at,
			Duration: 1024 * time.Second / 48000})
	}
	return l
}

func every(n int) func(int) bool { return func(i int) bool { return i%n == 0 } }

// interleave sorts the packets by DTS.
func interleave(lists ...[]vid.Packet) []vid.Packet {
	l := slices.Concat(lists...)
	slices.SortStableFunc(l, func(a, b vid.Packet) int { return cmp.Compare(a.DTS, b.DTS) })
	return l
}

func write(t *testing.T, w *Writer, list []vid.Packet) {
	t.Helper()
	for _, p := range list {
		data := bytes.Clone(p.Data)
		p.Data = data
		if err := w.Write(p); err != nil {
			t.Fatal(err)
		}
		clear(data) // the writer must have a copy
	}
}

func same(t *testing.T, name string, p media, want []vid.Packet) {
	t.Helper()
	got := slices.Concat(p.packets...)
	if len(got) != len(want) {
		t.Fatalf("%s: %d packets, want %d", name, len(got), len(want))
	}
	for i, g := range got {
		w := want[i]
		if !near(g.PTS, w.PTS) || !near(g.DTS, w.DTS) || !near(g.Duration, w.Duration) || !bytes.Equal(g.Data, w.Data) {
			t.Fatalf("%s: packet %d at %v %v for %v, want %v %v %v", name, i, g.PTS, g.DTS, g.Duration, w.PTS, w.DTS, w.Duration)
		}
	}
}

func TestOnDemand(t *testing.T) {
	m := &Memory{}
	w, err := NewWriter(m, nil,
		Track{Name: "720p", Stream: avc}, Track{Name: "360p", Stream: avc},
		Track{Name: "en", Stream: aac, Language: "en", Label: "English"}, Track{Name: "de", Stream: aac, Language: "de", Label: "Deutsch"})
	if err != nil {
		t.Fatal(err)
	}
	tracks := [][]vid.Packet{video(0, 20, 1000, every(50)), video(1, 20, 300, every(50)), audio(2, 33, 100), audio(3, 20, 100)}
	write(t, w, interleave(tracks...))
	if m.files[Main] != nil {
		t.Error("there is a playlist before Close")
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if w.Close() == nil || w.Write(vid.Packet{}) == nil {
		t.Error("the writer works after Close")
	}
	for i, name := range []string{"720p", "360p", "en", "de"} {
		p := play(t, m, name)
		same(t, name, p, tracks[i])
		if !p.ended || p.kind != "VOD" || p.first != 0 || len(p.clock) != 0 || p.target != 6 {
			t.Errorf("%s: %+v", name, p)
		}
		// A segment of audio starts with the packet closest to that of the video,
		// or with the first one after six seconds once the video has ended.
		limit := time.Duration(0)
		if i >= 2 {
			limit = 40 * time.Millisecond
		}
		for n, s := range p.starts() {
			if want := time.Duration(n) * 6 * time.Second; (s - want).Abs() > limit {
				t.Errorf("%s: segment %d starts at %v", name, n, s)
			}
		}
	}
	want := `#EXTM3U
#EXT-X-VERSION:7
#EXT-X-INDEPENDENT-SEGMENTS
#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="aac",NAME="English",LANGUAGE="en",DEFAULT=YES,AUTOSELECT=YES,CHANNELS="2",URI="en/index.m3u8"
#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="aac",NAME="Deutsch",LANGUAGE="de",AUTOSELECT=YES,CHANNELS="2",URI="de/index.m3u8"
#EXT-X-STREAM-INF:BANDWIDTH=N,AVERAGE-BANDWIDTH=N,CODECS="avc1.640028,mp4a.40.2",RESOLUTION=1280x720,FRAME-RATE=25.000,AUDIO="aac"
720p/index.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=N,AVERAGE-BANDWIDTH=N,CODECS="avc1.640028,mp4a.40.2",RESOLUTION=1280x720,FRAME-RATE=25.000,AUDIO="aac"
360p/index.m3u8
`
	if got := regexp.MustCompile(`BANDWIDTH=\d+`).ReplaceAllString(string(m.files[Main]), "BANDWIDTH=N"); got != want {
		t.Errorf("main playlist:\n%s", got)
	}
	// 200 and 37.5 kbit/s, and the index.
	n, _ := strconv.Atoi(string(regexp.MustCompile(`BANDWIDTH=(\d+)`).FindSubmatch(m.files[Main])[1]))
	if n < 237500 || n > 255000 {
		t.Errorf("bandwidth %d", n)
	}
}

// TestUneven has key frames that differ between the tracks.
func TestUneven(t *testing.T) {
	m := &Memory{}
	w, err := NewWriter(m, nil, Track{Name: "a", Stream: avc}, Track{Name: "b", Stream: avc}, Track{Name: "c", Stream: avc}, Track{Name: "s", Stream: aac})
	if err != nil {
		t.Fatal(err)
	}
	// Scene changes are at different frames, but every 150 are for segments.
	tracks := [][]vid.Packet{
		video(0, 24, 100, func(i int) bool { return i%150 == 0 || i == 77 || i == 149 }),
		video(1, 24, 100, func(i int) bool { return i%150 == 0 || i == 151 || i == 290 }),
		video(2, 24, 100, func(i int) bool { return i%150 == 3 || i == 0 }), // late
		audio(3, 24, 10),
	}
	write(t, w, slices.Concat(tracks[3], tracks[1], tracks[2], tracks[0])) // the worst order
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	for i, want := range [][]time.Duration{{0, 6000, 12000, 18000}, {0, 6000, 12000, 18000}, {0, 6120, 12120, 18120}, {-21, 5995, 12011, 18005}} {
		name := w.tracks[i].Name
		p := play(t, m, name)
		same(t, name, p, tracks[i])
		for j := range want {
			want[j] *= time.Millisecond
		}
		if got := p.starts(); !slices.Equal(got, want) {
			t.Errorf("%s: segments at %v, want %v", name, got, want)
		}
	}
}

func TestLive(t *testing.T) {
	for _, window := range []int{0, 5} {
		m := &Memory{}
		start := time.Date(2026, 12, 31, 23, 59, 50, 0, time.UTC)
		w, err := NewWriter(m, &Options{SegmentLength: 2 * time.Second, Live: true, Window: window, Start: start},
			Track{Name: "v", Stream: avc, Bandwidth: 5e6}, Track{Name: "a", Stream: aac})
		if err != nil {
			t.Fatal(err)
		}
		most := 0
		var before media
		for i, p := range interleave(video(0, 60, 1000, every(50)), audio(1, 60, 100)) {
			write(t, w, []vid.Packet{p})
			if m.files[Main] == nil || i%40 != 0 {
				continue
			}
			v := play(t, m, "v")
			play(t, m, "a")
			most = max(most, len(m.files))
			if v.ended || v.first+len(v.packets) < before.first+len(before.packets) || v.first < before.first {
				t.Fatalf("playlist goes back from %+v to %+v", before, v)
			}
			// The segments of the last playlist must still be there.
			for j := range before.packets {
				if m.files[fmt.Sprintf("v/%d.m4s", before.first+j)] == nil {
					t.Fatalf("segment %d is gone too early", before.first+j)
				}
			}
			before = v
		}
		if !strings.Contains(string(m.files[Main]), "BANDWIDTH=50") {
			t.Errorf("main playlist: %s", m.files[Main])
		}
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
		v := play(t, m, "v")
		if window == 0 {
			if v.kind != "EVENT" || len(v.packets) != 30 || v.first != 0 || v.clock[5] != "2027-01-01T00:00:00.000Z" {
				t.Errorf("%d segments, %s, %s", len(v.packets), v.kind, v.clock)
			}
			continue
		}
		if v.kind != "" || len(v.packets) != window || v.first != 25 || !v.ended {
			t.Errorf("%d segments from %d, %s", len(v.packets), v.first, v.kind)
		}
		if most > 2*(2*window+5)+1 {
			t.Errorf("%d files at once", most)
		}
	}
}

// TestSmallWindow checks that a window is never shorter than three times the
// target duration.
func TestSmallWindow(t *testing.T) {
	m := &Memory{}
	w, _ := NewWriter(m, &Options{SegmentLength: 2 * time.Second, Live: true, Window: 1}, Track{Name: "v", Stream: avc})
	write(t, w, video(0, 20, 10, every(50)))
	if v := play(t, m, "v"); len(v.packets) != 3 || len(v.clock) != 3 {
		t.Errorf("%d segments", len(v.packets))
	}
}

func TestAudioOnly(t *testing.T) {
	for _, tracks := range [][]Track{
		{{Stream: aac}},
		{{Stream: aac, Group: "low"}, {Stream: aac, Group: "high"}},
		{{Stream: aac, Language: "en"}, {Stream: aac, Language: "fr"}},
	} {
		m := &Memory{}
		w, err := NewWriter(m, nil, tracks...)
		if err != nil {
			t.Fatal(err)
		}
		var lists [][]vid.Packet
		for i := range tracks {
			lists = append(lists, audio(i, 20, 100))
		}
		write(t, w, interleave(lists...))
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
		for i := range tracks {
			p := play(t, m, fmt.Sprint("audio", i))
			same(t, "audio", p, lists[i])
			if len(p.packets) != 4 {
				t.Errorf("%d segments", len(p.packets))
			}
		}
		main := string(m.files[Main])
		grouped := tracks[0].Language != ""
		variants := len(tracks)
		if grouped {
			variants = 1
		}
		if strings.Count(main, "STREAM-INF") != variants || strings.Contains(main, "EXT-X-MEDIA") != grouped || strings.Contains(main, "AUDIO=") != grouped {
			t.Errorf("main playlist:\n%s", main)
		}
	}
}

func TestErrors(t *testing.T) {
	for _, tracks := range [][]Track{
		{}, {{}}, {{Name: "../x", Stream: avc}}, {{Name: "..", Stream: avc}}, {{Name: "main.m3u8", Stream: avc}},
		{{Name: "x", Stream: avc}, {Name: "X", Stream: avc}}, {{Label: "\"", Stream: aac}}, {{Language: "a\nb", Stream: aac}},
		{{Stream: avc, VideoRange: "hdr"}}, {{Label: "a", Stream: aac}, {Label: "a", Stream: aac}},
		{{Stream: vid.Stream{Codec: vid.H264, Config: []byte{1}, Width: 1, Height: 1}}},
	} {
		if _, err := NewWriter(&Memory{}, nil, tracks...); err == nil {
			t.Errorf("no error for %+v", tracks)
		}
	}
	for _, o := range []Options{{Window: 5}, {SegmentLength: -1}, {Window: -1, Live: true}} {
		if _, err := NewWriter(&Memory{}, &o, Track{Stream: avc}); err == nil {
			t.Errorf("no error for %+v", o)
		}
	}
	w, _ := NewWriter(&Memory{}, nil, Track{Stream: avc})
	good := vid.Packet{PTS: time.Second, DTS: time.Second, Key: true, Data: []byte{1}}
	for i, f := range []func(p *vid.Packet){
		func(p *vid.Packet) { p.Stream = 1 }, func(p *vid.Packet) { p.PTS = 0 }, func(p *vid.Packet) { p.Key = false },
		func(p *vid.Packet) { p.DTS = -time.Minute }, func(p *vid.Packet) { p.Duration = -1 },
		func(p *vid.Packet) { p.DTS = 0 },
	} {
		if i == 5 {
			if err := w.Write(good); err != nil {
				t.Fatal(err)
			}
		}
		p := good
		if f(&p); w.Write(p) == nil {
			t.Errorf("no error for %+v", p)
		}
	}
	if err := w.Close(); err != nil {
		t.Error(err)
	}
	w, _ = NewWriter(&Memory{}, nil, Track{Stream: avc})
	if w.Close() == nil {
		t.Error("no error without packets")
	}
	f := &full{}
	w, _ = NewWriter(f, nil, Track{Stream: avc})
	f.err = errors.New("disk full")
	if w.Write(good) != nil || w.Close() != f.err || w.Close() != f.err || w.Write(good) != f.err {
		t.Error("an error of the storage is lost")
	}
}

type full struct {
	Memory
	err error
}

func (f *full) Put(string, []byte) error { return f.err }

func TestServe(t *testing.T) {
	dir := t.TempDir()
	m := &Memory{}
	for _, s := range []Storage{Dir(filepath.Join(dir, "new")), m} {
		for _, text := range []string{"old", "playlist"} {
			if err := s.Put("a/b.m3u8", []byte(text)); err != nil {
				t.Fatal(err)
			}
		}
		s.Put("a/0.m4s", []byte("0123456789"))
		s.Put("a/1.m4s", nil)
		if err := s.Remove("a/1.m4s"); err != nil {
			t.Fatal(err)
		}
		if err := s.Remove("a/1.m4s"); !errors.Is(err, fs.ErrNotExist) {
			t.Error(err)
		}
	}
	for _, h := range []http.Handler{m, Handler(os.DirFS(filepath.Join(dir, "new")))} {
		get := func(url, span string) *httptest.ResponseRecorder {
			r := httptest.NewRequest("GET", url, nil)
			if span != "" {
				r.Header.Set("Range", span)
			}
			w := httptest.NewRecorder()
			h.ServeHTTP(w, r)
			return w
		}
		if w := get("/a/b.m3u8", ""); w.Body.String() != "playlist" || w.Header().Get("Content-Type") != "application/vnd.apple.mpegurl" {
			t.Errorf("%v %s", w.Header(), w.Body)
		}
		if w := get("/a/0.m4s", "bytes=2-4"); w.Code != 206 || w.Body.String() != "234" || w.Header().Get("Content-Type") != "video/mp4" {
			t.Errorf("%d %v %s", w.Code, w.Header(), w.Body)
		}
		if w := get("/a/1.m4s", ""); w.Code != 404 {
			t.Error(w.Code)
		}
	}
}

// TestEncoders runs an encoder for each of two bitrates at the same time, and
// lets FFmpeg play the result.
func TestEncoders(t *testing.T) {
	dir := t.TempDir()
	const frames, rate = 75, 25
	var encoders []*h264.Encoder
	var tracks []Track
	for i, q := range []int{20, 35} {
		e, err := h264.NewEncoder(h264.EncoderOptions{Width: 160, Height: 96, RateNum: rate, RateDen: 1, Quality: q, Workers: 1})
		if err != nil {
			t.Fatal(err)
		}
		encoders = append(encoders, e)
		tracks = append(tracks, Track{Name: fmt.Sprint("q", i), Stream: e.Stream()})
	}
	w, err := NewWriter(Dir(dir), &Options{SegmentLength: time.Second}, tracks...)
	if err != nil {
		t.Fatal(err)
	}
	var wait sync.WaitGroup
	for i, e := range encoders {
		wait.Go(func() {
			write := func(l []vid.Packet, err error) {
				if err != nil {
					t.Error(err)
				}
				for _, p := range l {
					p.Stream = i
					if err := w.Write(p); err != nil {
						t.Error(err)
					}
				}
			}
			for n := range frames {
				m := image.NewGray(image.Rect(0, 0, 160, 96))
				for j := range m.Pix {
					m.Pix[j] = uint8(j%160*2 + j/160 + 3*n)
				}
				write(e.Encode(&vid.Frame{Image: m, PTS: time.Duration(n) * time.Second / rate, Duration: time.Second / rate, Key: n%rate == 0}))
			}
			write(e.Flush())
		})
	}
	wait.Wait()
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	for i := range tracks {
		if l, _ := filepath.Glob(filepath.Join(dir, fmt.Sprint("q", i), "*.m4s")); len(l) != 3 {
			t.Errorf("%d segments", len(l))
		}
	}
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg is not installed")
	}
	for i := range tracks {
		out, err := exec.Command("ffmpeg", "-v", "warning", "-i", filepath.Join(dir, Main), "-map", fmt.Sprint("0:v:", i), "-f", "framemd5", "-").CombinedOutput()
		if err != nil {
			t.Fatalf("%v: %s", err, out)
		}
		if n := strings.Count(string(out), "\n0,"); n != frames {
			t.Errorf("FFmpeg finds %d frames:\n%s", n, out)
		}
	}
}
