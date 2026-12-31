package hls

import (
	"bytes"
	"context"
	"crypto/aes"
	"crypto/cipher"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/notnil/vid"
	"github.com/notnil/vid/mpegts"
)

func readAll(t testing.TB, r vid.Demuxer) (l []vid.Packet) {
	t.Helper()
	for {
		p, err := r.Next()
		if err == io.EOF {
			return l
		}
		if err != nil {
			t.Fatal(err)
		}
		l = append(l, p)
	}
}

func of(l []vid.Packet, stream int) (m []vid.Packet) {
	for _, p := range l {
		if p.Stream == stream {
			m = append(m, p)
		}
	}
	return m
}

// equal compares packets, whose times may differ by a shift, and their data.
func equal(t *testing.T, what string, got, want []vid.Packet, shift time.Duration) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d packets, want %d", what, len(got), len(want))
	}
	for i, g := range got {
		w := want[i]
		if !near(g.PTS, w.PTS+shift) || !near(g.DTS, w.DTS+shift) || g.Key != w.Key || !bytes.Equal(g.Data, w.Data) {
			t.Fatalf("%s: packet %d at %v %v with %d bytes, want %v %v with %d", what, i, g.PTS, g.DTS, len(g.Data), w.PTS+shift, w.DTS+shift, len(w.Data))
		}
	}
}

// TestReadWritten reads what the writer makes, from files and over HTTP.
func TestReadWritten(t *testing.T) {
	dir := t.TempDir()
	w, err := NewWriter(Dir(dir), nil,
		Track{Name: "small", Stream: avc}, Track{Name: "large", Stream: avc},
		Track{Name: "en", Stream: aac, Language: "en-US"}, Track{Name: "de", Stream: aac, Language: "de"})
	if err != nil {
		t.Fatal(err)
	}
	tracks := [][]vid.Packet{video(0, 20, 300, every(50)), video(1, 20, 1000, every(50)), audio(2, 20, 100), audio(3, 20, 70)}
	write(t, w, interleave(tracks...))
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	for i := range tracks[2] {
		tracks[2][i].Key, tracks[3][i].Key = true, true
	}
	server := httptest.NewServer(Handler(os.DirFS(dir)))
	defer server.Close()
	for _, address := range []string{filepath.Join(dir, Main), server.URL + "/" + Main} {
		r, err := Open(t.Context(), address, nil)
		if err != nil {
			t.Fatal(err)
		}
		if v, n := r.Variants(); len(v) != 2 || n != 1 || v[0].Codecs != "avc1.640028,mp4a.40.2" || v[1].Width != 1280 || v[1].FrameRate != 25 || v[1].Average <= 0 || r.Live() {
			t.Errorf("%+v %d", v, n)
		}
		if s := r.Streams(); len(s) != 2 || s[0].Codec != vid.H264 || s[0].Width != 1280 || s[1].Codec != vid.AAC || !bytes.Equal(s[1].Config, aac.Config) {
			t.Errorf("%+v", s)
		}
		l := readAll(t, r)
		if !slices.IsSortedFunc(l, func(a, b vid.Packet) int { return int((a.DTS - b.DTS) / time.Microsecond) }) {
			t.Error("the packets are not in the order of DTS")
		}
		equal(t, "video", of(l, 0), tracks[1], 0)
		equal(t, "audio", of(l, 1), tracks[2], 0)

		r, err = Open(t.Context(), address, &ReadOptions{Language: "de", Choose: func(v []Variant) int { return 0 }})
		if err != nil {
			t.Fatal(err)
		}
		l = readAll(t, r)
		equal(t, "small video", of(l, 0), tracks[0], 0)
		equal(t, "German", of(l, 1), tracks[3], 0)
	}
	r, err := Open(t.Context(), filepath.Join(dir, "en", "index.m3u8"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := r.Variants(); v != nil {
		t.Error(v)
	}
	equal(t, "audio alone", readAll(t, r), of(tracks[2], 2), -tracks[2][0].PTS)
	if _, err := Open(t.Context(), filepath.Join(dir, Main), &ReadOptions{Choose: func(v []Variant) int { return 2 }}); err == nil {
		t.Error("no error for a version that does not exist")
	}
}

// TestReadLive reads while the writer writes.
func TestReadLive(t *testing.T) {
	m := &Memory{}
	server := httptest.NewServer(m)
	defer server.Close()
	w, err := NewWriter(m, &Options{SegmentLength: time.Second, Live: true, Window: 4}, Track{Name: "v", Stream: avc}, Track{Name: "a", Stream: aac})
	if err != nil {
		t.Fatal(err)
	}
	list := interleave(video(0, 9, 500, every(25)), audio(1, 9, 50))
	go func() {
		start := time.Now()
		for _, p := range list {
			// The first five seconds are over already.
			time.Sleep(time.Until(start.Add(p.DTS - 5*time.Second)))
			if err := w.Write(p); err != nil {
				t.Error(err)
			}
		}
		w.Close()
	}()
	for ready := false; !ready; time.Sleep(time.Millisecond) {
		m.mu.RLock()
		ready = m.files["v/3.m4s"] != nil && m.files["a/3.m4s"] != nil
		m.mu.RUnlock()
	}
	r, err := Open(t.Context(), server.URL+"/"+Main, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !r.Live() {
		t.Error("not live")
	}
	l := readAll(t, r)
	v, a := of(l, 0), of(l, 1)
	if len(v) < 3*25 || len(v)%25 != 0 || v[0].PTS != 0 || !v[0].Key {
		t.Fatalf("%d frames from %v", len(v), v[0].PTS)
	}
	want := video(0, 9, 500, every(25))
	equal(t, "live video", v, want[len(want)-len(v):], -want[len(want)-len(v)].PTS)
	if d := a[0].PTS; d.Abs() > 30*time.Millisecond {
		t.Errorf("audio starts at %v", d)
	}
	for i := 1; i < len(a); i++ {
		if !near(a[i].PTS, a[i-1].PTS+a[i-1].Duration) {
			t.Fatalf("gap in the audio at %v", a[i].PTS)
		}
	}
}

// files serves a map, with errors and without ranges if asked to.
type webFiles struct {
	files  map[string][]byte
	broken int  // requests that fail
	plain  bool // no ranges
}

func (f *webFiles) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if f.broken > 0 {
		f.broken--
		http.Error(w, "busy", http.StatusServiceUnavailable)
		return
	}
	data, ok := f.files[strings.TrimPrefix(r.URL.Path, "/")]
	if !ok {
		http.NotFound(w, r)
		return
	}
	if f.plain {
		w.Write(data)
		return
	}
	http.ServeContent(w, r, "", time.Time{}, bytes.NewReader(data))
}

// TestTransport reads transport streams that are cut anywhere, whole and as
// ranges of a file, encrypted, and with a discontinuity.
func TestTransport(t *testing.T) {
	data, err := os.ReadFile("../mpegts/testdata/h264.ts")
	if err != nil {
		t.Fatal(err)
	}
	ts, err := mpegts.NewReader(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	want := readAll(t, ts)
	const cut, second = 188 * 77, 188 * 150
	parts := [][]byte{data[:cut], data[cut:second], data[second:]}
	head := "#EXTM3U\n#EXT-X-TARGETDURATION:1\n"
	secret, iv := []byte("0123456789abcdef"), []byte("fedcba9876543210")
	seal := func(b, iv []byte) []byte {
		n := 16 - len(b)%16
		b = append(slices.Clone(b), bytes.Repeat([]byte{byte(n)}, n)...)
		c, _ := aes.NewCipher(secret)
		cipher.NewCBCEncrypter(c, iv).CryptBlocks(b, b)
		return b
	}
	counter := func(n uint64) []byte { return binary.BigEndian.AppendUint64(make([]byte, 8), n) }
	f := &webFiles{broken: 2, files: map[string][]byte{
		"0.ts": parts[0], "1.ts": parts[1], "2.ts": parts[2], "all.ts": data, "key": secret,
		"0.enc": seal(parts[0], counter(7)), "1.enc": seal(parts[1], counter(8)), "2.enc": seal(parts[2], iv),
		"plain.m3u8":  []byte(head + "#EXTINF:0.7,\n0.ts\n#EXTINF:0.7,\n1.ts\n#EXTINF:0.6,\n2.ts\n#EXT-X-ENDLIST\n"),
		"ranges.m3u8": []byte(head + fmt.Sprintf("#EXTINF:1,\n#EXT-X-BYTERANGE:%d@0\nall.ts\n#EXTINF:1,\n#EXT-X-BYTERANGE:%d\nall.ts\n#EXTINF:1,\n#EXT-X-BYTERANGE:%d\nall.ts\n#EXT-X-ENDLIST\n", len(parts[0]), len(parts[1]), len(parts[2]))),
		"secret.m3u8": []byte(head + "#EXT-X-MEDIA-SEQUENCE:7\n#EXT-X-KEY:METHOD=AES-128,URI=\"key\"\n#EXTINF:1,\n0.enc\n#EXTINF:1,\n1.enc\n#EXT-X-KEY:METHOD=AES-128,URI=\"key\",IV=0x66656463626139383736353433323130\n#EXTINF:1,\n2.enc\n#EXT-X-ENDLIST\n"),
		"twice.m3u8":  []byte(head + "#EXTINF:2,\nall.ts\n#EXT-X-DISCONTINUITY\n#EXTINF:2,\nall.ts\n#EXT-X-ENDLIST\n"),
		"gap.m3u8":    []byte(head + "#EXTINF:2,\nall.ts\n#EXT-X-GAP\n#EXTINF:2,\nnothing.ts\n#EXT-X-ENDLIST\n"),
		"lost.m3u8":   []byte(head + "#EXTINF:2,\nall.ts\n#EXTINF:2,\nnothing.ts\n#EXT-X-ENDLIST\n"),
	}}
	server := httptest.NewServer(f)
	defer server.Close()
	for _, plain := range []bool{false, true} {
		f.plain = plain
		for _, name := range []string{"plain", "ranges", "secret", "gap"} {
			r, err := Open(t.Context(), server.URL+"/"+name+".m3u8", nil)
			if err != nil {
				t.Fatal(name, err)
			}
			if s := r.Streams(); len(s) != 2 || s[0].Width != 96 || s[1].Codec != vid.AAC {
				t.Errorf("%+v", s)
			}
			l := readAll(t, r)
			for i := range 2 {
				equal(t, name, of(l, i), of(want, i), 0)
			}
		}
	}
	r, err := Open(t.Context(), server.URL+"/twice.m3u8", nil)
	if err != nil {
		t.Fatal(err)
	}
	l := of(readAll(t, r), 0)
	equal(t, "first time", l[:50], of(want, 0), 0)
	// The audio is longer than the video.
	shift := l[50].PTS - l[0].PTS
	if shift < 2*time.Second || shift > 2200*time.Millisecond {
		t.Errorf("the second time is %v later", shift)
	}
	equal(t, "second time", l[50:], of(want, 0), shift)

	r, err = Open(t.Context(), server.URL+"/lost.m3u8", nil)
	for err == nil {
		_, err = r.Next()
	}
	if err == io.EOF || !gone(err) {
		t.Errorf("a missing segment: %v", err)
	}
}

// TestRaw reads audio without a container.
func TestRaw(t *testing.T) {
	frame := func(n byte) []byte {
		return append([]byte{0xFF, 0xF1, 0x4C, 0x80, 2, 0xFF, 0xFC}, bytes.Repeat([]byte{n}, 16)...)
	}
	stamp := func(v uint64) []byte {
		body := binary.BigEndian.AppendUint64([]byte("PRIV\x00\x00\x00\x35\x00\x00com.apple.streaming.transportStreamTimestamp\x00"), v)
		return append([]byte{'I', 'D', '3', 4, 0, 0, 0, 0, 0, byte(len(body))}, body...)
	}
	f := &webFiles{files: map[string][]byte{
		// The times of the segments go past the end of the counter.
		"0.aac": slices.Concat(stamp(1<<33-1920), frame(1), frame(2)), "1.aac": slices.Concat(stamp(1920), frame(3)),
		"a.m3u8": []byte("#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:0.04,\n0.aac\n#EXTINF:0.02,\n1.aac\n#EXT-X-ENDLIST\n"),
	}}
	server := httptest.NewServer(f)
	defer server.Close()
	r, err := Open(t.Context(), server.URL+"/a.m3u8", nil)
	if err != nil {
		t.Fatal(err)
	}
	if s := r.Streams()[0]; s.Codec != vid.AAC || s.SampleRate != 48000 || s.Channels != 2 || !bytes.Equal(s.Config, aac.Config) {
		t.Errorf("%+v", s)
	}
	l := readAll(t, r)
	if len(l) != 3 || len(l[2].Data) != 16 {
		t.Fatalf("%d packets: %v", len(l), l)
	}
	if !near(l[1].PTS, 1024*time.Second/48000) || !near(l[2].PTS, 3840*time.Second/90000) {
		t.Errorf("times %v %v", l[1].PTS, l[2].PTS)
	}
}

func TestReadErrors(t *testing.T) {
	dir := t.TempDir()
	outside := filepath.Join(dir, "secret.ts")
	os.WriteFile(outside, []byte("secret"), 0o666)
	os.Mkdir(filepath.Join(dir, "in"), 0o777)
	const head = "#EXTM3U\n#EXT-X-TARGETDURATION:1\n"
	for i, text := range []string{
		"", "hello", "#EXTM3U\n", head + "#EXT-X-ENDLIST\n",
		head + "#EXTINF:1,\n../secret.ts\n#EXT-X-ENDLIST\n", head + "#EXTINF:1,\n" + outside + "\n#EXT-X-ENDLIST\n",
		head + "#EXTINF:1,\nfile://" + outside + "\n#EXT-X-ENDLIST\n", head + "#EXTINF:1,\nhttp://localhost/x\n#EXT-X-ENDLIST\n",
		head + "#EXT-X-KEY:METHOD=SAMPLE-AES,URI=\"x\"\n#EXTINF:1,\nx\n#EXT-X-ENDLIST\n",
		head + "#EXTINF:1,\n#EXT-X-BYTERANGE:0\nx\n#EXT-X-ENDLIST\n",
		"#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1\nlist.m3u8\n",
	} {
		name := filepath.Join(dir, "in", "list.m3u8")
		os.WriteFile(name, []byte(text), 0o666)
		if _, err := Open(t.Context(), name, nil); err == nil {
			t.Errorf("no error for playlist %d", i)
		} else if i == 4 && strings.Contains(err.Error(), "packets") {
			t.Error("a playlist can read files outside of its directory")
		}
	}
	server := httptest.NewServer(&webFiles{files: map[string][]byte{"a.m3u8": []byte(head + "#EXTINF:1,\nfile:///etc/passwd\n#EXT-X-ENDLIST\n"), "live.m3u8": []byte(head)}})
	defer server.Close()
	if _, err := Open(t.Context(), server.URL+"/a.m3u8", nil); err == nil || !strings.Contains(err.Error(), "address") {
		t.Error(err)
	}
	if _, err := Open(t.Context(), server.URL+"/none.m3u8", nil); !gone(err) {
		t.Error(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer cancel()
	if _, err := Open(ctx, server.URL+"/live.m3u8", nil); !errors.Is(err, context.DeadlineExceeded) {
		t.Error(err)
	}
}

func FuzzPlaylist(f *testing.F) {
	f.Add("#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1,CODECS=\"a,b\",AUDIO=\"x\"\nv\n#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"x\",URI=\"y\"\n")
	f.Add("#EXTM3U\n#EXT-X-TARGETDURATION:4\n#EXT-X-MEDIA-SEQUENCE:9\n#EXT-X-MAP:URI=\"i\",BYTERANGE=\"5\"\n#EXT-X-KEY:METHOD=AES-128,URI=\"k\",IV=0x00\n#EXTINF:3.5,x\n#EXT-X-BYTERANGE:5@6\na\n#EXT-X-DISCONTINUITY\nb\n#EXT-X-ENDLIST\n")
	f.Fuzz(func(t *testing.T, text string) {
		l, err := parse(text)
		if err != nil {
			return
		}
		for i, p := range l.parts {
			if p.number != l.first+int64(i) || p.size < 0 || p.from < 0 || p.length < 0 {
				t.Fatalf("%+v", p)
			}
		}
	})
}
