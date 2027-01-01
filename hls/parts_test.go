package hls

import (
	"bytes"
	"cmp"
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/notnil/vid"
	"github.com/notnil/vid/mp4"
)

// checkParts checks the rules for the parts in the playlist of a track, and that
// segments are made of their parts. It returns the number of parts.
func checkParts(t *testing.T, m *Memory, name string, limit time.Duration) (count int) {
	t.Helper()
	text := string(m.files[name+"/"+playlistFile])
	var all []byte
	var lengths []float64
	keys := []bool{}
	flush := func(file string) {
		for i, l := range lengths {
			if l > limit.Seconds()+1e-3 {
				t.Errorf("%s: part %d before %q lasts %v", name, i, file, l)
			}
			// All but the last one must have 85% of the length.
			if l < 0.85*limit.Seconds() && i < len(lengths)-1 {
				t.Errorf("%s: part %d before %q lasts only %v", name, i, file, l)
			}
		}
		if len(keys) > 0 && !keys[0] {
			t.Errorf("%s: the first part before %q is not independent", name, file)
		}
		if file != "" && len(all) > 0 && !bytes.Equal(all, m.files[name+"/"+file]) {
			t.Errorf("%s: %s is not made of its parts", name, file)
		}
		all, lengths, keys = nil, nil, []bool{}
	}
	re := regexp.MustCompile(`^#EXT-X-PART:DURATION=([0-9.]+),URI="([^"]+)"(,INDEPENDENT=YES)?$`)
	for line := range strings.Lines(text) {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "#EXT-X-PART:") {
			f := re.FindStringSubmatch(line)
			if f == nil {
				t.Fatalf("bad line %s", line)
			}
			data := m.files[name+"/"+f[2]]
			if data == nil {
				t.Fatalf("%s: part %s is missing", name, f[2])
			}
			l, _ := strconv.ParseFloat(f[1], 64)
			all, lengths, keys = append(all, data...), append(lengths, l), append(keys, f[3] != "")
			count++
		} else if line != "" && line[0] != '#' {
			flush(line)
		}
	}
	flush("")
	if h := regexp.MustCompile(`PRELOAD-HINT:TYPE=PART,URI="([^"]+)"`).FindStringSubmatch(text); h != nil && m.files[name+"/"+h[1]] != nil {
		t.Errorf("%s: the hint %s is there already", name, h[1])
	}
	return count
}

func lowLatency(t *testing.T, m *Memory, o Options, tracks ...Track) *Writer {
	t.Helper()
	o.Live = true
	o.SegmentLength = cmp.Or(o.SegmentLength, 2*time.Second)
	o.PartLength = cmp.Or(o.PartLength, 200*time.Millisecond)
	w, err := NewWriter(m, &o, tracks...)
	if err != nil {
		t.Fatal(err)
	}
	return w
}

func TestParts(t *testing.T) {
	v, a := video(0, 30, 1000, every(50)), audio(1, 30, 100)
	small := video(2, 30, 300, every(50))
	all := interleave(v, a, small)
	// In the other order, the first track to come is up to a second ahead.
	uneven := slices.Clone(all)
	slices.SortStableFunc(uneven, func(p, q vid.Packet) int {
		ahead := func(p vid.Packet) time.Duration { return p.DTS - time.Duration(p.Stream)*500*time.Millisecond }
		return cmp.Compare(ahead(p), ahead(q))
	})
	for i, list := range [][]vid.Packet{all, uneven} {
		for _, window := range []int{0, 6} {
			m := &Memory{}
			w := lowLatency(t, m, Options{Window: window, DASH: true}, Track{Name: "v", Stream: avc}, Track{Name: "a", Stream: aac}, Track{Name: "s", Stream: avc})
			hints, met, most := map[string]bool{}, 0, 0
			for n, p := range list {
				write(t, w, []vid.Packet{p})
				for _, tr := range w.tracks {
					if e := m.edges[tr.Name]; e != nil && e.hint != "" {
						hints[e.hint] = true
					}
				}
				if n%7 == 0 && m.edges["v"] != nil {
					checkParts(t, m, "v", 200*time.Millisecond)
				}
				if n%7 == 0 && m.edges["a"] != nil {
					checkParts(t, m, "a", 200*time.Millisecond)
				}
				most = max(most, len(m.files))
			}
			if err := w.Close(); err != nil {
				t.Fatal(err)
			}
			for h := range hints {
				if window > 0 {
					break // old files are gone
				}
				segment := 0
				fmt.Sscanf(h[2:], "%d", &segment)
				if m.files[h] != nil || segment < 10 {
					met++
				}
			}
			if window == 0 && met < len(hints)-3 {
				t.Errorf("order %d: only %d of %d hints were right", i, met, len(hints))
			}
			if window > 0 && most > 3*(2*window+7*12) {
				t.Errorf("%d files at once", most)
			}
			for j, tr := range []string{"v", "a", "s"} {
				p := play(t, m, tr)
				if window == 0 {
					same(t, tr, p, [][]vid.Packet{v, a, small}[j])
				}
				if n := checkParts(t, m, tr, 200*time.Millisecond); n < 25 || n > 44 {
					t.Errorf("%s: %d parts in the last playlist", tr, n)
				}
				if s := string(m.files[tr+"/"+playlistFile]); strings.Contains(s, "PRELOAD") || !strings.Contains(s, "ENDLIST") {
					t.Errorf("%s: bad end", tr)
				}
			}
			dash(t, m)
		}
	}
}

// TestPartsAreEarly checks that a part is there with its last packet, not after
// the next one.
func TestPartsAreEarly(t *testing.T) {
	m := &Memory{}
	w := lowLatency(t, m, Options{}, Track{Name: "v", Stream: avc})
	for i := range 101 {
		at := time.Duration(i) * 40 * time.Millisecond
		write(t, w, []vid.Packet{{Data: []byte{1, 2}, PTS: at, DTS: at, Duration: 40 * time.Millisecond, Key: i%50 == 0}})
		file := fmt.Sprintf("v/%d.%d.m4s", i/50, i%50/5)
		if got := m.files[file] != nil; got != (i%5 == 4) {
			t.Fatalf("after frame %d: %s exists: %t", i, file, got)
		}
	}
	// A hint for the next segment, as the others were as long.
	if h := m.edges["v"].hint; h != "v/2.0.m4s" {
		t.Errorf("hint %s", h)
	}
}

func TestPartsWithoutDurations(t *testing.T) {
	m := &Memory{}
	w := lowLatency(t, m, Options{}, Track{Name: "v", Stream: avc})
	list := video(0, 10, 100, every(50))
	for i := range list {
		list[i].Duration = 0
	}
	write(t, w, list)
	if n := checkParts(t, m, "v", 200*time.Millisecond); n < 25 {
		t.Errorf("%d parts", n)
	}
	// A camera that skips frames.
	for i := range 20 {
		at := 10*time.Second + time.Duration(i)*330*time.Millisecond
		write(t, w, []vid.Packet{{Data: []byte{1}, PTS: at, DTS: at, Key: i%5 == 0}})
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	play(t, m, "v")
}

func TestBlocking(t *testing.T) {
	m := &Memory{}
	w := lowLatency(t, m, Options{SegmentLength: time.Second}, Track{Name: "v", Stream: avc})
	list := video(0, 30, 100, every(25))
	next := 0
	// until writes up to the first part of a segment.
	until := func(segment, parts int) {
		t.Helper()
		for e := m.edges["v"]; e == nil || e.open < segment || e.open == segment && e.parts < parts; e = m.edges["v"] {
			write(t, w, list[next:next+1])
			next++
		}
	}
	get := func(ctx context.Context, url string) *httptest.ResponseRecorder {
		r := httptest.NewRecorder()
		m.ServeHTTP(r, httptest.NewRequestWithContext(ctx, "GET", url, nil))
		return r
	}
	until(10, 2)
	now := context.Background()
	for _, c := range []struct {
		url    string
		status int
	}{
		{"/v/index.m3u8", 200},
		{"/v/index.m3u8?_HLS_msn=3", 200},
		{"/v/index.m3u8?_HLS_msn=9", 200},
		{"/v/index.m3u8?_HLS_msn=9&_HLS_part=5", 200}, // the first of the next segment
		{"/v/index.m3u8?_HLS_msn=10&_HLS_part=1", 200},
		{"/v/index.m3u8?_HLS_part=1", 400},
		{"/v/index.m3u8?_HLS_msn=x", 400},
		{"/v/index.m3u8?_HLS_msn=-1", 400},
		{"/v/index.m3u8?_HLS_msn=13", 400},
		{"/v/index.m3u8?_HLS_msn=10&_HLS_part=40", 400},
		{"/v/10.1.m4s", 200},
		{"/v/10.3.m4s", 404},
		{"/v/10.m4s", 404},
		{"/v/init.mp4", 200},
		{"/main.m3u8", 200},
		{"/nothing", 404},
	} {
		if r := get(now, c.url); r.Code != c.status {
			t.Errorf("%s: status %d, want %d", c.url, r.Code, c.status)
		}
	}
	if r := get(now, "/v/index.m3u8?_HLS_msn=9"); r.Header().Get("Cache-Control") != "max-age=6" {
		t.Error(r.Header())
	}

	// Requests that wait.
	type answer struct {
		url  string
		code int
		body string
	}
	answers := make(chan answer)
	urls := []string{"/v/10.2.m4s", "/v/index.m3u8?_HLS_msn=10&_HLS_part=2", "/v/index.m3u8?_HLS_msn=10", "/v/index.m3u8?_HLS_msn=11&_HLS_part=0"}
	for _, u := range urls {
		go func() {
			r := get(now, u)
			answers <- answer{u, r.Code, r.Body.String()}
		}()
	}
	select {
	case a := <-answers:
		t.Fatalf("%s did not wait", a.url)
	case <-time.After(50 * time.Millisecond):
	}
	expect := func(want ...string) {
		t.Helper()
		var got []string
		for range want {
			select {
			case a := <-answers:
				if a.code != 200 || strings.Contains(a.url, "msn=10&") && !strings.Contains(a.body, `"10.2.m4s"`) {
					t.Errorf("%s: %d\n%s", a.url, a.code, a.body)
				}
				got = append(got, a.url)
			case <-time.After(3 * time.Second):
				t.Fatalf("no answer for one of %v", want)
			}
		}
		slices.Sort(got)
		if !slices.Equal(got, want) {
			t.Errorf("answers for %v, want %v", got, want)
		}
	}
	until(10, 3)
	expect(urls[0], urls[1])
	until(11, 0)
	expect(urls[2])
	until(11, 1)
	expect(urls[3])

	// The player goes away.
	ctx, cancel := context.WithTimeout(now, 20*time.Millisecond)
	defer cancel()
	if r := get(ctx, "/v/index.m3u8?_HLS_msn=11"); r.Code != 503 {
		t.Errorf("status %d", r.Code)
	}

	// A playlist without old segments: 11 seconds, of which 6 stay.
	r := get(now, "/v/index.m3u8?_HLS_msn=11&_HLS_part=0&_HLS_skip=YES").Body.String()
	if !strings.Contains(r, "#EXT-X-SKIP:SKIPPED-SEGMENTS=5\n") || strings.Contains(r, "\n4.m4s\n") || !strings.Contains(r, "\n5.m4s\n") ||
		!strings.Contains(r, "#EXT-X-VERSION:9\n") {
		t.Error(r)
	}

	// At the end, nothing waits any more.
	go func() {
		r := get(now, "/v/index.m3u8?_HLS_msn=12")
		answers <- answer{"end", r.Code, r.Body.String()}
	}()
	hint := "/" + m.edges["v"].hint
	gone := make(chan int)
	go func() { gone <- get(now, hint).Code }()
	time.Sleep(20 * time.Millisecond)
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	expect("end")
	if c := <-gone; c != 404 {
		t.Errorf("status %d for a part that never came", c)
	}
	if r := get(now, "/v/index.m3u8?_HLS_msn=99&_HLS_skip=YES"); r.Code != 200 || strings.Contains(r.Body.String(), "SKIP:") {
		t.Errorf("%d after the end:\n%s", r.Code, r.Body)
	}
}

func TestPartErrors(t *testing.T) {
	v := Track{Name: "v", Stream: avc}
	for name, c := range map[string]struct {
		files Storage
		o     Options
	}{
		"not live":    {&Memory{}, Options{PartLength: time.Second}},
		"negative":    {&Memory{}, Options{Live: true, PartLength: -1}},
		"too short":   {&Memory{}, Options{Live: true, PartLength: time.Millisecond}},
		"too long":    {&Memory{}, Options{Live: true, PartLength: 7 * time.Second}},
		"a directory": {Dir(t.TempDir()), Options{Live: true, PartLength: time.Second}},
	} {
		if _, err := NewWriter(c.files, &c.o, v); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

// TestReadParts reads a low-latency stream as a normal one, while it grows.
func TestReadParts(t *testing.T) {
	m := &Memory{}
	w := lowLatency(t, m, Options{}, Track{Name: "v", Stream: avc}, Track{Name: "a", Stream: aac})
	v, a := video(0, 12, 100, every(50)), audio(1, 12, 100)
	list := interleave(v, a)
	half := len(list) / 2
	write(t, w, list[:half])
	s := httptest.NewServer(http.Handler(m))
	defer s.Close()
	r, err := Open(t.Context(), s.URL+"/main.m3u8", nil)
	if err != nil {
		t.Fatal(err)
	}
	write(t, w, list[half:])
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	got := readAll(t, r)
	if n := len(of(got, 0)); n != len(v) {
		t.Errorf("%d of %d frames", n, len(v))
	}
}

// TestChunk reads the parts of a segment one by one.
func TestChunk(t *testing.T) {
	s, err := mp4.NewSegmenter(avc)
	if err != nil {
		t.Fatal(err)
	}
	list := video(0, 1, 50, every(25))
	for i := range list {
		list[i].DTS += time.Second
		list[i].PTS += time.Second
	}
	first, err := s.Segment(list[:10])
	if err != nil {
		t.Fatal(err)
	}
	rest, err := s.Chunk(list[10:])
	if err != nil {
		t.Fatal(err)
	}
	r, err := mp4.NewReader(bytes.NewReader(slices.Concat(s.Header(), first, rest)))
	if err != nil {
		t.Fatal(err)
	}
	if got := readAll(t, r); len(got) != 25 || !near(got[24].PTS, list[24].PTS) || !bytes.Equal(got[24].Data, list[24].Data) {
		t.Errorf("%d packets", len(got))
	}
}

// counter counts how often each file is written.
type counter struct {
	Memory
	puts map[string]int
}

func (c *counter) Put(name string, data []byte) error {
	c.puts[name]++
	return c.Memory.Put(name, data)
}

// TestEndAtOnce checks that Close writes each playlist once.
func TestEndAtOnce(t *testing.T) {
	c := &counter{puts: map[string]int{}}
	w, err := NewWriter(c, &Options{Live: true, SegmentLength: 2 * time.Second}, Track{Name: "v", Stream: avc}, Track{Name: "a", Stream: aac})
	if err != nil {
		t.Fatal(err)
	}
	write(t, w, interleave(video(0, 10, 100, every(50)), audio(1, 15, 100)))
	before := c.puts["a/index.m3u8"]
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if n := c.puts["a/index.m3u8"] - before; n != 1 {
		t.Errorf("%d playlists at the end", n)
	}
	if p := play(t, &c.Memory, "a"); !p.ended || len(p.packets) != 8 {
		t.Errorf("%d segments", len(p.packets))
	}
}
