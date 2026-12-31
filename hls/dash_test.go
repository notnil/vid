package hls

import (
	"bytes"
	"encoding/xml"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/notnil/vid"
	"github.com/notnil/vid/mp4"
)

type manifest struct {
	Type     string `xml:"type,attr"`
	Start    string `xml:"availabilityStartTime,attr"`
	Update   string `xml:"minimumUpdatePeriod,attr"`
	Depth    string `xml:"timeShiftBufferDepth,attr"`
	Duration string `xml:"mediaPresentationDuration,attr"`
	Sets     []struct {
		Kind    string `xml:"contentType,attr"`
		Lang    string `xml:"lang,attr"`
		Aligned bool   `xml:"segmentAlignment,attr"`
		Label   string
		Role    struct {
			Value string `xml:"value,attr"`
		}
		Properties []struct {
			Value int `xml:"value,attr"`
		} `xml:"SupplementalProperty"`
		Tracks []struct {
			ID       string `xml:"id,attr"`
			Codecs   string `xml:"codecs,attr"`
			Rate     string `xml:"frameRate,attr"`
			Width    int    `xml:"width,attr"`
			Template struct {
				Scale  int64 `xml:"timescale,attr"`
				Offset int64 `xml:"presentationTimeOffset,attr"`
				First  int   `xml:"startNumber,attr"`
				Lines  []struct {
					T *int64 `xml:"t,attr"`
					D int64  `xml:"d,attr"`
					R int    `xml:"r,attr"`
				} `xml:"SegmentTimeline>S"`
			} `xml:"SegmentTemplate"`
		} `xml:"Representation"`
	} `xml:"Period>AdaptationSet"`
}

// dash reads the manifest, and checks that the segments are there and start when
// it says. It returns the number of segments of each track.
func dash(t *testing.T, m *Memory) (d manifest, counts map[string]int) {
	t.Helper()
	if err := xml.Unmarshal(m.files[Manifest], &d); err != nil {
		t.Fatal(err)
	}
	counts = map[string]int{}
	for _, set := range d.Sets {
		for _, r := range set.Tracks {
			at, number := int64(0), r.Template.First
			for _, s := range r.Template.Lines {
				if s.T != nil {
					at = *s.T
				}
				for range s.R + 1 {
					name := fmt.Sprintf("%s/%d.m4s", r.ID, number)
					f, err := mp4.NewReader(bytes.NewReader(slices.Concat(m.files[r.ID+"/init.mp4"], m.files[name])))
					if err != nil {
						t.Fatal(name, err)
					}
					p, err := f.Next()
					if err != nil {
						t.Fatal(name, err)
					}
					if got := units(p.PTS, r.Template.Scale); max(got-at, at-got) > 1 {
						t.Errorf("%s starts at %d, not %d", name, got, at)
					}
					at += s.D
					number++
				}
			}
			counts[r.ID] = number - r.Template.First
		}
	}
	return d, counts
}

func TestDASH(t *testing.T) {
	m := &Memory{}
	w, err := NewWriter(m, &Options{DASH: true},
		Track{Name: "720p", Stream: avc}, Track{Name: "360p", Stream: avc},
		Track{Name: "hdr", Stream: avc, VideoRange: "PQ"},
		Track{Name: "en", Stream: aac, Language: "en", Label: `<A & B>`}, Track{Name: "de", Stream: aac, Language: "de"})
	if err != nil {
		t.Fatal(err)
	}
	write(t, w, interleave(video(0, 20, 1000, every(50)), video(1, 20, 300, every(50)), video(2, 20, 300, every(50)),
		audio(3, 20, 100), audio(4, 20, 100)))
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	d, counts := dash(t, m)
	if d.Type != "static" || d.Duration != "PT20.000S" || d.Start != "" || d.Update != "" || d.Depth != "" {
		t.Errorf("%+v", d)
	}
	for _, name := range []string{"720p", "360p", "hdr", "en", "de"} {
		if counts[name] != 4 {
			t.Errorf("%s: %d segments", name, counts[name])
		}
	}
	if len(d.Sets) != 4 {
		t.Fatalf("%d sets", len(d.Sets))
	}
	sdr, pq, en, de := d.Sets[0], d.Sets[1], d.Sets[2], d.Sets[3]
	if len(sdr.Tracks) != 2 || !sdr.Aligned || sdr.Kind != "video" || len(sdr.Properties) != 0 {
		t.Errorf("%+v", sdr)
	}
	if r := sdr.Tracks[0]; r.Codecs != "avc1.640028" || r.Rate != "25" || r.Width != 1280 || r.Template.Scale != 90000 || r.Template.Offset != 900000 {
		t.Errorf("%+v", r)
	}
	if len(pq.Properties) != 3 || pq.Properties[1].Value != 16 {
		t.Errorf("%+v", pq)
	}
	if en.Kind != "audio" || en.Lang != "en" || en.Label != `<A & B>` || en.Role.Value != "main" || de.Lang != "de" || de.Role.Value != "alternate" {
		t.Errorf("%+v, %+v", en, de)
	}
	// Audio and video share one clock.
	if r := en.Tracks[0]; r.Template.Offset != 480000 || r.Template.Scale != 48000 {
		t.Errorf("%+v", r)
	}
}

func TestLiveDASH(t *testing.T) {
	for _, window := range []int{0, 5} {
		m := &Memory{}
		start := time.Date(2026, 12, 31, 23, 59, 50, 0, time.UTC)
		w, err := NewWriter(m, &Options{SegmentLength: 2 * time.Second, Live: true, Window: window, Start: start, DASH: true},
			Track{Name: "v", Stream: avc}, Track{Name: "a", Stream: aac})
		if err != nil {
			t.Fatal(err)
		}
		for i, p := range interleave(video(0, 30, 1000, every(50)), audio(1, 30, 100)) {
			write(t, w, []vid.Packet{p})
			if m.files[Manifest] == nil || i%40 != 0 {
				continue
			}
			d, counts := dash(t, m)
			if d.Type != "dynamic" || d.Start != "2026-12-31T23:59:50.000Z" || d.Update != "PT2.000S" || d.Duration != "" ||
				(window == 0) != (d.Depth == "PT2592000.000S") || window > 0 && counts["v"] > window {
				t.Fatalf("window %d: %d segments, %+v", window, counts["v"], d)
			}
		}
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
		d, counts := dash(t, m)
		want := 15
		if window > 0 {
			want = window
		}
		if d.Type != "static" || d.Duration != "PT30.000S" || counts["v"] != want {
			t.Errorf("window %d: %d segments, %+v", window, counts["v"], d)
		}
	}
}

func TestDASHOff(t *testing.T) {
	m := &Memory{}
	w, _ := NewWriter(m, nil, Track{Name: "v", Stream: avc})
	write(t, w, video(0, 4, 10, every(50)))
	if err := w.Close(); err != nil || m.files[Manifest] != nil {
		t.Error("there is a manifest", err)
	}
}

func TestFrameRate(t *testing.T) {
	for rate, want := range map[float64]string{25: "25", 24000.0 / 1001: "24000/1001", 60000.0 / 1001: "60000/1001", 12.5: "12500/1000"} {
		if got := frameRate(rate); got != want {
			t.Errorf("%v: %s, want %s", rate, got, want)
		}
	}
	if s := iso(-time.Second); !strings.HasPrefix(s, "PT0") {
		t.Error(s)
	}
}
