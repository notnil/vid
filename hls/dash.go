package hls

import (
	"bytes"
	"encoding/xml"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"
)

// Manifest is the name of the file for players of MPEG-DASH, if Options.DASH is
// set.
const Manifest = "main.mpd"

func escape(s string) string {
	var b strings.Builder
	xml.EscapeText(&b, []byte(s))
	return b.String()
}

// iso returns a length of time as XML has it.
func iso(d time.Duration) string { return fmt.Sprintf("PT%.3fS", max(d, 0).Seconds()) }

// scale is that of the times in the segments, which package mp4 chooses.
func (t *track) scale() int64 {
	if t.Stream.Video() {
		return 90000
	}
	return int64(t.Stream.SampleRate)
}

// units rounds a time to units of 1/scale seconds, as package mp4 does.
func units(d time.Duration, scale int64) int64 {
	s, rest := int64(d/time.Second), int64(d%time.Second)
	return s*scale + int64(math.Round(float64(rest)*float64(scale)/float64(time.Second)))
}

// timeline returns the times of the segments in the playlist of a track.
func (t *track) timeline() string {
	var b strings.Builder
	scale := t.scale()
	next := int64(-1)
	for i := 0; i < len(t.segments); {
		s := t.segments[i]
		start, end := units(s.start+shift, scale), units(s.start+s.length+shift, scale)
		n := 1
		for at := end; i+n < len(t.segments); n++ {
			s := t.segments[i+n]
			if units(s.start+shift, scale) != at || units(s.start+s.length+shift, scale)-at != end-start {
				break
			}
			at += end - start
		}
		b.WriteString("<S")
		if start != next {
			fmt.Fprintf(&b, ` t="%d"`, start)
		}
		fmt.Fprintf(&b, ` d="%d"`, end-start)
		if n > 1 {
			fmt.Fprintf(&b, ` r="%d"`, n-1)
		}
		b.WriteString("/>")
		next = start + int64(n)*(end-start)
		i += n
	}
	return b.String()
}

// frameRate returns a number of frames per second as a fraction.
func frameRate(r float64) string {
	if n := math.Round(r); math.Abs(r-n) < 0.002 {
		return fmt.Sprintf("%.0f", n)
	}
	if n := math.Round(r * 1.001); math.Abs(r*1.001-n) < 0.002 {
		return fmt.Sprintf("%.0f/1001", n*1000)
	}
	return fmt.Sprintf("%.0f/1000", r*1000)
}

// writeManifest writes the file for DASH. The segments are the same as for HLS.
func (x *Writer) writeManifest(ended bool) error {
	origin := x.lead.origin
	if !x.lead.started { // only sound was written
		for _, t := range x.tracks {
			if t.started {
				origin = t.origin
				break
			}
		}
	}
	var end, window time.Duration
	for _, t := range x.tracks {
		if n := len(t.segments); n > 0 {
			last := t.segments[n-1]
			end = max(end, last.start+last.length-origin)
			window = max(window, last.start+last.length-t.segments[0].start)
		}
	}
	target := time.Duration(x.target) * time.Second

	var b bytes.Buffer
	b.WriteString(xml.Header)
	b.WriteString(`<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" profiles="urn:mpeg:dash:profile:isoff-live:2011"`)
	// This also tells players of live video that it is over.
	if !x.o.Live || ended {
		b.WriteString(` type="static"`)
	} else {
		date := func(t time.Time) string { return t.UTC().Format("2006-01-02T15:04:05.000Z") }
		fmt.Fprintf(&b, ` type="dynamic" availabilityStartTime="%s" publishTime="%s" suggestedPresentationDelay="%s" minimumUpdatePeriod="%s"`,
			date(x.o.Start.Add(origin)), date(time.Now()), iso(3*target), iso(x.o.SegmentLength))
		if x.o.Window == 0 {
			// Without a value, all segments stay available, but then Shaka Player
			// stops after a few of them.
			window = 30 * 24 * time.Hour
		}
		fmt.Fprintf(&b, ` timeShiftBufferDepth="%s"`, iso(window))
	}
	if ended {
		fmt.Fprintf(&b, ` mediaPresentationDuration="%s"`, iso(end))
	}
	fmt.Fprintf(&b, " minBufferTime=\"%s\">\n<Period id=\"0\" start=\"PT0S\">\n", iso(target))

	// Players change between the tracks of a set: those with the same codec,
	// and for audio also the same language and label.
	var sets [][]*track
	where := map[string]int{}
	for _, t := range x.tracks {
		if len(t.segments) == 0 {
			continue
		}
		kind := string(t.Stream.Codec)
		if t.Stream.Video() {
			kind += "\n" + t.VideoRange
		} else {
			kind += "\n" + t.Language
			if t.Label != t.Name {
				kind += "\n" + t.Label
			}
			kind += fmt.Sprintf("\n%d", t.Stream.Channels)
		}
		i, ok := where[kind]
		if !ok {
			i = len(sets)
			where[kind], sets = i, append(sets, nil)
		}
		sets[i] = append(sets[i], t)
	}
	first := true // of the sets with audio
	for i, set := range sets {
		t := set[0]
		aligned := !slices.ContainsFunc(set, func(o *track) bool {
			n := min(len(o.segments), len(t.segments))
			for k := range n {
				if o.segments[k].start != t.segments[k].start {
					return true
				}
			}
			return false
		})
		kind := "audio"
		if t.Stream.Video() {
			kind = "video"
		}
		fmt.Fprintf(&b, `<AdaptationSet id="%d" contentType="%s" mimeType="%s/mp4" segmentAlignment="%t" startWithSAP="1"`, i, kind, kind, aligned)
		if t.Language != "" {
			fmt.Fprintf(&b, ` lang="%s"`, escape(t.Language))
		}
		b.WriteString(">\n")
		if t.Stream.Video() {
			// The colors of BT.2020, and the curve of the brightness.
			if v := map[string]int{"PQ": 16, "HLG": 18}[t.VideoRange]; v != 0 {
				for _, p := range []struct {
					name  string
					value int
				}{{"ColourPrimaries", 9}, {"TransferCharacteristics", v}, {"MatrixCoefficients", 9}} {
					fmt.Fprintf(&b, "<SupplementalProperty schemeIdUri=\"urn:mpeg:mpegB:cicp:%s\" value=\"%d\"/>\n", p.name, p.value)
				}
			}
		} else {
			role := "alternate"
			if first {
				first, role = false, "main"
			}
			fmt.Fprintf(&b, "<Role schemeIdUri=\"urn:mpeg:dash:role:2011\" value=\"%s\"/>\n", role)
			if t.Label != t.Name {
				fmt.Fprintf(&b, "<Label>%s</Label>\n", escape(t.Label))
			}
		}
		for _, t := range set {
			fmt.Fprintf(&b, `<Representation id="%s" bandwidth="%d" codecs="%s"`, t.Name, int64(math.Ceil(max(t.bandwidth(), 1))), t.codec)
			if t.Stream.Video() {
				fmt.Fprintf(&b, ` width="%d" height="%d"`, t.Stream.Width, t.Stream.Height)
				if t.rate > 0 {
					fmt.Fprintf(&b, ` frameRate="%s"`, frameRate(t.rate))
				}
				b.WriteString(">\n")
			} else {
				fmt.Fprintf(&b, " audioSamplingRate=\"%d\">\n<AudioChannelConfiguration schemeIdUri=\"urn:mpeg:dash:23003:3:audio_channel_configuration:2011\" value=\"%d\"/>\n",
					t.Stream.SampleRate, t.Stream.Channels)
			}
			fmt.Fprintf(&b, `<SegmentTemplate timescale="%d" presentationTimeOffset="%d" startNumber="%d" initialization="$RepresentationID$/%s" media="$RepresentationID$/$Number$.m4s">`,
				t.scale(), units(origin+shift, t.scale()), t.first, headerFile)
			fmt.Fprintf(&b, "\n<SegmentTimeline>%s</SegmentTimeline>\n</SegmentTemplate>\n</Representation>\n", t.timeline())
		}
		b.WriteString("</AdaptationSet>\n")
	}
	b.WriteString("</Period>\n</MPD>\n")
	return x.files.Put(Manifest, b.Bytes())
}
