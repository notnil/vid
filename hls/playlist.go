package hls

import (
	"bytes"
	"fmt"
	"math"
	"strings"
	"time"
)

// seconds rounds as players do to compare a segment with the target duration.
func seconds(d time.Duration) int { return int((d + time.Second/2) / time.Second) }

// publish writes the playlist of a track.
func (x *Writer) publish(t *track, ended bool) error {
	name := t.Name + "/" + playlistFile
	if x.o.PartLength > 0 {
		return x.publishParts(t, name, ended)
	}
	return x.files.Put(name, x.playlist(t, 0, ended))
}

// playlist returns the playlist of a track, without the first segments if the
// player knows them.
func (x *Writer) playlist(t *track, skip int, ended bool) []byte {
	var b bytes.Buffer
	version := 7
	if skip > 0 {
		version = 9
	}
	fmt.Fprintf(&b, "#EXTM3U\n#EXT-X-VERSION:%d\n", version)
	fmt.Fprintf(&b, "#EXT-X-TARGETDURATION:%d\n", x.target)
	fmt.Fprintf(&b, "#EXT-X-MEDIA-SEQUENCE:%d\n", t.first)
	if !x.o.Live {
		b.WriteString("#EXT-X-PLAYLIST-TYPE:VOD\n")
	} else if x.o.Window == 0 {
		b.WriteString("#EXT-X-PLAYLIST-TYPE:EVENT\n")
	}
	b.WriteString("#EXT-X-INDEPENDENT-SEGMENTS\n")
	low := x.o.PartLength > 0
	if low {
		x.control(&b, t)
	}
	if skip > 0 {
		fmt.Fprintf(&b, "#EXT-X-SKIP:SKIPPED-SEGMENTS=%d\n", skip)
	} else {
		fmt.Fprintf(&b, "#EXT-X-MAP:URI=%q\n", headerFile)
	}
	for _, s := range t.segments[skip:] {
		if x.timed {
			fmt.Fprintf(&b, "#EXT-X-PROGRAM-DATE-TIME:%s\n", x.date(s.start))
		}
		if low {
			x.listParts(&b, t, s.number)
		}
		fmt.Fprintf(&b, "#EXTINF:%.6f,\n%d.m4s\n", s.length.Seconds(), s.number)
	}
	if ended {
		b.WriteString("#EXT-X-ENDLIST\n")
	} else if low {
		x.listEdge(&b, t)
	}
	return b.Bytes()
}

// measure updates the peak bitrate: the highest one of any segments in a row
// that last about as long as the target duration.
func (t *track) measure(target int) {
	low, high := float64(target)/2, float64(target)*1.5+0.5
	for i := range t.segments {
		length, size := 0.0, 0
		for _, s := range t.segments[i:] {
			length += s.length.Seconds()
			size += s.size
			if length > high {
				break
			}
			if length >= low {
				t.peak = max(t.peak, float64(size)*8/length)
			}
		}
	}
}

// average returns the bitrate of all segments.
func (t *track) average() float64 {
	if t.total <= 0 {
		return 0
	}
	return float64(t.bytes) * 8 / t.total.Seconds()
}

// writeMain writes the main playlist if it has changed.
func (x *Writer) writeMain(ended bool) error {
	b := x.mainPlaylist(ended)
	if bytes.Equal(b, x.main) {
		return nil
	}
	x.main = b
	return x.files.Put(Main, b)
}

func (x *Writer) mainPlaylist(ended bool) []byte {
	var video, audio []*track
	var groups []string // of audio
	members := map[string][]*track{}
	for _, t := range x.tracks {
		if !t.started {
			continue
		}
		t.measure(x.target)
		if t.Stream.Video() {
			video = append(video, t)
			continue
		}
		audio = append(audio, t)
		if members[t.Group] == nil {
			groups = append(groups, t.Group)
		}
		members[t.Group] = append(members[t.Group], t)
	}

	var b bytes.Buffer
	b.WriteString("#EXTM3U\n#EXT-X-VERSION:7\n#EXT-X-INDEPENDENT-SEGMENTS\n")
	// Without video, tracks that have nothing to choose from need no group.
	if len(video) > 0 || len(audio) > len(groups) {
		for _, g := range groups {
			languages := map[string]bool{}
			for i, t := range members[g] {
				fmt.Fprintf(&b, `#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="%s",NAME="%s"`, g, t.Label)
				if t.Language != "" {
					fmt.Fprintf(&b, `,LANGUAGE="%s"`, t.Language)
				}
				if i == 0 {
					b.WriteString(",DEFAULT=YES")
				}
				// Players choose by language, so only one track of each.
				if !languages[t.Language] {
					languages[t.Language] = true
					b.WriteString(",AUTOSELECT=YES")
				}
				if n := t.Stream.Channels; n > 0 {
					fmt.Fprintf(&b, `,CHANNELS="%d"`, n)
				}
				fmt.Fprintf(&b, ",URI=\"%s/%s\"\n", t.Name, playlistFile)
			}
		}
	}

	// variant writes a combination of a video track and an audio group. Both
	// are optional.
	variant := func(v *track, group string) {
		var codecs []string
		add := func(t *track) {
			for _, c := range codecs {
				if c == t.codec {
					return
				}
			}
			codecs = append(codecs, t.codec)
		}
		peak, average := 0.0, 0.0
		if v != nil {
			add(v)
			peak, average = v.bandwidth(), v.average()
		}
		most, mostAverage := 0.0, 0.0
		for _, t := range members[group] {
			add(t)
			most, mostAverage = max(most, t.bandwidth()), max(mostAverage, t.average())
		}
		fmt.Fprintf(&b, "#EXT-X-STREAM-INF:BANDWIDTH=%d", int64(math.Ceil(peak+most)))
		// While the video is live, this would change all the time.
		if ended {
			fmt.Fprintf(&b, ",AVERAGE-BANDWIDTH=%d", int64(math.Ceil(average+mostAverage)))
		}
		fmt.Fprintf(&b, `,CODECS="%s"`, strings.Join(codecs, ","))
		if v != nil {
			w, h := v.Stream.Width, v.Stream.Height
			if v.Stream.Rotation%180 != 0 {
				w, h = h, w
			}
			fmt.Fprintf(&b, ",RESOLUTION=%dx%d", w, h)
			if v.total > 0 && (v.rate == 0 || !x.o.Live) {
				v.rate = float64(v.frames) / v.total.Seconds()
			}
			if v.rate > 0 {
				fmt.Fprintf(&b, ",FRAME-RATE=%.3f", v.rate)
			}
			if v.VideoRange != "" {
				fmt.Fprintf(&b, ",VIDEO-RANGE=%s", v.VideoRange)
			}
		}
		uri := v
		if v == nil {
			uri = members[group][0]
		}
		if group != "" && (v != nil || len(audio) > len(groups)) {
			fmt.Fprintf(&b, `,AUDIO="%s"`, group)
		}
		fmt.Fprintf(&b, "\n%s/%s\n", uri.Name, playlistFile)
	}
	if len(video) == 0 {
		video = []*track{nil}
	}
	if len(groups) == 0 {
		groups = []string{""}
	}
	for _, g := range groups {
		for _, v := range video {
			variant(v, g)
		}
	}
	return b.Bytes()
}

// bandwidth returns the highest bitrate to announce.
func (t *track) bandwidth() float64 {
	peak := t.peak
	if peak == 0 {
		peak = t.average() // shorter than half of a segment
	}
	return max(peak, float64(t.Bandwidth))
}

// date returns the time of day at a PTS.
func (x *Writer) date(at time.Duration) string {
	return x.o.Start.Add(at).Format("2006-01-02T15:04:05.000Z07:00")
}
