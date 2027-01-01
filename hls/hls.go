// Package hls writes and reads HTTP Live Streaming, which browsers, phones and
// televisions play from any web server. Streams are split into short files, the
// segments, and playlists list them.
//
// Open reads a presentation from the web or from a directory. The rest of this
// text is about writing.
//
// Each stream becomes a Track with a playlist of its own. Tracks with the same
// video in several sizes or bitrates let the player choose what its connection
// can take, and tracks with audio play together with any of them:
//
//	w, err := hls.NewWriter(hls.Dir("out"), nil,
//		hls.Track{Name: "720p", Stream: large.Stream()},
//		hls.Track{Name: "360p", Stream: small.Stream()},
//		hls.Track{Name: "english", Stream: audio, Language: "en"})
//
// Then write the packets of all encoders, with the index of the track in
// Packet.Stream, and give the player the address of the file main.m3u8.
//
// The segments are fragmented MP4 files, for version 7 of the protocol.
// Browsers without HLS of their own play it with a script such as hls.js. With
// Options.DASH, there is also a file for players of MPEG-DASH.
//
// # Key frames
//
// A segment starts with a key frame, so there must be one at least every
// Options.SegmentLength. Set the KeyInterval of an encoder to that many frames,
// or to a part of it.
//
// If there are several tracks with video, all need key frames at the same
// times, so that players can change between them. Encoders also make key frames
// at scene changes, not always at the same ones, so mark the frames for the
// segments with Frame.Key as well.
//
// # Low latency
//
// Live video is three segments late in most players. With Options.PartLength it
// is about a second late in players that know low-latency HLS, such as those of
// Apple, hls.js and Shaka Player. Use encoders with LowLatency set, give each packet its Duration,
// and serve the files from a Memory:
//
//	files := &hls.Memory{}
//	w, err := hls.NewWriter(files, &hls.Options{
//		Live: true, Window: 10,
//		SegmentLength: 2 * time.Second, PartLength: 200 * time.Millisecond,
//	}, tracks...)
//	http.Handle("/live/", http.StripPrefix("/live", files))
//
// Players have several requests open at any time, so HTTP/2 is best, and Apple
// asks for it. Package net/http has it for all servers with TLS.
package hls

import (
	"bytes"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/notnil/vid"
	"github.com/notnil/vid/mp4"
)

// Main is the name of the playlist that lists the tracks. It is the one for the
// player to open.
const Main = "main.m3u8"

// The files of a track, in a directory with its name.
const (
	playlistFile = "index.m3u8"
	headerFile   = "init.mp4"
)

// Options configure a Writer. The zero value is for video on demand.
type Options struct {
	// SegmentLength is how long segments are at least, apart from the last one.
	// A segment ends at the first key frame after it. The default is six
	// seconds, as Apple recommends. The delay of live video is at least three
	// segments in most players.
	SegmentLength time.Duration

	// Live makes the video play while it is written: the playlists are updated
	// after every segment. Otherwise they are written by Close.
	Live bool

	// Window is the number of segments that stay in the playlists of live
	// video. Older ones are deleted, once no player can need them. There are
	// always enough for three times the length of the longest segment. The
	// default of zero keeps all, so that viewers can go back to the start.
	Window int

	// PartLength turns on low latency for live video: players get segments in
	// parts of this length, and can be about three parts behind instead of
	// three segments. It should be a multiple of the length of a frame, and of
	// at least 200 milliseconds unless the network is fast. The storage must be
	// a Memory, as its server holds the requests for what does not exist yet.
	// Other players use the same files as before.
	PartLength time.Duration

	// Start is the time of day at PTS zero. If it is set, the playlists have the
	// time of day of each segment. For live video, the default is such that
	// the first packet is from when it was written.
	Start time.Time

	// DASH also writes the file main.mpd, for players of MPEG-DASH. It lists the
	// same segments.
	DASH bool
}

// Track is a stream of a presentation.
type Track struct {
	// Name is that of the directory for the files of the track. It can have
	// letters, digits, and the characters - _ and . in it. The default is video
	// or audio, and the index of the track.
	Name string

	Stream vid.Stream

	// Bandwidth is the highest number of bits per second to expect, for players
	// to choose a track. The default is what was measured. That is exact for
	// video on demand, but for live video it is known only for what has been
	// written when the player starts, so set it there. The larger of the two
	// is used.
	Bandwidth int

	// VideoRange is SDR, HLG or PQ for video. Players require it for the latter
	// two.
	VideoRange string

	// Language of audio is a tag such as en or pt-BR.
	Language string

	// Label is what the menu of a player shows for audio. The default is Name.
	Label string

	// Group is for audio in several qualities. A player chooses a group by its
	// quality, and a track in it by its language, so each group should have the
	// same languages. By default there is one group for each codec.
	Group string
}

// shift is added to all times in the segments, as they cannot be below zero.
// The first audio packets often are, since they hold what the encoder needs to
// get going, and so is the DTS of the first frames if there are B frames. Ten
// seconds is what Apple advises for its own writer.
//
// B frames could also have a DTS after their PTS, so that the first DTS of a
// segment is the time of its first picture. Do not do that: FFmpeg then shows the
// video late, and the sound no longer fits.
const shift = 10 * time.Second

// tolerance is how much earlier than asked for a segment may end. Some
// containers round times to milliseconds.
const tolerance = 2 * time.Millisecond

// Writer writes a presentation. It implements vid.Muxer.
//
// Write the packets of each track in the order of DTS. The tracks should
// progress together, as packets wait in memory until the segment is complete in
// the first track with video. All methods can be called from several goroutines,
// such as one for each encoder.
type Writer struct {
	mu      sync.Mutex
	files   Storage
	memory  *Memory // the files, if there are parts
	o       Options
	tracks  []*track
	lead    *track
	cuts    []time.Duration // where the lead has started segments, from firstCut
	target  int             // seconds
	main    []byte          // the main playlist, as it was written
	started bool
	ending  bool
	timed   bool // there is a time of day
	err     error
}

// track is a Track and its state.
type track struct {
	Track
	index   int
	codec   string
	seg     *mp4.Segmenter
	started bool
	last    time.Duration // DTS of the last packet
	origin  time.Duration // PTS of the first one

	queue []vid.Packet // of the current segment, and what comes after it
	seen  int          // packets of the queue that do not start a segment
	cut   int          // the next of Writer.cuts to use

	// Of the current segment, if there are parts:
	parts  int           // those that are written
	packed int           // packets of the queue in them
	body   []byte        // all of them
	length time.Duration // of all of them
	recent []parts       // the segments with parts, from the oldest to the current one

	segments []segment // in the playlist
	first    int       // number of the first one
	retired  []segment // no longer in the playlist
	total    time.Duration
	bytes    int64
	frames   int
	peak     float64
	rate     float64 // frames per second
}

type segment struct {
	number int
	start  time.Duration
	length time.Duration
	size   int
	expiry time.Duration // when to delete it, in terms of track.total
}

func broken(format string, args ...any) error {
	return &vid.FormatError{Format: "hls", Reason: fmt.Sprintf(format, args...)}
}

var errClosed = errors.New("hls: the writer is closed")

// NewWriter returns a writer for a presentation with the tracks. The first
// video track is the one that most players start with. The options can be nil.
func NewWriter(files Storage, o *Options, tracks ...Track) (*Writer, error) {
	x := &Writer{files: files}
	if o != nil {
		x.o = *o
	}
	if x.o.SegmentLength < 0 || x.o.Window < 0 || x.o.PartLength < 0 {
		return nil, broken("negative option")
	}
	if x.o.SegmentLength == 0 {
		x.o.SegmentLength = 6 * time.Second
	}
	if x.o.Window > 0 && !x.o.Live {
		return nil, broken("a window is for live video")
	}
	if x.o.PartLength > 0 {
		if !x.o.Live {
			return nil, broken("parts are for live video")
		}
		if x.o.PartLength < 10*time.Millisecond || x.o.PartLength > x.o.SegmentLength {
			return nil, broken("parts of %v do not fit segments of %v", x.o.PartLength, x.o.SegmentLength)
		}
		var ok bool
		if x.memory, ok = files.(*Memory); !ok {
			return nil, broken("parts need the storage Memory, not %T", files)
		}
	}
	x.timed = !x.o.Start.IsZero()
	x.target = max(seconds(x.o.SegmentLength), 1)
	if len(tracks) == 0 {
		return nil, broken("no tracks")
	}
	names, labels := map[string]bool{}, map[[2]string]bool{}
	for i, v := range tracks {
		t := &track{Track: v, index: i}
		if t.Name == "" {
			t.Name = fmt.Sprintf("audio%d", i)
			if t.Stream.Video() {
				t.Name = fmt.Sprintf("video%d", i)
			}
		}
		if !validName(t.Name) {
			return nil, broken("the name %q cannot be used for a directory", t.Name)
		}
		// Some file systems do not tell upper case from lower case.
		if low := strings.ToLower(t.Name); names[low] {
			return nil, broken("two tracks have the name %q", t.Name)
		} else {
			names[low] = true
		}
		if t.Label == "" {
			t.Label = t.Name
		}
		if t.Group == "" {
			t.Group = string(t.Stream.Codec)
		}
		for _, s := range []string{t.Label, t.Group, t.Language} {
			if strings.ContainsAny(s, "\"\r\n") {
				return nil, broken("%q cannot be written to a playlist", s)
			}
		}
		switch t.VideoRange {
		case "", "SDR", "HLG", "PQ":
		default:
			return nil, broken("unknown video range %q", t.VideoRange)
		}
		if !t.Stream.Video() {
			key := [2]string{t.Group, t.Label}
			if labels[key] {
				return nil, broken("two tracks of the group %q have the label %q", t.Group, t.Label)
			}
			labels[key] = true
		}
		var err error
		if t.seg, err = mp4.NewSegmenter(t.Stream); err != nil {
			return nil, err
		}
		if t.codec, err = mp4.CodecString(t.Stream); err != nil {
			return nil, err
		}
		x.tracks = append(x.tracks, t)
		if x.lead == nil || t.Stream.Video() && !x.lead.Stream.Video() {
			x.lead = t
		}
	}
	for _, t := range x.tracks {
		if err := files.Put(t.Name+"/"+headerFile, t.seg.Header()); err != nil {
			return nil, err
		}
	}
	return x, nil
}

func validName(s string) bool {
	for _, c := range s {
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || strings.ContainsRune("-_.", c)) {
			return false
		}
	}
	return strings.Trim(s, ".") != "" && s != Main
}

// Write adds a packet to the track with the index p.Stream. It copies the data.
func (x *Writer) Write(p vid.Packet) error {
	x.mu.Lock()
	defer x.mu.Unlock()
	if x.err != nil {
		return x.err
	}
	if p.Stream < 0 || p.Stream >= len(x.tracks) {
		return broken("there is no track %d", p.Stream)
	}
	t := x.tracks[p.Stream]
	switch {
	case p.PTS < p.DTS:
		return broken("a packet of %s has a PTS before its DTS", t.Name)
	case p.DTS < -shift:
		return broken("a packet of %s is %v before the start", t.Name, -p.DTS)
	case p.Duration < 0:
		return broken("a packet of %s has a duration below zero", t.Name)
	case t.started && p.DTS < t.last:
		return broken("packets of %s are not in the order of DTS", t.Name)
	}
	if !t.Stream.Video() {
		p.Key = true
	}
	if !t.started && !p.Key {
		return broken("%s does not start with a key frame", t.Name)
	}
	if !x.started {
		x.started = true
		if x.o.Live && !x.timed {
			x.o.Start, x.timed = time.Now().Add(-p.PTS), true
		}
	}
	if !t.started {
		t.started, t.origin = true, p.PTS
	}
	t.last = p.DTS
	p.Stream = 0
	p.Data = bytes.Clone(p.Data)
	t.queue = append(t.queue, p)
	if t != x.lead {
		if x.err = x.follow(t); x.err == nil {
			x.err = x.split(t)
		}
		return x.err
	}
	if x.err = x.advance(t, p); x.err != nil || x.o.PartLength == 0 {
		return x.err
	}
	// The other tracks may have waited to know if a segment ends.
	for _, t := range x.tracks {
		if x.err = x.split(t); x.err != nil {
			break
		}
	}
	return x.err
}

// advance ends the segments of all tracks if the last packet of the lead starts
// a new one.
func (x *Writer) advance(t *track, p vid.Packet) error {
	n := len(t.queue) - 1
	if n == 0 || !p.Key || p.PTS-t.queue[0].PTS < x.o.SegmentLength-tolerance {
		return nil
	}
	x.cuts = append(x.cuts, p.PTS)
	if err := x.finish(t, n); err != nil {
		return err
	}
	for _, f := range x.tracks {
		if f != t {
			if err := x.follow(f); err != nil {
				return err
			}
		}
	}
	x.forget()
	return nil
}

// follow finishes the segments of a track that ends them where the lead does.
func (x *Writer) follow(t *track) error {
	for t.seen < len(t.queue) && t.cut < len(x.cuts) {
		p := &t.queue[t.seen]
		at := p.PTS + tolerance
		if !t.Stream.Video() {
			// The closest packet.
			at = p.PTS + p.Duration/2
		}
		if !p.Key || at < x.cuts[t.cut] {
			t.seen++
			continue
		}
		for t.cut < len(x.cuts) && x.cuts[t.cut] <= at {
			t.cut++
		}
		if t.seen == 0 {
			// The track starts here.
			t.seen++
			continue
		}
		if err := x.finish(t, t.seen); err != nil {
			return err
		}
	}
	return nil
}

// forget drops the cuts that all tracks have used.
func (x *Writer) forget() {
	n := len(x.cuts)
	for _, t := range x.tracks {
		if t != x.lead {
			n = min(n, t.cut)
		}
	}
	if n == 0 {
		return
	}
	x.cuts = append(x.cuts[:0], x.cuts[n:]...)
	for _, t := range x.tracks {
		if t != x.lead {
			t.cut -= n
		}
	}
}

// shifted adds shift to the times of packets, in place.
func shifted(list []vid.Packet) []vid.Packet {
	for i := range list {
		list[i].PTS += shift
		list[i].DTS += shift
	}
	return list
}

// finish writes a segment with the first n packets of the queue. The packet
// after them, if there is one, starts the next segment.
func (x *Writer) finish(t *track, n int) error {
	list := t.queue[:n]
	last := &list[n-1]
	start := list[0].PTS
	end := start
	if n < len(t.queue) {
		last.Duration = t.queue[n].DTS - last.DTS
		end = t.queue[n].PTS
	} else {
		if last.Duration == 0 && n > 1 {
			last.Duration = last.DTS - list[n-2].DTS
		}
		for _, p := range list {
			end = max(end, p.PTS+p.Duration)
		}
		end = max(end, last.PTS+last.Duration)
	}
	var data []byte
	if x.o.PartLength > 0 {
		if t.packed < n {
			if err := x.pack(t, n); err != nil {
				return err
			}
		}
		data = t.body
		x.endParts(t)
	} else {
		var err error
		if data, err = t.seg.Segment(shifted(list)); err != nil {
			return err
		}
	}
	s := segment{number: t.first + len(t.segments), start: start, length: max(end-start, 0), size: len(data)}
	if err := x.files.Put(t.file(s), data); err != nil {
		return err
	}
	t.queue = append(t.queue[:0], t.queue[n:]...)
	clear(t.queue[len(t.queue):cap(t.queue)])
	t.seen = min(1, len(t.queue)) // this one starts a segment
	t.segments = append(t.segments, s)
	t.total += s.length
	t.bytes += int64(s.size)
	t.frames += n
	x.target = max(x.target, seconds(s.length))
	if !x.o.Live {
		return nil
	}
	if err := x.trim(t); err != nil {
		return err
	}
	if x.ending {
		return nil // the playlists come later, all at once
	}
	if err := x.publish(t, false); err != nil {
		return err
	}
	for _, t := range x.tracks {
		if t.total == 0 {
			return nil // a player could not start yet
		}
	}
	return x.writeLists(false)
}

func (t *track) file(s segment) string { return fmt.Sprintf("%s/%d.m4s", t.Name, s.number) }

// trim takes segments out of the playlist, and deletes those that have been out
// of it for long enough.
func (x *Writer) trim(t *track) error {
	if x.o.Window == 0 {
		return nil
	}
	t.measure(x.target)
	var length time.Duration
	for _, s := range t.segments {
		length += s.length
	}
	for len(t.segments) > x.o.Window && length-t.segments[0].length >= 3*time.Duration(x.target)*time.Second {
		s := t.segments[0]
		// A player may have the playlist from just before now, and be about to
		// play its first segment only after all the others.
		s.expiry = t.total + length + s.length
		length -= s.length
		t.retired = append(t.retired, s)
		t.segments = append(t.segments[:0], t.segments[1:]...)
		t.first++
	}
	for len(t.retired) > 0 && t.retired[0].expiry <= t.total {
		if err := x.files.Remove(t.file(t.retired[0])); err != nil {
			return err
		}
		t.retired = append(t.retired[:0], t.retired[1:]...)
	}
	return nil
}

// Close writes the last segments, and ends the playlists.
func (x *Writer) Close() error {
	x.mu.Lock()
	defer x.mu.Unlock()
	if x.err != nil {
		return x.err
	}
	x.err = x.end()
	if x.err != nil {
		return x.err
	}
	x.err = errClosed
	return nil
}

func (x *Writer) end() error {
	if !x.started {
		return broken("no packets")
	}
	// Players that wait for the last segment should see at once that it is the
	// last one.
	x.ending = true
	for _, t := range x.tracks {
		// The track may go on for long after the end of the lead.
		for i := 1; i < len(t.queue); i++ {
			if p := &t.queue[i]; p.Key && p.PTS-t.queue[0].PTS >= x.o.SegmentLength-tolerance {
				if err := x.finish(t, i); err != nil {
					return err
				}
				i = 0
			}
		}
		if len(t.queue) > 0 {
			if err := x.finish(t, len(t.queue)); err != nil {
				return err
			}
		}
	}
	for _, t := range x.tracks {
		if t.started {
			if err := x.publish(t, true); err != nil {
				return err
			}
		}
	}
	return x.writeLists(true)
}

// writeLists writes the files that list the tracks.
func (x *Writer) writeLists(ended bool) error {
	if err := x.writeMain(ended); err != nil || !x.o.DASH {
		return err
	}
	return x.writeManifest(ended)
}
