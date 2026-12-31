package hls

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"time"

	"github.com/notnil/vid"
	"github.com/notnil/vid/internal/nal"
	"github.com/notnil/vid/internal/sound"
	"github.com/notnil/vid/mp4"
	"github.com/notnil/vid/mpegts"
)

// ReadOptions configure a Reader. The zero value reads the best version.
type ReadOptions struct {
	// Client makes the requests. The default is http.DefaultClient. A playlist
	// can name any address of the web, so if playlists come from people that you
	// do not trust, use a client that refuses those of your own network.
	Client *http.Client

	// Choose returns the index of the version to read. The default is the one
	// with the highest bandwidth. The reader stays with it.
	Choose func([]Variant) int

	// Language is that of the audio, such as en, if there is a choice. The
	// default is what the playlist says.
	Language string
}

// Reader returns the packets of a presentation. It implements vid.Demuxer.
//
// It reads segments in transport streams and fragmented MP4 files, and raw AAC
// and MP3, which can be encrypted with AES-128. The first frame has a PTS of
// about zero, also in live video, which starts three segments before the end of
// the playlist. Next waits for new segments then.
type Reader struct {
	ctx      context.Context
	src      *source
	variants []Variant
	variant  int
	feeds    []*feed
	streams  []vid.Stream
	// offsets are what to add to the times of the files, for each number of
	// discontinuities.
	offsets map[int64]time.Duration
	err     error
}

// feed reads one playlist.
type feed struct {
	x       *Reader
	url     *url.URL
	list    *list
	loaded  time.Time // when the list last changed
	next    int64     // number of the next part
	header  part      // the last one, and its content
	head    []byte
	streams []vid.Stream // as in the first segment
	index   []int        // in the reader, for each stream, or -1
	configs [][]byte     // the current ones
	ready   []vid.Packet
	end     time.Duration // of what was read
	begun   bool
	ts      *mpegts.Reader
	disc    int64 // of ts
	pending *chunk
	lead    time.Duration // how much before zero it may start
	wraps   bool          // the times come from transport streams
	silent  bool          // leave out audio
}

// chunk is the content of a segment.
type chunk struct {
	*part
	data []byte
}

// Open reads the playlist at an address of the web, or in a file, and the first
// segments. The context is for all requests of the reader.
func Open(ctx context.Context, address string, o *ReadOptions) (*Reader, error) {
	if o == nil {
		o = &ReadOptions{}
	}
	src, u, err := open(address, o.Client)
	if err != nil {
		return nil, err
	}
	x := &Reader{ctx: ctx, src: src, offsets: map[int64]time.Duration{}}
	l, u, err := x.load(u)
	if err != nil {
		return nil, err
	}
	main := &feed{x: x, url: u, list: l}
	x.feeds = []*feed{main}
	if l.variants != nil {
		x.variants = l.variants
		x.variant = -1
		if o.Choose != nil {
			x.variant = o.Choose(slices.Clone(l.variants))
		} else {
			for i, v := range l.variants {
				if x.variant < 0 || v.Bandwidth > l.variants[x.variant].Bandwidth {
					x.variant = i
				}
			}
		}
		if x.variant < 0 || x.variant >= len(l.variants) {
			return nil, fmt.Errorf("hls: there is no version %d", x.variant)
		}
		v := l.variants[x.variant]
		uris := []string{v.uri}
		if a := choose(l.renditions, v.audio, o.Language); a != "" && a != v.uri {
			uris = append(uris, a)
		}
		x.feeds = nil
		for _, uri := range uris {
			a, err := src.resolve(u, uri)
			if err != nil {
				return nil, err
			}
			l, a, err := x.load(a)
			if err != nil {
				return nil, err
			}
			if l.variants != nil {
				return nil, broken("a version is a list of versions")
			}
			x.feeds = append(x.feeds, &feed{x: x, url: a, list: l})
		}
		x.feeds[0].silent = len(uris) > 1
	}
	for _, f := range x.feeds {
		f.loaded = time.Now()
		f.next = f.list.first
		f.lead = time.Second
		if !f.list.ended {
			f.lead = 0
			// Start at a distance from the end.
			var length time.Duration
			i := len(f.list.parts)
			for i > 0 && length < 3*f.list.target {
				i--
				length += f.list.parts[i].length
			}
			f.next += int64(i)
		}
	}
	kept := x.feeds[:0]
	for _, f := range x.feeds {
		if err := f.fill(); err != nil && err != io.EOF {
			return nil, err
		}
		used := false
		for _, s := range f.streams {
			if f.silent && !s.Video() {
				f.index = append(f.index, -1)
				continue
			}
			used = true
			f.index = append(f.index, len(x.streams))
			x.streams = append(x.streams, s)
		}
		for i := range f.ready {
			f.ready[i].Stream = f.index[f.ready[i].Stream]
		}
		if used {
			kept = append(kept, f)
		}
	}
	x.feeds = kept
	if len(x.streams) == 0 {
		return nil, broken("nothing to play")
	}
	return x, nil
}

// choose returns the address of the audio of a group, or nothing if it is in
// the same segments as the video.
func choose(l []rendition, group, language string) string {
	best, points := "", -1
	if group == "" {
		return ""
	}
	for _, r := range l {
		if r.group != group {
			continue
		}
		p := 0
		if r.first {
			p = 1
		}
		if language != "" {
			// A tag such as en also fits en-US, and the other way around.
			a, b := strings.ToLower(r.language), strings.ToLower(language)
			short := func(s string) string { s, _, _ = strings.Cut(s, "-"); return s }
			if a == b {
				p += 4
			} else if short(a) == short(b) {
				p += 2
			}
		}
		if p > points {
			best, points = r.uri, p
		}
	}
	return best
}

func (x *Reader) load(u *url.URL) (*list, *url.URL, error) {
	data, u, err := x.src.get(x.ctx, u, 0, 0, mostPlaylist)
	if err != nil {
		return nil, nil, err
	}
	l, err := parse(string(data))
	return l, u, err
}

// Streams describes the streams. The index in the slice is the Stream of a
// packet.
func (x *Reader) Streams() []vid.Stream { return x.streams }

// Variants returns the versions that there are to choose from, and the index of
// the one that is read. There are none if the address is that of the playlist
// of a single version.
func (x *Reader) Variants() (list []Variant, current int) { return x.variants, x.variant }

// Live reports if more segments may come.
func (x *Reader) Live() bool {
	for _, f := range x.feeds {
		if !f.list.ended {
			return true
		}
	}
	return false
}

// Next returns the next packet, or io.EOF after the last one. For live video, it
// waits for packets. Packets of all streams come by DTS, as far as the
// segments have them in this order.
func (x *Reader) Next() (vid.Packet, error) {
	if x.err != nil {
		return vid.Packet{}, x.err
	}
	var first *feed
	for _, f := range x.feeds {
		if err := f.fill(); err == io.EOF {
			continue
		} else if err != nil {
			x.err = err
			return vid.Packet{}, err
		}
		if first == nil || f.ready[0].DTS < first.ready[0].DTS {
			first = f
		}
	}
	if first == nil {
		x.err = io.EOF
		return vid.Packet{}, io.EOF
	}
	p := first.ready[0]
	first.ready[0] = vid.Packet{}
	first.ready = first.ready[1:]
	return p, nil
}

// fill makes sure that there is a packet, or returns io.EOF.
func (f *feed) fill() error {
	for len(f.ready) == 0 {
		if f.silent && f.streams != nil && !slices.ContainsFunc(f.streams, func(s vid.Stream) bool { return s.Video() }) {
			return io.EOF // it has nothing to say
		}
		if f.ts != nil {
			p, err := f.ts.Next()
			if err == nil {
				f.add(p, f.ts.Start(), f.disc)
				continue
			}
			f.ts = nil
			if err != io.EOF {
				return err
			}
		}
		c, err := f.take()
		if err != nil {
			return err
		}
		if err := f.open(c); err != nil {
			return err
		}
	}
	return nil
}

// isTS reports if a segment is a transport stream.
func (c *chunk) isTS() bool {
	return len(c.data) > 0 && c.data[0] == 0x47 && (len(c.data) <= 188 || c.data[188] == 0x47)
}

// open prepares to read a segment.
func (f *feed) open(c *chunk) error {
	if c.isTS() {
		// One reader goes over all segments, as nothing in them needs to be
		// complete. To learn about the streams, the first one must do.
		r, err := mpegts.NewReaderSize(&joined{f: f, data: c.data, disc: c.discontinuity}, int64(len(c.data)))
		if err != nil {
			return err
		}
		f.ts, f.disc, f.wraps = r, c.discontinuity, true
		return f.describe(r.Streams())
	}
	if at := c.data; bytes.HasPrefix(at, []byte("ID3")) || len(at) > 1 && at[0] == 0xFF && at[1]&0xE0 == 0xE0 {
		return f.raw(c)
	}
	data := c.data
	if h := c.header; h != nil {
		if f.head == nil || h.uri != f.header.uri || h.from != f.header.from || h.size != f.header.size {
			b, err := f.x.src.segment(f.x.ctx, f.url, h)
			if err != nil {
				return err
			}
			f.header, f.head = *h, b
		}
		data = slices.Concat(f.head, data)
	}
	r, err := mp4.NewReader(bytes.NewReader(data))
	if err != nil {
		return err
	}
	if err := f.describe(r.Streams()); err != nil {
		return err
	}
	var l []vid.Packet
	for {
		p, err := r.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}
		p.Data = bytes.Clone(p.Data)
		l = append(l, p)
	}
	f.addAll(l, c.discontinuity)
	return nil
}

// joined reads the transport streams of a feed one after another, until there
// is a discontinuity.
type joined struct {
	f    *feed
	data []byte
	disc int64
}

func (j *joined) Read(p []byte) (int, error) {
	for len(j.data) == 0 {
		c, err := j.f.take()
		if err != nil {
			return 0, err
		}
		if c.discontinuity != j.disc || !c.isTS() {
			j.f.pending = c
			return 0, io.EOF
		}
		j.data = c.data
	}
	n := copy(p, j.data)
	j.data = j.data[n:]
	return n, nil
}

// raw reads a segment with nothing but audio frames.
func (f *feed) raw(c *chunk) error {
	b := c.data
	var start time.Duration
	timed := false
	for len(b) >= 10 && string(b[:3]) == "ID3" {
		n := int(b[6]&127)<<21 | int(b[7]&127)<<14 | int(b[8]&127)<<7 | int(b[9]&127)
		n = min(n+10, len(b))
		const owner = "com.apple.streaming.transportStreamTimestamp\x00"
		if i := bytes.Index(b[:n], []byte(owner)); i >= 0 && i+len(owner)+8 <= n {
			v := int64(binary.BigEndian.Uint64(b[i+len(owner):]) & (1<<33 - 1))
			start, timed, f.wraps = time.Duration(float64(v)/90000*float64(time.Second)), true, true
		}
		b = b[n:]
	}
	codec, parse := vid.AAC, sound.ADTS
	if len(b) > 1 && b[1]&6 != 0 {
		codec, parse = vid.MP3, sound.MPEG
	}
	var l []vid.Packet
	var s vid.Stream
	samples := 0
	for len(b) > 0 {
		h, ok := parse(b)
		if !ok {
			b = b[1:]
			continue
		}
		if h.Size > len(b) {
			break
		}
		if len(l) == 0 {
			s = vid.Stream{Codec: codec, Config: h.Config, SampleRate: h.Rate, Channels: h.Channels}
		}
		at := time.Duration(float64(samples) / float64(s.SampleRate) * float64(time.Second))
		l = append(l, vid.Packet{Data: b[h.Head:h.Size:h.Size], PTS: at, DTS: at, Key: true, Duration: time.Duration(h.Samples) * time.Second / time.Duration(h.Rate)})
		samples += h.Samples
		b = b[h.Size:]
	}
	if len(l) == 0 {
		return unsupported("a segment with an unknown format")
	}
	if err := f.describe([]vid.Stream{s}); err != nil {
		return err
	}
	if !timed && f.begun {
		start = f.end - f.x.offsets[c.discontinuity]
	}
	for i := range l {
		l[i].PTS, l[i].DTS = l[i].PTS+start, l[i].DTS+start
	}
	f.addAll(l, c.discontinuity)
	return nil
}

// describe checks that the streams of a segment are those of the first one.
func (f *feed) describe(l []vid.Stream) error {
	if f.streams == nil {
		f.streams = slices.Clone(l)
		f.configs = make([][]byte, len(l))
		for i, s := range l {
			f.configs[i] = s.Config
		}
		return nil
	}
	if len(l) < len(f.streams) {
		return unsupported("streams that end before others")
	}
	for i, s := range f.streams {
		if l[i].Codec != s.Codec {
			return unsupported("a change of the codec from %s to %s", s.Codec, l[i].Codec)
		}
		if s.Codec == vid.AAC && !bytes.Equal(l[i].Config, s.Config) {
			return unsupported("a change of the audio format")
		}
		f.configs[i] = l[i].Config
	}
	return nil
}

func (f *feed) addAll(l []vid.Packet, disc int64) {
	if len(l) == 0 {
		return
	}
	start := l[0].PTS
	for _, p := range l {
		start = min(start, p.PTS)
	}
	for _, p := range l {
		p.PTS, p.DTS = p.PTS-start, p.DTS-start
		f.add(p, start, disc)
	}
}

// wrap is after how long the times of transport streams start again at zero.
const wrap = (1 << 33) * time.Second / 90000

// add takes a packet whose times are relative to start, the lowest time of its
// segment.
func (f *feed) add(p vid.Packet, start time.Duration, disc int64) {
	if p.Stream >= len(f.streams) || f.silent && !f.streams[p.Stream].Video() {
		return
	}
	offset, ok := f.x.offsets[disc]
	if !ok {
		// Whoever comes first decides: go on after what there is.
		offset = f.end - start
		f.x.offsets[disc] = offset
	}
	shift := start + offset
	// Another feed can be on the other side of a wrap.
	for f.wraps && shift-f.end > wrap/2 {
		shift -= wrap
	}
	for f.wraps && f.end-shift > wrap/2 {
		shift += wrap
	}
	p.PTS, p.DTS = p.PTS+shift, p.DTS+shift
	if !f.begun && f != f.x.feeds[0] && p.PTS < -f.lead-p.Duration {
		return // audio from long before the video
	}
	f.begun = true
	f.end = max(f.end, p.PTS+p.Duration)

	i := p.Stream
	if s := f.streams[i]; p.Key && (s.Codec == vid.H264 || s.Codec == vid.H265) && !bytes.Equal(s.Config, f.configs[i]) {
		// The new parameters go into the stream, as decoders have the old ones.
		var data []byte
		for _, u := range nal.Sets(f.configs[i], s.Codec == vid.H265) {
			data = nal.Append(data, u)
		}
		p.Data = append(data, p.Data...)
	}
	if f.index != nil {
		p.Stream = f.index[i]
	}
	f.ready = append(f.ready, p)
}

// take returns the content of the next segment.
func (f *feed) take() (*chunk, error) {
	if c := f.pending; c != nil {
		f.pending = nil
		return c, nil
	}
	for {
		l := f.list
		if f.next < l.first {
			f.next = l.first // too slow for a live stream
		}
		i := f.next - l.first
		if i >= int64(len(l.parts)) {
			if l.ended {
				return nil, io.EOF
			}
			if err := f.refresh(); err != nil {
				return nil, err
			}
			continue
		}
		p := &l.parts[i]
		f.next++
		if p.gap {
			continue
		}
		data, err := f.x.src.segment(f.x.ctx, f.url, p)
		if err != nil {
			if gone(err) && !l.ended {
				continue
			}
			return nil, err
		}
		if len(data) > 0 {
			return &chunk{p, data}, nil
		}
	}
}

// refresh waits for a new version of a live playlist.
func (f *feed) refresh() error {
	target := max(f.list.target, time.Second)
	for {
		// Half as long if nothing was new, as the format demands.
		pause := time.Until(f.loaded.Add(target))
		if pause <= 0 {
			pause = target / 2
		}
		if err := wait(f.x.ctx, pause); err != nil {
			return err
		}
		l, _, err := f.x.load(f.url)
		if err != nil && !gone(err) {
			return err
		}
		if err == nil {
			last := l.first + int64(len(l.parts))
			if last < f.next-int64(len(l.parts))-10 {
				// The stream started anew, with other numbers.
				f.next = l.first
			}
			if l.ended || last > f.next {
				f.list, f.loaded = l, time.Now()
				return nil
			}
		}
		if time.Since(f.loaded) > max(10*target, time.Minute) {
			return fmt.Errorf("hls: %w: no new segments for %v", io.ErrUnexpectedEOF, time.Since(f.loaded).Round(time.Second))
		}
	}
}
