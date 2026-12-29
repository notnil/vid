package mp4

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"strings"
	"time"

	"github.com/notnil/vid"
)

func init() {
	vid.RegisterContainer("mp4", func(b []byte) bool {
		if len(b) < 12 {
			return false
		}
		switch string(b[4:8]) {
		case "ftyp", "styp", "moov", "mdat", "wide", "free", "skip":
			return true
		}
		return false
	}, func(r io.ReadSeeker) (vid.Demuxer, error) { return NewReader(r) })
}

// maxHeader limits the size of moov and moof boxes.
const maxHeader = 1 << 28

// Reader returns the packets of a file in the order in which they are stored.
// It implements vid.Demuxer.
//
// The first edit of an edit list sets where a stream starts: packets before
// it have a negative PTS. Later edits are ignored.
type Reader struct {
	r        io.ReadSeeker
	buf      *bufio.Reader
	pos      int64 // of buf in the file
	end      int64 // of the file
	streams  []vid.Stream
	tracks   []*track
	next     int64 // where to look for the next fragment, or -1
	fragment bool  // there may be fragments
	packet   []byte
}

// track is a stream and the position in its tables.
type track struct {
	id    uint32
	scale uint32
	shift int64 // from the time of the media to that of the presentation
	movie int64 // delay in units of the movie header

	table
	runs []run // of fragments

	// Defaults for fragments.
	defDur, defSize, defFlags uint32
	dts                       int64 // of the next sample in fragments
}

// table has the sample tables as they are in the file.
type table struct {
	times    []byte // stts: count, duration
	offsets  []byte // ctts: count, offset
	sync     []byte // stss: numbers of key samples
	allKeys  bool
	chunks   []byte // stsc: first chunk, samples per chunk, description
	sizes    []byte // stsz, if size is zero
	sizeBits int
	size     uint32
	count    uint32 // of samples
	places   []byte // stco or co64
	place    int    // bytes per entry of places

	// The position.
	n           uint32 // number of the next sample, from 0
	time        int64
	timeLeft    uint32 // samples with the current entry of times
	offsetLeft  uint32
	delta       uint32
	offset      int32
	chunk       uint32 // number of the current chunk, from 1
	chunkLeft   uint32 // samples left in it
	perChunk    uint32
	at          int64 // of the next sample in the file
	timesAt     int
	offsetsAt   int
	syncAt      int
	chunksAt    int
	exhausted   bool
	hasOffsets  bool
	initialized bool
}

// sample is an entry of the tables.
type sample struct {
	at       int64
	size     uint32
	dts      int64
	offset   int32
	duration uint32
	key      bool
}

// run is a trun box.
type run struct {
	at       int64
	dts      int64
	n        uint32
	entries  []byte
	flags    uint32
	version  int
	first    uint32 // flags of the first sample
	hasFirst bool
	dur      uint32
	size     uint32
	other    uint32 // flags of the other samples
}

// NewReader reads the headers of a file.
func NewReader(r io.ReadSeeker) (*Reader, error) {
	x := &Reader{r: r, buf: bufio.NewReaderSize(r, 1<<16), next: -1}
	start, err := r.Seek(0, io.SeekCurrent)
	if err != nil {
		return nil, err
	}
	if x.end, err = r.Seek(0, io.SeekEnd); err != nil {
		return nil, err
	}
	x.pos = -1
	for at := start; ; {
		h, err := x.head(at)
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		if h.kind == "moov" && x.tracks == nil {
			b, err := x.content(h)
			if err != nil {
				return nil, err
			}
			if err := x.movie(b); err != nil {
				return nil, err
			}
			if x.fragment {
				x.next = h.body + h.size
			}
			break
		}
		if h.size < 0 {
			break
		}
		at = h.body + h.size
	}
	if x.tracks == nil {
		return nil, broken("no movie header")
	}
	return x, nil
}

func (x *Reader) head(at int64) (boxHead, error) {
	if err := x.seek(at); err != nil {
		return boxHead{}, err
	}
	h, err := readHead(x.buf, at)
	if err != nil {
		x.pos = -1 // not known
		return h, err
	}
	x.pos = h.body
	return h, nil
}

// seek moves to a position in the file.
func (x *Reader) seek(at int64) error {
	if d := at - x.pos; x.pos >= 0 && d >= 0 && d <= int64(x.buf.Buffered()) {
		x.buf.Discard(int(d))
		x.pos = at
		return nil
	}
	if _, err := x.r.Seek(at, io.SeekStart); err != nil {
		return err
	}
	x.buf.Reset(x.r)
	x.pos = at
	return nil
}

// content reads the content of a box.
func (x *Reader) content(h boxHead) ([]byte, error) {
	if h.size > maxHeader {
		return nil, broken("box %q is too large", h.kind)
	}
	n := h.size
	if n < 0 {
		n = maxHeader
	}
	b, err := io.ReadAll(io.LimitReader(x.buf, n))
	x.pos += int64(len(b))
	if err == nil && h.size > int64(len(b)) {
		err = io.ErrUnexpectedEOF
	}
	return b, err
}

func (x *Reader) movie(b []byte) error {
	scale := uint32(0)
	var extends []byte
	err := children(b, func(kind string, b []byte) error {
		switch kind {
		case "mvhd":
			c := cursor{b: b}
			v, _ := c.full()
			c.wide(v)
			c.wide(v)
			scale = c.u32()
		case "trak":
			if len(x.tracks) >= 1024 {
				return broken("too many tracks")
			}
			t, s, err := readTrack(b)
			if err != nil {
				return err
			}
			if t != nil {
				if t.size > 0 {
					t.count = uint32(min(int64(t.count), x.end/int64(t.size)))
				}
				x.tracks = append(x.tracks, t)
				x.streams = append(x.streams, s)
			}
		case "mvex":
			x.fragment = true
			extends = b
		}
		return nil
	})
	if err != nil {
		return err
	}
	if len(x.tracks) == 0 {
		return broken("no tracks")
	}
	for _, t := range x.tracks {
		if scale != 0 {
			t.shift += fromTime(toTime(t.movie, scale), t.scale)
		}
	}
	return children(extends, func(kind string, b []byte) error {
		if kind == "trex" {
			c := cursor{b: b}
			c.full()
			if t := x.track(c.u32()); t != nil {
				c.u32()
				t.defDur, t.defSize, t.defFlags = c.u32(), c.u32(), c.u32()
			}
		}
		return nil
	})
}

func (x *Reader) track(id uint32) *track {
	for _, t := range x.tracks {
		if t.id == id {
			return t
		}
	}
	return nil
}

// readTrack returns nil for tracks without samples that make sense as a
// stream, such as hint tracks.
func readTrack(b []byte) (*track, vid.Stream, error) {
	t := &track{}
	var s vid.Stream
	var handler string
	t.allKeys = true
	var walk func(kind string, b []byte) error
	walk = func(kind string, b []byte) error {
		c := cursor{b: b}
		// entries returns the entries of a table, as many as are there.
		entries := func(size int) []byte {
			n := int64(c.u32())
			if n*int64(size) > int64(len(c.b)) {
				n = int64(len(c.b) / size)
			}
			return c.b[:n*int64(size)]
		}
		switch kind {
		case "mdia", "minf", "stbl", "edts":
			return children(b, walk)
		case "tkhd":
			v, _ := c.full()
			c.wide(v)
			c.wide(v)
			t.id = c.u32()
			c.u32()
			c.wide(v)
			c.skip(16)
			m := [4]int32{int32(c.u32()), int32(c.u32()), 0, 0}
			c.u32()
			m[2], m[3] = int32(c.u32()), int32(c.u32())
			switch {
			case m[0] == 0 && m[1] > 0 && m[2] < 0 && m[3] == 0:
				s.Rotation = 90
			case m[0] < 0 && m[1] == 0 && m[2] == 0 && m[3] < 0:
				s.Rotation = 180
			case m[0] == 0 && m[1] < 0 && m[2] > 0 && m[3] == 0:
				s.Rotation = 270
			}
		case "elst":
			v, _ := c.full()
			for n := c.u32(); n > 0 && !c.bad; n-- {
				length, at := c.wide(v), int64(0)
				if v == 1 {
					at = int64(c.u64())
				} else {
					at = int64(int32(c.u32()))
				}
				c.u32()
				if at == -1 {
					t.movie += int64(length & math.MaxInt32)
					continue
				}
				if !c.bad && at >= 0 {
					t.shift = -at
				}
				break
			}
			c.bad = false
		case "mdhd":
			v, _ := c.full()
			c.wide(v)
			c.wide(v)
			t.scale = c.u32()
			if length := c.wide(v); length>>31>>16 == 0 {
				s.Duration = toTime(int64(length), t.scale)
			}
		case "hdlr":
			c.full()
			c.u32()
			if handler == "" {
				handler = string(c.take(4))
			}
		case "stsd":
			c.full()
			c.u32()
			return description(c.b, handler, &s)
		case "stts":
			c.full()
			t.times = entries(8)
		case "ctts":
			c.full()
			t.offsets = entries(8)
			t.hasOffsets = len(t.offsets) > 0
		case "stss":
			c.full()
			t.sync, t.allKeys = entries(4), false
		case "stsc":
			c.full()
			t.chunks = entries(12)
		case "stco":
			c.full()
			t.places, t.place = entries(4), 4
		case "co64":
			c.full()
			t.places, t.place = entries(8), 8
		case "stsz":
			c.full()
			t.size = c.u32()
			t.count = binary.BigEndian.Uint32(append(c.b[:min(4, len(c.b)):min(4, len(c.b))], 0, 0, 0, 0))
			if t.size == 0 {
				t.sizeBits, t.sizes = 32, entries(4)
				t.count = uint32(len(t.sizes) / 4)
			}
		case "stz2":
			c.full()
			t.sizeBits = int(c.u32() & 255)
			if t.sizeBits != 4 && t.sizeBits != 8 && t.sizeBits != 16 {
				return broken("sample sizes of %d bits", t.sizeBits)
			}
			n := int64(c.u32())
			t.sizes = c.b
			t.count = uint32(min(n, int64(len(c.b))*8/int64(t.sizeBits)))
		}
		if c.bad {
			return broken("box %q is too short", kind)
		}
		return nil
	}
	if err := children(b, walk); err != nil {
		return nil, s, err
	}
	if t.scale == 0 || s.Codec == "" {
		return nil, s, nil
	}
	return t, s, nil
}

var codecs = map[string]vid.Codec{
	"avc1": vid.H264, "avc2": vid.H264, "avc3": vid.H264, "avc4": vid.H264,
	"hvc1": vid.H265, "hev1": vid.H265, "vp08": vid.VP8, "vp09": vid.VP9, "av01": vid.AV1,
	"mp4a": vid.AAC, "Opus": vid.Opus, ".mp3": vid.MP3,
}

// description reads the first sample description.
func description(b []byte, handler string, s *vid.Stream) error {
	first := true
	return children(b, func(kind string, b []byte) error {
		if !first {
			return nil
		}
		first = false
		s.Codec = codecs[kind]
		if s.Codec == "" {
			s.Codec = vid.Codec(strings.ToLower(strings.TrimSpace(kind)))
		}
		c := cursor{b: b}
		c.skip(8)
		switch handler {
		case "vide":
			c.skip(16)
			s.Width, s.Height = c.u16(), c.u16()
			c.skip(50)
		case "soun":
			version := c.u16()
			c.skip(6)
			s.Channels = c.u16()
			c.skip(6)
			s.SampleRate = c.u16()
			c.skip(2)
			switch version {
			case 1:
				c.skip(16)
			case 2:
				c.skip(4)
				s.SampleRate = int(min(math.Float64frombits(c.u64()), 1<<30))
				s.Channels = int(c.u32() & 0xFFFF)
				c.skip(20)
			}
		default:
			s.Codec = ""
			return nil
		}
		if c.bad {
			return broken("sample description %q is too short", kind)
		}
		var find func(kind string, b []byte) error
		find = func(kind string, b []byte) error {
			switch kind {
			case "avcC", "hvcC", "av1C", "dOps", "dac3", "dec3", "dfLa", "glbl":
				s.Config = b
			case "vpcC":
				if len(b) > 4 {
					s.Config = b[4:]
				}
			case "esds":
				if len(b) > 4 {
					elementary(b[4:], s)
				}
			case "wave":
				return children(b, find)
			}
			return nil
		}
		return children(c.b, find)
	})
}

// elementary reads an ES_Descriptor.
func elementary(b []byte, s *vid.Stream) {
	for len(b) > 1 {
		tag := b[0]
		b = b[1:]
		n := 0
		for i := 0; i < 4 && len(b) > 0; i++ {
			v := b[0]
			b = b[1:]
			n = n<<7 | int(v&127)
			if v < 128 {
				break
			}
		}
		n = min(n, len(b))
		c := cursor{b: b[:n]}
		switch tag {
		case 3:
			c.u16()
			f := c.u8()
			if f&0x80 != 0 {
				c.u16()
			}
			if f&0x40 != 0 {
				c.skip(c.u8())
			}
			if f&0x20 != 0 {
				c.u16()
			}
			elementary(c.b, s)
			return
		case 4:
			switch kind := c.u8(); kind {
			case 0x40, 0x66, 0x67, 0x68:
				s.Codec = vid.AAC
			case 0x69, 0x6B:
				s.Codec = vid.MP3
			default:
				s.Codec = vid.Codec(fmt.Sprintf("mp4-%02x", kind))
			}
			c.skip(12)
			elementary(c.b, s)
		case 5:
			s.Config = b[:n]
		}
		b = b[n:]
	}
}

// Streams describes the streams of the file. The index in the slice is the
// Stream of a packet.
func (x *Reader) Streams() []vid.Stream { return x.streams }

func u32at(b []byte, i int) uint32 { return binary.BigEndian.Uint32(b[4*i:]) }

// start moves to the first sample.
func (t *table) start() {
	*t = table{times: t.times, offsets: t.offsets, sync: t.sync, allKeys: t.allKeys, chunks: t.chunks,
		sizes: t.sizes, sizeBits: t.sizeBits, size: t.size, count: t.count, places: t.places, place: t.place,
		hasOffsets: t.hasOffsets, initialized: true}
	t.fill()
}

// fill reads the tables for sample n.
func (t *table) fill() {
	if t.n >= t.count {
		t.exhausted = true
		return
	}
	for t.timeLeft == 0 && t.timesAt < len(t.times) {
		t.timeLeft = u32at(t.times[t.timesAt:], 0)
		t.delta = u32at(t.times[t.timesAt:], 1)
		t.timesAt += 8
	}
	for t.offsetLeft == 0 && t.offsetsAt < len(t.offsets) {
		t.offsetLeft = u32at(t.offsets[t.offsetsAt:], 0)
		t.offset = int32(u32at(t.offsets[t.offsetsAt:], 1))
		t.offsetsAt += 8
	}
	for t.syncAt < len(t.sync) && u32at(t.sync[t.syncAt:], 0) < t.n+1 {
		t.syncAt += 4
	}
	for t.chunkLeft == 0 {
		t.chunk++
		for t.chunksAt < len(t.chunks) && u32at(t.chunks[t.chunksAt:], 0) <= t.chunk {
			t.perChunk = u32at(t.chunks[t.chunksAt:], 1)
			t.chunksAt += 12
		}
		o := uint64(t.chunk-1) * uint64(t.place)
		if t.place == 0 || o >= uint64(len(t.places)) {
			t.exhausted = true
			return
		}
		if t.place == 4 {
			t.at = int64(binary.BigEndian.Uint32(t.places[o:]))
		} else {
			t.at = int64(binary.BigEndian.Uint64(t.places[o:]))
		}
		t.chunkLeft = t.perChunk
	}
}

// sizeOf returns the size of sample n.
func (t *table) sizeOf(n uint32) uint32 {
	switch {
	case t.sizeBits == 0:
		return t.size
	case t.sizeBits == 32:
		return u32at(t.sizes, int(n))
	case t.sizeBits == 16:
		return uint32(binary.BigEndian.Uint16(t.sizes[2*n:]))
	case t.sizeBits == 8:
		return uint32(t.sizes[n])
	}
	return uint32(t.sizes[n/2]>>(4*(1-n&1))) & 15
}

func (t *table) current() sample {
	s := sample{at: t.at, size: t.sizeOf(t.n), dts: t.time, offset: t.offset, duration: t.delta,
		key: t.allKeys || t.syncAt < len(t.sync) && u32at(t.sync[t.syncAt:], 0) == t.n+1}
	if k := t.group(); k > 1 {
		s.size, s.duration = uint32(min(uint64(k)*uint64(s.size), math.MaxInt32)), k
	}
	return s
}

// group is how many samples make one packet. It is 1 except for uncompressed
// audio, where each sample of the sound is one of the file.
func (t *table) group() uint32 {
	if t.sizeBits == 0 && t.delta == 1 && t.allKeys && !t.hasOffsets {
		return max(min(t.chunkLeft, t.timeLeft, t.count-t.n, 4096), 1)
	}
	return 1
}

func (t *table) advance() {
	k := t.group()
	t.at += int64(k) * int64(t.sizeOf(t.n))
	t.time += int64(k) * int64(t.delta)
	t.n += k
	t.chunkLeft -= k
	t.timeLeft -= min(k, t.timeLeft)
	if t.offsetLeft > 0 {
		if t.offsetLeft--; t.offsetLeft == 0 {
			t.offset = 0
		}
	}
	t.fill()
}

// peek returns the next sample of a track.
func (t *track) peek() (sample, bool) {
	if !t.initialized {
		t.start()
	}
	if !t.exhausted {
		return t.current(), true
	}
	for len(t.runs) > 0 {
		r := &t.runs[0]
		if r.n == 0 {
			t.runs = t.runs[1:]
			continue
		}
		s := sample{at: r.at, dts: r.dts, size: r.size, duration: r.dur}
		flags := r.other
		b := r.entries
		for i, p := range [3]*uint32{&s.duration, &s.size, &flags} {
			// Fields that are absent take no space.
			if r.flags>>(8+i)&1 != 0 {
				*p = u32at(b, int(r.flags>>8&1)*min(i, 1)+int(r.flags>>9&1)*(i>>1))
			}
		}
		if r.hasFirst {
			flags = r.first
		}
		if r.flags&0x800 != 0 {
			s.offset = int32(u32at(b, r.width()-1))
		}
		s.key = flags&0x10000 == 0
		return s, true
	}
	return sample{}, false
}

// width is the number of fields for each sample.
func (r *run) width() int {
	return int(r.flags>>8&1 + r.flags>>9&1 + r.flags>>10&1 + r.flags>>11&1)
}

func (t *track) step(s sample) {
	if !t.exhausted {
		t.advance()
		return
	}
	r := &t.runs[0]
	r.entries = r.entries[4*r.width():]
	r.at += int64(s.size)
	r.dts += int64(s.duration)
	r.n--
	r.hasFirst = false
}

// Next returns the next packet of any stream.
func (x *Reader) Next() (vid.Packet, error) {
	for {
		best := -1
		var s sample
		for i, t := range x.tracks {
			if u, ok := t.peek(); ok && (best < 0 || u.at < s.at) {
				best, s = i, u
			}
		}
		if best >= 0 {
			return x.read(best, s)
		}
		if err := x.nextFragment(); err != nil {
			return vid.Packet{}, err
		}
	}
}

func (x *Reader) read(i int, s sample) (vid.Packet, error) {
	t := x.tracks[i]
	if err := x.seek(s.at); err != nil {
		return vid.Packet{}, err
	}
	// Do not trust the size: memory grows only as data arrives.
	x.packet = x.packet[:0]
	for left := int64(s.size); left > 0; {
		n := int(min(left, int64(max(1<<16, cap(x.packet)-len(x.packet)))))
		have := len(x.packet)
		if cap(x.packet) < have+n {
			b := make([]byte, have, max(2*cap(x.packet), have+n))
			copy(b, x.packet)
			x.packet = b
		}
		x.packet = x.packet[:have+n]
		m, err := io.ReadFull(x.buf, x.packet[have:])
		x.pos += int64(m)
		if err != nil {
			if err == io.EOF {
				err = io.ErrUnexpectedEOF
			}
			return vid.Packet{}, err
		}
		left -= int64(n)
	}
	p := vid.Packet{
		Stream: i, Data: x.packet, Key: s.key,
		DTS:      toTime(s.dts+t.shift, t.scale),
		PTS:      toTime(s.dts+int64(s.offset)+t.shift, t.scale),
		Duration: toTime(int64(s.duration), t.scale),
	}
	t.step(s)
	return p, nil
}

// nextFragment reads the next moof box.
func (x *Reader) nextFragment() error {
	for x.next >= 0 {
		h, err := x.head(x.next)
		if err != nil {
			return err
		}
		start := x.next
		x.next = h.body + h.size
		if h.size < 0 {
			x.next = -1
		}
		if h.kind != "moof" {
			continue
		}
		b, err := x.content(h)
		if err != nil {
			return err
		}
		end := start
		return children(b, func(kind string, b []byte) error {
			if kind == "traf" {
				return x.trackFragment(b, start, &end)
			}
			return nil
		})
	}
	return io.EOF
}

func (x *Reader) trackFragment(b []byte, start int64, end *int64) error {
	var t *track
	var base int64
	var dur, size, flags uint32
	return children(b, func(kind string, b []byte) error {
		c := cursor{b: b}
		switch kind {
		case "tfhd":
			_, f := c.full()
			t = x.track(c.u32())
			if t == nil {
				return nil
			}
			base = *end
			if f&0x20000 != 0 {
				base = start
			}
			if f&1 != 0 {
				base = int64(c.u64())
			}
			if f&2 != 0 {
				c.u32()
			}
			dur, size, flags = t.defDur, t.defSize, t.defFlags
			for bit, p := range [3]*uint32{&dur, &size, &flags} {
				if f>>(3+bit)&1 != 0 {
					*p = c.u32()
				}
			}
			*end = base
		case "tfdt":
			if t != nil {
				v, _ := c.full()
				t.dts = int64(c.wide(v))
			}
		case "trun":
			if t == nil {
				return nil
			}
			r := run{at: *end, dur: dur, size: size, other: flags}
			r.version, r.flags = c.full()
			r.n = c.u32()
			if r.flags&1 != 0 {
				r.at = base + int64(int32(c.u32()))
			}
			if r.flags&4 != 0 {
				r.first, r.hasFirst = c.u32(), true
			}
			w := r.width()
			if w > 0 {
				r.n = uint32(min(int64(r.n), int64(len(c.b)/(4*w))))
			} else if r.size == 0 {
				r.n = 0
			}
			r.entries = c.b
			r.dts = t.dts
			// Where the next run starts.
			*end = r.at
			dt, ds := 0, int(r.flags>>8&1)
			if r.flags&0x300 == 0 {
				t.dts += int64(r.n) * int64(r.dur)
				*end += int64(r.n) * int64(r.size)
			} else {
				for i := range int(r.n) {
					d, s := r.dur, r.size
					if r.flags&0x100 != 0 {
						d = u32at(r.entries, i*w+dt)
					}
					if r.flags&0x200 != 0 {
						s = u32at(r.entries, i*w+ds)
					}
					t.dts += int64(d)
					*end += int64(s)
				}
			}
			t.runs = append(t.runs, r)
		}
		if c.bad {
			return broken("box %q is too short", kind)
		}
		return nil
	})
}

// Seek moves to the last key frame of the first video stream that is shown at
// or before t, and the other streams to the same time. If there is none, it
// moves to the start. Flush decoders after it.
//
// It works for files without fragments, and returns an error that wraps
// vid.ErrUnsupported for others.
func (x *Reader) Seek(t time.Duration) error {
	if x.fragment {
		return fmt.Errorf("mp4: seeking in a fragmented file: %w", vid.ErrUnsupported)
	}
	main := 0
	for i := range x.streams {
		if x.streams[i].Video() {
			main = i
			break
		}
	}
	// find moves to the last key sample shown at or before a time.
	find := func(k *track, t time.Duration) time.Duration {
		k.start()
		best := k.table
		at := time.Duration(math.MinInt64)
		for ; !k.exhausted; k.advance() {
			if toTime(k.time+k.shift, k.scale) > t {
				break // later samples are not shown before they are decoded
			}
			s := k.current()
			if v := toTime(s.dts+int64(s.offset)+k.shift, k.scale); s.key && v <= t {
				best, at = k.table, v
			}
		}
		k.table = best
		return at
	}
	at := find(x.tracks[main], t)
	for i, k := range x.tracks {
		if i != main {
			find(k, at)
		}
	}
	return nil
}

var errClosed = errors.New("mp4: the writer is closed")
