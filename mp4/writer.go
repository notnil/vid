package mp4

import (
	"encoding/binary"
	"io"
	"math"
	"time"

	"github.com/notnil/vid"
)

// Writer writes packets to a file. It implements vid.Muxer.
//
// Write the packets of all streams in the order in which they should be
// stored, which is best by DTS, and those of each stream by DTS. The PTS of a
// packet must not be before its DTS.
type Writer struct {
	w       io.Writer
	seeker  io.WriteSeeker // nil if the file has fragments
	reader  io.Reader      // of the same file, if the index goes to the front
	start   int64          // of the file
	at      int64          // position after what was written, from start
	mdat    int64
	streams []*output
	last    int // stream of the last packet
	limit   time.Duration
	data    []byte // of the current fragment
	number  uint32
	begun   bool
	err     error
}

// output is a stream and its tables.
type output struct {
	vid.Stream
	scale     uint32
	started   bool
	base      int64 // DTS of the first packet
	first     int64 // the lowest PTS
	next      int64 // DTS after the last packet
	last      int64 // DTS of the last packet
	lastDur   int64
	end       int64 // the highest PTS and duration
	sizes     []uint32
	keys      []uint32
	times     []entry
	offsets   []entry
	chunks    []chunk
	hasOffset bool

	samples []fragment // of the current fragment
}

type entry struct {
	n uint32
	v int64
}

type chunk struct {
	at int64
	n  uint32
}

type fragment struct {
	at     int // in the data
	size   int
	dts    int64
	offset int64
	dur    int64
	key    bool
}

// NewWriter returns a writer for a file with one index, at its end. Close
// writes it. See NewFastStartWriter for a file to be played from the web.
func NewWriter(w io.WriteSeeker, streams ...vid.Stream) (*Writer, error) {
	x, err := newWriter(w, streams)
	if err != nil {
		return nil, err
	}
	x.seeker = w
	if x.start, err = w.Seek(0, io.SeekCurrent); err != nil {
		return nil, err
	}
	b := boxes{}
	b.fileType("isom", "isom", "iso2", "mp41")
	// The size of this box is filled in by Close.
	x.mdat = int64(len(b))
	b = append(b, 0, 0, 0, 1, 'm', 'd', 'a', 't', 0, 0, 0, 0, 0, 0, 0, 0)
	return x, x.write(b)
}

// NewFastStartWriter is like NewWriter, but the index comes before the packets,
// so that a player can start before it has the whole file. The size of the index
// is known only at the end: Close moves the packets to make room, which reads
// and writes the file once more. If Close fails, the file may be damaged.
//
// A file must be open for reading too, as it is after os.Create.
func NewFastStartWriter(w io.ReadWriteSeeker, streams ...vid.Stream) (*Writer, error) {
	x, err := NewWriter(w, streams...)
	if err == nil {
		x.reader = w
	}
	return x, err
}

// NewFragmentedWriter returns a writer for a file in pieces, each with its own
// index. It never goes back, so w can be a network connection, and what has
// been written can be played before the end. A piece starts at a key frame of
// the first stream with video once the one before it is at least length long.
func NewFragmentedWriter(w io.Writer, length time.Duration, streams ...vid.Stream) (*Writer, error) {
	x, err := newWriter(w, streams)
	if err == nil {
		x.limit = length
	}
	return x, err
}

func newWriter(w io.Writer, streams []vid.Stream) (*Writer, error) {
	x := &Writer{w: w, last: -1}
	if len(streams) == 0 {
		return nil, broken("no streams")
	}
	for i, s := range streams {
		o := &output{Stream: s, scale: 90000, first: math.MaxInt64}
		if !s.Video() {
			o.scale = uint32(s.SampleRate)
		}
		if o.scale == 0 {
			return nil, broken("stream %d has neither a size nor a sample rate", i)
		}
		if s.Width > 65535 || s.Height > 65535 {
			return nil, broken("stream %d is too large", i)
		}
		if _, err := o.description(); err != nil {
			return nil, err
		}
		x.streams = append(x.streams, o)
	}
	return x, nil
}

func (x *Writer) write(b []byte) error {
	if x.err != nil {
		return x.err
	}
	n, err := x.w.Write(b)
	x.at += int64(n)
	x.err = err
	return err
}

// Write adds a packet.
func (x *Writer) Write(p vid.Packet) error {
	if x.err != nil {
		return x.err
	}
	if p.Stream < 0 || p.Stream >= len(x.streams) {
		return broken("there is no stream %d", p.Stream)
	}
	if uint64(len(p.Data)) > math.MaxInt32 {
		return broken("packet of %d bytes", len(p.Data))
	}
	o := x.streams[p.Stream]
	dts, pts := fromTime(p.DTS, o.scale), fromTime(p.PTS, o.scale)
	// The duration goes by the end, so that rounding does not add up.
	dur := fromTime(p.DTS+p.Duration, o.scale) - dts
	if !o.started {
		o.started, o.base, o.next = true, dts, dts
	} else if dts < o.last {
		return broken("packets of stream %d are not in the order of DTS", p.Stream)
	}
	if pts < dts {
		return broken("a packet of stream %d has a PTS before its DTS", p.Stream)
	}
	if pts-dts > math.MaxInt32 || dts-o.last > math.MaxUint32 && len(o.sizes) > 0 {
		return broken("gap in the times of stream %d", p.Stream)
	}
	if x.seeker == nil {
		return x.collect(o, p, dts, pts, dur)
	}
	if len(o.sizes) > 0 {
		o.addTime(dts - o.last)
	}
	if p.Stream != x.last || len(o.chunks) == 0 || o.chunks[len(o.chunks)-1].n >= 256 {
		o.chunks = append(o.chunks, chunk{at: x.at})
		x.last = p.Stream
	}
	o.chunks[len(o.chunks)-1].n++
	o.sizes = append(o.sizes, uint32(len(p.Data)))
	if p.Key {
		o.keys = append(o.keys, uint32(len(o.sizes)))
	}
	o.offsets = add(o.offsets, pts-dts)
	o.hasOffset = o.hasOffset || pts != dts
	o.note(dts, pts, dur)
	return x.write(p.Data)
}

func (o *output) note(dts, pts, dur int64) {
	o.last, o.lastDur, o.next = dts, dur, dts+dur
	o.first, o.end = min(o.first, pts), max(o.end, pts+dur)
}

func (o *output) addTime(d int64) { o.times = add(o.times, d) }

func add(l []entry, v int64) []entry {
	if n := len(l); n > 0 && l[n-1].v == v {
		l[n-1].n++
		return l
	}
	return append(l, entry{1, v})
}

// Close writes the index. It does not close the underlying writer.
func (x *Writer) Close() error {
	if x.err != nil {
		return x.err
	}
	if x.seeker == nil {
		err := x.flush()
		if err == nil {
			x.err = errClosed
		}
		return err
	}
	err := x.finish()
	x.err = err
	if err == nil {
		x.err = errClosed
	}
	return err
}

// finish writes the index and the size of the data.
func (x *Writer) finish() error {
	for _, o := range x.streams {
		if len(o.sizes) > 0 {
			o.addTime(o.lastDur)
		}
	}
	size := x.at - x.mdat
	mdat := x.mdat
	if x.reader == nil {
		b := boxes{}
		b.movie(x.streams, false)
		if err := x.write(b); err != nil {
			return err
		}
	} else {
		b := frontIndex(x.streams)
		if err := x.move(int64(len(b))); err != nil {
			return err
		}
		if err := x.writeAt(b, x.mdat); err != nil {
			return err
		}
		mdat += int64(len(b))
		x.at += int64(len(b))
	}
	if err := x.writeAt(binary.BigEndian.AppendUint64(nil, uint64(size)), mdat+8); err != nil {
		return err
	}
	_, err := x.seeker.Seek(x.start+x.at, io.SeekStart)
	return err
}

func (x *Writer) writeAt(b []byte, at int64) error {
	if _, err := x.seeker.Seek(x.start+at, io.SeekStart); err != nil {
		return err
	}
	_, err := x.w.Write(b)
	return err
}

// frontIndex returns an index that stands before the data, and moves the
// chunks by its size.
func frontIndex(streams []*output) boxes {
	moved := 0
	for {
		b := boxes{}
		b.movie(streams, false)
		// The size changes at most once per stream, when the move takes its
		// offsets past 32 bits.
		d := len(b) - moved
		if d == 0 {
			return b
		}
		for _, o := range streams {
			for i := range o.chunks {
				o.chunks[i].at += int64(d)
			}
		}
		moved = len(b)
	}
}

// move moves the data towards the end of the file by d bytes. It starts with
// the last bytes, so that it does not overwrite any that it still needs.
func (x *Writer) move(d int64) error {
	buf := make([]byte, min(x.at-x.mdat, 1<<20))
	for end := x.at; end > x.mdat; {
		b := buf[:min(end-x.mdat, int64(len(buf)))]
		end -= int64(len(b))
		if _, err := x.seeker.Seek(x.start+end, io.SeekStart); err != nil {
			return err
		}
		if _, err := io.ReadFull(x.reader, b); err != nil {
			return err
		}
		if err := x.writeAt(b, end+d); err != nil {
			return err
		}
	}
	return nil
}

// collect adds a packet to the current fragment.
func (x *Writer) collect(o *output, p vid.Packet, dts, pts, dur int64) error {
	main := x.streams[0]
	for _, s := range x.streams {
		if s.Video() {
			main = s
			break
		}
	}
	if o == main && p.Key && len(o.samples) > 0 && toTime(dts-o.samples[0].dts, o.scale) >= x.limit {
		// The sample before this one lasts until now.
		o.samples[len(o.samples)-1].dur = dts - o.last
		if err := x.flush(); err != nil {
			return err
		}
	}
	if n := len(o.samples); n > 0 {
		o.samples[n-1].dur = dts - o.last
	}
	o.samples = append(o.samples, fragment{len(x.data), len(p.Data), dts, pts - dts, dur, p.Key})
	x.data = append(x.data, p.Data...)
	o.note(dts, pts, dur)
	return nil
}

// flush writes the current fragment.
func (x *Writer) flush() error {
	b := boxes{}
	if !x.begun {
		x.begun = true
		b.fileType("iso5", "iso5", "iso6", "mp41")
		b.movie(x.streams, true)
	}
	if len(x.data) > 0 {
		x.number++
		b.fragment(x.streams, x.number, len(x.data))
	}
	if err := x.write(b); err != nil {
		return err
	}
	err := x.write(x.data)
	x.data = x.data[:0]
	return err
}

// fragment writes the index of the samples that are collected in the streams,
// and the start of the box for their data, which has size bytes.
func (b *boxes) fragment(streams []*output, number uint32, size int) {
	var patches []int
	start := len(*b)
	b.box("moof", func() {
		b.box("mfhd", func() { b.u32(0, number) })
		for i, o := range streams {
			if len(o.samples) == 0 {
				continue
			}
			b.box("traf", func() {
				b.box("tfhd", func() { b.u32(0x20000, uint32(i+1)) })
				b.box("tfdt", func() { b.u32(1 << 24); b.u64(uint64(o.samples[0].dts - o.base)) })
				for s := o.samples; len(s) > 0; {
					// Samples that follow each other share a box.
					n := 1
					for n < len(s) && s[n].at == s[n-1].at+s[n-1].size {
						n++
					}
					b.box("trun", func() {
						b.u32(1<<24|0xF01, uint32(n))
						patches = append(patches, len(*b))
						b.u32(uint32(s[0].at))
						for _, v := range s[:n] {
							flags := uint32(0x1010000)
							if v.key {
								flags = 0x2000000
							}
							b.u32(uint32(v.dur), uint32(v.size), flags, uint32(v.offset))
						}
					})
					s = s[n:]
				}
			})
			o.samples = o.samples[:0]
		}
	})
	for _, at := range patches {
		v := binary.BigEndian.Uint32((*b)[at:])
		binary.BigEndian.PutUint32((*b)[at:], v+uint32(len(*b)-start+8))
	}
	b.u32(uint32(size + 8))
	b.text("mdat")
}

// boxes is a buffer that boxes are appended to.
type boxes []byte

func (b *boxes) u8(v ...byte) { *b = append(*b, v...) }
func (b *boxes) u16(v ...uint16) {
	for _, v := range v {
		*b = binary.BigEndian.AppendUint16(*b, v)
	}
}
func (b *boxes) u32(v ...uint32) {
	for _, v := range v {
		*b = binary.BigEndian.AppendUint32(*b, v)
	}
}
func (b *boxes) u64(v uint64)  { *b = binary.BigEndian.AppendUint64(*b, v) }
func (b *boxes) zero(n int)    { *b = append(*b, make([]byte, n)...) }
func (b *boxes) text(s string) { *b = append(*b, s...) }

func (b *boxes) box(kind string, f func()) {
	at := len(*b)
	b.u32(0)
	b.text(kind)
	f()
	binary.BigEndian.PutUint32((*b)[at:], uint32(len(*b)-at))
}

func (b *boxes) fileType(major string, others ...string) {
	b.box("ftyp", func() {
		b.text(major)
		b.u32(512)
		for _, s := range others {
			b.text(s)
		}
	})
}

const movieScale = 90000

var turns = map[int][4]uint32{
	0:   {0x10000, 0, 0, 0x10000},
	90:  {0, 0x10000, 0xFFFF0000, 0},
	180: {0xFFFF0000, 0, 0, 0xFFFF0000},
	270: {0, 0xFFFF0000, 0x10000, 0},
}

func (b *boxes) matrix(rotation int, w, h uint32) {
	m, ok := turns[rotation]
	if !ok {
		m = turns[0]
	}
	// Move the turned picture back to the origin.
	var x, y uint32
	switch rotation {
	case 90:
		x = h
	case 180:
		x, y = w, h
	case 270:
		y = w
	}
	b.u32(m[0], m[1], 0, m[2], m[3], 0, x<<16, y<<16, 0x40000000)
}

func (b *boxes) movie(streams []*output, fragments bool) {
	b.box("moov", func() {
		length := uint64(0)
		for _, o := range streams {
			if !fragments && o.started {
				length = max(length, uint64(fromTime(toTime(max(o.end, 0), o.scale), movieScale)))
			}
		}
		b.box("mvhd", func() {
			b.u32(1 << 24)
			b.u64(0)
			b.u64(0)
			b.u32(movieScale)
			b.u64(length)
			b.u32(0x10000)
			b.u16(0x100)
			b.zero(10)
			b.matrix(0, 0, 0)
			b.zero(24)
			b.u32(uint32(len(streams) + 1))
		})
		for i, o := range streams {
			b.track(o, i, fragments)
		}
		if fragments {
			b.box("mvex", func() {
				for i := range streams {
					b.box("trex", func() { b.u32(0, uint32(i+1), 1, 0, 0, 0) })
				}
			})
		}
	})
}

func (b *boxes) track(o *output, i int, fragments bool) {
	length := int64(0) // of the presentation
	if !fragments && o.started {
		length = fromTime(toTime(max(o.end-max(o.first, 0), 0), o.scale), movieScale)
	}
	// The presentation starts with the first frame at its PTS, or in the middle
	// of the media if there are frames before zero.
	delay, from := int64(0), int64(0)
	if o.started {
		delay = fromTime(toTime(max(o.first, 0), o.scale), movieScale)
		from = max(o.first, 0) - o.base
	}
	b.box("trak", func() {
		b.box("tkhd", func() {
			b.u32(1<<24 | 3)
			b.u64(0)
			b.u64(0)
			b.u32(uint32(i+1), 0)
			b.u64(uint64(length + delay))
			b.zero(12)
			if o.Video() {
				b.u16(0, 0)
			} else {
				b.u16(0x100, 0)
			}
			b.matrix(o.Rotation, uint32(o.Width), uint32(o.Height))
			b.u32(uint32(o.Width)<<16, uint32(o.Height)<<16)
		})
		if delay != 0 || from != 0 {
			b.box("edts", func() {
				b.box("elst", func() {
					b.u32(1 << 24)
					if delay > 0 {
						b.u32(2)
						b.u64(uint64(delay))
						b.u64(math.MaxUint64)
						b.u32(0x10000)
					} else {
						b.u32(1)
					}
					b.u64(uint64(length))
					b.u64(uint64(from))
					b.u32(0x10000)
				})
			})
		}
		b.box("mdia", func() {
			b.box("mdhd", func() {
				b.u32(1 << 24)
				b.u64(0)
				b.u64(0)
				b.u32(o.scale)
				if fragments {
					b.u64(0)
				} else {
					b.u64(uint64(o.next - o.base))
				}
				b.u16(0x55C4, 0)
			})
			b.box("hdlr", func() {
				b.u32(0, 0)
				if o.Video() {
					b.text("vide")
				} else {
					b.text("soun")
				}
				b.zero(13)
			})
			b.box("minf", func() {
				if o.Video() {
					b.box("vmhd", func() { b.u32(1, 0, 0) })
				} else {
					b.box("smhd", func() { b.u32(0, 0) })
				}
				b.box("dinf", func() {
					b.box("dref", func() {
						b.u32(0, 1)
						b.box("url ", func() { b.u32(1) })
					})
				})
				b.box("stbl", func() { b.tables(o) })
			})
		})
	})
}

func (b *boxes) tables(o *output) {
	b.box("stsd", func() {
		b.u32(0, 1)
		d, _ := o.description()
		*b = append(*b, d...)
	})
	b.box("stts", func() {
		b.u32(0, uint32(len(o.times)))
		for _, e := range o.times {
			b.u32(e.n, uint32(e.v))
		}
	})
	if o.hasOffset {
		b.box("ctts", func() {
			b.u32(0, uint32(len(o.offsets)))
			for _, e := range o.offsets {
				b.u32(e.n, uint32(e.v))
			}
		})
	}
	if len(o.keys) < len(o.sizes) {
		b.box("stss", func() {
			b.u32(0, uint32(len(o.keys)))
			b.u32(o.keys...)
		})
	}
	b.box("stsc", func() {
		at := len(*b)
		b.u32(0, 0)
		n := uint32(0)
		for i, c := range o.chunks {
			if i == 0 || c.n != o.chunks[i-1].n {
				b.u32(uint32(i+1), c.n, 1)
				n++
			}
		}
		binary.BigEndian.PutUint32((*b)[at+4:], n)
	})
	b.box("stsz", func() {
		b.u32(0, 0, uint32(len(o.sizes)))
		b.u32(o.sizes...)
	})
	if n := len(o.chunks); n > 0 && o.chunks[n-1].at > math.MaxUint32 {
		b.box("co64", func() {
			b.u32(0, uint32(n))
			for _, c := range o.chunks {
				b.u64(uint64(c.at))
			}
		})
	} else {
		b.box("stco", func() {
			b.u32(0, uint32(n))
			for _, c := range o.chunks {
				b.u32(uint32(c.at))
			}
		})
	}
}

// description returns the sample entry of a stream.
func (o *output) description() ([]byte, error) {
	b := &boxes{}
	kinds := map[vid.Codec][2]string{
		vid.H264: {"avc1", "avcC"}, vid.H265: {"hvc1", "hvcC"}, vid.VP8: {"vp08", "vpcC"},
		vid.VP9: {"vp09", "vpcC"}, vid.AV1: {"av01", "av1C"},
		vid.AAC: {"mp4a", "esds"}, vid.MP3: {"mp4a", "esds"}, vid.Opus: {"Opus", "dOps"},
	}
	k, ok := kinds[o.Codec]
	if !ok {
		return nil, broken("cannot store the codec %q", o.Codec)
	}
	if len(o.Config) == 0 && o.Codec != vid.MP3 || o.Codec == vid.H264 && o.Config[0] != 1 {
		return nil, broken("the stream with codec %q needs a Config", o.Codec)
	}
	if o.Video() != (k[1] != "esds" && k[1] != "dOps") {
		return nil, broken("codec %q does not fit the stream", o.Codec)
	}
	b.box(k[0], func() {
		b.zero(6)
		b.u16(1)
		if o.Video() {
			b.zero(16)
			b.u16(uint16(o.Width), uint16(o.Height))
			b.u32(0x480000, 0x480000, 0)
			b.u16(1)
			b.zero(32)
			b.u16(24, 0xFFFF)
		} else {
			b.zero(8)
			b.u16(uint16(o.Channels), 16, 0, 0)
			b.u32(uint32(o.SampleRate&0xFFFF) << 16)
		}
		b.box(k[1], func() {
			switch k[1] {
			case "vpcC":
				b.u32(1 << 24)
			case "esds":
				b.u32(0)
				b.elementary(o)
				return
			}
			*b = append(*b, o.Config...)
		})
	})
	return *b, nil
}

// elementary writes an ES_Descriptor.
func (b *boxes) elementary(o *output) {
	head := func(tag byte, n int) { b.u8(tag, byte(n>>21)|128, byte(n>>14)|128, byte(n>>7)|128, byte(n)&127) }
	n := len(o.Config)
	kind := byte(0x40)
	if o.Codec == vid.MP3 {
		kind = 0x6B
	}
	extra := 0
	if n > 0 {
		extra = 5 + n
	}
	head(3, 3+5+13+extra+5+1)
	b.u16(0)
	b.u8(0)
	head(4, 13+extra)
	b.u8(kind, 0x15)
	b.zero(11)
	if n > 0 {
		head(5, n)
		*b = append(*b, o.Config...)
	}
	head(6, 1)
	b.u8(2)
}
