// Package webm reads and writes WebM and Matroska files.
//
// It moves packets and does not look inside them: a codec package such as vp9
// decodes them. Streams that this module has no codec for, such as audio, pass
// through unchanged.
package webm

import (
	"bufio"
	"bytes"
	"compress/zlib"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"slices"
	"time"

	"github.com/notnil/vid"
)

func init() {
	vid.RegisterContainer("webm", func(head []byte) bool { return bytes.HasPrefix(head, []byte{0x1A, 0x45, 0xDF, 0xA3}) },
		func(r io.ReadSeeker) (vid.Demuxer, error) { return NewReader(r) })
}

// codecs are the names of codecs in files.
var codecs = map[string]vid.Codec{
	"V_MPEG4/ISO/AVC": vid.H264, "V_MPEGH/ISO/HEVC": vid.H265, "V_VP8": vid.VP8, "V_VP9": vid.VP9, "V_AV1": vid.AV1,
	"A_AAC": vid.AAC, "A_OPUS": vid.Opus, "A_MPEG/L3": vid.MP3,
}

type track struct {
	number   uint64
	index    int
	length   time.Duration // of a frame, if all are the same
	delay    time.Duration
	prefix   []byte // that has been taken off all frames
	deflated bool
	err      error // why it cannot be read
}

type cue struct {
	time    int64
	cluster int64
}

// Reader returns the packets of a file in the order in which they are stored.
// It implements vid.Demuxer.
//
// Files do not say when to decode a frame. For H.264 and H.265 the reader looks
// ahead by some packets to find a DTS that works; for others it is the PTS.
type Reader struct {
	r   io.ReadSeeker
	b   *bufio.Reader
	pos int64

	streams []vid.Stream
	tracks  []*track
	scale   int64 // nanoseconds for each unit of time
	length  float64

	segment, end int64            // where the content of the segment starts and ends
	first        int64            // the first cluster
	where        map[uint32]int64 // positions from the seek head
	cues         []cue
	hasCues      bool

	time  int64 // of the cluster
	block []byte
	group []byte
	ready []vid.Packet // the other frames of a block

	reorder *reorder
}

// NewReader reads the headers of a file.
func NewReader(r io.ReadSeeker) (*Reader, error) {
	x := &Reader{r: r, b: bufio.NewReaderSize(r, 1<<16), scale: 1e6, where: map[uint32]int64{}}
	var err error
	if x.pos, err = r.Seek(0, io.SeekCurrent); err != nil {
		return nil, err
	}
	id, size, err := x.next()
	if err != nil {
		return nil, noEOF(err)
	}
	if id != idHeader || size < 0 || size > 1<<16 {
		return nil, broken("no EBML header")
	}
	head, err := x.body(nil, size)
	if err != nil {
		return nil, err
	}
	kind := "matroska"
	if err := each(head, func(id uint32, b []byte) error {
		switch id {
		case idDocType:
			kind = text(b)
		case idReadVersion, idDocReadVersion:
			if v := number(b); id == idReadVersion && v > 1 || v > 4 {
				return fmt.Errorf("webm: version %d: %w", v, vid.ErrUnsupported)
			}
		}
		return nil
	}); err != nil {
		return nil, err
	}
	if kind != "webm" && kind != "matroska" {
		return nil, broken("the document is of type " + kind)
	}
	for id != idSegment {
		if id, size, err = x.next(); err != nil {
			return nil, noEOF(err)
		}
		if id != idSegment {
			if err := x.skip(size); err != nil {
				return nil, err
			}
		}
	}
	x.segment = x.pos
	if size >= 0 {
		x.end = x.pos + size
	}
	if err := x.head(); err != nil {
		return nil, err
	}
	for i := range x.streams {
		s := &x.streams[i]
		if d := x.length * float64(x.scale); d > 0 && d < math.MaxInt64/2 {
			s.Duration = time.Duration(d)
		}
		if s.Codec == vid.H264 || s.Codec == vid.H265 {
			x.reorder = &reorder{streams: make([]order, len(x.streams))}
		}
	}
	if x.reorder != nil {
		for i, s := range x.streams {
			x.reorder.streams[i].on = s.Codec == vid.H264 || s.Codec == vid.H265
		}
	}
	return x, nil
}

// head reads what comes before the first cluster, and the tracks.
func (x *Reader) head() error {
	for {
		at := x.pos
		id, size, err := x.next()
		if err == io.EOF && x.tracks != nil {
			x.first = at
			return x.seek(at)
		}
		if err != nil {
			return noEOF(err)
		}
		if id == idCluster {
			x.first = at
			if x.tracks == nil {
				p, ok := x.where[idTracks]
				if !ok {
					return broken("no tracks")
				}
				if err := x.at(p, idTracks); err != nil {
					return err
				}
			}
			return x.seek(at)
		}
		switch id {
		case idSeekHead, idInfo, idTracks, idCues:
			if err := x.part(id, size); err != nil {
				return err
			}
		default:
			if err := x.skip(size); err != nil {
				return err
			}
		}
	}
}

// at reads an element at a position.
func (x *Reader) at(pos int64, want uint32) error {
	if err := x.seek(pos); err != nil {
		return err
	}
	id, size, err := x.next()
	if err != nil {
		return noEOF(err)
	}
	if id != want {
		return broken("the index points to something else")
	}
	return x.part(id, size)
}

// part reads one of the elements that are kept in memory.
func (x *Reader) part(id uint32, size int64) error {
	if size < 0 || size > 1<<28 {
		return broken("a header has no size, or is too large")
	}
	b, err := x.body(nil, size)
	if err != nil {
		return err
	}
	switch id {
	case idSeekHead:
		return each(b, func(id uint32, b []byte) error {
			if id != idSeek {
				return nil
			}
			var what uint32
			var pos uint64
			err := each(b, func(id uint32, b []byte) error {
				switch id {
				case idSeekID:
					what = uint32(number(b))
				case idSeekPosition:
					pos = number(b)
				}
				return nil
			})
			if _, ok := x.where[what]; !ok && pos < 1<<62 {
				x.where[what] = x.segment + int64(pos)
			}
			return err
		})
	case idInfo:
		return each(b, func(id uint32, b []byte) error {
			switch id {
			case idScale:
				if v := number(b); v > 0 && v < 1<<40 {
					x.scale = int64(v)
				}
			case idDuration:
				x.length = float(b)
			}
			return nil
		})
	case idTracks:
		return each(b, func(id uint32, b []byte) error {
			if id == idTrack {
				return x.track(b)
			}
			return nil
		})
	case idCues:
		x.hasCues = true
		return each(b, x.cue)
	}
	return nil
}

func (x *Reader) cue(id uint32, b []byte) error {
	if id != idCue {
		return nil
	}
	c := cue{cluster: -1}
	main := x.main()
	err := each(b, func(id uint32, b []byte) error {
		switch id {
		case idCueTime:
			c.time = int64(min(number(b), 1<<62))
		case idCuePositions:
			var of, at uint64
			err := each(b, func(id uint32, b []byte) error {
				switch id {
				case idCueTrack:
					of = number(b)
				case idCueCluster:
					at = number(b)
				}
				return nil
			})
			if err != nil {
				return err
			}
			// Tracks may come after the cues, so that main is nil.
			if (main == nil || of == main.number) && at < 1<<62 {
				c.cluster = x.segment + int64(at)
			}
		}
		return nil
	})
	if c.cluster >= 0 {
		x.cues = append(x.cues, c)
	}
	return err
}

// main is the track that seeking goes by: the first one with video.
func (x *Reader) main() *track {
	for _, k := range x.tracks {
		if x.streams[k.index].Video() {
			return k
		}
	}
	if len(x.tracks) > 0 {
		return x.tracks[0]
	}
	return nil
}

func (x *Reader) track(b []byte) error {
	k := &track{index: len(x.streams)}
	var s vid.Stream
	var kind uint64
	var name string
	unsupported := func(what string) {
		k.err = fmt.Errorf("webm: %s: %w", what, vid.ErrUnsupported)
	}
	err := each(b, func(id uint32, b []byte) error {
		switch id {
		case idNumber:
			k.number = number(b)
		case idType:
			kind = number(b)
		case idCodec:
			name = text(b)
		case idPrivate:
			s.Config = b
		case idDefaultDuration:
			k.length = time.Duration(min(number(b), 1<<62))
		case idCodecDelay:
			k.delay = time.Duration(min(number(b), 1<<40))
		case idVideo:
			return each(b, func(id uint32, b []byte) error {
				switch id {
				case idWidth:
					s.Width = int(min(number(b), 1<<30))
				case idHeight:
					s.Height = int(min(number(b), 1<<30))
				case idProjection:
					return each(b, func(id uint32, b []byte) error {
						if v := float(b); id == idRoll && math.Abs(v) <= 360 {
							// It counts counterclockwise.
							s.Rotation = (int(math.Round(-v/90))*90 + 720) % 360
						}
						return nil
					})
				}
				return nil
			})
		case idAudio:
			s.SampleRate, s.Channels = 8000, 1
			return each(b, func(id uint32, b []byte) error {
				switch id {
				case idFrequency:
					s.SampleRate = int(min(max(float(b), 0), 1<<30))
				case idChannels:
					s.Channels = int(min(number(b), 1<<16))
				}
				return nil
			})
		case idEncodings:
			n := 0
			return each(b, func(id uint32, b []byte) error {
				if id != idEncoding {
					return nil
				}
				if n++; n > 1 {
					unsupported("frames that are compressed twice")
				}
				scope := uint64(1)
				return each(b, func(id uint32, b []byte) error {
					switch id {
					case idEncodingScope:
						if scope = number(b); scope != 1 {
							unsupported("compressed headers")
						}
					case idEncodingType:
						if number(b) != 0 {
							unsupported("encryption")
						}
					case idCompression:
						algorithm, settings := uint64(0), []byte(nil)
						err := each(b, func(id uint32, b []byte) error {
							switch id {
							case idAlgorithm:
								algorithm = number(b)
							case idSettings:
								settings = b
							}
							return nil
						})
						switch algorithm {
						case 0:
							k.deflated = true
						case 3:
							k.prefix = settings
						default:
							unsupported(fmt.Sprintf("compression %d", algorithm))
						}
						return err
					}
					return nil
				})
			})
		}
		return nil
	})
	if err != nil {
		return err
	}
	if kind != 1 && kind != 2 {
		return nil // subtitles and such
	}
	if kind == 1 && !s.Video() {
		return broken("a video track has no size")
	}
	if kind == 1 {
		s.SampleRate, s.Channels = 0, 0
	} else {
		s.Width, s.Height = 0, 0
	}
	var ok bool
	if s.Codec, ok = codecs[name]; !ok {
		s.Codec = vid.Codec(name)
	}
	switch s.Codec {
	case vid.Opus:
		s.Config = swapOpus(s.Config, true)
	case vid.VP8, vid.VP9:
		s.Config = nil // not in the form of MP4, and it holds nothing of use
	}
	x.streams = append(x.streams, s)
	x.tracks = append(x.tracks, k)
	return nil
}

// swapOpus converts between the header of an Ogg file, which Matroska uses,
// and the box in an MP4 file, which is the form of Stream.Config. The numbers
// have another byte order.
func swapOpus(b []byte, fromOgg bool) []byte {
	const magic = "OpusHead"
	if fromOgg {
		if len(b) < 19 || string(b[:8]) != magic {
			return nil
		}
		b = b[8:]
	} else if len(b) < 11 {
		return nil
	}
	out := slices.Clone(b)
	le, be := binary.LittleEndian, binary.BigEndian
	out[0] = 0
	if fromOgg {
		be.PutUint16(out[2:], le.Uint16(b[2:]))
		be.PutUint32(out[4:], le.Uint32(b[4:]))
		be.PutUint16(out[8:], le.Uint16(b[8:]))
		return out
	}
	out[0] = 1
	le.PutUint16(out[2:], be.Uint16(b[2:]))
	le.PutUint32(out[4:], be.Uint32(b[4:]))
	le.PutUint16(out[8:], be.Uint16(b[8:]))
	return append([]byte(magic), out...)
}

// next reads the head of an element. The size is -1 if it is not known. At the
// end of the file it returns io.EOF.
func (x *Reader) next() (id uint32, size int64, err error) {
	b, err := x.b.Peek(12)
	if len(b) == 0 {
		return 0, 0, err
	}
	v, n := vint(b, true)
	if n == 0 || n > 4 {
		if len(b) < 4 {
			return 0, 0, io.ErrUnexpectedEOF
		}
		return 0, 0, broken("no element where one should be")
	}
	s, m := vint(b[n:], false)
	if m == 0 {
		if len(b) < 12 {
			return 0, 0, io.ErrUnexpectedEOF
		}
		return 0, 0, broken("an element has no size")
	}
	x.b.Discard(n + m)
	x.pos += int64(n + m)
	if s == 1<<(7*m)-1 {
		return uint32(v), -1, nil
	}
	return uint32(v), int64(s), nil
}

// body reads n bytes into the memory of b.
func (x *Reader) body(b []byte, n int64) ([]byte, error) {
	b = b[:0]
	// Grow along with the data, as the size may be wrong.
	for int64(len(b)) < n {
		k := min(n-int64(len(b)), max(int64(cap(b)-len(b)), int64(len(b)), 1<<12))
		at := len(b)
		b = slices.Grow(b, int(k))[:at+int(k)]
		m, err := io.ReadFull(x.b, b[at:])
		x.pos += int64(m)
		if err != nil {
			return nil, noEOF(err)
		}
	}
	return b, nil
}

func (x *Reader) skip(n int64) error {
	if n < 0 {
		return broken("an element has no size")
	}
	if n <= int64(x.b.Buffered()) {
		x.b.Discard(int(n))
		x.pos += n
		return nil
	}
	if n > math.MaxInt64-x.pos {
		return io.ErrUnexpectedEOF
	}
	return x.seek(x.pos + n)
}

func (x *Reader) seek(pos int64) error {
	if _, err := x.r.Seek(pos, io.SeekStart); err != nil {
		return err
	}
	x.b.Reset(x.r)
	x.pos = pos
	return nil
}

// Streams describes the video and audio streams of the file. The index in the
// slice is the Stream of a packet.
func (x *Reader) Streams() []vid.Stream { return x.streams }

// Next returns the next packet of any stream.
func (x *Reader) Next() (vid.Packet, error) {
	if x.reorder != nil {
		return x.reorder.next(x.read)
	}
	return x.read()
}

// read returns the next packet without a DTS.
func (x *Reader) read() (vid.Packet, error) {
	for len(x.ready) == 0 {
		b, group, _, err := x.nextBlock(true)
		if err != nil {
			return vid.Packet{}, err
		}
		if err := x.frames(b, group); err != nil {
			return vid.Packet{}, err
		}
	}
	p := x.ready[0]
	x.ready = x.ready[1:]
	return p, nil
}

// blockInfo is what surrounds a block in a group.
type blockInfo struct {
	simple bool
	key    bool
	length int64 // -1 if it is not known
}

// nextBlock finds the next block and returns its position. It returns only the
// first bytes unless all is set.
func (x *Reader) nextBlock(all bool) (b []byte, g blockInfo, at int64, err error) {
	for {
		at = x.pos
		if x.end > 0 && at >= x.end {
			return nil, g, at, io.EOF
		}
		id, size, err := x.next()
		if err != nil {
			return nil, g, at, err
		}
		if size > 1<<30 && (id == idSimpleBlock || id == idBlockGroup || id == idTime) {
			return nil, g, at, broken("a block is too large")
		}
		switch id {
		case idCluster:
			x.time = 0
		case idTime:
			if x.block, err = x.body(x.block, size); err != nil {
				return nil, g, at, err
			}
			x.time = int64(min(number(x.block), 1<<62))
		case idSimpleBlock:
			n := size
			if !all {
				n = min(n, 16)
			}
			if x.block, err = x.body(x.block, n); err != nil {
				return nil, g, at, err
			}
			if err := x.skip(size - n); err != nil {
				return nil, g, at, err
			}
			return x.block, blockInfo{simple: true, length: -1}, at, nil
		case idBlockGroup:
			if x.group, err = x.body(x.group, size); err != nil {
				return nil, g, at, err
			}
			g = blockInfo{key: true, length: -1}
			var b []byte
			if err := each(x.group, func(id uint32, v []byte) error {
				switch id {
				case idBlock:
					b = v
				case idBlockDuration:
					g.length = int64(min(number(v), 1<<62))
				case idReference:
					g.key = false
				}
				return nil
			}); err != nil {
				return nil, g, at, err
			}
			if b != nil {
				return b, g, at, nil
			}
		case idSegment:
			// Another one after the first.
		default:
			if err := x.skip(size); err != nil {
				return nil, g, at, err
			}
		}
	}
}

// blockHead splits the start of a block.
func (x *Reader) blockHead(b []byte, g *blockInfo) (k *track, pts time.Duration, flags byte, rest []byte, err error) {
	v, n := vint(b, false)
	if n == 0 || len(b) < n+3 {
		return nil, 0, 0, nil, broken("a block is too short")
	}
	flags = b[n+2]
	if g.simple {
		g.key = flags&0x80 != 0
	}
	for _, t := range x.tracks {
		if t.number == v {
			k = t
			break
		}
	}
	if k == nil {
		return nil, 0, 0, nil, nil
	}
	t := x.time + int64(int16(binary.BigEndian.Uint16(b[n:])))
	if t > math.MaxInt64/2/x.scale || t < -math.MaxInt64/2/x.scale {
		return nil, 0, 0, nil, broken("a time is out of range")
	}
	return k, time.Duration(t*x.scale) - k.delay, flags, b[n+3:], nil
}

// frames splits a block into packets.
func (x *Reader) frames(b []byte, g blockInfo) error {
	k, pts, flags, b, err := x.blockHead(b, &g)
	if err != nil || k == nil {
		return err
	}
	if k.err != nil {
		return k.err
	}
	parts, err := unlace(b, flags>>1&3)
	if err != nil {
		return err
	}
	length := k.length
	if g.length >= 0 && g.length < math.MaxInt64/2/x.scale {
		length = time.Duration(g.length * x.scale / int64(len(parts)))
	}
	x.ready = x.ready[:0]
	for i, data := range parts {
		if k.deflated {
			z, err := zlib.NewReader(bytes.NewReader(data))
			if err != nil {
				return broken("a frame is not compressed as it should be")
			}
			if data, err = io.ReadAll(io.LimitReader(z, 1<<28)); err != nil {
				return broken("a frame is not compressed as it should be")
			}
		} else if len(k.prefix) > 0 {
			data = append(slices.Clip(k.prefix), data...)
		}
		t := pts + time.Duration(i)*length
		x.ready = append(x.ready, vid.Packet{Stream: k.index, Data: data, PTS: t, DTS: t, Duration: length, Key: g.key})
	}
	return nil
}

// unlace splits a block with several frames.
func unlace(b []byte, kind byte) ([][]byte, error) {
	if kind == 0 {
		return [][]byte{b}, nil
	}
	bad := broken("the frames of a block have wrong sizes")
	if len(b) == 0 {
		return nil, bad
	}
	n := int(b[0]) + 1
	b = b[1:]
	sizes := make([]int, n)
	switch kind {
	case 2: // all are the same
		if len(b)%n != 0 {
			return nil, bad
		}
		for i := range sizes {
			sizes[i] = len(b) / n
		}
	case 1:
		for i := range n - 1 {
			for {
				if len(b) == 0 {
					return nil, bad
				}
				c := b[0]
				b = b[1:]
				sizes[i] += int(c)
				if c != 255 {
					break
				}
			}
		}
	case 3:
		for i := range n - 1 {
			v, m := vint(b, false)
			if m == 0 || v > 1<<40 {
				return nil, bad
			}
			b = b[m:]
			sizes[i] = int(v)
			if i > 0 { // the difference to the one before
				sizes[i] = sizes[i-1] + int(v) - (1<<(7*m-1) - 1)
			}
		}
	}
	out := make([][]byte, n)
	for i, s := range sizes {
		if i == n-1 {
			s = len(b)
		}
		if s < 0 || s > len(b) {
			return nil, bad
		}
		out[i], b = b[:s:s], b[s:]
	}
	return out, nil
}

// Seek moves to the last key frame of the first video stream that is shown at
// or before t. If there is none, it moves to the start. The packets of other
// streams are those stored after this frame. Flush decoders after it.
func (x *Reader) Seek(t time.Duration) error {
	x.ready = nil
	if x.reorder != nil {
		x.reorder.reset()
	}
	main := x.main()
	if main == nil {
		return x.seek(x.first)
	}
	if !x.hasCues {
		x.hasCues = true
		if p, ok := x.where[idCues]; ok {
			if x.at(p, idCues) != nil {
				x.cues = nil // do without
			}
		}
	}
	from := x.first
	for _, c := range x.cues {
		if c.time <= int64((t+main.delay)/time.Duration(x.scale)) && c.cluster > from {
			from = c.cluster
		}
	}
	found, err := x.find(main, from, t)
	if !found && from != x.first && err == nil {
		found, err = x.find(main, x.first, t)
	}
	if err != nil {
		return err
	}
	if !found {
		x.time = 0
		return x.seek(x.first)
	}
	return nil
}

// find looks for the key frame from the position of a cluster on.
func (x *Reader) find(k *track, from int64, t time.Duration) (bool, error) {
	if err := x.seek(from); err != nil {
		return false, err
	}
	x.time = 0
	best, cluster := int64(-1), int64(0)
	for {
		b, g, at, err := x.nextBlock(false)
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			break
		}
		if err != nil {
			return false, err
		}
		of, pts, _, _, err := x.blockHead(b, &g)
		if err != nil {
			return false, err
		}
		if of != k || !g.key {
			// Some time later there cannot be a frame before t.
			if of != nil && pts > t+10*time.Second {
				break
			}
			continue
		}
		if pts > t {
			break
		}
		best, cluster = at, x.time
	}
	if best < 0 {
		return false, nil
	}
	x.time = cluster
	return true, x.seek(best)
}
