package webm

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"strings"
	"time"

	"github.com/notnil/vid"
)

// Limits of a cluster. It also ends before each key frame of the first video
// stream, so that players can start there.
const (
	clusterTime = 5 * time.Second
	clusterSize = 5 << 20
)

type output struct {
	vid.Stream
	delay  time.Duration
	length time.Duration // of all packets so far, or -1 if they differ
	field  int64         // where the header has space for it
}

// Writer writes packets to a file. It implements vid.Muxer.
//
// Write the packets of all streams in the order in which they should be
// stored, which is best by DTS. Times are rounded to milliseconds. If the
// first packet has a negative time, all are moved so that it starts at zero.
type Writer struct {
	w    io.Writer
	seek io.WriteSeeker // nil if the output is a stream
	err  error

	streams []output
	main    int
	start   int64    // of the file
	pos     int64    // relative to start
	segment int64    // where its content starts
	places  [3]int64 // of the information, tracks and cues, in the segment
	length  int64    // where the duration is

	begun  bool
	shift  time.Duration
	open   bool  // there is a cluster
	base   int64 // its time, in milliseconds
	buf    []byte
	head   []byte
	cues   []byte
	marked bool // the cluster has to go to the cues
	end    time.Duration
}

// NewWriter returns a writer for a file with an index, at its end. Close
// writes it. The file is WebM if that allows the codecs, and Matroska
// otherwise.
func NewWriter(w io.WriteSeeker, streams ...vid.Stream) (*Writer, error) {
	start, err := w.Seek(0, io.SeekCurrent)
	if err != nil {
		return nil, err
	}
	return newWriter(&Writer{w: w, seek: w, start: start}, streams)
}

// NewStreamWriter returns a writer that never goes back, so that w can be a
// network connection, and passes on each packet at once. The result has no
// duration and no index.
func NewStreamWriter(w io.Writer, streams ...vid.Stream) (*Writer, error) {
	return newWriter(&Writer{w: w}, streams)
}

func newWriter(x *Writer, streams []vid.Stream) (*Writer, error) {
	if len(streams) == 0 || len(streams) > 126 {
		return nil, errors.New("webm: the number of streams must be from 1 to 126")
	}
	kind := "webm"
	x.main = -1
	var tracks []byte
	for i, s := range streams {
		if x.main < 0 && s.Video() {
			x.main = i
		}
		name := ""
		for n, c := range codecs {
			if c == s.Codec {
				name = n
			}
		}
		if n := string(s.Codec); strings.HasPrefix(n, "V_") || strings.HasPrefix(n, "A_") {
			name = n // from another file
		}
		if name == "" || s.Video() != (name[0] == 'V') {
			return nil, fmt.Errorf("webm: cannot store a stream of codec %q: %w", s.Codec, vid.ErrUnsupported)
		}
		config := s.Config
		switch s.Codec {
		case vid.VP8, vid.VP9:
			config = nil // what MP4 files have is not for WebM, and nothing is needed
		case vid.H264, vid.H265, vid.AAC, vid.AV1, vid.Opus:
			if len(config) == 0 {
				return nil, fmt.Errorf("webm: a stream of codec %q has no configuration", s.Codec)
			}
		}
		o := output{Stream: s}
		if s.Codec == vid.Opus {
			if config = swapOpus(config, false); config == nil {
				return nil, errors.New("webm: the configuration of an Opus stream is too short")
			}
			o.delay = time.Duration(binary.LittleEndian.Uint16(config[10:])) * time.Second / 48000
		}
		switch name {
		case "V_VP8", "V_VP9", "V_AV1", "A_OPUS", "A_VORBIS":
		default:
			kind = "matroska"
		}
		t := appendNumber(nil, idNumber, uint64(i+1))
		t = appendNumber(t, idUID, uint64(i+1))
		t = appendNumber(t, idLacing, 0)
		t = appendBytes(t, idCodec, name)
		if len(config) > 0 {
			t = appendBytes(t, idPrivate, config)
		}
		if s.Video() {
			t = appendNumber(t, idType, 1)
			v := appendNumber(nil, idWidth, uint64(s.Width))
			v = appendNumber(v, idHeight, uint64(s.Height))
			if s.Rotation != 0 {
				roll := float64((540-s.Rotation%360)%360 - 180)
				v = appendBytes(v, idProjection, appendFloat(appendNumber(nil, idProjectionType, 0), idRoll, roll))
			}
			t = appendBytes(t, idVideo, v)
		} else {
			t = appendNumber(t, idType, 2)
			a := appendFloat(nil, idFrequency, float64(s.SampleRate))
			a = appendNumber(a, idChannels, uint64(max(s.Channels, 1)))
			t = appendBytes(t, idAudio, a)
			if s.Codec == vid.Opus {
				t = appendNumber(t, idCodecDelay, uint64(o.delay))
				t = appendNumber(t, idPreRoll, 80e6)
			}
		}
		if x.seek != nil {
			t = appendBytes(t, idVoid, make([]byte, lengthField-2))
		}
		tracks = appendBytes(tracks, idTrack, t)
		o.field = int64(len(tracks) - lengthField)
		x.streams = append(x.streams, o)
	}
	x.main = max(x.main, 0)

	h := appendNumber(nil, idVersion, 1)
	h = appendNumber(h, idReadVersion, 1)
	h = appendNumber(h, idMaxID, 4)
	h = appendNumber(h, idMaxSize, 8)
	h = appendBytes(h, idDocType, kind)
	h = appendNumber(h, idDocVersion, 4)
	h = appendNumber(h, idDocReadVersion, 2)
	b := appendBytes(nil, idHeader, h)
	b = appendSize8(appendID(b, idSegment), unknownSize)
	x.segment = int64(len(b))
	if x.seek != nil {
		b = appendBytes(b, idVoid, make([]byte, seekSpace-2))
	}
	x.places[0] = int64(len(b)) - x.segment
	info := appendNumber(nil, idScale, 1e6)
	info = appendBytes(info, idMuxer, "github.com/notnil/vid")
	info = appendBytes(info, idApp, "github.com/notnil/vid")
	if x.seek != nil {
		info = appendFloat(info, idDuration, 0)
	}
	b = appendBytes(b, idInfo, info)
	x.length = int64(len(b)) - 8
	x.places[1] = int64(len(b)) - x.segment
	b = appendBytes(b, idTracks, tracks)
	for i := range x.streams {
		x.streams[i].field += int64(len(b) - len(tracks))
	}
	x.write(b)
	return x, x.err
}

const (
	lengthField = 8  // bytes for the duration of frames
	seekSpace   = 96 // bytes for the table of parts
)

func (x *Writer) write(b []byte) {
	if x.err == nil {
		_, x.err = x.w.Write(b)
		x.pos += int64(len(b))
	}
}

var errClosed = errors.New("webm: the writer is closed")

func round(t time.Duration) int64 { return int64(t.Round(time.Millisecond) / time.Millisecond) }

// Write adds a packet.
func (x *Writer) Write(p vid.Packet) error {
	if x.err != nil {
		return x.err
	}
	if p.Stream < 0 || p.Stream >= len(x.streams) {
		return errors.New("webm: a packet belongs to no stream")
	}
	s := &x.streams[p.Stream]
	pts := p.PTS + s.delay
	if !x.begun {
		x.begun = true
		x.shift = max(0, -min(pts, p.DTS+s.delay))
	}
	pts += x.shift
	t := round(pts)
	if t < 0 {
		return errors.New("webm: a packet has a time before the start")
	}
	if p.Duration != s.length {
		if s.length == 0 {
			s.length = p.Duration
		} else if d := p.Duration - s.length; d > time.Microsecond || d < -time.Microsecond {
			s.length = -1
		}
	}
	x.end = max(x.end, pts+p.Duration-s.delay)

	key := p.Key && p.Stream == x.main
	rel := t - x.base
	if !x.open || rel != int64(int16(rel)) || rel >= int64(clusterTime/time.Millisecond) || len(x.buf) >= clusterSize || key && x.streams[x.main].Video() {
		x.finish()
		x.open, x.base, rel, x.marked = true, t, 0, key
		if x.seek == nil {
			b := appendSize8(appendID(x.head[:0], idCluster), unknownSize)
			x.head = appendNumber(b, idTime, uint64(t))
			x.write(x.head)
		} else {
			x.buf = appendNumber(x.buf[:0], idTime, uint64(t))
		}
	}
	flags := byte(0)
	if p.Key {
		flags = 0x80
	}
	if s.Codec == vid.VP8 && len(p.Data) > 0 && p.Data[0]>>4&1 == 0 {
		flags |= 8 // not shown
	}
	b := appendSize(appendID(x.head[:0], idSimpleBlock), len(p.Data)+4)
	x.head = append(b, 0x80|byte(p.Stream+1), byte(rel>>8), byte(rel), flags)
	if x.seek == nil {
		x.write(x.head)
		x.write(p.Data)
	} else {
		x.buf = append(append(x.buf, x.head...), p.Data...)
	}
	return x.err
}

// finish writes the cluster, if there is one.
func (x *Writer) finish() {
	if !x.open || x.seek == nil {
		return
	}
	if x.marked {
		c := appendNumber(nil, idCueTrack, uint64(x.main+1))
		c = appendNumber(c, idCueCluster, uint64(x.pos-x.segment))
		x.cues = appendBytes(x.cues, idCue, appendBytes(appendNumber(nil, idCueTime, uint64(x.base)), idCuePositions, c))
	}
	x.head = appendSize(appendID(x.head[:0], idCluster), len(x.buf))
	x.write(x.head)
	x.write(x.buf)
	x.open = false
}

// Close writes the index. It does not close the underlying writer.
func (x *Writer) Close() error {
	if x.err != nil {
		if x.err == errClosed {
			return nil
		}
		return x.err
	}
	x.finish()
	if x.seek != nil {
		x.complete()
	}
	if x.err != nil {
		return x.err
	}
	x.err = errClosed
	return nil
}

func (x *Writer) complete() {
	x.places[2] = x.pos - x.segment
	if len(x.cues) > 0 {
		x.write(appendBytes(nil, idCues, x.cues))
	}
	end := x.pos
	patch := func(at int64, b []byte) {
		if x.err == nil {
			if _, x.err = x.seek.Seek(x.start+at, io.SeekStart); x.err == nil {
				x.write(b)
			}
		}
	}
	patch(x.segment-8, appendSize8(nil, end-x.segment))
	var s []byte
	for i, id := range [3]uint32{idInfo, idTracks, idCues} {
		if id == idCues && len(x.cues) == 0 {
			continue
		}
		s = appendBytes(s, idSeek, appendNumber(appendBytes(nil, idSeekID, appendID(nil, id)), idSeekPosition, uint64(x.places[i])))
	}
	s = appendBytes(nil, idSeekHead, s)
	patch(x.segment, appendBytes(s, idVoid, make([]byte, seekSpace-2-len(s))))
	patch(x.length, binary.BigEndian.AppendUint64(nil, math.Float64bits(float64(x.end)/1e6)))
	for _, s := range x.streams {
		if s.length > 0 && s.length < 1<<32 {
			b := append(appendID(nil, idDefaultDuration), 0x84)
			patch(s.field, binary.BigEndian.AppendUint32(b, uint32(s.length)))
		}
	}
	if x.err == nil {
		_, x.err = x.seek.Seek(x.start+end, io.SeekStart)
	}
}
