// Package mpegts reads MPEG transport streams, as they come from broadcasters
// and cameras, and in the segments of HTTP Live Streaming.
//
// Packets have the same form as those of MP4 files, so they can be written to
// one without changes: H.264 and H.265 with lengths instead of start codes, and
// AAC without headers. Streams with other codecs than these and MP3 are left
// out.
package mpegts

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"time"

	"github.com/notnil/vid"
)

func broken(format string, args ...any) error {
	return &vid.FormatError{Format: "mpegts", Reason: fmt.Sprintf(format, args...)}
}

func init() {
	vid.RegisterContainer("mpegts", func(b []byte) bool {
		// The next packet is out of sight, so look at the flags too: the first
		// packet has no error, and has a payload or an adaptation field.
		for _, at := range []int{0, 4} {
			if len(b) >= at+4 && b[at] == sync && b[at+1]&0x80 == 0 && b[at+3]&0x30 != 0 {
				return at == 0 || len(b) >= 8 && b[0] != sync
			}
		}
		return false
	}, func(r io.ReadSeeker) (vid.Demuxer, error) { return NewReader(r) })
}

const (
	sync = 0x47
	size = 188

	clock    = 90000
	timeBits = 33

	// longest is the largest frame to accept, and more than any that is allowed.
	longest = 64 << 20
)

// Reader returns the packets of the first program of a transport stream. It
// implements vid.Demuxer.
type Reader struct {
	r       *bufio.Reader
	unit    int // bytes for each packet
	before  int // of these, bytes before the packet
	read    int64
	program int // PID of the program map, or -1
	tables  map[int]*section
	pids    map[int]*track
	all     []*track // in the order of the program map
	tracks  []*track // those in Streams
	streams []vid.Stream
	start   int64 // in units of the clock
	last    int64 // the latest time, to undo the wrap of the counter
	timed   bool
	ready   []vid.Packet
	mapped  bool
	opened  bool
	end     error
}

// NewReader reads until it knows all streams, up to 8 MB.
func NewReader(r io.Reader) (*Reader, error) { return NewReaderSize(r, 8<<20) }

// NewReaderSize is NewReader with another limit for how much it reads.
func NewReaderSize(r io.Reader, probe int64) (*Reader, error) {
	x := &Reader{r: bufio.NewReaderSize(r, 1<<16), program: -1, tables: map[int]*section{}, pids: map[int]*track{}}
	if err := x.detect(); err != nil {
		return nil, err
	}
	for x.end == nil && x.read < probe && !x.known() {
		x.step()
	}
	if x.end != nil && x.end != io.EOF {
		return nil, x.end
	}
	for _, t := range x.all {
		if t.known {
			t.index = len(x.streams)
			x.tracks = append(x.tracks, t)
			x.streams = append(x.streams, t.stream)
		}
	}
	if len(x.streams) == 0 {
		if !x.mapped {
			return nil, broken("no program")
		}
		return nil, fmt.Errorf("mpegts: %w: no stream with a known codec", vid.ErrUnsupported)
	}
	first := true
	early := func(p *packet) {
		if first || p.pts < x.start {
			first, x.start = false, p.pts
		}
	}
	for _, t := range x.tracks {
		for i := range t.waiting {
			early(&t.waiting[i])
		}
		if t.held != nil {
			early(t.held)
		}
	}
	x.all = x.tracks
	for pid, t := range x.pids {
		if !t.known {
			delete(x.pids, pid) // it would only take memory
		}
	}
	x.opened = true
	x.release()
	return x, nil
}

// Streams describes the streams. The index in the slice is the Stream of a
// packet. Their Duration is not known.
func (x *Reader) Streams() []vid.Stream { return x.streams }

// Start is the time in the stream that is zero in the packets: the lowest PTS at
// the start of the stream. Add it to compare times with another stream.
func (x *Reader) Start() time.Duration { return toTime(x.start) }

// Next returns the next packet, or io.EOF after the last one. Its data stays
// valid.
//
// Damage is not an error: packets with it are returned as far as they are there,
// or left out.
func (x *Reader) Next() (vid.Packet, error) {
	for len(x.ready) == 0 {
		if x.end != nil {
			return vid.Packet{}, x.end
		}
		x.step()
	}
	p := x.ready[0]
	x.ready[0] = vid.Packet{}
	x.ready = x.ready[1:]
	return p, nil
}

func toTime(v int64) time.Duration {
	return time.Duration(v/clock)*time.Second + time.Duration((v%clock)*int64(time.Second)/clock)
}

// detect finds the first packet, and how far apart they are.
func (x *Reader) detect() error {
	b, err := x.r.Peek(1 << 15)
	if len(b) == 0 && err != io.EOF {
		return err
	}
	for i := range min(len(b), 1<<14) {
		if b[i] != sync {
			continue
		}
		for _, n := range []int{size, 192, 204} {
			good := 0
			at := i
			for ; at < len(b) && b[at] == sync; at += n {
				good++
			}
			if good < 5 && (at < len(b) || good == 0) {
				continue
			}
			x.unit = n
			if n == 192 && i >= 4 {
				x.before, i = 4, i-4
			}
			_, err := x.r.Discard(i)
			return err
		}
	}
	return broken("no packets")
}

// step handles a packet of the transport stream.
func (x *Reader) step() {
	b, err := x.r.Peek(x.unit)
	if len(b) < x.before+size {
		if err == nil {
			err = io.EOF
		}
		x.end = err
		for _, t := range x.all {
			t.finish()
		}
		x.release()
		return
	}
	p := b[x.before:][:size]
	if p[0] != sync {
		// Look for the next packet.
		b, _ := x.r.Peek(x.unit + x.before + 1)
		i := bytes.IndexByte(b[min(x.before+1, len(b)):], sync)
		n := i + 1
		if i < 0 {
			n = min(x.unit, len(b))
		}
		x.r.Discard(n)
		x.read += int64(n)
		return
	}
	x.packet(p)
	// The last packet may lack what comes after it.
	n, _ := x.r.Discard(min(x.unit, len(b)))
	x.read += int64(n)
	if x.opened {
		x.release()
	}
}

func (x *Reader) packet(p []byte) {
	if p[1]&0x80 != 0 || p[3]&0xC0 != 0 {
		return // damaged or encrypted
	}
	pid := int(p[1]&31)<<8 | int(p[2])
	begins := p[1]&0x40 != 0
	counter := p[3] & 15
	body := p[4:]
	if p[3]&0x20 != 0 {
		n := int(body[0])
		if n+1 > len(body) {
			return
		}
		body = body[n+1:]
	}
	if p[3]&0x10 == 0 {
		return
	}
	if t := x.pids[pid]; t != nil {
		if t.counted && counter == t.counter {
			return // sent twice
		}
		if t.counted && counter != (t.counter+1)&15 {
			t.gap()
		}
		t.counted, t.counter = true, counter
		t.packet(body, begins)
		return
	}
	if pid != 0 && pid != x.program {
		return
	}
	s := x.tables[pid]
	if s == nil {
		s = &section{}
		x.tables[pid] = s
	}
	s.add(body, begins, func(b []byte) {
		if pid == 0 {
			x.programs(b)
		} else {
			x.streamsOf(b)
		}
	})
}

// section collects a table, which can take several packets.
type section struct {
	b    []byte
	open bool
}

func (s *section) add(p []byte, begins bool, done func(b []byte)) {
	if begins {
		n := int(p0(p))
		if n+1 > len(p) {
			s.open = false
			return
		}
		if s.open {
			s.b = append(s.b, p[1:1+n]...)
			s.finish(done)
		}
		s.open, s.b = true, append(s.b[:0], p[1+n:]...)
	} else if s.open {
		s.b = append(s.b, p...)
	}
	s.finish(done)
}

func p0(p []byte) byte {
	if len(p) == 0 {
		return 255
	}
	return p[0]
}

// finish calls done for the tables that are complete.
func (s *section) finish(done func(b []byte)) {
	for s.open && len(s.b) >= 3 {
		if s.b[0] == 255 { // the rest is empty
			s.open = false
			return
		}
		n := 3 + int(s.b[1]&15)<<8 + int(s.b[2])
		if len(s.b) < n {
			return
		}
		if b := s.b[:n]; n >= 12 && b[1]&0x80 != 0 && b[5]&1 != 0 && checksum(b) == 0 {
			done(b[:n-4])
		}
		s.b = append(s.b[:0], s.b[n:]...)
	}
}

func checksum(b []byte) uint32 {
	c := ^uint32(0)
	for _, v := range b {
		c ^= uint32(v) << 24
		for range 8 {
			c = c<<1 ^ 0x04C11DB7&-(c>>31)
		}
	}
	return c
}

// programs reads the program association table.
func (x *Reader) programs(b []byte) {
	if b[0] != 0 || x.program >= 0 {
		return
	}
	for b = b[8:]; len(b) >= 4; b = b[4:] {
		if number := binary.BigEndian.Uint16(b); number != 0 {
			x.program = int(binary.BigEndian.Uint16(b[2:]) & 0x1FFF)
			return
		}
	}
}

// streamsOf reads the program map table.
func (x *Reader) streamsOf(b []byte) {
	if b[0] != 2 || x.mapped || len(b) < 12 {
		return
	}
	n := int(b[10]&15)<<8 | int(b[11])
	if 12+n > len(b) {
		return
	}
	x.mapped = true
	for b = b[12+n:]; len(b) >= 5; {
		kind, pid := b[0], int(b[1]&31)<<8|int(b[2])
		n := min(int(b[3]&15)<<8|int(b[4]), len(b)-5)
		b = b[5+n:]
		var c vid.Codec
		switch kind {
		case 0x1B:
			c = vid.H264
		case 0x24:
			c = vid.H265
		case 0x0F:
			c = vid.AAC
		case 0x03, 0x04:
			c = vid.MP3
		default:
			continue
		}
		if pid == 0 || pid == x.program || x.pids[pid] != nil {
			continue
		}
		t := &track{x: x}
		t.stream.Codec = c
		x.pids[pid] = t
		x.all = append(x.all, t)
	}
}

// known reports if all streams can be described.
func (x *Reader) known() bool {
	for _, t := range x.pids {
		if !t.known {
			return false
		}
	}
	return x.mapped
}

// release moves finished packets to where Next takes them from.
func (x *Reader) release() {
	for _, t := range x.tracks {
		for _, p := range t.waiting {
			q := vid.Packet{Stream: t.index, Data: p.data, Key: p.key}
			q.PTS, q.DTS = toTime(p.pts-x.start)+p.more, toTime(p.dts-x.start)+p.more
			q.Duration = p.length
			x.ready = append(x.ready, q)
		}
		t.waiting = t.waiting[:0]
	}
}

// time undoes the wrap of a time with 33 bits.
func (x *Reader) time(v int64) int64 {
	if !x.timed {
		x.timed, x.last = true, v
		return v
	}
	const half = 1 << (timeBits - 1)
	d := (v - x.last) & (1<<timeBits - 1)
	if d >= half {
		d -= 1 << timeBits
	}
	v = x.last + d
	x.last = max(x.last, v)
	return v
}
