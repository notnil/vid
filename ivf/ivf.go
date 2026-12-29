// Package ivf reads and writes IVF files, a simple container for a stream of
// VP8, VP9 or AV1 that codec tools use.
package ivf

import (
	"encoding/binary"
	"io"
	"time"

	"github.com/notnil/vid"
)

func init() {
	vid.RegisterContainer("ivf", func(head []byte) bool { return len(head) >= 4 && string(head[:4]) == "DKIF" },
		func(r io.ReadSeeker) (vid.Demuxer, error) { return NewReader(r) })
}

func broken(reason string) error { return &vid.FormatError{Format: "ivf", Reason: reason} }

var codecs = map[string]vid.Codec{"VP80": vid.VP8, "VP90": vid.VP9, "AV01": vid.AV1}

// Reader splits an IVF file into packets. It implements vid.Demuxer.
type Reader struct {
	r        io.Reader
	stream   vid.Stream
	num, den uint32 // units of time per second
	buf      []byte
}

// NewReader reads the header of a file.
func NewReader(r io.Reader) (*Reader, error) {
	var h [32]byte
	if _, err := io.ReadFull(r, h[:]); err != nil {
		return nil, noEOF(err)
	}
	le := binary.LittleEndian
	size := int64(le.Uint16(h[6:]))
	if string(h[:4]) != "DKIF" || size < 32 {
		return nil, broken("bad header")
	}
	if _, err := io.CopyN(io.Discard, r, size-32); err != nil {
		return nil, noEOF(err)
	}
	c, ok := codecs[string(h[8:12])]
	if !ok {
		c = vid.Codec(h[8:12])
	}
	x := &Reader{r: r, num: le.Uint32(h[16:]), den: le.Uint32(h[20:])}
	if x.num == 0 || x.den == 0 {
		x.num, x.den = 30, 1
	}
	x.stream = vid.Stream{Codec: c, Width: int(le.Uint16(h[12:])), Height: int(le.Uint16(h[14:]))}
	x.stream.Duration = x.time(uint64(le.Uint32(h[24:])))
	return x, nil
}

func noEOF(err error) error {
	if err == io.EOF {
		return io.ErrUnexpectedEOF
	}
	return err
}

func (x *Reader) time(v uint64) time.Duration {
	return time.Duration(float64(v) * float64(x.den) / float64(x.num) * float64(time.Second))
}

// Streams returns the stream of the file.
func (x *Reader) Streams() []vid.Stream { return []vid.Stream{x.stream} }

// Next returns the next frame, or io.EOF after the last one.
func (x *Reader) Next() (vid.Packet, error) {
	var h [12]byte
	if _, err := io.ReadFull(x.r, h[:]); err != nil {
		return vid.Packet{}, err
	}
	size := binary.LittleEndian.Uint32(h[:])
	if size > 1<<30 {
		return vid.Packet{}, broken("frame is too large")
	}
	n := int(size)
	// Grow along with the data, as the size may be wrong.
	x.buf = x.buf[:0]
	for len(x.buf) < n {
		k := min(n-len(x.buf), max(len(x.buf), 1<<16))
		at := len(x.buf)
		x.buf = append(x.buf, make([]byte, k)...)
		if _, err := io.ReadFull(x.r, x.buf[at:]); err != nil {
			return vid.Packet{}, noEOF(err)
		}
	}
	t := x.time(binary.LittleEndian.Uint64(h[4:]))
	p := vid.Packet{Data: x.buf, PTS: t, DTS: t, Duration: x.time(1)}
	if n > 0 {
		switch x.stream.Codec {
		case vid.VP8:
			p.Key = x.buf[0]&1 == 0
		case vid.VP9:
			p.Key = keyVP9(x.buf)
		}
	}
	return p, nil
}

// keyVP9 reports if a VP9 packet begins with a key frame.
func keyVP9(b []byte) bool {
	v := int(b[0])
	if v>>6 != 2 {
		return false
	}
	at := 3
	if v>>4&3 == 3 { // profile 3 has another bit
		at--
	}
	return v>>at&1 == 0 && v>>(at-1)&1 == 0
}

// Writer writes an IVF file. It implements vid.Muxer.
type Writer struct {
	w      io.Writer
	s      vid.Stream
	num    uint32
	den    uint32
	frames uint32
	buf    []byte
}

// NewWriter returns a writer for a stream with a number of units of time per
// second, such as the frame rate, given as a fraction.
func NewWriter(w io.Writer, s vid.Stream, num, den int) (*Writer, error) {
	if s.Width <= 0 || s.Height <= 0 || s.Width > 65535 || s.Height > 65535 || num <= 0 || den <= 0 {
		return nil, broken("size or rate out of range")
	}
	name := ""
	for k, c := range codecs {
		if c == s.Codec {
			name = k
		}
	}
	if name == "" {
		return nil, broken("no code for " + string(s.Codec))
	}
	x := &Writer{w: w, s: s, num: uint32(num), den: uint32(den)}
	_, err := w.Write(x.header(name))
	return x, err
}

func (x *Writer) header(name string) []byte {
	le := binary.LittleEndian
	h := append(make([]byte, 0, 32), "DKIF\x00\x00\x20\x00"...)
	h = append(h, name...)
	h = le.AppendUint16(h, uint16(x.s.Width))
	h = le.AppendUint16(h, uint16(x.s.Height))
	h = le.AppendUint32(h, x.num)
	h = le.AppendUint32(h, x.den)
	h = le.AppendUint32(h, x.frames)
	return le.AppendUint32(h, 0)
}

// Write adds a packet.
func (x *Writer) Write(p vid.Packet) error {
	t := p.PTS.Seconds() * float64(x.num) / float64(x.den)
	var mark []byte
	if x.s.Codec == vid.AV1 && (len(p.Data) == 0 || p.Data[0]>>3&15 != 2) {
		mark = []byte{0x12, 0} // what begins each packet here, but not in other files
	}
	x.buf = binary.LittleEndian.AppendUint32(x.buf[:0], uint32(len(mark)+len(p.Data)))
	x.buf = binary.LittleEndian.AppendUint64(x.buf, uint64(max(t+0.5, 0)))
	x.buf = append(append(x.buf, mark...), p.Data...)
	x.frames++
	_, err := x.w.Write(x.buf)
	return err
}

// Close completes the file. It notes the number of frames if the writer
// underneath can seek.
func (x *Writer) Close() error {
	s, ok := x.w.(io.WriteSeeker)
	if !ok {
		return nil
	}
	if _, err := s.Seek(24, io.SeekStart); err != nil {
		return nil // such as a pipe
	}
	if _, err := s.Write(binary.LittleEndian.AppendUint32(nil, x.frames)); err != nil {
		return err
	}
	_, err := s.Seek(0, io.SeekEnd)
	return err
}
