package h264

import (
	"bufio"
	"bytes"
	"io"
	"time"

	"github.com/notnil/vid"
)

func init() {
	vid.RegisterContainer("h264", func(b []byte) bool {
		for _, start := range [][]byte{{0, 0, 0, 1}, {0, 0, 1}} {
			if bytes.HasPrefix(b, start) && len(b) > len(start) {
				k := b[len(start)] & 0x9F
				return k == nalSPS || k == nalAUD || k == nalSEI
			}
		}
		return false
	}, func(r io.ReadSeeker) (vid.Demuxer, error) { return NewReader(r) })
}

// Reader splits a raw stream with start codes, such as a .264 file, into
// packets of one picture each. It implements vid.Demuxer.
//
// Such streams have no times. Packets are spaced by the frame duration in the
// stream, or by 40 ms if there is none, in decoding order.
type Reader struct {
	r       *bufio.Reader
	buf     []byte // what has been read and not returned
	at      int    // start of the part of buf that has not been scanned
	eof     bool
	headers *Decoder
	last    *slice
	time    time.Duration
	step    time.Duration
	stream  vid.Stream
	drop    int // bytes of buf that the last packet took
}

// NewReader returns a reader. It reads up to the first picture.
func NewReader(r io.Reader) (*Reader, error) {
	d, err := NewDecoder(nil, nil)
	if err != nil {
		return nil, err
	}
	x := &Reader{r: bufio.NewReaderSize(r, 1<<16), headers: d, stream: vid.Stream{Codec: vid.H264}}
	for {
		start, end, ok, err := x.unit()
		if err != nil {
			return nil, err
		}
		if !ok {
			return nil, broken("no pictures in the stream")
		}
		nal := x.buf[start:end]
		if k := nal[0] & 31; k == nalSPS || k == nalPPS {
			d.nal(nal)
		} else if k == nalSlice || k == nalIDR || k == nalPartA {
			if s := x.header(nal); s != nil {
				x.stream.Width, x.stream.Height = s.sps.crop.Dx(), s.sps.crop.Dy()
				if x.step = s.sps.timing; x.step <= 0 {
					x.step = 40 * time.Millisecond
				}
				break
			}
		}
		x.at = end
	}
	x.at, x.last = 0, nil
	return x, nil
}

// header parses the header of a slice.
func (x *Reader) header(nal []byte) *slice {
	data := unescape(nil, nal[1:min(len(nal), 512)])
	if x.headers.loadPPS(data) != nil {
		return nil
	}
	s, _ := x.headers.parseSlice(int(nal[0]&31), int(nal[0]>>5&3), data)
	return s
}

// unit finds the next NAL unit after at.
func (x *Reader) unit() (start, end int, ok bool, err error) {
	from := x.at
	start = -1
	for {
		if start < 0 {
			if i := bytes.Index(x.buf[from:], []byte{0, 0, 1}); i >= 0 {
				start = from + i + 3
				from = start
				continue
			}
			from = max(x.at, len(x.buf)-2)
		} else {
			if i := bytes.Index(x.buf[from:], []byte{0, 0, 1}); i >= 0 {
				end = from + i
				if end > start && x.buf[end-1] == 0 {
					end-- // part of the next start code
				}
				if end > start {
					return start, end, true, nil
				}
				start = from + i + 3
				from = start
				continue
			}
			from = max(start, len(x.buf)-2)
		}
		if x.eof {
			if start < 0 || start == len(x.buf) {
				return 0, 0, false, nil
			}
			return start, len(x.buf), true, nil
		}
		n := len(x.buf)
		x.buf = append(x.buf, make([]byte, 1<<16)...)
		m, err := io.ReadFull(x.r, x.buf[n:])
		x.buf = x.buf[:n+m]
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			x.eof = true
		} else if err != nil {
			return 0, 0, false, err
		}
	}
}

// Streams describes the only stream.
func (x *Reader) Streams() []vid.Stream { return []vid.Stream{x.stream} }

// Next returns the next picture with the parameter sets before it.
func (x *Reader) Next() (vid.Packet, error) {
	if x.drop > 0 {
		x.buf = x.buf[:copy(x.buf, x.buf[x.drop:])]
		x.drop = 0
	}
	x.at = 0
	x.last = nil
	key := false
	cut := -1 // before what belongs to the next picture
	for {
		start, end, ok, err := x.unit()
		if err != nil {
			return vid.Packet{}, err
		}
		if !ok {
			if len(x.buf) == 0 || x.last == nil {
				return vid.Packet{}, io.EOF
			}
			cut = len(x.buf)
			break
		}
		nal := x.buf[start:end]
		code := start - 3
		if code > 0 && x.buf[code-1] == 0 {
			code--
		}
		switch k := nal[0] & 31; k {
		case nalSlice, nalIDR, nalPartA:
			s := x.header(nal)
			if s == nil {
				break
			}
			if x.last != nil && s.starts(x.last) {
				if cut < 0 {
					cut = code
				}
			} else {
				cut = -1
			}
			x.last = s
			key = key || k == nalIDR && cut < 0
		case nalPartB, nalPartC:
		default:
			if x.last != nil && cut < 0 {
				cut = code
			}
			if (k == nalSPS || k == nalPPS) && x.last == nil {
				x.headers.nal(nal)
			}
		}
		if cut >= 0 && x.last != nil && (nal[0]&31 <= nalIDR || nal[0]&31 >= nalSEI && nal[0]&31 <= nalAUD) {
			break
		}
		x.at = end
	}
	x.drop = cut
	p := vid.Packet{Data: x.buf[:cut], PTS: x.time, DTS: x.time, Duration: x.step, Key: key}
	x.time += x.step
	return p, nil
}
