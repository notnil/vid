package h265

import (
	"bufio"
	"bytes"
	"io"
	"time"

	"github.com/notnil/vid"
)

func init() {
	vid.RegisterContainer("h265", func(b []byte) bool {
		for _, start := range [][]byte{{0, 0, 0, 1}, {0, 0, 1}} {
			if bytes.HasPrefix(b, start) && len(b) > len(start)+1 {
				// The first unit is of layer 0 and sublayer 0.
				k := b[len(start)] >> 1
				return b[len(start)]&0x81 == 0 && b[len(start)+1] == 1 && k >= nalVPS && k <= nalSEI
			}
		}
		return false
	}, func(r io.ReadSeeker) (vid.Demuxer, error) { return NewReader(r) })
}

// Reader splits a raw stream with start codes, such as a .265 file, into
// packets of one picture each. It implements vid.Demuxer.
//
// Such streams have no times. Packets are spaced by the frame duration in the
// stream, or by 40 ms if there is none, in decoding order.
type Reader struct {
	r      *bufio.Reader
	buf    []byte // what has been read and not returned
	at     int    // start of the part of buf that has not been scanned
	eof    bool
	time   time.Duration
	step   time.Duration
	stream vid.Stream
	drop   int // bytes of buf that the last packet took
}

// NewReader returns a reader. It reads up to the first picture.
func NewReader(r io.Reader) (*Reader, error) {
	d, err := NewDecoder(nil, nil)
	if err != nil {
		return nil, err
	}
	x := &Reader{r: bufio.NewReaderSize(r, 1<<16), stream: vid.Stream{Codec: vid.H265}}
	for {
		start, end, ok, err := x.unit()
		if err != nil {
			return nil, err
		}
		if !ok {
			return nil, broken("no pictures in the stream")
		}
		nal := x.buf[start:end]
		if k := nal[0] >> 1 & 63; k == nalSPS || k == nalPPS {
			d.nal(nal)
		} else if coded(nal) {
			if s := d.header(nal); s != nil {
				x.stream.Width, x.stream.Height = s.crop.Dx(), s.crop.Dy()
				if x.step = s.timing; x.step <= 0 {
					x.step = 40 * time.Millisecond
				}
				break
			}
		}
		x.at = end
	}
	x.at = 0
	return x, nil
}

// coded reports if a NAL unit is a slice of the base layer.
func coded(nal []byte) bool {
	k := nal[0] >> 1 & 63
	return len(nal) > 2 && nal[0]&1 == 0 && nal[1]>>3 == 0 && (k <= nalRASL || k >= nalBLA && k <= nalCRA)
}

// header returns the sequence parameters of a slice.
func (d *Decoder) header(nal []byte) *sps {
	data := unescape(nil, nal[2:min(len(nal), 64)])
	kind := int(nal[0] >> 1 & 63)
	if d.loadPPS(data, kind) != nil {
		return nil
	}
	r := bitReader{b: data}
	r.bit()
	if intraPicture(kind) {
		r.bit()
	}
	if p := d.pps[r.upTo(63)]; p != nil {
		return p.sps
	}
	return nil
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
	key, found := false, false
	cut := -1 // before what belongs to the next picture
	for {
		start, end, ok, err := x.unit()
		if err != nil {
			return vid.Packet{}, err
		}
		if !ok {
			if !found {
				return vid.Packet{}, io.EOF
			}
			cut = len(x.buf)
			break
		}
		nal := x.buf[start:end]
		k := int(nal[0] >> 1 & 63)
		begins := k >= nalVPS && k <= nalAUD || k == nalSEI || k >= 41 && k <= 44 || k >= 48 && k <= 55
		if coded(nal) {
			begins = nal[2]&0x80 != 0
		}
		if found && begins {
			cut = start - 3
			if cut > 0 && x.buf[cut-1] == 0 {
				cut--
			}
			break
		}
		if coded(nal) {
			key = key || !found && intraPicture(k)
			found = true
		}
		x.at = end
	}
	x.drop = cut
	p := vid.Packet{Data: x.buf[:cut], PTS: x.time, DTS: x.time, Duration: x.step, Key: key}
	x.time += x.step
	return p, nil
}
