// Package mp4 reads and writes MP4 files, including fragmented ones, and
// reads QuickTime files with the same structure.
//
// It moves packets and does not look inside them: a codec package such as h264
// decodes them. Streams that this module has no codec for, such as audio, pass
// through unchanged.
package mp4

import (
	"encoding/binary"
	"fmt"
	"io"
	"math/bits"
	"time"

	"github.com/notnil/vid"
)

func broken(format string, args ...any) error {
	return &vid.FormatError{Format: "mp4", Reason: fmt.Sprintf(format, args...)}
}

// cursor reads big-endian fields. After the end it returns zeros and sets bad.
type cursor struct {
	b   []byte
	bad bool
}

func (c *cursor) take(n int) []byte {
	if n < 0 || n > len(c.b) {
		c.bad = true
		c.b = nil
		return make([]byte, min(max(n, 0), 64))
	}
	p := c.b[:n:n]
	c.b = c.b[n:]
	return p
}

func (c *cursor) skip(n int) { c.take(n) }
func (c *cursor) u8() int    { return int(c.take(1)[0]) }
func (c *cursor) u16() int   { return int(binary.BigEndian.Uint16(c.take(2))) }
func (c *cursor) u32() uint32 {
	return binary.BigEndian.Uint32(c.take(4))
}
func (c *cursor) u64() uint64 { return binary.BigEndian.Uint64(c.take(8)) }

// wide reads 64 bits in version 1 of a box and 32 bits in version 0.
func (c *cursor) wide(version int) uint64 {
	if version == 1 {
		return c.u64()
	}
	return uint64(c.u32())
}

// full reads the version and flags of a box.
func (c *cursor) full() (version int, flags uint32) {
	v := c.u32()
	return int(v >> 24), v & 0xFFFFFF
}

// children calls f for the boxes in b. A box that claims to be longer than b
// ends with it.
func children(b []byte, f func(kind string, body []byte) error) error {
	for len(b) >= 8 {
		size := uint64(binary.BigEndian.Uint32(b))
		kind := string(b[4:8])
		head := uint64(8)
		if size == 1 && len(b) >= 16 {
			size, head = binary.BigEndian.Uint64(b[8:]), 16
		}
		if size == 0 || size > uint64(len(b)) {
			size = uint64(len(b))
		}
		if size < head {
			return broken("size of box %q", kind)
		}
		if err := f(kind, b[head:size:size]); err != nil {
			return err
		}
		b = b[size:]
	}
	return nil
}

// boxHead is the start of a box in the file.
type boxHead struct {
	kind string
	body int64 // offset of the content
	size int64 // of the content, or -1 if the box lasts until the end
}

func readHead(r io.Reader, at int64) (h boxHead, err error) {
	var b [16]byte
	if _, err := io.ReadFull(r, b[:8]); err != nil {
		if err == io.ErrUnexpectedEOF {
			err = io.EOF
		}
		return h, err
	}
	size := int64(binary.BigEndian.Uint32(b[:]))
	h = boxHead{kind: string(b[4:8]), body: at + 8, size: size - 8}
	switch size {
	case 0:
		h.size = -1
		return h, nil
	case 1:
		if _, err := io.ReadFull(r, b[8:]); err != nil {
			return h, io.EOF
		}
		h.body += 8
		h.size = int64(binary.BigEndian.Uint64(b[8:])) - 16
	}
	if h.size < 0 || h.body+h.size < h.body {
		return h, broken("size of box %q", h.kind)
	}
	return h, nil
}

// toTime converts from units of 1/scale seconds.
func toTime(v int64, scale uint32) time.Duration {
	if scale == 0 {
		return 0
	}
	neg := v < 0
	if neg {
		v = -v
	}
	hi, lo := bits.Mul64(uint64(v), uint64(time.Second))
	if hi >= uint64(scale) {
		return 0 // does not fit
	}
	q, _ := bits.Div64(hi, lo, uint64(scale))
	d := time.Duration(q &^ (1 << 63))
	if neg {
		return -d
	}
	return d
}

// fromTime is the inverse of toTime. It rounds to the nearest unit.
func fromTime(t time.Duration, scale uint32) int64 {
	neg := t < 0
	if neg {
		t = -t
	}
	hi, lo := bits.Mul64(uint64(t), uint64(scale))
	lo, carry := bits.Add64(lo, uint64(time.Second/2), 0)
	q, _ := bits.Div64((hi+carry)%uint64(time.Second), lo, uint64(time.Second))
	if neg {
		return -int64(q)
	}
	return int64(q)
}
