// Package nal turns H.264 and H.265 streams with start codes into the form that
// MP4 files have, with a configuration record and lengths.
package nal

import (
	"bytes"
	"encoding/binary"
	"math/bits"
)

// Next returns the first NAL unit in b, which has start codes, and what comes
// after it. The unit is empty at the end.
func Next(b []byte) (unit, rest []byte) {
	for {
		i := bytes.Index(b, []byte{0, 0, 1})
		if i < 0 {
			return nil, nil
		}
		b = b[i+3:]
		end := bytes.Index(b, []byte{0, 0, 1})
		if end < 0 {
			end = len(b)
		}
		// Zeros at the end belong to the next start code, or to nothing.
		if unit = bytes.TrimRight(b[:end], "\x00"); len(unit) > 0 {
			return unit, b[end:]
		}
		b = b[end:]
	}
}

// Append adds a unit to b with its length in four bytes.
func Append(b, unit []byte) []byte {
	b = binary.BigEndian.AppendUint32(b, uint32(len(unit)))
	return append(b, unit...)
}

// Payload returns up to n bytes of a unit, without the bytes that keep start
// codes from appearing in it.
func Payload(unit []byte, n int) []byte {
	out := make([]byte, 0, min(n, len(unit)))
	zeros := 0
	for _, v := range unit {
		if len(out) >= n {
			break
		}
		if zeros >= 2 && v == 3 {
			zeros = 0
			continue
		}
		if zeros++; v != 0 {
			zeros = 0
		}
		out = append(out, v)
	}
	return out
}

// reader reads bits. After the end it returns zeros and sets over.
type reader struct {
	b    []byte
	pos  int
	over bool
}

func (r *reader) bits(n int) (v uint32) {
	for range n {
		v <<= 1
		if i := r.pos >> 3; i < len(r.b) {
			v |= uint32(r.b[i]>>(7-r.pos&7)) & 1
		} else {
			r.over = true
		}
		r.pos++
	}
	return v
}

func (r *reader) flag() bool { return r.bits(1) != 0 }

func (r *reader) ue() uint32 {
	n := 0
	for !r.flag() {
		if n++; n > 31 || r.over {
			r.over = true
			return 0
		}
	}
	return 1<<n - 1 + r.bits(n)
}

func (r *reader) se() int32 {
	v := r.ue()
	if v&1 != 0 {
		return int32(v>>1) + 1
	}
	return -int32(v >> 1)
}

// Info is what a sequence parameter set says about the pictures.
type Info struct {
	Width, Height int
	chroma        int
	depth         [2]int
	layers        int // H.265: the number of temporal layers
	nested        bool
}

func (i *Info) crop(r *reader, w, h, ux, uy int) bool {
	if r.flag() {
		var c [4]int
		for k := range c {
			c[k] = int(min(r.ue(), 1<<16))
		}
		w -= (c[0] + c[1]) * ux
		h -= (c[2] + c[3]) * uy
	}
	i.Width, i.Height = w, h
	return !r.over && w > 0 && h > 0 && w <= 1<<16 && h <= 1<<16
}

// ParseH264 reads a sequence parameter set.
func ParseH264(unit []byte) (i Info, ok bool) {
	if len(unit) < 4 {
		return i, false
	}
	r := &reader{b: Payload(unit[1:], 1<<12)}
	profile := r.bits(8)
	r.bits(16)
	r.ue()
	i.chroma, i.depth = 1, [2]int{8, 8}
	separate := false
	switch profile {
	case 100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135:
		i.chroma = int(min(r.ue(), 4))
		if i.chroma == 3 {
			separate = r.flag()
		}
		i.depth = [2]int{8 + int(min(r.ue(), 8)), 8 + int(min(r.ue(), 8))}
		if i.chroma > 3 || max(i.depth[0], i.depth[1]) > 14 {
			return i, false
		}
		r.flag()
		if r.flag() {
			lists := 8
			if i.chroma == 3 {
				lists = 12
			}
			for l := range lists {
				if !r.flag() {
					continue
				}
				n := 16
				if l >= 6 {
					n = 64
				}
				last, next := int32(8), int32(8)
				for range n {
					if next != 0 {
						next = (last + r.se()) & 255
					}
					if next != 0 {
						last = next
					}
				}
			}
		}
	}
	r.ue()
	switch r.ue() {
	case 0:
		r.ue()
	case 1:
		r.flag()
		r.se()
		r.se()
		n := r.ue()
		if n > 255 {
			return i, false
		}
		for range n {
			r.se()
		}
	}
	r.ue()
	r.flag()
	w, h := int(min(r.ue(), 1<<12)+1)*16, int(min(r.ue(), 1<<12)+1)*16
	frames := r.flag()
	uy := 1
	if !frames {
		r.flag()
		h, uy = 2*h, 2
	}
	r.flag()
	ux := 1
	if !separate && (i.chroma == 1 || i.chroma == 2) {
		ux = 2
	}
	if i.chroma == 1 {
		uy *= 2
	}
	return i, i.crop(r, w, h, ux, uy)
}

// ParseH265 reads a sequence parameter set.
func ParseH265(unit []byte) (i Info, ok bool) {
	if len(unit) < 16 {
		return i, false
	}
	r := &reader{b: Payload(unit[2:], 1<<12)}
	r.bits(4)
	n := int(r.bits(3))
	i.layers, i.nested = n+1, r.flag()
	r.pos += 96
	if n > 0 {
		skip := 0
		for range n {
			if r.flag() {
				skip += 88
			}
			if r.flag() {
				skip += 8
			}
		}
		r.pos += 2*(8-n) + skip
	}
	r.ue()
	i.chroma = int(min(r.ue(), 4))
	if i.chroma > 3 {
		return i, false
	}
	separate := i.chroma == 3 && r.flag()
	w, h := int(min(r.ue(), 1<<17)), int(min(r.ue(), 1<<17))
	ux, uy := 1, 1
	if !separate && (i.chroma == 1 || i.chroma == 2) {
		ux = 2
	}
	if i.chroma == 1 {
		uy = 2
	}
	if !i.crop(r, w, h, ux, uy) {
		return i, false
	}
	i.depth = [2]int{8 + int(min(r.ue(), 9)), 8 + int(min(r.ue(), 9))}
	return i, !r.over && max(i.depth[0], i.depth[1]) <= 16
}

// ConfigH264 returns the AVCDecoderConfigurationRecord for parameter sets.
func (i Info) ConfigH264(sps, pps []byte) []byte {
	b := []byte{1, sps[1], sps[2], sps[3], 0xFF, 0xE1}
	add := func(set []byte) {
		b = binary.BigEndian.AppendUint16(b, uint16(len(set)))
		b = append(b, set...)
	}
	add(sps)
	b = append(b, 1)
	add(pps)
	switch sps[1] {
	case 66, 77, 88:
	default:
		b = append(b, 0xFC|byte(i.chroma), 0xF8|byte(i.depth[0]-8), 0xF8|byte(i.depth[1]-8), 0)
	}
	return b
}

// ConfigH265 returns the HEVCDecoderConfigurationRecord for parameter sets.
func (i Info) ConfigH265(vps, sps, pps []byte) []byte {
	b := append([]byte{1}, Payload(sps[2:], 13)[1:]...)
	nested := byte(0)
	if i.nested {
		nested = 1
	}
	b = append(b, 0xF0, 0, 0xFC, 0xFC|byte(i.chroma), 0xF8|byte(i.depth[0]-8), 0xF8|byte(i.depth[1]-8), 0, 0,
		byte(i.layers)<<3|nested<<2|3, 3)
	for k, set := range [][]byte{vps, sps, pps} {
		b = append(b, 0x80|byte(32+k), 0, 1)
		b = binary.BigEndian.AppendUint16(b, uint16(len(set)))
		b = append(b, set...)
	}
	return b
}

// Recovery looks for a recovery point in supplemental enhancement information:
// frames that are decoded from there on are right after a number of others. It
// returns -1 if there is none.
func Recovery(unit []byte) int {
	p := Payload(unit[1:], 1<<10)
	for len(p) > 2 {
		var v [2]int // kind and size
		for k := range v {
			for len(p) > 0 && p[0] == 255 {
				v[k] += 255
				p = p[1:]
			}
			if len(p) == 0 {
				return -1
			}
			v[k] += int(p[0])
			p = p[1:]
		}
		if v[1] > len(p) {
			return -1
		}
		if v[0] == 6 && v[1] > 0 {
			r := &reader{b: p[:v[1]]}
			if n := r.ue(); !r.over && bits.Len32(n) <= 16 {
				return int(n)
			}
			return -1
		}
		p = p[v[1]:]
	}
	return -1
}

// Sets returns the parameter sets in a configuration record of an MP4 file.
func Sets(config []byte, h265 bool) (units [][]byte) {
	next := func(b []byte, n int) []byte {
		for range n {
			if len(b) < 2 {
				return nil
			}
			size := int(binary.BigEndian.Uint16(b))
			if len(b)-2 < size {
				return nil
			}
			units = append(units, b[2:2+size])
			b = b[2+size:]
		}
		return b
	}
	if h265 {
		if len(config) < 23 {
			return nil
		}
		b := config[23:]
		for range config[22] {
			if len(b) < 3 {
				break
			}
			b = next(b[3:], int(binary.BigEndian.Uint16(b[1:])))
		}
		return units
	}
	if len(config) < 7 {
		return nil
	}
	if b := next(config[6:], int(config[5]&31)); len(b) > 0 {
		next(b[1:], int(b[0]))
	}
	return units
}
