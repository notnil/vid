package mp4

import (
	"encoding/binary"
	"fmt"
	"math/bits"
	"strings"

	"github.com/notnil/vid"
)

// CodecString returns the name of a stream's codec, profile and level in the
// form of RFC 6381, such as avc1.640028. Browsers take it in the codecs
// parameter of a media type, and HLS and DASH have it in their playlists.
func CodecString(s vid.Stream) (string, error) {
	c := s.Config
	short := func(n int) bool { return len(c) < n }
	switch s.Codec {
	case vid.H264:
		if short(4) {
			break
		}
		return fmt.Sprintf("avc1.%02X%02X%02X", c[1], c[2], c[3]), nil
	case vid.H265:
		if short(13) {
			break
		}
		tier := "L"
		if c[1]&0x20 != 0 {
			tier = "H"
		}
		var b strings.Builder
		fmt.Fprintf(&b, "hvc1.%s%d.%X.%s%d", []string{"", "A", "B", "C"}[c[1]>>6], c[1]&31,
			bits.Reverse32(binary.BigEndian.Uint32(c[2:])), tier, c[12])
		constraints := c[6:12]
		for len(constraints) > 0 && constraints[len(constraints)-1] == 0 {
			constraints = constraints[:len(constraints)-1]
		}
		for _, v := range constraints {
			fmt.Fprintf(&b, ".%X", v)
		}
		return b.String(), nil
	case vid.VP8, vid.VP9:
		if short(6) {
			break
		}
		name := fmt.Sprintf("vp0%c.%02d.%02d.%02d", s.Codec[2], c[0], c[1], c[2]>>4)
		// The rest is optional: chroma format, colors and range.
		if chroma := c[2] >> 1 & 7; chroma > 1 || c[2]&1 != 0 || c[4] == 16 || c[4] == 18 {
			name += fmt.Sprintf(".%02d.%02d.%02d.%02d.%02d", chroma, c[3], c[4], c[5], c[2]&1)
		}
		return name, nil
	case vid.AV1:
		if short(3) {
			break
		}
		tier, depth := "M", 8
		if c[2]&0x80 != 0 {
			tier = "H"
		}
		if c[2]&0x40 != 0 {
			depth = 10
			if c[2]&0x20 != 0 {
				depth = 12
			}
		}
		return fmt.Sprintf("av01.%d.%02d%s.%02d", c[1]>>5, c[1]&31, tier, depth), nil
	case vid.AAC:
		if short(2) {
			break
		}
		kind := int(c[0] >> 3)
		if kind == 31 {
			kind = 32 + int(c[0]&7)<<3 + int(c[1]>>5)
		}
		return fmt.Sprintf("mp4a.40.%d", kind), nil
	case vid.MP3:
		return "mp4a.40.34", nil
	case vid.Opus:
		return "opus", nil
	default:
		return "", broken("no name for the codec %q", s.Codec)
	}
	return "", broken("the Config of the codec %q is too short", s.Codec)
}
