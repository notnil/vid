package webm

import (
	"encoding/binary"
	"io"
	"math"

	"github.com/notnil/vid"
)

// Elements, with the marker of their length.
const (
	idHeader          = 0x1A45DFA3
	idReadVersion     = 0x42F7
	idVersion         = 0x4286
	idMaxID           = 0x42F2
	idMaxSize         = 0x42F3
	idDocType         = 0x4282
	idDocVersion      = 0x4287
	idDocReadVersion  = 0x4285
	idVoid            = 0xEC
	idSegment         = 0x18538067
	idSeekHead        = 0x114D9B74
	idSeek            = 0x4DBB
	idSeekID          = 0x53AB
	idSeekPosition    = 0x53AC
	idInfo            = 0x1549A966
	idScale           = 0x2AD7B1
	idDuration        = 0x4489
	idMuxer           = 0x4D80
	idApp             = 0x5741
	idTracks          = 0x1654AE6B
	idTrack           = 0xAE
	idNumber          = 0xD7
	idUID             = 0x73C5
	idType            = 0x83
	idLacing          = 0x9C
	idDefaultDuration = 0x23E383
	idCodec           = 0x86
	idPrivate         = 0x63A2
	idCodecDelay      = 0x56AA
	idPreRoll         = 0x56BB
	idVideo           = 0xE0
	idWidth           = 0xB0
	idHeight          = 0xBA
	idProjection      = 0x7670
	idProjectionType  = 0x7671
	idRoll            = 0x7675
	idAudio           = 0xE1
	idFrequency       = 0xB5
	idChannels        = 0x9F
	idEncodings       = 0x6D80
	idEncoding        = 0x6240
	idEncodingScope   = 0x5032
	idEncodingType    = 0x5033
	idCompression     = 0x5034
	idAlgorithm       = 0x4254
	idSettings        = 0x4255
	idCluster         = 0x1F43B675
	idTime            = 0xE7
	idSimpleBlock     = 0xA3
	idBlockGroup      = 0xA0
	idBlock           = 0xA1
	idBlockDuration   = 0x9B
	idReference       = 0xFB
	idCues            = 0x1C53BB6B
	idCue             = 0xBB
	idCueTime         = 0xB3
	idCuePositions    = 0xB7
	idCueTrack        = 0xF7
	idCueCluster      = 0xF1
)

func broken(reason string) error { return &vid.FormatError{Format: "webm", Reason: reason} }

func noEOF(err error) error {
	if err == io.EOF {
		return io.ErrUnexpectedEOF
	}
	return err
}

// vint reads a number of variable length. The marker of the length is part of
// the value if keep is set. It returns n = 0 if there is no such number.
func vint(b []byte, keep bool) (v uint64, n int) {
	if len(b) == 0 || b[0] == 0 {
		return 0, 0
	}
	n = 1
	for b[0]<<(n-1)&0x80 == 0 {
		n++
	}
	if n > len(b) {
		return 0, 0
	}
	for _, c := range b[:n] {
		v = v<<8 | uint64(c)
	}
	if !keep {
		v &= 1<<(7*n) - 1
	}
	return v, n
}

// element takes the first element from b.
func element(b []byte) (id uint32, body, rest []byte, ok bool) {
	v, n := vint(b, true)
	if n == 0 || n > 4 {
		return 0, nil, nil, false
	}
	size, m := vint(b[n:], false)
	if m == 0 || size > uint64(len(b)-n-m) {
		return 0, nil, nil, false
	}
	b = b[n+m:]
	return uint32(v), b[:size], b[size:], true
}

// each calls fn for the elements in b.
func each(b []byte, fn func(id uint32, body []byte) error) error {
	for len(b) > 0 {
		id, body, rest, ok := element(b)
		if !ok {
			return broken("an element does not fit into the one around it")
		}
		if err := fn(id, body); err != nil {
			return err
		}
		b = rest
	}
	return nil
}

func number(b []byte) (v uint64) {
	for _, c := range b[max(0, len(b)-8):] {
		v = v<<8 | uint64(c)
	}
	return v
}

func float(b []byte) float64 {
	switch len(b) {
	case 4:
		return float64(math.Float32frombits(binary.BigEndian.Uint32(b)))
	case 8:
		return math.Float64frombits(binary.BigEndian.Uint64(b))
	}
	return 0
}

// text returns a string, which may be padded with zeros.
func text(b []byte) string {
	for i, c := range b {
		if c == 0 {
			return string(b[:i])
		}
	}
	return string(b)
}

func appendID(b []byte, id uint32) []byte {
	for s := 24; s >= 0; s -= 8 {
		if id>>s != 0 {
			b = append(b, byte(id>>s))
		}
	}
	return b
}

// appendSize writes a size with as many bytes as it needs.
func appendSize(b []byte, size int) []byte {
	n := 1
	for uint64(size) >= 1<<(7*n)-1 { // all ones mean that it is not known
		n++
	}
	v := uint64(size) | 1<<(7*n)
	for s := 8 * (n - 1); s >= 0; s -= 8 {
		b = append(b, byte(v>>s))
	}
	return b
}

// appendSize8 writes a size with eight bytes, so that it can change later.
func appendSize8(b []byte, size int64) []byte {
	return binary.BigEndian.AppendUint64(b, uint64(size)|1<<56)
}

const unknownSize = 1<<56 - 1

func appendBytes[T []byte | string](b []byte, id uint32, v T) []byte {
	return append(appendSize(appendID(b, id), len(v)), v...)
}

func appendNumber(b []byte, id uint32, v uint64) []byte {
	n := 1
	for n < 8 && v>>(8*n) != 0 {
		n++
	}
	b = appendSize(appendID(b, id), n)
	for s := 8 * (n - 1); s >= 0; s -= 8 {
		b = append(b, byte(v>>s))
	}
	return b
}

func appendFloat(b []byte, id uint32, v float64) []byte {
	return binary.BigEndian.AppendUint64(append(appendID(b, id), 0x88), math.Float64bits(v))
}
