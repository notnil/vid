package hls

import (
	"encoding/hex"
	"strconv"
	"strings"
	"time"
)

// Variant is a version of a presentation that a player can choose.
type Variant struct {
	// Bandwidth is the highest number of bits per second, and Average the
	// average one or zero, with the audio.
	Bandwidth, Average int

	// Codecs are the names of the codecs with commas between them, such as
	// avc1.640028,mp4a.40.2. It is empty if the playlist does not say.
	Codecs string

	// Width, Height and FrameRate are zero if the playlist does not say.
	Width, Height int
	FrameRate     float64

	// VideoRange is SDR, HLG, PQ, or empty.
	VideoRange string

	uri, audio string
}

// rendition is audio that goes with variants.
type rendition struct {
	group, name, language, uri string
	first                      bool // the default
}

// part is a segment as a playlist describes it.
type part struct {
	uri           string
	from, size    int64 // of the bytes to use; all if size is zero
	length        time.Duration
	number        int64
	discontinuity int64
	header        *part // the media initialization section
	key           *key
	gap           bool
}

type key struct {
	uri string
	iv  []byte // nil to use the number of the segment
}

// list is a playlist of any kind.
type list struct {
	variants   []Variant
	renditions []rendition

	parts  []part
	first  int64 // number of the first part
	target time.Duration
	ended  bool
}

// attributes splits a list such as A=1,B="x,y".
func attributes(s string) map[string]string {
	m := map[string]string{}
	for s != "" {
		name, rest, ok := strings.Cut(s, "=")
		if !ok {
			break
		}
		var v string
		if strings.HasPrefix(rest, `"`) {
			v, rest, _ = strings.Cut(rest[1:], `"`)
			_, s, _ = strings.Cut(rest, ",")
		} else {
			v, s, _ = strings.Cut(rest, ",")
		}
		m[strings.TrimSpace(name)] = v
	}
	return m
}

func number(s string) int64 {
	v, err := strconv.ParseInt(strings.TrimSpace(s), 10, 64)
	if err != nil || v < 0 {
		return 0
	}
	return v
}

// parse reads a playlist.
func parse(text string) (*list, error) {
	text = strings.TrimPrefix(text, "\uFEFF")
	if !strings.HasPrefix(text, "#EXTM3U") {
		return nil, broken("this is not a playlist")
	}
	l := &list{}
	var variant *Variant
	var p part
	var header *part
	var secret *key
	var discontinuity int64
	hasRange := false
	ends := map[string]int64{} // where the last range of a file ended
	span := func(s, uri string) (from, size int64) {
		n, at, ok := strings.Cut(s, "@")
		size = number(n)
		if from = ends[uri]; ok {
			from = number(at)
		}
		if size > 1<<40 || from > 1<<60 {
			return 0, 0
		}
		ends[uri] = from + size
		return from, size
	}
	var byteRange string
	for line := range strings.Lines(text) {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		if line[0] != '#' {
			if variant != nil {
				variant.uri = line
				l.variants = append(l.variants, *variant)
				variant = nil
				continue
			}
			p.uri, p.header, p.key, p.discontinuity = line, header, secret, discontinuity
			if hasRange {
				if p.from, p.size = span(byteRange, line); p.size == 0 {
					return nil, broken("byte range %q", byteRange)
				}
			}
			l.parts = append(l.parts, p)
			p, hasRange = part{}, false
			continue
		}
		tag, value, _ := strings.Cut(line, ":")
		switch tag {
		case "#EXT-X-STREAM-INF":
			a := attributes(value)
			variant = &Variant{Bandwidth: int(min(number(a["BANDWIDTH"]), 1<<31-1)), Average: int(min(number(a["AVERAGE-BANDWIDTH"]), 1<<31-1)),
				Codecs: a["CODECS"], VideoRange: a["VIDEO-RANGE"], audio: a["AUDIO"]}
			w, h, _ := strings.Cut(a["RESOLUTION"], "x")
			variant.Width, variant.Height = int(min(number(w), 1<<16)), int(min(number(h), 1<<16))
			variant.FrameRate, _ = strconv.ParseFloat(a["FRAME-RATE"], 64)
		case "#EXT-X-MEDIA":
			if a := attributes(value); a["TYPE"] == "AUDIO" {
				l.renditions = append(l.renditions, rendition{a["GROUP-ID"], a["NAME"], a["LANGUAGE"], a["URI"], a["DEFAULT"] == "YES"})
			}
		case "#EXT-X-TARGETDURATION":
			l.target = time.Duration(min(number(value), 1<<20)) * time.Second
		case "#EXT-X-MEDIA-SEQUENCE":
			l.first = min(number(value), 1<<62)
		case "#EXT-X-DISCONTINUITY-SEQUENCE":
			discontinuity = min(number(value), 1<<62)
		case "#EXT-X-DISCONTINUITY":
			discontinuity++
		case "#EXT-X-ENDLIST":
			l.ended = true
		case "#EXT-X-GAP":
			p.gap = true
		case "#EXTINF":
			s, _, _ := strings.Cut(value, ",")
			if v, err := strconv.ParseFloat(strings.TrimSpace(s), 64); err == nil && v > 0 && v < 1e6 {
				p.length = time.Duration(v * float64(time.Second))
			}
		case "#EXT-X-BYTERANGE":
			byteRange, hasRange = value, true
		case "#EXT-X-MAP":
			a := attributes(value)
			header = &part{uri: a["URI"], key: secret}
			if r, ok := a["BYTERANGE"]; ok {
				if !strings.Contains(r, "@") {
					r += "@0"
				}
				if header.from, header.size = span(r, header.uri); header.size == 0 {
					return nil, broken("byte range %q", r)
				}
			}
		case "#EXT-X-KEY":
			a := attributes(value)
			switch f := a["KEYFORMAT"]; {
			case a["METHOD"] == "NONE":
				secret = nil
			case a["METHOD"] == "AES-128" && (f == "" || f == "identity"):
				secret = &key{uri: a["URI"]}
				if s, ok := a["IV"]; ok {
					iv, err := hex.DecodeString(strings.TrimPrefix(strings.ToLower(s), "0x"))
					if err != nil || len(iv) != 16 {
						return nil, broken("initialization vector %q", s)
					}
					secret.iv = iv
				}
			default:
				return nil, unsupported("encryption with %s", a["METHOD"])
			}
		case "#EXT-X-DEFINE":
			return nil, unsupported("variables in playlists")
		}
	}
	for i := range l.parts {
		l.parts[i].number = l.first + int64(i)
	}
	if l.variants == nil && l.target == 0 {
		return nil, broken("playlist without a target duration")
	}
	return l, nil
}
