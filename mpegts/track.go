package mpegts

import (
	"bytes"
	"time"

	"github.com/notnil/vid"
	"github.com/notnil/vid/internal/nal"
	"github.com/notnil/vid/internal/sound"
)

// track is an elementary stream.
type track struct {
	x       *Reader
	index   int // in the streams
	stream  vid.Stream
	known   bool // the stream is complete
	counter byte
	counted bool

	pes  []byte // the current packet of the elementary stream
	open bool

	waiting []packet

	// Video.
	sets    [3][]byte // parameter sets of the configuration: VPS, SPS, PPS
	entered bool      // there was a key frame
	held    *packet   // waits for the time of the next one
	step    int64     // between the last two

	// Audio.
	rest    []byte // the start of a frame
	base    int64  // the time of the first sample that is counted
	samples int64  // since then
	timed   bool
	lost    bool // looking for a frame
}

type packet struct {
	data     []byte
	pts, dts int64
	more     time.Duration // to add to both
	length   time.Duration
	key      bool
}

// packet adds the payload of a packet of the transport stream.
func (t *track) packet(b []byte, begins bool) {
	if begins {
		t.finishPES()
		t.open = true
	}
	if t.open && len(t.pes)+len(b) <= longest {
		t.pes = append(t.pes, b...)
	}
	// Some packets say how long they are. Then there is no need to wait for the
	// next one.
	if len(t.pes) >= 6 {
		if n := int(t.pes[4])<<8 | int(t.pes[5]); n > 0 && len(t.pes) >= 6+n {
			t.pes = t.pes[:6+n]
			t.finishPES()
		}
	}
}

// gap is called if packets are missing.
func (t *track) gap() {
	if t.stream.Codec != vid.H264 && t.stream.Codec != vid.H265 {
		// Keep what came before.
		t.finishPES()
		t.rest, t.timed = nil, false
	}
}

// finishPES takes a packet of the elementary stream apart.
func (t *track) finishPES() {
	b := t.pes
	t.pes = t.pes[:0]
	if !t.open {
		return
	}
	t.open = false
	if len(b) < 9 || b[0] != 0 || b[1] != 0 || b[2] != 1 || b[6]&0xC0 != 0x80 || 9+int(b[8]) > len(b) {
		return
	}
	head, body := b[9:9+int(b[8])], b[9+int(b[8]):]
	timed := b[7]&0x80 != 0 && len(head) >= 5
	var pts, dts int64
	if timed {
		pts = stamp(head)
		dts = pts
		if b[7]&0x40 != 0 && len(head) >= 10 {
			dts = t.x.time(stamp(head[5:]))
		} else {
			dts = t.x.time(dts)
		}
		// The PTS is after the DTS, by much less than half of the range.
		pts = dts + (pts-dts)&(1<<timeBits-1)
		if pts-dts > 1<<(timeBits-1) {
			pts = dts
		}
	}
	if len(body) == 0 {
		return
	}
	switch t.stream.Codec {
	case vid.H264, vid.H265:
		t.video(body, timed, pts, dts)
	case vid.AAC:
		t.audio(body, timed, pts, sound.ADTS)
	case vid.MP3:
		t.audio(body, timed, pts, sound.MPEG)
	}
}

func stamp(b []byte) int64 {
	return int64(b[0]>>1&7)<<30 | int64(b[1])<<22 | int64(b[2]>>1)<<15 | int64(b[3])<<7 | int64(b[4]>>1)
}

// finish handles what is left at the end.
func (t *track) finish() {
	t.finishPES()
	if t.held != nil {
		t.held.length = toTime(t.step)
		t.waiting = append(t.waiting, *t.held)
		t.held = nil
	}
}

// video converts a picture. One without a time belongs to the one before it.
func (t *track) video(b []byte, timed bool, pts, dts int64) {
	h265 := t.stream.Codec == vid.H265
	var units [][]byte
	key, entry := false, false
	sets := [3][]byte{}
	for {
		var u []byte
		if u, b = nal.Next(b); len(u) == 0 {
			break
		}
		kind, set := int(u[0]&31), -1
		if h265 {
			if len(u) < 3 {
				continue
			}
			kind = int(u[0] >> 1 & 63)
			switch {
			case kind >= 16 && kind <= 21:
				key = true
			case kind >= 32 && kind <= 34:
				set = kind - 32
			case kind == 35 || kind == 38: // delimiters and padding
				continue
			}
		} else {
			switch kind {
			case 5:
				key = true
			case 6:
				if n := nal.Recovery(u); n >= 0 {
					key = key || n == 0
					entry = true
				}
			case 7:
				set = 1
			case 8:
				set = 2
			case 9, 12:
				continue
			}
		}
		if set >= 0 && len(u) < 1<<16 {
			if sets[set] == nil {
				sets[set] = bytes.Clone(u)
			}
			if t.known && bytes.Equal(u, t.sets[set]) {
				continue // it is in the configuration
			}
		}
		units = append(units, u)
	}
	if !t.known {
		for i, s := range sets {
			if s != nil {
				t.sets[i] = s
			}
		}
		if !t.configure() {
			return
		}
		// They need not be in the packet as well.
		kept := units[:0]
		for _, u := range units {
			if !bytes.Equal(u, t.sets[0]) && !bytes.Equal(u, t.sets[1]) && !bytes.Equal(u, t.sets[2]) {
				kept = append(kept, u)
			}
		}
		units = kept
	}
	if !t.entered {
		// Frames before the first key frame would be broken.
		if !key && !entry {
			return
		}
		t.entered = true
	}
	n := 0
	for _, u := range units {
		n += 4 + len(u)
	}
	if n == 0 {
		return
	}
	data := make([]byte, 0, n)
	for _, u := range units {
		data = nal.Append(data, u)
	}
	if !timed {
		if t.held != nil && len(t.held.data)+n <= longest {
			t.held.data = append(t.held.data, data...)
		}
		return
	}
	if h := t.held; h != nil {
		if d := dts - h.dts; d >= 0 {
			// A long gap is not a long frame.
			if d <= 10*clock || t.step == 0 {
				t.step = d
			}
		}
		h.length = toTime(t.step)
		t.waiting = append(t.waiting, *h)
	}
	t.held = &packet{data: data, pts: pts, dts: dts, key: key}
}

// configure describes the stream once all parameter sets are there.
func (t *track) configure() bool {
	h265 := t.stream.Codec == vid.H265
	if t.sets[1] == nil || t.sets[2] == nil || h265 && t.sets[0] == nil {
		return false
	}
	var i nal.Info
	var ok bool
	if h265 {
		if i, ok = nal.ParseH265(t.sets[1]); ok {
			t.stream.Config = i.ConfigH265(t.sets[0], t.sets[1], t.sets[2])
		}
	} else {
		if i, ok = nal.ParseH264(t.sets[1]); ok {
			t.stream.Config = i.ConfigH264(t.sets[1], t.sets[2])
		}
	}
	if !ok {
		t.sets = [3][]byte{}
		return false
	}
	t.stream.Width, t.stream.Height = i.Width, i.Height
	t.known = true
	return true
}

// audio splits frames, which do not need to begin where a packet of the
// elementary stream does. The time is that of the first frame that does.
func (t *track) audio(b []byte, timed bool, pts int64, parse func([]byte) (sound.Frame, bool)) {
	old := len(t.rest) // bytes of a frame that is older than the time
	b = append(t.rest, b...)
	at := 0
	for {
		if timed && at >= old {
			timed = false
			t.anchor(pts)
		}
		f, ok := parse(b[at:])
		if !ok {
			if len(b)-at < 9 {
				break
			}
			at++
			t.lost = true
			continue
		}
		if len(b)-at < f.Size {
			break
		}
		if t.lost {
			// Other data can look like a header, but hardly twice.
			if len(b)-at < f.Size+9 {
				break
			}
			if _, ok := parse(b[at+f.Size:]); !ok {
				at++
				continue
			}
			t.lost = false
		}
		if !t.known {
			t.known = true
			t.stream.Config, t.stream.SampleRate, t.stream.Channels = f.Config, f.Rate, f.Channels
		}
		if t.timed {
			rate := int64(t.stream.SampleRate)
			when := time.Duration(t.samples/rate)*time.Second + time.Duration(t.samples%rate*int64(time.Second)/rate)
			t.waiting = append(t.waiting, packet{data: bytes.Clone(b[at+f.Head : at+f.Size]), pts: t.base, dts: t.base, more: when,
				length: time.Duration(f.Samples) * time.Second / time.Duration(rate), key: true})
			t.samples += int64(f.Samples)
		}
		at += f.Size
	}
	t.rest = append([]byte(nil), b[at:]...)
}

// anchor sets the time of the next frame. Small differences come from rounding,
// and following them would leave gaps.
func (t *track) anchor(pts int64) {
	if t.timed && t.known {
		const small = clock / 500
		if d := t.base + t.samples*clock/int64(t.stream.SampleRate) - pts; d > -small && d < small {
			return
		}
	}
	t.timed, t.base, t.samples = true, pts, 0
}
