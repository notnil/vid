package webm

import (
	"io"
	"slices"
	"time"

	"github.com/notnil/vid"
)

// window is how many packets of a stream are looked at to find when to decode
// the first of them. H.264 and H.265 allow at most 16 frames to be waiting.
const window = 17

// reorder finds the DTS of packets. The times of frames in the order of
// decoding are those of the order of showing, earlier by a number of frames
// that lets every frame be decoded before it is shown.
type reorder struct {
	streams []order
	queue   []vid.Packet
	last    []byte // memory of the packet that was returned last
	free    [][]byte
	end     error
}

type order struct {
	on      bool
	waiting int             // packets in the queue
	pts     []time.Duration // of these, sorted, and of some before them
	started bool
	last    time.Duration
}

func (x *reorder) reset() {
	for _, p := range x.queue {
		x.free = append(x.free, p.Data)
	}
	x.queue, x.end = x.queue[:0], nil
	for i := range x.streams {
		x.streams[i] = order{on: x.streams[i].on, pts: x.streams[i].pts[:0]}
	}
}

func (x *reorder) next(read func() (vid.Packet, error)) (vid.Packet, error) {
	if x.last != nil {
		x.free = append(x.free, x.last)
		x.last = nil
	}
	for x.end == nil && !x.enough() {
		p, err := read()
		if err != nil {
			x.end = err
			break
		}
		var b []byte
		if n := len(x.free); n > 0 {
			b, x.free = x.free[n-1], x.free[:n-1]
		}
		p.Data = append(b[:0], p.Data...)
		s := &x.streams[p.Stream]
		s.waiting++
		if s.on {
			at, _ := slices.BinarySearch(s.pts, p.PTS)
			s.pts = slices.Insert(s.pts, at, p.PTS)
		}
		x.queue = append(x.queue, p)
	}
	if len(x.queue) == 0 {
		if x.end == nil {
			return vid.Packet{}, io.EOF
		}
		return vid.Packet{}, x.end
	}
	p := x.queue[0]
	x.last = p.Data
	s := &x.streams[p.Stream]
	if s.on {
		if !s.started {
			x.start(p.Stream)
		}
		p.DTS = min(s.pts[0], p.PTS)
		if p.DTS < s.last {
			p.DTS = min(s.last, p.PTS)
		}
		s.last = p.DTS
		s.pts = slices.Delete(s.pts, 0, 1)
	}
	s.waiting--
	x.queue = slices.Delete(x.queue, 0, 1)
	return p, nil
}

// enough reports if the DTS of the first packet can be found.
func (x *reorder) enough() bool {
	if len(x.queue) == 0 {
		return false
	}
	s := &x.streams[x.queue[0].Stream]
	// Do not collect the whole file if a stream ends before the others.
	return !s.on || s.waiting >= window || len(x.queue) > 64*window
}

// start finds by how many frames decoding has to be ahead, and puts as many
// times in front of the first.
func (x *reorder) start(stream int) {
	s := &x.streams[stream]
	s.started = true
	delay, i := 0, 0
	for _, p := range x.queue {
		if p.Stream != stream {
			continue
		}
		rank, _ := slices.BinarySearch(s.pts, p.PTS)
		delay = max(delay, i-rank)
		i++
	}
	if delay == 0 {
		s.last = s.pts[0]
		return
	}
	first := s.pts[0]
	step := s.pts[len(s.pts)-1] - first // the time from one frame to the next
	for i, t := range s.pts[1:] {
		if d := t - s.pts[i]; d > 0 {
			step = min(step, d)
		}
	}
	for i := range delay {
		s.pts = slices.Insert(s.pts, i, first-time.Duration(delay-i)*step)
	}
	s.last = s.pts[0]
}
