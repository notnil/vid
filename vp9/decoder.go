// Package vp9 decodes VP9 video, all profiles. Frames are decoded on several
// goroutines at once.
package vp9

import (
	"github.com/notnil/vid"
	"github.com/notnil/vid/internal/par"
)

func init() {
	vid.RegisterDecoder(vid.VP9, func(vid.Stream) (vid.Decoder, error) { return NewDecoder(nil), nil })
}

// DecoderOptions are the settings of a decoder. The zero value has the
// defaults.
type DecoderOptions struct {
	// Workers is how many frames are decoded at the same time, at the cost of
	// memory for each. Zero stands for half as many more than there are
	// processors, since some wait for others. The output is the same for all
	// values.
	Workers int
}

// Decoder decodes a VP9 stream. It implements vid.Decoder.
type Decoder struct {
	h     header
	refs  [8]*picture
	last  *picture    // the frame before
	segs  *segmentMap // of the last frame that had segments; nil if all are 0
	saved [4]*saved

	// What the last frame was like.
	lastKey, lastIntra, lastShown bool

	limit int
	idle  chan *job
	made  int
	queue []shown
	out   []*vid.Frame
}

// shown is a picture to output. One can be shown more than once.
type shown struct {
	*picture
	frame vid.Frame
}

// NewDecoder returns a decoder.
func NewDecoder(o *DecoderOptions) *Decoder {
	d := &Decoder{limit: par.Ahead()}
	if o != nil && o.Workers > 0 {
		d.limit = o.Workers
	}
	d.idle = make(chan *job, d.limit)
	return d
}

// Decode takes one packet, which can have several frames but shows at most
// one.
func (d *Decoder) Decode(p vid.Packet) ([]*vid.Frame, error) {
	d.out = d.out[:0]
	var cur *picture
	err := splitSuperframe(p.Data, func(b []byte, _ bool) error {
		next, err := d.frame(b)
		if next != nil {
			if cur != nil {
				cur.release()
			}
			cur = next
		}
		return err
	})
	if cur != nil {
		d.queue = append(d.queue, shown{cur, vid.Frame{PTS: p.PTS, Duration: p.Duration, Key: cur.key}})
	}
	d.collect(d.limit)
	return d.out, err
}

var defaults = func() *saved {
	s := &saved{probs: defaultProbs, done: make(chan struct{})}
	close(s.done)
	return s
}()

var filterNames = [4]uint8{1, 0, 2, 3} // from the numbers in the header to those of blocks

// frame starts to decode a frame, and returns the picture if it is to be
// shown.
func (d *Decoder) frame(b []byte) (*picture, error) {
	r := bitReader{b: b}
	if r.uint(2) != 2 {
		return nil, broken("bad marker of a frame")
	}
	profile := r.uint(1)
	profile |= r.uint(1) << 1
	if profile == 3 && r.flag() {
		return nil, unsupported("profile 4")
	}
	if r.flag() { // show a picture again
		p := d.refs[r.uint(3)]
		if p == nil {
			return nil, broken("a picture to show is missing")
		}
		p.retain()
		return p, nil
	}
	h := d.h
	h.key, h.show, h.resilient = !r.flag(), r.flag(), r.flag()
	h.intraOnly, h.reset = false, 0
	var refs [3]*picture
	var err error
	sync := func() bool { return r.uint(24) == 0x498342 }
	dims := func() { h.w, h.h = r.uint(16)+1, r.uint(16)+1 }
	if h.key {
		if !sync() {
			return nil, broken("bad start of a key frame")
		}
		if h.format, err = readFormat(&r, profile); err != nil {
			return nil, err
		}
		h.refresh = 0xFF
		dims()
	} else {
		if !h.show {
			h.intraOnly = r.flag()
		}
		if !h.resilient {
			h.reset = r.uint(2)
		}
		if h.intraOnly {
			if !sync() {
				return nil, broken("bad start of an intra frame")
			}
			h.format = format{8, 1, 1}
			if profile > 0 {
				if h.format, err = readFormat(&r, profile); err != nil {
					return nil, err
				}
			}
			h.refresh = r.uint(8)
			dims()
		} else {
			h.refresh = r.uint(8)
			for i := range refs {
				h.refs[i] = r.uint(3)
				h.bias[refLast+i] = r.flag()
				if refs[i] = d.refs[h.refs[i]]; refs[i] == nil {
					return nil, broken("a reference is missing")
				}
				if refs[i].format != h.format {
					return nil, broken("a reference has another format")
				}
			}
			found := false
			for _, p := range refs {
				if found = r.flag(); found {
					h.w, h.h = p.w, p.h
					break
				}
			}
			if !found {
				dims()
			}
			usable := false
			for _, p := range refs {
				usable = usable || scalable(p, h.w, h.h)
			}
			if !usable {
				return nil, broken("the size differs too much from the references")
			}
		}
	}
	if r.flag() { // the size to show it at
		r.uint(32)
	}
	if !h.intra() {
		h.fine = r.flag()
		h.filter = switchable
		if !r.flag() {
			h.filter = filterNames[r.uint(2)]
		}
	}
	h.keep, h.parallel = false, true
	if !h.resilient {
		h.keep, h.parallel = r.flag(), r.flag()
	}
	h.context = r.uint(2)
	resets := [4]bool{}
	fresh := h.intra() || h.resilient
	if fresh {
		if h.key || h.resilient || h.reset == 3 {
			resets = [4]bool{true, true, true, true}
		} else if h.reset == 2 {
			resets[h.context] = true
		}
		h.seg.mask, h.seg.values, h.seg.absolute = [maxSegments]uint8{}, [maxSegments][nFeatures]int16{}, false
		h.loop.refDelta, h.loop.modeDelta = [4]int{1, 0, -1, -1}, [2]int{}
		h.bias = [4]bool{}
		h.context = 0
	}
	h.loop.read(&r)
	h.quant = r.uint(8)
	for i := range h.deltas {
		h.deltas[i] = 0
		if r.flag() {
			h.deltas[i] = r.signed(4)
		}
	}
	h.lossless = h.quant == 0 && h.deltas == [3]int{}
	h.seg.read(&r)
	blocks := (h.w + 63) >> 6
	for h.logCols = 0; blocks > 64<<h.logCols; h.logCols++ {
	}
	for h.logCols < 6 && blocks>>(h.logCols+1) >= 4 && r.flag() {
		h.logCols++
	}
	h.logRows = r.uint(1)
	if h.logRows > 0 {
		h.logRows += r.uint(1)
	}
	h.size = r.uint(16)
	h.start = (r.pos + 7) >> 3
	if h.size == 0 || h.start+h.size > len(b) {
		return nil, broken("the frame is too short")
	}
	if area := int64(h.w) * int64(h.h); area > 1<<28 {
		return nil, unsupported("more than 2^28 samples")
	} else if area > 1<<25 && int64(len(b)) < area>>16 {
		// Even an empty block takes some space.
		return nil, broken("the frame is too short for its size")
	}
	return d.start(&h, b, refs, resets, fresh), nil
}

func scalable(p *picture, w, h int) bool {
	return 2*w >= p.w && 2*h >= p.h && w <= 16*p.w && h <= 16*p.h
}

// start hands a frame to a goroutine, and updates what the next one depends on.
func (d *Decoder) start(h *header, b []byte, refs [3]*picture, resets [4]bool, fresh bool) *picture {
	j := d.job()
	j.h = *h
	// The caller owns the data, but this goroutine is not the one to read it.
	j.data = append(j.data[:0], b[h.start:]...)
	cur := newPicture(h.w, h.h, h.format, !h.intra())
	cur.key = h.key
	j.p, j.refs = cur, refs
	for _, r := range refs {
		if r != nil {
			r.retain()
		}
	}
	for i := range resets {
		if resets[i] {
			d.saved[i] = defaults
		}
	}
	j.from = d.saved[h.context]
	if j.from == nil {
		j.from = defaults // the stream begins with an intra frame
	}
	j.to = nil
	if h.keep {
		j.to = &saved{done: make(chan struct{})}
		d.saved[h.context] = j.to
	}
	j.afterKey = d.lastKey
	same := d.last != nil && d.last.w == h.w && d.last.h == h.h
	j.last = nil
	if same && !h.resilient && !d.lastIntra && d.lastShown && !h.intra() {
		j.last = d.last
		j.last.retain()
	}
	if (fresh || !same) && d.segs != nil {
		d.segs.release()
		d.segs = nil
	}
	j.segs, j.lastSegs = nil, nil
	if h.seg.on {
		j.lastSegs = d.segs // with our share in it
		d.segs = newSegmentMap(((h.w + 7) >> 3) * ((h.h + 7) >> 3))
		d.segs.users.Add(1)
		j.segs = d.segs
	}

	d.h = *h
	d.lastKey, d.lastIntra, d.lastShown = h.key, h.intra(), h.show
	if d.last != nil {
		d.last.release()
	}
	cur.retain()
	d.last = cur
	for i := range d.refs {
		if h.refresh>>i&1 != 0 {
			cur.retain()
			if d.refs[i] != nil {
				d.refs[i].release()
			}
			d.refs[i] = cur
		}
	}
	if h.show {
		cur.retain()
	}
	if d.limit == 1 {
		j.run()
		d.idle <- j
	} else {
		go func() {
			j.run()
			d.idle <- j
		}()
	}
	if h.show {
		return cur
	}
	return nil
}

// job returns a job that has nothing to do.
func (d *Decoder) job() *job {
	select {
	case j := <-d.idle:
		return j
	default:
	}
	if d.made < d.limit {
		d.made++
		return &job{workers: d.limit}
	}
	return <-d.idle
}

// collect returns the frames that are done, and waits for some if more than
// keep are not.
func (d *Decoder) collect(keep int) {
	for len(d.queue) > 0 {
		s := d.queue[0]
		if len(d.queue) > keep {
			<-s.done
		} else {
			select {
			case <-s.done:
			default:
				return
			}
		}
		d.queue = append(d.queue[:0], d.queue[1:]...)
		f := s.frame
		f.Image, f.Damaged, f.OnRelease = s.image(), s.damaged.Load(), s.release
		d.out = append(d.out, &f)
	}
}

// Flush returns the frames that are still held back.
func (d *Decoder) Flush() ([]*vid.Frame, error) {
	d.out = d.out[:0]
	d.collect(0)
	for i, r := range d.refs {
		if r != nil {
			r.release()
			d.refs[i] = nil
		}
	}
	if d.last != nil {
		d.last.release()
		d.last = nil
	}
	if d.segs != nil {
		d.segs.release()
		d.segs = nil
	}
	return d.out, nil
}
