// Package vp8 decodes VP8 video, as in RFC 6386. Frames are decoded on several
// goroutines at once.
package vp8

import (
	"github.com/notnil/vid"
	"github.com/notnil/vid/internal/par"
)

func init() {
	vid.RegisterDecoder(vid.VP8, func(vid.Stream) (vid.Decoder, error) { return NewDecoder(nil), nil })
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

// Decoder decodes a VP8 stream. It implements vid.Decoder.
type Decoder struct {
	h    header
	refs [4]*picture // the first is nil
	segs *segmentMap

	limit int
	idle  chan *worker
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
	d.idle = make(chan *worker, d.limit)
	return d
}

// Decode takes one frame. An empty packet repeats the last picture.
func (d *Decoder) Decode(p vid.Packet) ([]*vid.Frame, error) {
	d.out = d.out[:0]
	err := d.frame(&p)
	d.collect(d.limit)
	return d.out, err
}

func (d *Decoder) frame(p *vid.Packet) error {
	if len(p.Data) == 0 {
		last := d.refs[refLast]
		if last == nil {
			return broken("the first frame is empty")
		}
		last.retain()
		d.queue = append(d.queue, shown{last, vid.Frame{PTS: p.PTS, Duration: p.Duration}})
		return nil
	}
	f, err := parseInfo(p.Data)
	if err != nil {
		return err
	}
	if !f.key {
		if d.refs[refLast] == nil {
			return broken("the stream does not begin with a key frame")
		}
		f.w, f.h = d.refs[refLast].w, d.refs[refLast].h
	} else if blocks := (f.w + 15) / 16 * ((f.h + 15) / 16); blocks > 1<<16 && len(p.Data) < blocks/64 {
		// Even an empty macroblock takes some space.
		return broken("frame is too short for its size")
	}
	w := d.worker()
	h := d.h
	// The caller owns the data, but this goroutine is not the one to read it.
	w.data = append(w.data[:0], p.Data[f.size:]...)
	count, next, damaged, err := h.parse(&f, w.data, &w.first, &w.parts)
	if err != nil {
		d.idle <- w
		return err
	}
	w.count = count
	w.header = h
	w.h = &w.header
	d.h = h
	if next != nil {
		d.h.probs = *next
	}

	cur := newPicture(f.w, f.h)
	cur.key = f.key
	cur.damaged.Store(damaged)
	w.p, w.refs = cur, [4]*picture{}
	if !f.key {
		w.refs = d.refs
		for _, r := range w.refs[refLast:] {
			r.retain()
		}
	}
	d.takeSegments(w)
	d.update(&h, cur)
	d.launch(w)
	if h.show {
		cur.retain()
		d.queue = append(d.queue, shown{cur, vid.Frame{PTS: p.PTS, Duration: p.Duration, Key: f.key}})
	}
	cur.release()
	return nil
}

// takeSegments finds or makes the map of segments for a picture.
func (d *Decoder) takeSegments(w *worker) {
	n := w.p.stride[0] / 16 * w.p.rows[0] / 16
	w.own = false
	if w.h.seg.update || d.segs == nil || len(d.segs.of) != n {
		if d.segs != nil {
			d.segs.release()
		}
		d.segs = newSegmentMap(n)
		w.own = true
	}
	w.segs = d.segs
	w.segs.users.Add(1)
}

// update moves the references on after a picture.
func (d *Decoder) update(h *header, cur *picture) {
	set := func(ref int, p *picture) {
		p.retain()
		if d.refs[ref] != nil {
			d.refs[ref].release()
		}
		d.refs[ref] = p
	}
	// The order matters if both are copied.
	for _, ref := range [2]int{refAlt, refGolden} {
		if from := h.copies[ref]; from != 0 {
			set(ref, d.refs[from])
		}
	}
	for ref := refLast; ref <= refAlt; ref++ {
		if h.refresh[ref] {
			set(ref, cur)
		}
	}
}

// launch decodes a picture, on another goroutine if there may be more than
// one.
func (d *Decoder) launch(w *worker) {
	p := w.p
	run := func() {
		refs, segs := w.refs, w.segs
		w.decode()
		for _, r := range refs {
			if r != nil {
				r.release()
			}
		}
		segs.release()
		close(p.done)
		p.release()
		d.idle <- w
	}
	p.retain()
	if d.limit == 1 {
		run()
		return
	}
	go run()
}

// worker returns a worker that has nothing to do.
func (d *Decoder) worker() *worker {
	select {
	case w := <-d.idle:
		return w
	default:
	}
	if d.made < d.limit {
		d.made++
		return &worker{}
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
	if d.segs != nil {
		d.segs.release()
		d.segs = nil
	}
	return d.out, nil
}
