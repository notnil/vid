// Package av1 decodes AV1 video of all profiles, and encodes the main profile with
// eight bits. Frames are decoded, and the rows of a frame encoded, on several
// goroutines at once.
package av1

import (
	"github.com/notnil/vid"
	"github.com/notnil/vid/internal/par"
)

func init() {
	vid.RegisterDecoder(vid.AV1, func(s vid.Stream) (vid.Decoder, error) {
		d := NewDecoder(nil)
		if len(s.Config) > 4 {
			// The first four bytes repeat some of the sequence header. Packets have
			// it too, so an error can wait.
			_, _ = d.Decode(vid.Packet{Data: s.Config[4:]})
		}
		return d, nil
	})
}

// maxSamples bounds the luma size of a frame.
const maxSamples = 1 << 28

// DecoderOptions are the settings of a decoder. The zero value has the
// defaults.
type DecoderOptions struct {
	// Workers is how many frames are decoded at the same time, at the cost of
	// memory for each. Zero stands for half as many more than there are
	// processors, since some wait for others. The output is the same for all
	// values.
	Workers int

	// NoGrain leaves out the film grain that the stream asks to add.
	NoGrain bool
}

// Decoder decodes an AV1 stream. It implements vid.Decoder. Of streams with
// several layers it decodes the best one.
type Decoder struct {
	seq  *seqHeader
	refs [8]*picture

	// The frame whose tiles are being collected.
	h     *frameHeader
	tiles [][]byte

	limit   int
	noGrain bool
	idle    chan *job
	made    int
	lost    bool // a picture since the last key frame
	queue   []shown
	out     []*vid.Frame
}

// shown is a picture to output. One can be shown more than once.
type shown struct {
	*picture
	frame vid.Frame
}

// NewDecoder returns a decoder.
func NewDecoder(o *DecoderOptions) *Decoder {
	d := &Decoder{limit: par.Ahead()}
	if o != nil {
		d.noGrain = o.NoGrain
		if o.Workers > 0 {
			d.limit = o.Workers
		}
	}
	d.idle = make(chan *job, d.limit)
	return d
}

const (
	obuSequence        = 1
	obuTemporal        = 2
	obuFrameHeader     = 3
	obuTileGroup       = 4
	obuFrame           = 6
	obuRedundantHeader = 7
)

// Decode takes one packet: the units that belong to one moment, in the
// low-overhead format of containers.
func (d *Decoder) Decode(p vid.Packet) ([]*vid.Frame, error) {
	d.out = d.out[:0]
	d.h = nil
	first := len(d.queue)
	err := d.units(p)
	if err != nil {
		d.lost = true
	}
	// Of the layers of a picture only the last is shown.
	if d.seq != nil && d.seq.opIdc[0]>>8 > 1 {
		for len(d.queue) > first+1 {
			d.queue[first].release()
			d.queue = append(d.queue[:first], d.queue[first+1:]...)
		}
	}
	d.collect(d.limit)
	return d.out, err
}

func (d *Decoder) units(p vid.Packet) error {
	data := p.Data
	for len(data) > 0 {
		u, rest, err := nextUnit(data)
		if err != nil {
			return err
		}
		data = rest
		if d.seq != nil && u.ext && u.typ != obuSequence && u.typ != obuTemporal {
			if idc := d.seq.opIdc[0]; idc != 0 && (idc>>u.tid&1 == 0 || idc>>(u.sid+8)&1 == 0) {
				continue
			}
		}
		switch u.typ {
		case obuSequence:
			s, err := parseSeqHeader(u.data)
			if err != nil {
				return err
			}
			d.seq, d.h = s, nil
		case obuFrame, obuFrameHeader, obuRedundantHeader:
			if d.h != nil {
				continue // a repeated header
			}
			if d.seq == nil {
				return broken("a frame without a sequence header")
			}
			r := &bitReader{data: u.data}
			h, again, err := d.parseHeader(r, u.tid, u.sid)
			if err != nil {
				return err
			}
			if h == nil {
				if err := d.showAgain(again, p); err != nil {
					return err
				}
				continue
			}
			d.h, d.tiles = h, d.tiles[:0]
			if u.typ != obuFrame {
				continue
			}
			r.align()
			err = d.tileGroup(u.data[min(r.pos>>3, len(u.data)):], p)
			if err != nil {
				return err
			}
		case obuTileGroup:
			if d.h == nil {
				return broken("tiles without a header")
			}
			if err := d.tileGroup(u.data, p); err != nil {
				return err
			}
		}
	}
	if d.h != nil {
		d.h = nil
		return broken("tiles are missing")
	}
	return nil
}

type unit struct {
	typ, tid, sid int
	ext           bool
	data          []byte
}

func nextUnit(b []byte) (u unit, rest []byte, err error) {
	h := b[0]
	if h&0x80 != 0 {
		return u, nil, errInvalid
	}
	u.typ = int(h >> 3 & 15)
	b = b[1:]
	if u.ext = h&4 != 0; u.ext {
		if len(b) == 0 {
			return u, nil, errShort
		}
		u.tid, u.sid = int(b[0]>>5), int(b[0]>>3&3)
		b = b[1:]
	}
	size := uint64(len(b))
	if h&2 != 0 {
		size = 0
		for i := 0; ; i++ {
			if i >= len(b) || i == 8 {
				return u, nil, errShort
			}
			size |= uint64(b[i]&0x7f) << (7 * i)
			if b[i]&0x80 == 0 {
				b = b[i+1:]
				break
			}
		}
		if size > uint64(len(b)) {
			return u, nil, errShort
		}
	}
	u.data = b[:size]
	return u, b[size:], nil
}

// tileGroup takes the data of some tiles, and starts to decode the frame once
// all are there.
func (d *Decoder) tileGroup(data []byte, p vid.Packet) error {
	h := d.h
	n := h.tileCols * h.tileRows
	start, end := 0, n-1
	r := &bitReader{data: data}
	if n > 1 && r.flag() {
		b := h.log2Cols + h.log2Rows
		start, end = r.bits(b), r.bits(b)
	}
	r.align()
	fail := func(err error) error {
		d.h = nil
		return err
	}
	if r.err || start != len(d.tiles) || end < start || end >= n {
		return fail(errInvalid)
	}
	data = data[r.pos>>3:]
	for i := start; i <= end; i++ {
		size := len(data)
		if i < end {
			if len(data) < h.tileSizeBytes {
				return fail(errShort)
			}
			less1 := uint64(0)
			for k := range h.tileSizeBytes {
				less1 |= uint64(data[k]) << (8 * k)
			}
			data = data[h.tileSizeBytes:]
			if less1 >= uint64(len(data)) {
				return fail(errShort)
			}
			size = int(less1) + 1
		}
		if size == 0 {
			return fail(errShort)
		}
		d.tiles = append(d.tiles, data[:size])
		data = data[size:]
	}
	if len(d.tiles) < n {
		return nil
	}
	d.h = nil
	area, size := int64(h.upW)*int64(h.h), int64(0)
	for _, t := range d.tiles {
		size += int64(len(t))
	}
	if area > maxSamples {
		return unsupported("more than 2^28 samples")
	} else if area > 1<<25 && size < area>>18 {
		// Even an empty superblock takes some space.
		return broken("the frame is too short for its size")
	}
	if cur := d.start(h); cur != nil {
		d.show(cur, p, h.typ == frameKey)
	}
	return nil
}

func (d *Decoder) show(cur *picture, p vid.Packet, key bool) {
	if g := cur.h.grain; g != nil && !d.noGrain {
		cur = d.withGrain(cur, g)
	}
	d.queue = append(d.queue, shown{cur, vid.Frame{PTS: p.PTS, Duration: p.Duration, Key: key}})
}

func (d *Decoder) showAgain(n int, p vid.Packet) error {
	cur := d.refs[n]
	if cur == nil {
		return broken("a picture to show is missing")
	}
	cur.retain()
	key := cur.h.typ == frameKey
	d.show(cur, p, key)
	if key {
		d.store(cur, 0xff)
	}
	return nil
}

// store makes a picture a reference in the places that mask names.
func (d *Decoder) store(cur *picture, mask int) {
	for i := range d.refs {
		if mask>>i&1 != 0 {
			cur.retain()
			if d.refs[i] != nil {
				d.refs[i].release()
			}
			d.refs[i] = cur
		}
	}
}

// start hands a frame to a goroutine, and updates what the next one depends
// on. It returns the picture if it is to be shown.
func (d *Decoder) start(h *frameHeader) *picture {
	j := d.job()
	j.s, j.h = d.seq, h
	// The caller owns the data, but this goroutine is not the one to read it.
	j.data = j.data[:0]
	for _, t := range d.tiles {
		j.data = append(j.data, t...)
	}
	rest := j.data
	j.parts = j.parts[:0]
	for _, t := range d.tiles {
		j.parts = append(j.parts, rest[:len(t)])
		rest = rest[len(t):]
	}
	cur := newPicture(d.seq, h)
	j.p = cur
	j.refs, j.prev = [7]*picture{}, nil
	if !h.intra {
		for i, n := range h.refs {
			j.refs[i] = d.refs[n]
			j.refs[i].retain()
			cur.refHints[i] = d.refs[n].h.hint
		}
		if h.primary != noPrimary {
			j.prev = j.refs[h.primary]
		}
	}
	if h.typ == frameKey && h.show {
		d.lost = false
	}
	cur.suspect = d.lost
	d.store(cur, h.refresh)
	if h.show {
		cur.retain()
	}
	d.do(func() {
		j.run()
		d.idle <- j
	})
	if h.show {
		return cur
	}
	return nil
}

func (d *Decoder) do(fn func()) {
	if d.limit == 1 {
		fn()
	} else {
		go fn()
	}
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
		f.Image, f.Damaged, f.OnRelease = s.image(), s.suspect || s.damaged.Load(), s.release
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
	return d.out, nil
}
