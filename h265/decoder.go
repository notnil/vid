// Package h265 decodes and encodes H.265 video, also known as HEVC.
//
// The decoder reads the Main, Main 10 and range extension profiles, with
// samples of 8 to 16 bits. Pictures are decoded on several goroutines at once.
//
// The encoder writes the Main profile, with B frames, trees of blocks from 64x64
// to 8x8 samples and a lookahead that spreads the bits over frames and blocks.
package h265

import (
	"bytes"
	"time"

	"github.com/notnil/vid"
	"github.com/notnil/vid/internal/par"
)

func init() {
	vid.RegisterDecoder(vid.H265, func(s vid.Stream) (vid.Decoder, error) {
		return NewDecoder(s.Config, nil)
	})
}

// DecoderOptions are the settings of a decoder. The zero value has the
// defaults.
type DecoderOptions struct {
	// Workers is how many pictures are decoded at the same time, at the cost
	// of memory for each. Zero stands for half as many more than there are
	// processors, since some wait for others. The output is the same for all
	// values.
	Workers int
}

// Decoder decodes an H.265 stream. It implements vid.Decoder.
type Decoder struct {
	sps     [16]*sps
	spsRaw  [16][]byte
	pps     [64]*pps
	ppsRaw  [64][]byte
	lengths int // size of the length before NAL units, or zero for start codes

	refs    []*picture
	near    [3][]candidate // earlier, later and long term references
	waiting []*picture     // for output, in decoding order
	cur     *picture
	last    *slice // the last slice of the current picture
	blank   *picture

	started  bool
	fresh    bool // the last random access point began the decoding
	skipping bool // the slices of the current picture
	lossy    bool // something is missing
	lastPOC  int32
	temporal int // sublayer of the current NAL unit

	limit   int
	running []*picture // in decoding order
	idle    chan *worker
	made    int
	queue   []*picture // in the order of output
	out     []*vid.Frame

	pts, dur time.Duration

	onSuffix func(p *picture, nal []byte) // for tests, sees what follows a picture
}

// NewDecoder returns a decoder. Config is the HEVCDecoderConfigurationRecord
// from an MP4 or Matroska file, whose packets have a length before each NAL
// unit. If it is nil, packets have start codes.
func NewDecoder(config []byte, o *DecoderOptions) (*Decoder, error) {
	d := &Decoder{limit: par.Ahead()}
	if o != nil && o.Workers > 0 {
		d.limit = o.Workers
	}
	d.idle = make(chan *worker, d.limit)
	if len(config) == 0 {
		return d, nil
	}
	if config[0] == 0 { // parameter sets with start codes
		d.split(config)
		return d, nil
	}
	if len(config) < 23 {
		return nil, broken("decoder configuration")
	}
	d.lengths = int(config[21]&3) + 1
	b := config[23:]
	for range config[22] {
		if len(b) < 3 {
			return nil, broken("decoder configuration")
		}
		n := int(b[1])<<8 | int(b[2])
		b = b[3:]
		for range n {
			if len(b) < 2 || len(b)-2 < int(b[0])<<8|int(b[1]) {
				return nil, broken("decoder configuration")
			}
			size := int(b[0])<<8 | int(b[1])
			if err := d.nal(b[2 : 2+size]); err != nil {
				return nil, err
			}
			b = b[2+size:]
		}
	}
	return d, nil
}

// Decode takes the NAL units of one picture.
func (d *Decoder) Decode(p vid.Packet) ([]*vid.Frame, error) {
	d.pts, d.dur = p.PTS, p.Duration
	d.out = d.out[:0]
	var err error
	if d.lengths == 0 {
		err = d.split(p.Data)
	} else {
		for b := p.Data; len(b) > d.lengths; {
			n := 0
			for _, v := range b[:d.lengths] {
				n = n<<8 | int(v)
			}
			b = b[d.lengths:]
			if n > len(b) {
				d.lossy = true
				n = len(b)
			}
			if e := d.nal(b[:n:n]); e != nil && err == nil {
				err = e
			}
			b = b[n:]
		}
	}
	d.endPicture()
	d.collect(d.limit)
	return d.out, err
}

func (d *Decoder) split(b []byte) (err error) {
	for {
		var nal []byte
		if nal, b = nextNAL(b); nal == nil {
			return err
		}
		if e := d.nal(nal); e != nil && err == nil {
			err = e
		}
	}
}

// nextNAL returns the first NAL unit after a start code, and what follows.
func nextNAL(b []byte) (nal, rest []byte) {
	code := []byte{0, 0, 1}
	for {
		i := bytes.Index(b, code)
		if i < 0 {
			return nil, nil
		}
		b = b[i+3:]
		end := bytes.Index(b, code)
		rest = b[len(b):]
		if end >= 0 {
			rest = b[end:]
		} else {
			end = len(b)
		}
		if nal = bytes.TrimRight(b[:end], "\x00"); len(nal) > 0 {
			return nal, rest
		}
		b = rest
	}
}

// Flush returns the frames that are still held back.
func (d *Decoder) Flush() ([]*vid.Frame, error) {
	d.out = d.out[:0]
	d.endPicture()
	d.flushOutput()
	d.collect(0)
	d.dropRefs()
	d.started = false
	return d.out, nil
}

// collect makes frames of the pictures that are done, and waits for some if
// more than keep are not.
func (d *Decoder) collect(keep int) {
	for len(d.queue) > 0 {
		p := d.queue[0]
		if len(d.queue) > keep {
			<-p.done
		} else {
			select {
			case <-p.done:
			default:
				return
			}
		}
		d.queue = d.queue[1:]
		f := &vid.Frame{Image: p.image(), PTS: p.pts, Duration: p.dur, Key: p.key, Damaged: p.damaged.Load(), OnRelease: p.release}
		d.out = append(d.out, f)
	}
}

// nal handles one NAL unit.
func (d *Decoder) nal(b []byte) error {
	if len(b) < 2 || b[0]&0x80 != 0 {
		return nil
	}
	kind := int(b[0] >> 1 & 63)
	if layer := b[0]&1<<5 | b[1]>>3; layer != 0 {
		return nil // an extension, such as a second view
	}
	d.temporal = int(b[1]&7) - 1
	switch {
	case coded(b):
		return d.slice(b, kind)
	case kind == nalSPS:
		raw := unescape(nil, b[2:])
		id, s, err := parseSPS(raw)
		if err != nil {
			return err
		}
		if d.sps[id] == nil || !bytes.Equal(raw, d.spsRaw[id]) {
			d.endPicture()
			d.sps[id], d.spsRaw[id] = s, raw
			clear(d.pps[:]) // they depend on it
		}
	case kind == nalPPS:
		raw := unescape(nil, b[2:])
		r := bitReader{b: raw}
		if id := r.ue(); id < 64 && !bytes.Equal(raw, d.ppsRaw[id]) {
			d.endPicture()
			d.ppsRaw[id], d.pps[id] = raw, nil
		}
	case kind == nalEndSeq || kind == nalEndBits:
		d.endPicture()
		d.started = false
	case kind == nalSuffix && d.onSuffix != nil && d.cur != nil:
		d.onSuffix(d.cur, b)
	}
	return nil
}

// loadPPS parses the picture parameter set of a slice if that has not been
// done. It has to wait for the sequence parameter set.
func (d *Decoder) loadPPS(b []byte, kind int) error {
	r := bitReader{b: b}
	r.bit()
	if intraPicture(kind) {
		r.bit()
	}
	id := r.ue()
	if id > 63 || d.pps[id] != nil || d.ppsRaw[id] == nil {
		return nil
	}
	p, err := parsePPS(d.ppsRaw[id], &d.sps)
	d.pps[id] = p
	return err
}

func (d *Decoder) slice(b []byte, kind int) error {
	first := b[2]&0x80 != 0
	if first {
		d.endPicture()
		d.skipping = false
	} else if d.skipping {
		return nil
	}
	data := unescape(make([]byte, 0, len(b)+8), b[2:])
	if err := d.loadPPS(data, kind); err != nil {
		d.lossy = true
		return err
	}
	s, _, err := parseSlice(data, kind, &d.pps, d.last)
	if err != nil {
		d.lossy = true
		if d.cur != nil {
			d.cur.damaged.Store(true)
		}
		return err
	}
	if d.cur == nil {
		if s.dependent {
			d.lossy = true
			return broken("dependent slice without the one before")
		}
		p := d.startPicture(s)
		if p == nil {
			d.skipping = true
			return nil
		}
		d.cur = p
	}
	p := d.cur
	if !s.dependent {
		if d.last != nil {
			if s.pps != d.last.pps || s.addr <= d.last.addr || s.lsb != d.last.lsb {
				p.damaged.Store(true)
				return broken("slice out of order")
			}
		} else if s.sps != p.sps {
			return broken("slices of different sequences")
		}
		s.poc = p.poc
		if s.kind != sliceI {
			if err := d.buildLists(s.header, p); err != nil {
				p.damaged.Store(true)
				return err
			}
		}
	} else if s.addr <= d.last.addr {
		p.damaged.Store(true)
		return broken("slice out of order")
	}
	if d.lossy {
		p.damaged.Store(true)
		d.lossy = false
	}
	d.last = s
	p.slices = append(p.slices, s)
	return nil
}

// endPicture starts to decode the current picture and queues it for output.
func (d *Decoder) endPicture() {
	p := d.cur
	if p == nil {
		return
	}
	s := d.last
	d.cur, d.last = nil, nil
	if s == nil { // no slice was good
		p.release()
		d.lossy = true
		return
	}
	shown := s.output
	d.launch(p)
	p.short = true
	p.retain()
	d.refs = append(d.refs, p)
	if len(d.refs) > 16 { // only broken streams keep so many
		d.refs[0].short, d.refs[0].long = false, false
		d.refs[0].release()
		d.refs = append(d.refs[:0], d.refs[1:]...)
	}
	if !shown {
		p.release()
		return
	}
	for _, q := range d.waiting {
		q.latency++
	}
	p.waiting = true
	d.waiting = append(d.waiting, p) // takes over the first use
	d.bump(p.sps, false)
}

// launch decodes a picture, on another goroutine if there may be more than
// one.
func (d *Decoder) launch(p *picture) {
	p.retain()
	if d.limit == 1 {
		w := d.worker()
		w.decode(p)
		d.idle <- w
		return
	}
	for len(d.running) >= d.limit {
		<-d.running[0].done
		d.running = d.running[1:]
	}
	d.running = append(d.running, p)
	w := d.worker()
	go func() {
		w.decode(p)
		d.idle <- w
	}()
}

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
