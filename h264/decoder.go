// Package h264 decodes and encodes H.264 video, also known as AVC.
//
// The decoder reads all profiles up to High 4:4:4 Predictive, with samples of
// 8 to 14 bits. Pictures are decoded on several goroutines at once.
package h264

import (
	"bytes"
	"image"
	"math"
	"time"

	"github.com/notnil/vid"
	"github.com/notnil/vid/internal/par"
)

func init() {
	vid.RegisterDecoder(vid.H264, func(s vid.Stream) (vid.Decoder, error) {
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

// Decoder decodes an H.264 stream. It implements vid.Decoder.
type Decoder struct {
	sps     [32]*sps
	spsRaw  [32][]byte
	pps     [256]*pps
	ppsRaw  [256][]byte
	lengths int // size of the length before NAL units, or zero for start codes

	refs    []*picture
	waiting []*picture // for output, in decoding order
	cur     *picture
	last    *slice // the last slice of the current picture
	open    bool   // the current field may get more slices
	reset   bool   // the picture resets the order count
	partial *slice // a slice whose data partitions follow

	order        orderState
	prevFrameNum int
	started      bool
	nextID       int32
	blank        *picture
	lossy        bool // something is missing

	limit   int
	running []*picture // in decoding order
	idle    chan *worker
	made    int
	queue   []*picture // in the order of output
	out     []*vid.Frame

	pts, dur time.Duration
	key      bool
}

// NewDecoder returns a decoder. Config is the AVCDecoderConfigurationRecord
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
	if len(config) < 7 || config[0] != 1 {
		return nil, broken("decoder configuration")
	}
	d.lengths = int(config[4]&3) + 1
	b := config[5:]
	for _, mask := range []byte{31, 255} {
		if len(b) == 0 {
			break
		}
		n := int(b[0] & mask)
		b = b[1:]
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

// Decode takes the NAL units of one frame or field.
func (d *Decoder) Decode(p vid.Packet) ([]*vid.Frame, error) {
	d.pts, d.dur, d.key = p.PTS, p.Duration, p.Key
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
	d.endField()
	if d.cur != nil && d.cur.coded == whole {
		d.endPicture()
	}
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

// Flush returns the frames that are still held back.
func (d *Decoder) Flush() ([]*vid.Frame, error) {
	d.out = d.out[:0]
	d.endField()
	d.endPicture()
	d.flushOutput()
	d.collect(0)
	d.dropAll()
	d.order, d.prevFrameNum, d.started = orderState{}, 0, false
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

// image is the visible part of the picture.
func (p *picture) image() image.Image {
	c := p.sps.crop
	r := image.Rect(0, 0, c.Dx(), c.Dy())
	at := c.Min.Y*p.stride[0] + c.Min.X
	ratio := image.YCbCrSubsampleRatio420
	sx, sy := 2, 2
	switch p.sps.chroma {
	case 2:
		ratio, sy = image.YCbCrSubsampleRatio422, 1
	case 3:
		ratio, sx, sy = image.YCbCrSubsampleRatio444, 1, 1
	}
	ct := c.Min.Y/sy*p.stride[1] + c.Min.X/sx
	switch {
	case p.p16[0] != nil:
		m := &vid.YCbCr16{Y: p.p16[0][at:], YStride: p.stride[0], CStride: p.stride[1], SubsampleRatio: ratio,
			Rect: r, Depth: p.sps.depth[0], Mono: p.sps.chroma == 0}
		if !m.Mono {
			m.Cb, m.Cr = p.p16[1][ct:], p.p16[2][ct:]
		}
		return m
	case p.sps.chroma == 0:
		return &image.Gray{Pix: p.p8[0][at:], Stride: p.stride[0], Rect: r}
	}
	return &image.YCbCr{Y: p.p8[0][at:], Cb: p.p8[1][ct:], Cr: p.p8[2][ct:], YStride: p.stride[0], CStride: p.stride[1],
		SubsampleRatio: ratio, Rect: r}
}

// nal handles one NAL unit.
func (d *Decoder) nal(b []byte) error {
	if len(b) < 2 {
		return nil
	}
	refIDC, kind := int(b[0]>>5&3), int(b[0]&31)
	switch kind {
	case nalSlice, nalIDR, nalPartA:
		data := unescape(make([]byte, 0, len(b)+8), b[1:])
		if err := d.loadPPS(data); err != nil {
			return err
		}
		s, err := d.parseSlice(kind, refIDC, data)
		if s == nil {
			d.lossy = d.lossy || err != nil
			return err
		}
		d.partial = nil
		if kind == nalPartA {
			r := bitReader{data: data, pos: s.pos}
			s.partID = int(r.ue())
			s.pos = r.pos
			s.partitioned = true
			d.partial = s
		}
		return d.slice(s)
	case nalPartB, nalPartC:
		s := d.partial
		if s == nil {
			return nil
		}
		r := bitReader{data: unescape(nil, b[1:])}
		if int(r.ue()) != s.partID {
			return nil
		}
		if s.pps.redundant {
			r.ue()
		}
		s.parts[kind-nalPartB] = r
	case nalSPS:
		raw := unescape(nil, b[1:])
		id, s, err := parseSPS(raw)
		if err != nil {
			return err
		}
		if d.sps[id] == nil || !bytes.Equal(raw, d.spsRaw[id]) {
			d.sps[id], d.spsRaw[id] = s, raw
			clear(d.pps[:]) // they depend on it
		}
	case nalPPS:
		raw := unescape(nil, b[1:])
		r := bitReader{data: raw}
		if id := r.ue(); id < 256 && !bytes.Equal(raw, d.ppsRaw[id]) {
			d.ppsRaw[id], d.pps[id] = raw, nil
		}
	case nalEndSeq:
		d.endField()
		d.endPicture()
	}
	return nil
}

// loadPPS parses the picture parameter set of a slice if that has not been
// done. It has to wait for the sequence parameter set.
func (d *Decoder) loadPPS(data []byte) error {
	r := bitReader{data: data}
	r.ue()
	r.ue()
	id := r.ue()
	if id > 255 || d.pps[id] != nil || d.ppsRaw[id] == nil {
		return nil
	}
	_, p, err := parsePPS(d.ppsRaw[id], &d.sps)
	d.pps[id] = p
	return err
}

// starts reports if s is the first slice of a picture (clause 7.4.1.2.4).
func (s *slice) starts(prev *slice) bool {
	return prev == nil || s.frameNum != prev.frameNum || s.pps != prev.pps && s.pps.sps != prev.pps.sps ||
		s.field != prev.field || s.bottom != prev.bottom || (s.refIDC == 0) != (prev.refIDC == 0) ||
		s.idr != prev.idr || s.idr && s.idrID != prev.idrID ||
		s.poc != prev.poc || s.deltaPOC != prev.deltaPOC
}

func (d *Decoder) slice(s *slice) error {
	if !d.started {
		// Begin with a picture that needs no other, or make do with what
		// comes if a stream has none.
		if s.kind != sliceI {
			d.lossy = true
		}
		d.started = true
		d.prevFrameNum = s.frameNum
	}
	if !d.open || s.starts(d.last) {
		d.endField()
		second := d.cur != nil && s.field && d.cur.fields && d.cur.coded != whole &&
			d.cur.coded != s.part() && d.cur.frameNum == s.frameNum && d.cur.sps == s.sps && !s.idr
		if !second {
			d.endPicture()
			if s.idr {
				d.prevFrameNum = 0
				if s.frameNum != 0 {
					d.lossy = true
				}
			}
			if len(d.refs) > 0 && d.refs[0].sps != s.sps {
				d.dropAll()
			}
			d.lost(s)
			d.cur = d.newPicture(s.sps, true)
			d.cur.frameNum = s.frameNum
			d.cur.fields = s.field
			d.cur.pts, d.cur.dur = d.pts, d.dur
			d.cur.key = s.idr || d.key
			if d.lossy {
				d.cur.damaged.Store(true)
				d.lossy = false
			}
		}
		poc := d.orderCount(s)
		if s.field {
			f := 0
			if s.bottom {
				f = 1
			}
			d.cur.poc[f] = poc[f]
			if !second {
				d.cur.poc[1-f] = poc[f]
			}
		} else {
			d.cur.poc = poc
		}
		d.open = true
	}
	d.last = s
	p := d.cur
	if s.kind != sliceI {
		d.buildLists(s, p)
		if s.kind == sliceB {
			s.dirs = newDirectTables(s, p)
		}
		for l := range s.kindLists() {
			for i := range s.lists[l][:s.refs[l]] {
				s.lists[l][i].pic.retain()
			}
		}
	}
	if d.lossy {
		p.damaged.Store(true)
		d.lossy = false
	}
	f := 0
	if s.bottom {
		f = 1
	}
	s.number = len(p.slices[0]) + len(p.slices[1]) + 1
	if s.number >= lostOwner {
		return broken("too many slices")
	}
	p.slices[f] = append(p.slices[f], s)
	return nil
}

// part is the part of a frame that the slice belongs to.
func (s *slice) part() uint8 {
	switch {
	case !s.field:
		return whole
	case s.bottom:
		return bottom
	}
	return top
}

// endField updates the references after the last slice of a field or frame.
func (d *Decoder) endField() {
	if !d.open {
		return
	}
	d.open = false
	s, p := d.last, d.cur
	second := p.coded != 0
	p.coded |= s.part()
	if s.idr {
		d.flushOutput()
	}
	d.reset = false
	d.mark(s, p, second)
	if s.refIDC != 0 {
		d.prevFrameNum = s.frameNum
	}
	if d.reset {
		d.flushOutput()
		// The picture becomes the start of the count, as if it were an IDR.
		if s.field {
			p.poc = [2]int32{}
			if !second {
				d.order.lsb = 0
			}
		} else {
			low := min(p.poc[0], p.poc[1])
			p.poc[0] -= low
			p.poc[1] -= low
		}
		d.order = orderState{}
		if !s.bottom {
			d.order.lsb = p.poc[0]
		}
		d.prevFrameNum = 0
		p.frameNum = 0
	}
}

// endPicture starts to decode the current frame and queues it for output.
func (d *Decoder) endPicture() {
	p := d.cur
	if p == nil {
		return
	}
	d.cur, d.last = nil, nil
	d.launch(p)
	p.waiting = true
	d.waiting = append(d.waiting, p) // takes over the first use
	d.bump(p.sps)
}

// bump outputs pictures until the rest fits the decoded picture buffer
// (clause C.4.5.3).
func (d *Decoder) bump(s *sps) {
	size, reorder := s.maxFrames(), 16
	if s.reorder >= 0 {
		reorder = s.reorder
	}
	if s.pocType == 2 {
		reorder = 0
	}
	for len(d.waiting) > 0 {
		n := len(d.refs)
		for _, p := range d.waiting {
			if !p.reference() {
				n++
			}
		}
		if n <= size && len(d.waiting) <= reorder {
			return
		}
		d.output()
	}
}

// output queues the waiting picture that comes first.
func (d *Decoder) output() {
	best := 0
	for i, p := range d.waiting {
		if p.order() < d.waiting[best].order() {
			best = i
		}
	}
	p := d.waiting[best]
	p.waiting = false
	d.waiting = append(d.waiting[:best], d.waiting[best+1:]...)
	d.queue = append(d.queue, p)
}

func (d *Decoder) flushOutput() {
	for len(d.waiting) > 0 {
		d.output()
	}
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

// lostOwner marks macroblocks that were filled in.
const lostOwner = math.MaxUint16

// decode decodes a picture.
func (w *worker) decode(p *picture) {
	w.pic = p
	w.mbw, w.mbh = p.sps.mbw, p.sps.mbh
	n := w.mbw * w.mbh
	if len(w.owner) != n {
		w.owner, w.mbs = make([]uint16, n), make([]mbInfo, n)
	} else {
		clear(w.owner)
	}
	if p.p16[0] != nil {
		if w.rec16 == nil {
			w.rec16 = new(recon[uint16])
		}
		w.rec = w.rec16
	} else {
		if w.rec8 == nil {
			w.rec8 = new(recon[uint8])
		}
		w.rec = w.rec8
	}
	w.rec.start(p)
	if w.dirty {
		clear(w.coefs[:])
		w.dirty = false
	}
	w.coded = [3]uint16{}
	w.all = make([]*slice, len(p.slices[0])+len(p.slices[1]))
	for _, list := range p.slices {
		for _, s := range list {
			w.all[s.number-1] = s
		}
	}
	w.damage = false
	if !inOrder(p.slices[0]) || !inOrder(p.slices[1]) {
		// Broken streams may predict from samples that do not exist yet.
		for i := range 3 {
			clear(p.p8[i])
			clear(p.p16[i])
		}
	}
	order := [2]int{0, 1}
	if len(p.slices[0]) == 0 || len(p.slices[1]) > 0 && p.slices[1][0].number == 1 {
		order = [2]int{1, 0}
	}
	for _, f := range order {
		if len(p.slices[f]) > 0 {
			w.decodeSlices(p.slices[f])
		}
	}
	if p.fields && p.coded != whole {
		w.double(p)
	}
	if w.damage {
		p.damaged.Store(true)
	}
	for _, s := range w.all {
		for l := range s.lists {
			for i := range s.lists[l] {
				if r := s.lists[l][i].pic; r != nil {
					r.release()
				}
			}
		}
	}
	p.slices = [2][]*slice{}
	w.all, w.s, w.pic = nil, nil, nil
	p.finish()
	close(p.done)
	p.release()
}

// inOrder reports if the slices of a frame or field follow each other.
func inOrder(list []*slice) bool {
	for i, s := range list {
		if s.pps.groups != nil || i > 0 && s.first <= list[i-1].first {
			return false
		}
	}
	return true
}

// decodeSlices decodes the slices of a frame or field.
func (w *worker) decodeSlices(list []*slice) {
	first := list[0]
	w.s = first
	w.mbaff = first.sps.mbaff && !first.field
	w.total = w.mbw * w.mbh
	if first.field || w.mbaff {
		w.total /= 2
	}
	w.inOrder = inOrder(list)
	w.reached, w.rows = 0, 0
	for _, s := range list {
		start := s.first
		if w.mbaff {
			start /= 2
		}
		if w.inOrder && start > w.reached {
			w.fillGap(first, w.reached, start)
			w.reach(start)
		}
		if !w.decodeSlice(s) {
			w.damage = true
			if w.dirty {
				clear(w.coefs[:])
				w.dirty = false
			}
			w.coded = [3]uint16{}
			if w.intact {
				w.intact = false
				continue
			}
			// The macroblock that failed is not complete.
			w.owner[w.xy] = 0
			if w.mbaff && w.mby&1 == 1 {
				w.owner[w.xy-w.mbw] = 0
			}
		}
	}
	w.fillGap(first, 0, w.total)
	w.inOrder = true
	w.reach(w.total)
	w.finishRows(1 << 20)
}

// position moves to the macroblock, or the first of a pair, at an address.
func (w *worker) position(s *slice, addr int) {
	w.mbx, w.mby = addr%w.mbw, addr/w.mbw
	if s.field || w.mbaff {
		w.mby *= 2
		if s.bottom {
			w.mby++
		}
	}
	w.xy = w.mby*w.mbw + w.mbx
}

// fillGap replaces what is missing between two addresses.
func (w *worker) fillGap(s *slice, from, to int) {
	var ref *picture
	for a := from; a < to; a++ {
		w.position(s, a)
		n := 1
		if w.mbaff {
			n = 2
		}
		for range n {
			if w.owner[w.xy] == 0 {
				if ref == nil {
					ref = w.pic
					for _, s := range w.all {
						if s.kind != sliceI {
							ref = s.lists[0][0].pic
							break
						}
					}
				}
				w.damage = true
				w.owner[w.xy] = lostOwner
				w.field = s.field
				w.mbs[w.xy] = mbInfo{kind: mbInter}
				w.pic.kept[w.xy] = 0
				if s.field {
					w.mbs[w.xy].kind |= mbField
					w.pic.kept[w.xy] = keptField
				}
				for l := range 2 {
					*(*[4]int8)(w.pic.refIdx[l][4*w.xy:]) = [4]int8{-1, -1, -1, -1}
					*(*[4]int32)(w.pic.refIDs[l][4*w.xy:]) = [4]int32{-1, -1, -1, -1}
				}
				if ref != w.pic {
					ref.wait(16 * (w.mby | 1 + 1))
					w.rec.conceal(w, ref)
				} else {
					w.rec.conceal(w, nil)
				}
			}
			w.mby++
			w.xy += w.mbw
		}
	}
}

// reach notes that everything before an address is decoded, and filters the
// rows that are complete.
func (w *worker) reach(addr int) {
	if addr > w.reached {
		w.reached = addr
	}
	if w.inOrder && addr%w.mbw == 0 {
		// The last row waits, since prediction needs it unfiltered.
		w.finishRows(addr/w.mbw - 1)
	}
}

// finishRows filters rows of macroblocks, or of pairs, up to the given count.
func (w *worker) finishRows(n int) {
	total := w.total / w.mbw
	s, mbx, mby, xy, field := w.s, w.mbx, w.mby, w.xy, w.field
	for ; w.rows < min(n, total); w.rows++ {
		row := w.rows
		if s.field || w.mbaff {
			row *= 2
			if s.bottom {
				row++
			}
		}
		w.rec.deblock(w, row)
		if !s.field {
			done := 16 * (w.rows + 1)
			if w.mbaff {
				done *= 2
			}
			w.pic.advance(done - 8)
		}
	}
	w.s, w.mbx, w.mby, w.xy, w.field = s, mbx, mby, xy, field
}

// double fills in the missing field of a frame from the other one.
func (w *worker) double(p *picture) {
	from := 0
	if p.coded == bottom {
		from = 1
	}
	for i := range 3 {
		s := p.stride[i]
		if s == 0 {
			continue
		}
		rows := (max(len(p.p8[i]), len(p.p16[i])) - margin) / s
		for y := from; y < rows; y += 2 {
			if p.p8[i] != nil {
				copy(p.p8[i][(y^1)*s:][:s], p.p8[i][y*s:])
			} else {
				copy(p.p16[i][(y^1)*s:][:s], p.p16[i][y*s:])
			}
		}
	}
	for l := range 2 {
		for mby := from; mby < w.mbh; mby += 2 {
			a, b := mby*w.mbw, (mby^1)*w.mbw
			copy(p.kept[b:][:w.mbw], p.kept[a:])
			copy(p.mvs[l][16*b:][:16*w.mbw], p.mvs[l][16*a:])
			copy(p.refIdx[l][4*b:][:4*w.mbw], p.refIdx[l][4*a:])
			copy(p.refIDs[l][4*b:][:4*w.mbw], p.refIDs[l][4*a:])
		}
	}
}
