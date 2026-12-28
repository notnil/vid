package h264

import (
	"errors"
	"fmt"
	"image"
	"image/color"
	"runtime"
	"time"

	"github.com/notnil/vid"
)

// EncoderOptions configure an encoder. Width and Height are required.
type EncoderOptions struct {
	Width, Height int

	// RateNum and RateDen are the frames per second as a fraction. The default
	// is 30. They are a hint for players and for rate control; the times of
	// the frames decide.
	RateNum, RateDen int

	// Quality is the constant rate factor, on the scale that is common for
	// H.264: from 1 for the best quality to 51 for the smallest file. Six more
	// halve the size, roughly. The default is 23.
	Quality int

	// Bitrate, if it is not zero, is the average number of bits per second to
	// aim for. Quality is not used then.
	Bitrate int

	// Effort is how hard the encoder looks for savings, from 1 for the fastest
	// to 9 for the smallest files. The default is 5.
	Effort int

	// KeyInterval is the largest distance between key frames. The default is
	// 250. Scene changes start with a key frame as well.
	KeyInterval int

	// LowLatency makes the encoder return the packet of each frame at once.
	// It then does without B frames and without looking ahead, which costs
	// quality, and uses no more than one CPU.
	LowLatency bool

	// StartCodes selects packets that begin with start codes and carry the
	// parameter sets, for raw .264 files and transport streams. Packets for
	// MP4 and Matroska files, the default, do not.
	StartCodes bool

	// Workers limits the number of frames that are encoded at once. The
	// default is GOMAXPROCS. The output does not depend on it.
	Workers int
}

var efforts = [10]tuning{
	1: {refs: 1, span: 2, half: 1, quarter: 1, bframes: 0, ahead: 10},
	2: {refs: 1, span: 4, half: 1, quarter: 1, bframes: 3, ahead: 20},
	3: {refs: 1, span: 6, half: 2, quarter: 2, small: true, bframes: 3, ahead: 25},
	4: {refs: 2, span: 8, half: 2, quarter: 2, small: true, bframes: 3, ahead: 30},
	5: {refs: 2, span: 8, half: 2, quarter: 2, small: true, rate: 1, trellis: true, bframes: 3, ahead: 40},
	6: {refs: 3, span: 8, half: 2, quarter: 2, small: true, rate: 1, trellis: true, bframes: 3, ahead: 40},
	7: {refs: 4, span: 12, half: 2, quarter: 3, small: true, rate: 2, trellis: true, bframes: 3, ahead: 50},
	8: {refs: 6, span: 16, half: 3, quarter: 3, small: true, rate: 3, trellis: true, bframes: 5, ahead: 60},
	9: {refs: 12, span: 24, half: 4, quarter: 4, small: true, rate: 4, trellis: true, bframes: 7, ahead: 60},
}

// Encoder is an H.264 encoder for the High profile with 4:2:0 color and eight
// bits. It implements vid.Encoder.
type Encoder struct {
	o    EncoderOptions
	tune tuning
	sps  *sps
	pps  *pps
	sets [2][]byte // the parameter sets

	look    lookahead
	refs    []*surface // that the decoder has, in the order of coding
	running []*job
	idle    []*encWorker
	out     []vid.Packet
	times   []time.Duration // PTS of the frames that wait

	frameNum int
	idrID    int
	origin   int // number of the last IDR frame
	nextID   int32
	coded    int
	input    int
	rate     rateControl
	yuv      *image.YCbCr
	delay    time.Duration
	last     time.Duration
	err      error
}

// NewEncoder returns an encoder.
func NewEncoder(o EncoderOptions) (*Encoder, error) {
	if o.Width <= 0 || o.Height <= 0 || o.Width > 16384 || o.Height > 16384 {
		return nil, fmt.Errorf("h264: cannot encode pictures of %dx%d", o.Width, o.Height)
	}
	if o.RateNum <= 0 || o.RateDen <= 0 {
		o.RateNum, o.RateDen = 30, 1
	}
	if o.Quality == 0 {
		o.Quality = 23
	}
	if o.Effort == 0 {
		o.Effort = 5
	}
	if o.KeyInterval <= 0 {
		o.KeyInterval = 250
	}
	if o.Workers <= 0 {
		o.Workers = runtime.GOMAXPROCS(0)
	}
	if o.Quality < 1 || o.Quality > 51 || o.Effort < 1 || o.Effort > 9 || o.Bitrate < 0 {
		return nil, errors.New("h264: options out of range")
	}
	e := &Encoder{o: o, tune: efforts[o.Effort]}
	if o.LowLatency {
		e.tune.bframes, e.tune.ahead = 0, 0
		e.o.Workers = 1
	}
	if err := e.makeSets(); err != nil {
		return nil, err
	}
	e.look.init(e)
	e.rate.init(e)
	e.delay = time.Duration(e.sps.reorder) * time.Second * time.Duration(o.RateDen) / time.Duration(o.RateNum)
	return e, nil
}

// levelLimits has macroblocks per second, per frame, and in the buffer of
// reference frames, then the bit rate for the High profile in units of 1250.
var levelLimits = []struct{ level, perSecond, perFrame, buffer, rate int }{
	{10, 1485, 99, 396, 64}, {11, 3000, 396, 900, 192}, {12, 6000, 396, 2376, 384}, {13, 11880, 396, 2376, 768},
	{20, 11880, 396, 2376, 2000}, {21, 19800, 792, 4752, 4000}, {22, 20250, 1620, 8100, 4000},
	{30, 40500, 1620, 8100, 10000}, {31, 108000, 3600, 18000, 14000}, {32, 216000, 5120, 20480, 20000},
	{40, 245760, 8192, 32768, 20000}, {41, 245760, 8192, 32768, 50000}, {42, 522240, 8704, 34816, 50000},
	{50, 589824, 22080, 110400, 135000}, {51, 983040, 36864, 184320, 240000}, {52, 2073600, 36864, 184320, 240000},
	{60, 4177920, 139264, 696320, 240000}, {61, 8355840, 139264, 696320, 480000}, {62, 16711680, 139264, 696320, 800000},
}

// makeSets builds the parameter sets.
func (e *Encoder) makeSets() error {
	mbw, mbh := (e.o.Width+15)/16, (e.o.Height+15)/16
	// Reference frames: those of list 0, the one of list 1, and the one
	// between them.
	refs := e.tune.refs
	reorder := 0
	if e.tune.bframes > 0 {
		refs++
		reorder = 1
		if e.tune.bframes > 1 {
			refs, reorder = refs+1, 2
		}
	}
	level := 0
	for {
		l := levelLimits[level]
		enough := mbw*mbh <= l.perFrame && mbw*mbh*e.o.RateNum <= l.perSecond*e.o.RateDen &&
			e.o.Bitrate <= l.rate*1250 && mbw*mbw <= 8*l.perFrame && mbh*mbh <= 8*l.perFrame
		if enough && (refs*mbw*mbh <= l.buffer || l.level >= 30 && min(l.buffer/(mbw*mbh), 16) >= 4) {
			refs = min(refs, l.buffer/(mbw*mbh), 16)
			break
		}
		if level++; level == len(levelLimits) {
			return fmt.Errorf("h264: %dx%d at %d/%d frames per second: %w", e.o.Width, e.o.Height, e.o.RateNum, e.o.RateDen, vid.ErrUnsupported)
		}
	}
	var w bitWriter
	w.bits(nalSPS|3<<5, 8)
	w.bits(100, 8)
	w.bits(0, 8)
	w.bits(uint32(levelLimits[level].level), 8)
	w.ue(0)
	w.ue(1) // 4:2:0
	w.ue(0)
	w.ue(0)
	w.bits(0, 2)
	w.ue(4) // frame_num has 8 bits
	w.ue(0)
	w.ue(6) // the order count has 10
	w.ue(refs)
	w.flag(false)
	w.ue(mbw - 1)
	w.ue(mbh - 1)
	w.flag(true) // frames only
	w.flag(true) // direct_8x8_inference_flag
	crop := e.o.Width%16 != 0 || e.o.Height%16 != 0
	w.flag(crop)
	if crop {
		w.ue(0)
		w.ue((16*mbw - e.o.Width) / 2)
		w.ue(0)
		w.ue((16*mbh - e.o.Height) / 2)
	}
	w.flag(true) // VUI
	w.bits(0, 4)
	w.flag(true)
	w.bits(uint32(e.o.RateDen), 32)
	w.bits(uint32(2*e.o.RateNum), 32)
	w.flag(false)
	w.bits(0, 3)
	w.flag(true) // limits
	w.flag(true)
	w.ue(0)
	w.ue(0)
	w.ue(10)
	w.ue(10)
	w.ue(reorder)
	w.ue(max(refs, reorder))
	w.end()
	e.sets[0] = appendEscaped(nil, w.b)

	w = bitWriter{}
	w.bits(nalPPS|3<<5, 8)
	w.ue(0)
	w.ue(0)
	w.flag(true) // CABAC
	w.flag(false)
	w.ue(0)
	w.ue(0)
	w.ue(0)
	w.bits(0, 3)
	w.se(0)
	w.se(0)
	w.se(0)
	w.flag(true) // deblocking control
	w.flag(false)
	w.flag(false)
	w.flag(true) // 8x8 transform
	w.flag(false)
	w.se(0)
	w.end()
	e.sets[1] = appendEscaped(nil, w.b)

	_, s, err := parseSPS(unescape(nil, e.sets[0][1:]))
	if err != nil {
		return err
	}
	var all [32]*sps
	all[0] = s
	_, p, err := parsePPS(unescape(nil, e.sets[1][1:]), &all)
	e.sps, e.pps = s, p
	return err
}

// Stream describes the output. Its Config is the decoder configuration record
// for MP4 and Matroska files, or the parameter sets with start codes if the
// option StartCodes is set.
func (e *Encoder) Stream() vid.Stream {
	s := vid.Stream{Codec: vid.H264, Width: e.o.Width, Height: e.o.Height}
	a, b := e.sets[0], e.sets[1]
	if e.o.StartCodes {
		s.Config = append(append(append([]byte{0, 0, 0, 1}, a...), 0, 0, 0, 1), b...)
		return s
	}
	s.Config = append([]byte{1, a[1], a[2], a[3], 0xFF, 0xE1, byte(len(a) >> 8), byte(len(a))}, a...)
	s.Config = append(append(s.Config, 1, byte(len(b)>>8), byte(len(b))), b...)
	s.Config = append(s.Config, 0xFC|1, 0xF8, 0xF8, 0)
	return s
}

// Encode takes the next frame. Its image should be an *image.YCbCr with 4:2:0
// subsampling; other images are converted with the BT.601 matrix. Its size
// must be that of the options.
func (e *Encoder) Encode(f *vid.Frame) ([]vid.Packet, error) {
	e.out = e.out[:0]
	if e.err != nil {
		return nil, e.err
	}
	b := f.Image.Bounds()
	if b.Dx() != e.o.Width || b.Dy() != e.o.Height {
		return nil, fmt.Errorf("h264: a frame of %dx%d in a stream of %dx%d", b.Dx(), b.Dy(), e.o.Width, e.o.Height)
	}
	if e.input > 0 && f.PTS <= e.last {
		return nil, fmt.Errorf("h264: the frame at %v does not come after the one at %v", f.PTS, e.last)
	}
	e.last = f.PTS
	m, ok := f.Image.(*image.YCbCr)
	if !ok || m.SubsampleRatio != image.YCbCrSubsampleRatio420 {
		if e.yuv == nil {
			e.yuv = image.NewYCbCr(image.Rect(0, 0, e.o.Width, e.o.Height), image.YCbCrSubsampleRatio420)
		}
		convert(e.yuv, f.Image)
		m = e.yuv
	}
	src := newSource(m, e.sps.mbw, e.sps.mbh)
	src.pts, src.dur, src.force, src.number = f.PTS, f.Duration, f.Key, e.input
	e.times = append(e.times, f.PTS)
	e.input++
	e.look.push(src)
	e.advance(false)
	return e.out, nil
}

// Flush returns the remaining packets. The next frame starts anew.
func (e *Encoder) Flush() ([]vid.Packet, error) {
	e.out = e.out[:0]
	e.advance(true)
	for len(e.running) > 0 {
		e.collect()
	}
	for _, r := range e.refs {
		r.release()
	}
	e.refs = nil
	e.look.reset()
	return e.out, nil
}

// advance encodes the frames that the lookahead has decided about.
func (e *Encoder) advance(flush bool) {
	for {
		group := e.look.next(flush)
		if group == nil {
			break
		}
		for _, f := range group {
			e.start(f)
		}
	}
	for len(e.running) > 0 {
		select {
		case <-e.running[0].done:
			e.collect()
			continue
		default:
		}
		if !e.o.LowLatency {
			break
		}
		e.collect()
	}
}

// start encodes a frame, once there is a worker for it.
func (e *Encoder) start(f *source) {
	for len(e.running) >= e.o.Workers {
		e.collect()
	}
	// Decoding times are the presentation times in order, moved back so that
	// each frame is decoded before it is shown.
	if e.coded == 0 && e.sps.reorder < len(e.times) {
		e.delay = e.times[e.sps.reorder] - e.times[0]
	}
	e.coded++
	dts := e.times[0] - e.delay
	e.times = append(e.times[:0], e.times[1:]...)
	if f.idr {
		for _, r := range e.refs {
			r.release()
		}
		e.refs = e.refs[:0]
		e.frameNum = 0
		e.origin = f.number
		e.idrID = (e.idrID + 1) & 0xFFFF
	}
	s := &slice{pps: e.pps, sps: e.sps, idr: f.idr, kind: f.kind, frameNum: e.frameNum & 255, idrID: e.idrID,
		number: 1, spatial: true}
	if f.refer {
		s.refIDC = 2
		if f.idr {
			s.refIDC = 3
		} else if f.kind == sliceB {
			s.refIDC = 1
		}
	}
	order := int32(2 * (f.number - e.origin))
	s.poc = order & 1023
	e.nextID++
	cur := newSurface(e.sps, e.nextID&(1<<28-1), f.refer)
	cur.poc = [2]int32{order, order}
	cur.frameNum = e.frameNum
	j := &job{src: f, cur: cur, s: s, dts: dts, done: make(chan struct{})}
	e.lists(j)
	j.hints[0], j.hints[1] = f.hint(j, 0), f.hint(j, 1)
	e.rate.choose(e, j)
	s.qp = j.qp
	if s.kind == sliceB {
		s.dirs = newDirectTables(s, cur.picture)
	}
	j.header = e.sliceHeader(j)
	if e.o.StartCodes {
		if f.idr {
			for _, set := range e.sets {
				j.prefix = append(append(j.prefix, 0, 0, 0, 1), set...)
			}
		}
		j.prefix = append(j.prefix, 0, 0, 0, 1)
	} else {
		j.prefix = make([]byte, 4)
	}
	// Later frames may need this one, and this one needs its references.
	for _, l := range j.refs {
		for _, r := range l {
			r.retain()
		}
	}
	if f.refer {
		if len(e.refs) == e.sps.refs {
			e.refs[0].release()
			e.refs = append(e.refs[:0], e.refs[1:]...)
		}
		cur.retain()
		e.refs = append(e.refs, cur)
		e.frameNum++
	}
	var x *encWorker
	if n := len(e.idle); n > 0 {
		x, e.idle = e.idle[n-1], e.idle[:n-1]
	} else {
		x = newEncWorker(&e.tune)
	}
	e.running = append(e.running, j)
	x.number = len(e.running)
	run := func() {
		x.encode(j)
		for _, l := range j.refs {
			for _, r := range l {
				r.release()
			}
		}
		cur.release()
		close(j.done)
	}
	j.worker = x
	if e.o.Workers == 1 {
		run()
	} else {
		go run()
	}
}

// lists chooses the references of a picture.
func (e *Encoder) lists(j *job) {
	s := j.s
	if s.kind == sliceI {
		return
	}
	now := j.cur.poc[0]
	var before, after []*surface
	for _, r := range e.refs {
		if r.poc[0] < now {
			before = append(before, r)
		} else {
			after = append(after, r)
		}
	}
	// Nearest first.
	for i := range before {
		for k := i; k > 0 && before[k].poc[0] > before[k-1].poc[0]; k-- {
			before[k], before[k-1] = before[k-1], before[k]
		}
	}
	for i := range after {
		for k := i; k > 0 && after[k].poc[0] < after[k-1].poc[0]; k-- {
			after[k], after[k-1] = after[k-1], after[k]
		}
	}
	j.refs[0] = before[:min(len(before), e.tune.refs)]
	if s.kind == sliceB {
		j.refs[1] = after[:min(len(after), 1)]
	}
	for l := range j.refs {
		s.refs[l] = len(j.refs[l])
		for i, r := range j.refs[l] {
			s.lists[l][i] = ref{pic: r.picture, part: whole}
		}
	}
}

// sliceHeader writes the header of the NAL unit and the slice.
func (e *Encoder) sliceHeader(j *job) []byte {
	s := j.s
	var w bitWriter
	kind := nalSlice
	if s.idr {
		kind = nalIDR
	}
	w.bits(uint32(s.refIDC<<5|kind), 8)
	w.ue(0)
	w.ue(s.kind + 5)
	w.ue(0)
	w.bits(uint32(s.frameNum), 8)
	if s.idr {
		w.ue(s.idrID)
	}
	w.bits(uint32(s.poc), 10)
	if s.kind == sliceB {
		w.flag(true)
	}
	if s.kind != sliceI {
		w.flag(true)
		w.ue(s.refs[0] - 1)
		if s.kind == sliceB {
			w.ue(s.refs[1] - 1)
		}
		e.reorder(&w, j)
	}
	if s.refIDC > 0 {
		if s.idr {
			w.bits(0, 2)
		} else {
			w.flag(false) // the oldest reference leaves
		}
	}
	if s.kind != sliceI {
		w.ue(0) // cabac_init_idc
	}
	w.se(s.qp - 26)
	w.ue(s.noFilter)
	if s.noFilter == 0 {
		w.se(s.alpha / 2)
		w.se(s.beta / 2)
	}
	for w.free > 0 {
		w.bits(1, 1)
	}
	return w.b
}

// reorder writes the commands that turn the initial reference lists into the
// ones of the picture.
func (e *Encoder) reorder(w *bitWriter, j *job) {
	s := j.s
	for l := range s.kindLists() {
		list := j.refs[l]
		same := true
		if s.kind == sliceP {
			// The initial order is that of coding, backwards.
			for i, r := range list {
				same = same && r == e.refs[len(e.refs)-1-i]
			}
		} // for B pictures it is the order that we use
		w.flag(!same)
		if same {
			continue
		}
		at := s.frameNum
		for _, r := range list {
			n := r.frameNum & 255
			d := n - at
			at = n
			if d < 0 {
				w.ue(0)
				w.ue(-d - 1)
			} else {
				w.ue(1)
				w.ue(d - 1)
			}
		}
		w.ue(3)
	}
}

// collect waits for the oldest running job and returns its packet.
func (e *Encoder) collect() {
	j := e.running[0]
	<-j.done
	e.running = append(e.running[:0], e.running[1:]...)
	e.idle = append(e.idle, j.worker)
	if !e.o.StartCodes {
		n := len(j.out) - 4
		j.out[0], j.out[1], j.out[2], j.out[3] = byte(n>>24), byte(n>>16), byte(n>>8), byte(n)
	}
	e.out = append(e.out, vid.Packet{Data: j.out, PTS: j.src.pts, DTS: min(j.dts, j.src.pts), Duration: j.src.dur, Key: j.src.idr})
	refPool.Put(j.qps)
	j.src.release()
}

// convert fills a 4:2:0 image.
func convert(dst *image.YCbCr, m image.Image) {
	b := m.Bounds()
	w, h := b.Dx(), b.Dy()
	if s, ok := m.(*image.YCbCr); ok {
		for y := range h {
			copy(dst.Y[y*dst.YStride:][:w], s.Y[s.YOffset(b.Min.X, b.Min.Y+y):])
		}
		for y := range (h + 1) / 2 {
			for x := range (w + 1) / 2 {
				x0, y0 := b.Min.X+2*x, b.Min.Y+2*y
				x1, y1 := min(x0+1, b.Max.X-1), min(y0+1, b.Max.Y-1)
				o := [4]int{s.COffset(x0, y0), s.COffset(x1, y0), s.COffset(x0, y1), s.COffset(x1, y1)}
				cb, cr := 2, 2
				for _, i := range o {
					cb += int(s.Cb[i])
					cr += int(s.Cr[i])
				}
				k := y*dst.CStride + x
				dst.Cb[k], dst.Cr[k] = uint8(cb>>2), uint8(cr>>2)
			}
		}
		return
	}
	at := func(x, y int) (r, g, b uint8) {
		c := color.RGBAModel.Convert(m.At(x, y)).(color.RGBA)
		return c.R, c.G, c.B
	}
	switch s := m.(type) {
	case *image.RGBA:
		at = func(x, y int) (r, g, b uint8) {
			p := s.Pix[s.PixOffset(x, y):][:3]
			return p[0], p[1], p[2]
		}
	case *image.NRGBA:
		if s.Opaque() {
			at = func(x, y int) (r, g, b uint8) {
				p := s.Pix[s.PixOffset(x, y):][:3]
				return p[0], p[1], p[2]
			}
		}
	}
	for y := 0; y < h; y += 2 {
		for x := 0; x < w; x += 2 {
			cb, cr, n := 0, 0, 0
			for i := range 4 {
				px, py := x+i&1, y+i>>1
				if px >= w || py >= h {
					continue
				}
				l, u, v := color.RGBToYCbCr(at(b.Min.X+px, b.Min.Y+py))
				dst.Y[py*dst.YStride+px] = l
				cb, cr, n = cb+int(u), cr+int(v), n+1
			}
			k := y/2*dst.CStride + x/2
			dst.Cb[k], dst.Cr[k] = uint8((cb+n/2)/n), uint8((cr+n/2)/n)
		}
	}
}
