package h265

import (
	"errors"
	"fmt"
	"image"
	"math"
	"runtime"
	"time"

	"github.com/notnil/vid"
	"github.com/notnil/vid/internal/look"
	"github.com/notnil/vid/internal/mem"
)

// EncoderOptions configure an encoder. Width and Height are required.
type EncoderOptions struct {
	Width, Height int

	// RateNum and RateDen are the frames per second as a fraction. The default
	// is 30. They are a hint for players and for rate control; the times of
	// the frames decide.
	RateNum, RateDen int

	// Quality is the constant rate factor, on the scale that is common for
	// H.265: from 1 for the best quality to 51 for the smallest file. Six more
	// halve the size, roughly. The default is 28.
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
	// parameter sets, for raw .265 files and transport streams. Packets for
	// MP4 and Matroska files, the default, do not.
	StartCodes bool

	// Workers limits the number of frames that are encoded at once. The
	// default is GOMAXPROCS. The output does not depend on it.
	Workers int
}

// offsetAll brings sizes near the ones that other encoders have for the same
// constant rate factor. The lookahead makes up for it, as it only lowers
// quantizers.
const offsetAll = 7.5

var efforts = [10]tuning{
	1: {refs: 1, span: 2, half: 1, quarter: 1, merge: 2, bframes: 3, ahead: 10, step: 8, modes: 1, settle: 1, once: true, coarse: true, usual: 0.7, deeper: 1},
	2: {refs: 1, span: 4, half: 1, quarter: 1, merge: 2, bframes: 3, ahead: 20, step: 8, modes: 1, settle: 1, once: true, usual: 0.7, deeper: 1, offsets: 1},
	3: {refs: 1, span: 6, half: 2, quarter: 1, merge: 3, bframes: 3, ahead: 25, step: 4, modes: 1, settle: 1, once: true, usual: 0.6, deeper: 2, offsets: 2},
	4: {refs: 2, span: 6, half: 2, quarter: 2, merge: 3, bframes: 3, ahead: 30, step: 4, modes: 1, settle: 1, once: true, usual: 0.4, deeper: 2, offsets: 2},
	5: {refs: 2, span: 8, half: 2, quarter: 2, merge: 5, bframes: 3, ahead: 40, step: 4, modes: 2, settle: 1, offsets: 2, splitTx: true},
	6: {refs: 3, span: 8, half: 2, quarter: 2, merge: 5, bframes: 3, ahead: 40, step: 4, modes: 2, settle: 0.5, offsets: 2, splitTx: true, rect: true},
	7: {refs: 3, span: 12, half: 2, quarter: 2, merge: 5, bframes: 3, ahead: 50, step: 4, modes: 3, settle: 0.05, offsets: 2, splitTx: true, rect: true, skipTx: true},
	8: {refs: 4, span: 16, half: 3, quarter: 3, merge: 5, bframes: 3, ahead: 60, step: 4, modes: 4, offsets: 2, splitTx: true, rect: true, skipTx: true, allRefs: true},
	9: {refs: 6, span: 24, half: 4, quarter: 4, merge: 5, bframes: 3, ahead: 60, step: 2, modes: 6, offsets: 2, splitTx: true, rect: true, skipTx: true, allRefs: true, fullSkip: true},
}

// Encoder is an H.265 encoder for the Main profile, which has 4:2:0 color and
// eight bits. It implements vid.Encoder.
type Encoder struct {
	o    EncoderOptions
	tune tuning
	sps  *sps
	pps  *pps
	sets [3][]byte // the parameter sets

	look    look.Lookahead
	refs    []*surface // that the decoder has, in the order of coding
	running []*job
	idle    []*encWorker
	out     []vid.Packet
	times   []time.Duration // PTS of the frames that wait

	origin int // number of the last key frame
	input  int
	coded  int
	rate   look.Rate
	yuv    *image.YCbCr
	delay  time.Duration
	last   time.Duration
}

// NewEncoder returns an encoder.
func NewEncoder(o EncoderOptions) (*Encoder, error) {
	if o.Width <= 0 || o.Height <= 0 || o.Width > 8192 || o.Height > 8192 {
		return nil, fmt.Errorf("h265: cannot encode pictures of %dx%d", o.Width, o.Height)
	}
	if o.RateNum <= 0 || o.RateDen <= 0 {
		o.RateNum, o.RateDen = 30, 1
	}
	if o.Quality == 0 {
		o.Quality = 28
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
		return nil, errors.New("h265: options out of range")
	}
	e := &Encoder{o: o, tune: efforts[o.Effort]}
	if o.LowLatency {
		e.tune.bframes, e.tune.ahead = 0, 0
		e.o.Workers = 1
	}
	if o.Bitrate > 0 {
		e.o.Workers = min(e.o.Workers, look.RateLag)
	}
	if err := e.makeSets(); err != nil {
		return nil, err
	}
	e.look.Init(look.Options{Workers: e.o.Workers, BFrames: e.tune.bframes, Ahead: e.tune.ahead, KeyInterval: o.KeyInterval, Tree: 1.8, Spread: 1.3})
	e.rate = look.Rate{Base: float64(o.Quality) + offsetAll, B: 1.5, BRef: 1, Bitrate: float64(o.Bitrate), Max: 51 + offsetAll,
		FrameRate: float64(o.RateNum) / float64(o.RateDen), Direct: o.LowLatency}
	e.delay = time.Duration(e.sps.reorder) * time.Second * time.Duration(o.RateDen) / time.Duration(o.RateNum)
	return e, nil
}

// levelLimits has samples per frame and per second, and the bit rates of the
// main and the high tier in units of 1000.
var levelLimits = []struct {
	level, perFrame int
	perSecond       int64
	rate, high      int
}{
	{30, 36864, 552960, 128, 0}, {60, 122880, 3686400, 1500, 0}, {63, 245760, 7372800, 3000, 0},
	{90, 552960, 16588800, 6000, 0}, {93, 983040, 33177600, 10000, 0},
	{120, 2228224, 66846720, 12000, 30000}, {123, 2228224, 133693440, 20000, 50000},
	{150, 8912896, 267386880, 25000, 100000}, {153, 8912896, 534773760, 40000, 160000}, {156, 8912896, 1069547520, 60000, 240000},
	{180, 35651584, 1069547520, 60000, 240000}, {183, 35651584, 2139095040, 120000, 480000}, {186, 35651584, 4278190080, 240000, 800000},
}

// The low bits of the order count that slices carry.
const pocBits = 8

// makeSets builds the parameter sets.
func (e *Encoder) makeSets() error {
	w, h := (e.o.Width+7)&^7, (e.o.Height+7)&^7
	level, high := 0, false
	for ; ; level++ {
		if level == len(levelLimits) {
			return fmt.Errorf("h265: %dx%d at %d/%d frames per second: %w", e.o.Width, e.o.Height, e.o.RateNum, e.o.RateDen, vid.ErrUnsupported)
		}
		l := &levelLimits[level]
		high = e.o.Bitrate > l.rate*1000
		if w*h <= l.perFrame && int64(w*h)*int64(e.o.RateNum) <= l.perSecond*int64(e.o.RateDen) && w*w <= 8*l.perFrame && h*h <= 8*l.perFrame &&
			(!high || e.o.Bitrate <= l.high*1000) {
			break
		}
	}
	// Reference frames: those of list 0, the one of list 1, and the one
	// between them.
	refs, reorder := e.tune.refs, 0
	if e.tune.bframes > 0 {
		refs++
		reorder = 1
		if e.tune.bframes > 1 {
			refs, reorder = refs+1, 2
		}
	}
	most := 6
	switch limit := levelLimits[level].perFrame; {
	case w*h <= limit/4:
		most = 16
	case w*h <= limit/2:
		most = 12
	case w*h <= limit*3/4:
		most = 8
	}
	refs = min(refs, most-1)

	profile := func(p *bitWriter) {
		p.flags(false, false, high)
		p.bits(1, 5)
		p.bits(3<<29, 32) // the profiles that can decode it
		p.flags(true, false, true, true)
		p.bits(0, 32)
		p.bits(0, 12)
		p.bits(uint32(levelLimits[level].level), 8)
	}
	begin := func(kind int) *bitWriter {
		p := &bitWriter{}
		p.bits(uint32(kind)<<9|1, 16)
		return p
	}
	p := begin(nalVPS)
	p.bits(0, 4)
	p.bits(3, 2)
	p.bits(0, 9)
	p.flags(true)
	p.bits(0xFFFF, 16)
	profile(p)
	p.flags(true)
	p.ue(refs, reorder, 0)
	p.bits(0, 6)
	p.ue(0)
	p.flags(false, false)
	e.sets[0] = appendEscaped(nil, p.end())

	ctb := 6
	p = begin(nalSPS)
	p.bits(0, 7)
	p.flags(true)
	profile(p)
	p.ue(0, 1, w, h)
	crop := w != e.o.Width || h != e.o.Height
	p.flags(crop)
	if crop {
		p.ue(0, (w-e.o.Width)/2, 0, (h-e.o.Height)/2)
	}
	p.ue(0, 0, pocBits-4)
	p.flags(true)
	p.ue(refs, reorder, 0)
	depth := int(b2u(e.tune.splitTx))
	p.ue(0, ctb-3, 0, 3, depth, 0)
	p.flags(false, false, e.tune.offsets > 0, false)
	p.ue(0)
	p.flags(false, true, true)
	p.flags(true) // usability information
	p.bits(0, 4)
	p.bits(0, 4)
	p.flags(true)
	p.bits(uint32(e.o.RateDen), 32)
	p.bits(uint32(e.o.RateNum), 32)
	p.flags(false, false, false)
	p.flags(false)
	e.sets[1] = appendEscaped(nil, p.end())

	p = begin(nalPPS)
	p.ue(0, 0)
	p.bits(0, 5)
	p.flags(true, false) // sign hiding
	p.ue(0, 0)
	p.se(0)
	p.flags(false, e.tune.skipTx, true)
	p.ue(ctb - 4) // quantizers for blocks of 16x16
	p.se(0)
	p.se(0)
	p.bits(0, 7)
	p.flags(false, false, false)
	p.ue(0)
	p.flags(false, false)
	e.sets[2] = appendEscaped(nil, p.end())

	var seqs [16]*sps
	var err error
	if _, seqs[0], err = parseSPS(unescape(nil, e.sets[1][2:])); err != nil {
		return err
	}
	e.sps = seqs[0]
	e.pps, err = parsePPS(unescape(nil, e.sets[2][2:]), &seqs)
	return err
}

// Stream describes the output. Its Config is the decoder configuration record
// for MP4 and Matroska files, or the parameter sets with start codes if the
// option StartCodes is set.
func (e *Encoder) Stream() vid.Stream {
	s := vid.Stream{Codec: vid.H265, Width: e.o.Width, Height: e.o.Height}
	if e.o.StartCodes {
		for _, set := range e.sets {
			s.Config = append(append(s.Config, 0, 0, 0, 1), set...)
		}
		return s
	}
	// The profile is at the same place in every sequence parameter set.
	b := append([]byte{1}, unescape(nil, e.sets[1][2:])[1:13]...)
	b = append(b, 0xF0, 0, 0xFC, 0xFC|1, 0xF8, 0xF8, 0, 0, 1<<3|1<<2|3, 3)
	for i, set := range e.sets {
		b = append(b, 0x80|byte(nalVPS+i), 0, 1, byte(len(set)>>8), byte(len(set)))
		b = append(b, set...)
	}
	s.Config = b
	return s
}

// Encode takes the next frame. Its image should be an *image.YCbCr with 4:2:0
// subsampling; other images are converted with the BT.601 matrix. Its size
// must be that of the options.
func (e *Encoder) Encode(f *vid.Frame) ([]vid.Packet, error) {
	e.out = e.out[:0]
	b := f.Image.Bounds()
	if b.Dx() != e.o.Width || b.Dy() != e.o.Height {
		return nil, fmt.Errorf("h265: a frame of %dx%d in a stream of %dx%d", b.Dx(), b.Dy(), e.o.Width, e.o.Height)
	}
	if e.input > 0 && f.PTS <= e.last {
		return nil, fmt.Errorf("h265: the frame at %v does not come after the one at %v", f.PTS, e.last)
	}
	e.last = f.PTS
	m, ok := f.Image.(*image.YCbCr)
	if !ok || m.SubsampleRatio != image.YCbCrSubsampleRatio420 {
		if e.yuv == nil {
			e.yuv = image.NewYCbCr(image.Rect(0, 0, e.o.Width, e.o.Height), image.YCbCrSubsampleRatio420)
		}
		look.Convert(e.yuv, f.Image)
		m = e.yuv
	}
	src := look.NewFrame(m)
	src.PTS, src.Dur, src.Force = f.PTS, f.Duration, f.Key
	e.times = append(e.times, f.PTS)
	e.input++
	e.look.Push(src)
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
	e.look.Reset()
	return e.out, nil
}

// advance encodes the frames that the lookahead has decided about.
func (e *Encoder) advance(flush bool) {
	for {
		group := e.look.Next(flush)
		if group == nil {
			break
		}
		for _, f := range group {
			e.start(f)
		}
	}
	for len(e.running) > 0 {
		select {
		case <-e.running[0].Done:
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
func (e *Encoder) start(f *look.Frame) {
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
	if f.Key {
		for _, r := range e.refs {
			r.release()
		}
		e.refs = e.refs[:0]
		e.origin = f.Number
	}
	h := &header{sps: e.sps, pps: e.pps, kind: [3]int{look.KindI: sliceI, look.KindP: sliceP, look.KindB: sliceB}[f.Kind],
		output: true, merge: e.tune.merge, temporal: true}
	switch {
	case f.Key:
		h.nal, h.temporal = nalIDR, false
	case f.Refer:
		h.nal = 1
	}
	sao := e.tune.offsets > 1 || e.tune.offsets == 1 && f.Refer
	h.saoOn = [2]bool{sao, sao}
	h.poc = int32(f.Number - e.origin)
	h.lsb = int(h.poc) & (1<<pocBits - 1)
	cur := newSurface(e.sps, f.Refer)
	cur.poc = h.poc
	j := &job{src: f, cur: cur, h: h, dts: dts, refer: f.Refer, Job: look.Job{Done: make(chan struct{})}}
	e.lists(j)
	qp := e.rate.Choose(&e.look, f, &j.Job)
	h.qp = int(math.Round(min(max(qp, 1), 51)))
	j.qps = f.Quantizers(qp)
	// Differences between units may be from -26 to 25.
	for i, q := range j.qps {
		j.qps[i] = int8(min(max(int(q), h.qp-17), h.qp+8))
	}
	j.head = e.sliceHeader(h)
	if e.o.StartCodes {
		if f.Key {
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
	if f.Refer {
		if len(e.refs) == e.sps.buffering-1 {
			e.refs[0].release()
			e.refs = append(e.refs[:0], e.refs[1:]...)
		}
		cur.retain()
		e.refs = append(e.refs, cur)
	}
	var x *encWorker
	if n := len(e.idle); n > 0 {
		x, e.idle = e.idle[n-1], e.idle[:n-1]
	} else {
		x = newEncWorker(&e.tune)
	}
	e.running = append(e.running, j)
	run := func() {
		x.encode(j)
		for _, l := range j.refs {
			for _, r := range l {
				r.release()
			}
		}
		cur.release()
		close(j.Done)
	}
	j.worker = x
	if e.o.Workers == 1 {
		run()
	} else {
		go run()
	}
}

// lists chooses the references of a picture. The decoder keeps all that are
// in the set.
func (e *Encoder) lists(j *job) {
	h := j.h
	if h.kind == sliceI {
		return
	}
	var side [2][]*surface // before and after, nearest first
	for _, r := range e.refs {
		s := &side[0]
		if r.poc > h.poc {
			s = &side[1]
		}
		*s = append(*s, r)
		for k := len(*s) - 1; k > 0; k-- {
			a, b := (*s)[k-1], (*s)[k]
			if max(a.poc-h.poc, h.poc-a.poc) > max(b.poc-h.poc, h.poc-b.poc) {
				(*s)[k-1], (*s)[k] = b, a
			}
		}
	}
	j.refs[0] = side[0][:min(len(side[0]), e.tune.refs)]
	if h.kind == sliceB {
		j.refs[1] = side[1][:min(len(side[1]), 1)]
	}
	h.set.before = len(side[0])
	id := 0
	for l, s := range side {
		h.ids[l][31] = -1
		for i, r := range s {
			h.set.delta[h.set.count] = r.poc - h.poc
			h.set.used[h.set.count] = i < len(j.refs[l])
			h.set.count++
		}
		h.refs[l] = len(j.refs[l])
		for i, r := range j.refs[l] {
			h.lists[l][i], h.pocs[l][i], h.ids[l][i] = r.picture, r.poc, int8(id)
			h.backward = h.backward || r.poc > h.poc
			id++
		}
	}
}

// sliceHeader writes the header of the NAL unit and the slice.
func (e *Encoder) sliceHeader(h *header) []byte {
	var w bitWriter
	w.bits(uint32(h.nal)<<9|1, 16)
	w.flags(true)
	if h.nal == nalIDR {
		w.flags(false)
	}
	w.ue(0, h.kind)
	if h.nal != nalIDR {
		w.bits(uint32(h.lsb), pocBits)
		w.flags(false)
		set := &h.set
		w.ue(set.before, set.count-set.before)
		last := int32(0)
		for i := range set.count {
			if i == set.before {
				last = 0
			}
			d := set.delta[i] - last
			last = set.delta[i]
			w.ue(int(max(d, -d)) - 1)
			w.flags(set.used[i])
		}
		w.flags(h.temporal)
	}
	if h.sps.sao {
		w.flags(h.saoOn[0], h.saoOn[1])
	}
	if h.kind != sliceI {
		w.flags(true)
		w.ue(h.refs[0] - 1)
		if h.kind == sliceB {
			w.ue(h.refs[1] - 1)
			w.flags(false)
		}
		if h.temporal {
			if h.kind == sliceB {
				w.flags(h.colList == 0)
			}
			if h.refs[h.colList] > 1 {
				w.ue(h.colIdx)
			}
		}
		w.ue(5 - h.merge)
	}
	w.se(h.qp - h.pps.initQP)
	return w.end()
}

// collect waits for the oldest running job and returns its packet.
func (e *Encoder) collect() {
	j := e.running[0]
	<-j.Done
	e.running = append(e.running[:0], e.running[1:]...)
	e.idle = append(e.idle, j.worker)
	if !e.o.StartCodes {
		n := len(j.out) - 4
		j.out[0], j.out[1], j.out[2], j.out[3] = byte(n>>24), byte(n>>16), byte(n>>8), byte(n)
	}
	e.out = append(e.out, vid.Packet{Data: j.out, PTS: j.src.PTS, DTS: min(j.dts, j.src.PTS), Duration: j.src.Dur, Key: j.src.Key})
	mem.Int8.Put(j.qps)
	j.src.Release()
}
