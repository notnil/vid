package vp9

import (
	"errors"
	"fmt"
	"image"
	"math"
	"runtime"
	"time"

	"github.com/notnil/vid"
	"github.com/notnil/vid/internal/arith"
	"github.com/notnil/vid/internal/look"
	"github.com/notnil/vid/internal/mem"
	"github.com/notnil/vid/internal/par"
)

// EncoderOptions configure an encoder. Width and Height are required.
type EncoderOptions struct {
	Width, Height int

	// RateNum and RateDen are the frames per second as a fraction. The default
	// is 30. They are a hint for rate control; the times of the frames decide.
	RateNum, RateDen int

	// Quality is the constant rate factor, on the scale that is common for VP9:
	// from 1 for the best quality to 63 for the smallest file. The default is
	// 32.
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
	// It then does without looking ahead, which costs quality.
	LowLatency bool

	// Workers limits the number of goroutines that encode at once. The
	// default is GOMAXPROCS. The output does not depend on it.
	Workers int
}

// Frames come in groups. The last one is coded first, better than usual and
// without being shown, so that the others can refer to it and need less. The
// one in the middle follows in the same way, and so on.
const (
	groupLength = 16
	groupLoose  = 5
	smallGroup  = 3   // fewer frames than this between two are not divided
	blendReach  = 3   // frames on both sides that go into the filter for the last
	lastOffset  = 3.5 // of the quantizer for the last frame of a group
	levelOffset = 1.2 // for each level below
	shownOffset = 0.5 // for frames that no other refers to
	usualTree   = 1.8
	betweenTree = 0.25 // part of that for all but the last frame
	usualSpread = 1.3

	lambdaScale  = 0.1
	chromaWeight = 1.6
	segmentStep  = 2 // between the quantizers of segments, on the scale of H.264
)

var efforts = [10]tuning{
	1: {ahead: 17, span: 4, half: 1, quarter: 1, keep: 1, modes: 1, sizes: 1, smallest: 1, settle: 1, usual: 0.9, rivals: 1.1, narrow: 2},
	2: {ahead: 17, span: 6, half: 1, quarter: 1, keep: 1, modes: 1, sizes: 2, settle: 1, usual: 0.7, rivals: 1.1, narrow: 2},
	3: {ahead: 25, span: 8, half: 2, quarter: 1, keep: 1, modes: 1, sizes: 2, rect: 0.95, settle: 1, usual: 0.5, rivals: 1.1, narrow: 2},
	4: {ahead: 30, span: 8, half: 2, quarter: 2, keep: 2, modes: 2, sizes: 2, rect: 0.95, settle: 0.5, usual: 0.4, small: true, rivals: 1.1, narrow: 2},
	5: {ahead: 40, span: 8, half: 2, quarter: 2, keep: 2, modes: 2, sizes: 3, rect: 1, settle: 0.25, usual: 0.2, filters: true, small: true, rivals: 1.1, even: 1.4, narrow: 2},
	6: {ahead: 40, span: 12, half: 2, quarter: 2, eighth: 1, keep: 2, modes: 3, sizes: 3, rect: 1.05, settle: 0.25, filters: true, small: true, rivals: 1.15, even: 1.2, narrow: 2},
	7: {ahead: 50, span: 16, half: 2, quarter: 2, eighth: 2, keep: 3, modes: 4, sizes: 3, rect: 2, filters: true, small: true, rivals: 1.15, narrow: 9},
	8: {ahead: 60, span: 16, half: 3, quarter: 3, eighth: 2, keep: 5, modes: 6, sizes: 4, rect: 9, filters: true, small: true, rivals: 1.15, narrow: 9},
	9: {ahead: 60, span: 24, half: 4, quarter: 4, eighth: 3, keep: 8, modes: 10, sizes: 4, rect: 9, filters: true, small: true, rivals: 1.15, narrow: 9},
}

// Encoder is a VP9 encoder for 8 bits and 4:2:0 subsampling. It implements
// vid.Encoder.
type Encoder struct {
	o    EncoderOptions
	tune tuning
	keys tuning // for key frames, which are worth more effort

	look    look.Lookahead
	rate    look.Rate
	workers []*encWorker
	job     job // the frame in work, as the decoder sees it
	src     source
	cur     *surface
	refs    [4]*surface
	slots   [8]*surface
	costs   prices
	scales  [maxSegments]scales
	middle  float64 // quantizer in the middle of the segments
	tapes   []rowTape
	gates   []par.Gate

	series []*look.Frame // the frames of a group in the order of display
	at     int           // of the frame in work
	paths  [4]int        // places of the references in the series
	shown  int           // number of the last frame that was shown

	saved     [4]probs
	segs      *segmentMap
	last      *surface // the frame before
	lastKey   bool
	lastShown bool
	lastIntra bool
	lastLevel int

	above     [2][3][]uint8
	partAbove [2][]uint8
	head      arith.Writer
	parts     []arith.Writer
	flat      [allProbs]uint8

	input  int
	end    time.Duration
	yuv    *image.YCbCr
	hidden [][]byte // frames that go into the next packet
	out    []vid.Packet
}

const noPath = math.MinInt

// NewEncoder returns an encoder.
func NewEncoder(o EncoderOptions) (*Encoder, error) {
	if o.Width <= 0 || o.Height <= 0 || o.Width > 65536 || o.Height > 65536 || o.Width > 1<<28/o.Height {
		return nil, fmt.Errorf("vp9: cannot encode pictures of %dx%d", o.Width, o.Height)
	}
	if o.RateNum <= 0 || o.RateDen <= 0 {
		o.RateNum, o.RateDen = 30, 1
	}
	if o.Quality == 0 {
		o.Quality = 32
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
	if o.Quality < 1 || o.Quality > 63 || o.Effort < 1 || o.Effort > 9 || o.Bitrate < 0 {
		return nil, errors.New("vp9: options out of range")
	}
	e := &Encoder{o: o, tune: efforts[o.Effort], lastLevel: -1}
	e.keys = efforts[min(o.Effort+2, 9)]
	if o.LowLatency {
		e.tune.ahead = 0
	}
	for range o.Workers {
		e.workers = append(e.workers, newEncWorker(e))
	}
	e.look.Init(look.Options{Workers: o.Workers, Ahead: e.tune.ahead, KeyInterval: o.KeyInterval, Long: groupLength, Loose: groupLoose, Around: blendReach, Tree: usualTree, Spread: usualSpread})
	e.rate = look.Rate{Base: baseQuantizer(o.Quality), Bitrate: float64(o.Bitrate), Max: 51, First: 0.6,
		FrameRate: float64(o.RateNum) / float64(o.RateDen), Direct: true}
	return e, nil
}

// baseQuantizer turns a quality into a quantizer on the scale of H.264, which
// the lookahead uses.
func baseQuantizer(quality int) float64 {
	return 11 + float64(quality)*0.6
}

// Stream describes the output.
func (e *Encoder) Stream() vid.Stream {
	return vid.Stream{Codec: vid.VP9, Width: e.o.Width, Height: e.o.Height, Config: e.config()}
}

// levels are the limits of samples per second and per picture.
var levels = [...]struct {
	rate, size float64
	level      uint8
}{
	{829440, 36864, 10}, {2764800, 73728, 11}, {4608000, 122880, 20}, {9216000, 245760, 21}, {20736000, 552960, 30},
	{36864000, 983040, 31}, {83558400, 2228224, 40}, {160432128, 2228224, 41}, {311951360, 8912896, 50}, {588251136, 8912896, 51},
	{1176502272, 8912896, 52}, {1176502272, 35651584, 60}, {2353004544, 35651584, 61}, {4706009088, 35651584, 62},
}

// config returns what a VP codec configuration box has after its version.
func (e *Encoder) config() []byte {
	size := float64(e.o.Width) * float64(e.o.Height)
	rate := size * float64(e.o.RateNum) / float64(e.o.RateDen)
	level := uint8(62)
	for _, l := range levels {
		if rate <= l.rate && size <= l.size {
			level = l.level
			break
		}
	}
	const eight = 8<<4 | 1<<1 // bits, 4:2:0 with chroma at the left top, limited range
	return []byte{0, level, eight, 2, 2, 2, 0, 0}
}

// Encode takes the next frame. Its image should be an *image.YCbCr with 4:2:0
// subsampling; other images are converted with the BT.601 matrix. Its size
// must be that of the options.
func (e *Encoder) Encode(f *vid.Frame) ([]vid.Packet, error) {
	e.out = e.out[:0]
	b := f.Image.Bounds()
	if b.Dx() != e.o.Width || b.Dy() != e.o.Height {
		return nil, fmt.Errorf("vp9: a frame of %dx%d in a stream of %dx%d", b.Dx(), b.Dy(), e.o.Width, e.o.Height)
	}
	if e.input > 0 && f.PTS <= e.end {
		return nil, fmt.Errorf("vp9: the frame at %v does not come after the one at %v", f.PTS, e.end)
	}
	e.end = f.PTS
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
	e.input++
	e.look.Push(src)
	e.advance(false)
	return e.out, nil
}

// Flush returns the remaining packets. The next frame starts anew.
func (e *Encoder) Flush() ([]vid.Packet, error) {
	e.out = e.out[:0]
	e.advance(true)
	for i, r := range e.slots {
		r.release()
		e.slots[i] = nil
	}
	e.last.release()
	e.last = nil
	if e.segs != nil {
		e.segs.release()
		e.segs = nil
	}
	e.look.Reset()
	return e.out, nil
}

// advance encodes the frames that the lookahead has decided about.
func (e *Encoder) advance(flush bool) {
	for {
		group := e.look.Next(flush)
		if group == nil {
			return
		}
		n := len(group)
		e.series = append(append(e.series[:0], group[1:]...), group[0])
		if n == 1 {
			e.encode(0, 0, true, true)
		} else {
			e.blend(n - 1)
			e.encode(n-1, 0, false, true)
			e.between(-1, n-1, 1)
			e.repeat(n - 1)
		}
		for _, f := range group {
			f.Release()
		}
	}
}

// between encodes the frames between two that are there.
func (e *Encoder) between(from, to, level int) {
	n := to - from - 1
	if n < smallGroup {
		for i := range n {
			e.encode(from+1+i, level, true, i < n-1)
		}
		return
	}
	middle := (from + to) / 2
	e.encode(middle, level, false, true)
	e.between(from, middle, level+1)
	e.repeat(middle)
	e.between(middle, to, level+1)
}

// chooseRefs finds the references for a frame.
func (e *Encoder) chooseRefs(number int) {
	h := &e.job.h
	h.bias = [4]bool{}
	e.refs = [4]*surface{}
	var slot [4]int
	pick := func(ref int, better func(a, b *surface) bool, ok func(s *surface) bool) bool {
		best := -1
		for i, s := range e.slots {
			if s == nil || s == e.refs[refLast] || s == e.refs[refGold] || s == e.refs[refAlt] || !ok(s) {
				continue
			}
			if best < 0 || better(s, e.slots[best]) {
				best = i
			}
		}
		if best < 0 {
			return false
		}
		e.refs[ref], slot[ref] = e.slots[best], best
		return true
	}
	past := func(s *surface) bool { return s.number < number }
	later := func(a, b *surface) bool { return a.number > b.number }
	pick(refLast, later, past)
	h.bias[refAlt] = pick(refAlt, func(a, b *surface) bool { return a.number < b.number }, func(s *surface) bool { return s.number > number })
	if !pick(refGold, later, func(s *surface) bool { return past(s) && s.top }) {
		pick(refGold, later, past)
	}
	if !h.bias[refAlt] {
		pick(refAlt, later, past)
	}
	for r := refLast; r <= refAlt; r++ {
		e.paths[r] = noPath
		if e.refs[r] == nil {
			slot[r] = slot[refLast]
			continue
		}
		at := e.refs[r].number - number + e.at
		if at >= -1 && at < len(e.series) {
			e.paths[r] = at
		}
	}
	h.refs = [3]int{slot[refLast], slot[refGold], slot[refAlt]}
}

// freeSlot returns the slot of a picture that no later frame needs.
func (e *Encoder) freeSlot() int {
	newest, top := [2]int{-1, -1}, [2]int{-1, -1}
	note := func(t *[2]int, n int) {
		if n > t[0] {
			t[1], t[0] = t[0], n
		} else if n > t[1] && n < t[0] {
			t[1] = n
		}
	}
	for _, s := range e.slots {
		if s != nil && s.number <= e.shown {
			note(&newest, s.number)
			if s.top {
				note(&top, s.number)
			}
		}
	}
	oldest := 0
	for i, s := range e.slots {
		if s == nil {
			return i
		}
		for _, o := range e.slots[:i] {
			if o == s {
				return i
			}
		}
		if s.number <= e.shown && s.number != newest[0] && s.number != top[0] && s.number != top[1] {
			return i
		}
		if s.number < e.slots[oldest].number {
			oldest = i
		}
	}
	return oldest
}

// encode encodes a frame of the series.
func (e *Encoder) encode(at, level int, show, refer bool) {
	f := e.series[at]
	e.at = at
	var info look.Job
	info.Done = make(chan struct{})
	qp := e.rate.Choose(&e.look, f, &info)
	grouped := len(e.series) > 1
	if grouped {
		switch {
		case level == 0:
			qp -= lastOffset
		case show:
			qp += levelOffset*float64(level-1) + shownOffset
			f.Tree *= betweenTree
		default:
			qp += levelOffset * float64(level-1)
			f.Tree *= betweenTree
		}
	}
	qps := f.Quantizers(qp)
	defer mem.Int8.Put(qps)

	e.src.set(f, e.o.Width, e.o.Height)
	j := &e.job
	h := &j.h
	*h = header{key: f.Key, show: show, keep: true, w: e.o.Width, h: e.o.Height, format: format{8, 1, 1}, filter: switchable}
	h.loop = loopFilter{useDelta: true, refDelta: [4]int{1, 0, -1, -1}}
	for (h.w+63)>>6 > 64<<h.logCols || h.w>>h.logCols >= 1024 && (h.w+63)>>6>>(h.logCols+1) >= 4 {
		h.logCols++
	}
	if h.key {
		for i := range e.saved {
			e.saved[i] = defaultProbs
		}
		if e.segs != nil {
			e.segs.release()
			e.segs = nil
		}
		e.refs = [4]*surface{}
	} else {
		e.chooseRefs(f.Number)
		h.context = min(level, 1)
	}
	switch {
	case h.key:
		h.refresh = 0xFF
	case refer:
		h.refresh = 1 << e.freeSlot()
	}
	e.cur = newSurface(h.w, h.h)
	e.cur.number, e.cur.top = f.Number, level == 0
	e.setSegments(qp, qps)
	h.fine = h.quant < 200 && e.tune.eighth > 0
	j.p, j.probs = e.cur.picture, e.saved[h.context]
	j.prepareEncoder(e)
	j.tx, j.refMode = txSelect, refSingle
	if !h.key && h.bias[refAlt] {
		j.refMode = refSelect
	}
	j.pairRefs()
	e.costs.set(&j.probs, h.intra())
	for i := range e.scales {
		e.scales[i].set(&j.quants[i])
	}
	e.search(qps)
	for _, x := range e.workers {
		x.b.filter.prepare(h)
	}
	e.chooseFilter()
	data := e.write()
	e.complete(refer)
	if inspect != nil {
		inspect(e.cur, f.Number, show)
	}

	if h.seg.on {
		if e.segs != nil {
			e.segs.release()
		}
		e.segs = j.segs
	}
	e.last.release()
	e.cur.retain()
	e.last, e.lastShown, e.lastKey, e.lastIntra = e.cur, show, h.key, h.intra()
	for i := range e.slots {
		if h.refresh>>i&1 != 0 {
			e.slots[i].release()
			e.cur.retain()
			e.slots[i] = e.cur
		}
	}
	e.cur.release()
	info.Size = len(data)
	close(info.Done)
	if !show {
		e.hidden = append(e.hidden, data)
		return
	}
	e.shown = f.Number
	e.emit(data, f)
}

// prepareEncoder sets up what the decoder would have for a frame.
func (j *job) prepareEncoder(e *Encoder) {
	h := &j.h
	j.rows, j.cols = (h.h+7)>>3, (h.w+7)>>3
	n := j.rows * j.cols
	j.blocks, j.grid = resize(j.blocks, n), resize(j.grid, n)
	for i := range j.quants {
		j.quants[i] = h.steps(i)
	}
	j.motion, j.lastMotion = j.p.motion, nil
	if e.last != nil && !e.lastIntra && e.lastShown && !h.intra() {
		j.lastMotion = e.last.motion
	}
	for i := range j.refs {
		if s := e.refs[i+1]; s != nil {
			j.refs[i] = s.picture
			j.scales[i].set(s.picture, h.w, h.h)
		} else {
			j.refs[i] = nil
		}
	}
	j.segs, j.lastSegs = nil, e.segs
	if h.seg.on {
		j.segs = newSegmentMap(n)
	}
}

// emit makes a packet of the frames that were not shown and one that is.
func (e *Encoder) emit(data []byte, f *look.Frame) {
	if len(e.hidden) > 0 {
		frames := append(e.hidden, data)
		var out []byte
		for _, d := range frames {
			out = append(out, d...)
		}
		mark := byte(0xC0 | 3<<3 | len(frames) - 1)
		out = append(out, mark)
		for _, d := range frames {
			n := len(d)
			out = append(out, byte(n), byte(n>>8), byte(n>>16), byte(n>>24))
		}
		data = append(out, mark)
		e.hidden = e.hidden[:0]
	}
	e.out = append(e.out, vid.Packet{Data: data, PTS: f.PTS, DTS: f.PTS, Duration: f.Dur, Key: f.Key})
}

// repeat shows a frame that was encoded before.
func (e *Encoder) repeat(at int) {
	f := e.series[at]
	for i, s := range e.slots {
		if s != nil && s.number == f.Number {
			e.shown = f.Number
			if inspect != nil {
				inspect(s, f.Number, true)
			}
			e.emit([]byte{0x88 | byte(i)}, f)
			return
		}
	}
}

// inspect gets the pictures in tests.
var inspect func(s *surface, number int, shown bool)

// blend filters the frame at the end of a group.
func (e *Encoder) blend(at int) {
	n := at + 1
	first := max(0, n-1-blendReach)
	last := min(len(e.series), at+1+blendReach)
	frames := append([]*look.Frame{}, e.series[first:last]...)
	if after := e.look.After(); last-at <= blendReach {
		frames = append(frames, after[:min(len(after), blendReach-(last-at-1))]...)
	}
	look.Blend(frames, n-1-first, e.rate.Base, len(e.workers), func() look.Predictor {
		b := newBuilder[uint8]()
		b.j = &job{}
		b.j.h.depth = 8
		return func(dst []uint8, p []uint8, stride, pw, ph int, x, y, bw, bh, vx, vy int) {
			b.predict(dst, 16, &reference[uint8]{p, stride, pw, ph}, x, y, bw, bh, 2*vx, 2*vy, &sharpTaps, false)
		}
	})
}
