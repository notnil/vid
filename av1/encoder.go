package av1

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
	"github.com/notnil/vid/internal/par"
)

// EncoderOptions configure an encoder. Width and Height are required.
type EncoderOptions struct {
	Width, Height int

	// RateNum and RateDen are the frames per second as a fraction. The default
	// is 30. They are a hint for rate control; the times of the frames decide.
	RateNum, RateDen int

	// Quality is the constant rate factor, on the scale that is common for AV1:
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

	segmentStep = 2 // between the quantizers of segments, on the scale of H.264
)

var efforts = [10]tuning{
	1: {strengths: 2, ahead: 17, span: 4, half: 1, quarter: 1, refs: 2, keep: 1, modes: 1, smallest: 1, settle: 1, usual: 0.9, margin: 1, rivals: 1.05, pairs: 1.5, few: 3, narrow: 2},
	2: {strengths: 3, ahead: 17, span: 6, half: 1, quarter: 1, refs: 3, keep: 1, modes: 1, splits: 1, settle: 1, usual: 0.7, margin: 1, rivals: 1.05, pairs: 1.5, few: 3, narrow: 2},
	3: {strengths: 4, ahead: 25, span: 8, half: 2, quarter: 1, refs: 3, keep: 1, modes: 1, splits: 1, types: 1, rect: 0.95, settle: 1, usual: 0.5, margin: 1, rivals: 1.05, pairs: 1.5, few: 3, narrow: 2},
	4: {strengths: 5, ahead: 30, span: 8, half: 2, quarter: 2, refs: 4, keep: 2, modes: 2, splits: 1, types: 1, rect: 0.95, settle: 0.5, usual: 0.4, margin: 1, rivals: 1.05, pairs: 1.5, few: 3, narrow: 2},
	5: {strengths: 6, ahead: 40, span: 8, half: 2, quarter: 2, refs: 4, keep: 2, modes: 2, angles: true, splits: 2, types: 1, rect: 1, settle: 0.35, usual: 0.2, filters: true, overlap: true, margin: 1, rivals: 1.05, pairs: 1.5, few: 3, even: 1.4, narrow: 2},
	6: {strengths: 8, ahead: 40, span: 12, half: 2, quarter: 2, eighth: 1, refs: 5, keep: 2, modes: 3, angles: true, recursive: true, splits: 2, types: 2, rect: 1.05, settle: 0.25, filters: true, small: true, overlap: true, margin: 1.02, rivals: 1.1, pairs: 2, few: 1, even: 1.15, narrow: 2},
	7: {strengths: 10, ahead: 50, span: 16, half: 2, quarter: 2, eighth: 2, refs: 7, keep: 3, modes: 4, angles: true, recursive: true, splits: 2, types: 2, rect: 2, filters: true, small: true, shapes: true, overlap: true, margin: 1.05, rivals: 1.15, pairs: 9, narrow: 9},
	8: {strengths: 12, ahead: 60, span: 16, half: 3, quarter: 3, eighth: 2, refs: 7, keep: 5, modes: 6, angles: true, recursive: true, splits: 2, types: 3, rect: 9, filters: true, small: true, shapes: true, overlap: true, margin: 1.05, rivals: 1.15, pairs: 9, narrow: 9},
	9: {strengths: 12, ahead: 60, span: 24, half: 4, quarter: 4, eighth: 3, refs: 7, keep: 8, modes: 10, angles: true, recursive: true, splits: 2, types: 3, rect: 9, filters: true, small: true, shapes: true, overlap: true, margin: 1.05, rivals: 1.15, pairs: 9, narrow: 9},
}

// Encoder is an AV1 encoder for 8 bits and 4:2:0 subsampling. It implements
// vid.Encoder.
type Encoder struct {
	o    EncoderOptions
	tune tuning
	keys tuning // for key frames, which are worth more effort
	seq  *seqHeader

	look    look.Lookahead
	rate    look.Rate
	workers []*encWorker
	job     job // the frame in work, as the decoder sees it
	src     source
	cur     *surface
	refs    [7]*surface // some can be the same
	slots   [8]*surface
	scales  [maxSegments]scales
	middle  float64 // quantizer in the middle of the segments
	tapes   []rowTape
	gates   []par.Gate

	refOrder [7]int8 // the references that differ, the most useful first
	refCount int

	series []*look.Frame // the frames of a group in the order of display
	at     int           // of the frame in work
	paths  [7]int        // places of the references in the series
	shown  int           // number of the last frame that was shown

	lastLevel [3]int // of the loop filter

	edges []*edgeState // above each tile
	parts []tilePart

	spare   [3][]uint8 // samples during the choice of filters
	squares []int      // of 64x64 samples with coefficients
	samples []cdefCosts

	input  int
	end    time.Duration
	yuv    *image.YCbCr
	hidden []byte // frames that go into the next packet
	out    []vid.Packet
}

const noPath = math.MinInt

// NewEncoder returns an encoder.
func NewEncoder(o EncoderOptions) (*Encoder, error) {
	if o.Width <= 0 || o.Height <= 0 || o.Width > 65536 || o.Height > 65536 || o.Width > 1<<28/o.Height {
		return nil, fmt.Errorf("av1: cannot encode pictures of %dx%d", o.Width, o.Height)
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
		return nil, errors.New("av1: options out of range")
	}
	e := &Encoder{o: o, tune: efforts[o.Effort], lastLevel: [3]int{-1, -1, -1}, seq: newSequence(o.Width, o.Height)}
	e.keys = e.tune
	if o.KeyInterval != 1 {
		// Later frames profit from good key frames.
		e.keys = efforts[min(o.Effort+2, 9)]
	}
	if o.LowLatency {
		e.tune.ahead = 0
	}
	for range o.Workers {
		e.workers = append(e.workers, newEncWorker(e))
	}
	e.look.Init(look.Options{Workers: o.Workers, Ahead: e.tune.ahead, KeyInterval: o.KeyInterval, Long: groupLength, Loose: groupLoose, Around: blendReach, Tree: float32(usualTree), Spread: usualSpread})
	e.rate = look.Rate{Base: baseQuantizer(o.Quality), Bitrate: float64(o.Bitrate), Max: 51, First: 0.6,
		FrameRate: float64(o.RateNum) / float64(o.RateDen), Direct: true}
	return e, nil
}

// baseQuantizer turns a quality into a quantizer on the scale of H.264, which
// the lookahead uses.
func baseQuantizer(quality int) float64 {
	return 11 + float64(quality)*0.6
}

func (e *Encoder) level() int {
	return levelFor(e.o.Width, e.o.Height, float64(e.o.RateNum)/float64(e.o.RateDen))
}

// Stream describes the output.
func (e *Encoder) Stream() vid.Stream {
	return vid.Stream{Codec: vid.AV1, Width: e.o.Width, Height: e.o.Height, Config: e.seq.config(e.level())}
}

// Encode takes the next frame. Its image should be an *image.YCbCr with 4:2:0
// subsampling; other images are converted with the BT.601 matrix. Its size
// must be that of the options.
func (e *Encoder) Encode(f *vid.Frame) ([]vid.Packet, error) {
	e.out = e.out[:0]
	b := f.Image.Bounds()
	if b.Dx() != e.o.Width || b.Dy() != e.o.Height {
		return nil, fmt.Errorf("av1: a frame of %dx%d in a stream of %dx%d", b.Dx(), b.Dy(), e.o.Width, e.o.Height)
	}
	if e.input > 0 && f.PTS <= e.end {
		return nil, fmt.Errorf("av1: the frame at %v does not come after the one at %v", f.PTS, e.end)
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

// References by their usual roles.
const (
	refLast = iota
	refLast2
	refLast3
	refGolden
	refBack
	refAlt2
	refAlt
)

// chooseRefs finds the references for a frame.
func (e *Encoder) chooseRefs(number, level int) {
	h := e.job.h
	e.refs = [7]*surface{}
	e.refCount = 0
	var slot [7]int
	pick := func(ref int, better func(a, b *surface) bool, ok func(s *surface) bool) {
		best := -1
	slots:
		for i, s := range e.slots {
			if s == nil || !ok(s) {
				continue
			}
			for _, r := range e.refs {
				if r == s {
					continue slots
				}
			}
			if best < 0 || better(s, e.slots[best]) {
				best = i
			}
		}
		if best >= 0 {
			e.refs[ref], slot[ref] = e.slots[best], best
		}
	}
	past := func(s *surface) bool { return s.number < number }
	future := func(s *surface) bool { return s.number > number }
	later := func(a, b *surface) bool { return a.number > b.number }
	sooner := func(a, b *surface) bool { return a.number < b.number }
	pick(refLast, later, past)
	pick(refGolden, later, func(s *surface) bool { return past(s) && s.top })
	pick(refBack, sooner, future)
	pick(refAlt, later, future)
	pick(refAlt2, sooner, future)
	pick(refLast2, later, past)
	pick(refLast3, later, past)
	if e.refs[refGolden] == nil {
		pick(refGolden, later, past)
	}
	for _, r := range [3]int{refBack, refAlt, refAlt2} {
		if e.refs[refBack] == nil || r != refBack && !future(e.refs[refBack]) && e.refs[r] == nil {
			pick(r, later, past)
		}
	}
	for _, r := range [7]int8{refLast, refBack, refGolden, refAlt, refLast2, refAlt2, refLast3} {
		if e.refs[r] != nil {
			e.refOrder[e.refCount] = r
			e.refCount++
		}
	}
	h.primary = refLast
	for _, r := range e.refOrder[:e.refCount] {
		a, b := e.refs[r], e.refs[h.primary]
		da, db := abs(a.level-level), abs(b.level-level)
		if da < db || da == db && abs(a.number-number) < abs(b.number-number) {
			h.primary = int(r)
		}
	}
	for r := range e.refs {
		e.paths[r] = noPath
		if e.refs[r] == nil {
			from := refLast
			if r > refBack && e.refs[refBack] != nil {
				from = refBack
			}
			e.refs[r], slot[r] = e.refs[from], slot[from]
			continue
		}
		at := e.refs[r].number - number + e.at
		if at >= -1 && at < len(e.series) {
			e.paths[r] = at
		}
	}
	h.refs = slot
	h.compound = e.refCount > 1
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
	oldest, spare := 0, -1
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
			if spare < 0 || s.number < e.slots[spare].number {
				spare = i
			}
		}
		if s.number < e.slots[oldest].number {
			oldest = i
		}
	}
	if spare >= 0 {
		return spare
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
	h := &frameHeader{
		typ: frameInter, show: show, saveCDF: refer, primary: noPrimary,
		w: e.o.Width, h: e.o.Height, upW: e.o.Width, denom: 8,
		hint: f.Number & (1<<e.seq.orderHintBits - 1), filter: filterSwitchable, txSwitchable: true,
	}
	j.s, j.h = e.seq, h
	h.setTiles(0)
	if f.Key {
		h.typ, h.intra, h.resilient = frameKey, true, true
		e.refs = [7]*surface{}
		e.refCount = 0
	} else {
		e.chooseRefs(f.Number, level)
		h.refMVs, h.switchMotion = true, e.tune.overlap
	}
	switch {
	case f.Key:
		h.refresh = 0xFF
	case refer:
		h.refresh = 1 << e.freeSlot()
	}
	e.cur = newSurface(e.seq, h)
	e.cur.number, e.cur.top, e.cur.level = f.Number, level == 0, level
	e.setSegments(qp, qps)
	h.fineMV = !h.intra && h.qidx < 128 && e.tune.eighth > 0
	pairs := e.prepare()
	e.search(qps)
	if refer && !h.intra {
		j.saveMotion()
	}
	e.chooseFilters()
	data := e.write(pairs)
	e.complete(refer)
	if inspect != nil {
		inspect(e.cur, f.Number, show)
	}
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
	if f.Key {
		e.hidden = appendUnit(e.hidden, obuSequence, e.seq.write(e.level()))
	}
	e.hidden = append(e.hidden, data...)
	if show {
		e.shown = f.Number
		e.emit(f)
	}
}

// prepare sets up what the decoder would have for a frame, and tells if skip
// mode is possible.
func (e *Encoder) prepare() bool {
	j, h := &e.job, e.job.h
	j.p, j.prev = e.cur.picture, nil
	var hints [7]int
	for i, s := range e.refs {
		j.refs[i] = nil
		if s != nil {
			j.refs[i], hints[i] = s.picture, s.h.hint
		}
	}
	j.p.refHints = hints
	if h.primary != noPrimary {
		j.prev = j.refs[h.primary]
	}
	pairs := !h.intra && h.pairSkipRefs(j.s, &hints)
	h.skipMode = pairs
	// The filters are chosen later, but need memory.
	h.cdefDamping, h.cdefBits, h.lfLevel = clip(3+h.qidx>>6, 3, 6), 1, [4]int{1, 1}
	j.prepare()
	return pairs
}

// emit makes a packet of the frames since the last one, of which only the last
// is shown.
func (e *Encoder) emit(f *look.Frame) {
	data := append([]byte(nil), e.hidden...)
	e.hidden = e.hidden[:0]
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
			var w bitWriter
			w.uint(1, 1)
			w.uint(i, 3)
			w.finish()
			e.hidden = appendUnit(e.hidden, obuFrameHeader, w.b)
			e.emit(f)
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
		k := newKernels[uint8](8)
		mid := make([]int16, midStride*(128+8))
		buf := make([]uint8, 32*borderStride+margin)
		return func(dst []uint8, p []uint8, stride, pw, ph int, x, y, bw, bh, vx, vy int) {
			movePlain(&k, dst, p, stride, pw, ph, x, y, bw, bh, 2*vx, 2*vy, mid, buf)
		}
	})
}
