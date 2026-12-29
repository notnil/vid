package vp8

import (
	"errors"
	"fmt"
	"image"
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

	// Quality is the constant rate factor, on the scale that is common for VP8:
	// from 1 for the best quality to 63 for the smallest file. The default is
	// 30.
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
// without being shown, so that the others can refer to it and need less.
const (
	groupLength   = 12
	blendReach    = 3 // frames on both sides that go into the filter for it
	earlyOffset   = 3.5
	betweenOffset = 3.5
	betweenTree   = 0.15 // part of the usual offsets for blocks of long use
)

var efforts = [10]tuning{
	1: {span: 4, half: 1, quarter: 1, settle: 1, ahead: 10, once: true},
	2: {span: 6, half: 1, quarter: 1, settle: 1, ahead: 20, once: true, filter: true},
	3: {span: 8, half: 2, quarter: 1, settle: 1, modes: 1, ahead: 25, filter: true},
	4: {span: 8, half: 2, quarter: 2, settle: 1, modes: 1, ahead: 30, split: 1, filter: true},
	5: {span: 8, half: 2, quarter: 2, settle: 2, modes: 2, ahead: 40, split: 1, trellis: true, filter: true},
	6: {span: 12, half: 2, quarter: 2, settle: 3, modes: 3, ahead: 40, split: 1, trellis: true, filter: true},
	7: {span: 16, half: 2, quarter: 2, settle: 4, modes: 4, ahead: 50, split: 2, trellis: true, filter: true},
	8: {span: 16, half: 3, quarter: 3, settle: 6, modes: 6, ahead: 60, split: 2, trellis: true, filter: true},
	9: {span: 24, half: 4, quarter: 4, settle: 12, modes: 10, ahead: 60, split: 2, trellis: true, filter: true},
}

// Encoder is a VP8 encoder. It implements vid.Encoder.
type Encoder struct {
	o        EncoderOptions
	tune     tuning
	segments int

	look    look.Lookahead
	rate    look.Rate
	workers []*encWorker
	pic     *encPicture
	price   prices
	refs    [4]*surface
	series  []*look.Frame // the frames of a group in the order of display
	at      int           // of the frame in work
	hidden  *surface      // the alternate reference, until it is shown
	shown   time.Duration
	probs   probs
	last    header // of the last inter frame, for what it says about the next

	modes     tape
	first     arith.Writer
	parts     [8]arith.Writer
	seen      counts
	flat      []uint8 // the probabilities of all coefficients
	gates     []par.Gate
	lastLevel int

	input int
	end   time.Duration
	yuv   *image.YCbCr
	out   []vid.Packet
}

// NewEncoder returns an encoder.
func NewEncoder(o EncoderOptions) (*Encoder, error) {
	if o.Width <= 0 || o.Height <= 0 || o.Width > 16383 || o.Height > 16383 {
		return nil, fmt.Errorf("vp8: cannot encode pictures of %dx%d", o.Width, o.Height)
	}
	if o.RateNum <= 0 || o.RateDen <= 0 {
		o.RateNum, o.RateDen = 30, 1
	}
	if o.Quality == 0 {
		o.Quality = 30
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
		return nil, errors.New("vp8: options out of range")
	}
	e := &Encoder{o: o, tune: efforts[o.Effort], segments: 4, lastLevel: -1}
	if o.LowLatency {
		e.tune.ahead = 0
	}
	for range o.Workers {
		e.workers = append(e.workers, &encWorker{e: e, k: &kernels, tune: &e.tune, price: &e.price})
	}
	e.pic = &encPicture{mbw: (o.Width + 15) / 16, mbh: (o.Height + 15) / 16}
	e.look.Init(look.Options{Workers: o.Workers, Ahead: e.tune.ahead, KeyInterval: o.KeyInterval, Long: groupLength, Around: blendReach, Tree: 1.8, Spread: 1.3})
	e.rate = look.Rate{Base: baseQuantizer(o.Quality), Bitrate: float64(o.Bitrate), Max: 51,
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
	return vid.Stream{Codec: vid.VP8, Width: e.o.Width, Height: e.o.Height}
}

// Encode takes the next frame. Its image should be an *image.YCbCr with 4:2:0
// subsampling; other images are converted with the BT.601 matrix. Its size
// must be that of the options.
func (e *Encoder) Encode(f *vid.Frame) ([]vid.Packet, error) {
	e.out = e.out[:0]
	b := f.Image.Bounds()
	if b.Dx() != e.o.Width || b.Dy() != e.o.Height {
		return nil, fmt.Errorf("vp8: a frame of %dx%d in a stream of %dx%d", b.Dx(), b.Dy(), e.o.Width, e.o.Height)
	}
	if e.input > 0 && f.PTS <= e.end {
		return nil, fmt.Errorf("vp8: the frame at %v does not come after the one at %v", f.PTS, e.end)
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
	err := e.advance(false)
	return e.out, err
}

// Flush returns the remaining packets. The next frame starts anew.
func (e *Encoder) Flush() ([]vid.Packet, error) {
	e.out = e.out[:0]
	err := e.advance(true)
	for i, r := range e.refs {
		r.release()
		e.refs[i] = nil
	}
	e.look.Reset()
	e.hidden = nil
	return e.out, err
}

// advance encodes the frames that the lookahead has decided about.
func (e *Encoder) advance(flush bool) (err error) {
	for {
		group := e.look.Next(flush)
		if group == nil {
			return err
		}
		e.series = append(e.series[:0], group...)
		if group[0].Early {
			e.series = append(append(e.series[:0], group[1:]...), group[0])
			e.blend()
		}
		for i, f := range group {
			e.at = i - 1
			if i == 0 {
				e.at = len(group) - 1
			}
			if err == nil {
				err = e.encode(f)
			}
		}
		if f := group[0]; f.Early && err == nil {
			e.repeat(f)
		}
		for _, f := range group {
			f.Release()
		}
	}
}

// maxFirst is the largest size of the first partition.
var maxFirst = 1<<19 - 1

var errLarge = errors.New("vp8: the picture has more details than the format can hold; use a higher Quality value or a smaller size")

// encode encodes a frame.
func (e *Encoder) encode(f *look.Frame) error {
	var job look.Job
	job.Done = make(chan struct{})
	qp := e.rate.Choose(&e.look, f, &job)
	early := f.Early
	between := e.hidden != nil
	if early {
		qp -= earlyOffset
	} else if between {
		qp += betweenOffset
		f.Tree *= betweenTree
	}
	qps := f.Quantizers(qp)
	defer mem.Int8.Put(qps)

	p := e.pic
	p.src = f
	defer func() { p.cur.release(); p.cur = nil }()
	p.cur = newSurface(p.mbw, p.mbh)
	p.cur.number = f.Number
	h := &p.h
	data := e.attempt(f, qps)
	if data == nil {
		// The modes take too much space. This happens with pictures of more
		// than about 40 million pixels.
		fine := e.tune
		e.tune.split, e.tune.modes = 0, 0
		data = e.attempt(f, qps)
		e.tune = fine
		if data == nil {
			close(job.Done)
			return errLarge
		}
	}
	if inspect != nil && !early {
		inspect(e.visible(p.cur))
	}
	e.probs = h.probs
	if !h.key {
		e.last = *h
	}
	for i := refLast; i <= refAlt; i++ {
		if h.refresh[i] {
			e.refs[i].release()
			p.cur.retain()
			e.refs[i] = p.cur
		}
	}
	job.Size = len(data)
	close(job.Done)
	if early {
		// It is not shown, and has to be decoded after the frame before it.
		e.hidden = e.refs[refAlt]
		e.out = append(e.out, vid.Packet{Data: data, PTS: e.shown + 1, DTS: e.shown + 1})
		return nil
	}
	e.shown = f.PTS
	e.out = append(e.out, vid.Packet{Data: data, PTS: f.PTS, DTS: f.PTS, Duration: f.Dur, Key: f.Key})
	return nil
}

// attempt searches and writes a frame. It returns nil if that fails.
func (e *Encoder) attempt(f *look.Frame, qps []int8) []byte {
	p, early := e.pic, f.Early
	p.refs = [4]*surface{}
	h := &p.h
	*h = header{key: f.Key, show: !early, useDelta: true, refDelta: [4]int{2, 0, -2, -2}, modeDelta: [4]int{4, -2, 2, 4}}
	if f.Key {
		h.probs = probs{tokens: defaultProbs, vectors: defaultVectors, y: defaultYModes, uv: defaultUVModes}
		h.refresh = [4]bool{refLast: true, refGolden: true, refAlt: true}
		h.skipProb = 200
		e.last = header{skipProb: 128, interProb: 30, otherProb: 200, altProb: 128}
	} else {
		h.probs = e.probs
		h.skipProb, h.interProb, h.otherProb, h.altProb = e.last.skipProb, e.last.interProb, e.last.otherProb, e.last.altProb
		h.refresh = [4]bool{refLast: !early, refAlt: early}
		p.refs = e.refs
		for i := refGolden; i <= refAlt; i++ {
			for _, r := range p.refs[:i] {
				if r == p.refs[i] {
					p.refs[i] = nil
				}
			}
		}
	}
	e.prepare(qps)
	e.search()
	p.assign()
	e.chooseFilter()
	data := e.write()
	if data != nil {
		e.complete(true)
	}
	return data
}

// repeat shows the frame that was sent early.
func (e *Encoder) repeat(f *look.Frame) {
	p := e.pic
	h := &p.h
	s := e.refs[refAlt]
	*h = header{show: true, probs: e.probs, refresh: [4]bool{refLast: true}, copies: [4]int{refGolden: refAlt}}
	p.grid = resize(p.grid, (p.mbw+1)*(p.mbh+1))
	for y := range p.mbh {
		p.rows[y].tokens = p.rows[y].tokens[:0]
		row := p.row(y)[1:]
		for i := range row {
			row[i] = macroblock{ref: refAlt, skip: true}
		}
	}
	data := e.write()
	e.probs = h.probs
	if inspect != nil {
		inspect(e.visible(s))
	}
	for _, i := range [2]int{refLast, refGolden} {
		e.refs[i].release()
		s.retain()
		e.refs[i] = s
	}
	e.hidden = nil
	e.shown = f.PTS
	e.out = append(e.out, vid.Packet{Data: data, PTS: f.PTS, DTS: f.PTS, Duration: f.Dur})
}

// inspect gets the pictures in tests.
var inspect func(*image.YCbCr)

func (e *Encoder) visible(s *surface) *image.YCbCr {
	return &image.YCbCr{Y: s.pix[0], Cb: s.pix[1], Cr: s.pix[2], YStride: s.stride[0], CStride: s.stride[1],
		SubsampleRatio: image.YCbCrSubsampleRatio420, Rect: image.Rect(0, 0, e.o.Width, e.o.Height)}
}

// blend filters the frame at the end of a group.
func (e *Encoder) blend() {
	n := len(e.series)
	first := max(0, n-1-blendReach)
	frames := append(append([]*look.Frame{}, e.series[first:]...), e.look.After()...)
	look.Blend(frames, n-1-first, e.rate.Base, len(e.workers), func() look.Predictor {
		w := &worker{filters: &sixTap}
		return func(dst []uint8, p []uint8, stride, pw, ph int, x, y, bw, bh, vx, vy int) {
			w.predict(dst, 16, &plane{p, stride, pw, ph}, x, y, bw, bh, vx, vy)
		}
	})
}
