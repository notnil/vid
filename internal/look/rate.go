package look

import "math"

const (
	rateTolerance = 3 // seconds of video that the size may be off by
	rateMemory    = 2 // seconds after which a frame counts for less than half
)

// RateLag is the number of frames until the size of one has an effect. No more
// than these may be in work at once.
const RateLag = 8

// Rate chooses the quantizers. For a bitrate it keeps the constant rate
// factor that would have given the wanted size so far, and moves away from it
// to make up for errors. Every decision uses the sizes of all frames up to a
// fixed distance, so that it does not depend on timing.
type Rate struct {
	// Base is the quantizer before all offsets.
	Base float64
	// B and BRef are the offsets for B frames, and for those of them that
	// others refer to.
	B, BRef float64

	Bitrate   float64 // bits per second, or 0
	Max       float64 // of Base
	FrameRate float64 // expected
	First     float64 // factor for the size of the first frames, or 0
	Direct    bool    // each frame is finished before the next one starts

	jobs   []*Job  // whose sizes are not in the sums
	bits   float64 // of the frames that count
	count  int     // of these frames
	work   float64 // bits times quantizer step, for the latest of them and the guess
	frames float64 // number of frames that work stands for
}

// Job is what rate control has to know about a frame in work.
type Job struct {
	Done chan struct{} // closed at the end
	Size int           // of the packet, once it is done
	base float64
}

// Choose returns the quantizer of a frame, which is between 1 and 51 after
// rounding.
func (r *Rate) Choose(l *Lookahead, f *Frame, j *Job) float64 {
	if r.Bitrate > 0 {
		r.adapt(l, f, j)
	}
	j.base = r.Base
	switch {
	case f.Kind != KindB:
		return r.Base
	case f.Refer:
		return r.Base + r.BRef
	}
	return r.Base + r.B
}

// adapt sets the base for the next frame.
func (r *Rate) adapt(l *Lookahead, f *Frame, j *Job) {
	frame := 1 / r.FrameRate // seconds
	if n := l.count - 1; n > 0 {
		frame = (l.last - l.first).Seconds() / float64(n)
	}
	want := r.Bitrate * frame
	start := r.frames == 0
	if start {
		// Costs of the frames ahead tell about their sizes.
		r.frames = max(0.5/frame, 1)
		cost, n := float64(f.look.intraPlain)*intraBits, 1.0
		for _, f := range l.queue {
			cost += float64(f.look.from[0][0].plain) * interBits
			n++
		}
		if n == 1 {
			cost /= 4 // no idea, but later frames are smaller
		}
		r.work = cost / n * r.frames
		if r.First > 0 {
			r.work *= r.First
		}
	}
	for len(r.jobs) > 0 && len(r.jobs) >= RateLag || r.Direct && len(r.jobs) > 0 {
		k := r.jobs[0]
		<-k.Done
		r.jobs = append(r.jobs[:0], r.jobs[1:]...)
		bits := float64(8 * k.Size)
		r.bits += bits
		r.count++
		fade := math.Exp(-frame / rateMemory)
		r.work = fade*r.work + bits*math.Exp2(k.base/6)
		r.frames = fade*r.frames + 1
	}
	r.jobs = append(r.jobs, j)
	step := r.work / (want * r.frames)
	buffer := rateTolerance * r.Bitrate
	step *= min(max(1+(r.bits-want*float64(r.count))/buffer, 0.5), 2)
	base := 6 * math.Log2(step)
	if !start {
		base = min(max(base, r.Base-2), r.Base+2)
	}
	r.Base = min(max(base, 1), r.Max)
}

// Bits for each unit of cost in the lookahead, at a quantizer step of one.
const (
	intraBits = 4.5
	interBits = 3.5
)
