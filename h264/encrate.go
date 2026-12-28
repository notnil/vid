package h264

import (
	"math"
	"time"
)

// Offsets of the quantizer, chosen by measurements. The first one brings sizes
// near the ones that other encoders have for the same constant rate factor.
// The tree makes up for it, as it only lowers quantizers.
const (
	offsetAll     = 5.0
	offsetB       = 1.5 // for B frames
	offsetBRef    = 1.0 // for the ones that others refer to
	treeStrength  = 1.8
	rateLag       = 8 // frames until the size of one has an effect
	rateTolerance = 2 // seconds of video that the size may be off by
)

// rateControl chooses the quantizers. For a bitrate it keeps the constant rate
// factor that would have given the wanted size so far, and moves away from it
// to make up for errors. Every decision uses the sizes of all frames up to a
// fixed distance, so that it does not depend on timing.
type rateControl struct {
	base  float64 // the quantizer before all offsets
	rate  float64 // bits per second, or 0
	first time.Duration
	jobs  []*job  // whose sizes are not in the sums
	bits  float64 // of the frames that count
	count int     // of these frames
	work  float64 // bits times quantizer step, for all of them and the guess
	guess float64 // number of frames that the first guess stands for
}

func (r *rateControl) init(e *Encoder) {
	r.base = float64(e.o.Quality) + offsetAll
	r.rate = float64(e.o.Bitrate)
	if r.rate > 0 {
		e.o.Workers = min(e.o.Workers, rateLag)
	}
}

func (r *rateControl) choose(e *Encoder, j *job) {
	if r.rate > 0 {
		r.adapt(e, j)
	}
	qp := r.base
	if j.s.kind == sliceB {
		qp += offsetB
		if j.s.refIDC > 0 {
			qp += offsetBRef - offsetB
		}
	}
	j.base = r.base
	j.qp = int(math.Round(min(max(qp, 1), 51)))
	j.qps = j.src.look.quantizers(qp)
}

// adapt sets the base for the next frame.
func (r *rateControl) adapt(e *Encoder, j *job) {
	frame := float64(e.o.RateDen) / float64(e.o.RateNum) // seconds
	if n := e.input - 1; n > 0 {
		frame = (e.last - r.first).Seconds() / float64(n)
	} else {
		r.first = e.last
	}
	want := r.rate * frame
	start := r.guess == 0
	if start {
		// Costs of the frames ahead tell about their sizes.
		r.guess = max(0.5/frame, 1)
		cost, n := float64(j.src.look.intraPlain)*intraBits, 1.0
		for _, f := range e.look.queue {
			cost += float64(f.look.from[0][0].plain) * interBits
			n++
		}
		if n == 1 {
			cost /= 4 // no idea, but later frames are smaller
		}
		r.work = cost / n * r.guess
	}
	for len(r.jobs) > 0 && len(r.jobs) >= rateLag || e.o.LowLatency && len(r.jobs) > 0 {
		k := r.jobs[0]
		<-k.done
		r.jobs = append(r.jobs[:0], r.jobs[1:]...)
		bits := float64(8 * k.size)
		r.bits += bits
		r.count++
		r.work += bits * math.Exp2(k.base/6)
	}
	r.jobs = append(r.jobs, j)
	step := r.work / (want * (float64(r.count) + r.guess))
	buffer := rateTolerance * r.rate * max(1, math.Sqrt(float64(r.count)*frame))
	step *= min(max(1+(r.bits-want*float64(r.count))/buffer, 0.5), 2)
	base := 6 * math.Log2(step)
	if !start {
		base = min(max(base, r.base-2), r.base+2)
	}
	r.base = min(max(base, 1), 51+offsetAll)
}

// Bits for each unit of cost in the lookahead, at a quantizer step of one.
const (
	intraBits = 4.5
	interBits = 3.5
)
