package scale

import "math"

// shape is what the filters for one direction depend on.
type shape struct {
	from, to int // size in samples of luma
	step     int // samples of luma for each one of the plane
	across   bool
}

// axis has the filters for each position of a row or column of the result. A
// sample there is the sum of taps samples of the source from at on, each
// times its coefficient, divided by one.
type axis struct {
	n, source int // sizes of the plane
	taps      int
	at        []int32
	coef      []int16
	same      bool // the filters change nothing
}

const (
	coefBits = 14
	one      = 1 << coefBits
	// Rows between the two steps have this many bits, and a sign and some
	// space for overshoot.
	rowBits = 14
)

func (f Filter) radius() float64 { return [...]float64{2, 3, 1}[f] }

func (f Filter) weight(x float64) float64 {
	x = math.Abs(x)
	switch {
	case x >= f.radius():
		return 0
	case f == Bilinear:
		return 1 - x
	case f == Lanczos:
		if x < 1e-9 {
			return 1
		}
		return 3 * math.Sin(math.Pi*x) * math.Sin(math.Pi*x/3) / (math.Pi * math.Pi * x * x)
	case x < 1: // Catmull-Rom
		return (1.5*x-2.5)*x*x + 1
	default:
		return ((-0.5*x+2.5)*x-4)*x + 2
	}
}

func newAxis(k shape, f Filter) *axis {
	a := &axis{n: (k.to + k.step - 1) / k.step, source: (k.from + k.step - 1) / k.step, same: k.from == k.to}
	ratio := float64(k.from) / float64(k.to)
	wide := max(ratio, 1) // the filter covers more samples to make things smaller
	radius := f.radius() * wide
	// In a plane, chroma is above the first of the samples of luma that it is
	// for in horizontal direction, and in their middle in vertical direction,
	// which is the default of all the codecs. As the center of the first sample
	// of luma is at 0.5, so is that of chroma.
	center := float64(k.step) / 2
	if k.across {
		center = 0.5
	}
	step := float64(k.step)

	// reach returns the position i in the source plane, and the first and last
	// sample around it that count.
	reach := func(i int) (pos float64, first, last int) {
		const tiny = 1e-9 // the weights at both ends are zero
		pos = ((float64(i)*step+center)*ratio - center) / step
		return pos, int(math.Ceil(pos - radius + tiny)), int(math.Floor(pos + radius - tiny))
	}
	need := 1
	for i := range a.n {
		_, first, last := reach(i)
		need = max(need, last-first+1)
	}
	need = min(need, a.source)
	if k.across {
		a.taps = (need + 7) &^ 7
	} else {
		a.taps = (need + 1) &^ 1
	}
	a.at = make([]int32, a.n)
	// Vector code reads coefficients in groups of eight positions.
	a.coef = make([]int16, (a.n+7)&^7*a.taps)
	weights := make([]float64, need)
	for i := range a.n {
		pos, first, last := reach(i)
		at := min(max(first, 0), a.source-need)
		clear(weights)
		sum := 0.0
		for j := first; j <= last; j++ {
			w := f.weight((float64(j) - pos) / wide)
			// Beyond the edge, the last sample repeats.
			weights[min(max(j, 0), a.source-1, at+need-1)-at] += w
			sum += w
		}
		a.at[i] = int32(at)
		// Rounding the sums makes the coefficients add up to one.
		total, done := 0.0, 0
		for j, w := range weights {
			total += w / sum
			v := int(math.Round(total*one)) - done
			done += v
			a.coef[a.index(k.across, i, j)] = int16(v)
		}
	}
	return a
}

// index returns where the coefficient j for the position i is. For rows, it is
// in the order in which vector code uses them: from each group of eight
// positions, it works on two at a time that are four apart.
func (a *axis) index(across bool, i, j int) int {
	if !across {
		return i*a.taps + j
	}
	return i&^7*a.taps + i&3*2*a.taps + j&^7*2 + i&4*2 + j&7
}
