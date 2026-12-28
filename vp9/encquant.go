package vp9

import (
	"math"

	"github.com/notnil/vid/internal/fdct"
)

// forwardBuf is the working memory of the forward transforms.
type forwardBuf struct {
	res  [4]fdct.Lanes // res[x/8][y][x%8]
	rows [4]fdct.Lanes
	co   [32 * 32]float32 // orthonormal coefficients, column by column
}

// transform turns the residual into coefficients. It destroys the residual.
func (f *forwardBuf) transform(tx, kind int) {
	lg := tx + 2
	n := 1 << lg
	for x := 0; x < n; x += 8 {
		c := &f.res[x>>3&3]
		if kind&adstDct != 0 {
			fdct.Sine(c, lg, min(n, 8))
		} else {
			fdct.Forward(c, lg, min(n, 8))
		}
		for y := 0; y < n; y += 8 {
			fdct.Turn((*[8][8]float32)(f.rows[y>>3&3][x&63:]), (*[8][8]float32)(c[y&63:]))
		}
	}
	for y := 0; y < n; y += 8 {
		r := &f.rows[y>>3&3]
		if kind&dctAdst != 0 {
			fdct.Sine(r, lg, min(n, 8))
		} else {
			fdct.Forward(r, lg, min(n, 8))
		}
		if n == 4 {
			for x := range 4 {
				*(*[4]float32)(f.co[x<<2:]) = [4]float32(r[x][:4])
			}
			return
		}
		for x := range n {
			*(*[8]float32)(f.co[x<<lg+y:]) = r[x&63]
		}
	}
}

// scales are the prices of errors and bits for a quantizer.
type scales struct {
	step   [2][2]float32 // of the quantizer, for luma and chroma, DC and AC
	dc     [2]float32    // 1/step for DC and AC of both
	ac     [2]float32
	inv    [2]float32 // price of squared error in bits, for luma and chroma
	lambda float32    // price of a bit in sums of differences
}

const (
	lambdaScale  = 0.1  // price of a bit in squared quantizer steps
	chromaWeight = 1.25 // of errors in chroma against those in luma
)

func (s *scales) set(steps *[2][2]int32) {
	for c := range 2 {
		for i := range 2 {
			s.step[c][i] = float32(steps[c][i]) / 8
		}
		s.dc[c], s.ac[c] = 1/s.step[c][0], 1/s.step[c][1]
		s.inv[c] = 1 / float32(float32(lambdaScale*s.step[0][1])*s.step[0][1])
	}
	s.inv[1] *= chromaWeight
	s.lambda = float32(math.Sqrt(1 / float64(s.inv[0])))
}

// quantScratch is the working memory of quantize.
type quantScratch struct {
	near  [32 * 32]int32 // nearest levels by position
	cache [32 * 32]uint8
	out   [32 * 32]int16 // levels in their order
}

func magnitude(v float32) float32 { return math.Float32frombits(math.Float32bits(v) &^ (1 << 31)) }

// quantize picks levels for the coefficients of a block so that distortion
// plus rate is small, in the order in which the coder takes them. inv is the
// price in bits of one unit of squared error. It leaves the levels in q.out
// and returns their number, up to the last that is not zero, and the cost
// relative to the error of dropping them all.
func (q *quantScratch) quantize(tokens *[6][6]tokenCost, order []unitStep, co []float32, plane, ctx int, sc *scales, trellis bool) (int, float32) {
	// The choice between levels takes errors for smaller than they are, so more
	// of the small levels go: noise that is coded once comes back in later
	// pictures.
	real := sc.inv[plane]
	inv := real * 0.8
	if plane > 0 {
		inv = real * 0.7
	}
	most := len(order) - 1
	near := q.near[:most]
	fdct.Levels(near, co[:most], sc.ac[plane])
	near[0] = int32(magnitude(co[0])*sc.dc[plane] + 0.5)
	end := most - 1
	for end >= 0 && near[order[end].pos&1023] == 0 {
		end--
	}
	best := tokens[0][ctx].end
	if end < 0 {
		return 0, best
	}
	cache := &q.cache
	step := sc.step[plane][0]
	cost, last := float32(0), -1
	check := true
	for i := 0; i <= end; i++ {
		o := &order[i]
		if i > 0 {
			ctx = int(1+cache[o.a&1023]+cache[o.b&1023]) >> 1
		}
		t := &tokens[o.band%6][ctx%6]
		pos := o.pos & 1023
		v := near[pos]
		if check {
			cost += t.more
		}
		if v == 0 {
			cost += t.class[0]
			cache[pos], q.out[i&1023] = 0, 0
			check = false
			step = sc.step[plane][1]
			continue
		}
		a := co[pos]
		neg := int32(math.Float32bits(a)) >> 31
		a = magnitude(a)
		v = min(v, mostLevel)
		lost := func(v int32) float32 {
			x := float32(v) * step
			return float32(x * (x - 2*a))
		}
		d := lost(v)
		j := float32(d*inv) + t.value(v)
		pick, dist := v, d
		if trellis && i+1 < most {
			// What follows depends on this one.
			nb := &order[i+1]
			next := &tokens[nb.band%6]
			follow := near[nb.pos&1023]
			class := classes[min(follow, smallLevels)]
			rest := func(v int32) float32 {
				cache[pos] = levelOf[classes[min(v, smallLevels)]]
				t := &next[int(1+cache[nb.a&1023]+cache[nb.b&1023])>>1%6]
				if i == end {
					return t.end
				}
				if v > 0 {
					return t.more + t.class[class]
				}
				return t.class[class]
			}
			j += rest(v)
			e := lost(v - 1)
			if k := float32(e*inv) + t.value(v-1) + rest(v-1); (v > 1 || i < end) && k < j {
				j, pick, dist = k, v-1, e
			}
			if v == 2 {
				if k := t.class[0] + rest(0); i < end && k < j {
					pick, dist = 0, 0
				}
			}
		} else if e := lost(v - 1); float32(e*inv)+t.value(v-1) < j {
			pick, dist = v-1, e
		}
		cost += t.value(pick) + float32(dist*real)
		cache[pos] = levelOf[classes[min(pick, smallLevels)]]
		q.out[i&1023] = int16((pick ^ neg) - neg)
		step = sc.step[plane][1]
		if check = pick > 0; !check {
			continue
		}
		// The block can end here.
		k := cost
		if i+1 < most {
			nb := &order[i+1]
			k += tokens[nb.band%6][int(1+cache[nb.a&1023]+cache[nb.b&1023])>>1%6].end
		}
		if k < best {
			best, last = k, i
		}
	}
	return last + 1, best
}
