package h265

import (
	"math"
	"math/bits"

	"github.com/notnil/vid/internal/fdct"
)

// forwardBuf is the working memory of the forward transforms.
type forwardBuf struct {
	res  [4]fdct.Lanes // res[x/8][y][x%8]
	rows [4]fdct.Lanes
	co   [32 * 32]float32 // orthonormal coefficients, column by column
}

// transform turns the residual into coefficients. It destroys the residual.
func (f *forwardBuf) transform(lg int, sine bool) {
	n := 1 << lg
	for x := 0; x < n; x += 8 {
		c := &f.res[x>>3&3]
		if sine {
			fdct.Sine(c, 2, 4)
		} else {
			fdct.Forward(c, lg, min(n, 8))
		}
		for y := 0; y < n; y += 8 {
			fdct.Turn((*[8][8]float32)(f.rows[y>>3&3][x&63:]), (*[8][8]float32)(c[y&63:]))
		}
	}
	for y := 0; y < n; y += 8 {
		r := &f.rows[y>>3&3]
		if sine {
			fdct.Sine(r, 2, 4)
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

// flat takes the residual of a 4x4 block as it is, the way blocks without a
// transform need it.
func (f *forwardBuf) flat() {
	c := &f.res[0]
	for x := range 4 {
		for y := range 4 {
			f.co[x<<2|y] = c[y][x]
		}
	}
}

// orders are the positions of coefficients in columns by scan type, size and
// index.
var orders = func() (t [3][4][]uint16) {
	for scan := range t {
		inner := scans[scan][2]
		for lg := 2; lg <= 5; lg++ {
			for _, g := range scans[scan][lg-2] {
				for _, p := range inner {
					x, y := int(g&15)<<2+int(p&15), int(g>>4)<<2+int(p>>4)
					t[scan][lg-2] = append(t[scan][lg-2], uint16(x<<lg|y))
				}
			}
		}
	}
	return
}()

// binCost is the price in bits of a bin by context state and by whether it is
// the unlikely symbol.
var binCost = func() (t [128][2]float32) {
	for s := range t {
		p := 0.5 * math.Pow(0.01875/0.5, float64(s>>1)/63)
		t[s] = [2]float32{float32(-math.Log2(1 - p)), float32(-math.Log2(p))}
	}
	return
}()

// lastContext tells the contexts for a coordinate of the last coefficient.
func lastContext(lg, c int) (offset, shift int) {
	if c == 0 {
		return 3*(lg-2) + (lg-1)>>2, (lg + 1) >> 2
	}
	return 15, lg - 2
}

// prices are the costs in bits of all bins in one state of the contexts.
type prices struct {
	bin [numContexts][2]float32
	// Coordinates of the last coefficient by component kind, size, direction
	// and value.
	last [2][4][2][32]float32
}

func (p *prices) update(c *contexts) {
	for i, s := range c {
		k := &binCost[s&127]
		p.bin[i] = [2]float32{k[s&1], k[s&1^1]}
	}
	for ch := range p.last {
		for lg := 2; lg <= 5; lg++ {
			offset, shift := lastContext(lg, ch)
			for dir := range 2 {
				base := [2]int{ctxLastX, ctxLastY}[dir] + offset
				sum := float32(0)
				t := &p.last[ch][lg-2][dir]
				for prefix := range 2 * lg {
					j := sum
					if prefix < 2*lg-1 {
						k := &p.bin[base+prefix>>shift]
						j += k[0]
						sum += k[1]
					}
					if prefix < 4 {
						t[prefix] = j
						continue
					}
					n := prefix>>1 - 1
					from := (2 + prefix&1) << n
					for v := range 1 << n {
						t[from+v] = j + float32(n)
					}
				}
			}
		}
	}
}

// remainingBits is the length of what encWorker.remaining writes.
func remainingBits(v int32, rice uint) float32 {
	n := v >> rice
	if n < 4 {
		return float32(n + 1 + int32(rice))
	}
	k := int32(0)
	for n-2 >= 2<<k {
		k++
	}
	return float32(2*k + 4 + int32(rice))
}

// groupState is what the price of a level depends on within its group.
type groupState struct {
	n      int // levels so far
	set    int
	carry  int
	rice   uint
	big    bool
	g1, g2 int // base of the contexts
}

func (s *groupState) rate(p *prices, v int32) float32 {
	r := float32(1)
	if s.n >= 8 {
		return r + remainingBits(v-1, s.rice)
	}
	g1 := &p.bin[(s.g1+4*s.set+s.carry)&127]
	if v == 1 {
		return r + g1[0]
	}
	r += g1[1]
	if s.big {
		return r + remainingBits(v-2, s.rice)
	}
	g2 := &p.bin[s.g2+s.set]
	if v == 2 {
		return r + g2[0]
	}
	return r + g2[1] + remainingBits(v-3, s.rice)
}

func (s *groupState) add(v int32) {
	least := int32(1)
	if s.n < 8 {
		least = 2
		if !s.big {
			least = 3
		}
		if v > 1 {
			s.carry, s.big = 0, true
		} else if s.carry > 0 && s.carry < 3 {
			s.carry++
		}
	}
	s.n++
	if v >= least && v > 3<<s.rice && s.rice < 4 {
		s.rice++
	}
}

// quantScratch is the working memory of quantize.
type quantScratch struct {
	near [32 * 32]int32 // nearest levels by position
	out  [32 * 32]int16 // levels in scan order
}

// quantize picks levels for the coefficients of a block so that distortion
// plus rate is small, in the order in which the coder takes them. inv is the
// price in bits of one unit of squared error. It leaves the levels in q.out
// and returns their number, up to the last that is not zero, and the cost
// relative to dropping them all.
func (q *quantScratch) quantize(p *prices, co []float32, lg, c, scan int, step, inv float32, hiding bool) (int, float32) {
	// The choice between levels takes errors for smaller than they are, so more
	// of the small levels go. This was found by trial: noise that is coded once
	// comes back in later pictures.
	real := inv
	if inv *= 0.8; c > 0 {
		inv = 0.7 * real
	}
	order := orders[scan][lg-2]
	groups := scans[scan][lg-2]
	near := q.near[:len(order)]
	fdct.Levels(near, co[:len(order)], 1/step)
	end := len(order) - 1
	for end >= 0 && near[order[end]&1023] == 0 {
		end--
	}
	if end < 0 {
		return 0, 0
	}
	ch := min(c, 1)
	lastX, lastY := &p.last[ch][lg-2][0], &p.last[ch][lg-2][1]
	if scan == scanVer {
		lastX, lastY = lastY, lastX
	}
	groupBase := ctxGroup + 2*ch
	fresh := groupState{carry: 1, g1: ctxGreater1 + 16*ch, g2: ctxGreater2 + 4*ch}
	if c == 0 {
		fresh.set = 2
	}
	var coded [9][9]uint8
	last := -1
	cost := float32(0)
	carry := 1
	for i := end >> 4; i >= 0; i-- {
		gx, gy := int(groups[i]&15)&7, int(groups[i]>>4)&7
		nb := coded[gy][gx+1] | coded[gy+1][gx]<<1
		at := (*[16]uint16)(order[16*i:])
		out := (*[16]int16)(q.out[16*i:])
		base, tab := sigContexts(scan, lg, c, i, int(nb), false)
		group := &p.bin[groupBase+int(b2u(nb != 0))]
		if i == 0 {
			fresh.set = 0
		}
		if last >= 0 {
			any := int32(0)
			for _, o := range at {
				any |= near[o&1023]
			}
			if any == 0 {
				*out = [16]int16{}
				if i > 0 {
					cost += group[0]
					continue
				}
				for k := 1; k < 16; k++ {
					cost += p.bin[(base+int(tab[k]))&127][0]
				}
				cost += p.bin[ctxSig+27*ch][0]
				break
			}
		}
		before := cost
		first := last < 0 // the block ends in this group
		st := fresh
		if !first {
			if i > 0 {
				cost += group[1]
			}
			if carry == 0 {
				st.set++
			}
		}
		for k := min(15, end-16*i); k >= 0; k-- {
			o := at[k&15] & 1023
			v := near[o]
			if v == 0 && last < 0 {
				continue
			}
			sig := p.bin[(base+int(tab[k&15]))&127]
			if k == 0 {
				if i == 0 {
					sig = p.bin[ctxSig+27*ch]
				} else if !first && st.n == 0 {
					sig = [2]float32{}
				}
			}
			if v == 0 {
				cost += sig[0]
				out[k&15] = 0
				continue
			}
			a := co[o]
			neg := int32(math.Float32bits(a)) >> 31
			a = magnitude(a)
			lost := func(v int32) float32 {
				x := float32(v) * step
				return float32(float32(x*(x-2*a)) * inv)
			}
			best := v
			d, d1 := lost(v), float32(0)
			if v > 1 {
				d1 = lost(v - 1)
			}
			if last >= 0 {
				j := d + sig[1] + st.rate(p, v)
				if v == 1 {
					if sig[0] < j {
						j, best = sig[0], 0
					}
				} else {
					if l := d1 + sig[1] + st.rate(p, v-1); l < j {
						j, best = l, v-1
					}
					if v == 2 && sig[0] < j {
						j, best = sig[0], 0
					}
				}
				cost += j
			}
			// The alternative of ending the block here, without what comes
			// after.
			x, y := int(o)>>lg, int(o)&(1<<lg-1)
			pos := lastX[x&31] + lastY[y&31]
			if last < 0 || pos < cost {
				j, m := d+fresh.rate(p, v), v
				if v > 1 {
					if l := d1 + fresh.rate(p, v-1); l < j {
						j, m = l, v-1
					}
				}
				if j += pos; last < 0 || j < cost {
					if last >= 0 {
						coded = [9][9]uint8{}
						base, tab = sigContexts(scan, lg, c, i, 0, false)
					}
					cost, best, last = j, m, 16*i+k
					st, first = fresh, true
				}
			}
			out[k&15] = int16((best ^ neg) - neg)
			if best > 0 {
				st.add(best)
			}
		}
		if !first && i > 0 {
			if drop := before + group[0]; st.n == 0 || drop < cost {
				cost = drop
				*out = [16]int16{}
				continue
			}
		}
		if st.n > 0 {
			carry = st.carry
		}
		coded[gy][gx] = 1
	}
	if last < 0 {
		return 0, 0
	}
	if hiding {
		cost += q.hide(p, co, order, last, ch, step, inv)
	}
	d := float32(0) // the error that the choice did not count
	for i, v := range q.out[:last+1] {
		if v != 0 {
			a := co[order[i]&1023]
			x := float32(v) * step
			d += float32(x * float32(x-float32(2*a)))
		}
	}
	return last + 1, cost + float32(d*(real-inv))
}

func magnitude(v float32) float32 { return math.Float32frombits(math.Float32bits(v) &^ (1 << 31)) }

// occupied returns bits for the levels that are not zero, and for the odd ones.
func occupied(v *[16]int16) (some, odd uint32) {
	const ones, rest = 0x0001000100010001, 0x7FFF7FFF7FFF7FFF
	for i := range 4 {
		q := (*[4]int16)(v[4*i:])
		p := uint64(uint16(q[0])) | uint64(uint16(q[1]))<<16 | uint64(uint16(q[2]))<<32 | uint64(uint16(q[3]))<<48
		// The last bit of each level, and whether any bit is set.
		a := p & ones
		b := ((p&rest + rest) | p) >> 15 & ones
		// The product puts the four bits next to each other.
		const gather = 1<<48 | 1<<33 | 1<<18 | 1<<3
		odd |= uint32(a*gather>>48&15) << (4 * uint(i))
		some |= uint32(b*gather>>48&15) << (4 * uint(i))
	}
	return some, odd
}

// hide makes the parity of the levels in each group tell the sign of the first
// one, where the format asks for that, and returns the change of the cost.
func (q *quantScratch) hide(p *prices, co []float32, order []uint16, last, ch int, step, inv float32) float32 {
	total, small := float32(0), 0.25*step
	for i := last >> 4; i >= 0; i-- {
		out := (*[16]int16)(q.out[16*i:])
		top := min(15, last-16*i)
		some, odd := occupied(out)
		if some &= 0xFFFF >> uint(15-top); some == 0 {
			continue
		}
		lo, hi := bits.TrailingZeros32(some), bits.Len32(some)-1
		if hi-lo <= 3 {
			continue
		}
		total--
		if (bits.OnesCount32(odd&some)&1 != 0) == (out[lo] < 0) {
			continue
		}
		g1 := &p.bin[ctxGreater1+16*ch+1]
		best, at, to := float32(math.Inf(1)), 0, int16(0)
		for k := range top + 1 {
			a := co[order[16*i+k]&1023]
			neg := a < 0
			a = magnitude(a)
			v := out[k]
			if v == 0 && a < small {
				continue // some other level is always cheaper to change
			}
			v = max(v, -v)
			try := func(n int16, rate float32) {
				x, y := float32(n)*step, float32(v)*step
				j := float32(float32((x-y)*(x+y-2*a))*inv) + rate
				if j < best {
					best, at, to = j, k, n
					if neg {
						to = -n
					}
				}
			}
			switch {
			case v == 0:
				if k > lo || neg == (out[lo] < 0) {
					try(1, 3+g1[0])
				}
			case v == 1:
				try(2, g1[1]-g1[0]+0.5)
				if k != lo && k != hi {
					try(0, -3-g1[0])
				}
			default:
				try(v+1, 0.7)
				if v == 2 {
					try(1, g1[0]-g1[1]-0.5)
				} else {
					try(v-1, -0.7)
				}
			}
		}
		out[at] = to
		total += best
	}
	return total
}
