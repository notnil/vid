package vp8

import (
	"math"
	"math/bits"
)

// boolWriter is the arithmetic encoder that matches boolReader.
type boolWriter struct {
	rng   uint32 // the range minus one
	value uint32
	run   int // pending bytes of 0xFF, which a carry may still change
	nb    int
	buf   []byte
}

// reset starts a new partition in the memory of the last one.
func (w *boolWriter) reset() { *w = boolWriter{rng: 254, nb: -8, buf: w.buf[:0]} }

func (w *boolWriter) bit(b bool, prob uint8) bool {
	split := w.rng * uint32(prob) >> 8
	if b {
		w.value += split + 1
		w.rng -= split + 1
	} else {
		w.rng = split
	}
	if w.rng < 127 {
		s := bits.LeadingZeros8(uint8(w.rng + 1))
		w.rng = (w.rng+1)<<s - 1
		w.value <<= s
		w.nb += s
		if w.nb > 0 {
			w.flush()
		}
	}
	return b
}

func (w *boolWriter) flush() {
	s := 8 + w.nb
	v := w.value >> s
	w.value -= v << s
	w.nb -= 8
	if v&0xFF == 0xFF {
		w.run++
		return
	}
	carry := v&0x100 != 0
	if carry && len(w.buf) > 0 {
		w.buf[len(w.buf)-1]++
	}
	fill := byte(0xFF)
	if carry {
		fill = 0
	}
	for ; w.run > 0; w.run-- {
		w.buf = append(w.buf, fill)
	}
	w.buf = append(w.buf, byte(v))
}

func (w *boolWriter) uint(v, n int) {
	for n--; n >= 0; n-- {
		w.bit(v>>n&1 == 1, 128)
	}
}

func (w *boolWriter) flag(b bool) bool { return w.bit(b, 128) }

// signed writes an optional value of n bits and a sign.
func (w *boolWriter) signed(v, n int) {
	if w.flag(v != 0) {
		w.uint(max(v, -v), n)
		w.flag(v < 0)
	}
}

func (w *boolWriter) finish() []byte {
	w.uint(0, 9-w.nb)
	w.nb = 0
	w.flush()
	return w.buf
}

// tape records decisions until their probabilities are known. An entry has the
// decision in its lowest bit, and above it the number of a probability, or a
// fixed one after fixedProb.
type tape []uint16

const fixedProb = 1 << 14

func (t *tape) bit(b bool, p int) bool {
	v := uint16(p) << 1
	if b {
		v |= 1
	}
	*t = append(*t, v)
	return b
}

func (t *tape) fixed(b bool, prob uint8) bool { return t.bit(b, fixedProb|int(prob)) }

type counts [][2]uint32

// reset returns n counts of zero.
func (c *counts) reset(n int) counts {
	*c = resize(*c, n)
	clear(*c)
	return *c
}

func (t tape) count(c counts) {
	for _, v := range t {
		if v>>1 < fixedProb {
			c[v>>1][v&1]++
		}
	}
}

func (t tape) write(w *boolWriter, probs []uint8) {
	for _, v := range t {
		p := uint8(v >> 1)
		if v>>1 < fixedProb {
			p = probs[v>>1]
		}
		w.bit(v&1 == 1, p)
	}
}

// bitCosts has the cost of a decision in 1/256 bits by its probability in
// 1/256.
var bitCosts = func() (t [257]uint16) {
	for i := range t {
		t[i] = uint16(math.Round(-256 * math.Log2(max(float64(i), 0.5)/256)))
	}
	return t
}()

func cost0(p uint8) int { return int(bitCosts[p]) }
func cost1(p uint8) int { return int(bitCosts[256-int(p)]) }

func costOf(b bool, p uint8) int {
	if b {
		return cost1(p)
	}
	return cost0(p)
}

// best returns the probability that fits counts.
func best(c [2]uint32) uint8 {
	n := uint64(c[0]) + uint64(c[1])
	if n == 0 {
		return 128
	}
	return uint8(min(max((uint64(c[0])*256+n/2)/n, 1), 255))
}

// saves returns by how much the cost of the decisions in c falls if the
// probability changes from p to q, in 1/256 bits.
func saves(c [2]uint32, p, q uint8) int {
	return int(c[0])*(cost0(p)-cost0(q)) + int(c[1])*(cost1(p)-cost1(q))
}

// Numbers of the probabilities in the first partition.
const (
	pSegment = 0
	pSkip    = 3
	pInter   = 4
	pOther   = 5
	pAlt     = 6
	pLuma    = 7
	pChroma  = pLuma + 4
	pVector  = pChroma + 3
	pCount   = pVector + 2*mvProbs
)

const (
	maxCost = 68   // levels from here on only differ in extra bits
	maxMV   = 1023 // the largest difference of a vector
)

// prices are the costs of coefficients and vectors, in 1/256 bits.
type prices struct {
	level  [nPlane][nBand][nContext][maxCost]uint16
	more   [nPlane][nBand][nContext][2]uint16 // whether there are more coefficients
	vector [2][maxMV + 1]uint16
}

// extraCosts is the part of the cost of a level that is always the same: the
// sign and the bits after the tree.
var extraCosts = func() (t [2049]uint16) {
	for v := 1; v < len(t); v++ {
		c := 256
		switch {
		case v < 5:
		case v <= 6:
			c += costOf(v == 6, 159)
		case v <= 10:
			c += costOf(v >= 9, 165) + costOf(v&1 == 0, 145)
		default:
			cat := category(v)
			p := catProbs[cat]
			x := v - 3 - 8<<cat
			for i, pr := range p {
				c += costOf(x>>(len(p)-1-i)&1 == 1, pr)
			}
		}
		t[v] = uint16(c)
	}
	return t
}()

func category(v int) int {
	switch {
	case v < 19:
		return 0
	case v < 35:
		return 1
	case v < 67:
		return 2
	}
	return 3
}

func (t *prices) tokens(probs *tokenProbs) {
	for i := range probs {
		for j := range probs[i] {
			for k := range probs[i][j] {
				p := &probs[i][j][k]
				t.more[i][j][k] = [2]uint16{uint16(cost0(p[0])), uint16(cost1(p[0]))}
				l := &t.level[i][j][k]
				l[0] = uint16(cost0(p[1]))
				c := cost1(p[1])
				l[1] = uint16(c + cost0(p[2]))
				c += cost1(p[2])
				d := c + cost0(p[3])
				l[2] = uint16(d + cost0(p[4]))
				l[3] = uint16(d + cost1(p[4]) + cost0(p[5]))
				l[4] = uint16(d + cost1(p[4]) + cost1(p[5]))
				c += cost1(p[3])
				d = c + cost0(p[6])
				fill := func(from, to, c int) {
					for v := from; v < to; v++ {
						l[v] = uint16(c)
					}
				}
				fill(5, 7, d+cost0(p[7]))
				fill(7, 11, d+cost1(p[7]))
				c += cost1(p[6])
				fill(11, 19, c+cost0(p[8])+cost0(p[9]))
				fill(19, 35, c+cost0(p[8])+cost1(p[9]))
				fill(35, 67, c+cost1(p[8])+cost0(p[10]))
				fill(67, maxCost, c+cost1(p[8])+cost1(p[10]))
			}
		}
	}
}

func (t *prices) vectors(probs *vectorProbs) {
	for c := range probs {
		p := &probs[c]
		for v := range t.vector[c] {
			sum := 0
			component(v, func(b bool, i int) bool { sum += costOf(b, p[i]); return b })
			t.vector[c][v] = uint16(sum)
		}
	}
}

// of returns the cost of a vector after its prediction, which must be close
// enough.
func (t *prices) of(v, pred mv) int {
	y, x := int(v.y)-int(pred.y), int(v.x)-int(pred.x)
	return int(t.vector[0][max(y, -y)&maxMV]) + int(t.vector[1][max(x, -x)&maxMV])
}

// component codes one component of the difference of a vector. The sign of a
// negative one comes out positive, so that the caller has to replace it if it
// matters.
func component(v int, bit func(b bool, i int) bool) {
	a := max(v, -v)
	if bit(a > 7, mvLong) {
		for i := range 3 {
			bit(a>>i&1 == 1, mvBits+i)
		}
		for i := mvWidth - 1; i > 3; i-- {
			bit(a>>i&1 == 1, mvBits+i)
		}
		if a > 15 {
			bit(a>>3&1 == 1, mvBits+3)
		}
	} else {
		i := 0
		if bit(a > 3, mvShort) {
			i = 1
		}
		j := 0
		if bit(a>>1&1 == 1, mvShort+1+3*i) {
			j = 1
		}
		bit(a&1 == 1, mvShort+2+3*i+j)
	}
	if a != 0 {
		bit(v < 0, mvSign)
	}
}

// putMode codes the mode of a block as a series of decisions.
func putMode(m uint8, p *[9]uint8, bit func(bool, uint8) bool) {
	if bit(m != predDC, p[0]) && bit(m != predTM, p[1]) && bit(m != predVE, p[2]) {
		if !bit(m >= predLD, p[3]) {
			if bit(m != predHE, p[4]) {
				bit(m != predRD, p[5])
			}
		} else if bit(m != predLD, p[6]) && bit(m != predVL, p[7]) {
			bit(m != predHD, p[8])
		}
	}
}

// putChroma codes the mode of chroma. bit gets the number of the probability.
func putChroma(m uint8, bit func(bool, int) bool) {
	if bit(m != predDC, 0) && bit(m != predVE, 1) {
		bit(m != predHE, 2)
	}
}

// modeCosts4 has the costs of the modes of blocks in key frames, by those above
// and to the left. interCosts4 is for other frames.
var modeCosts4, interCosts4 = func() (t [nPred][nPred][nPred]uint16, u [nPred]uint16) {
	cost := func(m int, p *[9]uint8) uint16 {
		c := 0
		putMode(uint8(m), p, func(b bool, p uint8) bool { c += costOf(b, p); return b })
		return uint16(c)
	}
	for m := range u {
		for i := range t {
			for j := range t[i] {
				t[i][j][m] = cost(m, &modeProbs[i][j])
			}
		}
		u[m] = cost(m, &interModeProbs)
	}
	return t, u
}()

// tokenBase is the number of the first probability of a context.
func tokenBase(plane, band, ctx int) int { return ((plane*nBand+band)*nContext + ctx) * nProb }

// block records the levels of a block. They are in strip layout, and end is
// the position after the last one that is not zero.
func (t *tape) block(c []int16, plane, ctx, first, end int) {
	_ = c[51]
	p := tokenBase(plane, int(bands[first]), ctx)
	if !t.bit(end > first, p) {
		return
	}
	for n := first; n < end; {
		v := int(c[scan[n&15]])
		neg := v < 0
		v = max(v, -v)
		n++
		if !t.bit(v != 0, p+1) {
			p = tokenBase(plane, int(bands[n&31]), 0)
			continue
		}
		next := 1
		if t.bit(v > 1, p+2) {
			next = 2
			if !t.bit(v > 4, p+3) {
				if t.bit(v > 2, p+4) {
					t.bit(v == 4, p+5)
				}
			} else if !t.bit(v > 10, p+6) {
				if !t.bit(v > 6, p+7) {
					t.fixed(v == 6, 159)
				} else {
					t.fixed(v >= 9, 165)
					t.fixed(v&1 == 0, 145)
				}
			} else {
				cat := category(v)
				t.bit(cat >= 2, p+8)
				t.bit(cat&1 == 1, p+9+cat>>1)
				x := v - 3 - 8<<cat
				for i, pr := range catProbs[cat] {
					t.fixed(x>>(len(catProbs[cat])-1-i)&1 == 1, pr)
				}
			}
		}
		t.fixed(neg, 128)
		if n == 16 {
			return
		}
		p = tokenBase(plane, int(bands[n]), next)
		if !t.bit(n < end, p) {
			return
		}
	}
}
