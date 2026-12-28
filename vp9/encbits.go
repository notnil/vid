package vp9

import (
	"math"
	"math/bits"
	"sync"
	"unsafe"

	"github.com/notnil/vid/internal/arith"
)

// bitWriter writes the first header.
type bitWriter struct {
	b []byte
	n int
}

func (w *bitWriter) uint(v, n int) {
	for n--; n >= 0; n-- {
		if w.n&7 == 0 {
			w.b = append(w.b, 0)
		}
		w.b[len(w.b)-1] |= byte(v>>n&1) << (7 - w.n&7)
		w.n++
	}
}

func (w *bitWriter) flag(b bool) bool {
	w.uint(b2i(b), 1)
	return b
}

func (w *bitWriter) signed(v, n int) {
	w.uint(max(v, -v), n)
	w.flag(v < 0)
}

// tape records decisions until their probabilities are known. An entry has the
// decision in its lowest bit, and above it the number of a probability.
type tape []uint16

// Numbers of probabilities: first come those of probs in the order in which
// they are in memory.
const (
	probCount   = int(unsafe.Sizeof(probs{}))
	segmentProb = 4000 // those of the tree and then the ones for guesses
	paretoProb  = 4096 // eight for each last probability of a token
	fixedProb   = 1 << 14
	allProbs    = fixedProb + 256
)

const tokenSets = 4 * 2 * 2 * 6 * 6

// taper records the symbols of a row of superblocks and counts them.
type taper struct {
	tape
	base  *probs
	n     counts
	tails [tokenSets][8][2]uint32 // decisions about larger coefficients
	cache [1024]uint8
}

func (t *taper) put(b bool, index int) bool {
	t.tape = append(t.tape, uint16(index)<<1|uint16(b2i(b)))
	return b
}

func (t *taper) fixed(b bool, prob uint8) bool { return t.put(b, fixedProb|int(prob)) }

// index returns the number of a probability in base.
func (t *taper) index(p *uint8) int {
	return int(uintptr(unsafe.Pointer(p)) - uintptr(unsafe.Pointer(t.base)))
}

func (t *taper) bit(b bool, p *uint8) bool { return t.put(b, t.index(p)) }

// code is the way through a tree to a value.
type code struct {
	n     uint8
	nodes [9]uint8
	bits  [9]bool
}

func codesOf(t tree) []code {
	var out []code
	var walk func(i int, c code)
	walk = func(i int, c code) {
		c.nodes[c.n] = uint8(i >> 1)
		c.n++
		for k := range 2 {
			c.bits[c.n-1] = k == 1
			if v := int(t[i+k]); v > 0 {
				walk(v, c)
			} else {
				for len(out) <= -v {
					out = append(out, code{})
				}
				out[-v] = c
			}
		}
	}
	walk(0, code{})
	return out
}

var (
	modeCodes      = codesOf(modeTree)
	interCodes     = codesOf(interTree)
	partitionCodes = codesOf(partitionTree)
	filterCodes    = codesOf(filterTree)
	segmentCodes   = codesOf(segmentTree)
	jointCodes     = codesOf(jointTree)
	classCodes     = codesOf(classTree)
	fractionCodes  = codesOf(fractionTree)
)

func (t *taper) tree(c *code, index int) {
	for i := range c.n {
		t.put(c.bits[i], index+int(c.nodes[i]))
	}
}

func (t *taper) fixedTree(c *code, p []uint8) {
	for i := range c.n {
		t.fixed(c.bits[i], p[c.nodes[i]])
	}
}

// bitCosts has the cost in bits of a decision by its probability in 1/256.
var bitCosts = func() (t [257]float32) {
	for i := range t {
		t[i] = float32(-math.Log2(max(float64(i), 0.5) / 256))
	}
	return t
}()

func costOf(b bool, p uint8) float32 {
	if b {
		return bitCosts[256-int(p)]
	}
	return bitCosts[p]
}

func costPair(p uint8) [2]float32 { return [2]float32{bitCosts[p], bitCosts[256-int(p)]} }

func (c *code) cost(p []uint8) (s float32) {
	for i := range c.n {
		s += costOf(c.bits[i], p[c.nodes[i]])
	}
	return s
}

func treeCosts(out []float32, codes []code, p []uint8) {
	for i := range out {
		out[i] = codes[i].cost(p)
	}
}

// Classes of coefficients: those up to 4 have their own.
const nClasses = 11

func classOf(v int32) int {
	switch {
	case v < 5:
		return int(v)
	case v < 7:
		return 5
	case v < 11:
		return 6
	case v < 19:
		return 7
	case v < 35:
		return 8
	case v < 67:
		return 9
	}
	return 10
}

// extraProbs are the probabilities of the bits of classes from 5 on, and
// classStart is the first value of each.
var (
	extraProbs = [nClasses][]uint8{5: {159}, 6: {165, 145}, 7: {173, 148, 140}, 8: {176, 155, 140, 135}, 9: {180, 157, 141, 134, 130}, 10: cat6[4:]}
	classStart = [nClasses]int32{0, 1, 2, 3, 4, 5, 7, 11, 19, 35, 67}
	// levelOf is what the contexts of later coefficients depend on.
	levelOf = [nClasses]uint8{0, 1, 2, 3, 3, 4, 4, 5, 5, 5, 5}
)

const (
	smallLevels = 67
	mostLevel   = smallLevels + 1<<14 - 1
)

// classes has the classes of small values.
var classes = func() (t [smallLevels + 1]uint8) {
	for v := range t {
		t[v] = uint8(classOf(int32(v)))
	}
	return t
}()

// extraCosts is the part of the cost of a value that is always the same: the
// bits after the class and the sign.
var extraCosts = func() (t [2048]float32) {
	for v := 1; v < len(t); v++ {
		c := classOf(int32(v))
		s := float32(1)
		x := int32(v) - classStart[c]
		n := len(extraProbs[c])
		for i, p := range extraProbs[c] {
			s += costOf(x>>(n-1-i)&1 != 0, p)
		}
		t[v] = s
	}
	return t
}()

// tokenCost has the costs of a coefficient in one context.
type tokenCost struct {
	end, more float32
	class     [nClasses]float32
}

func (t *tokenCost) value(v int32) float32 {
	return t.class[classes[min(v, smallLevels)]] + extraCosts[min(v, 2047)]
}

const vectorCosts = 1024

// prices are the costs in bits of all that a frame can contain.
type prices struct {
	tokens     [4][2][2][6][6]tokenCost
	skip       [3][2]float32
	inter      [4][2]float32
	compound   [5][2]float32
	single     [5][2][2]float32
	pair       [5][2]float32
	interModes [7][4]float32
	filters    [4][3]float32
	tx         [4][2][4]float32
	modes      [4][10]float32
	chroma     [10][10]float32
	partitions [16][4]float32
	joints     [4]float32
	vector     [2][2][vectorCosts]float32 // by direction, whether the last bit is there, and size
	segments   [maxSegments]float32
	guess      [2]float32
}

// keyModeCosts are the costs of modes in pictures without references.
var keyModeCosts, keyChromaCosts, keyPartitionCosts = func() (a [10][10][10]float32, b [10][10]float32, c [16][4]float32) {
	for i := range a {
		for j := range a[i] {
			treeCosts(a[i][j][:], modeCodes, keyModes[i][j][:])
		}
		treeCosts(b[i][:], modeCodes, keyChromaModes[i][:])
	}
	for i := range c {
		treeCosts(c[i][:], partitionCodes, keyPartitions[i][:])
	}
	return
}()

func (c *prices) set(p *probs, intra bool) {
	for i := range tokenSets {
		q := &p.tokens[i/144][i/72%2][i/36%2][i/6%6][i%6]
		t := &c.tokens[i/144][i/72%2][i/36%2][i/6%6][i%6]
		k := costPair(q[0])
		t.end, t.more = k[0], k[1]
		k = costPair(q[1])
		t.class[0] = k[0]
		s := k[1]
		k = costPair(q[2])
		t.class[1] = s + k[0]
		s += k[1]
		var r [8][2]float32
		if q[2] == 0 {
			continue
		}
		for n, p := range pareto[q[2]-1] {
			r[n] = costPair(p)
		}
		t.class[2] = s + r[0][0] + r[1][0]
		t.class[3] = s + r[0][0] + r[1][1] + r[2][0]
		t.class[4] = s + r[0][0] + r[1][1] + r[2][1]
		s += r[0][1]
		t.class[5] = s + r[3][0] + r[4][0]
		t.class[6] = s + r[3][0] + r[4][1]
		s += r[3][1]
		t.class[7] = s + r[5][0] + r[6][0]
		t.class[8] = s + r[5][0] + r[6][1]
		t.class[9] = s + r[5][1] + r[7][0]
		t.class[10] = s + r[5][1] + r[7][1]
	}
	for i := range c.skip {
		c.skip[i] = costPair(p.skip[i])
	}
	for ctx := range 2 {
		for most, q := range [4][]uint8{nil, p.tx8[ctx:][:1], p.tx16[ctx][:], p.tx32[ctx][:]} {
			s := float32(0)
			for i, v := range q {
				k := costPair(v)
				c.tx[most][ctx][i] = s + k[0]
				s += k[1]
			}
			c.tx[most][ctx][most] = s
		}
	}
	if intra {
		return
	}
	for i := range c.inter {
		c.inter[i] = costPair(p.inter[i])
		treeCosts(c.modes[i][:], modeCodes, p.modes[i][:])
		treeCosts(c.filters[i][:], filterCodes, p.filters[i][:])
	}
	for i := range c.compound {
		c.compound[i] = costPair(p.compound[i])
		c.pair[i] = costPair(p.compoundRef[i])
		for k := range 2 {
			c.single[i][k] = costPair(p.single[i][k])
		}
	}
	for i := range c.interModes {
		treeCosts(c.interModes[i][:], interCodes, p.interModes[i][:])
	}
	for i := range c.chroma {
		treeCosts(c.chroma[i][:], modeCodes, p.chroma[i][:])
	}
	for i := range c.partitions {
		treeCosts(c.partitions[i][:], partitionCodes, p.partitions[i][:])
	}
	treeCosts(c.joints[:], jointCodes, p.joints[:])
	for i := range c.vector {
		for v := 1; v < vectorCosts; v++ {
			c.vector[i][0][v], c.vector[i][1][v] = componentCosts(&p.mv[i], v)
		}
	}
}

// splitVector returns the parts of a component of a vector.
func splitVector(v int) (class, whole, part, eighth int) {
	v--
	class = max(bits.Len(uint(v>>3))-1, 0)
	if class > 0 {
		v -= 2 << (class + 2)
	}
	return class, v >> 3, v >> 1 & 3, v & 1
}

// componentCosts returns the costs of a component without and with its last
// bit.
func componentCosts(p *component, v int) (coarse, fine float32) {
	class, whole, part, eighth := splitVector(v)
	s := 1 + classCodes[class].cost(p.classes[:])
	last := p.eighth
	if class == 0 {
		s += costOf(whole != 0, p.low) + fractionCodes[part].cost(p.lowPart[whole][:])
		last = p.lowEight
	} else {
		for i := range class {
			s += costOf(whole>>i&1 != 0, p.bits[i])
		}
		s += fractionCodes[part].cost(p.part[:])
	}
	return s, s + costOf(eighth != 0, last)
}

// difference returns the cost of a vector after its prediction.
func (c *prices) difference(v, pred mv, fine bool) float32 {
	d := [2]int{int(v.y) - int(pred.y), int(v.x) - int(pred.x)}
	s := c.joints[2*b2i(d[0] != 0)+b2i(d[1] != 0)]
	f := b2i(fine && small(pred))
	for i, x := range d {
		if x = max(x, -x); x > 0 {
			if x >= vectorCosts {
				s += 2 * float32(bits.Len(uint(x/vectorCosts)))
				x = vectorCosts - 1
			}
			s += c.vector[i][f][x]
		}
	}
	return s
}

// changes has the index of the change that turns one probability into another.
var changes = sync.OnceValue(func() *[256][256]uint8 {
	t := new([256][256]uint8)
	for p := 1; p < 256; p++ {
		for v := 253; v >= 0; v-- {
			t[p][changed(uint8(p), v)] = uint8(v)
		}
	}
	return t
})

func changeCost(v int) int {
	switch {
	case v < 32:
		return 5 + v>>4
	case v < 64:
		return 8
	case v < 129:
		return 10
	}
	return 11
}

func writeChange(w *arith.Writer, v int) {
	switch {
	case v < 16:
		w.Uint(0, 1)
		w.Uint(v, 4)
	case v < 32:
		w.Uint(2, 2)
		w.Uint(v-16, 4)
	case v < 64:
		w.Uint(6, 3)
		w.Uint(v-32, 5)
	case v < 129:
		w.Uint(7, 3)
		w.Uint(v-64, 7)
	default:
		w.Uint(7, 3)
		w.Uint((v+129)>>1-64, 7)
		w.Uint((v+129)&1, 1)
	}
}

// saves returns by how many bits the cost of decisions falls if the
// probability changes from p to q.
func saves(n [2]uint32, p, q uint8) float32 {
	return float32(n[0])*(bitCosts[p]-bitCosts[q]) + float32(n[1])*(bitCosts[256-int(p)]-bitCosts[256-int(q)])
}

// improve writes the change of a probability that saves most, if there is one.
func improve(w *arith.Writer, p *uint8, n [2]uint32, tails *[8][2]uint32) {
	was, best := *p, *p
	if n[0]+n[1] > 0 {
		want := uint8(ratio(n[0], n[1]))
		gain := bitCosts[4] - bitCosts[252]
		table := &changes()[was]
		step := 1
		if want > was {
			step = -1
		}
		for q := int(want); q != int(was); q += step {
			s := saves(n, was, uint8(q)) - float32(changeCost(int(table[q])))
			if tails != nil && s+100 > gain {
				a, b := &pareto[was-1], &pareto[q-1]
				for i := range tails {
					s += saves(tails[i], a[i], b[i])
				}
			}
			if s > gain {
				best, gain = uint8(q), s
			}
		}
	}
	if w.Bit(best != was, 252) {
		writeChange(w, int(changes()[was][best]))
		*p = best
	}
}

// improveVector is improve for the probabilities of vectors.
func improveVector(w *arith.Writer, p *uint8, n [2]uint32) {
	was, now := *p, *p
	if n[0]+n[1] > 0 {
		now = uint8(ratio(n[0], n[1])) | 1
	}
	if w.Bit(saves(n, was, now) > 7+bitCosts[4]-bitCosts[252], 252) {
		w.Uint(int(now>>1), 7)
		*p = now
	}
}

// splitCounts turns the counts of the values of a tree into those of its
// decisions.
func splitCounts(t tree, n []uint32, out [][2]uint32) {
	var walk func(i int) uint32
	walk = func(i int) uint32 {
		for k := range 2 {
			if v := int(t[i+k]); v <= 0 {
				out[i>>1][k] = n[-v]
			} else {
				out[i>>1][k] = walk(v)
			}
		}
		return out[i>>1][0] + out[i>>1][1]
	}
	walk(0)
}

// write is the counterpart of read: it writes the compressed header with the
// changes that the counts make worthwhile, and applies them.
func (p *probs) write(w *arith.Writer, h *header, tx, refMode int, n *counts, tails *[tokenSets][8][2]uint32) {
	one := func(p []uint8, n [][2]uint32) {
		for i := range p {
			improve(w, &p[i], n[i], nil)
		}
	}
	var split [16][2]uint32
	ofTree := func(p []uint8, t tree, n []uint32) {
		splitCounts(t, n, split[:])
		one(p, split[:])
	}
	if !h.lossless {
		w.Uint(min(tx, tx32), 2)
		if tx >= tx32 {
			w.Uint(tx-tx32, 1)
		}
	}
	if tx == txSelect {
		one(p.tx8[:], n.tx8[:])
		for i := range p.tx16 {
			a := &n.tx16[i]
			one(p.tx16[i][:], [][2]uint32{{a[0], a[1] + a[2]}, {a[1], a[2]}})
		}
		for i := range p.tx32 {
			a := &n.tx32[i]
			one(p.tx32[i][:], [][2]uint32{{a[0], a[1] + a[2] + a[3]}, {a[1], a[2] + a[3]}, {a[2], a[3]}})
		}
	}
	for t := range min(tx, tx32) + 1 {
		// Without changes a single bit is enough.
		try, before := *w, p.tokens[t]
		try.Buf = nil
		c := &n.tokens[t]
		pass := func(w *arith.Writer) {
			for i := range 144 {
				if i/6%6 == 0 && i%6 >= 3 {
					continue
				}
				q := &p.tokens[t][i/72][i/36%2][i/6%6][i%6]
				k := &c[i/72][i/36%2][i/6%6][i%6]
				improve(w, &q[0], [2]uint32{k[3], k[4] - k[3]}, nil)
				improve(w, &q[1], [2]uint32{k[0], k[1] + k[2]}, nil)
				improve(w, &q[2], [2]uint32{k[1], k[2]}, &tails[t*144+i])
			}
		}
		pass(&try)
		if w.Flag(p.tokens[t] != before) {
			p.tokens[t] = before
			pass(w)
		}
	}
	one(p.skip[:], n.skip[:])
	if h.intra() {
		return
	}
	for i := range p.interModes {
		ofTree(p.interModes[i][:], interTree, n.interModes[i][:])
	}
	if h.filter == switchable {
		for i := range p.filters {
			ofTree(p.filters[i][:], filterTree, n.filters[i][:])
		}
	}
	one(p.inter[:], n.inter[:])
	if h.bias[refGold] != h.bias[refLast] || h.bias[refAlt] != h.bias[refLast] {
		if w.Flag(refMode != refSingle) {
			w.Flag(refMode == refSelect)
		}
	}
	if refMode == refSelect {
		one(p.compound[:], n.compound[:])
	}
	if refMode != refCompound {
		for i := range p.single {
			one(p.single[i][:], n.single[i][:])
		}
	}
	if refMode != refSingle {
		one(p.compoundRef[:], n.compoundRef[:])
	}
	for i := range p.modes {
		ofTree(p.modes[i][:], modeTree, n.modes[i][:])
	}
	for i := range p.partitions {
		ofTree(p.partitions[i][:], partitionTree, n.partitions[i][:])
	}
	vector := func(p []uint8, n [][2]uint32) {
		for i := range p {
			improveVector(w, &p[i], n[i])
		}
	}
	vectorTree := func(p []uint8, t tree, n []uint32) {
		splitCounts(t, n, split[:])
		vector(p, split[:])
	}
	vectorTree(p.joints[:], jointTree, n.joints[:])
	for i := range p.mv {
		c, n := &p.mv[i], &n.mv[i]
		improveVector(w, &c.sign, n.sign)
		vectorTree(c.classes[:], classTree, n.classes[:])
		improveVector(w, &c.low, n.low)
		vector(c.bits[:], n.bits[:])
	}
	for i := range p.mv {
		c, n := &p.mv[i], &n.mv[i]
		vectorTree(c.lowPart[0][:], fractionTree, n.lowPart[0][:])
		vectorTree(c.lowPart[1][:], fractionTree, n.lowPart[1][:])
		vectorTree(c.part[:], fractionTree, n.part[:])
	}
	if h.fine {
		for i := range p.mv {
			improveVector(w, &p.mv[i].lowEight, n.mv[i].lowEight)
			improveVector(w, &p.mv[i].eighth, n.mv[i].eighth)
		}
	}
}

// resolve lists the probabilities by their numbers.
func (p *probs) resolve(out *[allProbs]uint8, s *segmentation) {
	copy(out[:], unsafe.Slice((*uint8)(unsafe.Pointer(p)), probCount))
	copy(out[segmentProb:], s.tree[:])
	copy(out[segmentProb+len(s.tree):], s.pred[:])
	for i := range tokenSets {
		if last := p.tokens[i/144][i/72%2][i/36%2][i/6%6][i%6][2]; last > 0 {
			copy(out[paretoProb+8*i:], pareto[last-1][:])
		}
	}
	for i := range 256 {
		out[fixedProb+i] = uint8(i)
	}
}

func (t tape) write(w *arith.Writer, probs *[allProbs]uint8) {
	for _, v := range t {
		w.Bit(v&1 != 0, probs[min(int(v>>1), allProbs-1)])
	}
}
