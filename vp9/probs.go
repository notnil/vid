package vp9

import (
	"unsafe"

	"github.com/notnil/vid/internal/arith"
)

// Sizes of transforms.
const (
	tx4 = iota
	tx8
	tx16
	tx32
	txSelect // each block has its own
)

// Values of the reference mode.
const (
	refSingle = iota
	refCompound
	refSelect
)

// Trees: an entry above zero is the index of the next pair, another one is
// the negative of a value.
type tree []int8

var (
	modeTree      = tree{-dcPred, 2, -tmPred, 4, -vPred, 6, 8, 12, -hPred, 10, -d135Pred, -d117Pred, -d45Pred, 14, -d63Pred, 16, -d153Pred, -d207Pred}
	interTree     = tree{-(zeroMV - nearestMV), 2, 0, 4, -(nearMV - nearestMV), -(newMV - nearestMV)}
	partitionTree = tree{-partNone, 2, -partHorizontal, 4, -partVertical, -partSplit}
	filterTree    = tree{0, 2, -1, -2}
	segmentTree   = tree{2, 4, 6, 8, 10, 12, 0, -1, -2, -3, -4, -5, -6, -7}
	jointTree     = tree{0, 2, -1, 4, -2, -3}
	classTree     = tree{0, 2, -1, 4, 6, 8, -2, -3, 10, 12, -4, -5, -6, 14, 16, 18, -7, -8, -9, -10}
	fractionTree  = tree{0, 2, -1, 4, -2, -3}
)

func readTree(r *arith.Reader, t tree, p []uint8) int {
	i := 0
	for {
		if r.Bit(p[i>>1]) {
			i++
		}
		next := int(t[i])
		if next <= 0 {
			return -next
		}
		i = next
	}
}

// component has the probabilities of one direction of a motion vector.
type component struct {
	sign     uint8
	classes  [10]uint8
	low      uint8
	bits     [10]uint8
	lowPart  [2][3]uint8
	part     [3]uint8
	lowEight uint8
	eighth   uint8
}

type tokenProbs = [2][2][6][6][3]uint8

// probs are all probabilities that change during a stream.
type probs struct {
	modes       [4][9]uint8
	chroma      [10][9]uint8
	partitions  [16][3]uint8
	tokens      [4]tokenProbs
	filters     [4][2]uint8
	interModes  [7][3]uint8
	inter       [4]uint8
	compound    [5]uint8
	single      [5][2]uint8
	compoundRef [5]uint8
	tx8         [2]uint8
	tx16        [2][2]uint8
	tx32        [2][3]uint8
	skip        [3]uint8
	joints      [3]uint8
	mv          [2]component
}

var defaultProbs = probs{
	modes: defaultModes, chroma: defaultChromaModes, partitions: defaultPartitions,
	tokens:  [4]tokenProbs{defaultTokens4, defaultTokens8, defaultTokens16, defaultTokens32},
	filters: defaultFilters, interModes: defaultInterModes, inter: defaultInter, compound: defaultCompound,
	single: defaultSingleRef, compoundRef: defaultCompoundRef,
	tx8: [2]uint8{100, 66}, tx16: [2][2]uint8{{20, 152}, {15, 101}}, tx32: [2][3]uint8{{3, 136, 37}, {5, 52, 13}},
	skip: defaultSkip, joints: [3]uint8{32, 64, 96},
	mv: [2]component{{
		sign: 128, classes: [10]uint8{224, 144, 192, 168, 192, 176, 192, 198, 198, 245}, low: 216,
		bits:    [10]uint8{136, 140, 148, 160, 176, 192, 224, 234, 234, 240},
		lowPart: [2][3]uint8{{128, 128, 64}, {96, 112, 64}}, part: [3]uint8{64, 96, 64}, lowEight: 160, eighth: 128,
	}, {
		sign: 128, classes: [10]uint8{216, 128, 176, 160, 176, 176, 192, 198, 198, 208}, low: 208,
		bits:    [10]uint8{136, 140, 148, 160, 176, 192, 224, 234, 234, 240},
		lowPart: [2][3]uint8{{128, 128, 64}, {96, 112, 64}}, part: [3]uint8{64, 96, 64}, lowEight: 160, eighth: 128,
	}},
}

type componentCounts struct {
	sign     [2]uint32
	classes  [11]uint32
	low      [2]uint32
	bits     [10][2]uint32
	lowPart  [2][4]uint32
	part     [4]uint32
	lowEight [2]uint32
	eighth   [2]uint32
}

// tokenCounts are for zero, one, more, and the end of the block, and for how
// often there could have been an end.
type tokenCounts = [6][6][5]uint32

// counts are how often each symbol occurs in a frame.
type counts struct {
	modes       [4][10]uint32
	chroma      [10][10]uint32
	partitions  [16][4]uint32
	tokens      [4][2][2]tokenCounts
	filters     [4][3]uint32
	interModes  [7][4]uint32
	inter       [4][2]uint32
	compound    [5][2]uint32
	single      [5][2][2]uint32
	compoundRef [5][2]uint32
	tx8         [2][2]uint32
	tx16        [2][3]uint32
	tx32        [2][4]uint32
	skip        [3][2]uint32
	joints      [4]uint32
	mv          [2]componentCounts
}

func (c *counts) add(o *counts) {
	const n = unsafe.Sizeof(*c) / 4
	a, b := (*[n]uint32)(unsafe.Pointer(c)), (*[n]uint32)(unsafe.Pointer(o))
	for i := range a {
		a[i] += b[i]
	}
}

// updateProb reads a change of a probability.
func updateProb(r *arith.Reader, p *uint8) {
	if !r.Bit(252) {
		return
	}
	var v int
	switch {
	case !r.Flag():
		v = r.Uint(4)
	case !r.Flag():
		v = r.Uint(4) + 16
	case !r.Flag():
		v = r.Uint(5) + 32
	default:
		if v = r.Uint(7) + 64; v >= 129 {
			v = v<<1 - 129 + r.Uint(1)
		}
	}
	*p = changed(*p, v)
}

// changed returns what becomes of a probability with a change of index v.
func changed(p uint8, v int) uint8 {
	v = int(updateMap[min(v, len(updateMap)-1)])
	center := func(v, m int) int {
		switch {
		case v > 2*m:
			return v
		case v&1 != 0:
			return m - (v+1)>>1
		}
		return m + v>>1
	}
	if m := int(p) - 1; 2*m <= 255 {
		return uint8(1 + center(v, m))
	} else {
		return uint8(255 - center(v, 254-m))
	}
}

func updateVectorProb(r *arith.Reader, p *uint8) {
	if r.Bit(252) {
		*p = uint8(r.Uint(7)<<1 | 1)
	}
}

// read changes the probabilities as the compressed header says.
func (p *probs) read(r *arith.Reader, h *header) (tx, refMode int) {
	update := func(p []uint8) {
		for i := range p {
			updateProb(r, &p[i])
		}
	}
	if !h.lossless {
		if tx = r.Uint(2); tx == tx32 {
			tx += r.Uint(1)
		}
	}
	if tx == txSelect {
		update(p.tx8[:])
		for i := range p.tx16 {
			update(p.tx16[i][:])
		}
		for i := range p.tx32 {
			update(p.tx32[i][:])
		}
	}
	for t := range min(tx, tx32) + 1 {
		if !r.Flag() {
			continue
		}
		for i := range 24 {
			band := &p.tokens[t][i/12][i/6%2][i%6]
			n := 6
			if i%6 == 0 {
				n = 3
			}
			for ctx := range n {
				update(band[ctx][:])
			}
		}
	}
	update(p.skip[:])
	if h.intra() {
		return tx, refSingle
	}
	for i := range p.interModes {
		update(p.interModes[i][:])
	}
	if h.filter == switchable {
		for i := range p.filters {
			update(p.filters[i][:])
		}
	}
	update(p.inter[:])
	if h.bias[refGold] != h.bias[refLast] || h.bias[refAlt] != h.bias[refLast] {
		if r.Flag() {
			refMode = refCompound
			if r.Flag() {
				refMode = refSelect
			}
		}
	}
	if refMode == refSelect {
		update(p.compound[:])
	}
	if refMode != refCompound {
		for i := range p.single {
			update(p.single[i][:])
		}
	}
	if refMode != refSingle {
		update(p.compoundRef[:])
	}
	for i := range p.modes {
		update(p.modes[i][:])
	}
	for i := range p.partitions {
		update(p.partitions[i][:])
	}
	vector := func(p []uint8) {
		for i := range p {
			updateVectorProb(r, &p[i])
		}
	}
	vector(p.joints[:])
	for i := range p.mv {
		c := &p.mv[i]
		updateVectorProb(r, &c.sign)
		vector(c.classes[:])
		updateVectorProb(r, &c.low)
		vector(c.bits[:])
	}
	for i := range p.mv {
		c := &p.mv[i]
		vector(c.lowPart[0][:])
		vector(c.lowPart[1][:])
		vector(c.part[:])
	}
	if h.fine {
		for i := range p.mv {
			updateVectorProb(r, &p.mv[i].lowEight)
			updateVectorProb(r, &p.mv[i].eighth)
		}
	}
	return tx, refMode
}

func ratio(n0, n1 uint32) int {
	total := uint64(n0) + uint64(n1)
	return int(min(max((uint64(n0)*256+total/2)/total, 1), 255))
}

func mix(old uint8, now, factor int) uint8 {
	return uint8((int(old)*(256-factor) + now*factor + 128) >> 8)
}

// adaptTo moves a probability towards what the counts say, by an amount that
// grows with the counts up to limit.
func adaptTo(old uint8, n0, n1, limit uint32, most int) uint8 {
	if n0+n1 == 0 {
		return old
	}
	return mix(old, ratio(n0, n1), most*int(min(n0+n1, limit))/int(limit))
}

func adaptMode(old uint8, n [2]uint32) uint8 { return adaptTo(old, n[0], n[1], 20, 128) }

func adaptTree(t tree, p []uint8, n []uint32) {
	var walk func(i int) uint32
	walk = func(i int) uint32 {
		var c [2]uint32
		for k := range c {
			if v := int(t[i+k]); v <= 0 {
				c[k] = n[-v]
			} else {
				c[k] = walk(v)
			}
		}
		p[i>>1] = adaptMode(p[i>>1], c)
		return c[0] + c[1]
	}
	walk(0)
}

// adapt moves the probabilities p, which are those from before the frame, to
// what its counts say. Those that do not adapt are taken from now, which has
// the changes of the frame's header.
func (p *probs) adapt(now *probs, c *counts, h *header, tx int, afterKey bool) {
	most := 112
	if !h.intra() && afterKey {
		most = 128
	}
	for t := range p.tokens {
		for i := range 144 {
			o := &p.tokens[t][i/72][i/36%2][i/6%6][i%6]
			n := &c.tokens[t][i/72][i/36%2][i/6%6][i%6]
			o[0] = adaptTo(o[0], n[3], n[4]-n[3], 24, most)
			o[1] = adaptTo(o[1], n[0], n[1]+n[2], 24, most)
			o[2] = adaptTo(o[2], n[1], n[2], 24, most)
		}
	}
	if h.intra() {
		tokens := p.tokens
		*p = *now
		p.tokens = tokens
		return
	}
	for i := range p.inter {
		p.inter[i] = adaptMode(p.inter[i], c.inter[i])
	}
	for i := range p.compound {
		p.compound[i] = adaptMode(p.compound[i], c.compound[i])
		p.compoundRef[i] = adaptMode(p.compoundRef[i], c.compoundRef[i])
		p.single[i][0] = adaptMode(p.single[i][0], c.single[i][0])
		p.single[i][1] = adaptMode(p.single[i][1], c.single[i][1])
	}
	for i := range p.interModes {
		adaptTree(interTree, p.interModes[i][:], c.interModes[i][:])
	}
	for i := range p.modes {
		adaptTree(modeTree, p.modes[i][:], c.modes[i][:])
	}
	for i := range p.chroma {
		adaptTree(modeTree, p.chroma[i][:], c.chroma[i][:])
	}
	for i := range p.partitions {
		adaptTree(partitionTree, p.partitions[i][:], c.partitions[i][:])
	}
	if h.filter == switchable {
		for i := range p.filters {
			adaptTree(filterTree, p.filters[i][:], c.filters[i][:])
		}
	} else {
		p.filters = now.filters
	}
	if tx == txSelect {
		for i := range p.tx8 {
			p.tx8[i] = adaptMode(p.tx8[i], c.tx8[i])
			a, b := &c.tx16[i], &c.tx32[i]
			p.tx16[i][0] = adaptMode(p.tx16[i][0], [2]uint32{a[0], a[1] + a[2]})
			p.tx16[i][1] = adaptMode(p.tx16[i][1], [2]uint32{a[1], a[2]})
			p.tx32[i][0] = adaptMode(p.tx32[i][0], [2]uint32{b[0], b[1] + b[2] + b[3]})
			p.tx32[i][1] = adaptMode(p.tx32[i][1], [2]uint32{b[1], b[2] + b[3]})
			p.tx32[i][2] = adaptMode(p.tx32[i][2], [2]uint32{b[2], b[3]})
		}
	} else {
		p.tx8, p.tx16, p.tx32 = now.tx8, now.tx16, now.tx32
	}
	for i := range p.skip {
		p.skip[i] = adaptMode(p.skip[i], c.skip[i])
	}
	adaptTree(jointTree, p.joints[:], c.joints[:])
	for i := range p.mv {
		o, n := &p.mv[i], &c.mv[i]
		o.sign = adaptMode(o.sign, n.sign)
		adaptTree(classTree, o.classes[:], n.classes[:])
		o.low = adaptMode(o.low, n.low)
		for j := range o.bits {
			o.bits[j] = adaptMode(o.bits[j], n.bits[j])
		}
		adaptTree(fractionTree, o.lowPart[0][:], n.lowPart[0][:])
		adaptTree(fractionTree, o.lowPart[1][:], n.lowPart[1][:])
		adaptTree(fractionTree, o.part[:], n.part[:])
		if h.fine {
			o.lowEight = adaptMode(o.lowEight, n.lowEight)
			o.eighth = adaptMode(o.eighth, n.eighth)
		} else {
			o.lowEight, o.eighth = now.mv[i].lowEight, now.mv[i].eighth
		}
	}
}
