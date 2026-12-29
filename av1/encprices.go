package av1

import (
	"math"
	"math/bits"
)

const (
	vectorCosts = 1024 // sizes of differences whose cost is known
	levelCosts  = 13   // levels from 3 to 15
)

// prices are the costs in bits of all that a frame can contain, in the state
// that the distributions have in a place.
type prices struct {
	part     [nBlLevels][4][nPartitions]float32
	edge     [2][nBlLevels][4][2]float32 // where only a half fits: across or down
	keyModes [5][5][nIntraPredModes]float32
	modes    [4][nIntraPredModes]float32
	angle    [8][7]float32
	uv       [2][nIntraPredModes][nUvIntraPredModes]float32
	cflSign  [8]float32
	cflAlpha [6][16]float32
	txSize   [4][3][3]float32
	txSplit  [7][3][2]float32
	types7   [2][nIntraPredModes][nTxTypes]float32 // by type
	types5   [3][nIntraPredModes][nTxTypes]float32
	types16  [2][nTxTypes]float32
	types12  [nTxTypes]float32
	types2   [4][2]float32 // the second is for DCT
	skip     [3][2]float32
	recur    [nBsSizes][2]float32
	recurSet [5]float32
	segment  [3][maxSegments]float32

	inter     [4][2]float32
	pair      [5][2]float32
	direction [5][2]float32
	ref       [6][3][2]float32
	fwd       [3][3][2]float32
	bwd       [2][3][2]float32
	uni       [3][3][2]float32
	isNew     [6][2]float32
	isGlobal  [2][2]float32
	isNear    [6][2]float32
	further   [3][2]float32
	pairModes [8][8]float32
	filter    [8][3]float32
	skipMode  [3][2]float32
	average   [6][2]float32
	motion    [nBsSizes][3]float32
	overlap   [nBsSizes][2]float32
	joints    [4]float32
	vector    [2][2][vectorCosts]float32 // by direction, whether the last bit is there, and size

	empty   [nTxSizes][13][2]float32
	ends    [7][2][2][11]float32 // by the class of the type as well
	endBit  [nTxSizes][2][9][2]float32
	endBase [nTxSizes][2][4][3]float32
	base    [nTxSizes][2][41][4]float32
	high    [4][2][21][levelCosts]float32
	dcSign  [2][3][2]float32
}

// bitCost maps a probability in units of 1/512 to bits.
var bitCost = func() (t [513]float32) {
	for i := range t {
		t[i] = float32(-math.Log2((float64(i) + 0.4) / 512))
	}
	return
}()

func costPair(cdf *[2]uint16) [2]float32 {
	p := min(cdf[0]>>6, 512)
	return [2]float32{bitCost[512-p], bitCost[p]}
}

// symbolCosts prices the symbols of a distribution.
func symbolCosts(out []float32, cdf []uint16) {
	n := len(out) - 1
	prev := uint16(32768)
	for i := range out {
		v := uint16(0)
		if i < n {
			v = cdf[i]
		}
		out[i] = bitCost[min((prev-v)>>6, 512)]
		prev = v
	}
}

// typeCosts prices the symbols for a set of transform types.
func typeCosts(out *[nTxTypes]float32, cdf []uint16, from, n int) {
	var t [nTxTypes]float32
	symbolCosts(t[:n], cdf)
	for i := range n {
		out[txTypesPerSet[from+i]] = t[i]
	}
}

func eobCDF(c *coefCDF, size, ch, one int) []uint16 {
	switch size {
	case 0:
		return c.eobBin16[ch][one][:]
	case 1:
		return c.eobBin32[ch][one][:]
	case 2:
		return c.eobBin64[ch][one][:]
	case 3:
		return c.eobBin128[ch][one][:]
	case 4:
		return c.eobBin256[ch][one][:]
	case 5:
		return c.eobBin512[ch][:]
	}
	return c.eobBin1024[ch][:]
}

// set works out the prices of everything but coefficients.
func (c *prices) set(f *cdfs, intra bool) {
	m := &f.m
	for bl := bl64x64; bl < nBlLevels; bl++ {
		for i := range 4 {
			cdf := &m.partition[bl][i]
			symbolCosts(c.part[bl][i][:partitionTypeCount[bl]+1], cdf[:])
			for k := range 2 {
				c.edge[k][bl][i] = costPair(&[2]uint16{uint16(edgeP(cdf[:], k == 1, bl))})
			}
		}
	}
	for i := range c.angle {
		symbolCosts(c.angle[i][:], m.angleDelta[i][:])
	}
	for i := range c.uv {
		for j := range c.uv[i] {
			symbolCosts(c.uv[i][j][:nUvIntraPredModes-1+i], m.uvMode[i][j][:])
		}
	}
	symbolCosts(c.cflSign[:], m.cflSign[:])
	for i := range c.cflAlpha {
		symbolCosts(c.cflAlpha[i][:], m.cflAlpha[i][:])
	}
	for i := range c.txSize {
		for j := range c.txSize[i] {
			symbolCosts(c.txSize[i][j][:min(i+2, 3)], m.txsz[i][j][:])
		}
	}
	for j := range nIntraPredModes {
		for i := range c.types7 {
			typeCosts(&c.types7[i][j], m.txtpIntra1[i][j][:], 5, 7)
		}
		for i := range c.types5 {
			typeCosts(&c.types5[i][j], m.txtpIntra2[i][j][:], 0, 5)
		}
	}
	for i := range c.skip {
		c.skip[i] = costPair(&m.skip[i])
		symbolCosts(c.segment[i][:], m.segID[i][:])
	}
	for i := range c.recur {
		c.recur[i] = costPair(&m.useFilterIntra[i])
	}
	symbolCosts(c.recurSet[:], m.filterIntra[:])
	if intra {
		for i := range f.kfym {
			for j := range f.kfym[i] {
				symbolCosts(c.keyModes[i][j][:], f.kfym[i][j][:])
			}
		}
		return
	}
	for i := range c.txSplit {
		for j := range c.txSplit[i] {
			c.txSplit[i][j] = costPair(&m.txpart[i][j])
		}
	}
	for i := range c.types16 {
		typeCosts(&c.types16[i], m.txtpInter1[i][:], 24, 16)
	}
	typeCosts(&c.types12, m.txtpInter2[:], 12, 12)
	for i := range c.types2 {
		c.types2[i] = costPair(&m.txtpInter3[i])
	}
	k := &f.mi
	for i := range c.modes {
		symbolCosts(c.modes[i][:], k.yMode[i][:])
		c.inter[i] = costPair(&k.intra[i])
	}
	for i := range c.pair {
		c.pair[i], c.direction[i] = costPair(&k.comp[i]), costPair(&k.compDir[i])
	}
	for j := range 3 {
		for i := range c.ref {
			c.ref[i][j] = costPair(&k.ref[i][j])
		}
		for i := range c.fwd {
			c.fwd[i][j], c.uni[i][j] = costPair(&k.compFwdRef[i][j]), costPair(&k.compUniRef[i][j])
		}
		for i := range c.bwd {
			c.bwd[i][j] = costPair(&k.compBwdRef[i][j])
		}
		c.further[j], c.skipMode[j] = costPair(&k.drlBit[j]), costPair(&k.skipMode[j])
	}
	for i := range c.isNew {
		c.isNew[i], c.isNear[i] = costPair(&k.newmvMode[i]), costPair(&k.refmvMode[i])
		c.average[i] = costPair(&k.jntComp[i])
	}
	for i := range c.isGlobal {
		c.isGlobal[i] = costPair(&k.globalmvMode[i])
	}
	for i := range c.pairModes {
		symbolCosts(c.pairModes[i][:], k.compInterMode[i][:])
		symbolCosts(c.filter[i][:], k.filter[0][i][:])
	}
	for i := range c.motion {
		symbolCosts(c.motion[i][:], k.motionMode[i][:])
		c.overlap[i] = costPair(&k.obmc[i])
	}
	symbolCosts(c.joints[:], f.mvJoint[:])
	for i := range c.vector {
		c.setVectors(i, &f.mvComp[i])
	}
}

// setVectors prices one component of the differences between vectors.
func (c *prices) setVectors(i int, m *mvCDF) {
	var classes [11]float32
	symbolCosts(classes[:], m.classes[:])
	sign := costPair(&m.sign)
	low := costPair(&m.class0)
	var parts [3][4]float32
	symbolCosts(parts[0][:], m.class0Fp[0][:])
	symbolCosts(parts[1][:], m.class0Fp[1][:])
	symbolCosts(parts[2][:], m.classNFp[:])
	fineLow, fineHigh := costPair(&m.class0Hp), costPair(&m.classNHp)
	var each [10][2]float32
	for k := range each {
		each[k] = costPair(&m.classN[k])
	}
	coarse, fine := &c.vector[i][0], &c.vector[i][1]
	for up := range vectorCosts / 8 {
		cl := 0
		s := (sign[0] + sign[1]) / 2
		part, last := &parts[2], &fineHigh
		if up < 2 {
			s += classes[0] + low[up]
			part, last = &parts[up], &fineLow
		} else {
			cl = bits.Len(uint(up)) - 1
			s += classes[cl]
			for k := range cl {
				s += each[k][up>>k&1]
			}
		}
		for k := 1; k <= 8; k++ {
			v := 8*up + k
			if v < vectorCosts {
				coarse[v] = s + part[(k-1)>>1]
				fine[v] = coarse[v] + last[(k-1)&1]
			}
		}
	}
}

// setCoefs works out the prices of coefficients.
func (c *prices) setCoefs(k *coefCDF) {
	for t := range nTxSizes {
		for i := range c.empty[t] {
			c.empty[t][i] = costPair(&k.skip[t][i])
		}
		for ch := range 2 {
			for i := range c.endBit[t][ch] {
				c.endBit[t][ch][i] = costPair(&k.eobHiBit[t][ch][i])
			}
			for i := range c.endBase[t][ch] {
				symbolCosts(c.endBase[t][ch][i][:], k.eobBaseTok[t][ch][i][:])
			}
			for i := range c.base[t][ch] {
				symbolCosts(c.base[t][ch][i][:], k.baseTok[t][ch][i][:])
			}
			if t == 4 {
				continue
			}
			for i := range c.high[t][ch] {
				var v [4]float32
				symbolCosts(v[:], k.brTok[t][ch][i][:])
				o := &c.high[t][ch][i]
				sum := float32(0)
				for j := 0; j < 12; j += 3 {
					o[j], o[j+1], o[j+2] = sum+v[0], sum+v[1], sum+v[2]
					sum += v[3]
				}
				o[12] = sum
			}
		}
	}
	for ch := range 2 {
		for size := range c.ends {
			for one := range 2 {
				symbolCosts(c.ends[size][one][ch][:size+5], eobCDF(k, size, ch, one))
			}
		}
		for i := range c.dcSign[ch] {
			c.dcSign[ch][i] = costPair(&k.dcSign[ch][i])
		}
	}
}

// difference returns the cost of a vector after its prediction.
func (c *prices) difference(v, pred mv, fine bool) float32 {
	d := [2]int{int(v.y) - int(pred.y), int(v.x) - int(pred.x)}
	s := c.joints[2*b2i(d[0] != 0)+b2i(d[1] != 0)]
	f := b2i(fine)
	for i, x := range d {
		if x = abs(x); x > 0 {
			if x >= vectorCosts {
				s += 2 * float32(bits.Len32(uint32(x/vectorCosts)))
				x = vectorCosts - 1
			}
			s += c.vector[i][f][x]
		}
	}
	return s
}
