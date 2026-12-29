package av1

type modeCDF struct {
	uvMode            [2][nIntraPredModes][nUvIntraPredModes + 2]uint16
	partition         [nBlLevels][4][nPartitions + 6]uint16
	cflAlpha          [6][16]uint16
	txtpInter1        [2][16]uint16
	txtpInter2        [12 + 4]uint16
	txtpIntra1        [2][nIntraPredModes][7 + 1]uint16
	txtpIntra2        [3][nIntraPredModes][5 + 3]uint16
	cflSign           [8]uint16
	angleDelta        [8][8]uint16
	filterIntra       [5 + 3]uint16
	segID             [3][maxSegments]uint16
	palSz             [2][7][7 + 1]uint16
	colorMap          [2][7][5][8]uint16
	txsz              [nTxSizes - 1][3][4]uint16
	deltaQ            [4]uint16
	deltaLf           [5][4]uint16
	restoreSwitchable [3 + 1]uint16
	restoreWiener     [2]uint16
	restoreSgrproj    [2]uint16
	txtpInter3        [4][2]uint16
	useFilterIntra    [nBsSizes][2]uint16
	txpart            [7][3][2]uint16
	skip              [3][2]uint16
	palY              [7][3][2]uint16
	palUv             [2][2]uint16
}

// interCDF has the distributions that only frames with references use.
type interCDF struct {
	yMode           [4][nIntraPredModes + 3]uint16
	wedgeIdx        [9][16]uint16
	compInterMode   [8][8]uint16
	filter          [2][8][3 + 1]uint16
	interintraMode  [4][4]uint16
	motionMode      [nBsSizes][3 + 1]uint16
	skipMode        [3][2]uint16
	newmvMode       [6][2]uint16
	globalmvMode    [2][2]uint16
	refmvMode       [6][2]uint16
	drlBit          [3][2]uint16
	intra           [4][2]uint16
	comp            [5][2]uint16
	compDir         [5][2]uint16
	jntComp         [6][2]uint16
	maskComp        [6][2]uint16
	wedgeComp       [9][2]uint16
	ref             [6][3][2]uint16
	compFwdRef      [3][3][2]uint16
	compBwdRef      [2][3][2]uint16
	compUniRef      [3][3][2]uint16
	segPred         [3][2]uint16
	interintra      [7][2]uint16
	interintraWedge [7][2]uint16
	obmc            [nBsSizes][2]uint16
}

type coefCDF struct {
	eobBin16   [2][2][5 + 3]uint16
	eobBin32   [2][2][6 + 2]uint16
	eobBin64   [2][2][7 + 1]uint16
	eobBin128  [2][2][8 + 0]uint16
	eobBin256  [2][2][9 + 7]uint16
	eobBin512  [2][10 + 6]uint16
	eobBin1024 [2][11 + 5]uint16
	eobBaseTok [nTxSizes][2][4][4]uint16
	baseTok    [nTxSizes][2][41][4]uint16
	brTok      [4][2][21][4]uint16
	eobHiBit   [nTxSizes][2][9][2]uint16
	skip       [nTxSizes][13][2]uint16
	dcSign     [2][3][2]uint16
}

type mvCDF struct {
	classes  [11 + 5]uint16
	sign     [2]uint16
	class0   [2]uint16
	class0Fp [2][4]uint16
	class0Hp [2]uint16
	classN   [10][2]uint16
	classNFp [4]uint16
	classNHp [2]uint16
}

type mvDefaults struct {
	comp  mvCDF
	joint [4]uint16
}

type defaultModeCDF struct {
	m       modeCDF
	intrabc [2]uint16
	mi      interCDF
	mv      mvDefaults
	kfym    [5][5][nIntraPredModes + 3]uint16
}

// cdfs holds the adaptive distributions of one tile. Each is stored as 32768
// minus the cumulative probability, followed by the adaptation counter.
type cdfs struct {
	coef    coefCDF
	m       modeCDF
	intrabc [2]uint16
	mi      interCDF
	mvJoint [4]uint16
	mvComp  [2]mvCDF
	kfym    [5][5][nIntraPredModes + 3]uint16
}

func (c *cdfs) init(qidx int) {
	q := 0
	for _, lim := range [3]int{20, 60, 120} {
		if qidx > lim {
			q++
		}
	}
	c.coef = defaultCoefCdf[q]
	c.m = defaultModes.m
	c.intrabc = defaultModes.intrabc
	c.mi = defaultModes.mi
	c.mvJoint = defaultModes.mv.joint
	c.mvComp = [2]mvCDF{defaultModes.mv.comp, defaultModes.mv.comp}
	c.kfym = defaultModes.kfym
}

// restart sets the counters to zero, except for those that only intra frames
// use, as such frames begin with the defaults.
func (c *cdfs) restart() {
	for i := range 2 {
		for j := range 2 {
			c.coef.eobBin16[i][j][4] = 0
			c.coef.eobBin32[i][j][5] = 0
			c.coef.eobBin64[i][j][6] = 0
			c.coef.eobBin128[i][j][7] = 0
			c.coef.eobBin256[i][j][8] = 0
		}
		c.coef.eobBin512[i][9] = 0
		c.coef.eobBin1024[i][10] = 0
	}
	for i := range nTxSizes {
		for j := range 2 {
			for k := range 4 {
				c.coef.eobBaseTok[i][j][k][2] = 0
			}
			for k := range 41 {
				c.coef.baseTok[i][j][k][3] = 0
			}
			for k := range 9 {
				c.coef.eobHiBit[i][j][k][1] = 0
			}
		}
		for k := range 13 {
			c.coef.skip[i][k][1] = 0
		}
	}
	for i := range 4 {
		for j := range 2 {
			for k := range 21 {
				c.coef.brTok[i][j][k][3] = 0
			}
		}
	}
	for i := range 2 {
		for j := range 3 {
			c.coef.dcSign[i][j][1] = 0
		}
	}

	m := &c.m
	for k := range 2 {
		for j := range nIntraPredModes {
			n := nUvIntraPredModes - 1
			if k == 0 {
				n--
			}
			m.uvMode[k][j][n] = 0
		}
	}
	for j := range 4 {
		m.partition[bl128x128][j][nPartitions-3] = 0
	}
	for k := bl64x64; k < bl8x8; k++ {
		for j := range 4 {
			m.partition[k][j][nPartitions-1] = 0
		}
	}
	for j := range 4 {
		m.partition[bl8x8][j][nSub8x8Partitions-1] = 0
	}
	for i := range m.cflAlpha {
		m.cflAlpha[i][15] = 0
	}
	for i := range m.txtpInter1 {
		m.txtpInter1[i][15] = 0
	}
	m.txtpInter2[11] = 0
	for k := range 2 {
		for i := range m.txtpIntra1[k] {
			m.txtpIntra1[k][i][6] = 0
		}
	}
	for k := range 3 {
		for i := range m.txtpIntra2[k] {
			m.txtpIntra2[k][i][4] = 0
		}
	}
	m.cflSign[7] = 0
	for i := range m.angleDelta {
		m.angleDelta[i][6] = 0
	}
	m.filterIntra[4] = 0
	for i := range m.segID {
		m.segID[i][7] = 0
	}
	for k := range 2 {
		for i := range m.palSz[k] {
			m.palSz[k][i][6] = 0
		}
	}
	for k := range 2 {
		for j := range 7 {
			for i := range m.colorMap[k][j] {
				m.colorMap[k][j][i][j+1] = 0
			}
		}
	}
	for k := range nTxSizes - 1 {
		for i := range m.txsz[k] {
			m.txsz[k][i][min(k+1, 2)] = 0
		}
	}
	m.deltaQ[3] = 0
	for i := range m.deltaLf {
		m.deltaLf[i][3] = 0
	}
	m.restoreSwitchable[2] = 0
	m.restoreWiener[1] = 0
	m.restoreSgrproj[1] = 0
	for i := range m.txtpInter3 {
		m.txtpInter3[i][1] = 0
	}
	for i := range m.useFilterIntra {
		m.useFilterIntra[i][1] = 0
	}
	for k := range 7 {
		for i := range m.txpart[k] {
			m.txpart[k][i][1] = 0
		}
	}
	for i := range m.skip {
		m.skip[i][1] = 0
	}
	for k := range 7 {
		for i := range m.palY[k] {
			m.palY[k][i][1] = 0
		}
	}
	for i := range m.palUv {
		m.palUv[i][1] = 0
	}
	mi := &c.mi
	for i := range mi.yMode {
		mi.yMode[i][nIntraPredModes-1] = 0
	}
	for i := range mi.wedgeIdx {
		mi.wedgeIdx[i][15] = 0
	}
	for i := range mi.compInterMode {
		mi.compInterMode[i][8-1] = 0
	}
	for k := range 2 {
		for i := range mi.filter[k] {
			mi.filter[k][i][3-1] = 0
		}
	}
	for i := range mi.interintraMode {
		mi.interintraMode[i][3] = 0
	}
	for i := range mi.motionMode {
		mi.motionMode[i][2] = 0
	}
	for i := range mi.skipMode {
		mi.skipMode[i][1] = 0
	}
	for i := range mi.newmvMode {
		mi.newmvMode[i][1] = 0
	}
	for i := range mi.globalmvMode {
		mi.globalmvMode[i][1] = 0
	}
	for i := range mi.refmvMode {
		mi.refmvMode[i][1] = 0
	}
	for i := range mi.drlBit {
		mi.drlBit[i][1] = 0
	}
	for i := range mi.intra {
		mi.intra[i][1] = 0
	}
	for i := range mi.comp {
		mi.comp[i][1] = 0
	}
	for i := range mi.compDir {
		mi.compDir[i][1] = 0
	}
	for i := range mi.jntComp {
		mi.jntComp[i][1] = 0
	}
	for i := range mi.maskComp {
		mi.maskComp[i][1] = 0
	}
	for i := range mi.wedgeComp {
		mi.wedgeComp[i][1] = 0
	}
	for k := range 6 {
		for i := range mi.ref[k] {
			mi.ref[k][i][1] = 0
		}
	}
	for k := range 3 {
		for i := range mi.compFwdRef[k] {
			mi.compFwdRef[k][i][1] = 0
		}
	}
	for k := range 2 {
		for i := range mi.compBwdRef[k] {
			mi.compBwdRef[k][i][1] = 0
		}
	}
	for k := range 3 {
		for i := range mi.compUniRef[k] {
			mi.compUniRef[k][i][1] = 0
		}
	}
	for i := range mi.segPred {
		mi.segPred[i][1] = 0
	}
	for i := range 4 {
		mi.interintra[i][1] = 0
	}
	for i := range mi.interintraWedge {
		mi.interintraWedge[i][1] = 0
	}
	for i := range mi.obmc {
		mi.obmc[i][1] = 0
	}

	for k := range 2 {
		mv := &c.mvComp[k]
		mv.classes[10] = 0
		mv.sign[1] = 0
		mv.class0[1] = 0
		for i := range mv.class0Fp {
			mv.class0Fp[i][3] = 0
		}
		mv.class0Hp[1] = 0
		for i := range mv.classN {
			mv.classN[i][1] = 0
		}
		mv.classNFp[3] = 0
		mv.classNHp[1] = 0
	}
	c.mvJoint[3] = 0
}
