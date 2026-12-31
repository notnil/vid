package h264

// First contexts of coded_block_flag by block category.
var codedOffset = [14]int{85, 89, 93, 97, 101, 1012, 460, 464, 468, 1016, 472, 476, 480, 1020}

// Scans for coefficients that are stored transposed.
var scans4, scans8 = func() (four [2][16]uint8, eight [2][64]uint8) {
	turn := func(dst, src []uint8, n uint8) {
		for i, v := range src {
			dst[i] = v/n + v%n*n
		}
	}
	turn(four[0][:], zigzag4[:], 4)
	turn(four[1][:], field4[:], 4)
	turn(eight[0][:], zigzag8[:], 8)
	turn(eight[1][:], field8[:], 8)
	return four, eight
}()

// interleaved8 holds the scans of the four parts that CAVLC splits 8x8 blocks
// into.
var interleaved8 = func() (t [2][4][16]uint8) {
	for f := range t {
		for k := range 4 {
			for i := range 16 {
				t[f][k][i] = scans8[f][4*i+k]
			}
		}
	}
	return t
}()

var (
	scanDC    = [4]uint8{0, 1, 2, 3}
	scanDC422 = [8]uint8{0, 2, 1, 4, 6, 3, 5, 7}
)

// Types of B macroblocks from 1 to 21: shape, then lists of both partitions.
var typesB = [22][3]uint8{
	{}, {shape16x16, 1, 0}, {shape16x16, 2, 0}, {shape16x16, 3, 0},
	{shape16x8, 1, 1}, {shape8x16, 1, 1}, {shape16x8, 2, 2}, {shape8x16, 2, 2},
	{shape16x8, 1, 2}, {shape8x16, 1, 2}, {shape16x8, 2, 1}, {shape8x16, 2, 1},
	{shape16x8, 1, 3}, {shape8x16, 1, 3}, {shape16x8, 2, 3}, {shape8x16, 2, 3},
	{shape16x8, 3, 1}, {shape8x16, 3, 1}, {shape16x8, 3, 2}, {shape8x16, 3, 2},
	{shape16x8, 3, 3}, {shape8x16, 3, 3},
}

// Shapes of sub-macroblock partitions.
const (
	sub8x8 = iota
	sub8x4
	sub4x8
	sub4x4
)

// Types of B sub-macroblocks: shape and lists.
var subTypesB = [13][2]uint8{
	{sub4x4, 0}, {sub8x8, 1}, {sub8x8, 2}, {sub8x8, 3}, {sub8x4, 1}, {sub4x8, 1}, {sub8x4, 2},
	{sub4x8, 2}, {sub8x4, 3}, {sub4x8, 3}, {sub4x4, 1}, {sub4x4, 2}, {sub4x4, 3},
}

// decodeSlice decodes the macroblocks of a slice. It reports false if the data
// is broken. Addresses count macroblocks, or pairs of them in frames that mix
// field and frame macroblocks.
func (w *worker) decodeSlice(s *slice) bool {
	w.s = s
	w.qp = s.qp
	w.lastDQP = false
	w.mbaff = s.sps.mbaff && !s.field
	w.implicit = s.kind == sliceB && s.pps.bipred == 2
	mbs := w.mbw * w.mbh
	step := 1
	addr := s.first
	if s.field {
		mbs /= 2
	}
	if w.mbaff {
		mbs /= 2
		addr /= 2
		step = 2
	}
	var groups []uint8
	if g := s.pps.groups; g != nil {
		groups = g.macroblockMap(s.sps, s.groupUnit, s.field)
		if w.mbaff {
			// One entry for each pair.
			pairs := make([]uint8, mbs)
			for i := range pairs {
				pairs[i] = groups[i/w.mbw*2*w.mbw+i%w.mbw]
			}
			groups = pairs
		}
	}
	useCabac := s.pps.cabac
	if useCabac {
		w.r = bitReader{} // residual checks it for overruns
		start := (s.pos + 7) / 8
		w.cabac.init(s.data[min(start, len(s.data)):])
		table := 0
		if s.kind != sliceI {
			table = 1 + s.cabacInit
		}
		w.cabac.contexts(table, s.qp)
	} else {
		w.r = bitReader{data: s.data, pos: s.pos}
	}
	run := -1
	for {
		w.mbx = addr % w.mbw
		w.mby = addr / w.mbw * step
		if s.field {
			w.mby *= 2
			if s.bottom {
				w.mby++
			}
		}
		w.field = s.field
		w.nextSkip = -1
		for i := range step {
			w.mby += i
			w.xy = w.mby*w.mbw + w.mbx
			if w.owner[w.xy] != 0 {
				// Decoded before, and other pictures may use it already.
				w.intact = true
				return false
			}
			if w.mbaff && i == 0 {
				w.inferField()
			}
			end := false
			if useCabac {
				skip := false
				if s.kind != sliceI {
					if w.nextSkip >= 0 {
						skip = w.nextSkip != 0
					} else {
						w.findNeighbors()
						skip = w.readSkip()
					}
					if skip && w.mbaff && i == 0 {
						// Whether the pair is coded as fields comes later,
						// with the bottom macroblock, unless that is skipped
						// too.
						w.owner[w.xy] = uint16(s.number)
						w.mbs[w.xy] = mbInfo{kind: w.skipKind()}
						w.mby++
						w.xy += w.mbw
						w.owner[w.xy] = 0
						w.findNeighbors()
						w.nextSkip = 0
						if w.readSkip() {
							w.nextSkip = 1
						} else {
							w.field = w.readField()
						}
						w.mby--
						w.xy -= w.mbw
						w.owner[w.xy] = 0
					}
				}
				if skip {
					w.skip()
				} else {
					if w.mbaff && i == 0 {
						w.field = w.readField()
					}
					if !w.macroblock() {
						return false
					}
				}
				if i == step-1 { // the flag is not there inside of a pair
					end = w.cabac.end()
				}
				if w.cabac.over() {
					return false
				}
			} else {
				if run < 0 {
					run = 0
					if s.kind != sliceI {
						if run = int(w.r.ue()); run > mbs*step {
							return false
						}
					}
				}
				if run > 0 {
					run--
					if w.mbaff && i == 0 && run == 0 {
						w.field = w.r.flag()
					}
					w.skip()
					end = run == 0 && !w.r.more()
				} else {
					if w.mbaff && i == 0 {
						w.field = w.r.flag()
					}
					if !w.macroblock() {
						return false
					}
					run = -1
					end = !w.r.more()
				}
				if w.r.over() {
					return false
				}
			}
			if end {
				if i < step-1 {
					return false // the other half of the pair is missing
				}
				w.reach(addr + 1)
				return true
			}
		}
		last := addr
		addr++
		if groups != nil {
			for addr < mbs && groups[addr] != groups[last] {
				addr++
			}
		}
		w.reach(addr)
		if addr >= mbs {
			w.intact = true
			return false // there should have been an end
		}
	}
}

// inferField sets the field mode of a pair from its neighbors.
func (w *worker) inferField() {
	n := uint16(w.s.number)
	w.field = false
	if w.mbx > 0 && w.owner[w.xy-1] == n {
		w.field = w.mbs[w.xy-1].kind&mbField != 0
	} else if w.mby > 1 && w.owner[w.xy-2*w.mbw] == n {
		w.field = w.mbs[w.xy-2*w.mbw].kind&mbField != 0
	}
}

func (w *worker) readField() bool {
	n := uint16(w.s.number)
	xy := w.xy - w.mby&1*w.mbw
	ctx := 70
	if w.mbx > 0 && w.owner[xy-1] == n && w.mbs[xy-1].kind&mbField != 0 {
		ctx++
	}
	if w.mby > 1 && w.owner[xy-2*w.mbw] == n && w.mbs[xy-2*w.mbw].kind&mbField != 0 {
		ctx++
	}
	return w.cabac.bit(ctx) != 0
}

func (w *worker) readSkip() bool {
	ctx := 11
	if w.s.kind == sliceB {
		ctx = 24
	}
	if w.a >= 0 && w.mbs[w.a].kind&mbSkip == 0 {
		ctx++
	}
	if w.b >= 0 && w.mbs[w.b].kind&mbSkip == 0 {
		ctx++
	}
	return w.cabac.bit(ctx) != 0
}

func (w *worker) skipKind() uint16 {
	k := uint16(mbInter | mbSkip)
	if w.s.kind == sliceB {
		k |= mbDirect
	}
	if w.field {
		k |= mbField
	}
	return k
}

// begin takes possession of the current macroblock.
func (w *worker) begin() {
	w.findNeighbors()
	w.owner[w.xy] = uint16(w.s.number)
	k := uint8(0)
	if w.field {
		k = keptField
	}
	w.pic.kept[w.xy] = k
}

func (w *worker) skip() {
	w.begin()
	w.kind = w.skipKind()
	m := &w.mbs[w.xy]
	*m = mbInfo{kind: w.kind, qp: int8(w.qp)}
	w.setChromaQP(m)
	w.lastDQP = false
	w.cbp = 0
	w.loadMotion()
	if w.s.kind == sliceB {
		m.direct = 15
		w.shape = shape8x8
		w.sub = [4]uint8{}
		w.predictDirect(15)
	} else {
		w.shape = shape16x16
		w.subPred[0] = 1
		v := mv{}
		if a, b := at(-1, 0), at(0, -1); w.a >= 0 && w.b >= 0 &&
			!(w.refs[0][a] == 0 && w.mvs[0][a] == mv{}) && !(w.refs[0][b] == 0 && w.mvs[0][b] == mv{}) {
			v = w.predict(0, 0, 0, 4, 0)
		}
		w.fillRef(0, 0, 0, 4, 4, 0)
		w.fillMV(0, 0, 0, 4, 4, v)
	}
	w.storeMotion()
	w.rec.macroblock(w)
}

func (w *worker) setChromaQP(m *mbInfo) {
	for i := range 2 {
		q := chromaQP(w.qp, w.s.pps.chromaQP[i], w.s.sps.depth[1])
		m.qpc[i] = int8(q)
		w.qpc[i] = q + 6*(w.s.sps.depth[1]-8)
	}
}

// readIntraType reads the type of an intra macroblock with CABAC.
func (w *worker) readIntraType(ctx int, inI bool) int {
	c := &w.cabac
	k := 0
	if inI {
		inc := 0
		if w.a >= 0 && w.mbs[w.a].kind&(mbI4|mbI8) == 0 {
			inc++
		}
		if w.b >= 0 && w.mbs[w.b].kind&(mbI4|mbI8) == 0 {
			inc++
		}
		if c.bit(ctx+inc) == 0 {
			return 0
		}
		ctx += 2
		k = 1
	} else if c.bit(ctx) == 0 {
		return 0
	}
	if c.end() {
		return 25
	}
	t := 1 + 12*c.bit(ctx+1)
	if c.bit(ctx+2) != 0 {
		t += 4 + 4*c.bit(ctx+2+k)
	}
	t += 2 * c.bit(ctx+3+k)
	return t + c.bit(ctx+3+2*k)
}

// readType returns the type of the macroblock. Intra types start at 100.
func (w *worker) readType() int {
	if !w.s.pps.cabac {
		t := int(min(w.r.ue(), 1000))
		switch w.s.kind {
		case sliceP:
			if t < 5 {
				return min(t, 3) | t&4
			}
			t -= 5
		case sliceB:
			if t < 23 {
				return t
			}
			t -= 23
		}
		return 100 + t
	}
	c := &w.cabac
	switch w.s.kind {
	case sliceP:
		if c.bit(14) == 0 {
			if c.bit(15) == 0 {
				return 3 * c.bit(16)
			}
			return 2 - c.bit(17)
		}
		return 100 + w.readIntraType(17, false)
	case sliceB:
		ctx := 27
		if w.a >= 0 && w.mbs[w.a].kind&mbDirect == 0 {
			ctx++
		}
		if w.b >= 0 && w.mbs[w.b].kind&mbDirect == 0 {
			ctx++
		}
		if c.bit(ctx) == 0 {
			return 0
		}
		if c.bit(30) == 0 {
			return 1 + c.bit(32)
		}
		t := c.bit(31) << 3
		t |= c.bit(32) << 2
		t |= c.bit(32) << 1
		t |= c.bit(32)
		switch {
		case t < 8:
			return t + 3
		case t == 13:
			return 100 + w.readIntraType(32, false)
		case t == 14:
			return 11
		case t == 15:
			return 22
		}
		return t<<1 | c.bit(32) - 4
	}
	return 100 + w.readIntraType(3, true)
}

func (w *worker) macroblock() bool {
	w.begin()
	s := w.s
	m := &w.mbs[w.xy]
	*m = mbInfo{}
	w.kind = 0
	if w.field {
		w.kind = mbField
	}
	t := w.readType()
	eight := s.pps.transform8x8 // whether the 8x8 transform is possible
	w.cbp = 0
	w.modeC = 0
	if t >= 100 {
		t -= 100
		switch {
		case t == 0:
			w.kind |= mbI4
			if eight && w.readTransform() {
				w.kind ^= mbI4 | mbI8 | mbT8
			}
			w.loadModes()
			if !w.readModes() {
				return false
			}
		case t < 25:
			w.kind |= mbI16
			w.mode16 = (t - 1) & 3
			w.cbp = (t - 1) / 4 % 3 << 4
			if t > 12 {
				w.cbp |= 15
			}
		case t == 25:
			return w.pcm(m)
		default:
			return false
		}
		if s.sps.chroma == 1 || s.sps.chroma == 2 {
			if w.modeC = w.readChromaMode(); w.modeC > 3 {
				return false
			}
			m.chroma = uint8(w.modeC)
		}
		eight = false
		w.storeMotion()
	} else {
		w.kind |= mbInter
		w.loadMotion()
		if !w.readInter(t, m, &eight) {
			return false
		}
		w.storeMotion()
	}
	if w.kind&mbI16 == 0 {
		if w.cbp = w.readCBP(); w.cbp < 0 {
			return false
		}
		if eight && w.cbp&15 != 0 && w.readTransform() {
			w.kind |= mbT8
		}
	}
	m.kind = w.kind
	m.cbp = uint8(w.cbp)
	if w.cbp != 0 || w.kind&mbI16 != 0 {
		d := w.readDeltaQP()
		w.lastDQP = d != 0
		low := -6 * (s.sps.depth[0] - 8)
		if d < low/2-26 || d > 25-low/2 {
			return false
		}
		if w.qp += d; w.qp > 51 {
			w.qp -= 52 - low
		} else if w.qp < low {
			w.qp += 52 - low
		}
		w.setChromaQP(m)
		w.bypass = s.sps.bypass && w.qp == low
		w.loadCounts()
		if !w.residual(m) {
			return false
		}
		w.storeCounts(m)
	} else {
		w.lastDQP = false
		w.setChromaQP(m)
		w.bypass = s.sps.bypass && w.qp == -6*(s.sps.depth[0]-8)
	}
	m.qp = int8(w.qp)
	w.rec.macroblock(w)
	return true
}

func (w *worker) readTransform() bool {
	if !w.s.pps.cabac {
		return w.r.flag()
	}
	ctx := 399
	if w.a >= 0 && w.mbs[w.a].kind&mbT8 != 0 {
		ctx++
	}
	if w.b >= 0 && w.mbs[w.b].kind&mbT8 != 0 {
		ctx++
	}
	return w.cabac.bit(ctx) != 0
}

// readModes reads the modes of 4x4 or 8x8 intra prediction.
func (w *worker) readModes() bool {
	n := 1
	if w.kind&mbI8 != 0 {
		n = 2
	}
	for i := 0; i < 16; i += n * n {
		z := int(zorder[i])
		k := at(z&3, z>>2)
		a, b := w.modes[k-1], w.modes[k-8]
		mode := min(a, b)
		if mode < 0 {
			mode = 2
		}
		if w.s.pps.cabac {
			c := &w.cabac
			if c.bit(68) == 0 {
				rem := int8(c.bit(69))
				rem |= int8(c.bit(69)) << 1
				rem |= int8(c.bit(69)) << 2
				if rem >= mode {
					rem++
				}
				mode = rem
			}
		} else if !w.r.flag() {
			rem := int8(w.r.bits(3))
			if rem >= mode {
				rem++
			}
			mode = rem
		}
		w.modes[k] = mode
		if n == 2 {
			w.modes[k+1], w.modes[k+8], w.modes[k+9] = mode, mode, mode
		}
	}
	m := &w.mbs[w.xy]
	for i := range 4 {
		m.modes[i] = w.modes[at(i, 3)]
		m.modes[4+i] = w.modes[at(3, i)]
	}
	return true
}

func (w *worker) readChromaMode() int {
	if !w.s.pps.cabac {
		return int(min(w.r.ue(), 4))
	}
	ctx := 64
	if w.a >= 0 && w.mbs[w.a].chroma != 0 {
		ctx++
	}
	if w.b >= 0 && w.mbs[w.b].chroma != 0 {
		ctx++
	}
	c := &w.cabac
	switch {
	case c.bit(ctx) == 0:
		return 0
	case c.bit(67) == 0:
		return 1
	case c.bit(67) == 0:
		return 2
	}
	return 3
}

func (w *worker) readCBP() int {
	if !w.s.pps.cabac {
		v := w.r.ue()
		intra := w.kind&mbIntra != 0
		if c := w.s.sps.chroma; c == 0 || c == 3 {
			if v > 15 {
				return -1
			}
			if intra {
				return int(cbpIntraMono[v])
			}
			return int(cbpInterMono[v])
		}
		if v > 47 {
			return -1
		}
		if intra {
			return int(cbpIntra[v])
		}
		return int(cbpInter[v])
	}
	c := &w.cabac
	// A bit for each 8x8 block around, set where nothing is coded.
	var left [2]int
	above, aboveC, leftC := 0, 0, 0
	for i := range 2 {
		if l := w.left[2*i]; l.mb >= 0 {
			left[i] = int(^w.mbs[l.mb].cbp>>(uint(l.row)>>1<<1+1)) & 1
			if i == 0 {
				leftC = int(w.mbs[l.mb].cbp >> 4)
			}
		}
	}
	if w.b >= 0 {
		above = int(^w.mbs[w.b].cbp) >> 2 & 3
		aboveC = int(w.mbs[w.b].cbp >> 4)
	}
	b0 := c.bit(73 + left[0] + 2*(above&1))
	b1 := c.bit(73 + 1 - b0 + 2*(above>>1))
	b2 := c.bit(73 + left[1] + 2*(1-b0))
	b3 := c.bit(73 + 1 - b2 + 2*(1-b1))
	cbp := b0 | b1<<1 | b2<<2 | b3<<3
	if f := w.s.sps.chroma; f == 0 || f == 3 {
		return cbp
	}
	ctx := 77
	if leftC != 0 {
		ctx++
	}
	if aboveC != 0 {
		ctx += 2
	}
	if c.bit(ctx) == 0 {
		return cbp
	}
	return cbp | (1+c.bit(81+leftC>>1+aboveC>>1<<1))<<4
}

func (w *worker) readDeltaQP() int {
	if !w.s.pps.cabac {
		return int(w.r.se())
	}
	ctx, v := 60, 0
	if w.lastDQP {
		ctx++
	}
	for w.cabac.bit(ctx) != 0 {
		ctx = 62 + (ctx-60)>>1
		if v++; v > 200 {
			return 1000
		}
	}
	if v&1 != 0 {
		return (v + 1) >> 1
	}
	return -(v >> 1)
}

func (w *worker) readRef(l, x, y, count int) int {
	if count == 1 {
		return 0
	}
	if !w.s.pps.cabac {
		if count == 2 {
			return int(w.r.bits(1)) ^ 1
		}
		return int(min(w.r.ue(), 100))
	}
	i := at(x, y)
	ctx := 0
	if w.refs[l][i-1] > 0 && !w.direct[i-1] {
		ctx++
	}
	if w.refs[l][i-8] > 0 && !w.direct[i-8] {
		ctx += 2
	}
	r := 0
	for w.cabac.bit(54+ctx) != 0 {
		ctx = ctx>>2 + 4
		if r++; r >= 32 {
			break
		}
	}
	return r
}

func (w *worker) readMVD(ctx, sum int) int {
	c := &w.cabac
	inc := 0
	if sum > 2 {
		inc++
	}
	if sum > 32 {
		inc++
	}
	if c.bit(ctx+inc) == 0 {
		return 0
	}
	v := 1
	k := 3
	for v < 9 && c.bit(ctx+k) != 0 {
		if k < 6 {
			k++
		}
		v++
	}
	if v == 9 {
		k = 3
		for k < 20 && c.bypass() != 0 {
			v += 1 << k
			k++
		}
		for k > 0 {
			k--
			v += c.bypass() << k
		}
	}
	if c.bypass() != 0 {
		return -v
	}
	return v
}

// readMV reads the vector of a partition of bw x bh blocks at x, y.
func (w *worker) readMV(l, x, y, bw, bh int, pred mv) {
	var dx, dy int
	if w.s.pps.cabac {
		ds := &w.mvds[l]
		i := at(x, y)
		a, b := ds[i-1], ds[i-8]
		dx = w.readMVD(40, int(a[0])+int(b[0]))
		dy = w.readMVD(47, int(a[1])+int(b[1]))
		v := [2]uint8{uint8(min(abs32(dx), 255)), uint8(min(abs32(dy), 255))}
		for j := range bh {
			for i := range bw {
				ds[at(x+i, y+j)] = v
			}
		}
	} else {
		dx, dy = int(w.r.se()), int(w.r.se())
	}
	w.fillMV(l, x, y, bw, bh, mv{pred.x + int16(dx), pred.y + int16(dy)})
}

func abs32(v int) int { return max(v, -v) }

// readInter reads the prediction of an inter macroblock of type t.
func (w *worker) readInter(t int, m *mbInfo, eight *bool) bool {
	s := w.s
	lists := s.kindLists()
	useCabac := s.pps.cabac
	count := s.refs
	if w.mbaff && w.field {
		count[0] *= 2
		count[1] *= 2
	}
	if useCabac {
		for l := range lists {
			for y := range 4 {
				*(*[4][2]uint8)(w.mvds[l][at(0, y):]) = [4][2]uint8{}
			}
		}
		for y := range 4 {
			*(*[4]bool)(w.direct[at(0, y):]) = [4]bool{}
		}
	}
	directType := false
	ref0 := false
	if s.kind == sliceP {
		w.subPred = [4]uint8{1, 1, 1, 1}
		w.shape = t & 3
		ref0 = t&4 != 0
	} else if t == 0 {
		directType = true
	} else if t == 22 {
		w.shape = shape8x8
	} else {
		w.shape = int(typesB[t][0])
		w.subPred[0], w.subPred[1] = typesB[t][1], typesB[t][2]
	}
	switch {
	case directType:
		w.kind |= mbDirect
		m.direct = 15
		w.shape = shape8x8
		w.sub = [4]uint8{}
		w.predictDirect(15)
		*eight = *eight && s.sps.inference
	case w.shape == shape8x8:
		direct := 0
		for i := range 4 {
			w.subDir[i] = false
			if s.kind == sliceP {
				t := 0
				if !useCabac {
					t = int(min(w.r.ue(), 9))
				} else if w.cabac.bit(21) == 0 {
					t = 1
					if w.cabac.bit(22) != 0 {
						t = 3 - w.cabac.bit(23)
					}
				}
				if t > 3 {
					return false
				}
				w.sub[i] = uint8(t)
			} else {
				t := w.readSubB()
				if t > 12 {
					return false
				}
				w.sub[i], w.subPred[i] = subTypesB[t][0], subTypesB[t][1]
				if t == 0 {
					direct |= 1 << i
				}
			}
			if direct>>i&1 != 0 {
				*eight = *eight && s.sps.inference
			} else if w.sub[i] != sub8x8 {
				*eight = false
			}
		}
		if direct != 0 {
			m.direct = uint8(direct)
			w.predictDirect(direct)
		}
		for l := range lists {
			for i := range 4 {
				x, y := i&1*2, i&2
				if direct>>i&1 != 0 {
					if useCabac {
						w.direct[at(x, y)], w.direct[at(x+1, y)] = true, true
						w.direct[at(x, y+1)], w.direct[at(x+1, y+1)] = true, true
					}
					continue
				}
				r := -1
				if w.subPred[i]>>l&1 != 0 {
					r = 0
					if !ref0 {
						if r = w.readRef(l, x, y, count[l]); r >= count[l] {
							return false
						}
					}
				}
				w.fillRef(l, x, y, 2, 2, int8(r))
			}
		}
		for l := range lists {
			for i := range 4 {
				x, y := i&1*2, i&2
				if direct>>i&1 != 0 {
					continue
				}
				if w.subPred[i]>>l&1 == 0 {
					w.fillMV(l, x, y, 2, 2, mv{})
					continue
				}
				r := w.refs[l][at(x, y)]
				switch w.sub[i] {
				case sub8x8:
					w.readMV(l, x, y, 2, 2, w.predict(l, x, y, 2, r))
				case sub8x4:
					w.readMV(l, x, y, 2, 1, w.predict(l, x, y, 2, r))
					w.readMV(l, x, y+1, 2, 1, w.predict(l, x, y+1, 2, r))
				case sub4x8:
					w.readMV(l, x, y, 1, 2, w.predict(l, x, y, 1, r))
					w.readMV(l, x+1, y, 1, 2, w.predict(l, x+1, y, 1, r))
				default:
					for k := range 4 {
						w.readMV(l, x+k&1, y+k>>1, 1, 1, w.predict(l, x+k&1, y+k>>1, 1, r))
					}
				}
			}
		}
	default:
		parts, bw, bh := 2, 4, 4
		switch w.shape {
		case shape16x16:
			parts = 1
		case shape16x8:
			bh = 2
		case shape8x16:
			bw = 2
		}
		for l := range lists {
			for i := range parts {
				x, y := i*(4-bw), i*(4-bh)
				r := -1
				if w.subPred[i]>>l&1 != 0 {
					if r = w.readRef(l, x, y, count[l]); r >= count[l] {
						return false
					}
				}
				w.fillRef(l, x, y, bw, bh, int8(r))
			}
		}
		for l := range lists {
			for i := range parts {
				x, y := i*(4-bw), i*(4-bh)
				if w.subPred[i]>>l&1 == 0 {
					w.fillMV(l, x, y, bw, bh, mv{})
					continue
				}
				r := w.refs[l][at(x, y)]
				var pred mv
				if parts == 1 {
					pred = w.predict(l, 0, 0, 4, r)
				} else {
					pred = w.predictPart(l, i, r)
				}
				w.readMV(l, x, y, bw, bh, pred)
			}
		}
	}
	if useCabac {
		for l := range lists {
			d := &w.mvds[l]
			*(*[4][2]uint8)(m.mvd[l][:]) = *(*[4][2]uint8)(d[at(0, 3):])
			for y := range 4 {
				m.mvd[l][4+y] = d[at(3, y)]
			}
		}
	}
	return true
}

func (w *worker) readSubB() int {
	if !w.s.pps.cabac {
		return int(min(w.r.ue(), 20))
	}
	c := &w.cabac
	if c.bit(36) == 0 {
		return 0
	}
	if c.bit(37) == 0 {
		return 1 + c.bit(39)
	}
	t := 3
	if c.bit(38) != 0 {
		if c.bit(39) != 0 {
			return 11 + c.bit(39)
		}
		t += 4
	}
	t += 2 * c.bit(39)
	return t + c.bit(39)
}

// pcm reads a macroblock of plain samples.
func (w *worker) pcm(m *mbInfo) bool {
	w.kind |= mbPCM
	sp := w.s.sps
	r := &w.r
	if w.s.pps.cabac {
		r = &bitReader{data: w.cabac.data, pos: 8 * w.cabac.raw()}
	} else {
		r.pos = (r.pos + 7) &^ 7
	}
	cw, ch := chromaSize(sp)
	w.dirty = true
	for i := range 256 {
		w.coefs[i] = int32(r.bits(sp.depth[0]))
	}
	for p := 1; p < 3; p++ {
		for i := range cw * ch {
			w.coefs[256*p+i] = int32(r.bits(sp.depth[1]))
		}
	}
	if r.over() {
		return false
	}
	if w.s.pps.cabac {
		w.cabac.init(r.data[r.pos/8:])
	}
	*m = mbInfo{kind: w.kind, nz: 0xFFFF, cbp: 0x2F, dc: 7}
	for p := range m.counts {
		m.counts[p] = [8]uint8{16, 16, 16, 16, 16, 16, 16, 16}
	}
	qp := w.qp
	w.qp = 0
	w.setChromaQP(m)
	w.qp = qp
	w.lastDQP = false
	w.storeMotion()
	w.rec.macroblock(w)
	return true
}

// coded reads coded_block_flag with context increment inc.
func (w *worker) codedFlag(cat, inc int) bool { return w.cabac.bit(codedOffset[cat]+inc) != 0 }

// dcFlag reads the flag of the DC coefficients of plane p.
func (w *worker) dcFlag(cat, p int) bool {
	inc := 0
	missing := w.kind&mbIntra != 0
	if w.a < 0 && missing || w.a >= 0 && w.mbs[w.a].dc>>p&1 != 0 {
		inc++
	}
	if w.b < 0 && missing || w.b >= 0 && w.mbs[w.b].dc>>p&1 != 0 {
		inc += 2
	}
	return w.codedFlag(cat, inc)
}

// block reads a 4x4 block at cache position i of plane p.
func (w *worker) block(r *bitReader, p, i, cat int, out []int32, scan []uint8, quant []int32) bool {
	c := &w.counts[p]
	a, b := c[i-1], c[i-8]
	if w.s.pps.cabac {
		inc := 0
		if a != 0 {
			inc++
		}
		if b != 0 {
			inc += 2
		}
		if w.codedFlag(cat, inc) {
			c[i] = uint8(w.cabac.residual(out, scan, quant, 4, w.fieldScan(), cat))
		}
		return true
	}
	n := r.residual(out, scan, quant, 4, average(a, b))
	c[i] = uint8(max(n, 0))
	return n >= 0
}

// average is nC for blocks with a and b coefficients to the left and above.
func average(a, b uint8) int {
	n := int(a) + int(b)
	if n < 64 {
		return (n + 1) >> 1
	}
	return n & 63 // one or both do not exist
}

func (w *worker) fieldScan() int {
	if w.field {
		return 1
	}
	return 0
}

// residual reads the coefficients of the macroblock.
func (w *worker) residual(m *mbInfo) bool {
	s := w.s
	r := &w.r
	if s.partitioned {
		r = &s.parts[0]
		if w.kind&mbInter != 0 {
			r = &s.parts[1]
		}
		if r.data == nil {
			w.damage = true
			return true
		}
	}
	w.dirty = true
	if !w.luma(r, m, 0) {
		return false
	}
	useCabac := s.pps.cabac
	switch s.sps.chroma {
	case 3:
		return w.luma(r, m, 1) && w.luma(r, m, 2) && !r.over()
	case 1, 2:
	default:
		return !r.over()
	}
	if w.cbp>>4 == 0 {
		return !r.over()
	}
	scan, context, blocks := scanDC[:], tokenDC, 4
	if s.sps.chroma == 2 {
		scan, context, blocks = scanDC422[:], tokenDC422, 8
	}
	list := 0
	if w.kind&mbInter != 0 {
		list = 3
	}
	for p := 1; p < 3; p++ {
		var dc [8]int32
		n := 0
		if !useCabac {
			if n = r.residual(dc[:], scan, nil, 0, context); n < 0 {
				return false
			}
		} else if w.dcFlag(3, p) {
			n = w.cabac.residual(dc[:], scan, nil, 0, w.fieldScan(), 3)
			m.dc |= 1 << p
		}
		if n == 0 {
			continue
		}
		out := w.coefs[256*p:]
		if w.bypass {
			for i := range blocks {
				out[16*i] = dc[i]
			}
			continue
		}
		if blocks == 4 {
			q := s.pps.quant4[list+p][w.qpc[p-1]][0]
			a, b, c, d := dc[0]+dc[1], dc[0]-dc[1], dc[2]+dc[3], dc[2]-dc[3]
			out[0], out[16], out[32], out[48] = (a+c)*q>>5, (b+d)*q>>5, (a-c)*q>>5, (b-d)*q>>5
			continue
		}
		q := s.pps.quant4[list+p][w.qpc[p-1]+3][0]
		for x := range 2 {
			var t [4]int32
			for y := range 4 {
				t[y] = dc[2*y] + dc[2*y+1]*(1-2*int32(x))
			}
			a, b, c, d := t[0]+t[1], t[0]-t[1], t[2]+t[3], t[2]-t[3]
			for y, v := range [4]int32{a + c, a - c, b - d, b + d} {
				out[16*(2*y+x)] = (v*q + 32) >> 6
			}
		}
	}
	if w.cbp>>4 == 2 {
		scan := scans4[w.fieldScan()][1:]
		for p := 1; p < 3; p++ {
			quant := s.pps.quant4[list+p][w.qpc[p-1]][:]
			if w.bypass {
				quant = nil
			}
			for i := range blocks {
				k := at(i&1, i>>1)
				if !w.block(r, p, k, 4, w.coefs[256*p+16*i:][:16], scan, quant) {
					return false
				}
				if w.counts[p][k] != 0 {
					w.coded[p] |= 1 << i
				}
			}
		}
	}
	return !r.over()
}

// luma reads the coefficients of plane p, which is coded like luma.
func (w *worker) luma(r *bitReader, m *mbInfo, p int) bool {
	s := w.s
	field := w.fieldScan()
	useCabac := s.pps.cabac
	// Block categories of the planes: 0, 1, 2, 5, then 6 to 9 and 10 to 13.
	catDC, cat8 := 0, 5
	if p > 0 {
		catDC, cat8 = 2+4*p, 5+4*p
	}
	qp := w.qp + 6*(s.sps.depth[0]-8)
	if p > 0 {
		qp = w.qpc[p-1]
	}
	list := p
	if w.kind&mbInter != 0 {
		list += 3
	}
	quant := s.pps.quant4[list][qp][:]
	if w.bypass {
		quant = nil
	}
	coefs := w.coefs[256*p:][:256]
	c := &w.counts[p]
	if w.kind&mbI16 != 0 {
		var dc [16]int32
		n := 0
		if !useCabac {
			if n = r.residual(dc[:], scans4[field][:], nil, 0, average(c[at(-1, 0)], c[at(0, -1)])); n < 0 {
				return false
			}
		} else if w.dcFlag(catDC, p) {
			n = w.cabac.residual(dc[:], scans4[field][:], nil, 0, field, catDC)
			m.dc |= 1 << p
		}
		if n > 0 {
			q := int32(0)
			if quant != nil {
				q = quant[0]
				hadamard(&dc)
			}
			for i, v := range dc {
				// Transposed as well.
				z := int(zorder[i>>2|i&3<<2])
				if quant != nil {
					v = (v*q + 32) >> 6
				}
				coefs[16*z] = v
			}
		}
		if w.cbp&15 == 0 {
			return true
		}
		for i := range 16 {
			z := int(zorder[i])
			k := at(z&3, z>>2)
			if !w.block(r, p, k, catDC+1, coefs[16*i:][:16], scans4[field][1:], quant) {
				return false
			}
			if c[k] != 0 {
				w.coded[p] |= 1 << i
				if p == 0 {
					m.nz |= 1 << z
				}
			}
		}
		return true
	}
	for b := range 4 {
		if w.cbp>>b&1 == 0 {
			continue
		}
		x, y := b&1*2, b&2
		if w.kind&mbT8 == 0 {
			for j := range 4 {
				k := at(x+j&1, y+j>>1)
				if !w.block(r, p, k, catDC+2, coefs[64*b+16*j:][:16], scans4[field][:], quant) {
					return false
				}
				if c[k] != 0 {
					w.coded[p] |= 1 << (4*b + j)
					if p == 0 {
						m.nz |= 1 << (4*(y+j>>1) + x + j&1)
					}
				}
			}
			continue
		}
		list8 := 2 * p
		if w.kind&mbInter != 0 {
			list8++
		}
		quant8 := s.pps.quant8[list8][qp][:]
		if w.bypass {
			quant8 = nil
		}
		k := at(x, y)
		n := 0
		if useCabac {
			coded := true
			if s.sps.chroma == 3 {
				// Neighbors with the smaller transform do not count.
				counts := func(mb int) bool { return mb < 0 || w.mbs[mb].kind&(mbT8|mbPCM) != 0 }
				inc := 0
				if c[k-1] != 0 && (x > 0 || counts(int(w.left[y].mb))) {
					inc++
				}
				if c[k-8] != 0 && (y > 0 || counts(w.b)) {
					inc += 2
				}
				coded = w.codedFlag(cat8, inc)
			}
			if coded {
				n = w.cabac.residual(coefs[64*b:][:64], scans8[field][:], quant8, 6, field, cat8)
			}
			v := uint8(n)
			c[k], c[k+1], c[k+8], c[k+9] = v, v, v, v
		} else {
			for j := range 4 {
				k := at(x+j&1, y+j>>1)
				v := r.residual(coefs[64*b:][:64], interleaved8[field][j][:], quant8, 6, average(c[k-1], c[k-8]))
				if v < 0 {
					return false
				}
				c[k] = uint8(v)
				n += v
			}
		}
		if n > 0 {
			w.coded[p] |= 1 << (4 * b)
			if p == 0 {
				m.nz |= 0x33 << (4*y + x)
			}
		}
	}
	return true
}

// hadamard is the transform of the DC coefficients of luma.
func hadamard(c *[16]int32) {
	for range 2 {
		var t [16]int32
		for i := range 4 {
			a, b, d, e := c[4*i], c[4*i+1], c[4*i+2], c[4*i+3]
			t[i] = a + b + d + e
			t[4+i] = a + b - d - e
			t[8+i] = a - b - d + e
			t[12+i] = a - b + d - e
		}
		*c = t
	}
}
