package h265

// Kinds of slices, as numbered in the stream.
const (
	sliceB = iota
	sliceP
	sliceI
)

// Types of NAL units.
const (
	nalRADL    = 6
	nalRASLN   = 8
	nalRASL    = 9
	nalBLA     = 16
	nalBLARADL = 17
	nalBLANLP  = 18
	nalIDR     = 19
	nalIDRNLP  = 20
	nalCRA     = 21
	nalVPS     = 32
	nalSPS     = 33
	nalPPS     = 34
	nalAUD     = 35
	nalEndSeq  = 36
	nalEndBits = 37
	nalSEI     = 39
	nalSuffix  = 40
)

// weight scales and shifts the prediction from a reference.
type weight struct {
	w, o [3]int32
}

// header holds what decoding needs of a slice header. The segments of a slice
// share it.
type header struct {
	*sps
	pps    *pps
	start  int // address of the slice in tile order
	kind   int
	nal    int
	output bool
	drop   bool // earlier pictures that wait for output are not wanted
	lsb    int
	set    refSet
	long   []longRef

	temporal  bool // predicts motion vectors from another picture
	refs      [2]int
	changed   [2]bool
	entry     [2][16]uint8 // of the changed lists
	zeroL1    bool         // no motion vector differences for the second list
	cabacInit bool
	colList   int // where the picture for temporal prediction is
	colIdx    int
	weighted  bool
	denom     [2]int
	weights   [2][16]weight
	merge     int // number of merge candidates

	qp        int
	qpOffset  [3]int
	chromaAdj bool
	saoOn     [2]bool
	noDeblock bool
	beta, tc  int
	across    bool // filter across the edges with earlier slices

	// Filled in from the decoded picture buffer.
	poc      int32
	lists    [2][16]*picture
	pocs     [2][16]int32
	ids      [2][32]int8 // tell the pictures apart; -1 at 31, for index -1
	longTerm [2][16]bool
	backward bool // some reference comes later in output order
}

// longRef is a long term reference picture that a slice names.
type longRef struct {
	poc  int
	full bool // poc is complete, or else only its low bits
	used bool
}

// slice is a slice segment: a run of coding tree blocks with their data.
type slice struct {
	*header
	addr, end int // in tile order
	dependent bool
	data      []byte
}

// intraPicture reports if a NAL type is for pictures that decoding can start
// at.
func intraPicture(nal int) bool { return nal >= 16 && nal <= 23 }

// parseSlice reads a slice segment. Dependent ones continue the slice of the
// segment before, prev.
func parseSlice(b []byte, nal int, sets *[64]*pps, prev *slice) (s *slice, first bool, err error) {
	r := &bitReader{b: b}
	first = r.bit()
	drop := intraPicture(nal) && r.bit()
	p := sets[r.upTo(63)]
	if p == nil || r.over {
		return nil, first, broken("slice without its parameter sets")
	}
	q := p.sps
	s = &slice{}
	if !first {
		if p.dependentSlices {
			s.dependent = r.bit()
		}
		rs := r.bits(ceilLog2(q.ctbW * q.ctbH))
		if rs >= q.ctbW*q.ctbH || rs == 0 {
			return nil, first, broken("slice address")
		}
		s.addr = int(p.toTile[rs])
	}
	if s.dependent {
		if prev == nil || prev.pps != p {
			return nil, first, broken("dependent slice without the one before")
		}
		s.header = prev.header
	} else {
		s.header = &header{sps: q, pps: p, start: s.addr, nal: nal, output: true, drop: drop}
		if err := s.header.parse(r); err != nil {
			return nil, first, err
		}
	}
	if p.tiles || p.wavefront {
		// The data shows where the substreams end, so skip the offsets.
		if n := r.upTo(q.ctbW * q.ctbH); n > 0 {
			size := r.upTo(31) + 1
			r.skip(n * size)
		}
	}
	if p.headerExtension {
		r.skip(8 * r.upTo(256))
	}
	r.bit()
	at := (r.pos + 7) >> 3
	if r.over || at >= len(b) {
		return nil, first, broken("slice header")
	}
	s.data = b[at:]
	return s, first, nil
}

func (h *header) parse(r *bitReader) error {
	p, s := h.pps, h.sps
	r.skip(p.extraBits)
	h.kind = r.upTo(2)
	if h.kind != sliceI && intraPicture(h.nal) {
		return broken("key frame with inter prediction")
	}
	if p.outputFlag {
		h.output = r.bit()
	}
	if s.separate {
		if r.bits(2) != 0 {
			return unsupported("separate color planes")
		}
	}
	if h.nal != nalIDR && h.nal != nalIDRNLP {
		h.lsb = r.bits(s.pocBits)
		if n := len(s.refSets); !r.bit() {
			h.set = r.refSet(n, n, s.refSets)
		} else if n == 0 {
			return broken("reference picture set")
		} else {
			i := r.bits(ceilLog2(n))
			if i >= n {
				return broken("reference picture set")
			}
			h.set = s.refSets[i]
		}
		if s.longTerm {
			h.longTermRefs(r)
		}
		if s.temporal {
			h.temporal = r.bit()
		}
	}
	if s.sao {
		h.saoOn[0] = r.bit()
		if s.arrayType() != 0 {
			h.saoOn[1] = r.bit()
		}
	}
	if h.kind != sliceI {
		h.inter(r)
	}
	h.qp = p.initQP + r.se()
	if h.qp < -6*(s.depth[0]-8) || h.qp > 51 {
		return broken("slice quantizer")
	}
	h.qpOffset = p.qpOffset
	if p.sliceQPOffsets {
		h.qpOffset[1] += r.within(-12, 12)
		h.qpOffset[2] += r.within(-12, 12)
	}
	if p.chromaOffsets {
		h.chromaAdj = r.bit()
	}
	h.noDeblock, h.beta, h.tc = p.noDeblock, p.beta, p.tc
	if p.deblockOverride && r.bit() {
		if h.noDeblock = r.bit(); !h.noDeblock {
			h.beta, h.tc = 2*r.within(-6, 6), 2*r.within(-6, 6)
		}
	}
	h.across = p.acrossSlices
	if h.across && (h.saoOn[0] || h.saoOn[1] || !h.noDeblock) {
		h.across = r.bit()
	}
	if r.over {
		return broken("slice header")
	}
	return nil
}

func (h *header) longTermRefs(r *bitReader) {
	s := h.sps
	known := 0
	if len(s.longPOC) > 0 {
		known = r.upTo(len(s.longPOC))
	}
	n := known + r.upTo(32)
	cycle := 0
	for i := range n {
		var l longRef
		if i < known {
			k := 0
			if len(s.longPOC) > 1 {
				k = r.bits(ceilLog2(len(s.longPOC)))
			}
			if k >= len(s.longPOC) {
				r.over = true
				return
			}
			l.poc, l.used = s.longPOC[k], s.longUsed[k]
		} else {
			l.poc, l.used = r.bits(s.pocBits), r.bit()
		}
		l.full = r.bit()
		if i == 0 || i == known {
			cycle = 0
		}
		if l.full {
			cycle += r.ue()
			l.poc -= h.lsb + cycle<<s.pocBits // relative to the current one
		}
		h.long = append(h.long, l)
	}
}

// used is the number of pictures that the current one may refer to.
func (h *header) used() int {
	n := 0
	for i := range h.set.count {
		if h.set.used[i] {
			n++
		}
	}
	for _, l := range h.long {
		if l.used {
			n++
		}
	}
	return n
}

// inter reads the part of the header for prediction from other pictures.
func (h *header) inter(r *bitReader) {
	p := h.pps
	h.refs = p.refs
	if r.bit() {
		h.refs[0] = 1 + r.upTo(14)
		if h.kind == sliceB {
			h.refs[1] = 1 + r.upTo(14)
		}
	}
	if h.kind != sliceB {
		h.refs[1] = 0
	}
	used := h.used()
	if p.listChanges && used > 1 {
		for l := range 2 - h.kind {
			if h.changed[l] = r.bit(); h.changed[l] {
				for i := range h.refs[l] {
					h.entry[l][i] = uint8(r.bits(ceilLog2(used)))
				}
			}
		}
	}
	if h.kind == sliceB {
		h.zeroL1 = r.bit()
	}
	if p.cabacInit {
		h.cabacInit = r.bit()
	}
	if h.temporal {
		if h.kind == sliceB && !r.bit() {
			h.colList = 1
		}
		if h.refs[h.colList] > 1 {
			h.colIdx = r.upTo(h.refs[h.colList] - 1)
		}
	}
	if p.weighted && h.kind == sliceP || p.biWeighted && h.kind == sliceB {
		h.weighted = true
		h.predictionWeights(r)
	}
	h.merge = 5 - r.upTo(4)
}

func (h *header) predictionWeights(r *bitReader) {
	s := h.sps
	h.denom[0] = r.upTo(7)
	if s.arrayType() != 0 {
		h.denom[1] = h.denom[0] + r.within(-7, 7)
		if h.denom[1] < 0 || h.denom[1] > 7 {
			r.over = true
			return
		}
	}
	// Offsets are in units of eight bits unless the precision is high.
	half, up := [2]int{128, 128}, [2]int{s.depth[0] - 8, s.depth[1] - 8}
	if s.highPrecision {
		half, up = [2]int{1 << (s.depth[0] - 1), 1 << (s.depth[1] - 1)}, [2]int{}
	}
	for l := range 2 {
		n := h.refs[l]
		var luma, chroma [16]bool
		// The flags are absent only for the picture itself, which needs
		// screen content coding.
		for i := range n {
			luma[i] = r.bit()
		}
		if s.arrayType() != 0 {
			for i := range n {
				chroma[i] = r.bit()
			}
		}
		for i := range n {
			t := &h.weights[l][i]
			t.w = [3]int32{1 << h.denom[0], 1 << h.denom[1], 1 << h.denom[1]}
			if luma[i] {
				t.w[0] += int32(r.within(-128, 127))
				t.o[0] = int32(r.within(-half[0], half[0]-1)) << up[0]
			}
			if chroma[i] {
				for c := 1; c < 3; c++ {
					t.w[c] += int32(r.within(-128, 127))
					d := r.within(-4*half[1], 4*half[1]-1)
					o := half[1] + d - half[1]*int(t.w[c])>>h.denom[1]
					t.o[c] = int32(min(max(o, -half[1]), half[1]-1)) << up[1]
				}
			}
		}
	}
}
