package h264

// Slice types.
const (
	sliceP = iota
	sliceB
	sliceI
	sliceSP
	sliceSI
)

type reorderOp struct {
	op  uint8
	val int
}

type markOp struct {
	op   uint8
	a, b int
}

// weight is the explicit prediction weight and offset of a reference for each
// plane.
type weight struct {
	w, o [3]int16
}

// slice is a slice header with the data after it.
type slice struct {
	pps    *pps
	sps    *sps
	idr    bool
	refIDC int

	first    int // address of the first macroblock
	kind     int
	frameNum int
	field    bool
	bottom   bool
	idrID    int
	poc      int32 // pic_order_cnt_lsb
	deltaPOC [2]int32

	spatial  bool // direct_spatial_mv_pred_flag
	refs     [2]int
	reorder  [2][]reorderOp
	denom    [2]int // for luma and chroma
	weights  [2][]weight
	weighted bool // explicit weights
	noOutput bool // no_output_of_prior_pics_flag
	longTerm bool // long_term_reference_flag
	marking  []markOp
	adaptive bool

	cabacInit int
	qp        int
	noFilter  int // disable_deblocking_filter_idc
	alpha     int
	beta      int
	groupUnit int // slice_group_change_cycle

	data []byte // of the slice, without emulation prevention
	pos  int    // in bits, where the macroblocks start

	// With data partitioning, the residual of intra and inter macroblocks is
	// in partitions of their own.
	partitioned bool
	partID      int
	parts       [2]bitReader

	lists  [2][32]ref // the reference lists
	number int        // counts the slices of a picture from one
	dirs   *directTables
}

func (d *Decoder) parseSlice(kind, refIDC int, b []byte) (*slice, error) {
	r := &bitReader{data: b}
	s := &slice{refIDC: refIDC, idr: kind == nalIDR, data: b}
	s.first = int(r.ue())
	t := r.ue()
	if t > 9 {
		return nil, broken("slice type %d", t)
	}
	s.kind = int(t % 5)
	id := r.ue()
	if id > 255 || d.pps[id] == nil {
		return nil, broken("no picture parameter set %d", id)
	}
	s.pps = d.pps[id]
	s.sps = s.pps.sps
	if s.kind == sliceSP || s.kind == sliceSI {
		return nil, unsupported("switching slices")
	}
	if s.sps.separate {
		return nil, unsupported("separate color planes")
	}
	s.frameNum = int(r.bits(s.sps.frameNumBits))
	if !s.sps.framesOnly {
		if s.field = r.flag(); s.field {
			s.bottom = r.flag()
		}
	}
	mbs := s.sps.mbw * s.sps.mbh
	if s.field {
		mbs /= 2
	} else if s.sps.mbaff {
		s.first *= 2
	}
	if s.first < 0 || s.first >= mbs {
		return nil, broken("slice at macroblock %d of %d", s.first, mbs)
	}
	if s.idr {
		s.idrID = int(r.ue())
	}
	switch s.sps.pocType {
	case 0:
		s.poc = int32(r.bits(s.sps.pocBits))
		if s.pps.bottomOrder && !s.field {
			s.deltaPOC[0] = r.se()
		}
	case 1:
		if !s.sps.deltaZero {
			s.deltaPOC[0] = r.se()
			if s.pps.bottomOrder && !s.field {
				s.deltaPOC[1] = r.se()
			}
		}
	}
	if s.pps.redundant && r.ue() != 0 {
		return nil, nil // redundant slices repeat what the primary ones have
	}
	if s.kind == sliceB {
		s.spatial = r.flag()
	}
	if s.kind != sliceI {
		s.refs = s.pps.refs
		if r.flag() {
			s.refs[0] = int(r.ue()) + 1
			if s.kind == sliceB {
				s.refs[1] = int(r.ue()) + 1
			}
		}
		if s.kind == sliceP {
			s.refs[1] = 0
		}
		most := 16
		if s.field {
			most = 32
		}
		if s.refs[0] < 1 || s.refs[0] > most || s.refs[1] < 0 || s.refs[1] > most {
			return nil, broken("%d and %d reference pictures", s.refs[0], s.refs[1])
		}
		for l := range s.kindLists() {
			if !r.flag() {
				continue
			}
			for {
				op := r.ue()
				if op == 3 {
					break
				}
				if op > 3 || len(s.reorder[l]) > 32 {
					return nil, broken("reference list modification")
				}
				s.reorder[l] = append(s.reorder[l], reorderOp{uint8(op), int(r.ue())})
			}
		}
		if s.kind == sliceP && s.pps.weighted || s.kind == sliceB && s.pps.bipred == 1 {
			if err := s.parseWeights(r); err != nil {
				return nil, err
			}
		}
	}
	if refIDC != 0 {
		if s.idr {
			s.noOutput = r.flag()
			s.longTerm = r.flag()
		} else if s.adaptive = r.flag(); s.adaptive {
			for {
				op := markOp{op: uint8(min(r.ue(), 7))}
				if op.op == 0 {
					break
				}
				if op.op > 6 || len(s.marking) > 64 {
					return nil, broken("reference picture marking")
				}
				if op.op != 5 {
					op.a = int(r.ue())
				}
				if op.op == 3 {
					op.b = int(r.ue())
				}
				s.marking = append(s.marking, op)
			}
		}
	}
	if s.pps.cabac && s.kind != sliceI {
		if s.cabacInit = int(r.ue()); s.cabacInit > 2 {
			return nil, broken("CABAC table %d", s.cabacInit)
		}
	}
	s.qp = s.pps.qp + int(r.se())
	if s.qp > 51 || s.qp < -6*(s.sps.depth[0]-8) {
		return nil, broken("quantizer %d", s.qp)
	}
	if s.pps.deblock {
		if s.noFilter = int(r.ue()); s.noFilter > 2 {
			return nil, broken("deblocking mode %d", s.noFilter)
		}
		if s.noFilter != 1 {
			s.alpha, s.beta = 2*int(r.se()), 2*int(r.se())
			if s.alpha < -12 || s.alpha > 12 || s.beta < -12 || s.beta > 12 {
				return nil, broken("deblocking offsets %d and %d", s.alpha, s.beta)
			}
		}
	}
	if g := s.pps.groups; g != nil && g.kind >= 3 && g.kind <= 5 {
		size := s.sps.mbw * s.sps.mbh
		if !s.sps.framesOnly {
			size /= 2
		}
		n, bits := size/g.rate, 0
		if size%g.rate != 0 {
			n++
		}
		for 1<<bits < n+1 {
			bits++
		}
		s.groupUnit = int(r.bits(bits))
	}
	if r.over() {
		return nil, broken("short slice header")
	}
	s.pos = r.pos
	return s, nil
}

// kindLists is the number of reference lists.
func (s *slice) kindLists() int { return [...]int{1, 2, 0, 1, 0}[s.kind] }

func (s *slice) parseWeights(r *bitReader) error {
	s.weighted = true
	s.denom[0] = int(r.ue())
	if s.sps.chroma != 0 {
		s.denom[1] = int(r.ue())
	}
	if s.denom[0]|s.denom[1] < 0 || s.denom[0] > 7 || s.denom[1] > 7 {
		return broken("weight denominators %d and %d", s.denom[0], s.denom[1])
	}
	for l := range s.kindLists() {
		s.weights[l] = make([]weight, s.refs[l])
		for i := range s.weights[l] {
			w := &s.weights[l][i]
			w.w = [3]int16{1 << s.denom[0], 1 << s.denom[1], 1 << s.denom[1]}
			if r.flag() {
				w.w[0], w.o[0] = int16(r.se()), int16(r.se()<<(s.sps.depth[0]-8))
			}
			if s.sps.chroma != 0 && r.flag() {
				for c := 1; c < 3; c++ {
					w.w[c], w.o[c] = int16(r.se()), int16(r.se()<<(s.sps.depth[1]-8))
				}
			}
		}
	}
	return nil
}
