package h264

import (
	"fmt"
	"image"
	"time"

	"github.com/notnil/vid"
)

func broken(format string, args ...any) error {
	return &vid.FormatError{Format: "h264", Reason: fmt.Sprintf(format, args...)}
}

func unsupported(what string) error { return fmt.Errorf("h264: %s: %w", what, vid.ErrUnsupported) }

// The numbers of the NAL unit types that the decoder reads.
const (
	nalSlice  = 1
	nalPartA  = 2
	nalPartB  = 3
	nalPartC  = 4
	nalIDR    = 5
	nalSEI    = 6
	nalSPS    = 7
	nalPPS    = 8
	nalAUD    = 9
	nalEndSeq = 10
)

// sps is a sequence parameter set.
type sps struct {
	profile, level int
	constraints    uint8

	chroma   int // chroma_format_idc
	separate bool
	depth    [2]int // luma and chroma
	bypass   bool   // qpprime_y_zero_transform_bypass_flag

	scaling4 [6][16]uint8 // in raster order
	scaling8 [6][64]uint8
	matrices bool

	frameNumBits int
	pocType      int
	pocBits      int
	deltaZero    bool // delta_pic_order_always_zero_flag
	offsetNonRef int32
	offsetField  int32
	offsets      []int32 // offset_for_ref_frame

	refs       int // max_num_ref_frames
	gaps       bool
	mbw, mbh   int // in macroblocks of a frame
	framesOnly bool
	mbaff      bool
	inference  bool // direct_8x8_inference_flag
	crop       image.Rectangle

	reorder int // max_num_reorder_frames, or -1
	buffer  int // max_dec_frame_buffering, or -1
	timing  time.Duration
}

// pps is a picture parameter set.
type pps struct {
	sps          *sps
	cabac        bool
	bottomOrder  bool // bottom_field_pic_order_in_frame_present_flag
	groups       *sliceGroups
	refs         [2]int
	weighted     bool
	bipred       int
	qp           int
	chromaQP     [2]int
	deblock      bool // deblocking_filter_control_present_flag
	constrained  bool
	redundant    bool
	transform8x8 bool

	// Factors for each list, quantizer and coefficient, with the scaling
	// matrices applied, in the order of the coefficients in memory.
	quant4 *[6][88][16]int32
	quant8 *[6][88][64]int32
}

// sliceGroups is flexible macroblock ordering.
type sliceGroups struct {
	count       int
	kind        int
	runs        [8]int
	topLeft     [8]int
	bottomRight [8]int
	opposite    bool
	rate        int
	ids         []uint8
}

var flat16 = func() (t [16]uint8) {
	for i := range t {
		t[i] = 16
	}
	return t
}()

var flat64 = func() (t [64]uint8) {
	for i := range t {
		t[i] = 16
	}
	return t
}()

// The default scaling matrices in the order of the zigzag scan (table 7-3).
var (
	default4 = [2][16]uint8{
		{6, 13, 13, 20, 20, 20, 28, 28, 28, 28, 32, 32, 32, 37, 37, 42},
		{10, 14, 14, 20, 20, 20, 24, 24, 24, 24, 27, 27, 27, 30, 30, 34},
	}
	default8 = [2][64]uint8{
		{6, 10, 10, 13, 11, 13, 16, 16, 16, 16, 18, 18, 18, 18, 18, 23,
			23, 23, 23, 23, 23, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27, 27,
			27, 27, 27, 27, 29, 29, 29, 29, 29, 29, 29, 31, 31, 31, 31, 31,
			31, 33, 33, 33, 33, 33, 36, 36, 36, 36, 38, 38, 38, 40, 40, 42},
		{9, 13, 13, 15, 13, 15, 17, 17, 17, 17, 19, 19, 19, 19, 19, 21,
			21, 21, 21, 21, 21, 22, 22, 22, 22, 22, 22, 22, 24, 24, 24, 24,
			24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27, 27, 27,
			27, 28, 28, 28, 28, 28, 30, 30, 30, 30, 32, 32, 32, 33, 33, 35},
	}
)

// scalingList reads one list. It reports if the default list is to be used.
func scalingList(r *bitReader, list []uint8, scan []uint8) (useDefault bool) {
	last, next := int32(8), int32(8)
	for i := range list {
		if next != 0 {
			next = (last + r.se()) & 255
			if i == 0 && next == 0 {
				return true
			}
		}
		if next != 0 {
			last = next
		}
		list[scan[i]] = uint8(last)
	}
	return false
}

func unscan(dst, src []uint8, scan []uint8) {
	for i, v := range src {
		dst[scan[i]] = v
	}
}

// scalingMatrices reads the lists of a parameter set on top of the lists to
// fall back to.
func scalingMatrices(r *bitReader, four *[6][16]uint8, eight *[6][64]uint8, back4 *[2][16]uint8, back8 *[2][64]uint8, n8 int) {
	for i := range 6 {
		if !r.flag() {
			if i%3 == 0 {
				four[i] = back4[i/3]
			} else {
				four[i] = four[i-1]
			}
		} else if scalingList(r, four[i][:], zigzag4[:]) {
			unscan(four[i][:], default4[i/3][:], zigzag4[:])
		}
	}
	for i := range 6 {
		if i >= n8 || !r.flag() {
			if i < 2 {
				eight[i] = back8[i]
			} else {
				eight[i] = eight[i-2]
			}
		} else if scalingList(r, eight[i][:], zigzag8[:]) {
			unscan(eight[i][:], default8[i&1][:], zigzag8[:])
		}
	}
}

func parseSPS(b []byte) (id int, s *sps, err error) {
	r := &bitReader{data: b}
	s = &sps{chroma: 1, depth: [2]int{8, 8}, reorder: -1, buffer: -1}
	s.profile = int(r.bits(8))
	s.constraints = uint8(r.bits(8))
	s.level = int(r.bits(8))
	id = int(r.ue())
	if id > 31 {
		return 0, nil, broken("sequence parameter set %d", id)
	}
	for i := range 6 {
		s.scaling4[i], s.scaling8[i] = flat16, flat64
	}
	switch s.profile {
	case 100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135:
		s.chroma = int(r.ue())
		if s.chroma > 3 {
			return 0, nil, broken("chroma format %d", s.chroma)
		}
		if s.chroma == 3 {
			s.separate = r.flag()
		}
		s.depth = [2]int{8 + int(r.ue()), 8 + int(r.ue())}
		if s.depth[0]|s.depth[1] < 0 || s.depth[0] > 14 || s.depth[1] > 14 {
			return 0, nil, broken("samples of %d and %d bits", s.depth[0], s.depth[1])
		}
		if s.chroma == 0 {
			s.depth[1] = s.depth[0]
		}
		s.bypass = r.flag()
		if s.matrices = r.flag(); s.matrices {
			var back4 [2][16]uint8
			var back8 [2][64]uint8
			for i := range 2 {
				unscan(back4[i][:], default4[i][:], zigzag4[:])
				unscan(back8[i][:], default8[i][:], zigzag8[:])
			}
			n := 2
			if s.chroma == 3 {
				n = 6
			}
			scalingMatrices(r, &s.scaling4, &s.scaling8, &back4, &back8, n)
		}
	}
	s.frameNumBits = int(r.ue()) + 4
	s.pocType = int(r.ue())
	switch s.pocType {
	case 0:
		s.pocBits = int(r.ue()) + 4
	case 1:
		s.deltaZero = r.flag()
		s.offsetNonRef = r.se()
		s.offsetField = r.se()
		n := r.ue()
		if n > 255 {
			return 0, nil, broken("%d frames in the order count cycle", n)
		}
		s.offsets = make([]int32, n)
		for i := range s.offsets {
			s.offsets[i] = r.se()
		}
	case 2:
	default:
		return 0, nil, broken("picture order count type %d", s.pocType)
	}
	if s.frameNumBits > 16 || s.pocBits > 16 || s.frameNumBits < 4 || s.pocBits < 0 {
		return 0, nil, broken("counters of %d and %d bits", s.frameNumBits, s.pocBits)
	}
	s.refs = int(r.ue())
	s.gaps = r.flag()
	s.mbw = int(r.ue()) + 1
	s.mbh = int(r.ue()) + 1
	if s.refs < 0 || s.refs > 16 || s.mbw <= 0 || s.mbh <= 0 || s.mbw > 1024 || s.mbh > 1024 || s.mbw*s.mbh > 1<<18 {
		return 0, nil, broken("%d reference frames of %dx%d macroblocks", s.refs, s.mbw, s.mbh)
	}
	s.framesOnly = r.flag()
	if !s.framesOnly {
		s.mbh *= 2
		s.mbaff = r.flag()
	}
	s.inference = r.flag()
	s.crop = image.Rect(0, 0, 16*s.mbw, 16*s.mbh)
	if r.flag() {
		ux, uy := 1, 1
		if s.chroma == 1 || s.chroma == 2 {
			ux = 2
		}
		if s.chroma == 1 {
			uy = 2
		}
		if !s.framesOnly {
			uy *= 2
		}
		var c [4]int
		for i := range c {
			c[i] = int(min(r.ue(), 1<<15))
		}
		s.crop.Min.X += c[0] * ux
		s.crop.Max.X -= c[1] * ux
		s.crop.Min.Y += c[2] * uy
		s.crop.Max.Y -= c[3] * uy
		if s.crop.Min.X >= s.crop.Max.X || s.crop.Min.Y >= s.crop.Max.Y {
			return 0, nil, broken("nothing left after cropping")
		}
	}
	if r.over() {
		return 0, nil, broken("short sequence parameter set")
	}
	if r.flag() {
		s.vui(r)
	}
	return id, s, nil
}

func (s *sps) vui(r *bitReader) {
	if r.flag() && r.bits(8) == 255 { // aspect ratio
		r.bits(32)
	}
	if r.flag() { // overscan
		r.flag()
	}
	if r.flag() { // video signal type
		r.bits(4)
		if r.flag() {
			r.bits(24)
		}
	}
	if r.flag() { // chroma location
		r.ue()
		r.ue()
	}
	if r.flag() {
		units, scale := r.bits(32), r.bits(32)
		r.flag()
		if units > 0 && scale > 0 {
			s.timing = time.Duration(2 * float64(units) / float64(scale) * float64(time.Second))
		}
	}
	hrd := false
	for range 2 {
		if !r.flag() {
			continue
		}
		hrd = true
		n := min(r.ue(), 31) + 1
		r.bits(8)
		for range n {
			r.ue()
			r.ue()
			r.flag()
		}
		r.bits(20)
	}
	if hrd {
		r.flag()
	}
	r.flag()
	if r.flag() { // bitstream restrictions
		r.flag()
		for range 4 {
			r.ue()
		}
		a, b := r.ue(), r.ue()
		if !r.over() && a <= b && b <= 16 {
			s.reorder, s.buffer = int(a), int(b)
		}
	}
}

// maxFrames is the size of the decoded picture buffer for the level.
func (s *sps) maxFrames() int {
	size := 184320
	switch l := s.level; {
	case l == 9 || l == 10 || l == 11 && s.constraints&0x10 != 0 && (s.profile == 66 || s.profile == 77 || s.profile == 88):
		size = 396
	case l <= 11:
		size = 900
	case l <= 20:
		size = 2376
	case l <= 21:
		size = 4752
	case l <= 30:
		size = 8100
	case l <= 31:
		size = 18000
	case l <= 32:
		size = 20480
	case l <= 41:
		size = 32768
	case l <= 42:
		size = 34816
	case l <= 50:
		size = 110400
	case l > 52:
		size = 696320
	}
	n := min(size/(s.mbw*s.mbh), 16)
	if s.buffer >= 0 {
		n = s.buffer
	}
	return max(n, s.refs, 1)
}

var normAdjust4 = [6][3]int32{{10, 16, 13}, {11, 18, 14}, {13, 20, 16}, {14, 23, 18}, {16, 25, 20}, {18, 29, 23}}

var normAdjust8 = [6][6]int32{
	{20, 18, 32, 19, 25, 24}, {22, 19, 35, 21, 28, 26}, {26, 23, 42, 24, 33, 31},
	{28, 25, 45, 26, 35, 33}, {32, 28, 51, 30, 40, 38}, {36, 32, 58, 34, 46, 43},
}

func norm4(m, i int) int32 {
	switch x, y := i&3, i>>2; {
	case x&1 == 0 && y&1 == 0:
		return normAdjust4[m][0]
	case x&1 == 1 && y&1 == 1:
		return normAdjust4[m][1]
	}
	return normAdjust4[m][2]
}

func norm8(m, i int) int32 {
	x, y := i&7, i>>3
	k := 0
	switch {
	case x&3 == 0 && y&3 == 0:
		k = 0
	case x&1 == 1 && y&1 == 1:
		k = 1
	case x&3 == 2 && y&3 == 2:
		k = 2
	case x&3 == 0 && y&1 == 1 || x&1 == 1 && y&3 == 0:
		k = 3
	case x&3 == 0 && y&3 == 2 || x&3 == 2 && y&3 == 0:
		k = 4
	default:
		k = 5
	}
	return normAdjust8[m][k]
}

func parsePPS(b []byte, sets *[32]*sps) (id int, p *pps, err error) {
	r := &bitReader{data: b}
	p = &pps{}
	id = int(r.ue())
	sid := r.ue()
	if id > 255 || id < 0 || sid > 31 || sets[sid] == nil {
		return 0, nil, broken("picture parameter set %d for sequence %d", id, sid)
	}
	s := sets[sid]
	p.sps = s
	p.cabac = r.flag()
	p.bottomOrder = r.flag()
	if n := int(r.ue()) + 1; n > 1 {
		if n > 8 || n < 0 {
			return 0, nil, broken("%d slice groups", n)
		}
		g := &sliceGroups{count: n, kind: int(r.ue())}
		p.groups = g
		size := s.mbw * s.mbh
		switch g.kind {
		case 0:
			for i := range n {
				g.runs[i] = int(min(r.ue(), 1<<20)) + 1
			}
		case 1:
		case 2:
			for i := range n - 1 {
				g.topLeft[i], g.bottomRight[i] = int(r.ue()), int(r.ue())
				if g.topLeft[i] > g.bottomRight[i] || g.bottomRight[i] >= size {
					return 0, nil, broken("slice group rectangle")
				}
			}
		case 3, 4, 5:
			g.opposite = r.flag()
			g.rate = int(min(r.ue(), 1<<20)) + 1
		case 6:
			if int(r.ue())+1 > size {
				return 0, nil, broken("slice group map")
			}
			bits := 1
			if n > 4 {
				bits = 3
			} else if n > 2 {
				bits = 2
			}
			g.ids = make([]uint8, size)
			for i := range g.ids {
				if g.ids[i] = uint8(r.bits(bits)); r.over() {
					return 0, nil, broken("slice group map")
				}
			}
		default:
			return 0, nil, broken("slice group map type %d", g.kind)
		}
	}
	p.refs = [2]int{int(r.ue()) + 1, int(r.ue()) + 1}
	p.weighted = r.flag()
	p.bipred = int(r.bits(2))
	p.qp = 26 + int(r.se())
	r.se()
	p.chromaQP[0] = int(r.se())
	p.chromaQP[1] = p.chromaQP[0]
	p.deblock = r.flag()
	p.constrained = r.flag()
	p.redundant = r.flag()
	if r.over() || p.refs[0] < 0 || p.refs[1] < 0 || p.refs[0] > 32 || p.refs[1] > 32 || p.bipred > 2 {
		return 0, nil, broken("picture parameter set")
	}
	four, eight := s.scaling4, s.scaling8
	if r.more() {
		p.transform8x8 = r.flag()
		if r.flag() {
			back4 := [2][16]uint8{s.scaling4[0], s.scaling4[3]}
			back8 := [2][64]uint8{s.scaling8[0], s.scaling8[1]}
			if !s.matrices {
				for i := range 2 {
					unscan(back4[i][:], default4[i][:], zigzag4[:])
					unscan(back8[i][:], default8[i][:], zigzag8[:])
				}
			}
			n := 0
			if p.transform8x8 {
				n = 2
				if s.chroma == 3 {
					n = 6
				}
			}
			scalingMatrices(r, &four, &eight, &back4, &back8, n)
		}
		p.chromaQP[1] = int(r.se())
	}
	for _, v := range p.chromaQP {
		if v < -12 || v > 12 {
			return 0, nil, broken("chroma quantizer offset %d", v)
		}
	}
	p.quant4, p.quant8 = new([6][88][16]int32), new([6][88][64]int32)
	for l := range 6 {
		for q := range 88 {
			for i := range 16 {
				p.quant4[l][q][i>>2|i&3<<2] = int32(four[l][i]) * norm4(q%6, i) << (q / 6)
			}
			for i := range 64 {
				p.quant8[l][q][i>>3|i&7<<3] = int32(eight[l][i]) * norm8(q%6, i) << (q / 6)
			}
		}
	}
	return id, p, nil
}

var chromaQPTable = [52]int8{
	0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
	29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39,
}

// chromaQP maps a luma quantizer, which may be negative for deep samples, to
// that of a chroma plane.
func chromaQP(qp, offset, depth int) int {
	q := min(max(qp+offset, -6*(depth-8)), 51)
	if q < 0 {
		return q
	}
	return int(chromaQPTable[q])
}

// macroblockMap builds the slice group of each map unit (clause 8.2.2).
func (g *sliceGroups) macroblockMap(s *sps, cycle int, field bool) []uint8 {
	w, h := s.mbw, s.mbh
	if !s.framesOnly {
		h /= 2
	}
	size := w * h
	m := make([]uint8, size)
	units := min(cycle*g.rate, size)
	upper := units
	if g.opposite {
		upper = size - units
	}
	flag := uint8(0)
	if g.opposite {
		flag = 1
	}
	switch g.kind {
	case 0:
		for i := 0; i < size; {
			for k := 0; k < g.count && i < size; k++ {
				for j := 0; j < g.runs[k] && i+j < size; j++ {
					m[i+j] = uint8(k)
				}
				i += g.runs[k]
			}
		}
	case 1:
		for i := range m {
			m[i] = uint8((i%w + i/w*g.count/2) % g.count)
		}
	case 2:
		for i := range m {
			m[i] = uint8(g.count - 1)
		}
		for k := g.count - 2; k >= 0; k-- {
			a, b := g.topLeft[k], g.bottomRight[k]
			for y := a / w; y <= b/w; y++ {
				for x := a % w; x <= b%w; x++ {
					if i := y*w + x; i < size {
						m[i] = uint8(k)
					}
				}
			}
		}
	case 3:
		for i := range m {
			m[i] = 1
		}
		dir := int(flag)
		x, y := (w-dir)/2, (h-dir)/2
		left, right, top, bottom := x, x, y, y
		dx, dy := dir-1, dir
		for k := 0; k < units; {
			vacant := m[y*w+x] == 1
			if vacant {
				m[y*w+x] = 0
				k++
			}
			switch {
			case dx == -1 && x == left:
				left = max(left-1, 0)
				x = left
				dx, dy = 0, 2*dir-1
			case dx == 1 && x == right:
				right = min(right+1, w-1)
				x = right
				dx, dy = 0, 1-2*dir
			case dy == -1 && y == top:
				top = max(top-1, 0)
				y = top
				dx, dy = 1-2*dir, 0
			case dy == 1 && y == bottom:
				bottom = min(bottom+1, h-1)
				y = bottom
				dx, dy = 2*dir-1, 0
			default:
				x, y = x+dx, y+dy
			}
		}
	case 4:
		for i := range m {
			m[i] = 1 - flag
			if i < upper {
				m[i] = flag
			}
		}
	case 5:
		k := 0
		for x := range w {
			for y := range h {
				m[y*w+x] = 1 - flag
				if k < upper {
					m[y*w+x] = flag
				}
				k++
			}
		}
	case 6:
		copy(m, g.ids)
	}
	// Spread the map units over the macroblocks of the picture.
	if s.framesOnly || field {
		return m
	}
	full := make([]uint8, w*s.mbh)
	for i := range full {
		full[i] = m[i/w/2*w+i%w]
	}
	return full
}
