package av1

type mv struct{ y, x int16 }

// noMV marks blocks that are not predicted from others.
var noMV = mv{-32768, -32768}

func (m mv) neg() mv { return mv{-m.y, -m.x} }

// refBlock is what other blocks and later frames need of a block that is
// predicted from other pictures.
type refBlock struct {
	mv    [2]mv
	ref   [2]int8 // 0 for samples of this picture, -1 for none
	bs    uint8
	flags uint8
}

// The flags of a refBlock. The filters for the vertical and the horizontal
// direction are above them, with two bits each.
const (
	refGlobal = 1 << iota
	refNew
	refFilterShift = iota
)

// temporal is the motion of 8x8 samples of an earlier frame.
type temporal struct {
	mv  mv
	ref uint8 // or how far the reference was away, once projected; 0 for none
}

// motionRefs has the motion that a frame can predict vectors from.
type motionRefs struct {
	dist    [8]int  // how far references are before this frame, up to 31
	after   [8]bool // whether they come later
	before  [8]bool
	project []temporal // of units of 8x8 samples; nil without prediction in time
}

// prepareMotion projects the motion of the references onto this frame.
func (d *job) prepareMotion() {
	m := &d.motion
	s, h := d.s, d.h
	for i := range 7 {
		v := s.distance(d.p.refHints[i], h.hint)
		m.after[i+1], m.before[i+1] = v > 0, v < 0
		m.dist[i+1] = clip(-v, -31, 31)
	}
	m.project = nil
	if !h.refMVs {
		return
	}
	hints := &d.p.refHints
	field := func(i int) []temporal {
		p := d.refs[i]
		if (p.h.w+7)>>3 != d.bw>>1 || (p.h.h+7)>>3 != d.bh>>1 {
			return nil
		}
		return p.motion
	}
	var from [3]int
	n, most := 0, 2
	use := func(i int) { from[n] = i; n++ }
	if field(0) != nil && d.refs[0].refHints[6] != hints[3] {
		use(0)
		most = 3
	}
	for i := 4; i < 7; i++ {
		if (i < 6 || n < most) && field(i) != nil && m.after[i+1] {
			use(i)
		}
	}
	if n < most && field(1) != nil {
		use(1)
	}
	if n == 0 {
		return
	}
	d.projected = resize(d.projected, d.bw>>1*(d.bh>>1))
	m.project = d.projected
	clear(m.project)
	for _, i := range from[:n] {
		d.projectMotion(field(i), i)
	}
}

func (d *job) projectMotion(from []temporal, ref int) {
	dist := d.s.distance(d.p.refHints[ref], d.h.hint)
	if abs(dist) > 31 {
		return
	}
	var spans [8]int
	for i := range 7 {
		if v := d.s.distance(d.p.refHints[ref], d.refs[ref].refHints[i]); v > 0 && v <= 31 {
			spans[i+1] = v
		}
	}
	back := ref >= 4
	if !back {
		dist = -dist
	}
	w, h := d.bw>>1, d.bh>>1
	to := d.motion.project
	move := func(v int16) int {
		n := abs(int(v)) >> 6
		if (v < 0) == back {
			return -n
		}
		return n
	}
	for y := range h {
		row := from[y*w:][:w]
		top := y &^ 7
		for x := 0; x < w; x++ {
			b := row[x]
			span := spans[b.ref&7]
			if span == 0 {
				continue
			}
			o := scaleMV(b.mv, dist, span)
			dx, py := move(o.x), y+move(o.y)
			if py < top || py >= min(top+8, h) {
				for x+1 < w && row[x+1] == b {
					x++
				}
				continue
			}
			line := to[py*w:][:w]
			for {
				if px := x + dx; px >= max(x&^7-8, 0) && px < min(x&^7+16, w) {
					line[px] = temporal{b.mv, uint8(span)}
				}
				if x+1 == w || row[x+1] != b {
					break
				}
				x++
			}
		}
	}
}

// saveMotion keeps the motion of this frame for later ones.
func (d *job) saveMotion() {
	w, h := d.bw>>1, d.bh>>1
	for y := range h {
		grid := d.grid[(2*y+1)*d.bw:][:d.bw]
		row := d.p.motion[y*w:][:w]
		for x := 0; x < w; {
			b := &grid[2*x+1]
			var t temporal
			for i := 1; i >= 0; i-- {
				if r := b.ref[i]; r > 0 && d.motion.before[r] && abs(int(b.mv[i].y))|abs(int(b.mv[i].x)) < 4096 {
					t = temporal{b.mv[i], uint8(r)}
					break
				}
			}
			n := min((int(blockDimensions[b.bs][0])+1)>>1, w-x)
			for range n {
				row[x] = t
				x++
			}
		}
	}
}

// inverseSpan has 16384 divided by the number of frames.
var inverseSpan = func() (t [32]uint16) {
	for i := 1; i < 32; i++ {
		t[i] = uint16(16384 / i)
	}
	return
}()

// scaleMV stretches a vector that spans den frames to num frames.
func scaleMV(m mv, num, den int) mv {
	f := int64(num * int(inverseSpan[den&31]))
	scale := func(v int16) int16 {
		p := int64(v) * f
		return int16(clip(int((p+8192+p>>63)>>14), -0x3fff, 0x3fff))
	}
	return mv{scale(m.y), scale(m.x)}
}

func (m *mv) roundToInt() {
	m.x = (m.x - m.x>>15 + 3) &^ 7
	m.y = (m.y - m.y>>15 + 3) &^ 7
}

// round gives a vector the precision of the frame.
func (h *frameHeader) round(m *mv) {
	if h.intMV {
		m.roundToInt()
	} else if !h.fineMV {
		m.x = (m.x - m.x>>15) &^ 1
		m.y = (m.y - m.y>>15) &^ 1
	}
}

// globalMV returns the motion of the whole picture at the center of a block.
func (d *job) globalMV(ref int8, bx, by, bw, bh int) mv {
	g := &d.h.global[ref-1]
	var m mv
	switch g.typ {
	case warpNone:
		return m
	case warpMove:
		m = mv{int16(g.m[0] >> 13), int16(g.m[1] >> 13)}
	default:
		x, y := int32(bx*4+bw*2-1), int32(by*4+bh*2-1)
		low := uint(b2i(!d.h.fineMV))
		at := func(v int32) int16 {
			shift := 13 + low
			return int16(applySign(((abs32(v)+1<<shift>>1)>>shift)<<low, v))
		}
		m.x = at((g.m[2]-1<<16)*x + g.m[3]*y + g.m[0])
		m.y = at((g.m[5]-1<<16)*y + g.m[4]*x + g.m[1])
	}
	if d.h.intMV {
		m.roundToInt()
	}
	return m
}

func abs32(v int32) int32 {
	if v < 0 {
		return -v
	}
	return v
}

func applySign(v, sign int32) int32 {
	if sign < 0 {
		return -v
	}
	return v
}

type mvCandidate struct {
	mv     [2]mv
	weight int
}

// mvStack collects the vectors of blocks nearby.
type mvStack struct {
	c      [8]mvCandidate
	n      int
	ref    [2]int8
	global [2]mv // for blocks with the motion of the whole picture, or noMV
	hit    bool
	isNew  bool
}

// pairBits returns two vectors as one number, the first of them in its lower
// half, which is quick to compare. The compiler makes one load of it.
func pairBits(m *[2]mv) uint64 {
	return uint64(uint16(m[0].y)) | uint64(uint16(m[0].x))<<16 | uint64(uint16(m[1].y))<<32 | uint64(uint16(m[1].x))<<48
}

func bitsPair(m uint64) [2]mv {
	return [2]mv{{int16(m), int16(m >> 16)}, {int16(m >> 32), int16(m >> 48)}}
}

func (s *mvStack) put(m uint64, weight int) {
	n := s.n & 15
	for i := range s.c[:min(n, len(s.c))] {
		if c := &s.c[i]; pairBits(&c.mv) == m {
			c.weight += weight
			return
		}
	}
	if n < len(s.c) {
		c := &s.c[n]
		c.mv = bitsPair(m)
		c.weight = weight
		s.n++
	}
}

// add takes the vectors of a block if it has the same references.
func (s *mvStack) add(b *refBlock, weight int) {
	if b.mv[0] == noMV {
		return
	}
	m := pairBits(&b.mv)
	if s.ref[1] < 0 {
		switch s.ref[0] {
		case b.ref[0]:
			m = uint64(uint32(m))
		case b.ref[1]:
			m >>= 32
		default:
			return
		}
	} else if b.ref[0] != s.ref[0] || b.ref[1] != s.ref[1] {
		return
	}
	if b.flags&refGlobal != 0 {
		g := pairBits(&s.global)
		if s.global[0] != noMV {
			m = m>>32<<32 | uint64(uint32(g))
		}
		if s.global[1] != noMV {
			m = uint64(uint32(m)) | g>>32<<32
		}
	}
	s.hit = true
	s.isNew = s.isNew || b.flags&refNew != 0
	s.put(m, weight)
}

// line scans n of size units along a row (axis 0) or column (axis 1) and
// returns how many further lines the first block covers.
func (s *mvStack) line(grid []refBlock, o, step, axis, size, n, limit, minStep int) int {
	b := &grid[o]
	dim := &blockDimensions[b.bs]
	c := int(dim[axis])
	l := max(minStep, min(size, c))
	if size <= c {
		w := 2
		if size != 1 {
			w = max(2, min(2*limit, int(dim[1-axis])))
		}
		s.add(b, l*w)
		return w >> 1
	}
	for i := 0; ; {
		s.add(b, l*2)
		if i += l; i >= n {
			return 1
		}
		b = &grid[o+i*step]
		l = max(minStep, int(blockDimensions[b.bs][axis]))
	}
}

// sort puts the candidates with the largest weights first.
func (s *mvStack) sort(from, to int) {
	for i := from + 1; i < to; i++ {
		c, j := s.c[i&7], i
		for ; j > from && s.c[(j-1)&7].weight < c.weight; j-- {
			s.c[j&7] = s.c[(j-1)&7]
		}
		s.c[j&7] = c
	}
}

// addTemporal takes the motion of an earlier frame.
func (s *mvStack) addTemporal(d *job, b *temporal, weight int) (mv, bool) {
	if b.ref == 0 {
		return mv{}, false
	}
	var pair uint64
	var first mv
	for i, r := range s.ref {
		if r > 0 {
			m := scaleMV(b.mv, d.motion.dist[r&7], int(b.ref))
			d.h.round(&m)
			pair |= (uint64(uint16(m.y)) | uint64(uint16(m.x))<<16) << (32 * i & 63)
			if i == 0 {
				first = m
			}
		}
	}
	s.put(pair, weight)
	return first, true
}

// findMVs collects candidates for the vectors of the block at the current
// position. It returns their number and the context for the prediction mode.
func (t *tile) findMVs(ref [2]int8, bs int, edges uint8) (int, int) {
	d := t.d
	dim := &blockDimensions[bs]
	bw, bh := int(dim[0]), int(dim[1])
	w, h := min(bw, 16, t.x1-t.bx), min(bh, 16, t.y1-t.by)
	st := d.bw
	o := t.by*st + t.bx
	s := &t.stack
	s.n, s.ref, s.global, s.isNew, s.hit = 0, ref, [2]mv{noMV, noMV}, false, false
	var whole [2]mv
	for i, r := range ref {
		if r > 0 {
			whole[i] = d.globalMV(r, t.bx, t.by, bw, bh)
			if d.h.global[r-1].typ > warpMove {
				s.global[i] = whole[i]
			}
		}
	}

	maxRows, rows, maxCols, cols := 0, -1, 0, -1
	stepW, stepH := 1+3*b2i(bw >= 16), 1+3*b2i(bh >= 16)
	if t.by > t.y0 {
		maxRows = min((t.by-t.y0+1)>>1, 2+b2i(bh > 1))
		rows = s.line(d.grid, o-st, 1, 0, bw, w, maxRows, stepW)
	}
	inRows := s.hit
	s.hit = false
	if t.bx > t.x0 {
		maxCols = min((t.bx-t.x0+1)>>1, 2+b2i(bw > 1))
		cols = s.line(d.grid, o-1, st, 1, bh, h, maxCols, stepH)
	}
	inCols := s.hit
	s.hit = false
	if rows >= 0 && edges&hasTR444 != 0 && max(bw, bh) <= 16 && t.bx+bw < t.x1 {
		s.add(&d.grid[o-st+bw], 4)
	}
	inRows = inRows || s.hit
	s.hit = false
	isNew := s.isNew
	near := b2i(inRows) + b2i(inCols)
	nearest := s.n
	for i := range nearest {
		s.c[i].weight += 640
	}

	globalCtx := b2i(d.h.refMVs)
	if d.motion.project != nil {
		globalCtx = t.findTemporal(bw, bh, w, h, whole[0], globalCtx)
	}

	if rows >= 0 && cols >= 0 {
		s.add(&d.grid[o-st-1], 4)
	}
	inRows = inRows || s.hit
	for n := 2; n <= 3; n++ {
		if rows >= 0 && n > rows && n <= maxRows {
			s.hit = false
			y, x := (t.by-2*n+1)|1, t.bx|1
			rows += s.line(d.grid, y*st+x, 1, 0, bw, min(w, d.bw-x), 1+maxRows-n, max(2, stepW))
			inRows = inRows || s.hit
		}
		if cols >= 0 && n > cols && n <= maxCols {
			s.hit = false
			y, x := t.by|1, (t.bx-2*n+1)|1
			cols += s.line(d.grid, y*st+x, st, 1, bh, min(h, d.bh-y), 1+maxCols-n, max(2, stepH))
			inCols = inCols || s.hit
		}
	}
	s.sort(0, nearest)
	s.sort(nearest, s.n)

	all := b2i(inRows) + b2i(inCols)
	var refCtx, newCtx int
	switch near {
	case 0:
		refCtx, newCtx = min(2, all), b2i(all > 0)
	case 1:
		refCtx, newCtx = min(all*3, 4), 3-b2i(isNew)
	default:
		refCtx, newCtx = 5, 5-b2i(isNew)
	}
	ctx := refCtx<<4 | globalCtx<<3 | newCtx
	if ref[1] > 0 {
		ctx = [3]int{min(newCtx, 1), 1 + min(newCtx, 3), clip(3+newCtx, 4, 7)}[refCtx>>1]
	}

	if s.n < 2 && ref[0] > 0 {
		// Vectors for other references are better than none.
		var list [32]*refBlock
		k, n := 0, min(w, h)
		if rows >= 0 {
			for x := 0; x < n; k++ {
				b := &d.grid[o-st+x]
				list[k&31] = b
				x += int(blockDimensions[b.bs][0])
			}
		}
		if cols >= 0 {
			for y := 0; y < n; k++ {
				b := &d.grid[o-1+y*st]
				list[k&31] = b
				y += int(blockDimensions[b.bs][1])
			}
		}
		if ref[1] > 0 {
			s.extendPair(d, list[:k], &whole)
		} else {
			s.extend(d, list[:k])
		}
	}

	left, right := -(t.bx+bw+4)*32, (d.bw-t.bx+4)*32
	top, bottom := -(t.by+bh+4)*32, (d.bh-t.by+4)*32
	for i := range s.n {
		for k := range 1 + b2i(ref[1] > 0) {
			m := &s.c[i].mv[k]
			m.x, m.y = int16(clip(int(m.x), left, right)), int16(clip(int(m.y), top, bottom))
		}
	}
	for i := s.n; i < 2; i++ {
		s.c[i].mv = [2]mv{whole[0]}
	}
	return s.n, ctx
}

// extend adds the vectors of other references.
func (s *mvStack) extend(d *job, near []*refBlock) {
	after := &d.motion.after
	for _, b := range near {
		for i, r := range b.ref {
			if r <= 0 {
				break
			}
			m := b.mv[i]
			if after[r] != after[s.ref[0]] {
				m = m.neg()
			}
			if s.n == 0 || s.c[0].mv[0] != m && (s.n < 2 || s.c[1].mv[0] != m) {
				s.c[s.n] = mvCandidate{[2]mv{m}, 2}
				s.n++
			}
		}
		if s.n >= 2 {
			return
		}
	}
}

// extendPair makes pairs of vectors out of those for other references.
func (s *mvStack) extendPair(d *job, near []*refBlock, whole *[2]mv) {
	var same, other [2][2]mv
	var ns, no [2]int
	for _, b := range near {
		for i, r := range b.ref {
			if r <= 0 {
				break
			}
			m := b.mv[i]
			for k, want := range s.ref {
				if r == want {
					if ns[k] < 2 {
						same[k][ns[k]] = m
						ns[k]++
					}
				} else if no[k] < 2 {
					v := m
					if d.motion.after[r] != d.motion.after[want] {
						v = m.neg()
					}
					other[k][no[k]] = v
					no[k]++
				}
			}
		}
	}
	for k := range same {
		n := ns[k]
		n += copy(same[k][n:], other[k][:no[k]])
		for ; n < 2; n++ {
			same[k][n] = whole[k]
		}
	}
	pairs := [2][2]mv{{same[0][0], same[1][0]}, {same[0][1], same[1][1]}}
	if s.n == 1 {
		i := b2i(s.c[0].mv == pairs[0])
		s.c[1] = mvCandidate{pairs[i], 2}
	} else {
		s.c[0], s.c[1] = mvCandidate{pairs[0], 2}, mvCandidate{pairs[1], 2}
	}
	s.n = 2
}

// findTemporal collects the motion of other frames at and around a block.
func (t *tile) findTemporal(bw, bh, w, h int, whole mv, ctx int) int {
	d, s := t.d, &t.stack
	st := d.bw >> 1
	by, bx := t.by>>1, t.bx>>1
	o := by*st + bx
	stepW, stepH := 1+b2i(bw >= 16), 1+b2i(bh >= 16)
	endX := min((w+1)>>1, 8)
	for y := 0; y < min((h+1)>>1, 8); y += stepH {
		row := d.motion.project[o+y*st:][:endX]
		for x := 0; x < endX; x += stepW {
			b := row[x]
			// Neighbors often move alike.
			n := 1
			for x+stepW < endX && row[x+stepW] == b {
				x += stepW
				n++
			}
			m, ok := s.addTemporal(d, &b, 2*n)
			if ok && y == 0 && x == (n-1)*stepW {
				ctx = b2i(abs(int(m.x)-int(whole.x))|abs(int(m.y)-int(whole.y)) >= 16)
			}
		}
	}
	if min(bw, bh) < 2 || max(bw, bh) >= 16 {
		return ctx
	}
	// Three more below and to the right, if they are in the same 64x64.
	bh8, bw8 := bh>>1, bw>>1
	at := d.motion.project
	bottom, right := min(t.y1>>1, by&^7+8), min(t.x1>>1, bx&^7+8)
	below := by+bh8 < bottom
	if below && bx-1 >= max(t.x0>>1, bx&^7) {
		s.addTemporal(d, &at[o+bh8*st-1], 2)
	}
	if bx+bw8 < right {
		if below {
			s.addTemporal(d, &at[o+bh8*st+bw8], 2)
		}
		if by+bh8-1 < bottom {
			s.addTemporal(d, &at[o+(bh8-1)*st+bw8], 2)
		}
	}
	return ctx
}

// difference reads one component of the difference to a predicted vector.
// precision is -1 for whole samples, 0 for quarters and 1 for eighths.
func (t *tile) difference(c *mvCDF, precision int) int16 {
	s := &t.sym
	neg := s.bool(&c.sign) != 0
	cl := s.symbol(c.classes[:], 10)
	up, fp, hp := 0, 3, 1
	fraction, fine := &c.classNFp, &c.classNHp
	if cl == 0 {
		up = int(s.bool(&c.class0))
		fraction, fine = &c.class0Fp[up], &c.class0Hp
	} else {
		up = 1 << cl
		for i := range cl {
			up |= int(s.bool(&c.classN[i])) << i
		}
	}
	if precision >= 0 {
		fp = s.symbol4(fraction)
		if precision > 0 {
			hp = int(s.bool(fine))
		}
	}
	v := int16(up<<3|fp<<1|hp) + 1
	if neg {
		return -v
	}
	return v
}

func (t *tile) readMV(m *mv, precision int) {
	joint := t.sym.symbol4(&t.cdf.mvJoint)
	if joint&2 != 0 {
		m.y += t.difference(&t.cdf.mvComp[0], precision)
	}
	if joint&1 != 0 {
		m.x += t.difference(&t.cdf.mvComp[1], precision)
	}
}
