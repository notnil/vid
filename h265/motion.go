package h265

import "math/bits"

var bothUnused = [2]int8{-1, -1}

// predictionUnit reads how a block is predicted and does it.
func (w *worker) predictionUnit(x, y, pw, ph, part int, merged bool) bool {
	h := w.s.header
	m := &w.unit
	if merged {
		idx := 0
		if h.merge > 1 && w.bin(ctxMergeIdx) != 0 {
			idx = 1
			for idx < h.merge-1 && w.bypass() != 0 {
				idx++
			}
		}
		*m = w.merge(x, y, pw, ph, part, idx)
	} else {
		*m = w.vectors(x, y, pw, ph)
	}
	if int(m.ref[0]) >= h.refs[0] || int(m.ref[1]) >= h.refs[1] || m.ref == bothUnused {
		return false
	}
	fill(w.motion, w.w4, x>>2, y>>2, pw>>2, ph>>2, *m)
	w.rec.inter(w, x, y, pw, ph, m)
	return true
}

// vectors reads references and motion vectors.
func (w *worker) vectors(x, y, pw, ph int) (m motion) {
	h := w.s.header
	use := uint(1)
	if h.kind == sliceB {
		depth := w.sps.ctb - w.cuLog
		switch {
		case pw+ph != 12 && w.bin(ctxInterPred+depth) != 0:
			use = 3
		case w.bin(ctxInterPred+4) != 0:
			use = 2
		}
	}
	m.ref = bothUnused
	var diff [2]mv
	var second [2]bool // the vector prediction to take
	for l := range 2 {
		if use>>l&1 == 0 {
			continue
		}
		m.ref[l] = int8(w.refIndex(h.refs[l]))
		if l == 0 || !h.zeroL1 || use != 3 {
			diff[l] = w.difference()
		}
		second[l] = w.bin(ctxPredictor) != 0
	}
	for l := range 2 {
		if m.ref[l] >= 0 {
			p := w.predictVector(x, y, pw, ph, l, int(m.ref[l]), second[l])
			m.mv[l] = mv{p.x + diff[l].x, p.y + diff[l].y}
		}
	}
	return m
}

func (w *worker) refIndex(n int) int {
	i := 0
	for i < n-1 && i < 2 {
		if w.bin(ctxRefIdx+i) == 0 {
			return i
		}
		i++
	}
	for i < n-1 && w.bypass() != 0 {
		i++
	}
	return i
}

func (w *worker) difference() mv {
	x0, y0 := w.bin(ctxDiffer0) != 0, w.bin(ctxDiffer0) != 0
	x1 := x0 && w.bin(ctxDiffer1) != 0
	y1 := y0 && w.bin(ctxDiffer1) != 0
	part := func(some, more bool) int16 {
		if !some {
			return 0
		}
		v := 1
		if more {
			k := 1
			v = 2
			for k < 31 && w.bypass() != 0 {
				v += 1 << k
				k++
			}
			v += int(w.bypassBits(k))
		}
		if w.bypass() != 0 {
			v = -v
		}
		return int16(v)
	}
	x := part(x0, x1)
	return mv{x, part(y0, y1)}
}

// neighbor returns the motion at (nx, ny) if the block at (x, y) may use it.
func (w *worker) neighbor(x, y, nx, ny int) *motion {
	if nx >= w.cuX && ny >= w.cuY && nx < w.cuX+1<<w.cuLog && ny < w.cuY+1<<w.cuLog {
		// Parts of the same unit are there, except for the third of four when
		// the second asks.
		if middle := w.cuY + 1<<w.cuLog/2; w.part == partNxN && nx < x && y < middle && ny >= middle {
			return nil
		}
	} else if !w.usable(x, y, nx, ny) {
		return nil
	}
	at := ny>>2*w.w4 + nx>>2
	if w.flags[at]&isIntra != 0 {
		return nil
	}
	return &w.motion[at]
}

// merge returns candidate number want of the ones that a block may copy.
func (w *worker) merge(x, y, pw, ph, part, want int) motion {
	h := w.s.header
	n := w.candidates(x, y, pw, ph, part, want)
	m := motion{ref: [2]int8{0, -1}}
	if want < n {
		m = w.merged[want]
	} else {
		// What is left stays in place, with one reference after the other.
		refs := h.refs[0]
		if h.kind == sliceB {
			refs = min(refs, h.refs[1])
			m.ref[1] = 0
		}
		if r := want - n; r < refs {
			m.ref[0] = int8(r)
			if h.kind == sliceB {
				m.ref[1] = int8(r)
			}
		}
	}
	if pw+ph == 12 && m.ref[0] >= 0 && m.ref[1] >= 0 { // too small for two
		m.ref[1], m.mv[1] = -1, mv{}
	}
	return m
}

// candidates fills w.merged with the motion of blocks nearby and returns their
// number. It stops after number want.
func (w *worker) candidates(x, y, pw, ph, part, want int) int {
	h := w.s.header
	level := uint(w.pps.mergeLevel)
	shape := w.part
	if level > 2 && w.cuLog == 3 {
		// All parts of a small unit share the candidates.
		x, y, pw, ph, part, shape = w.cuX, w.cuY, 8, 8, 0, part2Nx2N
	}
	// Blocks of one region do not depend on each other.
	near := func(nx, ny int) *motion {
		if x>>level == nx>>level && y>>level == ny>>level {
			return nil
		}
		return w.neighbor(x, y, nx, ny)
	}
	list := &w.merged
	n := 0
	var a1, b1 *motion
	if part != 1 || shape != partNx2N && shape != partnLx2N && shape != partnRx2N {
		if a1 = near(x-1, y+ph-1); a1 != nil {
			list[n] = *a1
			n++
			if want == 0 {
				return n
			}
		}
	}
	if part != 1 || shape != part2NxN && shape != part2NxnU && shape != part2NxnD {
		if b1 = near(x+pw-1, y-1); b1 != nil && (a1 == nil || *a1 != *b1) {
			list[n] = *b1
			n++
		}
	}
	if b0 := near(x+pw, y-1); b0 != nil && (b1 == nil || *b1 != *b0) {
		list[n] = *b0
		n++
	}
	if a0 := near(x-1, y+ph); a0 != nil && (a1 == nil || *a1 != *a0) {
		list[n] = *a0
		n++
	}
	if n < 4 {
		if b2 := near(x-1, y-1); b2 != nil && (a1 == nil || *a1 != *b2) && (b1 == nil || *b1 != *b2) {
			list[n] = *b2
			n++
		}
	}
	if want < n {
		return n
	}
	if n < h.merge && h.temporal {
		m := motion{ref: bothUnused}
		if v, ok := w.temporalVector(x, y, pw, ph, 0, 0); ok {
			m.mv[0], m.ref[0] = v, 0
		}
		if h.kind == sliceB {
			if v, ok := w.temporalVector(x, y, pw, ph, 1, 0); ok {
				m.mv[1], m.ref[1] = v, 0
			}
		}
		if m.ref != bothUnused {
			list[n] = m
			n++
		}
	}
	if want < n {
		return n
	}
	if h.kind == sliceB && n > 1 && n < h.merge {
		// Mix the first list of one with the second of another.
		have := n
		for k := 0; k < have*(have-1) && n < h.merge; k++ {
			a, b := &list[mixes[k][0]], &list[mixes[k][1]]
			r0, r1 := a.ref[0], b.ref[1]
			if r0 < 0 || r1 < 0 || h.ids[0][r0&31] == h.ids[1][r1&31] && a.mv[0] == b.mv[1] {
				continue
			}
			list[n] = motion{mv: [2]mv{a.mv[0], b.mv[1]}, ref: [2]int8{r0, r1}}
			n++
			if want < n {
				return n
			}
		}
	}
	return n
}

var mixes = [12][2]uint8{{0, 1}, {1, 0}, {0, 2}, {2, 0}, {1, 2}, {2, 1}, {0, 3}, {3, 0}, {1, 3}, {3, 1}, {2, 3}, {3, 2}}

// scaleVector stretches a vector over the distance to another picture.
func scaleVector(v mv, from, to int32) mv {
	td, tb := min(max(from, -128), 127), min(max(to, -128), 127)
	if td == 0 {
		return v
	}
	half := td / 2
	if half < 0 {
		half = -half
	}
	tx := (16384 + half) / td
	f := min(max((tb*tx+32)>>6, -4096), 4095)
	scale := func(c int16) int16 {
		p := f * int32(c)
		if p < 0 {
			p = -((-p + 127) >> 8)
		} else {
			p = (p + 127) >> 8
		}
		return int16(min(max(p, -32768), 32767))
	}
	return mv{scale(v.x), scale(v.y)}
}

// temporalVector predicts a vector for reference ref of list l from another
// picture.
func (w *worker) temporalVector(x, y, pw, ph, l, ref int) (mv, bool) {
	s := w.sps
	col := w.s.lists[w.s.colList][w.s.colIdx]
	if col == nil {
		return mv{}, false
	}
	col.Wait(max(min((y>>s.ctb+1)<<s.ctb, s.h)-8, 1))
	bx, by := x+pw, y+ph
	if y>>s.ctb == by>>s.ctb && by < s.h && bx < s.w {
		if v, ok := w.vectorFrom(col, bx, by, l, ref); ok {
			return v, true
		}
	}
	return w.vectorFrom(col, x+pw/2, y+ph/2, l, ref)
}

func (w *worker) vectorFrom(col *picture, x, y, l, ref int) (mv, bool) {
	h := w.s.header
	k := &col.motion[y>>4*((w.sps.w+15)>>4)+x>>4]
	from := l
	switch k.lists {
	case 0:
		return mv{}, false
	case 1:
		from = 0
	case 2:
		from = 1
	default:
		if h.backward {
			from = 1 - h.colList
		}
	}
	long := h.longTerm[l][ref&15]
	if long != (k.long>>from&1 != 0) {
		return mv{}, false
	}
	v := k.mv[from]
	was, is := col.poc-k.poc[from], h.poc-h.pocs[l][ref&15]
	if long || was == is {
		return v, true
	}
	return scaleVector(v, was, is), true
}

// predictVector returns the first or second prediction of a vector for
// reference ref of list l.
func (w *worker) predictVector(x, y, pw, ph, l, ref int, second bool) mv {
	p, n := w.nearVectors(x, y, pw, ph, l, ref)
	if i := int(b2u(second)); i < n {
		return p[i]
	} else if i == n && w.s.temporal {
		if v, ok := w.temporalVector(x, y, pw, ph, l, ref); ok {
			return v
		}
	}
	return mv{}
}

// nearVectors returns the predictions that come from blocks nearby and their
// number.
func (w *worker) nearVectors(x, y, pw, ph, l, ref int) (p [2]mv, n int) {
	h := w.s.header
	id, poc, long := h.ids[l][ref&31], h.pocs[l][ref&15], h.longTerm[l][ref&15]
	// same finds a vector to the same reference.
	same := func(m *motion) (mv, bool) {
		for _, k := range [2]int{l, 1 - l} {
			if h.ids[k][m.ref[k]&31] == id {
				return m.mv[k], true
			}
		}
		return mv{}, false
	}
	// scaled takes a vector to any reference.
	scaled := func(m *motion) (mv, bool) {
		for _, k := range [2]int{l, 1 - l} {
			r := m.ref[k]
			if r < 0 || h.longTerm[k][r&15] != long {
				continue
			}
			if long || h.ids[k][r&31] == id {
				return m.mv[k], true
			}
			return scaleVector(m.mv[k], h.poc-h.pocs[k][r&15], h.poc-poc), true
		}
		return mv{}, false
	}
	left := [2]*motion{w.neighbor(x, y, x-1, y+ph), w.neighbor(x, y, x-1, y+ph-1)}
	above := [3]*motion{w.neighbor(x, y, x+pw, y-1), w.neighbor(x, y, x+pw-1, y-1), w.neighbor(x, y, x-1, y-1)}
	var a, b mv
	var hasA, hasB bool
	for _, m := range left {
		if m != nil && !hasA {
			a, hasA = same(m)
		}
	}
	for _, m := range left {
		if m != nil && !hasA {
			a, hasA = scaled(m)
		}
	}
	for _, m := range above {
		if m != nil && !hasB {
			b, hasB = same(m)
		}
	}
	if left[0] == nil && left[1] == nil {
		if hasB {
			a, hasA = b, true
		}
		hasB = false
		for _, m := range above {
			if m != nil && !hasB {
				b, hasB = scaled(m)
			}
		}
	}
	if hasA {
		p[0], n = a, 1
	}
	if hasB && (!hasA || a != b) {
		p[n] = b
		n++
	}
	return p, n
}

// ceilLog2 is the number of bits that tell n values apart.
func ceilLog2(n int) int { return bits.Len(uint(n - 1)) }
