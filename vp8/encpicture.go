package vp8

import (
	"math"
	"sync"
	"sync/atomic"

	"github.com/notnil/vid/internal/look"
	"github.com/notnil/vid/internal/par"
)

// encPicture is the picture that is being encoded.
type encPicture struct {
	src      *look.Frame
	h        header
	cur      *surface
	refs     [4]*surface // nil where there is nothing new
	mbw, mbh int
	segs     []uint8 // the segments of the macroblocks
	quants   [4]int
	count    int // of segments
	scales   [4]*scaling

	// grid has a row above the picture and a column to the left.
	grid  []macroblock
	rows  []encRow
	topNZ [][9]uint8
	topM  [][4]uint8
}

// encRow is a row of macroblocks. Its gate counts those that are done.
type encRow struct {
	par.Gate
	tokens tape
}

// row returns a row of the grid, with the macroblock to the left of the
// picture in front.
func (p *encPicture) row(y int) []macroblock {
	return p.grid[(y+1)*(p.mbw+1):][:p.mbw+1]
}

// stepIndex returns the quantizer whose step is closest to that of a
// quantizer of H.264.
func stepIndex(qp float64) int {
	want := 1.25 * math.Exp2(qp/6)
	for i, s := range acSteps[1:] {
		if float64(s) > want {
			if float64(s)*float64(acSteps[i]) > want*want {
				return i
			}
			return i + 1
		}
	}
	return len(acSteps) - 1
}

// segment sorts the macroblocks into up to four groups by quantizer.
func (p *encPicture) segment(qps []int8, most int) {
	var hist [64]int
	for _, q := range qps {
		hist[q&63]++
	}
	lo, hi := 0, 63
	for hist[lo] == 0 {
		lo++
	}
	for hist[hi] == 0 {
		hi--
	}
	k := min(hi-lo+1, most)
	var mean [4]float64
	for i := range k {
		mean[i] = float64(lo) + (float64(i)+0.5)*float64(hi-lo+1)/float64(k) - 0.5
	}
	var of [64]uint8
	for range 10 {
		var sum, n [4]float64
		for q := lo; q <= hi; q++ {
			near := 0
			for i := range k {
				if math.Abs(float64(q)-mean[i]) < math.Abs(float64(q)-mean[near]) {
					near = i
				}
			}
			of[q] = uint8(near)
			sum[near] += float64(q * hist[q])
			n[near] += float64(hist[q])
		}
		for i := range k {
			if n[i] > 0 {
				mean[i] = sum[i] / n[i]
			}
		}
	}
	p.count = k
	p.segs = resize(p.segs, len(qps))
	for i, q := range qps {
		p.segs[i] = of[q&63]
	}
	for i := range p.quants {
		p.quants[i] = stepIndex(mean[min(i, k-1)])
	}
}

// prepare sets up what the search needs, once the header has the references.
func (e *Encoder) prepare(qps []int8) {
	p := e.pic
	h := &p.h
	p.segment(qps, e.segments)
	h.seg = segments{on: p.count > 1, update: p.count > 1, quant: p.quants}
	for i := range h.quants {
		h.quants[i] = newQuant(p.quants[i], 0, 0, 0, 0, 0)
		p.scales[i] = newScaling(&h.quants[i])
		round := float32(0.3)
		if h.key {
			round = 0.36
		}
		for _, q := range [3]*quantizer{&p.scales[i].y1, &p.scales[i].y2, &p.scales[i].uv} {
			q.round = round
		}
	}
	e.price.tokens(&h.probs.tokens)
	if !h.key {
		e.price.vectors(&h.probs.vectors)
	}
	p.grid = resize(p.grid, (p.mbw+1)*(p.mbh+1))
	p.topNZ = resize(p.topNZ, p.mbw)
	p.topM = resize(p.topM, p.mbw)
	if len(p.rows) != p.mbh {
		p.rows = make([]encRow, p.mbh)
	}
	for i := range p.rows {
		p.rows[i].Open()
		p.rows[i].tokens = p.rows[i].tokens[:0]
	}
}

// search codes all macroblocks. Each row follows two blocks behind the one
// above.
func (e *Encoder) search() {
	p := e.pic
	var next atomic.Int32
	work := func(x *encWorker) {
		x.h, x.mbw, x.mbh, x.filters = &p.h, p.mbw, p.mbh, &sixTap
		for ref, s := range p.refs {
			x.worker.refs[ref] = nil
			if s != nil {
				x.worker.refs[ref] = &s.picture
			}
		}
		for {
			y := int(next.Add(1)) - 1
			if y >= p.mbh {
				return
			}
			x.leftNZ, x.leftM = [9]uint8{}, [4]uint8{}
			for mx := range p.mbw {
				if y > 0 {
					p.rows[y-1].Wait(min(mx+2, p.mbw))
				}
				x.macroblock(mx, y)
				p.rows[y].Advance(mx + 1)
			}
		}
	}
	e.each(min(p.mbh, (p.mbw+1)/2), work)
}

// each runs fn on all workers, or on n if that is less.
func (e *Encoder) each(n int, fn func(x *encWorker)) {
	n = min(n, len(e.workers))
	var wg sync.WaitGroup
	for _, x := range e.workers[1:n] {
		wg.Go(func() { fn(x) })
	}
	fn(e.workers[0])
	wg.Wait()
}

// assign gives macroblocks without coefficients the most common segment, as
// the quantizer does not matter for them.
func (p *encPicture) assign() {
	if p.count == 1 {
		return
	}
	var n [4]int
	for y := range p.mbh {
		for _, mb := range p.row(y)[1:] {
			if !mb.skip {
				n[mb.seg]++
			}
		}
	}
	top := uint8(0)
	for i := range n {
		if n[i] > n[top] {
			top = uint8(i)
		}
	}
	for y := range p.mbh {
		row := p.row(y)[1:]
		for i := range row {
			if row[i].skip {
				row[i].seg = top
			}
		}
	}
}

// kind returns the kind of mode of a macroblock for the loop filter.
func (m *macroblock) kind() int {
	switch {
	case m.ref == refIntra:
		if m.y == predB {
			return kindBlocks
		}
		return kindZero
	case m.split:
		return kindSplit
	case m.mv == (mv{}):
		return kindZero
	}
	return kindMotion
}

func (p *encPicture) setFilters(row []macroblock) {
	for i := range row {
		mb := &row[i]
		mb.filter = p.h.filters[mb.seg][mb.ref][mb.kind()]
		mb.filter.inner = mb.filter.inner || mb.nz != 0
	}
}

// filterLevel sets the strength of the filter for all segments, relative to
// their quantizers.
func (p *encPicture) filterLevel(level int) {
	h := &p.h
	h.level = level
	for i := range h.seg.filter {
		h.seg.filter[i] = min(max(level, 0), 63)
	}
	h.filterParams()
}

// chooseFilter finds the strength of the loop filter that brings the picture
// closest to the source, on some of the rows.
func (e *Encoder) chooseFilter() {
	p := e.pic
	q := 0.0
	for _, i := range p.segs {
		q += float64(p.h.quants[i].y1[1])
	}
	q /= float64(len(p.segs))
	guess := int(min(q*0.35, 63))
	if !p.h.key && e.lastLevel >= 0 {
		guess = e.lastLevel
	}
	if !e.tune.filter {
		p.filterLevel(int(min(q*0.35, 63)))
		return
	}
	var known [64]int64
	stride := p.cur.stride[0]
	step := max(1, p.mbh/8)
	var rows []int
	for y := step / 2; y < p.mbh; y += step {
		rows = append(rows, y)
	}
	try := func(level int) int64 {
		if level < 0 || level > 63 {
			return math.MaxInt64
		}
		if known[level] > 0 {
			return known[level] - 1
		}
		p.filterLevel(level)
		var total atomic.Int64
		var next atomic.Int32
		e.each(len(rows), func(x *encWorker) {
			for {
				i := int(next.Add(1)) - 1
				if i >= len(rows) {
					return
				}
				y := rows[i]
				row := p.row(y)[1:]
				p.setFilters(row)
				above := min(y, 1) * 8
				from := (16*y - above) * stride
				x.band = append(x.band[:0], p.cur.pix[0][from:(16*y+16)*stride+margin-16]...)
				if level > 0 {
					filterLuma(x.band, above*stride, stride, row, y > 0, false)
				}
				w := 16 * p.mbw
				for mx := 0; mx < w; mx += 16 {
					o := (above/2)*stride + mx
					total.Add(int64(x.k.SSE(x.band[o:], stride, p.src.Y[(16*y-above/2)*w+mx:], w, 16, 8+above/2)))
				}
			}
		})
		known[level] = total.Load() + 1
		return known[level] - 1
	}
	at, low := guess, try(guess)
	for d := 8; d > 0; d /= 2 {
		for moved := true; moved; {
			moved = false
			for _, l := range [2]int{at - d, at + d} {
				if s := try(l); s < low {
					at, low, moved = l, s, true
				}
			}
		}
	}
	e.lastLevel = at
	p.filterLevel(at)
}

// complete filters the picture and prepares it for use as a reference.
func (e *Encoder) complete(refer bool) {
	p := e.pic
	s := p.cur
	if p.h.level > 0 {
		// A row changes samples of the one above, so each waits for it.
		var gates []par.Gate
		if len(e.gates) != p.mbh {
			e.gates = make([]par.Gate, p.mbh)
		}
		gates = e.gates
		for i := range gates {
			gates[i].Open()
		}
		var next atomic.Int32
		e.each(p.mbh, func(x *encWorker) {
			for {
				y := int(next.Add(1)) - 1
				if y >= p.mbh {
					return
				}
				row := p.row(y)[1:]
				p.setFilters(row)
				if y > 0 {
					gates[y-1].Wait(1)
				}
				filterLuma(s.pix[0], 16*y*s.stride[0], s.stride[0], row, y > 0, false)
				filterChroma(s.pix[1], s.pix[2], 8*y*s.stride[1], s.stride[1], row, y > 0)
				gates[y].Advance(1)
			}
		})
	}
	if !refer {
		return
	}
	s.surround()
	bands := func(from, to int, fn func(from, to int)) {
		const n = 32
		count := (to - from + n - 1) / n
		var next atomic.Int32
		e.each(count, func(*encWorker) {
			for {
				i := int(next.Add(1)) - 1
				if i >= count {
					return
				}
				fn(from+i*n, min(from+(i+1)*n, to))
			}
		})
	}
	bands(-reach-2, s.h+reach+4, s.half)
	bands(-reach, s.h+reach, s.both)
	s.finish()
}

// write puts the frame together.
// It returns nil if the modes do not fit into the first partition.
func (e *Encoder) write() []byte {
	p := e.pic
	h := &p.h
	first := &e.modes
	*first = (*first)[:0]
	for y := range p.mbh {
		e.modeRow(y)
	}
	parts := 1
	for parts < 8 && p.mbh >= 16*parts {
		parts *= 2
	}

	// Probabilities of the coefficients.
	n := e.seen.reset(nPlane * nBand * nContext * nProb)
	var mu sync.Mutex
	var next atomic.Int32
	e.each(p.mbh, func(x *encWorker) {
		own := x.seen.reset(len(n))
		for {
			y := int(next.Add(1)) - 1
			if y >= p.mbh {
				break
			}
			p.rows[y].tokens.count(own)
		}
		mu.Lock()
		for i, c := range own {
			n[i][0] += c[0]
			n[i][1] += c[1]
		}
		mu.Unlock()
	})
	flat := e.flat[:0]
	old := h.probs.tokens
	i := 0
	for a := range old {
		for b := range old[a] {
			for c := range old[a][b] {
				for d, was := range old[a][b][c] {
					now := best(n[i])
					u := updateProbs[a][b][c][d]
					if saves(n[i], was, now) <= 8*256+cost1(u)-cost0(u) {
						now = was
					}
					h.probs.tokens[a][b][c][d] = now
					flat = append(flat, now)
					i++
				}
			}
		}
	}

	// The first partition.
	e.flat = flat
	m := e.seen.reset(pCount)
	first.count(m)
	probs := make([]uint8, pCount)
	for i := range probs {
		probs[i] = best(m[i])
	}
	w := &e.first
	w.reset()
	if h.key {
		w.uint(0, 2)
	}
	s := &h.seg
	if w.flag(s.on) {
		w.flag(true)
		w.flag(true)
		w.flag(!s.relative)
		for _, q := range s.quant {
			w.signed(q, 7)
		}
		for _, l := range s.filter {
			w.signed(l, 6)
		}
		for i := range s.probs {
			s.probs[i] = probs[pSegment+i]
			w.flag(true)
			w.uint(int(s.probs[i]), 8)
		}
	}
	w.flag(h.simple)
	w.uint(h.level, 6)
	w.uint(h.sharpness, 3)
	if w.flag(h.useDelta) && w.flag(h.key) {
		for _, t := range [2]*[4]int{&h.refDelta, &h.modeDelta} {
			for _, v := range t {
				w.flag(true)
				w.uint(max(v, -v), 6)
				w.flag(v < 0)
			}
		}
	}
	log := 0
	for 1<<log < parts {
		log++
	}
	w.uint(log, 2)
	w.uint(p.quants[0], 7)
	w.uint(0, 5) // no differences between kinds of coefficients
	if !h.key {
		w.flag(h.refresh[refGolden])
		w.flag(h.refresh[refAlt])
		if !h.refresh[refGolden] {
			w.uint([4]int{refLast: 1, refAlt: 2}[h.copies[refGolden]], 2)
		}
		if !h.refresh[refAlt] {
			w.uint([4]int{refLast: 1, refGolden: 2}[h.copies[refAlt]], 2)
		}
		w.flag(h.flip[refGolden])
		w.flag(h.flip[refAlt])
	}
	w.flag(true) // later frames start from the probabilities of this one
	if !h.key {
		w.flag(h.refresh[refLast])
	}
	for a := range old {
		for b := range old[a] {
			for c := range old[a][b] {
				for d, was := range old[a][b][c] {
					if now := h.probs.tokens[a][b][c][d]; w.bit(now != was, updateProbs[a][b][c][d]) {
						w.uint(int(now), 8)
					}
				}
			}
		}
	}
	h.skipProb = probs[pSkip]
	w.flag(true)
	w.uint(int(h.skipProb), 8)
	if !h.key {
		h.interProb, h.otherProb, h.altProb = probs[pInter], probs[pOther], probs[pAlt]
		w.uint(int(h.interProb), 8)
		w.uint(int(h.otherProb), 8)
		w.uint(int(h.altProb), 8)
		update := func(p []uint8, at int) {
			gain := -8 * 256 * len(p)
			for i, was := range p {
				gain += saves(m[at+i], was, probs[at+i])
			}
			if w.flag(gain > 0) {
				for i := range p {
					p[i] = probs[at+i]
					w.uint(int(p[i]), 8)
				}
			}
			copy(probs[at:], p)
		}
		update(h.probs.y[:], pLuma)
		update(h.probs.uv[:], pChroma)
		for i := range h.probs.vectors {
			for j := range h.probs.vectors[i] {
				at := pVector + i*mvProbs + j
				was, u := h.probs.vectors[i][j], updateVectors[i][j]
				now := uint8(max(probs[at]&^1, 1))
				if w.bit(saves(m[at], was, now) > 7*256+cost1(u)-cost0(u), u) {
					w.uint(int(now>>1), 7)
					h.probs.vectors[i][j] = now
				}
				probs[at] = h.probs.vectors[i][j]
			}
		}
	}
	first.write(w, probs)
	head := w.finish()
	if len(head) > maxFirst {
		return nil
	}

	// The coefficients.
	var turn atomic.Int32
	e.each(parts, func(*encWorker) {
		for {
			i := int(turn.Add(1)) - 1
			if i >= parts {
				return
			}
			w := &e.parts[i]
			w.reset()
			for y := i; y < p.mbh; y += parts {
				p.rows[y].tokens.write(w, flat)
			}
			w.finish()
		}
	})
	size := 10 + len(head) + 3*parts
	for i := range parts {
		size += len(e.parts[i].buf)
	}
	tag := uint32(len(head))<<5 | uint32(b2u(h.show))<<4 | uint32(b2u(!h.key))
	out := append(make([]byte, 0, size), byte(tag), byte(tag>>8), byte(tag>>16))
	if h.key {
		out = append(out, 0x9D, 0x01, 0x2A, byte(e.o.Width), byte(e.o.Width>>8), byte(e.o.Height), byte(e.o.Height>>8))
	}
	out = append(out, head...)
	for i := range parts - 1 {
		n := len(e.parts[i].buf)
		out = append(out, byte(n), byte(n>>8), byte(n>>16))
	}
	for i := range parts {
		out = append(out, e.parts[i].buf...)
	}
	return out
}

// modeRow records how the macroblocks of a row are predicted.
func (e *Encoder) modeRow(y int) {
	p := e.pic
	h := &p.h
	t := &e.modes
	row, above := p.row(y), p.row(y-1)
	if h.key && y == 0 {
		clear(p.topM)
	}
	var leftM [4]uint8
	for x := range p.mbw {
		mb := &row[x+1]
		if h.seg.on {
			t.bit(mb.seg > 1, pSegment)
			t.bit(mb.seg&1 == 1, pSegment+1+int(mb.seg>>1))
		}
		t.bit(mb.skip, pSkip)
		if h.key {
			if t.fixed(mb.y != predB, 145) {
				if t.fixed(mb.y == predHE || mb.y == predTM, 156) {
					t.fixed(mb.y == predTM, 128)
				} else {
					t.fixed(mb.y == predVE, 163)
				}
				leftM = [4]uint8{mb.y, mb.y, mb.y, mb.y}
				p.topM[x] = leftM
			} else {
				top := &p.topM[x]
				for i, m := range mb.modes {
					putMode(m, &modeProbs[top[i&3]][leftM[i>>2]], t.fixed)
					top[i&3], leftM[i>>2] = m, m
				}
			}
			putChroma(mb.uv, func(b bool, i int) bool { return t.fixed(b, [3]uint8{142, 114, 183}[i]) })
			continue
		}
		if !t.bit(mb.ref != refIntra, pInter) {
			if t.bit(mb.y != predDC, pLuma) {
				if t.bit(mb.y == predTM || mb.y == predB, pLuma+1) {
					if t.bit(mb.y == predB, pLuma+3) {
						for _, m := range mb.modes {
							putMode(m, &interModeProbs, t.fixed)
						}
					}
				} else {
					t.bit(mb.y == predHE, pLuma+2)
				}
			}
			putChroma(mb.uv, func(b bool, i int) bool { return t.bit(b, pChroma+i) })
			continue
		}
		if t.bit(mb.ref != refLast, pOther) {
			t.bit(mb.ref == refAlt, pAlt)
		}
		e.modeVectors(mb, &above[x+1], &row[x], &above[x], x, y)
	}
}

// modeVectors records the vectors of a macroblock.
func (e *Encoder) modeVectors(mb, above, left, corner *macroblock, x, y int) {
	p := e.pic
	t := &e.modes
	near, votes := nearby(above, left, corner, mb.ref, &p.h.flip)
	edge := boundsAt(x, y, p.mbw, p.mbh)
	if !t.fixed(mb.split || mb.mv != (mv{}), motionProbs[votes[0]][0]) {
		return
	}
	if !t.fixed(mb.split || mb.mv != edge.clamp(near[1]), motionProbs[votes[1]][1]) {
		return
	}
	if !t.fixed(mb.split || mb.mv != edge.clamp(near[2]), motionProbs[votes[2]][2]) {
		return
	}
	pred := edge.clamp(near[0])
	vector := func(v mv) {
		for i, d := range [2]int{int(v.y) - int(pred.y), int(v.x) - int(pred.x)} {
			component(d, func(b bool, k int) bool { return t.bit(b, pVector+i*mvProbs+k) })
		}
	}
	if !t.fixed(mb.split, motionProbs[votes[3]][3]) {
		vector(mb.mv)
		return
	}
	if t.fixed(mb.part != 3, 110) && t.fixed(mb.part != 2, 111) {
		t.fixed(mb.part == 1, 150)
	}
	for _, k := range splitFirst[mb.part] {
		l, a := partNeighbors(mb, above, left, int(k))
		c := &partProbs[partContext(l, a)]
		v := mb.mvs[k]
		if t.fixed(v != l, c[0]) && t.fixed(v != a, c[1]) && t.fixed(v != (mv{}), c[2]) {
			vector(v)
		}
	}
}
