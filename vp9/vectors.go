package vp9

import (
	"github.com/notnil/vid/internal/arith"
)

// readMotion reads the references and vectors of a block.
func (t *tile) readMotion() {
	j, b := t.job, t.b
	h := &j.h
	t.readRefs()
	if b.ref[0] <= refIntra {
		t.fail() // a segment that is said to have no reference
		return
	}
	n := 1
	if b.compound() {
		n = 2
	}
	ctx := t.modeContext()
	switch {
	case h.seg.has(b.seg, segSkip):
		b.mode = zeroMV
		if b.size < block8x8 {
			t.fail()
			return
		}
	case b.size >= block8x8:
		b.mode = t.readInterMode(ctx)
	}
	b.filter = h.filter
	if h.filter == switchable {
		ctx := t.filterContext()
		f := readTree(&t.r, filterTree, j.probs.filters[ctx][:])
		t.n.filters[ctx][f]++
		b.filter = uint8(f)
	}
	if b.size >= block8x8 {
		if b.mode == zeroMV {
			return
		}
		for r := range n {
			list, k := t.candidates(b.mode != nearMV, b.ref[r], -1)
			b.mv[r] = t.lower(list[k-1])
		}
		if b.mode == newMV {
			for r := range n {
				b.mv[r] = t.readVector(b.mv[r])
			}
		}
		return
	}
	var best [2]mv
	known := false
	w, d := 1+b2i(b.size == block8x4), 1+b2i(b.size == block4x8)
	for y := 0; y < 2; y += d {
		for x := 0; x < 2; x += w {
			i := 2*y + x
			mode := t.readInterMode(ctx)
			b.modes[i] = mode
			var v [2]mv
			switch mode {
			case nearestMV, nearMV:
				for r := range n {
					v[r] = t.smallCandidate(mode == nearestMV, i, r)
				}
			case newMV:
				if !known {
					known = true
					for r := range n {
						list, _ := t.candidates(true, b.ref[r], -1)
						best[r] = t.lower(list[0])
					}
				}
				for r := range n {
					v[r] = t.readVector(best[r])
				}
			}
			b.mvs[i] = v
			if d == 2 {
				b.mvs[i+2] = v
			}
			if w == 2 {
				b.mvs[i+1] = v
			}
			b.mode = mode
		}
	}
	b.mv = b.mvs[3]
}

func (t *tile) filterContext() int {
	l, a := uint8(noFilter), uint8(noFilter)
	if t.left != nil {
		l = t.left.filter
	}
	if t.above != nil {
		a = t.above.filter
	}
	switch {
	case l == a || a == noFilter:
		return int(l)
	case l == noFilter:
		return int(a)
	}
	return noFilter
}

func (t *tile) fail() {
	t.broken = true
	t.b.motion = motion{ref: [2]int8{refLast, refNone}}
	t.b.mode = zeroMV
	t.b.mvs = [4][2]mv{}
	t.b.filter = 0
	t.b.skip = true
}

func (t *tile) readInterMode(ctx int) uint8 {
	m := readTree(&t.r, interTree, t.job.probs.interModes[ctx][:])
	t.n.interModes[ctx][m]++
	return uint8(nearestMV + m)
}

var modeWeights = [14]uint8{9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 0, 0, 3, 1}

var modeContexts = [19]uint8{2, 3, 4, 1, 3, 9, 0, 9, 9, 5, 5, 9, 5, 9, 9, 9, 9, 9, 6}

func (t *tile) modeContext() int {
	n := uint8(0)
	for _, p := range candidates[t.b.size][:2] {
		if c := t.neighbor(p); c != nil {
			n += modeWeights[c.mode]
		}
	}
	return int(modeContexts[n])
}

// neighbor returns a block near the current one, or nil if it is outside.
func (t *tile) neighbor(p [2]int8) *block {
	j := t.job
	y, x := t.y+int(p[0]), t.x+int(p[1])
	if y < 0 || y >= j.rows || x < t.x0 || x >= t.x1 {
		return nil
	}
	return &j.blocks[j.grid[y*j.cols+x]]
}

func small(v mv) bool { return v.y < 64 && v.y > -64 && v.x < 64 && v.x > -64 }

// lower takes the last bit from vectors that must not have it.
func (t *tile) lower(v mv) mv {
	if t.job.h.fine && small(v) {
		return v
	}
	// Towards zero.
	v.y = (v.y - v.y>>15) &^ 1
	v.x = (v.x - v.x>>15) &^ 1
	return v
}

type vectorList struct {
	v     [2]mv
	n     int
	early bool // the first is enough
}

// add adds a vector unless it is there, and reports if the list is complete.
func (l *vectorList) add(v mv) bool {
	switch {
	case l.n == 0:
		l.v[0], l.n = v, 1
		return l.early
	case v != l.v[0]:
		l.v[1], l.n = v, 2
		return true
	}
	return false
}

// candidates collects vectors from around the block and from the picture
// before. For a 4x4 block inside, it is the index of that, otherwise -1. The
// result has one vector if early is set, and two otherwise.
func (t *tile) candidates(early bool, ref int8, inside int) ([2]mv, int) {
	l := vectorList{early: early}
	t.collect(&l, ref, inside)
	n := 2
	if early {
		n = 1
	}
	if l.n > n {
		n = l.n
	}
	const border = 16 << 3
	for i := range n {
		v := &l.v[i]
		v.y = int16(min(max(int(v.y), t.top-border), t.bottom+border))
		v.x = int16(min(max(int(v.x), t.start-border), t.end+border))
	}
	return l.v, n
}

func (t *tile) collect(l *vectorList, ref int8, inside int) {
	j := t.job
	var near [8]*block
	found := false
	for i, p := range &candidates[t.b.size] {
		c := t.neighbor(p)
		if c == nil {
			continue
		}
		near[i], found = c, true
		which := 0
		if c.ref[0] != ref {
			if c.ref[1] != ref {
				continue
			}
			which = 1
		}
		v := c.mv[which]
		if inside >= 0 && i < 2 && c.size < block8x8 {
			// The nearest 4x4 block.
			k := [4][2]uint8{{1, 2}, {1, 3}, {3, 2}, {3, 3}}[inside][b2i(p[1] == 0)]
			v = c.mvs[k][which]
		}
		if l.add(v) {
			return
		}
	}
	var last *motion
	if j.lastMotion != nil {
		last = &j.lastMotion[t.y*j.cols+t.x]
		if last.ref[0] == ref {
			if l.add(last.mv[0]) {
				return
			}
		} else if last.ref[1] == ref {
			if l.add(last.mv[1]) {
				return
			}
		}
	}
	bias := &j.h.bias
	turn := func(v mv, from int8) mv {
		if bias[from] != bias[ref] {
			return mv{-v.y, -v.x}
		}
		return v
	}
	others := func(m *motion) bool {
		if m.ref[0] <= refIntra {
			return false
		}
		if m.ref[0] != ref && l.add(turn(m.mv[0], m.ref[0])) {
			return true
		}
		return m.ref[1] > refIntra && m.ref[1] != ref && m.mv[1] != m.mv[0] && l.add(turn(m.mv[1], m.ref[1]))
	}
	if found {
		for _, c := range near {
			if c != nil && others(&c.motion) {
				return
			}
		}
	}
	if last != nil {
		others(last)
	}
}

// smallCandidate returns the vector of a 4x4 block that is taken over.
func (t *tile) smallCandidate(nearest bool, i, r int) mv {
	b := t.b
	if i == 0 {
		l, n := t.candidates(nearest, b.ref[r], 0)
		return l[n-1]
	}
	v := &b.mvs
	first := v[0][r]
	if i == 3 {
		first = v[2][r]
	}
	if nearest {
		return first
	}
	if i == 3 {
		if v[1][r] != first {
			return v[1][r]
		}
		if v[0][r] != first {
			return v[0][r]
		}
	}
	l, _ := t.candidates(false, b.ref[r], i)
	for _, c := range l {
		if c != first {
			return c
		}
	}
	return mv{}
}

// readVector reads the difference to a vector.
func (t *tile) readVector(v mv) mv {
	p := &t.job.probs
	joint := readTree(&t.r, jointTree, p.joints[:])
	t.n.joints[joint]++
	fine := t.job.h.fine && small(v)
	if joint&2 != 0 {
		v.y += readComponent(&t.r, &p.mv[0], &t.n.mv[0], fine)
	}
	if joint&1 != 0 {
		v.x += readComponent(&t.r, &p.mv[1], &t.n.mv[1], fine)
	}
	const limit = 1 << 14
	if v.y <= -limit || v.y >= limit-1 || v.x <= -limit || v.x >= limit-1 {
		t.broken = true
		return mv{}
	}
	return v
}

func readComponent(r *arith.Reader, p *component, n *componentCounts, fine bool) int16 {
	sign := r.Bit(p.sign)
	class := readTree(r, classTree, p.classes[:])
	n.sign[b2i(sign)]++
	n.classes[class]++
	v, whole, part, eighth := 0, 0, 0, 1
	if class == 0 {
		whole = b2i(r.Bit(p.low))
		n.low[whole]++
		part = readTree(r, fractionTree, p.lowPart[whole][:])
		n.lowPart[whole][part]++
		if fine {
			eighth = b2i(r.Bit(p.lowEight))
		}
		n.lowEight[eighth]++
	} else {
		for i := range class {
			bit := b2i(r.Bit(p.bits[i]))
			n.bits[i][bit]++
			whole |= bit << i
		}
		v = 2 << (class + 2)
		part = readTree(r, fractionTree, p.part[:])
		n.part[part]++
		if fine {
			eighth = b2i(r.Bit(p.eighth))
		}
		n.eighth[eighth]++
	}
	v += whole<<3 + part<<1 + eighth + 1
	if sign {
		return int16(-v)
	}
	return int16(v)
}
