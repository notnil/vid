package vp9

// one returns the neighbor that there is if there is only one.
func (t *tile) one() *block {
	if t.above != nil {
		return t.above
	}
	return t.left
}

// readRefs reads which pictures a block refers to.
func (t *tile) readRefs() {
	j, b := t.job, t.b
	if s := &j.h.seg; s.has(b.seg, segRef) {
		b.ref = [2]int8{int8(s.values[b.seg][segRef]), refNone}
		return
	}
	compound := j.refMode == refCompound
	if j.refMode == refSelect {
		ctx := t.compoundContext()
		compound = t.r.Bit(j.probs.compound[ctx])
		t.n.compound[ctx][b2i(compound)]++
	}
	if compound {
		i := b2i(j.h.bias[j.fixedRef])
		ctx := t.compoundRefContext()
		bit := b2i(t.r.Bit(j.probs.compoundRef[ctx]))
		t.n.compoundRef[ctx][bit]++
		b.ref[i], b.ref[i^1] = j.fixedRef, j.otherRefs[bit]
		return
	}
	ctx := t.singleContext()
	first := t.r.Bit(j.probs.single[ctx][0])
	t.n.single[ctx][0][b2i(first)]++
	b.ref = [2]int8{refLast, refNone}
	if first {
		ctx := t.goldContext()
		second := b2i(t.r.Bit(j.probs.single[ctx][1]))
		t.n.single[ctx][1][second]++
		b.ref[0] = refGold + int8(second)
	}
}

func (t *tile) compoundContext() int {
	a, l, fixed := t.above, t.left, t.job.fixedRef
	switch {
	case a != nil && l != nil:
		switch {
		case !a.compound() && !l.compound():
			return b2i(a.ref[0] == fixed) ^ b2i(l.ref[0] == fixed)
		case !a.compound():
			return 2 + b2i(a.ref[0] == fixed || !a.inter())
		case !l.compound():
			return 2 + b2i(l.ref[0] == fixed || !l.inter())
		}
		return 4
	case a != nil || l != nil:
		if n := t.one(); !n.compound() {
			return b2i(n.ref[0] == fixed)
		}
		return 3
	}
	return 1
}

func (t *tile) compoundRefContext() int {
	j, a, l := t.job, t.above, t.left
	fixed, v0, v1 := j.fixedRef, j.otherRefs[0], j.otherRefs[1]
	i := b2i(j.h.bias[fixed]) ^ 1 // of the one that varies
	other := func(b *block) int8 {
		if b.compound() {
			return b.ref[i]
		}
		return b.ref[0]
	}
	switch {
	case a != nil && l != nil:
		switch {
		case !a.inter() && !l.inter():
			return 2
		case !a.inter():
			return 1 + 2*b2i(other(l) != v1)
		case !l.inter():
			return 1 + 2*b2i(other(a) != v1)
		}
		ra, rl := other(a), other(l)
		switch {
		case ra == rl && ra == v1:
			return 0
		case !a.compound() && !l.compound():
			switch {
			case ra == fixed && rl == v0 || rl == fixed && ra == v0:
				return 4
			case ra == rl:
				return 3
			}
			return 1
		case !a.compound() || !l.compound():
			double, single := rl, ra
			if !l.compound() {
				double, single = ra, rl
			}
			switch {
			case double == v1 && single != v1:
				return 1
			case single == v1 && double != v1:
				return 2
			}
			return 4
		case ra == rl:
			return 4
		}
		return 2
	case a != nil || l != nil:
		n := t.one()
		switch {
		case !n.inter():
			return 2
		case n.compound():
			return 4 * b2i(n.ref[i] != v1)
		}
		return 3 * b2i(n.ref[0] != v1)
	}
	return 2
}

func (b *block) uses(ref int8) bool { return b.ref[0] == ref || b.ref[1] == ref }

func (t *tile) singleContext() int {
	a, l := t.above, t.left
	switch {
	case a != nil && l != nil:
		switch {
		case !a.inter() && !l.inter():
			return 2
		case !a.inter() || !l.inter():
			n := a
			if !a.inter() {
				n = l
			}
			if !n.compound() {
				return 4 * b2i(n.ref[0] == refLast)
			}
			return 1 + b2i(n.uses(refLast))
		case a.compound() && l.compound():
			return 1 + b2i(a.uses(refLast) || l.uses(refLast))
		case a.compound() || l.compound():
			single, double := l, a
			if !a.compound() {
				single, double = a, l
			}
			if single.ref[0] == refLast {
				return 3 + b2i(double.uses(refLast))
			}
			return b2i(double.uses(refLast))
		}
		return 2*b2i(a.ref[0] == refLast) + 2*b2i(l.ref[0] == refLast)
	case a != nil || l != nil:
		n := t.one()
		switch {
		case !n.inter():
			return 2
		case !n.compound():
			return 4 * b2i(n.ref[0] == refLast)
		}
		return 1 + b2i(n.uses(refLast))
	}
	return 2
}

func (t *tile) goldContext() int {
	a, l := t.above, t.left
	switch {
	case a != nil && l != nil:
		switch {
		case !a.inter() && !l.inter():
			return 2
		case !a.inter() || !l.inter():
			n := a
			if !a.inter() {
				n = l
			}
			switch {
			case n.compound():
				return 1 + 2*b2i(n.uses(refGold))
			case n.ref[0] == refLast:
				return 3
			}
			return 4 * b2i(n.ref[0] == refGold)
		case a.compound() && l.compound():
			if a.ref == l.ref {
				return 3 * b2i(a.uses(refGold))
			}
			return 2
		case a.compound() || l.compound():
			single, double := l, a
			if !a.compound() {
				single, double = a, l
			}
			switch single.ref[0] {
			case refGold:
				return 3 + b2i(double.uses(refGold))
			case refAlt:
				return b2i(double.uses(refGold))
			}
			return 1 + 2*b2i(double.uses(refGold))
		case a.ref[0] == refLast && l.ref[0] == refLast:
			return 3
		case a.ref[0] == refLast:
			return 4 * b2i(l.ref[0] == refGold)
		case l.ref[0] == refLast:
			return 4 * b2i(a.ref[0] == refGold)
		}
		return 2*b2i(a.ref[0] == refGold) + 2*b2i(l.ref[0] == refGold)
	case a != nil || l != nil:
		n := t.one()
		switch {
		case !n.inter() || n.ref[0] == refLast && !n.compound():
			return 2
		case !n.compound():
			return 4 * b2i(n.ref[0] == refGold)
		}
		return 3 * b2i(n.uses(refGold))
	}
	return 2
}
