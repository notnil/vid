package vp8

import "github.com/notnil/vid/internal/arith"

// Prediction modes. Macroblocks have one of the first four for luma, or predB.
const (
	predDC = iota
	predTM
	predVE
	predHE
	predRD
	predVR
	predLD
	predVL
	predHD
	predHU
	predB // the macroblock has a mode for every 4x4 block
)

// mv is a motion vector in quarter samples of luma.
type mv struct{ x, y int16 }

type macroblock struct {
	y, uv  uint8
	ref    uint8
	seg    uint8
	split  bool  // blocks have vectors of their own
	part   uint8 // how it is divided, if split
	skip   bool
	filter filterParam
	nz     uint32 // which of the 24 blocks have coefficients
	mv     mv
	modes  [16]uint8
	mvs    [16]mv // if split
}

// vector returns the vector of a block.
func (m *macroblock) vector(i int) mv {
	if m.split {
		return m.mvs[i]
	}
	return m.mv
}

// parseModes reads how a macroblock is predicted.
func (w *worker) parseModes(x, y int, mb *macroblock) {
	r, h := &w.first, w.h
	if h.seg.on {
		at := y*w.mbw + x
		if h.seg.update {
			seg := uint8(0)
			if !r.Bit(h.seg.probs[0]) {
				if r.Bit(h.seg.probs[1]) {
					seg = 1
				}
			} else if seg = 2; r.Bit(h.seg.probs[2]) {
				seg = 3
			}
			w.segs.of[at] = seg
		}
		mb.seg = w.segs.of[at] & 3
	} else {
		mb.seg = 0
	}
	mb.skip = h.useSkip && r.Bit(h.skipProb)
	mb.y, mb.split, mb.ref, mb.mv = predDC, false, refIntra, mv{}
	kind := kindBlocks
	switch {
	case h.key:
		w.keyModes(x, mb)
		if mb.y != predB {
			kind = kindZero
		}
	case !r.Bit(h.interProb):
		mb.y = predDC
		if r.Bit(h.probs.y[0]) {
			if !r.Bit(h.probs.y[1]) {
				mb.y = predVE
				if r.Bit(h.probs.y[2]) {
					mb.y = predHE
				}
			} else if mb.y = predTM; r.Bit(h.probs.y[3]) {
				mb.y = predB
				for i := range mb.modes {
					mb.modes[i] = readMode(r, &interModeProbs)
				}
			}
		}
		mb.uv = readChroma(r, &h.probs.uv)
		if mb.y != predB {
			kind = kindZero
		}
	default:
		kind = w.motion(x, y, mb)
	}
	mb.filter = h.filters[mb.seg][mb.ref][kind]
}

// keyModes reads the modes of a macroblock in a key frame.
func (w *worker) keyModes(x int, mb *macroblock) {
	r := &w.first
	top := (*[4]uint8)(w.topModes[4*x:])
	if r.Bit(145) {
		m := uint8(predDC)
		switch {
		case !r.Bit(156):
			if r.Bit(163) {
				m = predVE
			}
		case !r.Bit(128):
			m = predHE
		default:
			m = predTM
		}
		mb.y = m
		for i := range 4 {
			top[i], w.leftModes[i] = m, m
		}
	} else {
		mb.y = predB
		for j := range 4 {
			l := w.leftModes[j]
			for i := range 4 {
				l = readMode(r, &modeProbs[top[i]][l])
				top[i] = l
				mb.modes[4*j+i] = l
			}
			w.leftModes[j] = l
		}
	}
	mb.uv = readChroma(r, &[3]uint8{142, 114, 183})
}

func readChroma(r *arith.Reader, p *[3]uint8) uint8 {
	switch {
	case !r.Bit(p[0]):
		return predDC
	case !r.Bit(p[1]):
		return predVE
	case !r.Bit(p[2]):
		return predHE
	}
	return predTM
}

func readMode(r *arith.Reader, p *[9]uint8) uint8 {
	switch {
	case !r.Bit(p[0]):
		return predDC
	case !r.Bit(p[1]):
		return predTM
	case !r.Bit(p[2]):
		return predVE
	case !r.Bit(p[3]):
		if !r.Bit(p[4]) {
			return predHE
		}
		if !r.Bit(p[5]) {
			return predRD
		}
		return predVR
	case !r.Bit(p[6]):
		return predLD
	case !r.Bit(p[7]):
		return predVL
	case !r.Bit(p[8]):
		return predHD
	}
	return predHU
}

// motion reads the reference and the vectors of a macroblock. It returns the
// kind of mode for the loop filter.
func (w *worker) motion(x, y int, mb *macroblock) int {
	r, h := &w.first, w.h
	mb.ref = refLast
	if r.Bit(h.otherProb) {
		mb.ref = refGolden
		if r.Bit(h.altProb) {
			mb.ref = refAlt
		}
	}
	above, left, corner := &w.above[x+1], &w.row[x], &w.above[x]
	near, votes := nearby(above, left, corner, mb.ref, &h.flip)
	if !r.Bit(motionProbs[votes[0]][0]) {
		return kindZero
	}
	b := boundsAt(x, y, w.mbw, w.mbh)
	if !r.Bit(motionProbs[votes[1]][1]) {
		mb.mv = b.clamp(near[1])
		return kindMotion
	}
	if !r.Bit(motionProbs[votes[2]][2]) {
		mb.mv = b.clamp(near[2])
		return kindMotion
	}
	best := b.clamp(near[0])
	if !r.Bit(motionProbs[votes[3]][3]) {
		mb.mv = w.readVector(best)
		return kindMotion
	}
	part := 3
	if r.Bit(110) {
		part = 2
		if r.Bit(111) {
			part = 0
			if r.Bit(150) {
				part = 1
			}
		}
	}
	mb.part = uint8(part)
	for i, k := range splitFirst[part] {
		var l, a mv
		if k&3 > 0 {
			l = mb.mvs[k-1]
		} else {
			l = left.vector(int(k) + 3)
		}
		if k > 3 {
			a = mb.mvs[k-4]
		} else {
			a = above.vector(int(k) + 12)
		}
		p := &partProbs[partContext(l, a)]
		var v mv
		switch {
		case !r.Bit(p[0]):
			v = l
		case !r.Bit(p[1]):
			v = a
		case r.Bit(p[2]):
			v = w.readVector(best)
		}
		for j, q := range splits[part] {
			if int(q) == i {
				mb.mvs[j] = v
			}
		}
	}
	mb.split = true
	mb.mv = mb.mvs[15]
	return kindSplit
}

// nearby looks at the vectors of the neighbors of a macroblock. It returns the
// base for new vectors, the nearest one and the next, and what selects the
// probabilities of the four decisions about the mode.
func nearby(above, left, corner *macroblock, ref uint8, flip *[4]bool) (near [4]mv, votes [4]int) {
	n, divided := 0, 0
	for i, m := range [3]*macroblock{above, left, corner} {
		if m.ref == refIntra {
			continue
		}
		weight := 2 - i>>1
		if m.split {
			divided += weight
		}
		if m.mv == (mv{}) {
			votes[0] += weight
			continue
		}
		v := m.mv
		if flip[m.ref] != flip[ref] {
			v.x, v.y = -v.x, -v.y
		}
		if v != near[n] {
			n++
			near[n] = v
		}
		votes[n] += weight
	}
	if votes[3] > 0 && near[3] == near[1] {
		votes[1]++
	}
	if votes[2] > votes[1] {
		votes[1], votes[2] = votes[2], votes[1]
		near[1], near[2] = near[2], near[1]
	}
	if votes[1] >= votes[0] {
		near[0] = near[1]
	}
	votes[3] = divided
	return near, votes
}

// bounds is how far vectors that are taken over may reach out of the picture.
type bounds struct{ lox, hix, loy, hiy int }

func boundsAt(x, y, mbw, mbh int) bounds {
	return bounds{-4 * (16*x + 16), 4 * (16*(mbw-1-x) + 16), -4 * (16*y + 16), 4 * (16*(mbh-1-y) + 16)}
}

func (b *bounds) clamp(v mv) mv {
	return mv{int16(min(max(int(v.x), b.lox), b.hix)), int16(min(max(int(v.y), b.loy), b.hiy))}
}

// partContext selects the probabilities for the vector of a part by those to
// the left and above.
func partContext(l, a mv) int {
	switch zero := (mv{}); {
	case l == a && a == zero:
		return 4
	case l == a:
		return 1
	case a == zero:
		return 3
	case l == zero:
		return 2
	}
	return 0
}

// readVector reads the difference to a prediction.
func (w *worker) readVector(pred mv) mv {
	p := &w.h.probs.vectors
	y := readComponent(&w.first, &p[0])
	x := readComponent(&w.first, &p[1])
	return mv{pred.x + int16(x), pred.y + int16(y)}
}

func readComponent(r *arith.Reader, p *[mvProbs]uint8) int {
	v := 0
	bit := func(i int) int {
		if r.Bit(p[i]) {
			return 1
		}
		return 0
	}
	if r.Bit(p[mvLong]) {
		for i := range 3 {
			v |= bit(mvBits+i) << i
		}
		for i := mvWidth - 1; i > 3; i-- {
			v |= bit(mvBits+i) << i
		}
		// Without higher bits this one must be set.
		if v < 16 || r.Bit(p[mvBits+3]) {
			v += 8
		}
	} else {
		i := bit(mvShort)
		j := bit(mvShort + 1 + 3*i)
		v = 4*i + 2*j + bit(mvShort+2+3*i+j)
	}
	if v != 0 && r.Bit(p[mvSign]) {
		return -v
	}
	return v
}
