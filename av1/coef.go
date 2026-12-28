package av1

import "math/bits"

// Coefficients travel from the parser to reconstruction as one word each: the
// position in the transform (column by column) above the dequantized value, which
// has up to 20 bits with its sign.
type coef uint32

func packCoef(pos int, v int32) coef { return coef(pos)<<20 | coef(v)&(1<<20-1) }

func (c coef) pos() int     { return int(c >> 20) }
func (c coef) value() int32 { return int32(c<<12) >> 12 }

// txBlock is one coded transform block.
type txBlock struct {
	n    uint16 // nonzero coefficients that follow
	typ  uint8
	dcOn bool // only the DC coefficient is present
}

// coefScratch is the working memory of coefficient parsing.
type coefScratch struct {
	levels [34 * 34]uint8
	pos    [1024]uint16
	tok    [1024]uint8
}

func skipContext(d *txInfo, bs int, a, l []uint8, chroma bool, sx, sy int) int {
	b := &blockDimensions[bs]
	if chroma {
		ca, cl := 0, 0
		for _, v := range a[:d.w] {
			if v != 0x40 {
				ca = 1
				break
			}
		}
		for _, v := range l[:d.h] {
			if v != 0x40 {
				cl = 1
				break
			}
		}
		c := 7 + ca + cl
		if max(int(b[2])-sx, 0) > int(d.lw) || max(int(b[3])-sy, 0) > int(d.lh) {
			c += 3
		}
		return c
	}
	if b[2] == d.lw && b[3] == d.lh {
		return 0
	}
	var la, ll uint8
	for _, v := range a[:d.w] {
		la |= v
	}
	for _, v := range l[:d.h] {
		ll |= v
	}
	return int(skipCtx[min(la&0x3f, 4)][min(ll&0x3f, 4)])
}

func dcSignContext(d *txInfo, a, l []uint8) int {
	s := -int(d.w) - int(d.h)
	for _, v := range a[:d.w] {
		s += int(v >> 6)
	}
	for _, v := range l[:d.h] {
		s += int(v >> 6)
	}
	return b2i(s != 0) + b2i(s > 0)
}

func uvInterType(d *txInfo, t int) int {
	if d.max == tx32x32 {
		if t == idtx {
			return idtx
		}
		return dctDct
	}
	if d.min == tx16x16 && t >= vAdst {
		return dctDct
	}
	return t
}

// txType reads or infers the type of a transform block that has coefficients.
func (t *tile) txType(d *txInfo, b *block, plane, inherited int) int {
	s, m := &t.sym, &t.cdf.m
	switch {
	case t.d.h.lossless[t.seg]:
		return whtWht
	case int(d.max)+b2i(!b.inter) >= tx64x64:
		return dctDct
	case plane > 0:
		if b.inter {
			return uvInterType(d, inherited)
		}
		return int(txtpFromUvmode[b.uvMode])
	case t.d.h.segQ[t.seg] == 0:
		return dctDct
	}
	if !b.inter {
		mode := b.yMode
		if mode == filterPred {
			mode = filterModeToYMode[b.yAngle]
		}
		if t.d.h.reducedTx || d.min == tx16x16 {
			return int(txTypesPerSet[s.symbol(m.txtpIntra2[d.min][mode][:], 4)])
		}
		return int(txTypesPerSet[5+s.symbol(m.txtpIntra1[d.min][mode][:], 6)])
	}
	switch {
	case t.d.h.reducedTx || d.max == tx32x32:
		if s.bool(&m.txtpInter3[d.min]) != 0 {
			return dctDct
		}
		return idtx
	case d.min == tx16x16:
		return int(txTypesPerSet[12+s.symbol(m.txtpInter2[:], 11)])
	}
	return int(txTypesPerSet[24+s.symbol(m.txtpInter1[d.min][:], 15)])
}

// coefs parses one transform block, appends it to the output and returns its
// type and the context value neighbours will see.
func (t *tile) coefs(b *block, tx, plane, inherited int, a, l []uint8) (int, uint8) {
	d := &txDims[tx]
	s, c := &t.sym, &t.cdf.coef
	ch := b2i(plane > 0)
	sx, sy := t.d.sx, t.d.sy
	if s.bool(&c.skip[d.ctx][skipContext(d, int(b.bs), a, l, plane > 0, sx, sy)]) != 0 {
		typ := dctDct
		if t.d.h.lossless[t.seg] {
			typ = whtWht
		}
		t.out.tx = append(t.out.tx, txBlock{})
		return typ, 0x40
	}
	typ := t.txType(d, b, plane, inherited)
	lw, lh := min(int(d.lw), 3), min(int(d.lh), 3)
	size := lw + lh
	class := txTypeClass[typ]
	one := b2i(class != txClass2d)

	var eob int
	switch size {
	case 0:
		eob = s.symbol(c.eobBin16[ch][one][:], 4)
	case 1:
		eob = s.symbol(c.eobBin32[ch][one][:], 5)
	case 2:
		eob = s.symbol(c.eobBin64[ch][one][:], 6)
	case 3:
		eob = s.symbol(c.eobBin128[ch][one][:], 7)
	case 4:
		eob = s.symbol(c.eobBin256[ch][one][:], 8)
	case 5:
		eob = s.symbol(c.eobBin512[ch][:], 9)
	default:
		eob = s.symbol(c.eobBin1024[ch][:], 10)
	}
	if eob > 1 {
		bin := eob - 2
		hi := int(s.bool(&c.eobHiBit[d.ctx][ch][bin]))
		eob = (hi|2)<<bin | s.bits(bin)
	}

	w := &t.scratch
	lo := &c.baseTok[d.ctx][ch]
	hi := &c.brTok[min(d.ctx, 3)][ch]
	n := 0 // nonzero AC coefficients, in decreasing scan order
	var dc int
	if eob > 0 {
		ctx := 1 + b2i(eob > 2<<size) + b2i(eob > 4<<size)
		tok := s.symbol3(&c.eobBaseTok[d.ctx][ch][ctx]) + 1
		if class == txClass2d {
			n, dc = t.coefs2D(tx, eob, tok, lh+2, lo, hi)
		} else {
			n, dc = t.coefs1D(class == txClassV, eob, tok, lw+2, lh+2, lo, hi)
		}
	} else {
		dc = s.symbol3(&c.eobBaseTok[d.ctx][ch][0]) + 1
		if dc == 3 {
			dc = s.high(&hi[0])
		}
	}

	// Signs, Golomb remainders and dequantization, from DC upwards.
	dq := &t.dq[t.seg][plane]
	var qm []uint8
	if t.d.h.useQM && typ < idtx {
		if lv := t.d.h.qm[plane]; lv < 15 {
			qm = qmTables()[lv][ch][tx]
		}
	}
	shift := max(0, int(d.ctx)-2)
	limit := 128<<t.d.s.bitDepth - 1
	sum, sign := 0, uint8(0x40)
	first := len(t.out.coef)
	if dc != 0 {
		neg := int(s.bool(&c.dcSign[ch][dcSignContext(d, a, l)]))
		sign = uint8(1-neg) << 7
		if dc == 15 {
			dc = (dc + s.golomb()) & 0xfffff
		}
		sum = dc
		q := int(dq[0])
		if qm != nil {
			q = (q*int(qm[0]) + 16) >> 5
		}
		v := min(q*dc&0xffffff>>shift, limit+neg)
		t.out.coef = append(t.out.coef, packCoef(0, int32((v^-neg)+neg)))
	}
	q := int(dq[1])
	for i := n - 1; i >= 0; i-- {
		neg := int(s.bit())
		pos, tok := w.pos[i&1023], int(w.tok[i&1023])
		if tok == 15 {
			tok = (tok + s.golomb()) & 0xfffff
		}
		sum += tok
		k := q
		if qm != nil {
			k = (q*int(qm[pos]) + 16) >> 5
		}
		v := min(k*tok&0xffffff>>shift, limit+neg)
		t.out.coef = append(t.out.coef, packCoef(int(pos), int32((v^-neg)+neg)))
	}
	t.out.tx = append(t.out.tx, txBlock{n: uint16(len(t.out.coef) - first), typ: uint8(typ), dcOn: n == 0})
	return typ, uint8(min(sum, 63)) | sign
}

// coefs2D reads the levels of a transform scanned diagonally. It returns the
// number of nonzero AC levels and the DC level.
func (t *tile) coefs2D(tx, eob, tok, shift int, lo *[41][4]uint16, hi *[21][4]uint16) (int, int) {
	s, w := &t.sym, &t.scratch
	scan, off := scans[tx], loCtxOff[tx]
	stride := 1 << shift
	mask := stride - 1
	lv := w.levels[:]
	clear(lv[:min(len(scan)+2*stride+2, len(lv))])
	off = off[:len(scan)]
	n := 0
	rc := int(scan[eob])
	if tok == 3 {
		c := 7
		if rc>>shift|rc&mask > 1 {
			c = 14
		}
		tok = s.high(&hi[c])
		lv[rc] = uint8(tok) + 3<<6
	} else {
		lv[rc] = uint8(tok * 0x41)
	}
	w.pos[0], w.tok[0] = uint16(rc), uint8(tok)
	n = 1
	// The decoder state lives in registers for the length of this loop, which
	// is most of the work in a picture.
	dif, rng, cnt := s.dif, s.rng, s.cnt
	keep := s.keep
	for i := eob - 1; i > 0; i-- {
		rc := int(scan[i])
		p := lv[rc : rc+2*stride+1]
		mag := uint(p[1]) + uint(p[stride]) + uint(p[stride+1])
		c := uint(off[i]) + min((mag+uint(p[2])+uint(p[2*stride])+64)>>7, 4)
		cdf := &lo[c]
		tok := 0
		for {
			x := uint32(dif >> 48)
			r := rng >> 8
			q := uint64(cdf[0]) | uint64(cdf[1])<<16 | uint64(cdf[2])<<32 | uint64(cdf[3])<<48
			v0 := r*(uint32(q)>>6&0x3ff)>>1 + 12
			v1 := r*(uint32(q>>22)&0x3ff)>>1 + 8
			v2 := r*(uint32(q>>38)&0x3ff)>>1 + 4
			// Without branches, as they would be hard to predict.
			val := int((x-v0)>>31 + (x-v1)>>31 + (x-v2)>>31)
			at := 16 * uint(val) & 63
			v := uint32((uint64(v0) | uint64(v1)<<16 | uint64(v2)<<32) >> at & 0xffff)
			u := uint32((uint64(rng) | uint64(v0)<<16 | uint64(v1)<<32 | uint64(v2)<<48) >> at & 0xffff)
			if !keep {
				q = adapt4(q, val)
				cdf[0], cdf[1], cdf[2], cdf[3] = uint16(q), uint16(q>>16), uint16(q>>32), uint16(q>>48)
			}
			dif -= uint64(v) << 48
			rng = u - v
			d := bits.LeadingZeros16(uint16(rng))
			dif <<= d & 63
			rng <<= d & 31
			cnt -= int32(d)
			if cnt < 0 {
				s.dif, s.cnt = dif, cnt
				s.refill()
				dif, cnt = s.dif, s.cnt
			}
			tok += val
			if val < 3 || tok == 15 {
				break
			}
			if tok == 3 {
				mag = min((mag&63+1)>>1, 6)
				if rc>>shift|rc&mask > 1 {
					mag += 14
				} else {
					mag += 7
				}
				cdf = &hi[mag]
			}
		}
		lv[rc] = uint8(tok + min(tok, 3)<<6)
		w.pos[n&1023], w.tok[n&1023] = uint16(rc), uint8(tok)
		n += b2i(tok > 0)
	}
	s.dif, s.rng, s.cnt = dif, rng, cnt
	dc := s.symbol4(&lo[0])
	if dc == 3 {
		mag := uint(lv[1]) + uint(lv[stride]) + uint(lv[stride+1])
		dc = s.high(&hi[min((mag&63+1)>>1, 6)])
	}
	return n, dc
}

// coefs1D is coefs2D for transforms with an identity side, which are scanned
// along lines.
func (t *tile) coefs1D(vert bool, eob, tok, lw, lh int, lo *[41][4]uint16, hi *[21][4]uint16) (int, int) {
	s, w := &t.sym, &t.scratch
	const stride = 16
	shift := lh
	if vert {
		shift = lw
	}
	mask := 1<<shift - 1
	lv := w.levels[:]
	clear(lv[:stride*(mask+3)])
	n := 0
	for i := eob; i >= 0; i-- {
		x, y := i&mask, i>>shift
		p := lv[x*stride+y:]
		p = p[:stride+1]
		mag := uint(p[1]) + uint(p[stride]) + uint(p[2])
		if i < eob {
			c := 26 + uint(min(y, 2))*5 + min((mag+uint(p[3])+uint(p[4])+64)>>7, 4)
			tok = s.symbol4(&lo[c])
		}
		lvl := uint8(tok * 0x41)
		if tok == 3 {
			mag = min((mag&63+1)>>1, 6)
			if y > 0 {
				mag += 14
			} else if i > 0 {
				mag += 7
			}
			tok = s.high(&hi[mag])
			lvl = uint8(tok) + 3<<6
		}
		p[0] = lvl
		if i == 0 {
			return n, tok
		}
		if tok != 0 {
			rc := i
			if vert {
				rc = x<<lh | y
			}
			w.pos[n&1023], w.tok[n&1023] = uint16(rc), uint8(tok)
			n++
		}
	}
	return n, 0
}

// adapt4 moves a distribution of four symbols towards val. It is held in
// lanes of 16 bits with the counter on top.
func adapt4(q uint64, val int) uint64 {
	const ones = 0x0000_0001_0001_0001
	n := q >> 48
	rate := (5 + n>>4) & 7
	p := q & (1<<48 - 1)
	up := uint64(1)<<(16*uint(val)&63) - 1 // the lanes that grow
	dist := (ones<<15&up - p&up) | p&^up
	d := dist >> rate & (ones * (0xffff >> rate))
	return q + d&up - d&^up + uint64(n>>5^1)<<48
}
