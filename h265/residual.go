package h265

import "math/bits"

// residual describes the block of coefficients being decoded.
type residual struct {
	lg         int
	skip       bool // no transform
	along      int  // each residual adds to the one before: 1 across, 2 down
	maxX, maxY int  // extent of the coefficients
}

// sigCtx4 are the contexts of a 4x4 block by scan type and position in scan
// order.
var sigCtx4 = func() (t [3][16]uint8) {
	raster := [16]uint8{0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8}
	for scan := range t {
		for i, pos := range scans[scan][2] {
			t[scan][i] = raster[pos>>2|pos&3]
		}
	}
	return t
}()

var noOffsets [16]uint8

// sigCtxAt are the significance contexts by scan type, flags of the
// neighboring groups and position in scan order.
var sigCtxAt = func() (t [3][4][16]uint8) {
	for scan := range t {
		for flags := range 4 {
			for i, pos := range scans[scan][2] {
				x, y := int(pos&15), int(pos>>4)
				v := 0
				switch flags {
				case 0:
					v = max(0, 2-(x+y+1)/2)
				case 1:
					v = max(0, 2-y)
				case 2:
					v = max(0, 2-x)
				default:
					v = 2
				}
				t[scan][flags][i] = uint8(v)
			}
		}
	}
	return t
}()

func (d *arith) lastPrefix(base, lg, c int) int {
	offset, shift := 15, lg-2
	if c == 0 {
		offset, shift = 3*(lg-2)+(lg-1)>>2, (lg+1)>>2
	}
	n := 0
	for n < 2*lg-1 && d.bin(base+offset+n>>shift) != 0 {
		n++
	}
	return n
}

func (d *arith) lastSuffix(prefix int) int {
	if prefix < 4 {
		return prefix
	}
	n := prefix>>1 - 1
	return (2+prefix&1)<<n + int(d.bypassBits(n))
}

// remaining reads the part of a level that the flags do not cover. A wide
// range limits the length of the prefix.
func (d *arith) remaining(rice, wide int) int {
	v := d.peek(16)
	n := bits.LeadingZeros16(^uint16(v)) // ones in front
	suffix := rice
	if n > 3 {
		suffix += n - 3
	}
	if all := n + 1 + suffix; all <= 16 {
		v >>= uint(16-all) & 31
		d.skip(all, v)
		low := int(v & (1<<(uint(suffix)&31) - 1))
		if n < 4 {
			return n<<rice + low
		}
		return (1<<(n-3)+2)<<rice + low
	}
	limit := 32
	if wide > 0 {
		limit -= wide
	}
	n = 0
	for n < limit && d.bypass() != 0 {
		n++
	}
	k := n - 3
	switch {
	case n < 4:
		return n<<rice + int(d.bypassBits(rice))
	case wide > 0 && n == limit:
		return (1<<k+2)<<rice + int(d.bypassBits(wide))
	}
	return (1<<k+2)<<rice + int(d.bypassBits(k+rice))
}

// scale turns levels into coefficients.
type scale struct {
	matrix     []uint8 // nil when flat
	mul, round int64
	shift      uint
	lo, hi     int64
}

func (s *scale) level(v, at int) int32 {
	m := s.mul
	if s.matrix != nil {
		m *= int64(s.matrix[at])
	}
	return int32(min(max((int64(v)*m+s.round)>>s.shift, s.lo), s.hi))
}

// quantizer returns the quantization parameter of component c, offset for the
// bit depth.
func (w *worker) quantizer(c int) int {
	if c == 0 {
		return w.lumaQP + 6*(w.sps.depth[0]-8)
	}
	off := 6 * (w.sps.depth[1] - 8)
	q := min(max(w.lumaQP+w.s.qpOffset[c]+w.adj[c], -off), 57)
	return chromaQuantizer(q, w.sps.arrayType()) + off
}

func chromaQuantizer(q, kind int) int {
	switch {
	case kind != 1:
		return min(q, 51)
	case q < 30:
		return q
	case q > 43:
		return q - 6
	}
	return chromaQP[q-30]
}

// readCoefs decodes a block of coefficients into w.coefs, which is zero before.
func (w *worker) readCoefs(lg, c, mode int) {
	s, p := w.sps, w.pps
	b := &w.block
	*b = residual{lg: lg}
	if p.transformSkip && !w.bypassed && lg <= p.maxSkip {
		b.skip = w.bin(ctxSkipTx+min(c, 1)) != 0
	}
	depth := s.depth[min(c, 1)]
	matrix := c
	raw := b.skip || w.bypassed
	switch {
	case w.intra:
		if s.implicitRdpcm && raw && mode == modeHor {
			b.along = 1
		} else if s.implicitRdpcm && raw && mode == modeVer {
			b.along = 2
		}
	default:
		matrix, mode = 3+c, modePlanar
		if s.explicitRdpcm && raw && w.bin(ctxRdpcm+min(c, 1)) != 0 {
			b.along = 1 + int(w.bin(ctxRdpcmDir+min(c, 1)))
		}
	}
	wide := 0
	var sc scale
	if w.bypassed {
		sc = scale{mul: 1, lo: -1 << 31, hi: 1<<31 - 1}
	} else {
		dynamic := 15
		if s.extended {
			dynamic = max(15, depth+6)
		}
		q := w.quantizer(c)
		sc.shift = uint(depth + lg + 10 - dynamic)
		sc.round = 1 << (sc.shift - 1)
		sc.mul = int64(levelScale[q%6]) << (q / 6)
		sc.lo, sc.hi = -1<<dynamic, 1<<dynamic-1
		if s.lists == nil || b.skip && lg > 2 {
			sc.mul *= 16
		} else {
			sc.matrix = p.lists[lg-2][matrix]
		}
	}
	if s.extended {
		wide = max(15, depth+6)
	}

	scan := s.scanFor(lg, c, mode)
	px, py := w.lastPrefix(ctxLastX, lg, c), w.lastPrefix(ctxLastY, lg, c)
	lx := w.lastSuffix(px)
	ly := w.lastSuffix(py)
	if scan == scanVer {
		lx, ly = ly, lx
	}

	groups, inner := scans[scan][lg-2], (*[16]uint8)(scans[scan][2])
	last, first := position(scan, lg-2, lx>>2, ly>>2), position(scan, 2, lx&3, ly&3)
	hiding := p.signHiding && !w.bypassed && b.along == 0
	flat := s.skipContext && raw

	var coded [9][9]uint8 // flags of the groups, with a margin
	sigBase, groupBase, g1Base, g2Base := ctxSig, ctxGroup, ctxGreater1, ctxGreater2
	if c > 0 {
		sigBase, groupBase, g1Base, g2Base = ctxSig+27, ctxGroup+2, ctxGreater1+16, ctxGreater2+4
	}
	stat := 0
	if c == 0 {
		stat = 2
	}
	if raw {
		stat++
	}
	carry := 1 // context of the last greater1 flag, 0 after a set one
	for i := last; i >= 0; i-- {
		gx, gy := int(groups[i]&15), int(groups[i]>>4)
		near := coded[gy][gx+1] | coded[gy+1][gx]<<1
		infer := false
		if i < last && i > 0 {
			ctx := groupBase
			if near != 0 {
				ctx++
			}
			if w.bin(ctx) == 0 {
				continue
			}
			infer = true
		}
		coded[gy][gx] = 1

		// Collect the positions of the levels.
		var at [16]uint8
		n, k := 0, 15
		if i == last {
			at[0], n = uint8(first), 1
			k = first - 1
		}
		base, tab := sigContexts(scan, lg, c, i, int(near), flat)
		n = w.significant(base, tab, k, &at, n)
		if k >= 0 {
			dc := base + int(tab[0])
			if i == 0 && !flat {
				dc = sigBase
			}
			if infer && n == 0 || w.bin(dc) != 0 {
				at[n&15] = 0
				n++
			}
		}
		if n == 0 {
			continue
		}
		n = min(n, 16)

		set := 0
		if i > 0 && c == 0 {
			set = 2
		}
		if i != last && carry == 0 {
			set++
		}
		carry = 1
		var level [16]int32
		big := -1
		escape := n > 8
		for j := range min(n, 8) {
			level[j] = 1
			if w.bin(g1Base+4*set+carry) != 0 {
				level[j] = 2
				carry = 0
				if big < 0 {
					big = j
				} else {
					escape = true
				}
			} else if carry > 0 && carry < 3 {
				carry++
			}
		}
		if big >= 0 && w.bin(g2Base+set) != 0 {
			level[big] = 3
			escape = true
		}
		hidden := hiding && int(at[0])-int(at[n-1]) > 3
		if s.bypassAlign && escape {
			w.rng = 256
			w.val = min(w.val, uint64(256)<<uint(w.more)-1)
		}
		signs := n
		if hidden {
			signs--
		}
		sign := w.bypassBits(signs) << uint(32-signs)
		rice := 0
		if s.riceAdaptation {
			rice = int(w.rice[stat] >> 2)
		}
		fresh := true
		sum := 0
		for j := range n {
			v := int(level[j])
			most := 1
			if j < 8 {
				most = 2
				if j == big {
					most = 3
				}
			} else {
				v = 1
			}
			if v == most {
				r := w.remaining(rice, wide)
				v += r
				if v > 3<<rice && (rice < 4 || s.riceAdaptation) {
					rice++
				}
				if fresh && s.riceAdaptation {
					st := &w.rice[stat]
					if r >= 3<<(*st>>2) {
						*st++
					} else if 2*r < 1<<(*st>>2) && *st > 0 {
						*st--
					}
				}
				fresh = false
			}
			sum += v
			if sign>>31 != 0 {
				v = -v
			}
			sign <<= 1
			if hidden && j == n-1 && sum&1 != 0 {
				v = -v
			}
			pos := inner[at[j]]
			x, y := gx<<2+int(pos&15), gy<<2+int(pos>>4)
			b.maxX, b.maxY = max(b.maxX, x), max(b.maxY, y)
			o := y<<lg + x
			w.coefs[o&1023] = sc.level(v, o)
		}
	}
}

// scanFor returns the order of the coefficients of a block.
func (s *sps) scanFor(lg, c, mode int) int {
	if lg == 2 || lg == 3 && (c == 0 || s.arrayType() == 3) {
		if mode >= 6 && mode <= 14 {
			return scanVer
		} else if mode >= 22 && mode <= 30 {
			return scanHor
		}
	}
	return scanDiag
}

// position finds (x, y) in a scan.
func position(scan, lg, x, y int) int {
	return int(scanIndex[scan][lg][y<<3|x])
}

var scanIndex = func() (t [3][4][64]uint8) {
	for s := range t {
		for lg := range t[s] {
			for i, pos := range scans[s][lg] {
				t[s][lg][pos>>4<<3|pos&15] = uint8(i)
			}
		}
	}
	return t
}()

// sigContexts returns the contexts of the significance flags of a group by
// position. That of the very first coefficient is different.
func sigContexts(scan, lg, c, group, near int, flat bool) (base int, tab *[16]uint8) {
	base, tab = ctxSig, &sigCtxAt[scan][near&3]
	if c > 0 {
		base += 27
	}
	switch {
	case flat:
		return ctxSig + 42 + min(c, 1), &noOffsets
	case lg == 2:
		tab = &sigCtx4[scan]
	case c == 0:
		if group > 0 {
			base += 3
		}
		if lg > 3 {
			base += 21
		} else if scan == scanDiag {
			base += 9
		} else {
			base += 15
		}
	case lg == 3:
		base += 9
	default:
		base += 12
	}
	return base, tab
}
