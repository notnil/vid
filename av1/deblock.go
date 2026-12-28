package av1

// limits holds the thresholds of a filter level, scaled to the bit depth.
type limits struct{ e, i, h, flat, maxv int32 }

func limitsOf(level, s, depth int) limits {
	i := level
	if s > 0 {
		i = min(i>>((s+3)>>2), 9-s)
	}
	i = max(i, 1)
	sh := depth - 8
	return limits{
		e: int32(2*(level+2)+i) << sh, i: int32(i) << sh, h: int32(level>>4) << sh,
		flat: 1 << sh, maxv: 1<<depth - 1,
	}
}

// levelAt returns the filter level of the block at a position given in luma
// units of four samples. kind is 0 or 1 for luma, 2 for U and 3 for V.
func (d *job) levelAt(kind, x, y int) uint8 {
	if d.lvl == nil {
		return d.flatLvl[kind]
	}
	return d.lvl[y*d.bw+x][kind]
}

// deblock filters the vertical or horizontal edges of lines y0 to y1 of a
// plane, in units of four samples of that plane.
func (r *builder[T]) deblock(p, y0, y1 int, vertical bool) {
	d := r.d
	kind, sx, sy := p+1, d.sx, d.sy
	m := d.lf[1]
	if p == 0 {
		kind, sx, sy = b2i(!vertical), 0, 0
		m = d.lf[0]
	}
	if d.h.lfLevel[kind] == 0 && p > 0 {
		return
	}
	w := d.bw >> sx
	// Edges that lie outside the picture are left alone.
	right := (d.h.w + 4<<sx - 1) / (4 << sx)
	y1 = min(y1, (d.h.h+4<<sy-1)/(4<<sy))
	pl := &r.pl[p]
	back, bit, sizeShift := 1, uint8(0x40), 0
	if !vertical {
		back, bit, sizeShift = w, 0x80, 3
	}
	one := d.lvl == nil
	if one && d.flatLvl[kind] == 0 {
		return
	}
	taps := [8]int{4, 8, 14, 14, 14}
	if p > 0 {
		taps = [8]int{4, 6, 6, 6, 6}
	}
	sizeAt := func(o int) uint8 { return min(m[o]>>sizeShift&7, m[o-back]>>sizeShift&7) }
	levelOf := func(x, y int) uint8 {
		lv := d.levelAt(kind, x<<sx|sx, y<<sy|sy)
		if lv == 0 {
			if vertical {
				lv = d.levelAt(kind, (x-1)<<sx|sx, y<<sy|sy)
			} else {
				lv = d.levelAt(kind, x<<sx|sx, (y-1)<<sy|sy)
			}
		}
		return lv
	}
	if vertical {
		// A stack of rows at a time, joining equal edges above each other. It is
		// tall so that what one edge stores is in the cache when the next one,
		// which may overlap it, loads.
		for ; y0 < y1; y0 += 16 {
			ye := min(y0+16, y1)
			for x := 1; x < right; x++ {
				for y := y0; y < ye; {
					o := y*w + x
					if m[o]&bit == 0 {
						y++
						continue
					}
					size, lv := sizeAt(o), levelOf(x, y)
					n := 1
					for y+n < ye && m[o+n*w]&bit != 0 && sizeAt(o+n*w) == size && (one || levelOf(x, y+n) == lv) {
						n++
					}
					if lv != 0 {
						r.k.cols(pl.pix, y*4*pl.stride+x*4, pl.stride, n*4, taps[size], &d.lim[lv])
					}
					y += n
				}
			}
		}
		return
	}
	for y := max(y0, 1); y < y1; y++ {
		for x := 0; x < right; {
			o := y*w + x
			if m[o]&bit == 0 {
				x++
				continue
			}
			size, lv := sizeAt(o), levelOf(x, y)
			n := 1
			for x+n < right && m[o+n]&bit != 0 && sizeAt(o+n) == size && (one || levelOf(x+n, y) == lv) {
				n++
			}
			if lv != 0 {
				r.k.rows(pl.pix, y*4*pl.stride+x*4, pl.stride, n*4, taps[size], &d.lim[lv])
			}
			x += n
		}
	}
}

func filterCols[T sample](pix []T, o, st, n, taps int, l *limits) {
	for i := range n {
		filterSample(pix, o+i*st, 1, taps, l)
	}
}

func filterRows[T sample](pix []T, o, st, n, taps int, l *limits) {
	for i := range n {
		filterSample(pix, o+i, st, taps, l)
	}
}

func absDiff(a, b int32) int32 {
	if a > b {
		return a - b
	}
	return b - a
}

// filterSample smooths one line of samples across an edge. The first sample
// after the edge is at o and s is the distance between samples.
func filterSample[T sample](pix []T, o, s, taps int, l *limits) {
	at := func(i int) int32 { return int32(pix[o+i*s]) }
	p1, p0, q0, q1 := at(-2), at(-1), at(0), at(1)
	if absDiff(p1, p0) > l.i || absDiff(q1, q0) > l.i || absDiff(p0, q0)*2+absDiff(p1, q1)>>1 > l.e {
		return
	}
	put := func(i int, v int32) { pix[o+i*s] = T(v) }
	if taps > 4 {
		p2, q2 := at(-3), at(2)
		if absDiff(p2, p1) > l.i || absDiff(q2, q1) > l.i {
			return
		}
		flat := max(absDiff(p1, p0), absDiff(q1, q0), absDiff(p2, p0), absDiff(q2, q0)) <= l.flat
		if taps == 6 {
			if flat {
				put(-2, (p2*3+p1*2+p0*2+q0+4)>>3)
				put(-1, (p2+p1*2+p0*2+q0*2+q1+4)>>3)
				put(0, (p1+p0*2+q0*2+q1*2+q2+4)>>3)
				put(1, (p0+q0*2+q1*2+q2*3+4)>>3)
				return
			}
		} else {
			p3, q3 := at(-4), at(3)
			if absDiff(p3, p2) > l.i || absDiff(q3, q2) > l.i {
				return
			}
			flat = flat && absDiff(p3, p0) <= l.flat && absDiff(q3, q0) <= l.flat
			if flat && taps == 14 {
				p6, p5, p4, q4, q5, q6 := at(-7), at(-6), at(-5), at(4), at(5), at(6)
				if max(absDiff(p6, p0), absDiff(p5, p0), absDiff(p4, p0),
					absDiff(q4, q0), absDiff(q5, q0), absDiff(q6, q0)) <= l.flat {
					put(-6, (p6*7+p5*2+p4*2+p3+p2+p1+p0+q0+8)>>4)
					put(-5, (p6*5+p5*2+p4*2+p3*2+p2+p1+p0+q0+q1+8)>>4)
					put(-4, (p6*4+p5+p4*2+p3*2+p2*2+p1+p0+q0+q1+q2+8)>>4)
					put(-3, (p6*3+p5+p4+p3*2+p2*2+p1*2+p0+q0+q1+q2+q3+8)>>4)
					put(-2, (p6*2+p5+p4+p3+p2*2+p1*2+p0*2+q0+q1+q2+q3+q4+8)>>4)
					put(-1, (p6+p5+p4+p3+p2+p1*2+p0*2+q0*2+q1+q2+q3+q4+q5+8)>>4)
					put(0, (p5+p4+p3+p2+p1+p0*2+q0*2+q1*2+q2+q3+q4+q5+q6+8)>>4)
					put(1, (p4+p3+p2+p1+p0+q0*2+q1*2+q2*2+q3+q4+q5+q6*2+8)>>4)
					put(2, (p3+p2+p1+p0+q0+q1*2+q2*2+q3*2+q4+q5+q6*3+8)>>4)
					put(3, (p2+p1+p0+q0+q1+q2*2+q3*2+q4*2+q5+q6*4+8)>>4)
					put(4, (p1+p0+q0+q1+q2+q3*2+q4*2+q5*2+q6*5+8)>>4)
					put(5, (p0+q0+q1+q2+q3+q4*2+q5*2+q6*7+8)>>4)
					return
				}
			}
			if flat {
				put(-3, (3*p3+2*p2+p1+p0+q0+4)>>3)
				put(-2, (2*p3+p2+2*p1+p0+q0+q1+4)>>3)
				put(-1, (p3+p2+p1+2*p0+q0+q1+q2+4)>>3)
				put(0, (p2+p1+p0+2*q0+q1+q2+q3+4)>>3)
				put(1, (p1+p0+q0+2*q1+q2+2*q3+4)>>3)
				put(2, (p0+q0+q1+2*q2+3*q3+4)>>3)
				return
			}
		}
	}
	lim := (l.maxv + 1) >> 1
	hev := absDiff(p1, p0) > l.h || absDiff(q1, q0) > l.h
	f := int32(0)
	if hev {
		f = min(max(p1-q1, -lim), lim-1)
	}
	f = min(max(3*(q0-p0)+f, -lim), lim-1)
	f1, f2 := min(f+4, lim-1)>>3, min(f+3, lim-1)>>3
	put(-1, min(max(p0+f2, 0), l.maxv))
	put(0, min(max(q0-f1, 0), l.maxv))
	if !hev {
		f = (f1 + 1) >> 1
		put(-2, min(max(p1+f, 0), l.maxv))
		put(1, min(max(q1-f, 0), l.maxv))
	}
}
