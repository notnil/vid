package av1

import "math/bits"

// Kinds of motion of a whole picture.
const (
	warpNone = iota
	warpMove
	warpRotate
	warpAffine
)

// warp maps positions of this frame to those in a reference.
type warp struct {
	typ  uint8
	m    [6]int32
	abcd [4]int16 // how the filters change along and between lines
}

var identity = [6]int32{2: 1 << 16, 5: 1 << 16}

// shear derives abcd. It fails if the motion is too much for the filters.
func (w *warp) shear() bool {
	m := &w.m
	if m[2] <= 0 {
		return false
	}
	clip := func(v int32) int16 {
		v = min(max(v, -32768), 32767)
		return int16(applySign((abs32(v)+32)>>6, v) << 6)
	}
	w.abcd[0], w.abcd[1] = clip(m[2]-1<<16), clip(m[3])
	div, shift := reciprocal(uint64(m[2]))
	scale := func(v int64) int32 {
		v *= int64(div)
		r := int32((abs64(v) + 1<<shift>>1) >> shift)
		if v < 0 {
			return -r
		}
		return r
	}
	w.abcd[2] = clip(scale(int64(m[4]) << 16))
	w.abcd[3] = clip(m[5] - scale(int64(m[3])*int64(m[4])) - 1<<16)
	a, b, c, d := abs(int(w.abcd[0])), abs(int(w.abcd[1])), abs(int(w.abcd[2])), abs(int(w.abcd[3]))
	return 4*a+7*b < 1<<16 && 4*c+4*d < 1<<16
}

func abs64(v int64) int64 {
	if v < 0 {
		return -v
	}
	return v
}

// reciprocal returns 1/d as a factor and a shift.
func reciprocal(d uint64) (int32, int) {
	shift := bits.Len64(d) - 1
	e := int64(d - 1<<shift)
	if shift > 8 {
		e = (e + 1<<(shift-9)) >> (shift - 8)
	} else {
		e <<= 8 - shift
	}
	return int32(reciprocals[e]), shift + 14
}

// neighborhood tells which blocks around the current one have its reference
// and no other. Bits stand for units of four samples, from the corner.
type neighborhood struct {
	above, left       uint32
	corner, aboveNext bool
}

func (n *neighborhood) empty() bool { return *n == neighborhood{} }

func (t *tile) findSameRef(bw, bh, w, h int, edges uint8, ref int8) (n neighborhood) {
	d := t.d
	st := d.bw
	o := t.by*st + t.bx
	haveT, haveL := t.by > t.y0, t.bx > t.x0
	corner := haveT && haveL
	next := haveT && max(bw, bh) < 32 && t.bx+bw < t.x1 && edges&hasTR444 != 0
	count := 0
	matches := func(o int) bool {
		if d.grid[o].ref == [2]int8{ref + 1, -1} {
			count++
			return true
		}
		return false
	}
	side := func(o, step, axis, at, size, n int) (mask uint32, off, len int) {
		if matches(o) {
			mask = 1
		}
		len = int(blockDimensions[d.grid[o].bs][axis])
		if len >= size {
			return mask, at & (len - 1), len
		}
		for x := len; x < n && count < 8; {
			if matches(o + x*step) {
				mask |= 1 << x
			}
			x += int(blockDimensions[d.grid[o+x*step].bs][axis])
		}
		return mask, 0, 0
	}
	if haveT {
		mask, off, len := side(o-st, 1, 0, t.bx, bw, w)
		n.above = mask
		corner = corner && off == 0
		next = next && len-off <= bw
	}
	if haveL && count < 8 {
		mask, off, _ := side(o-1, st, 1, t.by, bh, h)
		n.left = mask
		corner = corner && off == 0
	}
	n.corner = corner && count < 8 && matches(o-st-1)
	n.aboveNext = next && count < 8 && matches(o-st+bw)
	return n
}

// localWarp fits a motion to those of the blocks nearby. Its typ is warpNone
// if there is none.
func (t *tile) localWarp(bw, bh int, near *neighborhood, v mv) (w warp) {
	d := t.d
	st := d.bw
	o := t.by*st + t.bx
	var pts [8][2][2]int32 // from and to, each with x and y
	np := 0
	add := func(dx, dy, sx, sy, o int) {
		b := &d.grid[o]
		dim := &blockDimensions[b.bs]
		p := &pts[np]
		p[0][0] = int32(16*(2*dx+sx*int(dim[0])) - 8)
		p[0][1] = int32(16*(2*dy+sy*int(dim[1])) - 8)
		p[1][0] = p[0][0] + int32(b.mv[0].x)
		p[1][1] = p[0][1] + int32(b.mv[0].y)
		np++
	}
	if near.above == 1 && !near.corner {
		off := t.bx & (int(blockDimensions[d.grid[o-st].bs][0]) - 1)
		add(-off, 0, 1, -1, o-st)
	} else {
		for m := near.above; np < 8 && m != 0; m &= m - 1 {
			x := bits.TrailingZeros32(m)
			add(x, 0, 1, -1, o-st+x)
		}
	}
	if np < 8 && near.left == 1 && !near.corner {
		off := t.by & (int(blockDimensions[d.grid[o-1].bs][1]) - 1)
		add(0, -off, -1, 1, o-1)
	} else {
		for m := near.left; np < 8 && m != 0; m &= m - 1 {
			y := bits.TrailingZeros32(m)
			add(0, y, -1, 1, o-1+y*st)
		}
	}
	if np < 8 && near.corner {
		add(0, 0, -1, -1, o-st-1)
	}
	if np < 8 && near.aboveNext {
		add(bw, 0, 1, -1, o-st+bw)
	}

	// Leave out those that move in another way, unless all do. The last ones
	// take their places, which matters as sums are clipped nowhere but in the
	// loop below.
	limit := int32(4 * clip(max(bw, bh), 4, 28))
	n := 0
	for i := range np {
		p := &pts[i]
		if abs32(p[1][0]-p[0][0]-int32(v.x))+abs32(p[1][1]-p[0][1]-int32(v.y)) <= limit {
			pts[n] = *p
			n++
		}
	}
	w.m = identity
	if w.fit(pts[:max(n, 1)], bw, bh, v, t.bx, t.by) && w.shear() {
		w.typ = warpAffine
	}
	return w
}

// fit finds the matrix with the least squared error.
func (w *warp) fit(pts [][2][2]int32, bw, bh int, v mv, bx, by int) bool {
	var a [2][2]int32
	var x, y [2]int32
	cx, cy := int32(2*bw-1), int32(2*bh-1)
	sux, suy := cx*8, cy*8
	dux, duy := sux+int32(v.x), suy+int32(v.y)
	for i := range pts {
		p := &pts[i]
		dx, dy := p[1][0]-dux, p[1][1]-duy
		sx, sy := p[0][0]-sux, p[0][1]-suy
		if abs32(sx-dx) < 256 && abs32(sy-dy) < 256 {
			a[0][0] += sx*sx>>2 + sx*2 + 8
			a[0][1] += sx*sy>>2 + sx + sy + 4
			a[1][1] += sy*sy>>2 + sy*2 + 8
			x[0] += sx*dx>>2 + sx + dx + 8
			x[1] += sy*dx>>2 + sy + dx + 4
			y[0] += sx*dy>>2 + sx + dy + 4
			y[1] += sy*dy>>2 + sy + dy + 8
		}
	}
	mul := func(a, b int32) int64 { return int64(a) * int64(b) }
	det := mul(a[0][0], a[1][1]) - mul(a[0][1], a[0][1])
	if det == 0 {
		return false
	}
	inv, shift := reciprocal(uint64(abs64(det)))
	if det < 0 {
		inv = -inv
	}
	if shift -= 16; shift < 0 {
		inv <<= -shift
		shift = 0
	}
	scale := func(p int64, lo, hi int32) int32 {
		p *= int64(inv)
		r := int32((abs64(p) + 1<<shift>>1) >> shift)
		if p < 0 {
			r = -r
		}
		return min(max(r, lo), hi)
	}
	m := &w.m
	m[2] = scale(mul(a[1][1], x[0])-mul(a[0][1], x[1]), 0xe001, 0x11fff)
	m[3] = scale(mul(a[0][0], x[1])-mul(a[0][1], x[0]), -0x1fff, 0x1fff)
	m[4] = scale(mul(a[1][1], y[0])-mul(a[0][1], y[1]), -0x1fff, 0x1fff)
	m[5] = scale(mul(a[0][0], y[1])-mul(a[0][1], y[0]), 0xe001, 0x11fff)
	cx += int32(bx) * 4
	cy += int32(by) * 4
	m[0] = min(max(int32(v.x)<<13-(cx*(m[2]-1<<16)+cy*m[3]), -0x800000), 0x7fffff)
	m[1] = min(max(int32(v.y)<<13-(cx*m[4]+cy*(m[5]-1<<16)), -0x800000), 0x7fffff)
	return true
}
