package vp9

// limits are the thresholds of the loop filter for a level.
type limits struct{ edge, inner, high uint8 }

// filterSpace is what the loop filter needs for a picture.
type filterSpace struct {
	limits [64]limits
}

func (f *filterSpace) prepare(h *header) {
	s := h.loop.sharpness
	for level := range f.limits {
		l := level
		if s > 0 {
			l >>= 1
			if s > 4 {
				l >>= 1
			}
			l = min(l, 9-s)
		}
		l = max(l, 1)
		f.limits[level] = limits{edge: uint8(2*(level+2) + l), inner: uint8(l), high: uint8(level >> 4)}
	}
}

// cell is what the loop filter needs to know of 8x8 samples of a plane.
type cell struct {
	level  uint8
	tx     uint8
	coded  bool  // the transforms inside have edges to filter
	bx, by uint8 // the size of the block in samples of luma, less one
}

// filterRow filters a row of superblocks.
func (b *builder[T]) filterRow(y int) {
	for x := 0; x < b.j.cols; x += 8 {
		for c := range b.pix {
			b.filterSquare(c, 8*y, x)
		}
	}
}

func (b *builder[T]) filterSquare(plane, row, col int) {
	j := b.j
	ssx, ssy := j.p.shiftX(plane), j.p.shiftY(plane)
	pix, stride := b.pix[plane], j.p.stride[plane]
	cols, rows := 8>>ssx, 8>>ssy
	var cells [64]cell
	for y := range rows {
		for x := range cols {
			r, k := row+y<<ssy, col+x<<ssx
			if r >= j.rows || k >= j.cols {
				continue
			}
			m := &j.blocks[j.grid[r*j.cols+k]]
			c := &cells[y*cols+x]
			moves := 1
			if m.mode < nearestMV || m.mode == zeroMV {
				moves = 0
			}
			c.level = j.levels[m.seg&7][m.ref[0]&3][moves]
			c.tx = m.tx
			if plane > 0 {
				c.tx = m.utx
			}
			bx, by := m.size, m.size
			if ssx == 1 {
				bx = max(bx, block16x16)
			}
			if ssy == 1 {
				by = max(by, block16x16)
			}
			c.bx, c.by = 8*unitsWide[bx]-1, 8*unitsHigh[by]-1
			c.coded = !m.inter() || !m.skip
		}
	}
	for pass := range 2 {
		edges, runs := 16>>ssx, rows
		if pass == 1 {
			edges, runs = 16>>ssy, cols
		}
		for edge := range edges {
			for run := range runs {
				var x, y int
				var c *cell
				if pass == 0 {
					x, y = col*8+edge*(4<<ssx), row*8+run<<(3+ssy)
					c = &cells[run*cols+edge>>1]
				} else {
					x, y = col*8+run<<(3+ssx), row*8+edge*(4<<ssy)
					c = &cells[edge>>1*cols+run]
				}
				if c.level == 0 || x >= 8*j.cols || y >= 8*j.rows || pass == 0 && x == 0 || pass == 1 && y == 0 {
					continue
				}
				var ofBlock bool
				if pass == 0 {
					ofBlock = x&int(c.bx) == 0
				} else {
					ofBlock = y&int(c.by) == 0
				}
				ofTransform := edge&(1<<c.tx-1) == 0
				if pass == 1 && ssx == 1 && j.cols&1 != 0 && edge&1 != 0 && x+8 >= j.cols*8 {
					ofTransform = false
				}
				if !ofBlock && !(ofTransform && c.coded) {
					continue
				}
				size := min(tx16, int(c.tx))
				if size == tx4 && edge&7 == 0 {
					size = tx8
				}
				if size == tx16 && (pass == 0 && ssx == 1 && x>>3 == j.cols-1 || pass == 1 && ssy == 1 && y>>3 == j.rows-1) {
					size = tx8
				}
				var n, across, along int
				if pass == 0 {
					n = min(8, (8*j.rows-y+ssy)>>ssy)
					across, along = 1, stride
				} else {
					n = min(8, (8*j.cols-x+ssx)>>ssx)
					across, along = stride, 1
				}
				filterEdge(pix, y>>ssy*stride+x>>ssx, across, along, n, size, b.filter.limits[c.level&63], j.h.depth)
			}
		}
	}
}

func difference(a, b int32) int32 {
	if a < b {
		return b - a
	}
	return a - b
}

// filterEdge filters n samples along an edge, at which p[o] is the first one
// after it.
func filterEdge[T sample](p []T, o, across, along, n, size int, l limits, depth int) {
	shift := depth - 8
	inner, edge, high := int32(l.inner)<<shift, int32(l.edge)<<shift, int32(l.high)<<shift
	one := int32(1) << shift
	low, most := -int32(128)<<shift, int32(128)<<shift-1
	s := across
	for i := range n {
		o := o + i*along
		at := func(i int) int32 { return int32(p[o+i*s]) }
		set := func(i int, v int32) { p[o+i*s] = T(v) }
		p3, p2, p1, p0, q0, q1, q2, q3 := at(-4), at(-3), at(-2), at(-1), at(0), at(1), at(2), at(3)
		flat := func(v ...int32) bool {
			for i, x := range v {
				ref := p0
				if i >= len(v)/2 {
					ref = q0
				}
				if difference(x, ref) > one {
					return false
				}
			}
			return true
		}
		switch {
		case difference(p3, p2) > inner || difference(p2, p1) > inner || difference(p1, p0) > inner ||
			difference(q1, q0) > inner || difference(q2, q1) > inner || difference(q3, q2) > inner ||
			2*difference(p0, q0)+difference(p1, q1)/2 > edge:
		case size >= tx8 && flat(p1, p2, p3, q1, q2, q3):
			if size >= tx16 && flat(at(-8), at(-7), at(-6), at(-5), at(4), at(5), at(6), at(7)) {
				var v [16 + 14]int32 // with the outer samples repeated
				for i := range v {
					v[i] = at(min(max(i-7-8, -8), 7))
				}
				// Each result is the mean of 15 samples, the middle one twice.
				sum := int32(8)
				for _, x := range v[1:16] {
					sum += x
				}
				for i := range 14 {
					set(i-7, (sum+v[i+8])>>4)
					sum += v[i+16] - v[i+1]
				}
				break
			}
			set(-3, (3*p3+2*p2+p1+p0+q0+4)>>3)
			set(-2, (2*p3+p2+2*p1+p0+q0+q1+4)>>3)
			set(-1, (p3+p2+p1+2*p0+q0+q1+q2+4)>>3)
			set(0, (p2+p1+p0+2*q0+q1+q2+q3+4)>>3)
			set(1, (p1+p0+q0+2*q1+q2+2*q3+4)>>3)
			set(2, (p0+q0+q1+2*q2+3*q3+4)>>3)
		default:
			clamp := func(v int32) int32 { return min(max(v, low), most) }
			sharp := difference(p1, p0) > high || difference(q1, q0) > high
			f := int32(0)
			if sharp {
				f = clamp(p1 - q1)
			}
			f = clamp(f + 3*(q0-p0))
			f1, f2 := clamp(f+4)>>3, clamp(f+3)>>3
			set(0, clamp(q0+low-f1)-low)
			set(-1, clamp(p0+low+f2)-low)
			if !sharp {
				f = (f1 + 1) >> 1
				set(1, clamp(q1+low-f)-low)
				set(-2, clamp(p1+low+f)-low)
			}
		}
	}
}
