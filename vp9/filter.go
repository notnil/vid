package vp9

// limits are the thresholds of the loop filter for a level.
type limits struct{ edge, inner, high uint8 }

// filterSpace is what the loop filter needs for a picture.
type filterSpace struct {
	limits [64]limits
	// Edges are 4 samples apart, first those that go down and then those that
	// go across. A bit of used is set if the run at that place is in use.
	line [2][16][8 + 2]run // two more than there are, for loads of four
	used [2][16]uint8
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

// filterRow filters a row of superblocks.
func (b *builder[T]) filterRow(y int) {
	for x := 0; x < b.j.cols; x += 8 {
		b.filterSquare(0, 8*y, x)
		b.filterSquare(1, 8*y, x)
	}
}

// filterSquare filters the luma or both chroma planes of a superblock: first
// all edges that go down, then those that go across.
func (b *builder[T]) filterSquare(plane, row, col int) {
	j := b.j
	ssx, ssy := j.p.shiftX(plane), j.p.shiftY(plane)
	f := &b.filter
	f.collect(j, plane, row, col, ssx, ssy)
	pix, stride := b.pix[plane], j.p.stride[plane]
	other := b.pix[(plane+1)%3]
	o := row*8>>ssy*stride + col*8>>ssx
	depth := j.h.depth
	for pass := range f.used {
		across, along := 4, 8*stride
		if pass == 1 {
			across, along = 4*stride, 8
		}
		for edge, used := range &f.used[pass] {
			line := &f.line[pass][edge]
			at := o + edge*across
			for i := 0; used != 0; {
				n, runs := at+i*along, (*[4]run)(line[i&7:])
				switch {
				case used&3 == 0:
				case plane > 0:
					b.kernels.edge(pix, other, n, n, stride, pass == 1, runs, 4, 0, depth)
				case used>>2&3 != 0:
					b.kernels.edge(pix, pix, n, n+2*along, stride, pass == 1, runs, 4, 2, depth)
					used >>= 2
					i += 2
				default:
					b.kernels.edge(pix, nil, n, 0, stride, pass == 1, runs, 2, 0, depth)
				}
				used >>= 2
				i += 2
			}
		}
	}
}

// collect finds the edges of a plane of a superblock.
func (f *filterSpace) collect(j *job, plane, row, col, ssx, ssy int) {
	f.used = [2][16]uint8{}
	f.line = [2][16][10]run{}
	right, bottom := 8*j.cols, 8*j.rows
	for y := range min(8, j.rows-row+ssy) >> ssy {
		r := row + y<<ssy
		grid := j.grid[r*j.cols+col:]
		for x := range min(8, j.cols-col+ssx) >> ssx {
			k := col + x<<ssx
			m := &j.blocks[grid[x<<ssx]]
			moves := 1
			if m.mode < nearestMV || m.mode == zeroMV {
				moves = 0
			}
			level := j.levels[m.seg&7][m.ref[0]&3][moves]
			if level == 0 {
				continue
			}
			tx := m.tx
			if plane > 0 {
				tx = m.utx
			}
			bx, by := m.size, m.size
			if ssx == 1 {
				bx = max(bx, block16x16)
			}
			if ssy == 1 {
				by = max(by, block16x16)
			}
			// Edges between transforms count if they code something.
			coded := !m.inter() || !m.skip
			inside := 1<<tx - 1 // bits of a position that are set inside of a transform
			lim := f.limits[level&63]
			if k > 0 && (k&int(unitsWide[bx]-1) == 0 || coded && 2*x&inside == 0) {
				w := uint8(16)
				if tx == tx4 && x&3 != 0 {
					w = 4
				} else if tx < tx16 || ssx == 1 && k == j.cols-1 {
					w = 8
				}
				f.add(0, 2*x, y, run{w, lim})
			}
			if r > 0 && (r&int(unitsHigh[by]-1) == 0 || coded && 2*y&inside == 0) {
				w := uint8(16)
				if tx == tx4 && y&3 != 0 {
					w = 4
				} else if tx < tx16 || ssy == 1 && r == j.rows-1 {
					w = 8
				}
				f.add(1, 2*y, x, run{w, lim})
			}
			if tx == tx4 && coded {
				if 8*k+4<<ssx < right {
					f.add(0, 2*x+1, y, run{4, lim})
				}
				if 8*r+4<<ssy < bottom && !(ssx == 1 && k == j.cols-1) {
					f.add(1, 2*y+1, x, run{4, lim})
				}
			}
		}
	}
}

// add notes that eight samples along an edge need filtering.
func (f *filterSpace) add(pass, edge, i int, r run) {
	f.line[pass&1][edge&15][i&7] = r
	f.used[pass&1][edge&15] |= 1 << (i & 7)
}

// run is what to do with 8 samples along an edge.
type run struct {
	width uint8 // of the filter, or zero
	limits
}

// edgeScalar filters n runs along an edge, which goes across if across is set,
// and down otherwise. The first sample after it is p[o] for the first two runs
// and q[o2] for two others, which have the limits of runs[second] on.
func edgeScalar[T sample](p, q []T, o, o2, stride int, across bool, runs *[4]run, n, second, depth int) {
	step, along := 1, stride
	if across {
		step, along = stride, 1
	}
	for i := range n {
		r := &runs[i&1]
		if i == 2 {
			p, o = q, o2
		}
		if i >= 2 {
			r = &runs[i&1+second]
		}
		if r.width > 0 {
			filterEdge(p, o+i&1*8*along, step, along, 8, int(r.width), r.limits, depth)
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
		case size >= 8 && flat(p1, p2, p3, q1, q2, q3):
			if size >= 16 && flat(at(-8), at(-7), at(-6), at(-5), at(4), at(5), at(6), at(7)) {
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
