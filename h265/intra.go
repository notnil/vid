package h265

// edges are the samples around a block: the row above from the corner on, and
// the column to the left, also from the corner.
type edges[T sample] struct {
	top, left   [65 + 15]T
	top2, left2 [65 + 15]T // smoothed
	line        [32 + 65 + 16]T
	turned      [32 * 32]T
}

// gather collects the samples around the block of n samples at (x, y) of
// component c.
func (r *recon[T]) gather(w *worker, x, y, n, c int) {
	s := w.sps
	sx, sy := 0, 0
	if c > 0 {
		sx, sy = s.subX, s.subY
	}
	lx, ly := x<<sx, y<<sy
	stepX, stepY := 4>>sx, 4>>sy
	size := 1 << s.ctb

	left := lx > w.ctbX || w.left
	up := ly > w.ctbY || w.up
	corner := false
	switch {
	case lx > w.ctbX:
		corner = up
	case ly > w.ctbY:
		corner = left
	default:
		corner = w.upLeft
	}
	// Whether the diagonal neighbors exist holds for runs of 4x4 blocks.
	right, below := 0, 0
	if up {
		for right < n {
			nx := lx + (n+right)<<sx
			if ly == w.ctbY && nx < w.ctbX+size {
				if nx >= s.w {
					break
				}
			} else if !w.usable(lx, ly, nx, ly-1) {
				break
			}
			right += stepX
		}
	} else if ly == w.ctbY && lx+n<<sx == w.ctbX+size && w.upRight {
		// A slice can begin right after the block above.
		for right < n && lx+(n+right)<<sx < s.w {
			right += stepX
		}
	}
	if left {
		for below < n && w.usable(lx, ly, lx-1, ly+(n+below)<<sy) {
			below += stepY
		}
	}

	e := &r.edges
	p, stride := r.p[c], r.stride[c]
	at := y*stride + x
	// Lines above the coding tree block have been filtered, but there is a
	// copy.
	above, o := p, at-stride
	if ly == w.ctbY {
		above, o = r.line[(ly>>s.ctb+1)&1][c], x
	}
	if up {
		copy(e.top[1:], above[o:][:n+right])
	} else if right > 0 {
		copy(e.top[1+n:], above[o+n:][:right])
	}
	if left {
		o := at - 1
		for i := range n + below {
			e.left[1+i] = p[o]
			o += stride
		}
	}
	if corner {
		e.top[0] = above[o-1]
	}
	gray := T(1) << (s.depth[min(c, 1)] - 1)
	if w.pps.constrainedIntra && w.s.kind != sliceI {
		if r.onlyIntra(w, lx, ly, n, sx, sy, left, up, corner, right, below, gray) {
			return
		}
	}
	// Fill the gaps, from the bottom left to the top right.
	switch {
	case left:
		if !corner {
			e.top[0] = e.left[1]
		}
		spread(e.left[1+n+below:1+2*n], e.left[n+below])
	case corner:
		spread(e.left[1:1+2*n], e.top[0])
	case up:
		e.top[0] = e.top[1]
		spread(e.left[1:1+2*n], e.top[0])
	case right > 0:
		e.top[0] = e.top[1+n]
		spread(e.left[1:1+2*n], e.top[0])
	default:
		spread(e.left[1:1+2*n], gray)
		e.top[0] = gray
	}
	e.left[0] = e.top[0]
	if !up {
		spread(e.top[1:1+n], e.top[0])
	}
	spread(e.top[1+n+right:1+2*n], e.top[n+right])
}

// onlyIntra fills the gaps if samples from other pictures do not count. It
// reports false if there are none.
func (r *recon[T]) onlyIntra(w *worker, lx, ly, n, sx, sy int, left, up, corner bool, right, below int, gray T) bool {
	// Samples in one line, from the bottom left to the top right.
	const middle = 64
	var line [2*middle + 1]T
	var have [2*middle + 1]bool
	e := &r.edges
	intra := func(x, y int) bool { return w.flags[y>>2*w.w4+x>>2]&isIntra != 0 }
	mixed := false
	if left {
		for i := range n + below {
			ok := intra(lx-1, ly+i<<sy)
			line[middle-1-i], have[middle-1-i] = e.left[1+i], ok
			mixed = mixed || !ok
		}
	}
	if corner {
		ok := intra(lx-1, ly-1)
		line[middle], have[middle] = e.top[0], ok
		mixed = mixed || !ok
	}
	if up || right > 0 {
		for i := range n + right {
			ok := (up || i >= n) && intra(lx+i<<sx, ly-1)
			line[middle+1+i], have[middle+1+i] = e.top[1+i], ok
			mixed = mixed || !ok
		}
	}
	if !mixed {
		return false
	}
	first := middle - 2*n
	last := gray
	for i := first; i <= middle+2*n; i++ {
		if have[i] {
			last = line[i]
			break
		}
	}
	for i := first; i <= middle+2*n; i++ {
		if have[i] {
			last = line[i]
		}
		line[i] = last
	}
	for i := range 2*n + 1 {
		e.top[i], e.left[i] = line[middle+i], line[middle-i]
	}
	return true
}

func spread[T sample](p []T, v T) {
	for i := range p {
		p[i] = v
	}
}

func distance(a, b int) int { return max(a-b, b-a) }

// smoothed reports whether a prediction uses filtered neighbors.
func smoothed(mode, lg int) bool {
	if mode == modeDC || lg == 2 {
		return false
	}
	limit := [6]int{3: 7, 4: 1, 5: 0}[lg]
	return min(distance(mode, modeVer), distance(mode, modeHor)) > limit
}

// smooth filters the neighbors of a block into top2 and left2.
func (e *edges[T]) smooth(n int, strong bool, depth int) {
	t, l := &e.top, &e.left
	c := int(t[0])
	if strong && n == 32 {
		limit := 1 << (depth - 5)
		tr, bl := int(t[64]), int(l[64])
		if distance(c+tr, 2*int(t[32])) < limit && distance(c+bl, 2*int(l[32])) < limit {
			for i := range 65 {
				e.top2[i] = T(((64-i)*c + i*tr + 32) >> 6)
				e.left2[i] = T(((64-i)*c + i*bl + 32) >> 6)
			}
			return
		}
	}
	e.top2[0] = T((int(l[1]) + 2*c + int(t[1]) + 2) >> 2)
	e.left2[0] = e.top2[0]
	smoothLine(e.top2[:2*n+1], t[:2*n+1])
	smoothLine(e.left2[:2*n+1], l[:2*n+1])
}

// smoothLine filters all but the first sample. The last stays as it is.
func smoothLine[T sample](dst, src []T) {
	n := len(src) - 1
	dst = dst[:n+1]
	a, b := uint32(src[0]), uint32(src[1])
	for i := 1; i < n; i++ {
		c := uint32(src[i+1])
		dst[i] = T((a + 2*b + c + 2) >> 2)
		a, b = b, c
	}
	dst[n] = src[n]
}

// predict fills the block at (x, y) of component c from its neighbors.
func (r *recon[T]) predict(w *worker, x, y, lg, c, mode int) {
	n := 1 << lg
	s := w.sps
	depth := s.depth[min(c, 1)]
	r.gather(w, x, y, n, c)
	e := &r.edges
	top, left := &e.top, &e.left
	if !s.noSmoothing && (c == 0 || s.arrayType() == 3) && smoothed(mode, lg) {
		e.smooth(n, s.strongSmoothing && c == 0, depth)
		top, left = &e.top2, &e.left2
	}
	r.render(r.p[c][y*r.stride[c]+x:], r.stride[c], top, left, lg, mode, depth, c == 0 && n < 32, s.implicitRdpcm && w.bypassed)
}

// render computes a prediction. border asks for the smoothing of the block
// border that goes with some modes; plain turns it off for the straight ones.
func (r *recon[T]) render(dst []T, stride int, top, left *[80]T, lg, mode, depth int, border, plain bool) {
	n := 1 << lg
	switch mode {
	case modePlanar:
		r.planar(dst, stride, top, left, lg, depth)
		return
	case modeDC:
		sum := n
		for i := 1; i <= n; i++ {
			sum += int(top[i]) + int(left[i])
		}
		dc := sum >> (lg + 1)
		for y := range n {
			spread(dst[y*stride:][:n], T(dc))
		}
		if border {
			dst[0] = T((int(left[1]) + 2*dc + int(top[1]) + 2) >> 2)
			for i := 1; i < n; i++ {
				dst[i] = T((int(top[1+i]) + 3*dc + 2) >> 2)
				dst[i*stride] = T((int(left[1+i]) + 3*dc + 2) >> 2)
			}
		}
		return
	}
	vertical := mode >= 18
	if !vertical {
		top, left = left, top
	}
	angle := angles[mode-2]
	line := &r.edges.line // starts at index 32
	if angle < 0 {
		copy(line[32:], top[:n+1])
		if last := n * angle >> 5; last < -1 {
			inv := inverseAngles[mode-11]
			for i := -1; i >= last; i-- {
				line[32+i] = left[(i*inv+128)>>8]
			}
		}
	} else {
		copy(line[32:], top[:2*n+1])
	}
	border = border && !plain && angle == 0
	if vertical {
		r.slant(dst, stride, line, n, angle, depth)
		if border {
			for y := range n {
				v := int(top[1]) + (int(left[1+y])-int(left[0]))>>1
				dst[y*stride] = T(min(max(v, 0), 1<<depth-1))
			}
		}
		return
	}
	turned := r.edges.turned[:]
	r.slant(turned, n, line, n, angle, depth)
	r.transpose(dst, stride, turned, n)
	if border {
		for x := range n {
			v := int(top[1]) + (int(left[1+x])-int(left[0]))>>1
			dst[x] = T(min(max(v, 0), 1<<depth-1))
		}
	}
}

func planarScalar[T sample](dst []T, stride int, top, left *[80]T, lg, depth int) {
	n := 1 << lg
	tr, bl := uint32(top[n+1]), uint32(left[n+1])
	for y := range n {
		row := dst[y*stride:][:n]
		l := uint32(left[1+y])
		for x := range row {
			row[x] = T((uint32(n-1-x)*l + uint32(x+1)*tr + uint32(n-1-y)*uint32(top[1+x]) + uint32(y+1)*bl + uint32(n)) >> (lg + 1))
		}
	}
}

// slantScalar predicts from line, whose index 32 is the corner.
func slantScalar[T sample](dst []T, stride int, line *[113]T, n, angle, depth int) {
	for y := range n {
		pos := (y + 1) * angle
		f := uint32(pos & 31)
		src := line[33+pos>>5:][:n+1]
		row := dst[y*stride:][:n]
		if f == 0 {
			copy(row, src)
			continue
		}
		for x := range row {
			row[x] = T(((32-f)*uint32(src[x]) + f*uint32(src[x+1]) + 16) >> 5)
		}
	}
}

func transposeScalar[T sample](dst []T, stride int, src []T, n int) {
	for y := range n {
		row := dst[y*stride:][:n]
		for x := range row {
			row[x] = src[x*n+y]
		}
	}
}
