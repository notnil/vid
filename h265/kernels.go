package h265

// kernels are the inner loops for one type of samples. They have scalar
// versions and, for up to 12 bits, vector versions.
type kernels[T sample] struct {
	// luma and chroma interpolate w x h samples from src[o] on and return them
	// with 14 bits. They look at the samples around the block as well. Down is
	// the number of bits beyond eight, and t is a place for rows in between.
	luma   func(dst []int16, src []T, o, ss, w, h, fx, fy int, down uint, t *scratch)
	chroma func(dst []int16, src []T, o, ss, w, h, fx, fy int, down uint, t *scratch)
	// put rounds a prediction, and mix the average of two.
	put func(dst []T, ds int, p []int16, w, h int, down uint, top int32)
	mix func(dst []T, ds int, p, q []int16, w, h int, down uint, top int32)
	// weigh scales a prediction, and blend mixes two. The offset of blend
	// is in halves.
	weigh func(dst []T, ds int, p []int16, w, h int, weight, offset int32, down uint, top int32)
	blend func(dst []T, ds int, p, q []int16, w, h int, w0, w1, offset int32, down uint, top int32)

	// addLanes adds residuals to eight lines. lanes holds the n columns one
	// after the other.
	addLanes func(dst []T, stride int, lanes []int32, n int, top int32)
	addFlat  func(dst []T, stride, n int, v, top int32)

	planar    func(dst []T, stride int, top, left *[80]T, lg, depth int)
	slant     func(dst []T, stride int, line *[113]T, n, angle, depth int)
	transpose func(dst []T, stride int, src []T, n int)

	// The deblocking filters change the lines on both sides of the edge
	// before p[at]. Across is the step over the edge, and along the one to the
	// next line. The limits hold for a quarter of the lines each; nothing
	// changes where they are zero.
	edgeLuma   func(p []T, at, across, along int, beta, tc *[4]int32, top int32)
	edgeChroma func(p []T, at, across, along, n int, tc *[4]int32, top int32)

	// The adaptive offsets take w x h samples from src[o] on. The neighbors
	// that count for saoEdges are d before and after.
	saoBands func(dst []T, ds int, src []T, o, ss, w, h int, offset *[4]int16, first, depth int)
	saoEdges func(dst []T, ds int, src []T, o, ss, d, w, h int, offsets *[5]int16, top int32)
}

// scratch holds the rows between a horizontal and a vertical filter.
type scratch = [(64 + 8) * predStride]int16

func newKernels[T sample]() (k kernels[T]) {
	scalarKernels(&k)
	vectorize(&k)
	return k
}

func scalarKernels[T sample](k *kernels[T]) {
	*k = kernels[T]{
		luma: func(dst []int16, src []T, o, ss, w, h, fx, fy int, down uint, _ *scratch) {
			interpolate(dst, src, o, ss, w, h, lumaTaps[fx][:], lumaTaps[fy][:], fx, fy, down, 6-down)
		},
		chroma: func(dst []int16, src []T, o, ss, w, h, fx, fy int, down uint, _ *scratch) {
			interpolate(dst, src, o, ss, w, h, chromaTaps[fx][:], chromaTaps[fy][:], fx, fy, down, 6-down)
		},
		put:        putScalar[T],
		mix:        mixScalar[T],
		weigh:      weighScalar[T],
		blend:      blendScalar[T],
		addLanes:   addLanesScalar[T],
		addFlat:    addFlatScalar[T],
		planar:     planarScalar[T],
		slant:      slantScalar[T],
		transpose:  transposeScalar[T],
		edgeLuma:   edgeLumaScalar[T],
		edgeChroma: edgeChromaScalar[T],
		saoBands:   saoBandsScalar[T],
		saoEdges:   saoEdgesScalar[T],
	}
}

// lumaTaps and chromaTaps are the interpolation filters by quarters and
// eighths of a sample.
var lumaTaps = [4][8]int32{
	{0, 0, 0, 64},
	{-1, 4, -10, 58, 17, -5, 1, 0},
	{-1, 4, -11, 40, 40, -11, 4, -1},
	{0, 1, -5, 17, 58, -10, 4, -1},
}

var chromaTaps = [8][4]int32{
	{0, 64, 0, 0},
	{-2, 58, 10, -2},
	{-4, 54, 16, -2},
	{-6, 46, 28, -4},
	{-4, 36, 36, -4},
	{-4, 28, 46, -6},
	{-2, 16, 54, -4},
	{-2, 10, 58, -2},
}

// interpolate applies a horizontal and a vertical filter. Down and up are the
// shifts after the first filter and of samples that no filter changes.
func interpolate[T sample, P int16 | int32](dst []P, src []T, o, ss, w, h int, taps, tapsV []int32, fx, fy int, down, up uint) {
	n := len(taps)
	before := n/2 - 1
	if fy == 0 {
		for y := range h {
			row := dst[y*predStride:][:w]
			for x := range row {
				at := o + y*ss + x
				if fx == 0 {
					row[x] = P(int32(src[at]) << up)
					continue
				}
				v := int32(0)
				for k, t := range taps {
					v += t * int32(src[at-before+k])
				}
				row[x] = P(v >> down)
			}
		}
		return
	}
	if fx == 0 {
		for y := range h {
			row := dst[y*predStride:][:w]
			for x := range row {
				at := o + (y-before)*ss + x
				v := int32(0)
				for k, t := range tapsV {
					v += t * int32(src[at+k*ss])
				}
				row[x] = P(v >> down)
			}
		}
		return
	}
	var t [(64 + 7) * 64]int32
	for y := range h + n - 1 {
		for x := range w {
			at := o + (y-before)*ss + x - before
			v := int32(0)
			for k, c := range taps {
				v += c * int32(src[at+k])
			}
			t[y*64+x] = v >> down
		}
	}
	for y := range h {
		row := dst[y*predStride:][:w]
		for x := range row {
			v := int32(0)
			for k, c := range tapsV {
				v += c * t[(y+k)*64+x]
			}
			row[x] = P(v >> 6)
		}
	}
}

func putScalar[T sample](dst []T, ds int, p []int16, w, h int, down uint, top int32) {
	round := int32(1) << down >> 1
	for y := range h {
		row, s := dst[y*ds:][:w], p[y*predStride:][:w]
		for x := range row {
			row[x] = T(min(max((int32(s[x])+round)>>down, 0), top))
		}
	}
}

func mixScalar[T sample](dst []T, ds int, p, q []int16, w, h int, down uint, top int32) {
	round := int32(1) << down >> 1
	for y := range h {
		row, s, t := dst[y*ds:][:w], p[y*predStride:][:w], q[y*predStride:][:w]
		for x := range row {
			row[x] = T(min(max((int32(s[x])+int32(t[x])+round)>>down, 0), top))
		}
	}
}

func weighScalar[T sample](dst []T, ds int, p []int16, w, h int, weight, offset int32, down uint, top int32) {
	round := int32(1) << down >> 1
	for y := range h {
		row, s := dst[y*ds:][:w], p[y*predStride:][:w]
		for x := range row {
			row[x] = T(min(max((int32(s[x])*weight+round)>>down+offset, 0), top))
		}
	}
}

func blendScalar[T sample](dst []T, ds int, p, q []int16, w, h int, w0, w1, offset int32, down uint, top int32) {
	round := offset << down
	for y := range h {
		row, s, t := dst[y*ds:][:w], p[y*predStride:][:w], q[y*predStride:][:w]
		for x := range row {
			row[x] = T(min(max((int32(s[x])*w0+int32(t[x])*w1+round)>>(down+1), 0), top))
		}
	}
}

func addLanesScalar[T sample](dst []T, stride int, lanes []int32, n int, top int32) {
	for y := range 8 {
		row := dst[y*stride:][:n]
		for x := range row {
			row[x] = T(min(max(int32(row[x])+lanes[x*8+y], 0), top))
		}
	}
}

func addFlatScalar[T sample](dst []T, stride, n int, v, top int32) {
	for y := range n {
		row := dst[y*stride:][:n]
		for x := range row {
			row[x] = T(min(max(int32(row[x])+v, 0), top))
		}
	}
}

// saoBandsScalar adds an offset to the samples in four of the thirty-two bands
// of values, from the given first one on.
func saoBandsScalar[T sample](dst []T, ds int, src []T, o, ss, w, h int, offset *[4]int16, first, depth int) {
	var table [32]int32
	for i, v := range offset {
		table[(first+i)&31] = int32(v)
	}
	shift, top := uint(depth-5), int32(1)<<depth-1
	for y := range h {
		row := dst[y*ds:][:w]
		for i, v := range src[o+y*ss:][:w] {
			row[i] = T(min(max(int32(v)+table[v>>shift&31], 0), top))
		}
	}
}

// saoEdgesScalar compares each sample with a neighbor on both sides. offsets
// holds what to add for a valley, a concave corner, nothing, a convex corner
// and a peak.
func saoEdgesScalar[T sample](dst []T, ds int, src []T, o, ss, d, w, h int, offsets *[5]int16, top int32) {
	for y := range h {
		at := o + y*ss
		row, a, b := dst[y*ds:][:w], src[at-d:][:w], src[at+d:][:w]
		for i, v := range src[at:][:w] {
			k := 2 + sign(v, a[i]) + sign(v, b[i])
			row[i] = T(min(max(int32(v)+int32(offsets[k]), 0), top))
		}
	}
}

func sign[T sample](a, b T) int {
	switch {
	case a > b:
		return 1
	case a < b:
		return -1
	}
	return 0
}

func clip3(v, lo, hi int32) int32 { return min(max(v, lo), hi) }

func edgeLumaScalar[T sample](p []T, at, across, along int, beta, tc *[4]int32, top int32) {
	for i := range 4 {
		if beta[i] > 0 {
			edgeLuma4(p, at+4*i*along, across, along, beta[i], tc[i], top, false, false)
		}
	}
}

// edgeLuma4 filters four lines across an edge. The samples on either side
// can be kept as they are.
func edgeLuma4[T sample](pix []T, at, s, st int, beta, tc, top int32, keepP, keepQ bool) {
	pix = pix[at-4*s:]
	_ = pix[3*st+7*s]
	at = 4 * s
	gap := func(a, b int32) int32 { return max(a-b, b-a) }
	second := func(o, d int) int32 {
		return gap(int32(pix[o+2*d])+int32(pix[o]), 2*int32(pix[o+d]))
	}
	end := at + 3*st
	dp0, dp3 := second(at-s, -s), second(end-s, -s)
	dq0, dq3 := second(at, s), second(end, s)
	if dp0+dp3+dq0+dq3 >= beta {
		return
	}
	strong := func(o int, d int32) bool {
		p0, q0 := int32(pix[o-s]), int32(pix[o])
		return 2*d < beta>>2 && gap(int32(pix[o-4*s]), p0)+gap(int32(pix[o+3*s]), q0) < beta>>3 &&
			gap(p0, q0) < (5*tc+1)>>1
	}
	if strong(at, dp0+dq0) && strong(end, dp3+dq3) {
		t := 2 * tc
		for range 4 {
			p3, p2, p1, p0 := int32(pix[at-4*s]), int32(pix[at-3*s]), int32(pix[at-2*s]), int32(pix[at-s])
			q0, q1, q2, q3 := int32(pix[at]), int32(pix[at+s]), int32(pix[at+2*s]), int32(pix[at+3*s])
			if !keepP {
				pix[at-s] = T(clip3((p2+2*p1+2*p0+2*q0+q1+4)>>3, p0-t, p0+t))
				pix[at-2*s] = T(clip3((p2+p1+p0+q0+2)>>2, p1-t, p1+t))
				pix[at-3*s] = T(clip3((2*p3+3*p2+p1+p0+q0+4)>>3, p2-t, p2+t))
			}
			if !keepQ {
				pix[at] = T(clip3((p1+2*p0+2*q0+2*q1+q2+4)>>3, q0-t, q0+t))
				pix[at+s] = T(clip3((p0+q0+q1+q2+2)>>2, q1-t, q1+t))
				pix[at+2*s] = T(clip3((p0+q0+q1+3*q2+2*q3+4)>>3, q2-t, q2+t))
			}
			at += st
		}
		return
	}
	side := (beta + beta>>1) >> 3
	moreP, moreQ := dp0+dp3 < side && !keepP, dq0+dq3 < side && !keepQ
	for range 4 {
		p2, p1, p0 := int32(pix[at-3*s]), int32(pix[at-2*s]), int32(pix[at-s])
		q0, q1, q2 := int32(pix[at]), int32(pix[at+s]), int32(pix[at+2*s])
		d := (9*(q0-p0) - 3*(q1-p1) + 8) >> 4
		if max(d, -d) < 10*tc {
			d = clip3(d, -tc, tc)
			if !keepP {
				pix[at-s] = T(clip3(p0+d, 0, top))
			}
			if !keepQ {
				pix[at] = T(clip3(q0-d, 0, top))
			}
			if moreP {
				pix[at-2*s] = T(clip3(p1+clip3(((p2+p0+1)>>1-p1+d)>>1, -(tc>>1), tc>>1), 0, top))
			}
			if moreQ {
				pix[at+s] = T(clip3(q1+clip3(((q2+q0+1)>>1-q1-d)>>1, -(tc>>1), tc>>1), 0, top))
			}
		}
		at += st
	}
}

func edgeChromaScalar[T sample](p []T, at, across, along, n int, tc *[4]int32, top int32) {
	for i := range 4 {
		if tc[i] > 0 {
			edgeChromaPart(p, at+n/4*i*along, across, along, n/4, tc[i], top, false, false)
		}
	}
}

func edgeChromaPart[T sample](pix []T, at, s, st, n int, tc, top int32, keepP, keepQ bool) {
	for range n {
		p1, p0, q0, q1 := int32(pix[at-2*s]), int32(pix[at-s]), int32(pix[at]), int32(pix[at+s])
		d := clip3((4*(q0-p0)+p1-q1+4)>>3, -tc, tc)
		if !keepP {
			pix[at-s] = T(clip3(p0+d, 0, top))
		}
		if !keepQ {
			pix[at] = T(clip3(q0-d, 0, top))
		}
		at += st
	}
}
