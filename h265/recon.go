package h265

import "slices"

// reconstructor turns what the worker parses into samples.
type reconstructor interface {
	start(w *worker)
	predict(w *worker, x, y, lg, c, mode int)
	residual(w *worker, x, y, lg, c, scale int, coded bool)
	raw(w *worker, r *bitReader, x, y, lg int)
	inter(w *worker, x, y, pw, ph int, m *motion)
	conceal(w *worker, from *picture, x, y, bw, bh int)
	keepLine(w *worker, x, y int)
	filter(w *worker, row int)
}

// recon is the reconstructor for samples of one type.
type recon[T sample] struct {
	p      [3][]T
	stride [3]int
	planes int
	kernels[T]

	edges edges[T]
	line  [2][3][]T // the last lines of two rows of blocks, before the filters

	pred [2][64 * 64]int16 // predictions with 14 bits
	rows scratch
	wide [2][64 * 64]int32        // the same for very deep samples
	edge [(64 + 7) * edgeStride]T // blocks that reach over the edge of a picture

	beta, tc [4]int32
	above    [3][]T // the line before the next ones to offset, unchanged
	buf      []T
	offsets  [5]int16
}

const (
	predStride = 64
	edgeStride = 64 + 7 + 25
)

func (r *recon[T]) start(w *worker) {
	s := w.sps
	r.p, r.stride = *planes[T](w.picture), w.stride
	r.planes = 3
	if s.arrayType() == 0 {
		r.planes = 1
	}
	if r.kernels.luma == nil {
		r.kernels = newKernels[T]()
	}
	for c := range r.planes {
		n := r.stride[c] + margin
		for i := range r.line {
			r.line[i][c] = slices.Grow(r.line[i][c][:0], n)[:n]
		}
		r.above[c] = slices.Grow(r.above[c][:0], n)[:n]
	}
	n := (r.stride[0] + 2 + margin) * (1<<s.ctb + 2)
	r.buf = slices.Grow(r.buf[:0], n)[:n]
}

// scales returns the subsampling of a plane.
func (s *sps) scales(c int) (sx, sy int) {
	if c == 0 {
		return 0, 0
	}
	return s.subX, s.subY
}

// share makes r work on the picture of another one.
func (r *recon[T]) share(o *recon[T]) {
	r.p, r.stride, r.planes, r.line, r.kernels = o.p, o.stride, o.planes, o.line, o.kernels
}

// keepLine copies the last line of a coding tree block, which predicts the
// blocks below, before the filters change it.
func (r *recon[T]) keepLine(w *worker, x, y int) {
	s := w.sps
	bottom := (y + 1) << s.ctb
	if bottom >= s.h {
		return
	}
	for c := range r.planes {
		sx, sy := s.scales(c)
		from, to := x<<s.ctb>>sx, min((x+1)<<s.ctb>>sx, r.stride[c])
		copy(r.line[y&1][c][from:to], r.p[c][(bottom>>sy-1)*r.stride[c]+from:])
	}
}

func (r *recon[T]) raw(w *worker, b *bitReader, x, y, lg int) {
	s := w.sps
	for c := range r.planes {
		sx, sy := s.scales(c)
		depth := s.pcmDepth[min(c, 1)]
		up := s.depth[min(c, 1)] - depth
		for j := range 1 << lg >> sy {
			row := r.p[c][(y>>sy+j)*r.stride[c]+x>>sx:][:1<<lg>>sx]
			for i := range row {
				row[i] = T(b.bits(depth) << up)
			}
		}
	}
}

// conceal copies a block from another picture, or makes it gray.
func (r *recon[T]) conceal(w *worker, from *picture, x, y, bw, bh int) {
	s := w.sps
	for c := range r.planes {
		sx, sy := s.scales(c)
		for j := y >> sy; j < (y+bh)>>sy; j++ {
			o := j*r.stride[c] + x>>sx
			row := r.p[c][o:][:bw>>sx]
			if from != nil {
				copy(row, planes[T](from)[c][o:])
			} else {
				spread(row, T(1)<<(s.depth[min(c, 1)]-1))
			}
		}
	}
}

// reconstruct predicts a transform block and adds its residual. scale tells
// how much of the luma residual to add to a chroma block, in eighths.
func (w *worker) reconstruct(x, y, lg, c, mode int, coded bool, scale int) {
	if w.intra {
		w.rec.predict(w, x, y, lg, c, mode)
	}
	if coded {
		w.readCoefs(lg, c, mode)
	}
	if coded || scale != 0 {
		w.rec.residual(w, x, y, lg, c, scale, coded)
	}
}

// residual transforms the block in w.coefs, which it clears, and adds the
// result to a prediction.
func (r *recon[T]) residual(w *worker, x, y, lg, c, scale int, coded bool) {
	s := w.sps
	n := 1 << lg
	depth := s.depth[min(c, 1)]
	top := int32(1)<<depth - 1
	stride := r.stride[c]
	dst := r.p[c][y*stride+x:]
	res := w.coefs[:n*n]
	if !coded {
		w.cross(res, scale)
		addResidual(dst, stride, res, n, top)
		clear(res)
		return
	}
	keep := c == 0 && w.pps.crossComponent
	sine := lg == 2 && c == 0 && w.intra
	b := &w.block
	switch {
	case w.bypassed, b.skip:
		if s.skipRotation && lg == 2 && w.intra {
			slices.Reverse(res)
		}
		if !w.bypassed {
			shift, up := 20-depth, 5+lg
			if s.extended {
				shift = max(shift, 11)
				up = min(5, shift-2) + lg
			}
			unscaled(res, up, shift)
		}
		if b.along != 0 {
			accumulate(res, n, b.along == 2)
		}
	case b.maxX|b.maxY == 0 && !sine && !s.extended:
		v := (res[0]*64 + 64) >> 7
		sh := uint(20 - depth)
		v = (v*64 + int32(1)<<(sh-1)) >> sh
		if !keep && scale == 0 {
			res[0] = 0
			r.addFlat(dst, stride, n, v, top)
			return
		}
		for i := range res {
			res[i] = v
		}
	case s.extended && depth > 9:
		shift, lo := max(20-depth, 11), int64(-1)<<max(15, depth+6)
		transformWide(res, lg, sine, shift, lo)
	case sine:
		sine4(res, 20-depth)
	case lg == 2:
		cosine4(res, 20-depth)
	default:
		if !keep && scale == 0 {
			t := &w.inputs
			t.columns(res, lg, b.maxX, b.maxY)
			for y := range b.maxY + 1 {
				clear(res[y*n:][:b.maxX+1])
			}
			for y := 0; y < n; y += 8 {
				t.row(y, lg, b.maxX, 20-depth)
				r.addLanes(dst[y*stride:], stride, t.out[:8*n], n, top)
			}
			return
		}
		inverse(res, lg, b.maxX, b.maxY, 20-depth, &w.inputs)
	}
	if keep {
		copy(w.luma[:], res)
	}
	if scale != 0 {
		w.cross(res, scale)
	}
	addResidual(dst, stride, res, n, top)
	clear(res)
}

// cross adds a share of the luma residual.
func (w *worker) cross(res []int32, scale int) {
	d := &w.sps.depth
	for i, v := range w.luma[:len(res)] {
		res[i] += int32(int64(scale) * (int64(v) << d[1] >> d[0]) >> 3)
	}
}

// accumulate adds to each residual the one before it in its row or column.
func accumulate(res []int32, n int, down bool) {
	for i := range res {
		if down && i >= n {
			res[i] += res[i-n]
		} else if !down && i&(n-1) != 0 {
			res[i] += res[i-1]
		}
	}
}

func unscaled(res []int32, up, shift int) {
	for i, v := range res {
		if v != 0 {
			res[i] = int32((int64(v)<<up + int64(1)<<(shift-1)) >> shift)
		}
	}
}

func addResidual[T sample](dst []T, stride int, res []int32, n int, top int32) {
	for y := range n {
		row, r := dst[y*stride:][:n], res[y*n:][:n]
		for x := range row {
			row[x] = T(min(max(int32(row[x])+r[x], 0), top))
		}
	}
}
