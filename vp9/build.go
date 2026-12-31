package vp9

// builder makes the samples of pictures.
type builder[T sample] struct {
	j   *job
	pix [3][]T

	// The last lines of the row of superblocks above, before the loop filter.
	lines [3][]T
	// unfiltered is set if the picture itself still has them, as in the encoder.
	unfiltered bool

	kernels kernels[T]
	above   [1 + 64]T // the samples above a transform, after the one at the corner
	left    [32]T
	edge    [edgeStride * (64 + 8)]T
	rows    [64 * (64 + 8)]T
	block   [64 * 64]T
	scaled  *scaledSpace[T]

	coeffs [1024]int16
	space  transformSpace
	deep   *deepSpace // if samples have more than 8 bits
	filter filterSpace
}

func newBuilder[T sample]() *builder[T] {
	b := &builder[T]{kernels: newKernels[T]()}
	return b
}

func (b *builder[T]) build(j *job) {
	b.j = j
	p := j.p
	b.pix = planesOf[T](p)
	for c := range b.lines {
		b.lines[c] = resize(b.lines[c], p.stride[c])
	}
	if j.h.depth > 8 && b.deep == nil {
		b.deep = new(deepSpace)
	}
	b.filter.prepare(&j.h)
	rows := (j.rows + 7) >> 3
	for y := range rows {
		for i := range 1 << j.h.logCols {
			t := &j.tiles[i]
			tokens := t.tokens[t.begins[y].tokens:]
			for _, at := range t.order[t.begins[y].order:t.begins[y+1].order] {
				k := &j.blocks[at]
				if k.inter() {
					tokens = b.inter(k, tokens)
				} else {
					tokens = b.intra(k, tokens, t.x0)
				}
			}
		}
		for c := range b.pix {
			stride := p.stride[c]
			if end := (y + 1) * 64 >> p.shiftY(c); end <= p.rows[c] {
				copy(b.lines[c], b.pix[c][(end-1)*stride:][:stride])
			}
		}
		if j.h.loop.level > 0 {
			b.filterRow(y)
			p.Advance(64*y + 48)
		} else {
			p.Advance(64*y + 64)
		}
	}
	b.j, b.pix = nil, [3][]T{}
}

func planesOf[T sample](p *picture) [3][]T { return *planesIn[T](p) }

func planesIn[T sample](p *picture) *[3][]T {
	if q, ok := any(&p.p8).(*[3][]T); ok {
		return q
	}
	return any(&p.p16).(*[3][]T)
}

func (p *picture) shiftY(c int) int {
	if c == 0 {
		return 0
	}
	return p.ssy
}

func (p *picture) shiftX(c int) int {
	if c == 0 {
		return 0
	}
	return p.ssx
}

// intra makes a block that does not move.
func (b *builder[T]) intra(k *block, tokens []uint32, x0 int) []uint32 {
	j := b.j
	p := j.p
	for c := range 3 {
		ssx, ssy, tx := p.shiftX(c), p.shiftY(c), int(k.tx)
		if c > 0 {
			tx = int(k.utx)
		}
		w, h := j.visible(k, ssx, ssy)
		wide := max(int(unitsWide[k.size])*2>>ssx, 1)
		n := 1 << tx
		px, py := int(k.x)*8>>ssx, int(k.y)*8>>ssy
		for y := 0; y < h; y += n {
			for x := 0; x < w; x += n {
				mode := k.uv
				if c == 0 {
					mode = k.mode
					if k.size < block8x8 {
						mode = k.modes[2*y+x]
					}
				}
				b.predictIntra(b.pix[c][(py+4*y)*p.stride[c]+px+4*x:], p.stride[c], c, px+4*x, py+4*y, mode, tx, x > 0 || int(k.x) > x0, x+n < wide)
				if k.coded {
					kind := dctDct
					if c == 0 && tx < tx32 {
						kind = int(modeTransform[mode])
					}
					tokens = b.addTransform(c, px+4*x, py+4*y, tx, kind, tokens)
				}
			}
		}
	}
	return tokens
}

// inter makes a block that moves.
func (b *builder[T]) inter(k *block, tokens []uint32) []uint32 {
	j := b.j
	p := j.p
	b.predictInter(k)
	if !k.coded {
		return tokens
	}
	for c := range 3 {
		ssx, ssy, tx := p.shiftX(c), p.shiftY(c), int(k.tx)
		if c > 0 {
			tx = int(k.utx)
		}
		w, h := j.visible(k, ssx, ssy)
		n := 1 << tx
		px, py := int(k.x)*8>>ssx, int(k.y)*8>>ssy
		for y := 0; y < h; y += n {
			for x := 0; x < w; x += n {
				tokens = b.addTransform(c, px+4*x, py+4*y, tx, dctDct, tokens)
			}
		}
	}
	return tokens
}

// addTransform adds the next coefficients to the samples.
func (b *builder[T]) addTransform(c, x, y, tx, kind int, tokens []uint32) []uint32 {
	n := int(tokens[0] & (1<<tokenCount - 1))
	if n == 0 {
		return tokens[1:]
	}
	mask := int(tokens[0] >> tokenCount)
	stride := b.j.p.stride[c]
	dst := b.pix[c][y*stride+x:]
	lossless := b.j.h.lossless
	if b.j.h.depth > 8 {
		for i := range n {
			b.deep.coeffs[tokens[1+2*i]&1023] = int32(tokens[2+2*i])
		}
		out := any(dst).([]uint16)
		if lossless {
			hadamard(out, stride, b.deep.coeffs[:], mask, b.j.h.depth)
		} else {
			inverseDeep(out, stride, tx, kind, mask, b.j.h.depth, b.deep)
		}
		clear(b.deep.coeffs[:(mask|(lineLen-1))+1])
		return tokens[1+2*n:]
	}
	for _, t := range tokens[1 : 1+n] {
		b.coeffs[t>>16&1023] = int16(t)
	}
	out := any(dst).([]uint8)
	if lossless {
		hadamard(out, stride, b.coeffs[:], mask, 8)
	} else {
		inverse(out, stride, &b.coeffs, tx, kind, mask, &b.space)
	}
	clear(b.coeffs[:(mask|(lineLen-1))+1])
	return tokens[1+n:]
}
