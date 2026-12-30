package av1

// builder makes the samples of pictures.
type builder[T sample] struct {
	d     *job
	k     kernels[T]
	out   [3]plane[T] // of the picture
	pl    [3]plane[T] // the same, or of lower width before super-resolution
	depth int
	maxv  int32

	// The last lines of the row of superblocks above, before any filter. Each
	// starts with one unused sample.
	lines      [3][]T
	unfiltered bool // the picture itself still has them

	// Bounds of the tile in units of four samples.
	x0, x1, y0, y1 int

	edge edgeBuf // samples around a block, corner at edgeMid
	turn edgeBuf
	left edgeBuf
	flip edgeBuf
	side [2][64*64 + 16]T // predictions with lines and columns exchanged
	ac   [32 * 32]int16
	tx   txScratch
	pal  [8]T

	inter  *interSpace[T]
	filter filterSpace[T]
}

const edgeMid = 160

// cursor walks through the parser output.
type cursor struct {
	o     *output
	tx    int
	coef  int
	color int
	index int
	warp  int
}

func (r *builder[T]) build(d *job) {
	r.d = d
	if r.depth != d.s.bitDepth {
		r.depth, r.maxv = d.s.bitDepth, int32(d.maxv)
		r.k = newKernels[T](r.depth)
	}
	r.startFilters()
	if !d.h.intra && r.inter == nil {
		r.inter = new(interSpace[T])
	}
	for p := range d.planes() {
		r.lines[p] = resize(r.lines[p], r.pl[p].stride+1)
	}
	damaged := d.p.damaged.Load()
	if damaged {
		wipe(r.pl, r.depth)
	}
	cursors := make([]cursor, d.h.tileCols)
	row := 0
	for i := range d.h.tileRows {
		tiles := d.tiles[i*d.h.tileCols:][:d.h.tileCols]
		for k, t := range tiles {
			cursors[k] = cursor{o: &t.out}
		}
		for y := tiles[0].y0; y < tiles[0].y1; y += d.sbStep {
			for k, t := range tiles {
				at := (y - t.y0) / d.sbStep
				if at+1 >= len(t.out.rows) {
					continue // the data is damaged
				}
				r.x0, r.x1, r.y0, r.y1 = t.x0, t.x1, t.y0, t.y1
				blocks := t.out.blocks[t.out.rows[at]:t.out.rows[at+1]]
				for b := range blocks {
					d.mark(&blocks[b])
					if blocks[b].inter {
						r.interBlock(&cursors[k], &blocks[b])
					} else {
						r.block(&cursors[k], &blocks[b])
					}
				}
			}
			if damaged {
				r.clearGaps(tiles, y)
			}
			row++
			for p := range d.planes() {
				pl := &r.pl[p]
				end := row * d.sbStep * 4 >> subOf(p, d.sy)
				copy(r.lines[p][1:], pl.pix[(end-1)*pl.stride:][:pl.stride])
			}
			r.filterRow(min(y+d.sbStep, d.bh))
		}
	}
	r.d, r.pl, r.out = nil, [3]plane[T]{}, [3]plane[T]{}
}

// clearGaps makes what is missing in the row of superblocks at line y gray, and
// keeps the filters away from it. Predictions write a few samples past their
// blocks, where the next block would replace them, and the notes for the
// filters are those of an earlier frame.
func (r *builder[T]) clearGaps(tiles []*tile, y int) {
	d := r.d
	h := min(d.sbStep, d.bh-y)
	there := make([]bool, d.bw*h)
	for _, t := range tiles {
		at := (y - t.y0) / d.sbStep
		if at+1 >= len(t.out.rows) {
			continue
		}
		for _, b := range t.out.blocks[t.out.rows[at]:t.out.rows[at+1]] {
			dim := &blockDimensions[b.bs]
			w4 := min(int(dim[0]), d.bw-int(b.bx))
			for i := int(b.by) - y; i < min(int(b.by)-y+int(dim[1]), h); i++ {
				fill(there[i*d.bw+int(b.bx):][:w4], true)
			}
		}
	}
	for i, ok := range there {
		if ok {
			continue
		}
		x4, y4 := i%d.bw, y+i/d.bw
		for p := range d.planes() {
			sx, sy := subOf(p, d.sx), subOf(p, d.sy)
			dst, st := r.at(p, x4>>sx, y4>>sy)
			flat(dst, st, 4, 4, T(1)<<(r.depth-1))
			if m := d.lf[min(p, 1)]; m != nil {
				m[y4>>sy*(d.bw>>sx)+x4>>sx] = 0
			}
		}
		if d.lvl != nil {
			d.lvl[y4*d.bw+x4] = [4]uint8{}
		}
	}
}

// block rebuilds a block that is predicted from its surroundings.
func (r *builder[T]) block(c *cursor, b *block) {
	d := r.d
	bx, by := int(b.bx), int(b.by)
	dim := &blockDimensions[b.bs]
	bw4, bh4 := int(dim[0]), int(dim[1])
	w4, h4 := min(bw4, d.bw-bx), min(bh4, d.bh-by)
	cw4, ch4 := (w4+d.sx)>>d.sx, (h4+d.sy)>>d.sy
	cbw, cbh := (bw4+d.sx)>>d.sx*4, (bh4+d.sy)>>d.sy*4
	cx, cy := bx>>d.sx, by>>d.sy

	if n := int(b.pal[0]); n > 0 {
		r.palette(0, bx*4, by*4, bw4*4, bh4*4, c.colors(n), c.indices(bw4*bh4*16))
	}
	var uvIndex []uint8
	var uvColors []uint16
	if n := int(b.pal[1]); n > 0 {
		uvColors = c.colors(2 * n)
		uvIndex = c.indices(cbw * cbh)
	}
	td, ud := &txDims[b.tx], &txDims[b.uvtx]
	tw, th, uw, uh := int(td.w), int(td.h), int(ud.w), int(ud.h)

	for y0 := 0; y0 < h4; y0 += 16 {
		yEnd := min(h4, y0+16)
		for x0 := 0; x0 < w4; x0 += 16 {
			xEnd := min(w4, x0+16)
			tr := x0+16 < w4 || y0 == 0 && b.edges&hasTR444 != 0
			bl := x0 == 0 && (y0+16 < h4 || b.edges&hasBL444 != 0)
			for y := y0; y < yEnd; y += th {
				for x := x0; x < xEnd; x += tw {
					if b.pal[0] == 0 {
						tr := y == y0 && tr || x+tw < xEnd
						bl := x == x0 && (bl || y+th < yEnd)
						dst, st := r.at(0, bx+x, by+y)
						r.predict(dst, st, 0, int(b.yMode), int(b.yAngle), bx+x, by+y, tw, th, tr, bl, b.smoothY)
					}
					if !b.skip {
						r.addResidual(c, int(b.tx), 0, bx+x, by+y)
					}
				}
			}
			if !b.chroma {
				continue
			}
			mode, angle := int(b.uvMode), int(b.uvAngle)
			if mode == cflPred {
				mode = dcPred
				if x0|y0 == 0 {
					// Luma samples beyond the last transform are replicated.
					right := (cw4<<d.sx + tw - 1) &^ (tw - 1) >> d.sx * 4
					bottom := (ch4<<d.sy + th - 1) &^ (th - 1) >> d.sy * 4
					r.lumaAC(cx, cy, cbw, cbh, min(right, cbw), min(bottom, cbh))
				}
			} else if n := int(b.pal[1]); n > 0 && x0|y0 == 0 {
				r.palette(1, cx*4, cy*4, cbw, cbh, uvColors[:n], uvIndex)
				r.palette(2, cx*4, cy*4, cbw, cbh, uvColors[n:], uvIndex)
			}
			cx0, cy0 := x0>>d.sx, y0>>d.sy
			cxEnd, cyEnd := min(cw4, (x0+16)>>d.sx), min(ch4, (y0+16)>>d.sy)
			trBit, blBit := uint8(hasTR420)>>(d.layout-1), uint8(hasBL420)>>(d.layout-1)
			tr = (x0+16)>>d.sx < cw4 || y0 == 0 && b.edges&trBit != 0
			bl = x0 == 0 && ((y0+16)>>d.sy < ch4 || b.edges&blBit != 0)
			for p := 1; p < 3; p++ {
				for y := cy0; y < cyEnd; y += uh {
					for x := cx0; x < cxEnd; x += uw {
						if b.pal[1] == 0 {
							tr := y == cy0 && tr || x+uw < cxEnd
							bl := x == cx0 && (bl || y+uh < cyEnd)
							dst, st := r.at(p, cx+x, cy+y)
							r.predict(dst, st, p, mode, angle, cx+x, cy+y, uw, uh, tr, bl, b.smoothC)
							if b.uvMode == cflPred && b.cfl[p-1] != 0 {
								r.k.addAC(dst, st, r.ac[:], uw*4, uh*4, int32(b.cfl[p-1]), r.maxv)
							}
						}
						if !b.skip {
							r.addResidual(c, int(b.uvtx), p, cx+x, cy+y)
						}
					}
				}
			}
		}
	}
}

// at returns the samples of a plane from a position in units of four samples.
func (r *builder[T]) at(p, x4, y4 int) ([]T, int) {
	pl := &r.pl[p]
	return pl.pix[y4*4*pl.stride+x4*4:], pl.stride
}

func (c *cursor) colors(n int) []uint16 {
	s := c.o.colors[c.color:][:n]
	c.color += n
	return s
}

func (c *cursor) indices(n int) []uint8 {
	s := c.o.index[c.index:][:n]
	c.index += n
	return s
}

func (r *builder[T]) addResidual(c *cursor, tx, p, x4, y4 int) {
	t := &c.o.tx[c.tx]
	c.tx++
	if t.n == 0 {
		return
	}
	coefs := c.o.coef[c.coef:][:t.n]
	c.coef += int(t.n)
	dst, st := r.at(p, x4, y4)
	addTransform(&r.k, dst, st, coefs, tx, int(t.typ), r.depth, &r.tx)
}

func (r *builder[T]) palette(p, x, y, w, h int, colors []uint16, index []uint8) {
	for i, v := range colors {
		r.pal[i&7] = T(v)
	}
	pl := &r.pl[p]
	r.k.palette(pl.pix[y*pl.stride+x:], pl.stride, index, w, h, &r.pal)
}

func putPalette[T sample](dst []T, st int, index []uint8, w, h int, colors *[8]T) {
	for y := range h {
		out := dst[y*st:][:w]
		for x, v := range index[y*w:][:w] {
			out[x] = colors[v&7]
		}
	}
}

// lumaAC prepares the zero-mean, subsampled luma block that chroma from luma
// prediction scales. Only w by h samples exist, the rest repeat them.
func (r *builder[T]) lumaAC(cx, cy, bw, bh, w, h int) {
	d := r.d
	pl := &r.pl[0]
	src := pl.pix[cy*4<<d.sy*pl.stride+cx*4<<d.sx:]
	sum := 0
	for y := range bh {
		row := r.ac[y*bw:][:bw]
		if y >= h {
			copy(row, r.ac[(y-1)*bw:])
			continue
		}
		s := src[y<<d.sy*pl.stride:]
		switch d.layout {
		case layout420:
			s0, s1 := s[:2*w], s[pl.stride:][:2*w]
			for x := range row[:w] {
				row[x] = (int16(s0[2*x]) + int16(s0[2*x+1]) + int16(s1[2*x]) + int16(s1[2*x+1])) << 1
			}
		case layout422:
			for x := range row[:w] {
				row[x] = (int16(s[2*x]) + int16(s[2*x+1])) << 2
			}
		default:
			for x, v := range s[:w] {
				row[x] = int16(v) << 3
			}
		}
		if w < bw {
			fill(row[w:], row[w-1])
		}
	}
	ac := r.ac[:bw*bh]
	for _, v := range ac {
		sum += int(v)
	}
	n := log2(uint32(len(ac)))
	avg := int16((sum + 1<<n>>1) >> n)
	for i := range ac {
		ac[i] -= avg
	}
}

// addAC adds the scaled luma detail to a flat prediction.
func addAC[T sample](dst []T, stride int, ac []int16, w, h int, alpha, maxv int32) {
	dc := int32(dst[0])
	for y := range h {
		row := dst[y*stride:][:w]
		for x, a := range ac[y*w:][:w] {
			v := alpha * int32(a)
			s := v >> 31
			v = (((v^s)-s+32)>>6 ^ s) - s
			row[x] = T(min(max(dc+v, 0), maxv))
		}
	}
}
