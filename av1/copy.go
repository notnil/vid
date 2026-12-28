package av1

// copyBlock parses a block predicted from an earlier part of the picture.
func (t *tile) copyBlock(b *block, w4, h4 int) bool {
	d := t.d
	dim := &blockDimensions[b.bs]
	bw4, bh4 := int(dim[0]), int(dim[1])
	t.findMVs([2]int8{0, -1}, int(b.bs), b.edges)
	v := t.stack.c[0].mv[0]
	zero := mv{}
	if v == zero {
		v = t.stack.c[1].mv[0]
	}
	if sb := d.sbStep * 4; v == zero {
		if t.by-d.sbStep < t.y0 {
			v.x = int16(-(sb + 256) * 8)
		} else {
			v.y = int16(-sb * 8)
		}
	}
	t.readMV(&v, -1)
	// The source must lie in the decoded part of the tile. Streams that break
	// this are moved to the nearest allowed position.
	left := t.bx*4 + int(v.x)>>3
	top := t.by*4 + int(v.y)>>3
	bw, bh := bw4*4, bh4*4
	minX, minY := t.x0*4, t.y0*4
	if b.chroma {
		if bw4 < 2 && d.sx != 0 {
			minX += 4
		}
		if bh4 < 2 && d.sy != 0 {
			minY += 4
		}
	}
	maxX := (t.x1 + bw4 - 1) &^ (bw4 - 1) * 4
	if left < minX {
		left = minX
	} else if left+bw > maxX {
		left = maxX - bw
	}
	top = max(top, minY)
	sb := d.sbStep * 4
	sbx, sby := t.bx*4&^(sb-1), t.by*4&^(sb-1)
	if top+bh > sby && left+bw > sbx {
		if top-minY >= top+bh-sby {
			top = sby - bh
		} else if left-minX >= left+bw-sbx {
			left = sbx - bw
		}
	}
	top = min(top, sby+sb-bh)
	if top+bh > sby && left+bw > sbx || left < 0 || top < 0 {
		return false
	}
	b.mv[0] = mv{y: int16((top - t.by*4) * 8), x: int16((left - t.bx*4) * 8)}

	t.splitTransforms(b)
	t.out.blocks = append(t.out.blocks, *b)
	t.interResidual(b, w4, h4)

	t.setGrid(&refBlock{mv: b.mv, ref: [2]int8{0, -1}, bs: b.bs}, w4, h4)
	t.markCopied(b)
	return true
}

// markCopied tells later blocks that this one has no intra prediction.
func (t *tile) markCopied(b *block) {
	d := t.d
	dim := &blockDimensions[b.bs]
	bw4, bh4 := int(dim[0]), int(dim[1])
	ax, ly := t.bx-t.x0, t.by&31
	a, l := t.above, t.left
	fill(a.txIntra[ax:ax+bw4], int8(dim[2]))
	fill(l.txIntra[ly:ly+bh4], int8(dim[3]))
	fill(a.mode[ax:ax+bw4], dcPred)
	fill(l.mode[ly:ly+bh4], dcPred)
	fill(a.palY[ax:ax+bw4], 0)
	fill(l.palY[ly:ly+bh4], 0)
	fill(a.palUV[ax:ax+bw4], 0)
	fill(l.palUV[ly:ly+bh4], 0)
	if b.chroma {
		cx, cy := ax>>d.sx, ly>>d.sy
		fill(a.uvMode[cx:cx+(bw4+d.sx)>>d.sx], dcPred)
		fill(l.uvMode[cy:cy+(bh4+d.sy)>>d.sy], dcPred)
	}
}

// splitTransforms reads how the luma transforms of a copied block split.
func (t *tile) splitTransforms(b *block) {
	h := t.d.h
	dim := &blockDimensions[b.bs]
	bw4, bh4 := int(dim[0]), int(dim[1])
	ax, ly := t.bx-t.x0, t.by&31
	b.tx = maxTxfmSizeForBs[b.bs][0]
	b.uvtx = maxTxfmSizeForBs[b.bs][t.d.layout]
	switch {
	case !b.skip && (h.lossless[t.seg] || b.tx == tx4x4):
		b.tx, b.uvtx = tx4x4, tx4x4
		fill(t.above.tx[ax:ax+bw4], tx4x4)
		fill(t.left.tx[ly:ly+bh4], tx4x4)
	case !h.txSwitchable || b.skip:
		fill(t.above.tx[ax:ax+bw4], int8(dim[2]))
		fill(t.left.tx[ly:ly+bh4], int8(dim[3]))
	default:
		td := &txDims[b.tx]
		for y := 0; y < bh4; y += int(td.h) {
			for x := 0; x < bw4; x += int(td.w) {
				t.splitTransform(b, int(b.tx), 0, x, y, x/int(td.w), y/int(td.h))
			}
		}
	}
}

func (t *tile) splitTransform(b *block, tx, depth, x, y, xo, yo int) {
	td := &txDims[tx]
	ax, ly := t.bx-t.x0+x, t.by&31+y
	split := false
	if depth < 2 && tx > tx4x4 {
		cat := 2*(tx64x64-int(td.max)) - depth
		c := b2i(t.above.tx[ax] < int8(td.lw)) + b2i(t.left.tx[ly] < int8(td.lh))
		split = t.sym.bool(&t.cdf.m.txpart[cat][c]) != 0
	}
	if split {
		b.split[depth] |= 1 << (yo*4 + xo)
		if td.max > tx8x8 {
			sub := &txDims[td.sub]
			sw, sh := int(sub.w), int(sub.h)
			for j := 0; j <= b2i(td.h >= td.w); j++ {
				for i := 0; i <= b2i(td.w >= td.h); i++ {
					if t.bx+x+i*sw < t.d.bw && t.by+y+j*sh < t.d.bh || i+j == 0 {
						t.splitTransform(b, int(td.sub), depth+1, x+i*sw, y+j*sh, 2*xo+i, 2*yo+j)
					}
				}
			}
			return
		}
		fill(t.above.tx[ax:ax+int(td.w)], tx4x4)
		fill(t.left.tx[ly:ly+int(td.h)], tx4x4)
		return
	}
	fill(t.above.tx[ax:ax+int(td.w)], int8(td.lw))
	fill(t.left.tx[ly:ly+int(td.h)], int8(td.lh))
}

// eachTransform calls fn for the luma transforms below one maximal transform
// of a copied block, in coding order.
func (d *job) eachTransform(b *block, tx, depth, x, y, xo, yo int, fn func(tx, x, y int)) {
	td := &txDims[tx]
	if depth == 2 || b.split[depth]&(1<<(yo*4+xo)) == 0 {
		fn(tx, x, y)
		return
	}
	sub := &txDims[td.sub]
	sw, sh := int(sub.w), int(sub.h)
	for j := 0; j <= b2i(td.h >= td.w); j++ {
		for i := 0; i <= b2i(td.w >= td.h); i++ {
			if int(b.bx)+x+i*sw < d.bw && int(b.by)+y+j*sh < d.bh || i+j == 0 {
				d.eachTransform(b, int(td.sub), depth+1, x+i*sw, y+j*sh, 2*xo+i, 2*yo+j, fn)
			}
		}
	}
}

// eachCopied visits the transforms of a copied block in coding order. Plane
// and position are those of the transform, in units of four samples from the
// corner of the block in that plane.
func (d *job) eachCopied(b *block, w4, h4 int, fn func(tx, plane, x, y int)) {
	td, ud := &txDims[b.tx], &txDims[b.uvtx]
	tw, th, uw, uh := int(td.w), int(td.h), int(ud.w), int(ud.h)
	cw4, ch4 := (w4+d.sx)>>d.sx, (h4+d.sy)>>d.sy
	for y0 := 0; y0 < h4; y0 += 16 {
		for x0 := 0; x0 < w4; x0 += 16 {
			for y := y0; y < min(h4, y0+16); y += th {
				for x := x0; x < min(w4, x0+16); x += tw {
					d.eachTransform(b, int(b.tx), 0, x, y, x/tw, y/th, func(tx, x, y int) { fn(tx, 0, x, y) })
				}
			}
			if !b.chroma {
				continue
			}
			for p := 1; p < 3; p++ {
				for y := y0 >> d.sy; y < min(ch4, (y0+16)>>d.sy); y += uh {
					for x := x0 >> d.sx; x < min(cw4, (x0+16)>>d.sx); x += uw {
						fn(int(b.uvtx), p, x, y)
					}
				}
			}
		}
	}
}

func (t *tile) interResidual(b *block, w4, h4 int) {
	d := t.d
	dim := &blockDimensions[b.bs]
	ax, ly := t.bx-t.x0, t.by&31
	cx, cy := ax>>d.sx, ly>>d.sy
	a, l := t.above, t.left
	if b.skip {
		bw4, bh4 := int(dim[0]), int(dim[1])
		fill(a.lcoef[ax:ax+bw4], 0x40)
		fill(l.lcoef[ly:ly+bh4], 0x40)
		if b.chroma {
			for p := range 2 {
				fill(a.ccoef[p][cx:cx+(bw4+d.sx)>>d.sx], 0x40)
				fill(l.ccoef[p][cy:cy+(bh4+d.sy)>>d.sy], 0x40)
			}
		}
		return
	}
	d.eachCopied(b, w4, h4, func(tx, p, x, y int) {
		td := &txDims[tx]
		tw, th := int(td.w), int(td.h)
		if p == 0 {
			ca, cl := a.lcoef[ax+x:], l.lcoef[ly+y:]
			typ, v := t.coefs(b, tx, 0, 0, ca, cl)
			fill(ca[:min(tw, w4-x)], v)
			fill(cl[:min(th, h4-y)], v)
			for j := range th {
				fill(t.txTypes[(ly+y+j)*32+t.bx&31+x:][:tw], uint8(typ))
			}
			return
		}
		ca, cl := a.ccoef[p-1][cx+x:], l.ccoef[p-1][cy+y:]
		typ := int(t.txTypes[(ly+y<<d.sy)*32+t.bx&31+x<<d.sx])
		_, v := t.coefs(b, tx, p, typ, ca, cl)
		fill(ca[:min(tw, (w4+d.sx)>>d.sx-x)], v)
		fill(cl[:min(th, (h4+d.sy)>>d.sy-y)], v)
	})
}
