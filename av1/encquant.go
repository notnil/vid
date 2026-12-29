package av1

import (
	"math"
	"math/bits"

	"github.com/notnil/vid/internal/fdct"
)

const (
	lambdaScale  = 0.1
	chromaWeight = 1.6
)

// forwardBuf is the working memory of the forward transforms.
type forwardBuf struct {
	res  [8]fdct.Lanes    // res[x/8][y][x%8]
	cols [4][8]fdct.Lanes // after transforms down, by their kind
	done [4]bool
	rows [4]fdct.Lanes
	co   [nTxTypes][32*32 + 8]float32 // orthonormal coefficients by position
}

// transform turns the residual into the coefficients of one type. For a side of
// 64 only the lower half of the frequencies is kept. Before the first
// type of a residual, done must be cleared.
func (f *forwardBuf) transform(tx, typ int) {
	d := &txDims[tx]
	lw, lh := int(d.lw)+2, int(d.lh)+2
	w, h := 1<<lw, 1<<lh
	kinds := &txKinds[typ]
	cols := &f.cols[kinds[0]&3]
	if !f.done[kinds[0]&3] {
		f.done[kinds[0]&3] = true
		for x := 0; x < w; x += 8 {
			c, r := &cols[x>>3&7], &f.res[x>>3&7]
			if kinds[0] == kindFlip {
				for y := range h {
					c[y] = r[h-1-y]
				}
			} else {
				copy(c[:h], r[:h])
			}
			switch kinds[0] {
			case kindDCT:
				fdct.Forward(c, lh, min(w, 8))
			case kindADST, kindFlip:
				fdct.Sine(c, lh, min(w, 8))
			}
		}
	}
	sh := min(lh, 5)
	co := &f.co[typ]
	for y := 0; y < min(h, 32); y += 8 {
		r := &f.rows[y>>3&3]
		for x := 0; x < w; x += 8 {
			fdct.Turn((*[8][8]float32)(r[x&63:]), (*[8][8]float32)(cols[x>>3&7][y:]))
		}
		switch kinds[1] {
		case kindDCT:
			fdct.Forward(r, lw, min(h, 8))
		case kindADST:
			fdct.Sine(r, lw, min(h, 8))
		case kindFlip:
			for x := range w / 2 {
				r[x], r[w-1-x] = r[w-1-x], r[x]
			}
			fdct.Sine(r, lw, min(h, 8))
		}
		if h == 4 {
			for x := range min(w, 32) {
				*(*[4]float32)(co[x<<2:]) = [4]float32(r[x][:4])
			}
			return
		}
		for x := range min(w, 32) {
			*(*[8]float32)(co[x<<sh+y:]) = r[x]
		}
	}
}

// scales are the prices of errors and bits for a quantizer.
type scales struct {
	step   [3][2]float32 // of the quantizer, by plane, DC and AC
	over   [3][2]float32 // 1/step
	inv    [2]float32    // price of squared error in bits, for luma and chroma
	lambda float32       // price of a bit in sums of differences
}

func (s *scales) set(steps *[3][2]uint16) {
	for c := range 3 {
		for i := range 2 {
			s.step[c][i] = float32(steps[c][i]) / 8
			s.over[c][i] = 1 / s.step[c][i]
		}
	}
	s.inv[0] = 1 / float32(float32(lambdaScale*s.step[0][1])*s.step[0][1])
	s.inv[1] = s.inv[0] * chromaWeight
	s.lambda = float32(math.Sqrt(1 / float64(s.inv[0])))
}

// quantScratch is the working memory of quantize.
type quantScratch struct {
	levels [34 * 34]uint8
	near   [32 * 32]int32 // nearest levels by position
	out    [32 * 32]int16 // signed levels in scan order
}

const mostLevel = 32000

func magnitude(v float32) float32 { return math.Float32frombits(math.Float32bits(v) &^ (1 << 31)) }

// quantize picks levels for coefficients so that distortion plus rate is
// small, going from the last coefficient to the first as the coder does, and
// leaves them in q.out. extra is the price of anything else that the block needs
// if it has coefficients. It returns the number of levels up to the last that is
// not zero, and the cost relative to the error of dropping them all.
func (q *quantScratch) quantize(co []float32, sc *scales, c *prices, tx, plane, skipCtx, dcCtx int, extra float32) (int, float32) {
	d := &txDims[tx]
	lw, lh := min(int(d.lw), 3), min(int(d.lh), 3)
	size := lw + lh
	shift := lh + 2
	stride := 1 << shift
	mask := stride - 1
	scan, off := scans[tx], loCtxOff[tx]
	off = off[:len(scan)]
	ch := b2i(plane > 0)
	base, high := &c.base[d.ctx][ch], &c.high[min(d.ctx, 3)][ch]
	endBase, endBit, ends := &c.endBase[d.ctx][ch], &c.endBit[d.ctx][ch], &c.ends[size][0][ch]
	empty := c.empty[d.ctx][skipCtx][1]
	stepAC, stepDC := sc.step[plane][1], sc.step[plane][0]

	co = co[:len(scan)]
	near := q.near[:len(scan)]
	fdct.Levels(near, co, sc.over[plane][1])
	near[0] = int32(magnitude(co[0])*sc.over[plane][0] + 0.5)
	end := len(scan) - 1
	for end >= 0 && near[scan[end]] == 0 {
		end--
	}
	if end < 0 {
		return 0, empty
	}
	lv := q.levels[:]
	span := min(len(scan)+2*stride+2, len(lv))
	clear(lv[:span])
	// The choice between levels takes errors for smaller than they are, so more
	// of the small levels go: noise that is coded once comes back in later
	// pictures.
	inv := sc.inv[ch]
	pick := inv * pickWeight
	last := -1
	cost, real := float32(0), float32(0) // with weighted and with true errors
	for i := end; i >= 0; i-- {
		rc := int(scan[i])
		n := near[rc]
		p := lv[rc : rc+2*stride+1]
		var ctx, hctx uint
		if last >= 0 {
			mag := uint(p[1]) + uint(p[stride]) + uint(p[stride+1])
			if i > 0 {
				ctx = uint(off[i]) + min((mag+uint(p[2])+uint(p[2*stride])+64)>>7, 4)
			}
			if n == 0 {
				j := base[ctx][0]
				cost += j
				real += j
				q.out[i&1023] = 0
				continue
			}
			hctx = min((mag&63+1)>>1, 6)
		} else if n == 0 {
			continue
		}
		n = min(n, mostLevel)
		a, step := co[rc], stepAC
		neg := math.Float32bits(a) >> 31
		a = magnitude(a)
		sign := float32(1)
		far := uint(0)
		if i > 0 {
			far = 7
			if rc>>shift|rc&mask > 1 {
				far = 14
			}
		} else {
			step = stepDC
			sign = c.dcSign[ch][dcCtx][neg]
		}
		// lost is the change of the error, and more the rate above the base.
		lost := func(n int32) float32 {
			v := float32(n) * step
			return float32(v * (v - 2*a))
		}
		more := func(n int32, h uint) float32 {
			r := sign
			if n >= 3 {
				r += high[h][min(n, 15)-3]
				if n >= 15 {
					r += float32(2*bits.Len32(uint32(n-14)) - 1)
				}
			}
			return r
		}
		best := n
		e, e1 := lost(n), lost(n-1)
		var r float32
		if last >= 0 {
			hctx += far
			r = base[ctx][min(n, 3)] + more(n, hctx)
			j, err := r+float32(e*pick), e
			r1 := base[ctx][min(n-1, 3)]
			if n > 1 {
				r1 += more(n-1, hctx)
			}
			if k := r1 + float32(e1*pick); k < j {
				j, r, err, best = k, r1, e1, n-1
			}
			if n == 2 {
				if z := base[ctx][0]; z < j {
					j, r, err, best = z, z, 0, 0
				}
			}
			cost += j
			real += r + float32(err*inv)
		}
		// The alternative of stopping here, and dropping everything after.
		ctxE := 0
		if i > 0 {
			ctxE = 1 + b2i(i > 2<<size) + b2i(i > 4<<size)
		}
		pos := ends[i&1]
		if i > 1 {
			b := bits.Len(uint(i))
			pos = ends[b] + endBit[b-2][i>>(b-2)&1] + float32(b-2)
		}
		r = pos + endBase[ctxE][min(n, 3)-1] + more(n, far)
		j, err := r+float32(e*pick), e
		m := n
		if n > 1 {
			r1 := pos + endBase[ctxE][min(n-1, 3)-1] + more(n-1, far)
			if k := r1 + float32(e1*pick); k < j {
				j, r, err, m = k, r1, e1, n-1
			}
		}
		if last < 0 || j < cost {
			if last >= 0 {
				clear(lv[:span])
			}
			last, cost, best = i, j, m
			real = r + float32(err*inv)
		}
		q.out[i&1023] = int16((best ^ -int32(neg)) + int32(neg))
		tok := min(best, 15)
		p[0] = uint8(tok + min(tok, 3)<<6)
	}
	some := c.empty[d.ctx][skipCtx][0] + extra
	if last < 0 || real+some >= empty {
		return 0, empty
	}
	return last + 1, real + some
}

const pickWeight = 0.8

// unquantize appends the coefficients of a transform as the decoder has them.
func unquantize(out []coef, levels []int16, tx int, steps *[2]uint16) []coef {
	scan := scans[tx]
	shift := max(0, int(txDims[tx].ctx)-2)
	const limit = 128<<8 - 1
	step := uint32(steps[0])
	for i, v := range levels {
		if v != 0 {
			neg := int32(v) >> 31
			a := min(int32(step*uint32(int32(v)^neg-neg)&0xffffff>>shift), limit-neg)
			out = append(out, packCoef(int(scan[i]), a^neg-neg))
		}
		step = uint32(steps[1])
	}
	return out
}

// levelContext is what neighbors see of a transform.
func levelContext(levels []int16) uint8 {
	if len(levels) == 0 {
		return 0x40
	}
	sum := int32(0)
	for _, v := range levels {
		sum += max(int32(v), -int32(v))
	}
	sign := uint8(0x40)
	if levels[0] != 0 {
		sign = uint8(b2i(levels[0] > 0)) << 7
	}
	return uint8(min(sum, 63)) | sign
}
