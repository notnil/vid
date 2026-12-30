package av1

const (
	cdefStride = 16
	cdefLarge  = 0x7fff // marks samples outside the picture
)

// cdefBlock is an 8x8 block with two samples around it.
type cdefBlock = [12 * cdefStride]uint16

const cdefOrigin = 2*cdefStride + 2

// Offsets of the two taps in each direction, starting two before zero so that
// neighbours of any direction can be read without wrapping.
var (
	cdefOffsets [12][2]int
	cdefSteps   [12][2][2]int8 // the same as lines and samples
)

func init() {
	for i, d := range cdefDirections {
		for k, v := range d {
			// The table counts rows of twelve samples.
			y := (int(v)+2*12+4)/12 - 2
			x := int(v) - y*12
			cdefOffsets[i][k] = y*cdefStride + x
			cdefSteps[i][k] = [2]int8{int8(y), int8(x)}
		}
	}
}

// cdef enhances the lines y0 to y1 of the picture, in units of eight luma
// samples.
func (r *builder[T]) cdef(y0, y1 int) {
	d := r.d
	r.copyForCDEF(y0, y1)
	for y := y0; y < y1; y++ {
		for sx := range d.w64 {
			if i := d.cdefIdx[y>>3*d.w64+sx]; i >= 0 {
				r.cdefUnit(sx, y, y+1, d.h.cdefY[i], d.h.cdefUV[i])
			}
		}
	}
}

// cdefUnit filters lines y0 to y1 of a square of 64x64 samples with strengths
// for luma and chroma.
func (r *builder[T]) cdefUnit(sx, y0, y1, ys, cs int) {
	if ys|cs == 0 {
		return
	}
	d := r.d
	f := &r.filter
	depth := r.depth - 8
	damping := d.h.cdefDamping + depth
	sec := func(v int) int { return (v&3 + v&3/3) << depth }
	yPri, ySec := ys>>2<<depth, sec(ys)
	cPri, cSec := cs>>2<<depth, sec(cs)
	for y := y0; y < y1; y++ {
		coded := d.coded[y*(d.bw>>1):][:d.bw>>1]
		for x := sx * 8; x < min(sx*8+8, len(coded)); x++ {
			if !coded[x] {
				continue
			}
			dir, variance := 0, uint32(0)
			if yPri|cPri != 0 {
				src := &f.src[0]
				dir, variance = r.k.direction(src.pix[(y*8-f.top[0])*src.stride+x*8:], src.stride, uint(depth))
			}
			if ys != 0 {
				pri := 0
				if yPri != 0 && variance != 0 {
					i := 0
					if variance>>6 != 0 {
						i = min(log2(variance>>6), 12)
					}
					pri = (yPri*(4+i) + 8) >> 4
				}
				if pri|ySec != 0 {
					k := dir
					if yPri == 0 {
						k = 0
					}
					r.cdefBlock(0, x*8, y*8, 8, 8, pri, ySec, k, damping)
				} else if f.apart {
					from, to := &f.src[0], &r.pl[0]
					for i := y * 8; i < y*8+8; i++ {
						copy(to.pix[i*to.stride+x*8:][:8], from.pix[(i-f.top[0])*from.stride+x*8:])
					}
				}
			}
			if cs != 0 && !d.s.mono {
				k := 0
				if cPri != 0 {
					k = dir
					if d.layout == layout422 {
						k = int([8]uint8{7, 0, 2, 4, 5, 6, 6, 6}[dir])
					}
				}
				for p := 1; p < 3; p++ {
					r.cdefBlock(p, x*8>>d.sx, y*8>>d.sy, 8>>d.sx, 8>>d.sy, cPri, cSec, k, damping-1)
				}
			}
		}
	}
}

// copyForCDEF keeps the lines that the filter reads: those from y0 to y1 and
// two on either side of them.
func (r *builder[T]) copyForCDEF(y0, y1 int) {
	d := r.d
	f := &r.filter
	for p := range d.planes() {
		pl, src := &r.pl[p], &f.src[p]
		sy, st := subOf(p, d.sy), pl.stride
		n := (y1 - y0) * 8 >> sy
		from := y0 * 8 >> sy
		if y0 > 0 {
			// The filter has changed them in the picture.
			at := (from - 2 - f.top[p]) * st
			copy(src.pix[:2*st], src.pix[at:at+2*st])
		}
		f.top[p] = from - 2
		end := min((from+n+2)*st, len(pl.pix))
		copy(src.pix[2*st:], pl.pix[from*st:end])
	}
}

func (r *builder[T]) cdefBlock(p, x, y, w, h, pri, sec, dir, damping int) {
	d := r.d
	src, dst, top := &r.filter.src[p], &r.pl[p], r.filter.top[p]
	tmp := &r.filter.block
	st := src.stride
	pw, ph := d.bw*4, d.bh*4
	if p > 0 {
		pw, ph = pw>>d.sx, ph>>d.sy
	}
	c := &r.filter.params
	*c = cdefParams{pri: int32(pri), sec: int32(sec), dir: dir}
	if pri != 0 {
		c.priShift = uint8(max(0, damping-log2(uint32(pri))))
		c.priTap = [2]int32{4, 2}
		if pri>>(r.depth-8)&1 != 0 {
			c.priTap = [2]int32{3, 3}
		}
	}
	if sec != 0 {
		c.secShift = uint8(damping - log2(uint32(sec)))
	}
	out := dst.pix[y*dst.stride+x:]
	if x >= 2 && y >= 2 && x+w+2 <= pw && y+h+2 <= ph {
		r.k.cdefOpen(out, dst.stride, src.pix, (y-top)*st+x, st, w, h, c, tmp)
		return
	}
	for j := range h + 4 {
		row := tmp[j*cdefStride:][:12]
		sy := y + j - 2
		for i := range row {
			sx := x + i - 2
			if sy < 0 || sy >= ph || sx < 0 || sx >= pw {
				row[i] = cdefLarge
			} else {
				row[i] = uint16(src.pix[(sy-top)*st+sx])
			}
		}
	}
	r.k.cdef(out, dst.stride, tmp, w, h, c)
}

type cdefParams struct {
	pri, sec           int32
	priShift, secShift uint8
	priTap             [2]int32
	dir                int
}

// cdefOpen filters a block with samples all around it.
func cdefOpen[T sample](dst []T, st int, src []T, o, ss, w, h int, c *cdefParams, tmp *cdefBlock) {
	cdefAround(tmp, src, o-2*ss-2, ss, h)
	cdefFilter(dst, st, tmp, w, h, c)
}

func cdefAround[T sample](dst *cdefBlock, src []T, o, st, h int) {
	for y := range h + 4 {
		widen(dst[y*cdefStride:][:12], src[o+y*st:])
	}
}

func cdefConstrain(d, strength int32, shift uint8) int32 {
	a := d
	if a < 0 {
		a = -a
	}
	a = min(a, max(0, strength-a>>(shift&31)))
	if d < 0 {
		return -a
	}
	return a
}

func cdefFilter[T sample](dst []T, st int, tmp *cdefBlock, w, h int, c *cdefParams) {
	for y := range h {
		for x := range w {
			o := cdefOrigin + y*cdefStride + x
			px := int32(tmp[o])
			sum, lo, hi := int32(0), px, px
			tap := func(off int, weight, strength int32, shift uint8) {
				for _, i := range [2]int{o + off, o - off} {
					v := int32(tmp[i])
					if v == cdefLarge {
						continue
					}
					sum += weight * cdefConstrain(v-px, strength, shift)
					lo, hi = min(lo, v), max(hi, v)
				}
			}
			for k := range 2 {
				if c.pri != 0 {
					tap(cdefOffsets[c.dir+2][k], c.priTap[k], c.pri, c.priShift)
				}
				if c.sec != 0 {
					tap(cdefOffsets[c.dir+4][k], int32(2-k), c.sec, c.secShift)
					tap(cdefOffsets[c.dir][k], int32(2-k), c.sec, c.secShift)
				}
			}
			dst[y*st+x] = T(min(max(px+(8+sum+sum>>31)>>4, lo), hi))
		}
	}
}

// cdefDirection finds the direction along which an 8x8 block varies least and
// how much that direction stands out.
func cdefDirection[T sample](img []T, st int, depth uint) (int, uint32) {
	var hor, ver [8]int32
	var diag [2][15]int32
	var alt [4][11]int32
	for y := range 8 {
		row := img[y*st:][:8]
		for x, v := range row {
			p := int32(v>>depth) - 128
			hor[y] += p
			ver[x] += p
			diag[0][y+x] += p
			diag[1][7+y-x] += p
			alt[0][y+x>>1] += p
			alt[1][3+y-x>>1] += p
			alt[2][3-y>>1+x] += p
			alt[3][y>>1+x] += p
		}
	}
	return cdefBest(&hor, &ver, &diag, &alt)
}

func cdefBest(hor, ver *[8]int32, diag *[2][15]int32, alt *[4][11]int32) (int, uint32) {
	var cost [8]uint32
	sq := func(v int32) uint32 { return uint32(v * v) }
	for i := range 8 {
		cost[2] += sq(hor[i])
		cost[6] += sq(ver[i])
	}
	cost[2] *= 105
	cost[6] *= 105
	div := [8]uint32{840, 420, 280, 210, 168, 140, 120, 105}
	for i := range 7 {
		cost[0] += (sq(diag[0][i]) + sq(diag[0][14-i])) * div[i]
		cost[4] += (sq(diag[1][i]) + sq(diag[1][14-i])) * div[i]
	}
	cost[0] += sq(diag[0][7]) * 105
	cost[4] += sq(diag[1][7]) * 105
	for n := range alt {
		c := uint32(0)
		for m := range 5 {
			c += sq(alt[n][3+m])
		}
		c *= 105
		for m := range 3 {
			c += (sq(alt[n][m]) + sq(alt[n][10-m])) * div[2*m+1]
		}
		cost[2*n+1] = c
	}
	return cdefWinner(&cost)
}

func cdefWinner(cost *[8]uint32) (int, uint32) {
	best := 0
	for i, c := range cost {
		if c > cost[best] {
			best = i
		}
	}
	return best, (cost[best] - cost[best^4]) >> 10
}
