package av1

import "github.com/notnil/vid/internal/par"

const (
	grainW = 82
	grainH = 73
)

type grainTable [grainH][grainW]int16

func grainRandom(bits int, state *uint32) int {
	r := *state
	r = r>>1 | (r^r>>1^r>>3^r>>12)&1<<15
	*state = r
	return int(r >> (16 - bits) & (1<<bits - 1))
}

func roundShift(x, n int) int { return (x + 1<<n>>1) >> n }

// makeGrain fills a noise template. luma is nil for the luma plane itself.
func (g *filmGrain) makeGrain(t, luma *grainTable, seed uint32, coefs []int, sx, sy, depth int) {
	w, h := grainW, grainH
	if sx != 0 {
		w = 44
	}
	if sy != 0 {
		h = 38
	}
	shift := 12 - depth + g.grainShift
	for y := range h {
		for x := range w {
			t[y][x] = int16(roundShift(int(gaussianSequence[grainRandom(11, &seed)]), shift))
		}
	}
	lo, hi := -(128 << (depth - 8)), 128<<(depth-8)-1
	for y := 3; y < h; y++ {
		for x := 3; x < w-3; x++ {
			sum, k := 0, 0
			for dy := -g.lag; dy <= 0; dy++ {
				for dx := -g.lag; dx <= g.lag && (dy < 0 || dx < 0); dx++ {
					sum += coefs[k] * int(t[y+dy][x+dx])
					k++
				}
			}
			if luma != nil && len(g.y) > 0 {
				v := 0
				for i := range 1 + sy {
					for j := range 1 + sx {
						v += int(luma[(y-3)<<sy+3+i][(x-3)<<sx+3+j])
					}
				}
				sum += coefs[k] * roundShift(v, sx+sy)
			}
			t[y][x] = int16(clip(int(t[y][x])+roundShift(sum, g.arShift), lo, hi))
		}
	}
}

// grainScale expands a piecewise linear curve to one entry a sample value.
func grainScale(points [][2]int, depth int) []uint8 {
	out := make([]uint8, 1<<depth)
	if len(points) == 0 {
		return out
	}
	var base [257]int
	for i := range base {
		base[i] = points[len(points)-1][1]
	}
	for i := range points[0][0] {
		base[i] = points[0][1]
	}
	for i := range points[:len(points)-1] {
		x0, y0 := points[i][0], points[i][1]
		dx, dy := points[i+1][0]-x0, points[i+1][1]-y0
		delta := dy * ((0x10000 + dx>>1) / dx)
		for x := range dx {
			base[x0+x] = y0 + (0x8000+x*delta)>>16
		}
	}
	s := depth - 8
	last := points[len(points)-1][0]
	for i := range out {
		k, f := i>>s, i&(1<<s-1)
		v := base[k]
		if f != 0 && k >= points[0][0] && k < last {
			v += ((base[k+1]-v)*f + 1<<s>>1) >> s
		}
		out[i] = uint8(v)
	}
	return out
}

// withGrain returns a copy of a picture with film grain on it. It takes over
// the reference to the picture.
func (d *Decoder) withGrain(p *picture, g *filmGrain) *picture {
	// The sequence header may have changed since then.
	q := newPicture(p.s, p.h)
	d.do(func() {
		<-p.done
		if p.depth > 8 {
			layGrain[uint16](q, p, g, d.limit)
		} else {
			layGrain[uint8](q, p, g, d.limit)
		}
		q.suspect = p.suspect
		q.damaged.Store(p.damaged.Load())
		p.release()
		close(q.done)
	})
	return q
}

func layGrain[T sample](q, p *picture, g *filmGrain, workers int) {
	to, from := planesOf[T](q), planesOf[T](p)
	depth := p.depth
	tab := new([3]grainTable)
	var scale [3][]uint8
	g.makeGrain(&tab[0], nil, g.seed, g.arY[:], 0, 0, depth)
	scale[0] = grainScale(g.y, depth)
	for i := range p.planes() - 1 {
		g.makeGrain(&tab[i+1], &tab[0], g.seed^[2]uint32{0xb524, 0x49d8}[i], g.arUV[i][:], p.ssx, p.ssy, depth)
		scale[i+1] = grainScale(g.uv[i], depth)
		if g.fromLuma {
			scale[i+1] = scale[0]
		}
	}
	par.Rows((p.h.h+31)>>5, 1, workers, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			for c := range p.planes() {
				if c == 0 && len(g.y) > 0 || c > 0 && (g.fromLuma || len(g.uv[c-1]) > 0) {
					grainRow(p, g, &to[c], &from[c], &from[0], c, row, &tab[c], scale[c])
					continue
				}
				n := 32 >> subOf(c, p.ssy)
				for y := row * n; y < min(row*n+n, from[c].h); y++ {
					copy(to[c].pix[y*to[c].stride:][:from[c].w], from[c].pix[y*from[c].stride:])
				}
			}
		}
	})
}

var grainBlend = [2][2][2]int{{{27, 17}, {17, 27}}, {{23, 22}, {0, 32}}}

func grainRow[T sample](q *picture, g *filmGrain, to, from, light *plane[T], p, row int, tab *grainTable, scale []uint8) {
	up := q.depth - 8
	top8 := 1<<q.depth - 1
	sx, sy := subOf(p, q.ssx), subOf(p, q.ssy)
	lo, hi := -(128 << up), 128<<up-1
	minv, maxv := 0, top8
	if g.clip {
		minv, maxv = 16<<up, 235<<up
		if p > 0 && !q.identity {
			maxv = 240 << up
		}
	}
	var seed [2]uint32
	for i := range seed {
		r := row - i
		seed[i] = g.seed ^ uint32((r*37+178)&0xff)<<8 ^ uint32((r*173+105)&0xff)
	}
	size, y0 := 32>>sx, row*32>>sy
	h := min(from.h-y0, 32>>sy)
	var rnd [2][2]int // offsets of this and the previous block, for this and the row above
	at := func(bx, by, x, y int) int {
		r := rnd[bx][by]
		ox := 3 + 2>>sx*(3+r>>4) + bx*size
		oy := 3 + 2>>sy*(3+r&15) + by*(32>>sy)
		return int(tab[oy+y][ox+x])
	}
	for x0 := 0; x0 < from.w; x0 += size {
		rnd[1] = rnd[0]
		rnd[0][0] = grainRandom(8, &seed[0])
		top, left := 0, 0
		if g.overlap && row > 0 {
			rnd[0][1] = grainRandom(8, &seed[1])
			top = 2 >> sy
		}
		if g.overlap && x0 > 0 {
			left = 2 >> sx
		}
		w := min(size, from.w-x0)
		for y := range h {
			dst := to.pix[(y0+y)*to.stride+x0:][:w]
			luma := light.pix[min((y0+y)<<sy, light.h-1)*light.stride:][:light.w]
			for x, v := range from.pix[(y0+y)*from.stride+x0:][:w] {
				n := at(0, 0, x, y)
				if x < left {
					f := &grainBlend[sx][x]
					n = clip(roundShift(at(1, 0, x, y)*f[0]+n*f[1], 5), lo, hi)
				}
				if y < top {
					t := at(0, 1, x, y)
					if x < left {
						f := &grainBlend[sx][x]
						t = clip(roundShift(at(1, 1, x, y)*f[0]+t*f[1], 5), lo, hi)
					}
					f := &grainBlend[sy][y]
					n = clip(roundShift(t*f[0]+n*f[1], 5), lo, hi)
				}
				k := int(v)
				if p > 0 {
					l := (x0 + x) << sx
					k = int(luma[min(l, len(luma)-1)])
					if sx != 0 {
						k = (k + int(luma[min(l+1, len(luma)-1)]) + 1) >> 1
					}
					if !g.fromLuma {
						k = clip((k*g.lumaMult[p-1]+int(v)*g.mult[p-1])>>6+g.offset[p-1]<<up, 0, top8)
					}
				}
				dst[x] = T(clip(int(v)+roundShift(int(scale[k])*n, g.scaleShift), minv, maxv))
			}
		}
	}
}
