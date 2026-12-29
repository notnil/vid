package av1

import (
	"math"
	"sync/atomic"
)

// chooseFilters picks the strengths of the loop filters that bring the picture
// closest to the source, and applies them.
func (e *Encoder) chooseFilters() {
	e.chooseDeblocking()
	e.chooseCDEF()
}

// spares returns planes with the layout of those of the picture.
func (e *Encoder) spares() (pl [3]plane[uint8]) {
	pl = planesOf[uint8](e.cur.picture)
	for c := range pl {
		e.spare[c] = resize(e.spare[c], pl[c].stride*e.cur.rows[c]+margin)
		pl[c].pix = e.spare[c]
	}
	return
}

// setLevel sets the strength of the deblocking filter for one kind of edges.
func (j *job) setLevel(kind, level int) {
	j.h.lfLevel[kind], j.flatLvl[kind] = level, uint8(level)
}

// chooseDeblocking looks for the best levels on some rows of superblocks.
func (e *Encoder) chooseDeblocking() {
	j := &e.job
	h := j.h
	for i := range j.lim {
		j.lim[i] = limitsOf(i, 0, 8)
	}
	step := max(2, j.h64/5) // tries must not touch the rows of others
	start := min(step/2, j.h64-1)
	count := (j.h64 - start + step - 1) / step
	pl, trial := planesOf[uint8](j.p), e.spares()
	search := func(p, guess int) int {
		var known [64]int64
		kinds := [2]int{p + 1, p + 1}
		if p == 0 {
			kinds[0] = 0
		}
		s := min(p, 1)
		try := func(level int) int64 {
			if level < 0 || level > 63 {
				return math.MaxInt64
			}
			if known[level] > 0 {
				return known[level] - 1
			}
			j.setLevel(kinds[0], level)
			j.setLevel(kinds[1], level)
			var total atomic.Int64
			e.share(count, func(x *encWorker, i int) {
				y := start + step*i
				st := pl[p].stride
				y0, y1 := 16*y>>s, min(16*y+16, j.bh)>>s // in units
				from, to := max(4*y0-8, 0), 4*y1
				copy(trial[p].pix[from*st:to*st], pl[p].pix[from*st:])
				if level > 0 {
					x.b.pl[p].pix = trial[p].pix
					x.b.deblock(p, y0, y1, true)
					x.b.deblock(p, y0, y1, false)
					x.b.pl[p].pix = pl[p].pix
				}
				if y1 < j.bh>>s {
					to -= 8
				}
				ss := e.src.stride[p]
				w := pl[p].w &^ 7
				for u := 0; u < w; u += 64 {
					total.Add(int64(x.k.SSE(trial[p].pix[from*st+u:], st, e.src.p[p][from*ss+u:], ss, min(w-u, 64), to-from)))
				}
			})
			known[level] = total.Load() + 1
			return known[level] - 1
		}
		at, low := guess, try(guess)
		for d := 8; d > 0; d /= 2 {
			for moved := true; moved; {
				moved = false
				for _, l := range [2]int{at - d, at + d} {
					if s := try(l); s < low {
						at, low, moved = l, s, true
					}
				}
			}
		}
		j.setLevel(kinds[0], at)
		j.setLevel(kinds[1], at)
		e.lastLevel[p] = at
		return at
	}
	guess := int(min(float64(dqTbl[0][h.qidx][1])/8*0.4, 63))
	for p := range 3 {
		if !h.intra && e.lastLevel[p] >= 0 {
			guess = e.lastLevel[p]
		}
		guess = search(p, guess)
		if p == 0 && guess == 0 {
			// Without a filter for luma there is none for chroma.
			j.setLevel(2, 0)
			j.setLevel(3, 0)
			break
		}
	}
	for _, vertical := range [2]bool{true, false} {
		e.share(j.h64, func(x *encWorker, y int) {
			for p := range 3 {
				s := min(p, 1)
				x.b.deblock(p, 16*y>>s, min(16*y+16, j.bh)>>s, vertical)
			}
		})
	}
}

// Strengths worth trying: the strength across the direction of an edge is
// above the two bits of the other.
var cdefChoices = [...]int{0, 1 << 2, 2<<2 | 1, 1, 4<<2 | 1, 1<<2 | 1, 7<<2 | 2, 2 << 2, 3<<2 | 2, 5<<2 | 1, 10<<2 | 3, 2}

// cdefCosts are the errors of luma and chroma in a square with each of the
// strengths.
type cdefCosts [2][len(cdefChoices)]float32

// chooseCDEF picks a few strengths of the directional filter for the picture
// and one of them for each block of 64x64, and applies them.
func (e *Encoder) chooseCDEF() {
	j := &e.job
	h := j.h
	h.cdefBits, h.cdefY, h.cdefUV = 0, [8]int{}, [8]int{}
	k := e.tune.strengths
	if k == 0 {
		return
	}
	e.squares = e.squares[:0]
	for i := range j.cdefIdx {
		j.cdefIdx[i] = 0
		if e.moving(i) {
			e.squares = append(e.squares, i)
		}
	}
	if len(e.squares) == 0 {
		return
	}
	from, to := planesOf[uint8](j.p), e.spares()
	defer func() {
		for _, x := range e.workers {
			x.b.pl = from
			x.b.filter.src = [3]plane[uint8]{}
		}
	}()
	for _, x := range e.workers {
		x.b.pl = to
		x.b.filter.src, x.b.filter.top = from, [3]int{}
	}
	const most = 48 // squares to look at in a picture
	n := min(len(e.squares), most)
	if len(e.samples) < n {
		e.samples = make([]cdefCosts, n)
	}
	samples := e.samples[:n]
	e.share(n, func(x *encWorker, i int) {
		at := e.squares[i*len(e.squares)/n]
		for c, v := range cdefChoices[:k] {
			s := x.tryCDEF(at, v, v)
			samples[i][0][c], samples[i][1][c] = s[0], s[1]
		}
	})
	// Add pairs of strengths one at a time while they pay for their bits.
	var picked, trial [8][2]int
	count, total := 0, float32(0)
	var now [most]float32
	for i := range now {
		now[i] = never
	}
	have := 0
	for size := 1; size <= min(k, 8); size *= 2 {
		for ; have < size; have++ {
			best, least := [2]int{}, never
			for y := range k {
				for c := range k {
					sum := float32(0)
					for i := range samples {
						sum += min(now[i], samples[i][0][y]+samples[i][1][c])
					}
					if sum < least {
						best, least = [2]int{y, c}, sum
					}
				}
			}
			trial[have] = best
			for i := range samples {
				now[i] = min(now[i], samples[i][0][best[0]]+samples[i][1][best[1]])
			}
		}
		sum := float32(log2(uint32(size)) * n)
		for _, v := range now[:n] {
			sum += v
		}
		if count > 0 && sum >= total {
			break
		}
		total, count, picked = sum, size, trial
	}
	h.cdefBits = log2(uint32(count))
	for i, p := range picked[:count] {
		h.cdefY[i], h.cdefUV[i] = cdefChoices[p[0]], cdefChoices[p[1]]
	}
	if count == 1 && h.cdefY[0]|h.cdefUV[0] == 0 {
		return
	}
	e.share(len(e.squares), func(x *encWorker, i int) {
		at := e.squares[i]
		if count > 1 {
			least := never
			for k := range count {
				if s := x.tryCDEF(at, h.cdefY[k], h.cdefUV[k]); s[0]+s[1] < least {
					least = s[0] + s[1]
					j.cdefIdx[at] = int8(k)
				}
			}
		}
		k := j.cdefIdx[at]
		if count == 1 || int(k) != count-1 {
			y := at / j.w64
			x.b.cdefUnit(at%j.w64, 8*y, min(8*y+8, j.bh>>1), h.cdefY[k], h.cdefUV[k])
		}
	})
	e.share(len(e.squares), func(x *encWorker, i int) {
		k := j.cdefIdx[e.squares[i]]
		j.eachCoded(e.squares[i], func(u, v int) {
			for p := range 3 {
				s := min(p, 1)
				if p == 0 && h.cdefY[k] == 0 || p > 0 && h.cdefUV[k] == 0 {
					continue
				}
				st := from[p].stride
				o := 8*v>>s*st + 8*u>>s
				a, b := from[p].pix[o:], to[p].pix[o:]
				if p == 0 {
					for y := range 8 {
						*(*[8]uint8)(a[y*st:]) = *(*[8]uint8)(b[y*st:])
					}
				} else {
					for y := range 4 {
						*(*[4]uint8)(a[y*st:]) = *(*[4]uint8)(b[y*st:])
					}
				}
			}
		})
	})
}

// eachCoded visits the blocks of 8x8 samples with coefficients in a square of
// 64x64.
func (j *job) eachCoded(at int, fn func(x, y int)) {
	w, h := j.bw>>1, j.bh>>1
	x0, y0 := at%j.w64*8, at/j.w64*8
	for y := y0; y < min(y0+8, h); y++ {
		for x := x0; x < min(x0+8, w); x++ {
			if j.coded[y*w+x] {
				fn(x, y)
			}
		}
	}
}

func (e *Encoder) moving(at int) (any bool) {
	e.job.eachCoded(at, func(int, int) { any = true })
	return any
}

// tryCDEF returns the price of the errors in a square with some strengths of
// the filter.
func (x *encWorker) tryCDEF(at, ys, cs int) (sums [2]float32) {
	j := x.d
	y := at / j.w64
	x.b.cdefUnit(at%j.w64, 8*y, min(8*y+8, j.bh>>1), ys, cs)
	var all [2]int32
	from := &x.b.pl
	j.eachCoded(at, func(u, v int) {
		for p := range 3 {
			pl, s := &from[p], min(p, 1)
			if p == 0 && ys == 0 || p > 0 && cs == 0 {
				pl = &x.b.filter.src[p]
			}
			src, ss := x.source(p, 8*u, 8*v)
			all[s] += x.k.SSE(src, ss, pl.pix[8*v>>s*pl.stride+8*u>>s:], pl.stride, 8>>s, 8>>s)
		}
	})
	return [2]float32{float32(float32(all[0]) * x.scales[0].inv[0]), float32(float32(all[1]) * x.scales[0].inv[1])}
}
