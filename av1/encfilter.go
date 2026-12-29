package av1

import (
	"math"
	"sync/atomic"
)

// filterWork is the memory of a worker for the choice of filters.
type filterWork struct{}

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

// chooseCDEF picks strengths for the directional filter.
func (e *Encoder) chooseCDEF() {
	h := e.job.h
	h.cdefBits, h.cdefY, h.cdefUV = 0, [8]int{}, [8]int{}
	fill(e.job.cdefIdx, 0)
}
