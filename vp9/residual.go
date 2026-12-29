package vp9

import (
	"encoding/binary"
	"math/bits"
	"slices"

	"github.com/notnil/vid/internal/arith"
)

// Kinds of transforms, by what they do to columns and rows.
const (
	dctDct = iota
	adstDct
	dctAdst
	adstAdst
)

var modeTransform = [10]uint8{dctDct, adstDct, dctAdst, dctDct, adstAdst, adstDct, dctAdst, dctAdst, adstDct, adstAdst}

// Coefficients are stored column by column, with this distance from one column
// to the next for all sizes of transforms.
const lineLen = 32

// step is a place in the order of coefficients.
type step struct {
	pos  uint16
	a, b uint16 // what the context depends on
	band uint16
}

// orders has the order of coefficients for each size and kind of transform.
// There is one more step at the end, which is never used.
var orders = func() (t [4][4][]step) {
	type set struct{ normal, col, row []int16 }
	for size, s := range [4]set{
		{scan4[:], colScan4[:], rowScan4[:]},
		{scan8[:], colScan8[:], rowScan8[:]},
		{scan16[:], colScan16[:], rowScan16[:]},
		{scan32[:], scan32[:], scan32[:]},
	} {
		n := 4 << size
		place := func(y, x int) uint16 { return uint16(x*lineLen + y) }
		order := func(scan []int16, up, left bool) []step {
			out := make([]step, len(scan)+1)
			for i, rc := range scan {
				y, x := int(rc)/n, int(rc)%n
				s := step{pos: place(y, x)}
				if i > 0 {
					above, before := place(max(y-1, 0), x), place(y, max(x-1, 0))
					if x == 0 || y > 0 && !left {
						before = above
					}
					if y == 0 || x > 0 && !up {
						above = before
					}
					if y > 0 && x > 0 && up && left {
						above, before = place(y-1, x), place(y, x-1)
					}
					s.a, s.b = above, before
				}
				switch {
				case size == tx4:
					s.band = [16]uint16{0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5}[i]
				case i < 21:
					s.band = [21]uint16{0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4}[i]
				default:
					s.band = 5
				}
				out[i] = s
			}
			return out
		}
		normal := order(s.normal, true, true)
		t[size] = [4][]step{normal, normal, normal, normal}
		if size < tx32 {
			t[size][adstDct] = order(s.row, false, true)
			t[size][dctAdst] = order(s.col, true, false)
		}
	}
	return t
}()

// Tokens are what is left of the coefficients of a block after reading: for
// each transform a word with the number of coefficients that are not zero, and
// in the bits above a mask that has all bits of their positions. Then follow
// the coefficients, with the position in the upper half. If samples have more
// than 8 bits the coefficients have a second word for the value.
const (
	tokenCount = 11
	mostTokens = 1 + 2*1024
)

// clearContext notes that a block has no coefficients.
func (t *tile) clearContext(b *block) {
	j := t.job
	w, h := int(unitsWide[b.size])*2, int(unitsHigh[b.size])*2
	x, y := 2*t.x, 2*t.y&15
	clear(j.above[0][x : x+w])
	clear(t.leftNZ[0][y : y+h])
	x, w = x>>j.h.ssx, max(w>>j.h.ssx, 1)
	y, h = y>>j.h.ssy, max(h>>j.h.ssy, 1)
	for c := 1; c < 3; c++ {
		clear(j.above[c][x : x+w])
		clear(t.leftNZ[c][y : y+h])
	}
}

// visible returns how much of a block is inside the picture, in units of 4
// samples of a plane.
func (j *job) visible(b *block, ssx, ssy int) (w, h int) {
	w = min(int(unitsWide[b.size]), j.cols-int(b.x)) * 2
	h = min(int(unitsHigh[b.size]), j.rows-int(b.y)) * 2
	return (w + ssx) >> ssx, (h + ssy) >> ssy
}

// residual reads the coefficients of a block.
func (t *tile) residual(b *block) {
	j := t.job
	start := len(t.tokens)
	total := 0
	inter := b2i(b.inter())
	for c := range 3 {
		ssx, ssy, tx := 0, 0, int(b.tx)
		if c > 0 {
			ssx, ssy, tx = j.h.ssx, j.h.ssy, int(b.utx)
		}
		w, h := j.visible(b, ssx, ssy)
		n := 1 << tx
		above, left := j.above[c][2*t.x>>ssx:], t.leftNZ[c][2*t.y&15>>ssy:]
		probs, counts := &j.probs.tokens[tx][min(c, 1)][inter], &t.n.tokens[tx][min(c, 1)][inter]
		q := &j.quants[b.seg&7][min(c, 1)]
		order := orders[tx][dctDct]
		for y := 0; y < h; y += n {
			for x := 0; x < w; x += n {
				if c == 0 && inter == 0 && !j.h.lossless {
					mode := b.mode
					if b.size < block8x8 {
						mode = b.modes[2*y+x]
					}
					order = orders[tx][modeTransform[mode]]
				}
				ctx := someSet(above[x:], tx) + someSet(left[y:], tx)
				end := t.coeffs(probs, counts, ctx, q, order, tx)
				total += end
				nz := uint8(0)
				if end > 0 {
					nz = 1
				}
				setNZ(above[x:], tx, w-x, nz)
				setNZ(left[y:], tx, h-y, nz)
			}
		}
	}
	if total == 0 && inter == 1 && b.size >= block8x8 {
		b.skip, b.coded = true, false
		t.tokens = t.tokens[:start]
	}
}

func someSet(p []uint8, tx int) int {
	v := uint64(0)
	switch tx {
	case tx4:
		v = uint64(p[0])
	case tx8:
		v = uint64(binary.LittleEndian.Uint16(p))
	case tx16:
		v = uint64(binary.LittleEndian.Uint32(p))
	default:
		v = binary.LittleEndian.Uint64(p)
	}
	return b2i(v != 0)
}

// setNZ notes whether a transform has coefficients. Parts outside of the
// picture, those from n, count as having none.
func setNZ(p []uint8, tx, n int, v uint8) {
	p = p[:1<<tx]
	for i := range p {
		if i >= n {
			v = 0
		}
		p[i] = v
	}
}

// coeffs reads the coefficients of a transform and returns the position after
// the last one.
func (t *tile) coeffs(probs *[6][6][3]uint8, counts *tokenCounts, ctx int, q *[2]int32, order []step, tx int) int {
	if cap(t.tokens)-len(t.tokens) < mostTokens {
		t.tokens = slices.Grow(t.tokens, mostTokens)
	}
	at := len(t.tokens)
	out := t.tokens[at : at+mostTokens : cap(t.tokens)]
	cache := &t.cache
	b := &t.r
	deep := t.job.h.depth > 8
	half := b2i(tx == tx32)
	most := 16 << (2 * tx)
	order = order[:most+1]

	// The state lives in local variables, which stay in registers.
	val, rng, cnt, pos := b.Value, b.Range, b.Count, b.Pos
	src := b.Src
	n, k, mask := 0, 1, uint32(0)
	scale := q[0]
	for n < most {
		o := &order[n]
		band := o.band
		p := &probs[band%6][ctx%6]
		c := &counts[band%6][ctx%6]
		c[4]++
		// A bit takes at most 7 places, so this is enough for seven bits.
		if cnt < 50 {
			if pos+8 <= len(src) {
				val |= binary.BigEndian.Uint64(src[pos:]) >> (cnt & 63)
				k := (64 - cnt) >> 3
				pos += k
				cnt += 8 * k
			} else {
				b.Value, b.Count, b.Pos = val, cnt, pos
				b.Fill()
				val, cnt, pos = b.Value, b.Count, b.Pos
			}
		}
		// Each decision below is arith.Step written out, so that there is a
		// single branch for the compiler to emit.
		split := 1 + (rng-1)*uint32(p[0])>>8
		if val < uint64(split)<<56 {
			val, rng, cnt = arith.Normalize(val, split, cnt)
			c[3]++
			break
		}
		val, rng, cnt = arith.Normalize(val-uint64(split)<<56, rng-split, cnt)
		for {
			split = 1 + (rng-1)*uint32(p[1])>>8
			if val >= uint64(split)<<56 {
				val, rng, cnt = arith.Normalize(val-uint64(split)<<56, rng-split, cnt)
				break
			}
			val, rng, cnt = arith.Normalize(val, split, cnt)
			c[0]++
			cache[o.pos%1024] = 0
			scale = q[1]
			n++
			if n >= most {
				goto done
			}
			o = &order[n]
			ctx = int(1+cache[o.a%1024]+cache[o.b%1024]) >> 1
			band = o.band
			p = &probs[band%6][ctx%6]
			c = &counts[band%6][ctx%6]
			if cnt < 50 {
				b.Value, b.Count, b.Pos = val, cnt, pos
				b.Fill()
				val, cnt, pos = b.Value, b.Count, b.Pos
			}
		}
		{
			v := int64(1)
			level := uint8(1)
			split = 1 + (rng-1)*uint32(p[2])>>8
			if val < uint64(split)<<56 {
				val, rng, cnt = arith.Normalize(val, split, cnt)
				c[1]++
			} else {
				val, rng, cnt = arith.Normalize(val-uint64(split)<<56, rng-split, cnt)
				c[2]++
				pp := &pareto[p[2]-1]
				split = 1 + (rng-1)*uint32(pp[0])>>8
				if val < uint64(split)<<56 {
					val, rng, cnt = arith.Normalize(val, split, cnt)
					split = 1 + (rng-1)*uint32(pp[1])>>8
					if val < uint64(split)<<56 {
						val, rng, cnt = arith.Normalize(val, split, cnt)
						v, level = 2, 2
					} else {
						val, rng, cnt = arith.Normalize(val-uint64(split)<<56, rng-split, cnt)
						level = 3
						split = 1 + (rng-1)*uint32(pp[2])>>8
						if val < uint64(split)<<56 {
							val, rng, cnt = arith.Normalize(val, split, cnt)
							v = 3
						} else {
							val, rng, cnt = arith.Normalize(val-uint64(split)<<56, rng-split, cnt)
							v = 4
						}
					}
				} else {
					val, rng, cnt = arith.Normalize(val-uint64(split)<<56, rng-split, cnt)
					b.Value, b.Range, b.Count, b.Pos = val, rng, cnt, pos
					v, level = large(b, pp, t.job.h.depth)
					b.Fill()
					val, rng, cnt, pos = b.Value, b.Range, b.Count, b.Pos
				}
			}
			cache[o.pos%1024] = level
			v = v * int64(scale) >> half
			scale = q[1]
			// The sign is a coin toss, so avoid branching on it.
			split = 1 + (rng-1)>>1
			big := uint64(split) << 56
			_, borrow := bits.Sub64(val, big, 0)
			neg := borrow - 1 // all ones if the bit is set
			val, rng, cnt = arith.Normalize(val-big&neg, split+(rng-2*split)&uint32(neg), cnt)
			mask |= uint32(o.pos)
			if !deep {
				v = min(v, 32767) // no valid stream has more
				v = v ^ int64(neg) - int64(neg)
				out[k&2047] = uint32(o.pos)<<16 | uint32(uint16(v))
				k++
			} else {
				v = v ^ int64(neg) - int64(neg)
				out[k] = uint32(o.pos)
				out[k+1] = uint32(v)
				k += 2
			}
		}
		n++
		o = &order[n]
		ctx = int(1+cache[o.a%1024]+cache[o.b%1024]) >> 1
	}
done:
	b.Pos, b.Value, b.Range, b.Count = pos, val, rng, cnt
	size := k - 1
	if deep {
		size >>= 1
	}
	out[0] = uint32(size) | mask<<tokenCount
	t.tokens = t.tokens[:at+k]
	return n
}

// large reads the rest of a coefficient of 5 or more.
func large(b *arith.Reader, p *[8]uint8, depth int) (int64, uint8) {
	read := func(v int64, probs ...uint8) int64 {
		extra := int64(0)
		for _, p := range probs {
			extra = extra<<1 | int64(b2i(b.Bit(p)))
		}
		return v + extra
	}
	if !b.Bit(p[3]) {
		if !b.Bit(p[4]) {
			return read(5, 159), 4
		}
		return read(7, 165, 145), 4
	}
	if !b.Bit(p[5]) {
		if !b.Bit(p[6]) {
			return read(11, 173, 148, 140), 5
		}
		return read(19, 176, 155, 140, 135), 5
	}
	if !b.Bit(p[7]) {
		return read(35, 180, 157, 141, 134, 130), 5
	}
	return read(67, cat6[12-depth:]...), 5
}
