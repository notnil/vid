package vp8

import (
	"encoding/binary"
	"math/bits"

	"github.com/notnil/vid/internal/arith"
)

// A macroblock's 24 blocks of coefficients are kept in strips of four blocks,
// the four luma rows and then two rows holding U and V side by side. Within a
// strip a row of coefficients of all four blocks is contiguous.
const (
	stripLen = 64
	mbCoeffs = 6 * stripLen
)

// scan maps the coding order of coefficients to their place in a strip.
var scan = [16]uint8{0, 1, 16, 32, 17, 2, 3, 18, 33, 48, 49, 34, 19, 35, 50, 51}

const (
	planeYNoDC = iota // luma whose DC is in the second level
	planeY2
	planeUV
	planeY
)

// residuals reads the coefficients of a macroblock and dequantizes them. It
// notes in nz which blocks have any.
func (w *worker) residuals(r *arith.Reader, x int, mb *macroblock) {
	c, q, probs := &w.coeffs, &w.h.quants[mb.seg], &w.h.probs.tokens
	top, left := &w.topNZ[x], &w.leftNZ
	first, plane := 0, planeY
	mb.nz = 0
	if mb.y != predB && !mb.split {
		var dc [stripLen]int16
		n := coeffs(r, &probs[planeY2], int(top[8]+left[8]), &q.y2, 0, dc[:])
		nz := uint8(0)
		if n > 0 {
			nz = 1
			inverseWHT(&dc, c, n > 1)
			mb.nz = 0xFFFF
		}
		top[8], left[8] = nz, nz
		first, plane = 1, planeYNoDC
	}
	for j := range 4 {
		l := left[j]
		for i := range 4 {
			n := coeffs(r, &probs[plane], int(top[i]+l), &q.y1, first, c[j*stripLen+4*i:])
			l = 0
			if n > first {
				l = 1
				mb.nz |= 1 << (4*j + i)
			}
			top[i] = l
		}
		left[j] = l
	}
	for ch := range 2 {
		t, le := top[4+2*ch:6+2*ch], left[4+2*ch:6+2*ch]
		for j := range 2 {
			l := le[j]
			for i := range 2 {
				n := coeffs(r, &probs[planeUV], int(t[i]+l), &q.uv, 0, c[(4+j)*stripLen+8*ch+4*i:])
				l = 0
				if n > 0 {
					l = 1
					mb.nz |= 1 << (16 + 4*j + 2*ch + i)
				}
				t[i] = l
			}
			le[j] = l
		}
	}
}

var bands = [17]uint8{0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 0}

var catProbs = [4][]uint8{
	{173, 148, 140},
	{176, 155, 140, 135},
	{180, 157, 141, 134, 130},
	{254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129},
}

// coeffs reads one block starting at coefficient n and returns the position
// after its last one, or the starting n if there is none.
func coeffs(b *arith.Reader, probs *[nBand][nContext][nProb]uint8, ctx int, q *[2]int32, n int, out []int16) int {
	c := (*[52]int16)(out)
	p := &probs[bands[n]&7][ctx]
	// The state lives in local variables, which stay in registers.
	val, rng, cnt, pos := b.Value, b.Range, b.Count, b.Pos
	src := b.Src
	last := n
	scale := q[min(n, 1)]
	for n < 16 {
		// A bit takes at most 7 places, so this is enough for the seven bits
		// of a small coefficient.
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
		// Each decision below is step written out, so that there is a single
		// branch for the compiler to emit.
		split := 1 + (rng-1)*uint32(p[0])>>8
		if val < uint64(split)<<56 {
			val, rng, cnt = arith.Normalize(val, split, cnt)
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
			n++
			scale = q[1]
			if n == 16 {
				last = 16 // zeros up to the end count, too
				goto done
			}
			p = &probs[bands[n]&7][0]
			if cnt < 50 {
				b.Value, b.Count, b.Pos = val, cnt, pos
				b.Fill()
				val, cnt, pos = b.Value, b.Count, b.Pos
			}
		}
		next := &probs[bands[n+1]&7]
		v := int32(1)
		split = 1 + (rng-1)*uint32(p[2])>>8
		if val < uint64(split)<<56 {
			val, rng, cnt = arith.Normalize(val, split, cnt)
			p = &next[1]
		} else {
			val, rng, cnt = arith.Normalize(val-uint64(split)<<56, rng-split, cnt)
			split = 1 + (rng-1)*uint32(p[3])>>8
			if val < uint64(split)<<56 {
				val, rng, cnt = arith.Normalize(val, split, cnt)
				split = 1 + (rng-1)*uint32(p[4])>>8
				if val < uint64(split)<<56 {
					val, rng, cnt = arith.Normalize(val, split, cnt)
					v = 2
				} else {
					val, rng, cnt = arith.Normalize(val-uint64(split)<<56, rng-split, cnt)
					split = 1 + (rng-1)*uint32(p[5])>>8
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
				v = large(b, p)
				b.Fill()
				val, rng, cnt, pos = b.Value, b.Range, b.Count, b.Pos
			}
			p = &next[2]
		}
		// The sign is a coin toss, so avoid branching on it.
		split = 1 + (rng-1)>>1
		big := uint64(split) << 56
		_, borrow := bits.Sub64(val, big, 0)
		neg := borrow - 1 // all ones if the bit is set
		val, rng, cnt = arith.Normalize(val-big&neg, split+(rng-2*split)&uint32(neg), cnt)
		v = v ^ int32(neg) - int32(neg)
		c[scan[n&15]] = int16(v * scale)
		scale = q[1]
		n++
		last = n
	}
done:
	b.Pos, b.Value, b.Range, b.Count = pos, val, rng, cnt
	return last
}

// large reads the rest of a coefficient of 5 or more.
func large(b *arith.Reader, p *[nProb]uint8) (v int32) {
	if !b.Bit(p[6]) {
		if !b.Bit(p[7]) {
			v = 5
			if b.Bit(159) {
				v = 6
			}
			return v
		}
		v = 7
		if b.Bit(165) {
			v += 2
		}
		if b.Bit(145) {
			v++
		}
		return v
	}
	cat := 0
	if b.Bit(p[8]) {
		cat = 2
		if b.Bit(p[10]) {
			cat = 3
		}
	} else if b.Bit(p[9]) {
		cat = 1
	}
	for _, pr := range catProbs[cat] {
		v <<= 1
		if b.Bit(pr) {
			v |= 1
		}
	}
	return v + 3 + 8<<cat
}

// inverseWHT spreads the second-level transform over the DC coefficients of
// the luma blocks.
func inverseWHT(in *[stripLen]int16, out *[mbCoeffs]int16, full bool) {
	if !full {
		v := int16((int32(in[0]) + 3) >> 3)
		for j := range 4 {
			for i := range 4 {
				out[j*stripLen+4*i] = v
			}
		}
		return
	}
	var m [16]int32
	for i := range 4 {
		a0, a1 := int32(in[i])+int32(in[48+i]), int32(in[16+i])+int32(in[32+i])
		a2, a3 := int32(in[16+i])-int32(in[32+i]), int32(in[i])-int32(in[48+i])
		m[i], m[8+i], m[4+i], m[12+i] = a0+a1, a0-a1, a3+a2, a3-a2
	}
	for j := range 4 {
		dc := m[4*j] + 3
		a0, a1 := dc+m[4*j+3], m[4*j+1]+m[4*j+2]
		a2, a3 := m[4*j+1]-m[4*j+2], dc-m[4*j+3]
		o := out[j*stripLen:][:16]
		o[0], o[4], o[8], o[12] = int16((a0+a1)>>3), int16((a3+a2)>>3), int16((a0-a1)>>3), int16((a3-a2)>>3)
	}
}
