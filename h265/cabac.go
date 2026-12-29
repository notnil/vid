package h265

import (
	"encoding/binary"
	"math/bits"
)

// Context indices.
const (
	ctxSaoMerge = iota
	ctxSaoType
	ctxSplit
	_
	_
	ctxBypass
	ctxSkip
	_
	_
	ctxPredMode
	ctxPart
	_
	_
	_
	ctxPrevIntra
	ctxChroma
	ctxRootCbf
	ctxMergeFlag
	ctxMergeIdx
	ctxInterPred
	_
	_
	_
	_
	ctxRefIdx
	_
	ctxPredictor
	ctxDiffer0 // the motion vector difference is not zero
	ctxDiffer1
	ctxQPDelta
	_
	ctxSplitTx
	_
	_
	ctxCbfLuma
	_
	ctxCbfChroma
	_
	_
	_
	_
	ctxSkipTx
	_
	ctxRdpcm
	_
	ctxRdpcmDir
	_
	ctxChromaAdj
	ctxChromaAdjIdx
	ctxResScale
	ctxResSign  = ctxResScale + 8
	ctxLastX    = ctxResSign + 2
	ctxLastY    = ctxLastX + 18
	ctxGroup    = ctxLastY + 18
	ctxSig      = ctxGroup + 4
	ctxGreater1 = ctxSig + 44
	ctxGreater2 = ctxGreater1 + 24
	numContexts = ctxGreater2 + 6
)

// initValues seed the contexts of intra slices, and of the two kinds of inter
// slices.
var initValues = func() (t [3][numContexts]uint8) {
	set := func(ctx int, lists ...[]uint8) {
		for i := range t {
			copy(t[i][ctx:], lists[min(i, len(lists)-1)])
		}
	}
	set(ctxSaoMerge, []uint8{153})
	set(ctxSaoType, []uint8{200}, []uint8{185}, []uint8{160})
	set(ctxSplit, []uint8{139, 141, 157}, []uint8{107, 139, 126})
	set(ctxBypass, []uint8{154})
	set(ctxSkip, []uint8{154, 154, 154}, []uint8{197, 185, 201})
	set(ctxPredMode, []uint8{154}, []uint8{149}, []uint8{134})
	set(ctxPart, []uint8{184, 154, 154, 154}, []uint8{154, 139, 154, 154})
	set(ctxPrevIntra, []uint8{184}, []uint8{154}, []uint8{183})
	set(ctxChroma, []uint8{63}, []uint8{152})
	set(ctxRootCbf, []uint8{79})
	set(ctxMergeFlag, []uint8{154}, []uint8{110}, []uint8{154})
	set(ctxMergeIdx, []uint8{154}, []uint8{122}, []uint8{137})
	set(ctxInterPred, []uint8{95, 79, 63, 31, 31})
	set(ctxRefIdx, []uint8{153, 153})
	set(ctxPredictor, []uint8{168})
	set(ctxDiffer0, []uint8{154, 154}, []uint8{140, 198}, []uint8{169, 198})
	set(ctxQPDelta, []uint8{154, 154})
	set(ctxSplitTx, []uint8{153, 138, 138}, []uint8{124, 138, 94}, []uint8{224, 167, 122})
	set(ctxCbfLuma, []uint8{111, 141}, []uint8{153, 111})
	set(ctxCbfChroma, []uint8{94, 138, 182, 154, 154}, []uint8{149, 107, 167, 154, 154}, []uint8{149, 92, 167, 154, 154})
	set(ctxSkipTx, []uint8{139, 139})
	set(ctxRdpcm, []uint8{139, 139, 139, 139})
	set(ctxChromaAdj, []uint8{154, 154})
	set(ctxResScale, []uint8{154, 154, 154, 154, 154, 154, 154, 154, 154, 154})
	last := [3][]uint8{
		{110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63},
		{125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108},
		{125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93},
	}
	set(ctxLastX, last[0], last[1], last[2])
	set(ctxLastY, last[0], last[1], last[2])
	set(ctxGroup, []uint8{91, 171, 134, 141}, []uint8{121, 140, 61, 154})
	set(ctxSig, []uint8{
		111, 111, 125, 110, 110, 94, 124, 108, 124, 107, 125, 141, 179, 153, 125, 107, 125, 141, 179, 153, 125, 107,
		125, 141, 179, 153, 125, 140, 139, 182, 182, 152, 136, 152, 136, 153, 136, 139, 111, 136, 139, 111, 141, 111,
	}, []uint8{
		155, 154, 139, 153, 139, 123, 123, 63, 153, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154, 166,
		183, 140, 136, 153, 154, 170, 153, 123, 123, 107, 121, 107, 121, 167, 151, 183, 140, 151, 183, 140, 140, 140,
	}, []uint8{
		170, 154, 139, 153, 139, 123, 123, 63, 124, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154, 166,
		183, 140, 136, 153, 154, 170, 153, 138, 138, 122, 121, 122, 121, 167, 151, 183, 140, 151, 183, 140, 140, 140,
	})
	set(ctxGreater1, []uint8{
		140, 92, 137, 138, 140, 152, 138, 139, 153, 74, 149, 92, 139, 107, 122, 152, 140, 179, 166, 182, 140, 227, 122, 197,
	}, []uint8{
		154, 196, 196, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 137, 169, 194, 166, 167, 154, 167, 137, 182,
	}, []uint8{
		154, 196, 167, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 122, 169, 208, 166, 167, 154, 152, 167, 182,
	})
	set(ctxGreater2, []uint8{138, 153, 136, 167, 152, 152}, []uint8{107, 167, 91, 122, 107, 167}, []uint8{107, 167, 91, 107, 107, 167})
	return t
}()

// contexts are probability states: the state index shifted up by one, with
// the more probable symbol in the low bit.
type contexts [numContexts]uint8

func (c *contexts) init(kind, qp int) {
	qp = min(max(qp, 0), 51)
	for i, v := range &initValues[kind] {
		slope, offset := int(v>>4)*5-45, int(v&15)<<3-16
		s := min(max(slope*qp>>4+offset, 1), 126)
		if s >= 64 {
			c[i] = uint8((s-64)<<1 | 1)
		} else {
			c[i] = uint8((63 - s) << 1)
		}
	}
}

// arith is the arithmetic decoder. val holds the offset with more bits
// below it that have been read ahead.
type arith struct {
	val  uint64
	rng  uint32
	more int // number of bits read ahead
	pos  int
	data []byte
	ctx  contexts
}

func (d *arith) start(data []byte, pos int) {
	d.data, d.pos = data, pos
	d.val, d.rng, d.more = 0, 510, -9
	d.fill()
	// No valid stream starts at the end of the range or beyond.
	d.val = min(d.val, uint64(d.rng)<<uint(d.more)-1)
}

// fill reads four bytes, or zeros past the end.
func (d *arith) fill() {
	var v uint32
	if d.pos+4 <= len(d.data) {
		v = binary.BigEndian.Uint32(d.data[d.pos:])
	} else {
		var w [4]byte
		if d.pos < len(d.data) {
			copy(w[:], d.data[d.pos:])
		}
		v = binary.BigEndian.Uint32(w[:])
	}
	d.pos += 4
	d.val = d.val<<32 | uint64(v)
	d.more += 32
}

// bytePos is the position of the first whole byte after the bits consumed.
func (d *arith) bytePos() int { return (8*d.pos - d.more + 7) >> 3 }

// overrun reports whether decoding went well past the end of the data.
func (d *arith) overrun() bool { return d.bytePos() > len(d.data)+8 }

func (d *arith) bin(ctx int) uint32 {
	c := &d.ctx[ctx]
	s := *c
	lps := uint32(rangeLPS[s>>1][d.rng>>6&3])
	rng := d.rng - lps
	scaled := uint64(rng) << (uint(d.more) & 63)
	if d.val < scaled {
		*c = nextState[s&127][0]
		if rng < 256 {
			rng <<= 1
			if d.more--; d.more < 0 {
				d.rng = rng
				d.fill()
				return uint32(s & 1)
			}
		}
		d.rng = rng
		return uint32(s & 1)
	}
	d.val -= scaled
	*c = nextState[s&127][1]
	n := bits.LeadingZeros32(lps) - 23
	d.rng = lps << (uint(n) & 31)
	if d.more -= n; d.more < 0 {
		d.fill()
	}
	return uint32(s&1) ^ 1
}

func (d *arith) bypass() uint32 {
	if d.more--; d.more < 0 {
		d.fill()
	}
	scaled := uint64(d.rng) << (uint(d.more) & 63)
	if d.val >= scaled {
		d.val -= scaled
		return 1
	}
	return 0
}

// peek returns the next n bypass bins, at most 16, without consuming them.
func (d *arith) peek(n int) uint32 {
	if d.more < n {
		d.fill()
	}
	return uint32(d.val / (uint64(d.rng) << (uint(d.more-n) & 63)))
}

// skip consumes n bins whose value is v.
func (d *arith) skip(n int, v uint32) {
	d.more -= n
	d.val -= uint64(v) * (uint64(d.rng) << (uint(d.more) & 63))
}

func (d *arith) bypassBits(n int) uint32 {
	var v uint32
	for n > 16 {
		h := d.peek(16)
		d.skip(16, h)
		v = v<<16 | h
		n -= 16
	}
	l := d.peek(n)
	d.skip(n, l)
	return v<<(uint(n)&31) | l
}

// significant decodes the bins for positions from down to 1 of a group. tab gives
// the context of each, on top of base. It adds the positions of the set ones
// to at, which holds n already, and returns their new number.
//
// The outcome of these bins is hard to foresee, so this avoids branches.
func (d *arith) significant(base int, tab *[16]uint8, from int, at *[16]uint8, n int) int {
	val, rng, more := d.val, d.rng, d.more
	ctx := (*[16]uint8)(d.ctx[base:])
	for k := from; k > 0; k-- {
		c := &ctx[tab[k&15]&15]
		s := uint32(*c)
		lps := uint32(rangeLPS[s>>1&63][rng>>6&3])
		rng -= lps
		scaled := uint64(rng) << (uint(more) & 63)
		less := uint64(int64(val-scaled) >> 63) // all ones for the likely symbol
		val -= scaled &^ less
		rng = lps ^ (lps^rng)&uint32(less)
		miss := uint32(1 + less) // one for the unlikely symbol
		*c = nextState[s&127][miss&1]
		shift := bits.LeadingZeros32(rng) - 23
		rng <<= uint(shift) & 31
		at[n&15] = uint8(k)
		n += int((s ^ miss) & 1)
		if more -= shift; more < 0 {
			d.val, d.more = val, more
			d.fill()
			val, more = d.val, d.more
		}
	}
	d.val, d.rng, d.more = val, rng, more
	return n
}

// terminate decodes a bin that ends a run of coded data when set.
func (d *arith) terminate() bool {
	d.rng -= 2
	scaled := uint64(d.rng) << (uint(d.more) & 63)
	if d.val >= scaled {
		return true
	}
	if d.rng < 256 {
		d.rng <<= 1
		if d.more--; d.more < 0 {
			d.fill()
		}
	}
	return false
}
