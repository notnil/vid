package h264

import (
	"math/bits"

	"github.com/notnil/vid/internal/look"
)

// tuning is how much effort the encoder makes.
type tuning struct {
	noise         int  // skip a macroblock at once if what is left is worth less than this
	refs          int  // reference pictures for each list
	span          int  // steps of the hexagon search
	half, quarter int  // steps of the refinement
	small         bool // partitions below 16x16
	rate          int  // 0: compare sums of differences; 1: code the best two; 2: code all likely ones
	trellis       int  // choose levels by rate and distortion: 1: for the best choice; 2: for all
	// thorough goes on with what looks up to an eighth worse than the best so
	// far, not just a little: partitions, intra modes, and vectors that have
	// yet to be refined.
	thorough bool
	bframes  int
	ahead    int // frames that the lookahead sees
}

// trial is a macroblock that is coded to see what it takes.
type trial struct {
	choice
	levels levels
	y      [256]uint8 // reconstructed
	c      [128]uint8
	cost   uint64
}

// encWorker encodes one picture at a time.
type encWorker struct {
	worker
	rec    *recon[uint8]
	k      encKernels
	tune   *tuning
	e      binEncoder // the output
	count  binEncoder // for estimates
	src    *look.Frame
	cur    *surface
	refs   [2][]*surface
	number int

	srcY   [256]uint8
	srcC   [128]uint8
	q      *quantizer
	mbQP   int
	lambda int32
	lam2   uint64

	trials     [2]trial
	best, next *trial

	direct   inferred
	predY    [256]uint8
	predC    [128]uint8
	predC2   [128]uint8
	twoY     [2][256]uint8
	twoC     [2][128]uint8
	tmp      [256 + 32]uint8
	coef     [128]int16
	coefBack [128]int16
	canvas   [17 * 32]uint8
	edge     [13]uint8
	above    [16]uint8
	left     [16]uint8
	scratch  mbInfo

	work      blocks
	trellisOn bool

	// whole is the least cost of a whole vector for the current partition, over
	// all references, or 0.
	whole int32
	hint  []mv // vectors that the lookahead found, for each list
}

// blocks has room for transforms. It is not on the stack because the kernels
// are called through pointers, which makes their arguments escape.
type blocks struct {
	src4      strip
	src8      rows
	pred4     [3]strip
	pred8     [5]rows
	c4, back4 [64]int16
	back8     [128]int16
	satd      [4]int32
	c, lev    [256]int16
	cC, levC  [2][64]int16
	in        [64]int16
	factor    [64]uint16
}

const canvasAt = 32 + 8 // the first sample in the canvas

func newEncWorker(t *tuning) *encWorker {
	x := &encWorker{tune: t, k: newEncKernels(), rec: new(recon[uint8])}
	x.best, x.next = &x.trials[0], &x.trials[1]
	x.count.counting = true
	x.trellisOn = t.trellis == 2
	return x
}

func (x *encWorker) setQP(qp int) {
	x.mbQP = qp
	x.q = &quantizers[qp]
	x.lambda, x.lam2 = x.q.lambda, x.q.lambda2
}

// loadSource copies the macroblock to encode.
func (x *encWorker) loadSource() {
	w := 16 * x.mbw
	o := 16*x.mby*w + 16*x.mbx
	x.k.load((*rows)(x.srcY[:]), x.src.Y[o:], w)
	x.k.load((*rows)(x.srcY[128:]), x.src.Y[o+8*w:], w)
	for y := range 8 {
		o := (8*x.mby+y)*w/2 + 8*x.mbx
		*(*[8]uint8)(x.srcC[16*y:]) = *(*[8]uint8)(x.src.U[o:])
		*(*[8]uint8)(x.srcC[16*y+8:]) = *(*[8]uint8)(x.src.V[o:])
	}
}

// decimate4 and decimate8 are the values of single coefficients of one after a
// run of zeros. Blocks with a small sum are not worth their bits.
var decimate4 = [16]uint8{3, 2, 2, 1, 1, 1}
var decimate8 = [64]uint8{3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}

func worth(level []int16, table []uint8) int {
	s, last := 0, -1
	for i, v := range level {
		if v == 0 {
			continue
		}
		if v > 1 || v < -1 {
			return 9
		}
		s += int(table[i-last-1])
		last = i
	}
	return s
}

// codeLuma transforms and quantizes the difference between the source and a
// prediction, and reconstructs it, for kinds other than intra 4x4 and 8x8.
func (x *encWorker) codeLuma(t *trial, pred *[256]uint8) {
	t.y = *pred
	t.nz = 0
	t.cbp &^= 15
	list := flag(t.kind&mbInter != 0)
	if t.kind&mbI16 != 0 {
		x.codeLuma16(t, pred)
		return
	}
	thin := list == 1 && !x.trellisOn
	total := 0
	if t.kind&mbT8 != 0 {
		for y := range 2 {
			x.k.forward8(&x.coef, (*rows)(x.srcY[128*y:]), (*rows)(pred[128*y:]))
			lev := &x.work.back8
			*lev = [128]int16{}
			any := false
			for b := range 2 {
				n := 64 * (2*y + b)
				level := t.levels.luma[n:][:64]
				if !x.quant8((*[64]int16)(lev[64*b:]), (*[64]int16)(x.coef[64*b:]), (*[64]int16)(level), list) {
					continue
				}
				if thin {
					v := worth(level, decimate8[:])
					if v < 4 {
						clear(lev[64*b:][:64])
						continue
					}
					total += v
				}
				any = true
				t.cbp |= 1 << (2*y + b)
				t.nz |= 0x33 << (8*y + 2*b)
			}
			if any {
				x.k.scale8(&x.coefBack, lev, x.mbQP)
				x.k.inverse8((*rows)(t.y[128*y:]), &x.coefBack)
			}
		}
	} else {
		all := &x.work.lev
		var score [4]int
		c := &x.work.c4
		for y := range 4 {
			x.k.forward4(c, (*strip)(x.srcY[64*y:]), (*strip)(pred[64*y:]))
			for b := range 4 {
				z := 4*y + b
				l := (*[16]int16)(all[64*y+16*b:])
				level := t.levels.luma[16*int(zorder[z]):][:16]
				if !x.quant4(l, (*[16]int16)(c[16*b:]), (*[16]int16)(level), list, 2) {
					continue
				}
				if thin {
					score[y>>1<<1+b>>1] += worth(level, decimate4[:])
				}
				t.nz |= 1 << z
			}
		}
		for i := range 4 {
			mask := uint16(0x33) << (i >> 1 * 8) << (i & 1 * 2)
			if t.nz&mask == 0 {
				continue
			}
			if thin && score[i] < 4 {
				t.nz &^= mask
				continue
			}
			total += score[i]
			t.cbp |= 1 << i
		}
		if thin && total < 6 {
			t.nz, t.cbp = 0, t.cbp&^15
		}
		for y := range 4 {
			n := t.nz >> (4 * y) & 15
			if n == 0 {
				continue
			}
			c := (*[64]int16)(x.coefBack[:])
			for b := range 4 {
				if n>>b&1 != 0 {
					x.k.scale((*[16]int16)(c[16*b:]), (*[16]int16)(all[64*y+16*b:]), &x.q.back4)
				} else {
					*(*[16]int16)(c[16*b:]) = [16]int16{}
				}
			}
			x.k.inverse4((*strip)(t.y[64*y:]), c)
		}
		return
	}
	if thin && total < 6 && t.cbp&15 != 0 {
		t.nz, t.cbp = 0, t.cbp&^15
		t.y = *pred
	}
}

// quant4 quantizes a block. Level gets the coefficients in the order of the
// scan, out in the order of memory.
func (x *encWorker) quant4(out, c, level *[16]int16, list, cat int) bool {
	if x.trellisOn {
		return x.trellis4(out, c, level, list, cat)
	}
	if !x.k.quant(out, c, &x.q.factor4, &x.q.bias4[list]) {
		return false
	}
	for i, s := range &scans4[0] {
		level[i] = out[s&15]
	}
	return true
}

func (x *encWorker) quant8(out, c, level *[64]int16, list int) bool {
	if x.trellisOn {
		return x.trellis8(out, c, level, list)
	}
	any := false
	for i := 0; i < 64; i += 16 {
		if x.k.quant((*[16]int16)(out[i:]), (*[16]int16)(c[i:]), (*[16]uint16)(x.q.factor8[i:]), (*[16]uint16)(x.q.bias8[list][i:])) {
			any = true
		}
	}
	if any {
		for i, s := range &scans8[0] {
			level[i] = out[s&63]
		}
	}
	return any
}

// quantDC quantizes a DC coefficient, which has twice the scale.
func (x *encWorker) quantDC(v int32, list int) int16 {
	f, b := uint32(x.q.factor4[0]), 2*uint32(x.q.bias4[list][0])
	a := int16((uint32(abs(v)) + b) * f >> 17)
	if v < 0 {
		return -a
	}
	return a
}

func (x *encWorker) codeLuma16(t *trial, pred *[256]uint8) {
	c, lev := &x.work.c, &x.work.lev
	var dc [16]int32
	for y := range 4 {
		s := (*[64]int16)(c[64*y:])
		x.k.forward4(s, (*strip)(x.srcY[64*y:]), (*strip)(pred[64*y:]))
		for b := range 4 {
			dc[4*b+y] = int32(s[16*b]) // transposed
			s[16*b] = 0
		}
	}
	any := false
	for z := range 16 {
		level := (*[16]int16)(t.levels.luma[16*int(zorder[z]):])
		if x.quant4((*[16]int16)(lev[16*z:]), (*[16]int16)(c[16*z:]), level, 0, 1) {
			t.nz |= 1 << z
			any = true
		}
	}
	if any {
		t.cbp |= 15
	}
	hadamard(&dc)
	t.dc &^= 1
	var back [16]int32
	for i, s := range &scans4[0] {
		v := x.quantDC((dc[s&15]+1)>>1, 0)
		t.levels.dc[i] = v
		back[s&15] = int32(v)
		if v != 0 {
			t.dc |= 1
		}
	}
	if t.dc&1 == 0 && !any {
		return
	}
	hadamard(&back)
	scale := int32(x.q.back4[0])
	for y := range 4 {
		o := (*[64]int16)(x.coefBack[:])
		for b := range 4 {
			x.k.scale((*[16]int16)(o[16*b:]), (*[16]int16)(lev[16*(4*y+b):]), &x.q.back4)
			o[16*b] = int16((back[4*b+y]*scale*16 + 32) >> 6)
		}
		x.k.inverse4((*strip)(t.y[64*y:]), o)
	}
}

// codeChroma does the same for both chroma planes.
func (x *encWorker) codeChroma(t *trial, pred *[128]uint8) {
	t.c = *pred
	t.cbp &= 15
	t.nzC = 0
	t.dc &^= 6
	list := flag(t.kind&mbInter != 0)
	luma := x.q
	x.q = &quantizers[chromaQP(x.mbQP, x.s.pps.chromaQP[0], 8)]
	var dc [2][4]int32
	c, lev := &x.work.cC, &x.work.levC
	for y := range 2 {
		x.k.forward4(&c[y], (*strip)(x.srcC[64*y:]), (*strip)(pred[64*y:]))
		for b := range 4 {
			dc[b>>1][2*y+b&1] = int32(c[y][16*b])
			c[y][16*b] = 0
		}
	}
	thin := list == 1 && !x.trellisOn
	score := 0
	for y := range 2 {
		for b := range 4 {
			i := b>>1<<2 + 2*y + b&1
			level := (*[16]int16)(t.levels.chroma[b>>1][16*(2*y+b&1):])
			if x.quant4((*[16]int16)(lev[y][16*b:]), (*[16]int16)(c[y][16*b:]), level, list, 4) {
				t.nzC |= 1 << i
				if thin {
					score += worth(level[1:], decimate4[:])
				}
			}
		}
	}
	if thin && score < 7 {
		t.nzC = 0
	}
	any := t.nzC != 0
	var back [2][4]int32
	scale := int32(x.q.back4[0])
	for p := range 2 {
		d := &dc[p]
		a, b, e, f := d[0]+d[1], d[0]-d[1], d[2]+d[3], d[2]-d[3]
		var l [4]int32
		for i, v := range [4]int32{a + e, b + f, a - e, b - f} {
			q := x.quantDC(v, list)
			t.levels.dcC[p][i] = q
			l[i] = int32(q)
			if q != 0 {
				t.dc |= 2 << p
				any = true
			}
		}
		a, b, e, f = l[0]+l[1], l[0]-l[1], l[2]+l[3], l[2]-l[3]
		for i, v := range [4]int32{a + e, b + f, a - e, b - f} {
			back[p][i] = v * scale * 16 >> 5
		}
	}
	if any {
		if t.nzC != 0 {
			t.cbp |= 2 << 4
		} else {
			t.cbp |= 1 << 4
		}
		for y := range 2 {
			o := (*[64]int16)(x.coefBack[:])
			for b := range 4 {
				d := (*[16]int16)(o[16*b:])
				if t.nzC>>(b>>1<<2+2*y+b&1)&1 != 0 {
					x.k.scale(d, (*[16]int16)(lev[y][16*b:]), &x.q.back4)
				} else {
					*d = [16]int16{}
				}
				d[0] = int16(back[b>>1][2*y+b&1])
			}
			x.k.inverse4((*strip)(t.c[64*y:]), o)
		}
	}
	x.q = luma
}

// distortion is the sum of squared errors of a trial.
func (x *encWorker) distortion(y *[256]uint8, c *[128]uint8) uint64 {
	a, b := x.k.ssd((*rows)(x.srcY[:]), (*rows)(y[:]))
	d, e := x.k.ssd((*rows)(x.srcY[128:]), (*rows)(y[128:]))
	f, g := x.k.ssd(&x.srcC, c)
	return uint64(a) + uint64(b) + uint64(d) + uint64(e) + uint64(f) + uint64(g)
}

// startCount prepares an estimate that starts from the state of the output.
func (x *encWorker) startCount() {
	*(*[460]uint8)(x.count.state[:]) = *(*[460]uint8)(x.e.state[:])
	x.count.cost = 0
}

// finish sets the cost of a trial.
func (x *encWorker) finish(t *trial) {
	t.level = &t.levels
	t.qp = x.mbQP
	x.startCount()
	last := x.lastDQP
	x.writeMacroblock(&x.count, &t.choice, &x.direct, &x.scratch)
	x.lastDQP = last
	t.cost = x.distortion(&t.y, &t.c)<<8 + x.lam2*uint64(x.count.cost)>>8
	x.keep(t)
}

// keep makes t the best trial if it is cheaper.
func (x *encWorker) keep(t *trial) {
	if x.best.cost > t.cost {
		x.best, x.next = t, x.best
	}
}

// refineBest codes the best choice again, this time with the levels chosen by rate
// and distortion.
func (x *encWorker) refineBest() {
	b := x.best
	if x.tune.trellis != 1 || b.kind&mbSkip != 0 || b.cbp == 0 && b.dc == 0 {
		return
	}
	x.trellisOn = true
	t := x.next
	t.choice = b.choice
	switch {
	case b.kind&mbI16 != 0:
		x.predict16(&x.predY, b.mode16)
		x.codeLuma(t, &x.predY)
	case b.kind&mbI8 != 0:
		x.codeIntra8(t, 1<<30)
	case b.kind&mbI4 != 0:
		x.codeIntra4(t, 1<<30)
	default:
		x.predictChoice(&t.choice, &x.predY, &x.predC)
		x.codeLuma(t, &x.predY)
		if t.cbp&15 == 0 {
			t.kind &^= mbT8
		}
	}
	if b.kind&mbInter == 0 {
		x.predictC(&x.predC, b.modeC)
	}
	x.codeChroma(t, &x.predC)
	x.finish(t)
	x.trellisOn = false
}

// tryInter codes a macroblock with the motion of c.
func (x *encWorker) tryInter(c *choice) {
	x.predictChoice(c, &x.predY, &x.predC)
	t8 := x.s.pps.transform8x8
	if x.tune.rate == 0 && t8 {
		// The transform that leaves less.
		s4 := x.satd(part{0, 0, 2, 2}, x.predY[:], 16)
		s8 := x.satd8(&x.predY)
		t8 = s8 < s4
		t := x.next
		t.choice = *c
		if t8 {
			t.kind |= mbT8
		}
		x.codeLuma(t, &x.predY)
		if t.cbp&15 == 0 {
			t.kind &^= mbT8
		}
		x.codeChroma(t, &x.predC)
		x.finish(t)
		return
	}
	t := x.next
	t.choice = *c
	x.codeChroma(t, &x.predC)
	x.codeLuma(t, &x.predY)
	x.finish(t)
	if t8 {
		u := x.next
		u.choice = *c
		u.kind |= mbT8
		if u != t {
			x.copyChroma(u, t)
		} else {
			x.codeChroma(u, &x.predC)
		}
		x.codeLuma(u, &x.predY)
		if u.cbp&15 != 0 {
			x.finish(u)
		}
	}
}

func (x *encWorker) copyChroma(u, t *trial) {
	u.c, u.nzC, u.levels.chroma, u.levels.dcC = t.c, t.nzC, t.levels.chroma, t.levels.dcC
	u.cbp, u.dc = u.cbp&15|t.cbp&^15, u.dc&1|t.dc&^1
}

func (x *encWorker) satd8(p *[256]uint8) int32 {
	a, b := x.k.satd8((*rows)(x.srcY[:]), (*rows)(p[:]))
	c, d := x.k.satd8((*rows)(x.srcY[128:]), (*rows)(p[128:]))
	return a + b + c + d
}

// predictChoice builds the prediction of inter macroblocks.
func (x *encWorker) predictChoice(c *choice, y *[256]uint8, uv *[128]uint8) {
	one := func(p part, b int) {
		x.predictBoth(y, uv, p, c.lists[b], [2]int8{c.refs[0][b], c.refs[1][b]}, [2]mv{c.mvs[0][b], c.mvs[1][b]})
	}
	switch c.shape {
	case shape16x16:
		one(part{0, 0, 2, 2}, 0)
	case shape16x8:
		one(part{0, 0, 2, 1}, 0)
		one(part{0, 1, 2, 1}, 2)
	case shape8x16:
		one(part{0, 0, 1, 2}, 0)
		one(part{1, 0, 1, 2}, 1)
	default:
		for b := range 4 {
			one(part{b & 1, b >> 1, 1, 1}, b)
		}
	}
}

// flat reports if all blocks of a choice move alike, and makes it 16x16.
func (c *choice) flat() bool {
	for b := 1; b < 4; b++ {
		if c.lists[b] != c.lists[0] {
			return false
		}
		for l := range 2 {
			if c.lists[0]>>l&1 != 0 && (c.refs[l][b] != c.refs[l][0] || c.mvs[l][b] != c.mvs[l][0]) {
				return false
			}
		}
	}
	return true
}

// skipChoice is the motion of a skipped macroblock. The caches must have the
// neighbors.
func (x *encWorker) skipChoice() (c choice) {
	c.kind = mbInter | mbSkip
	if x.s.kind == sliceP {
		v := mv{}
		if a, b := at(-1, 0), at(0, -1); x.a >= 0 && x.b >= 0 &&
			!(x.worker.refs[0][a] == 0 && x.mvs[0][a] == mv{}) && !(x.worker.refs[0][b] == 0 && x.mvs[0][b] == mv{}) {
			v = x.predict(0, 0, 0, 4, 0)
		}
		c.shape = shape16x16
		c.lists = [4]uint8{1, 1, 1, 1}
		c.mvs[0] = [4]mv{v, v, v, v}
		return c
	}
	c.kind |= mbDirect
	x.predictDirect(15)
	d := &x.direct
	for i := range 4 {
		k := at(i&1*2, i&2)
		d.lists[i] = x.subPred[i]
		for l := range 2 {
			d.refs[l] = x.worker.refs[l][k]
			d.mvs[l][i] = x.mvs[l][k]
			c.refs[l][i] = d.refs[l]
		}
	}
	c.lists, c.mvs = d.lists, d.mvs
	c.shape = shape8x8
	c.direct = 15
	if c.flat() {
		c.shape = shape16x16
	}
	return c
}

// onlyNoise reports if nothing would be left of the difference between the
// source and the prediction after quantization.
func (x *encWorker) onlyNoise(y *[256]uint8, uv *[128]uint8) bool {
	c, l := &x.work.c4, &x.work.back4
	total := 0
	for i := range 4 {
		x.k.forward4(c, (*strip)(x.srcY[64*i:]), (*strip)(y[64*i:]))
		for b := range 4 {
			o := (*[16]int16)(l[16*b:])
			if x.k.quant(o, (*[16]int16)(c[16*b:]), &x.q.factor4, &x.q.bias4[0]) {
				var level [16]int16
				for i, s := range &scans4[0] {
					level[i] = o[s&15]
				}
				if total += worth(level[:], decimate4[:]); total >= x.tune.noise {
					return false
				}
			}
		}
	}
	q := &quantizers[chromaQP(x.mbQP, x.s.pps.chromaQP[0], 8)]
	var dc [2][4]int32
	for i := range 2 {
		x.k.forward4(c, (*strip)(x.srcC[64*i:]), (*strip)(uv[64*i:]))
		for b := range 4 {
			dc[b>>1][2*i+b&1] = int32(c[16*b])
			c[16*b] = 0
			if x.k.quant((*[16]int16)(l[16*b:]), (*[16]int16)(c[16*b:]), &q.factor4, &q.bias4[1]) {
				return false
			}
		}
	}
	luma := x.q
	x.q = q
	defer func() { x.q = luma }()
	for p := range dc {
		d := &dc[p]
		a, b, e, f := d[0]+d[1], d[0]-d[1], d[2]+d[3], d[2]-d[3]
		if x.quantDC(a+e, 1)|x.quantDC(b+f, 1)|x.quantDC(a-e, 1)|x.quantDC(b-f, 1) != 0 {
			return false
		}
	}
	return true
}

func bitsRef(r, count int) int32 {
	if count < 2 {
		return 0
	}
	return int32(2*bits.Len(uint(r+1)) - 1)
}
