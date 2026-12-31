package h264

import (
	"time"

	"github.com/notnil/vid/internal/look"
)

// job is a picture to encode.
type job struct {
	look.Job
	src    *look.Frame
	cur    *surface
	s      *slice
	refs   [2][]*surface
	qp     int
	qps    []int8 // of each macroblock, or nil
	prefix []byte // what comes before the slice
	header []byte // of the slice, without emulation prevention
	hints  [2][]look.MV

	dts    time.Duration
	out    []byte
	worker *encWorker
}

// inspect, if a test sets it, gets every picture after encoding.
var inspect func(*job)

func (x *encWorker) encode(j *job) {
	s := j.s
	x.src, x.cur, x.s, x.refs = j.src, j.cur, s, j.refs
	x.pic = j.cur.picture
	x.mbw, x.mbh = s.sps.mbw, s.sps.mbh
	n := x.mbw * x.mbh
	if len(x.owner) != n {
		x.owner, x.mbs = make([]uint16, n), make([]mbInfo, n)
	} else {
		clear(x.owner)
	}
	x.all = append(x.all[:0], s)
	x.rec.start(x.pic)
	table := 0
	if s.kind != sliceI {
		table = 1
	}
	x.cabac.contexts(table, s.qp)
	x.e.state = x.cabac.state
	x.e.start(append(x.e.out[:0], j.header...))
	x.worker.qp = s.qp
	x.lastDQP = false
	x.field, x.mbaff = false, false
	x.setQP(j.qp)
	refer := s.refIDC > 0 || inspect != nil
	for y := range x.mbh {
		x.mby = y
		need := min(16*(y+1)+maxDown+2, 16*x.mbh+reach)
		for _, l := range j.refs {
			for _, r := range l {
				r.wait(need)
			}
		}
		for i := range x.mbw {
			x.mbx = i
			x.xy = y*x.mbw + i
			if j.qps != nil {
				x.setQP(int(j.qps[x.xy]))
			}
			x.hints(j)
			x.macroblock()
			x.e.end(x.xy == n-1)
		}
		if refer && y > 0 {
			x.filterRow(y - 1)
			x.cur.complete(&x.k, y)
		}
	}
	if refer {
		x.filterRow(x.mbh - 1)
		x.cur.complete(&x.k, x.mbh)
	}
	if inspect != nil {
		inspect(j)
	}
	j.out = appendEscaped(append(make([]byte, 0, len(j.prefix)+len(x.e.out)+len(x.e.out)/64+16), j.prefix...), x.e.out)
	j.Size = len(j.out)
	x.src, x.cur, x.s, x.pic, x.refs = nil, nil, nil, nil, [2][]*surface{}
}

func (x *encWorker) hints(j *job) {
	x.hint = x.hint[:0]
	for _, h := range j.hints {
		v := mv{}
		if h != nil {
			v = mv{h[x.xy].X, h[x.xy].Y}
		}
		x.hint = append(x.hint, v)
	}
}

// filterRow applies the deblocking filter to a row of macroblocks.
func (x *encWorker) filterRow(row int) {
	s, mbx, mby, xy := x.s, x.mbx, x.mby, x.xy
	x.rec.deblock(&x.worker, row)
	x.s, x.mbx, x.mby, x.xy = s, mbx, mby, xy
}

// macroblock chooses how to code the current macroblock and writes it.
func (x *encWorker) macroblock() {
	x.findNeighbors()
	x.owner[x.xy] = 1
	x.loadSource()
	x.best.cost = 1 << 62
	if x.s.kind == sliceI {
		x.tryIntra(1<<30, 1<<30)
		x.refineBest()
		x.emit()
		return
	}
	x.loadMotion()
	skip := x.skipChoice()
	x.predictChoice(&skip, &x.predY, &x.predC)
	t := x.next
	t.choice = skip
	t.qp = x.worker.qp
	t.y, t.c = x.predY, x.predC
	if x.tune.noise > 0 && x.onlyNoise(&t.y, &t.c) {
		t.cost = 0
		x.keep(t)
		x.emit()
		return
	}
	x.startCount()
	x.count.bit(x.skipContext(), 1)
	t.cost = x.distortion(&t.y, &t.c)<<8 + x.lam2*uint64(x.count.cost)>>8
	x.keep(t)
	var found finds
	if x.s.kind == sliceP {
		x.searchP(&found, skip.mvs[0][0])
	} else {
		x.searchB(&found, &skip)
	}
	found.sort()
	limit := found.list[0].cost
	for i := range found.n {
		f := &found.list[i]
		if i > 0 && (i > x.tune.rate || f.cost > limit+limit>>3) {
			break
		}
		x.tryInter(&f.choice)
	}
	if x.tune.thorough {
		x.tryIntra(limit, limit+limit>>2)
	} else {
		x.tryIntra(limit, limit+limit>>3)
	}
	x.refineBest()
	x.emit()
}

// found is a way to predict the macroblock and what it seems to cost.
type found struct {
	choice
	cost int32
}

type finds struct {
	list [8]found
	n    int
}

func (f *finds) add(c *choice, cost int32) {
	f.list[f.n] = found{*c, cost}
	f.n++
}

func (f *finds) sort() {
	for i := 1; i < f.n; i++ {
		for k := i; k > 0 && f.list[k].cost < f.list[k-1].cost; k-- {
			f.list[k], f.list[k-1] = f.list[k-1], f.list[k]
		}
	}
}

// emit writes the best trial.
func (x *encWorker) emit() {
	t := x.best
	m := &x.mbs[x.xy]
	if t.kind&mbSkip != 0 {
		x.e.bit(x.skipContext(), 1)
		*m = mbInfo{kind: t.kind}
		if x.s.kind == sliceB {
			m.direct = 15
		}
		x.kind = t.kind
		x.lastDQP = false
		x.setSkip(&t.choice, &x.direct)
	} else {
		t.level = &t.levels
		x.worker.qp = x.writeMacroblock(&x.e, &t.choice, &x.direct, m)
	}
	x.setChromaQP(m)
	m.qp = int8(x.worker.qp)
	x.storeMotion()
	c := x.cur
	o := 16*x.mby*c.stride[0] + 16*x.mbx
	x.k.store(c.p8[0][o:], c.stride[0], (*rows)(t.y[:]))
	x.k.store(c.p8[0][o+8*c.stride[0]:], c.stride[0], (*rows)(t.y[128:]))
	o = 8*x.mby*c.stride[1] + 8*x.mbx
	for y := range 8 {
		*(*[8]uint8)(c.p8[1][o+y*c.stride[1]:]) = *(*[8]uint8)(t.c[16*y:])
		*(*[8]uint8)(c.p8[2][o+y*c.stride[1]:]) = *(*[8]uint8)(t.c[16*y+8:])
	}
}

// tryIntra codes the macroblock with intra prediction if that is likely to
// be better than what costs best, which does not count for blocks below
// 16x16 that cost more than limit.
func (x *encWorker) tryIntra(best, limit int32) {
	mode, cost := x.intra16()
	far := limit + limit>>2
	if x.tune.thorough {
		far = 2 * limit
	}
	if best < 1<<30 && cost > far {
		return
	}
	limit = min(limit, cost+cost>>2)
	t := x.next
	coded := false
	if cost <= limit {
		t.choice = choice{kind: mbI16, mode16: mode, modeC: x.intraC()}
		x.codeChroma(t, &x.predC2)
		x.codeLuma(t, &x.predY)
		coded = true
		x.finish(t)
	}
	chroma := t
	for _, eight := range [2]bool{true, false} {
		u := x.next
		if eight && !x.s.pps.transform8x8 {
			continue
		}
		var c int32
		var ok bool
		u.choice = choice{}
		if eight {
			c, ok = x.codeIntra8(u, limit)
		} else {
			c, ok = x.codeIntra4(u, limit)
		}
		if !ok {
			continue
		}
		limit = min(limit, c+c>>3)
		if coded && u != chroma {
			u.modeC = chroma.modeC
			x.copyChroma(u, chroma)
		} else {
			u.modeC = x.intraC()
			x.codeChroma(u, &x.predC2)
			chroma, coded = u, true
		}
		x.finish(u)
	}
}

// margin is the cost up to which smaller partitions are worth a closer look.
func (x *encWorker) margin(whole int32) int32 {
	if x.tune.thorough {
		return whole + whole>>3
	}
	return whole + whole>>5
}

// searchP finds motion for a macroblock of a P slice.
func (x *encWorker) searchP(out *finds, skip mv) {
	all := part{0, 0, 2, 2}
	var c choice
	c.kind, c.shape = mbInter, shape16x16
	c.lists = [4]uint8{1, 1, 1, 1}
	near := [6]mv{x.hint[0], skip, x.mvs[0][at(-1, 0)], x.mvs[0][at(0, -1)], x.mvs[0][at(4, -1)], {}}
	best, ref, vec := int32(1<<30), 0, mv{}
	x.whole = 0
	count := x.s.refs[0]
	for r := range count {
		pred := x.predict(0, 0, 0, 4, int8(r))
		if r > 0 {
			near[0] = vec
		}
		v, cost := x.search(x.refs[0][r], all, pred, near[:])
		cost += x.price(bitsRef(r, count))
		if cost < best {
			best, ref, vec = cost, r, v
		}
	}
	set := func(b int, r int, v mv) { c.refs[0][b], c.mvs[0][b] = int8(r), v }
	for b := range 4 {
		set(b, ref, vec)
	}
	out.add(&c, best+x.price(1))
	if !x.tune.small {
		return
	}
	c.shape = shape8x8
	total := x.price(6)
	for b := range 4 {
		p := part{b & 1, b >> 1, 1, 1}
		x.whole = 0
		pred := x.predict(0, 2*p.x, 2*p.y, 2, int8(ref))
		v, cost := x.search(x.refs[0][ref], p, pred, []mv{vec, c.mvs[0][max(b-1, 0)]})
		set(b, ref, v)
		total += cost + x.price(bitsRef(ref, count))
		x.fillRef(0, 2*p.x, 2*p.y, 2, 2, int8(ref))
		x.fillMV(0, 2*p.x, 2*p.y, 2, 2, v)
	}
	if c.flat() || total > x.margin(best) {
		return
	}
	four := c.mvs[0]
	out.add(&c, total)
	for _, shape := range [2]int{shape16x8, shape8x16} {
		c.shape, x.shape = shape, shape
		total := x.price(3)
		for i := range 2 {
			p, b, other := part{0, i, 2, 1}, 2*i, 2*i+1
			if shape == shape8x16 {
				p, b, other = part{i, 0, 1, 2}, i, i+2
			}
			x.whole = 0
			pred := x.predictPart(0, i, int8(ref))
			v, cost := x.search(x.refs[0][ref], p, pred, []mv{four[b], four[other], vec})
			set(b, ref, v)
			set(other, ref, v)
			total += cost + x.price(bitsRef(ref, count))
			x.fillRef(0, 2*p.x, 2*p.y, 2*p.w, 2*p.h, int8(ref))
			x.fillMV(0, 2*p.x, 2*p.y, 2*p.w, 2*p.h, v)
		}
		if !c.flat() {
			out.add(&c, total)
		}
	}
}

// searchB finds motion for a macroblock of a B slice. The prediction of skip
// is in predY.
func (x *encWorker) searchB(out *finds, skip *choice) {
	all := part{0, 0, 2, 2}
	var direct [4]int32
	for y := range 2 {
		direct[2*y], direct[2*y+1] = x.k.satd((*rows)(x.srcY[128*y:]), x.predY[128*y:], 16)
	}
	c := *skip
	c.kind = mbInter | mbDirect
	out.add(&c, direct[0]+direct[1]+direct[2]+direct[3]+x.price(1))

	var refs [2]int8
	var vecs, preds [2]mv
	var costs [2]int32
	for l := range 2 {
		near := [6]mv{x.hint[l], skip.mvs[l][0], x.mvs[l][at(-1, 0)], x.mvs[l][at(0, -1)], x.mvs[l][at(4, -1)], {}}
		costs[l] = 1 << 30
		x.whole = 0
		count := x.s.refs[l]
		for r := range count {
			pred := x.predict(l, 0, 0, 4, int8(r))
			if r > 0 {
				near[0] = vecs[l]
			}
			v, cost := x.search(x.refs[l][r], all, pred, near[:])
			if cost += x.price(bitsRef(r, count)); cost < costs[l] {
				costs[l], refs[l], vecs[l], preds[l] = cost, int8(r), v, pred
			}
		}
	}
	c = choice{kind: mbInter, shape: shape16x16}
	for l := range 2 {
		c.lists = [4]uint8{uint8(1 + l), uint8(1 + l), uint8(1 + l), uint8(1 + l)}
		for b := range 4 {
			c.refs[l][b], c.mvs[l][b] = refs[l], vecs[l]
		}
		out.add(&c, costs[l]+x.price(3))
	}
	bits := x.price(5+bitsRef(int(refs[0]), x.s.refs[0])+bitsRef(int(refs[1]), x.s.refs[1])) + x.costMV(vecs[0], preds[0]) + x.costMV(vecs[1], preds[1])
	c.lists = [4]uint8{3, 3, 3, 3}
	both := x.satdBoth(all, refs, vecs) + bits
	out.add(&c, both)
	if !x.tune.small {
		return
	}
	one := min(costs[0]+x.price(3), costs[1]+x.price(3), both, out.list[0].cost)

	// The 8x8 blocks.
	c = choice{kind: mbInter, shape: shape8x8}
	total := x.price(6)
	var eight [4][3]int32 // cost of each list
	for b := range 4 {
		p := part{b & 1, b >> 1, 1, 1}
		x.whole = 0
		var v [2]mv
		sum := x.price(5)
		for l := range 2 {
			pred := x.predict(l, 2*p.x, 2*p.y, 2, refs[l])
			var cost int32
			v[l], cost = x.search(x.refs[l][refs[l]], p, pred, []mv{vecs[l]})
			eight[b][l] = cost + x.price(3)
			sum += x.costMV(v[l], pred)
			x.fillRef(l, 2*p.x, 2*p.y, 2, 2, refs[l])
			x.fillMV(l, 2*p.x, 2*p.y, 2, 2, v[l])
			c.refs[l][b], c.mvs[l][b] = refs[l], v[l]
		}
		eight[b][2] = x.satdBoth(p, refs, v) + sum
		pick, cost := uint8(0), direct[b]+x.price(1)
		for i, k := range eight[b] {
			if k < cost {
				pick, cost = uint8(i+1), k
			}
		}
		total += cost
		if pick == 0 {
			c.direct |= 1 << b
			c.lists[b] = skip.lists[b]
			for l := range 2 {
				c.refs[l][b], c.mvs[l][b] = skip.refs[l][b], skip.mvs[l][b]
			}
		} else {
			c.lists[b] = pick
		}
	}
	if total > x.margin(one) {
		return
	}
	if c.direct != 15 {
		out.add(&c, total)
	}
	four := c.mvs
	for _, shape := range [2]int{shape16x8, shape8x16} {
		d := choice{kind: mbInter, shape: shape}
		total := x.price(5)
		for i := range 2 {
			p, b, other := part{0, i, 2, 1}, 2*i, 2*i+1
			if shape == shape8x16 {
				p, b, other = part{i, 0, 1, 2}, i, i+2
			}
			x.whole = 0
			x.shape = shape
			var v [2]mv
			var cost [3]int32
			sum := int32(0)
			for l := range 2 {
				pred := x.predictPart(l, i, refs[l])
				v[l], cost[l] = x.search(x.refs[l][refs[l]], p, pred, []mv{four[l][b], four[l][other], vecs[l]})
				sum += x.costMV(v[l], pred)
			}
			cost[2] = x.satdBoth(p, refs, v) + sum + x.price(1)
			pick := 0
			for k := range cost {
				if cost[k] < cost[pick] {
					pick = k
				}
			}
			total += cost[pick]
			for l := range 2 {
				r := int8(-1)
				if (pick+1)>>l&1 != 0 {
					r = refs[l]
				}
				x.fillRef(l, 2*p.x, 2*p.y, 2*p.w, 2*p.h, r)
				x.fillMV(l, 2*p.x, 2*p.y, 2*p.w, 2*p.h, v[l])
				for _, k := range [2]int{b, other} {
					d.lists[k] = uint8(pick + 1)
					d.refs[l][k], d.mvs[l][k] = refs[l], v[l]
				}
			}
		}
		if !d.flat() {
			out.add(&d, total)
		}
	}
}

// satdBoth compares a partition with the mean of two references.
func (x *encWorker) satdBoth(p part, refs [2]int8, v [2]mv) int32 {
	a, as := x.at(x.refs[0][refs[0]], p, v[0])
	if as == 16 { // the buffer is needed again
		x.twoY[0] = [256]uint8(a)
		a = x.twoY[0][:]
	}
	b, bs := x.at(x.refs[1][refs[1]], p, v[1])
	for y := p.y; y < p.y+p.h; y++ {
		x.k.average((*rows)(x.twoY[1][128*y:]), a[8*y*as:], as, b[8*y*bs:], bs)
	}
	return x.satd(p, x.twoY[1][:], 16)
}
