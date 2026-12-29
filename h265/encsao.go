package h265

import "math"

// saoStats is what the choice of offsets for one component needs.
type saoStats struct {
	edges [4][5]tally // by direction and shape: valley, concave, none, convex, peak
	bands [32]tally
}

// gain is the change of the cost when v is added to all samples of a tally.
func (t tally) gain(v int32, inv float32) float32 {
	return float32(float32(v*(t.n*v-2*t.sum)) * inv)
}

// pick returns the best offset between lo and hi with its cost.
func (t tally) pick(lo, hi int32, signed bool, inv float32) (int32, float32) {
	if t.n == 0 {
		return 0, 1
	}
	v := t.sum / t.n
	if r := t.sum - v*t.n; 2*max(r, -r) >= t.n {
		if t.sum > 0 {
			v++
		} else {
			v--
		}
	}
	v = min(max(v, lo), hi)
	best, cost := int32(0), float32(1)
	step := int32(1)
	if v > 0 {
		step = -1
	}
	for ; v != 0; v += step {
		bits := max(v, -v)
		if bits < max(-lo, hi) {
			bits++
		}
		if signed {
			bits++
		}
		if j := t.gain(v, inv) + float32(bits); j < cost {
			best, cost = v, j
		}
	}
	return best, cost
}

// gain returns the change in distortion from an offset, in bits.
func (s *saoComponent) gain(t *saoStats, inv float32) float32 {
	j := float32(0)
	switch s.kind {
	case saoBand:
		for i, v := range s.offset {
			j += t.bands[(int(s.class)+i)&31].gain(int32(v), inv)
		}
	case saoEdge:
		e := &t.edges[s.class]
		for i, v := range s.offset {
			j += e[i+i>>1].gain(int32(v), inv)
		}
	}
	return j
}

// bestEdge returns the best edge offsets in one direction for one component.
func (t *saoStats) bestEdge(class int, most int32, inv float32) (saoComponent, float32) {
	s := saoComponent{kind: saoEdge, class: uint8(class)}
	cost := float32(0)
	for i := range 4 {
		lo, hi := int32(0), most
		if i > 1 {
			lo, hi = -most, 0
		}
		v, j := t.edges[class][i+i>>1].pick(lo, hi, false, inv)
		s.offset[i] = int16(v)
		cost += j
	}
	return s, cost
}

// bestBand returns the best band offsets for one component.
func (t *saoStats) bestBand(most int32, inv float32) (saoComponent, float32) {
	var offset [32]int16
	var cost [32]float32
	for i := range offset {
		v, j := t.bands[i].pick(-most, most, true, inv)
		offset[i], cost[i] = int16(v), j
	}
	s := saoComponent{kind: saoBand}
	best := float32(math.Inf(1))
	for i := range 29 {
		if j := cost[i] + cost[i+1] + cost[i+2] + cost[i+3]; j < best {
			best = j
			s.class = uint8(i)
			s.offset = [4]int16(offset[i:])
		}
	}
	return s, best + 5
}

// chooseOffsets picks the sample adaptive offsets for a row of coding tree
// blocks that bring the picture closest to the source for their price. The row
// has been through the deblocking filter, except for the last lines, which do
// not count.
func (x *encWorker) chooseOffsets(row int) {
	flag := func(i int) (off, on float32) {
		s := x.code.ctx[i]
		k := &binCost[s&127]
		return k[s&1], k[s&1^1]
	}
	alone, merge := flag(ctxSaoMerge)
	off, on := flag(ctxSaoType)
	const most = mostOffset
	st := &x.stats
	for col := range x.sps.ctbW {
		sc := &scalesAt[x.meanQP(col, row)]
		for c := range st {
			x.measure(&st[c], c, col, row)
		}
		// Offsets of its own.
		var own saoParams
		total := off
		for class := range 4 {
			if s, j := st[0].bestEdge(class, most, sc.inv[0]); j+on+3 < total {
				own[0], total = s, j+on+3
			}
		}
		if s, j := st[0].bestBand(most, sc.inv[0]); j+on+1 < total {
			own[0], total = s, j+on+1
		}
		best := off
		for class := range 4 {
			a, j := st[1].bestEdge(class, most, sc.inv[1])
			b, l := st[2].bestEdge(class, most, sc.inv[2])
			if j += l + on + 3; j < best {
				own[1], own[2], best = a, b, j
			}
		}
		a, j := st[1].bestBand(most, sc.inv[1])
		b, l := st[2].bestBand(most, sc.inv[2])
		if j += l + on + 1; j < best {
			own[1], own[2], best = a, b, j
		}
		total += best
		rs := row*x.sps.ctbW + col
		near := [2]bool{col > 0, row > 0}
		for _, ok := range near {
			if ok {
				total += alone
			}
		}
		// Or those of a neighbor.
		bits := float32(0)
		for i, ok := range near {
			if !ok {
				continue
			}
			p := &x.sao[rs-[2]int{1, x.sps.ctbW}[i]]
			j := bits + merge
			for c := range st {
				j += p[c].gain(&st[c], sc.inv[c])
			}
			if j < total {
				total, own = j, *p
			}
			bits += alone
		}
		x.sao[rs] = own
	}
}

// meanQP returns the average quantizer of a coding tree block.
func (x *encWorker) meanQP(col, row int) int {
	n := 1 << (x.sps.ctb - 3)
	x1, y1 := min((col+1)*n, x.w8), min((row+1)*n, len(x.qps)/x.w8)
	sum, count := 0, 0
	for y := row * n; y < y1; y++ {
		for _, q := range x.qps[y*x.w8:][col*n : x1] {
			sum += int(q)
			count++
		}
	}
	return (sum + count/2) / max(count, 1)
}

// measure gathers the statistics of a coding tree block.
func (x *encWorker) measure(t *saoStats, c, col, row int) {
	*t = saoStats{}
	s := x.sps
	sx, sy := s.scales(c)
	x0, y0 := col<<s.ctb>>sx, row<<s.ctb>>sy
	w, h := s.w>>sx, s.h>>sy
	x1, y1 := min((col+1)<<s.ctb>>sx, w), min((row+1)<<s.ctb>>sy, h)
	if y1 < h {
		y1 -= 8 >> sy
	}
	src, ss := x.plane(c, x0<<sx, y0<<sy)
	stride := x.stride[c]
	p := x.p8[c]
	for j := y0; j < y1; j++ {
		a, b := src[(j-y0)*ss:][:x1-x0], p[j*stride+x0:][:x1-x0]
		for i, v := range b {
			k := &t.bands[v>>3]
			k.n++
			k.sum += int32(a[i]) - int32(v)
		}
	}
	// Samples on the border of the picture have no edge.
	ex0, ex1 := max(x0, 1), min(x1, w-1)
	ey0, ey1 := max(y0, 1), min(y1, h-1)
	for class, d := range [4]int{1, stride, stride + 1, stride - 1} {
		fx0, fx1, fy0, fy1 := ex0, ex1, ey0, ey1
		if class == 0 {
			fy0, fy1 = y0, y1
		} else if class == 1 {
			fx0, fx1 = x0, x1
		}
		if fx1 > fx0 && fy1 > fy0 {
			x.k.sort(&t.edges[class], src[(fy0-y0)*ss+fx0-x0:], ss, p, fy0*stride+fx0, stride, d, fx1-fx0, fy1-fy0)
		}
	}
}
