package h264

import (
	"cmp"
	"slices"
)

// ref is an entry of a reference list.
type ref struct {
	pic  *picture
	part uint8 // a field, or the whole frame
	long bool
}

func (r *ref) id() int32 { return r.pic.id<<2 | int32(r.part) }

// orderCount computes the picture order count of a slice (clause 8.2.1).
func (d *Decoder) orderCount(s *slice) (poc [2]int32) {
	c := &d.order
	sp := s.sps
	if s.idr {
		*c = orderState{}
	}
	if sp.pocType == 0 {
		prevMSB, prevLSB := c.msb, c.lsb
		half := int32(1) << (sp.pocBits - 1)
		msb := prevMSB
		if s.poc < prevLSB && prevLSB-s.poc >= half {
			msb += 2 * half
		} else if s.poc > prevLSB && s.poc-prevLSB > half {
			msb -= 2 * half
		}
		poc[0] = msb + s.poc
		poc[1] = poc[0]
		if !s.field {
			poc[1] += s.deltaPOC[0]
		}
		if s.refIDC != 0 {
			c.msb, c.lsb = msb, s.poc
		}
		return poc
	}
	if c.frameNum > s.frameNum {
		c.offset += 1 << sp.frameNumBits
	}
	c.frameNum = s.frameNum
	n := c.offset + int32(s.frameNum)
	if sp.pocType == 2 {
		v := 2 * n
		if s.refIDC == 0 && v > 0 {
			v--
		}
		return [2]int32{v, v}
	}
	if len(sp.offsets) == 0 {
		n = 0
	}
	if s.refIDC == 0 && n > 0 {
		n--
	}
	var v int32
	if n > 0 {
		cycle := (n - 1) / int32(len(sp.offsets))
		for i, o := range sp.offsets {
			v += cycle * o
			if int32(i) <= (n-1)%int32(len(sp.offsets)) {
				v += o
			}
		}
	}
	if s.refIDC == 0 {
		v += sp.offsetNonRef
	}
	poc[0] = v + s.deltaPOC[0]
	poc[1] = poc[0] + sp.offsetField
	if s.field {
		poc[1] = v + sp.offsetField + s.deltaPOC[0]
	} else {
		poc[1] += s.deltaPOC[1]
	}
	return poc
}

type orderState struct {
	msb, lsb int32
	frameNum int
	offset   int32
}

// numbers sets FrameNumWrap of the short-term references.
func (d *Decoder) numbers(s *slice) {
	for _, p := range d.refs {
		if p.short != 0 {
			p.frameNumWrap = p.frameNum
			if p.frameNum > s.frameNum {
				p.frameNumWrap -= 1 << s.sps.frameNumBits
			}
		}
	}
}

// buildLists makes the reference lists of a slice (clause 8.2.4).
func (d *Decoder) buildLists(s *slice, cur *picture) {
	d.numbers(s)
	part := uint8(whole)
	if s.field {
		part = top
		if s.bottom {
			part = bottom
		}
	}
	for l := range s.kindLists() {
		list := d.initialList(s, cur, l, part)
		if l == 1 && len(list) > 1 {
			if slices.Equal(list, d.initialList(s, cur, 0, part)) {
				list[0], list[1] = list[1], list[0]
			}
		}
		out := s.lists[l][:s.refs[l]]
		copy(out, list)
		d.modify(s, out, s.reorder[l], part)
		// Whatever is lost is replaced by the nearest picture there is.
		for i := range out {
			if out[i].pic == nil || out[i].pic.missing {
				out[i] = ref{pic: d.substitute(cur, s), part: part}
			}
		}
	}
}

func (d *Decoder) substitute(cur *picture, s *slice) *picture {
	var best *picture
	for _, p := range d.refs {
		if p != cur && !p.missing && p.sps == cur.sps && (best == nil || abs(p.order()-cur.poc[0]) < abs(best.order()-cur.poc[0])) {
			best = p
		}
	}
	if best != nil {
		return best
	}
	if d.blank == nil || d.blank.sps != s.sps {
		if d.blank != nil {
			d.blank.release()
		}
		p := d.newPicture(s.sps, true)
		for i := range 3 {
			fill(p.p8[i], 128)
			fill(p.p16[i], 1<<(s.sps.depth[min(i, 1)]-1))
		}
		for l := range 2 {
			fill(p.refIdx[l], -1)
			fill(p.refIDs[l], -1)
			clear(p.mvs[l])
		}
		clear(p.kept)
		p.finish()
		d.blank = p
	}
	return d.blank
}

func fill[T any](p []T, v T) {
	for i := range p {
		p[i] = v
	}
}

func abs[T int | int32](v T) T { return max(v, -v) }

func (d *Decoder) initialList(s *slice, cur *picture, l int, part uint8) []ref {
	var short, long []*picture
	for _, p := range d.refs {
		if s.field {
			if p.short != 0 {
				short = append(short, p)
			}
			if p.long != 0 {
				long = append(long, p)
			}
		} else if p != cur {
			if p.short == whole {
				short = append(short, p)
			}
			if p.long == whole {
				long = append(long, p)
			}
		}
	}
	slices.SortStableFunc(long, func(a, b *picture) int { return cmp.Compare(a.longIdx, b.longIdx) })
	if s.kind != sliceB {
		slices.SortStableFunc(short, func(a, b *picture) int { return cmp.Compare(b.frameNumWrap, a.frameNumWrap) })
	} else {
		at := cur.partOrder(part)
		before := func(p *picture) bool {
			if s.field {
				return p.order() <= at
			}
			return p.order() < at
		}
		slices.SortStableFunc(short, func(a, b *picture) int {
			pa, pb := before(a), before(b)
			if pa != pb {
				if pa == (l == 0) {
					return -1
				}
				return 1
			}
			if pa {
				return cmp.Compare(b.order(), a.order())
			}
			return cmp.Compare(a.order(), b.order())
		})
	}
	var out []ref
	if !s.field {
		for _, p := range short {
			out = append(out, ref{p, whole, false})
		}
		for _, p := range long {
			out = append(out, ref{p, whole, true})
		}
		return out
	}
	// Take fields of alternating parity as long as there are any.
	for _, isLong := range []bool{false, true} {
		list := short
		if isLong {
			list = long
		}
		has := func(p *picture, part uint8) bool {
			if isLong {
				return p.long&part != 0
			}
			return p.short&part != 0
		}
		want := part
		var at [3]int
		for {
			i := at[want]
			for i < len(list) && !has(list[i], want) {
				i++
			}
			if i == len(list) {
				other := whole - want
				for i = at[other]; i < len(list); i++ {
					if has(list[i], other) {
						out = append(out, ref{list[i], other, isLong})
					}
				}
				break
			}
			out = append(out, ref{list[i], want, isLong})
			at[want] = i + 1
			want = whole - want
		}
	}
	return out
}

// byNumber finds a reference by picture number.
func (d *Decoder) byNumber(num int, long bool, part uint8) (ref, bool) {
	p := part
	if part != whole {
		if num&1 == 0 {
			p = whole - part
		}
		num >>= 1
	}
	for _, r := range d.refs {
		if long && r.long&p == p && r.longIdx == num || !long && r.short&p == p && r.frameNumWrap == num {
			return ref{r, p, long}, true
		}
	}
	return ref{}, false
}

// modify applies the reference list modification of the slice header.
func (d *Decoder) modify(s *slice, list []ref, ops []reorderOp, part uint8) {
	cur, most := s.frameNum, 1<<s.sps.frameNumBits
	if s.field {
		cur, most = 2*cur+1, 2*most
	}
	pred := cur
	for i, op := range ops {
		if i >= len(list) {
			break
		}
		var r ref
		switch op.op {
		case 0, 1:
			delta := (op.val + 1) % most
			if op.op == 0 {
				delta = -delta
			}
			pred = (pred + delta + most) % most
			num := pred
			if num > cur {
				num -= most
			}
			r, _ = d.byNumber(num, false, part)
		case 2:
			r, _ = d.byNumber(op.val, true, part)
		}
		if r.pic == nil {
			d.lossy = true
			continue
		}
		// Insert it and drop its other occurrence.
		j := i
		for j < len(list)-1 && !(list[j].pic == r.pic && list[j].part == r.part && list[j].long == r.long) {
			j++
		}
		copy(list[i+1:j+1], list[i:j])
		list[i] = r
	}
}

func (d *Decoder) drop(p *picture) {
	if i := slices.Index(d.refs, p); i >= 0 && !p.reference() {
		d.refs = slices.Delete(d.refs, i, i+1)
		p.release()
	}
}

func (d *Decoder) dropAll() {
	for _, p := range d.refs {
		p.short, p.long = 0, 0
		p.release()
	}
	d.refs = d.refs[:0]
}

// slide makes room for a reference frame by dropping the oldest one.
func (d *Decoder) slide(s *slice, cur *picture) {
	d.numbers(s)
	for {
		var old *picture
		n := 0
		for _, p := range d.refs {
			if p == cur {
				continue
			}
			n++
			if p.short != 0 && (old == nil || p.frameNumWrap < old.frameNumWrap) {
				old = p
			}
		}
		if n < s.sps.refs || n == 0 {
			return
		}
		if old == nil { // only long-term references: a broken stream
			old = d.refs[0]
			if old == cur {
				old = d.refs[1]
			}
			old.long = 0
		}
		old.short = 0
		if old.long != 0 {
			return
		}
		d.drop(old)
	}
}

// mark updates the references after the first slice of a picture (clause
// 8.2.5). All of it follows from slice headers, so that it can go on while the
// pictures are being decoded.
func (d *Decoder) mark(s *slice, cur *picture, second bool) {
	part := uint8(whole)
	if s.field {
		part = top
		if s.bottom {
			part = bottom
		}
	}
	if s.refIDC == 0 {
		return
	}
	if !slices.Contains(d.refs, cur) {
		cur.retain()
		d.refs = append(d.refs, cur)
	}
	toLong := false
	switch {
	case s.idr:
		for _, p := range d.refs {
			if p != cur {
				p.short, p.long = 0, 0
				p.release()
			}
		}
		d.refs = append(d.refs[:0], cur)
		if s.longTerm {
			cur.long |= part
			cur.longIdx = 0
			toLong = true
		}
	case s.adaptive:
		d.numbers(s)
		for _, op := range s.marking {
			toLong = d.apply(op, s, cur, part) || toLong
		}
	default:
		if !(second && cur.short != 0) {
			d.slide(s, cur)
		}
	}
	if !toLong {
		cur.short |= part
	}
	// Do not let broken streams collect references without end.
	for len(d.refs) > max(s.sps.refs, 1) {
		d.lossy = true
		for i, p := range d.refs {
			if p != cur {
				p.short, p.long = 0, 0
				d.drop(d.refs[i])
				break
			}
		}
	}
}

// apply runs one memory management operation. It reports if that made the
// current picture a long-term reference.
func (d *Decoder) apply(op markOp, s *slice, cur *picture, part uint8) bool {
	num := s.frameNum
	if s.field {
		num = 2*num + 1
	}
	freeIndex := func(idx int, keep *picture) {
		for _, p := range d.refs {
			if p.long != 0 && p.longIdx == idx && p != keep {
				p.long = 0
				d.drop(p)
				return
			}
		}
	}
	switch op.op {
	case 1:
		if r, ok := d.byNumber(num-op.a-1, false, part); ok {
			r.pic.short &^= r.part
			if r.pic != cur {
				d.drop(r.pic)
			}
		} else {
			d.lossy = true
		}
	case 2:
		if r, ok := d.byNumber(op.a, true, part); ok {
			r.pic.long &^= r.part
			if r.pic != cur {
				d.drop(r.pic)
			}
		}
	case 3:
		if r, ok := d.byNumber(num-op.a-1, false, part); ok {
			keep := r.pic
			if keep.long == 0 || keep.longIdx != op.b {
				keep = nil
			}
			freeIndex(op.b, keep)
			r.pic.short &^= r.part
			r.pic.long |= r.part
			r.pic.longIdx = op.b
		}
	case 4:
		for _, p := range slices.Clone(d.refs) {
			if p.long != 0 && p.longIdx >= op.a {
				p.long = 0
				if p != cur {
					d.drop(p)
				}
			}
		}
	case 5:
		for _, p := range d.refs {
			if p != cur {
				p.short, p.long = 0, 0
				p.release()
			}
		}
		d.refs = append(d.refs[:0], cur)
		cur.short, cur.long = 0, 0
		d.reset = true
	case 6:
		keep := cur
		if cur.long == 0 || cur.longIdx != op.a {
			keep = nil
		}
		freeIndex(op.a, keep)
		cur.long |= part
		cur.longIdx = op.a
		return true
	}
	return false
}

// lost adds stand-ins for reference frames whose numbers were skipped.
func (d *Decoder) lost(s *slice) {
	most := 1 << s.sps.frameNumBits
	next := (d.prevFrameNum + 1) % most
	if s.idr || s.frameNum == d.prevFrameNum || s.frameNum == next {
		return
	}
	if !s.sps.gaps {
		d.lossy = true
	}
	n := (s.frameNum - next + most) % most
	if n > s.sps.refs {
		next = (s.frameNum - s.sps.refs + most) % most
	}
	for ; next != s.frameNum; next = (next + 1) % most {
		g := &slice{sps: s.sps, pps: s.pps, frameNum: next, refIDC: 1}
		p := d.newPicture(s.sps, false)
		p.frameNum, p.missing, p.coded = next, true, whole
		if s.sps.pocType != 0 {
			p.poc = d.orderCount(g)
		}
		p.finish()
		close(p.done)
		d.mark(g, p, false)
		p.release()
	}
	d.prevFrameNum = (s.frameNum - 1 + most) % most
}
