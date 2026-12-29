package h264

// directTables has what macroblocks of B slices need to know about the order
// of pictures. The first index is 0 for pictures and frame macroblocks, and 1
// or 2 for macroblocks in the top or bottom field of a frame.
type directTables struct {
	scale  [3][32]int32 // DistScaleFactor of clause 8.4.1.2.3
	fixed  [3][32]bool  // vectors are not scaled
	weight [3][32][32]int8
	field  int // of a colocated pair of fields that frame macroblocks use
}

func clip(v, lo, hi int32) int32 { return min(max(v, lo), hi) }

// distance is the scale of vectors to pic0 where cur lies between pic0 and
// pic1.
func distance(cur, poc0, poc1 int32) (scale int32, ok bool) {
	tb, td := clip(cur-poc0, -128, 127), clip(poc1-poc0, -128, 127)
	if td == 0 {
		return 256, false
	}
	tx := (16384 + abs(td/2)) / td
	return clip((tb*tx+32)>>6, -1024, 1023), true
}

func newDirectTables(s *slice, cur *picture) *directTables {
	t := new(directTables)
	modes := 1
	if s.sps.mbaff && !s.field {
		modes = 3
	}
	part := uint8(whole)
	if s.field {
		part = top
		if s.bottom {
			part = bottom
		}
	}
	for m := range modes {
		get := func(l, i int) (int32, bool) {
			r := &s.lists[l][i]
			if m == 0 {
				return r.pic.partOrder(r.part), r.long
			}
			p := uint8(top)
			if (i^(m-1))&1 != 0 {
				p = bottom
			}
			r = &s.lists[l][i>>1]
			return r.pic.partOrder(p), r.long
		}
		n0, n1 := s.refs[0], s.refs[1]
		now := cur.partOrder(part)
		if part == whole && m == 0 {
			now = min(cur.poc[0], cur.poc[1])
		}
		if m > 0 {
			n0, n1 = min(2*n0, 32), min(2*n1, 32)
			now = cur.poc[m-1]
		}
		for i := range n0 {
			poc0, long0 := get(0, i)
			for j := range n1 {
				poc1, long1 := get(1, j)
				d, ok := distance(now, poc0, poc1)
				if j == 0 {
					t.scale[m][i], t.fixed[m][i] = d, long0 || !ok
				}
				w := int32(32)
				if ok && !long0 && !long1 && d>>2 >= -64 && d>>2 <= 128 {
					w = d >> 2
				}
				t.weight[m][i][j] = int8(w - 32)
			}
		}
	}
	if part == whole {
		now := min(cur.poc[0], cur.poc[1])
		if p := s.lists[1][0].pic; p != nil && abs(p.poc[0]-now) >= abs(p.poc[1]-now) {
			t.field = 1
		}
	}
	return t
}

// tableMode is the first index into directTables for the macroblock.
func (w *worker) tableMode() int {
	if w.mbaff && w.field {
		return 1 + w.mby&1
	}
	return 0
}

// colocated is the motion at the same place in the first reference of list 1.
type colocated struct {
	ref  int8
	id   int32
	mv   mv
	turn int // 0 if the modes agree, 1 from frame to field, 2 from field to frame
}

// findColocated returns the motion for the 4x4 block at x, y (clause
// 8.4.1.2.1).
func (w *worker) findColocated(x, y int) (c colocated) {
	r := &w.s.lists[1][0]
	p := r.pic
	pair := w.xy - w.mby&1*w.mbw
	mb := w.xy
	field := p.kept[mb]&keptField != 0
	switch {
	case field && !w.field:
		c.turn = 2
		mb = pair + w.s.dirs.field*w.mbw
		y = w.mby&1*2 + y>>1
	case !field && w.field:
		c.turn = 1
		mb = pair + y>>1*w.mbw
		y = 2 * y & 3
	case field && w.s.field && p.fields:
		if mb = pair; r.part == bottom {
			mb += w.mbw
		}
	}
	for l := range 2 {
		b8 := 4*mb + y>>1<<1 + x>>1
		if c.ref = p.refIdx[l][b8]; c.ref >= 0 {
			c.id = p.refIDs[l][b8]
			c.mv = p.mvs[l][16*mb+4*y+x]
			return c
		}
	}
	return c
}

// predictDirect derives the motion of the 8x8 blocks in mask.
func (w *worker) predictDirect(mask int) {
	s := w.s
	if p := s.lists[1][0].pic; p != w.pic { // it may be the other field
		p.wait(16*(w.mby|1) + 1)
	}
	shape := uint8(sub4x4)
	if s.sps.inference {
		shape = sub8x8
	}
	var refs [2]int8
	var mvs [2]mv
	check := false // whether standing blocks get no motion
	if s.spatial {
		for l := range 2 {
			c := &w.refs[l]
			rc := c[at(4, -1)]
			if rc == notThere {
				rc = c[at(-1, -1)]
				if w.pairs != 0 && w.mby&1 == 1 && !w.field {
					rc, _ = w.diagonal(l, 0)
				}
			}
			// The smallest that is not negative.
			refs[l] = int8(min(uint8(c[at(-1, 0)]), uint8(c[at(0, -1)]), uint8(rc)))
			if refs[l] < 0 {
				refs[l] = -1
			}
		}
		if refs[0] < 0 && refs[1] < 0 {
			refs = [2]int8{}
		} else {
			for l := range 2 {
				if refs[l] >= 0 {
					mvs[l] = w.predict(l, 0, 0, 4, refs[l])
				}
			}
			check = !s.lists[1][0].long && (refs[0] == 0 && mvs[0] != mv{} || refs[1] == 0 && mvs[1] != mv{})
		}
	}
	mode := w.tableMode()
	for i := range 4 {
		if mask>>i&1 == 0 {
			continue
		}
		w.sub[i] = shape
		w.subDir[i] = true
		x, y := i&1*2, i&2
		n, size := 4, 1
		if s.sps.inference {
			n, size = 1, 2
		}
		if s.spatial && !check {
			n, size = 1, 2
		}
		w.subPred[i] = 3
		for k := range n {
			bx, by := x+k&1, y+k>>1
			cx, cy := bx, by
			if s.sps.inference { // the corner of the macroblock
				cx, cy = i&1*3, i>>1*3
			}
			if s.spatial {
				v := mvs
				if check {
					c := w.findColocated(cx, cy)
					if c.ref == 0 && c.mv.x >= -1 && c.mv.x <= 1 && c.mv.y >= -1 && c.mv.y <= 1 {
						for l := range 2 {
							if refs[l] == 0 {
								v[l] = mv{}
							}
						}
					}
				}
				for l := range 2 {
					w.fillMV(l, bx, by, size, size, v[l])
				}
				continue
			}
			c := w.findColocated(cx, cy)
			r := 0
			v := c.mv
			if c.ref >= 0 {
				id := c.id
				switch c.turn {
				case 1:
					id = id&^3 | int32(1+w.mby&1)
					v.y /= 2
				case 2:
					id |= whole
					v.y *= 2
				}
				r = w.findRef(id)
			}
			v0, v1 := v, mv{}
			if !s.dirs.fixed[mode][r] {
				d := s.dirs.scale[mode][r]
				v0 = mv{int16((d*int32(v.x) + 128) >> 8), int16((d*int32(v.y) + 128) >> 8)}
				v1 = mv{v0.x - v.x, v0.y - v.y}
			}
			if k == 0 {
				w.fillRef(0, x, y, 2, 2, int8(r))
				w.fillRef(1, x, y, 2, 2, 0)
			}
			w.fillMV(0, bx, by, size, size, v0)
			w.fillMV(1, bx, by, size, size, v1)
		}
		if s.spatial {
			for l := range 2 {
				w.fillRef(l, x, y, 2, 2, refs[l])
				if refs[l] < 0 {
					w.subPred[i] &^= 1 << l
				}
			}
		}
	}
}

// findRef returns the index in list 0 of a picture or field.
func (w *worker) findRef(id int32) int {
	s := w.s
	if w.mbaff && w.field {
		for i := range s.refs[0] {
			if s.lists[0][i].pic.id == id>>2 {
				if w.parity(0) != uint8(id&3) {
					return 2*i + 1
				}
				return 2 * i
			}
		}
		return 0
	}
	for i := range s.refs[0] {
		if s.lists[0][i].id() == id {
			return i
		}
	}
	return 0
}
