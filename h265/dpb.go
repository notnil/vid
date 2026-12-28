package h265

// startPicture works out the place of a new picture in the output order and
// which earlier ones it uses. It returns nil if the picture is to be skipped.
func (d *Decoder) startPicture(s *slice) *picture {
	q := s.sps
	random := intraPicture(s.nal)
	fresh := random && (s.nal != nalCRA || !d.started)
	if random {
		d.fresh = fresh
	} else if d.fresh && (s.nal == nalRASL || s.nal == nalRASLN) {
		return nil // it needs pictures from before the point where decoding began
	}
	lsb := int32(s.lsb)
	if !d.started {
		d.started = true
		if !random {
			// Make do with what comes if a stream has no place to start.
			d.lossy = true
			d.lastPOC = lsb
		}
	}
	size := int32(1) << q.pocBits
	high := int32(0)
	if !fresh {
		last := d.lastPOC & (size - 1)
		high = d.lastPOC - last
		if lsb < last && last-lsb >= size/2 {
			high += size
		} else if lsb > last && lsb-last > size/2 {
			high -= size
		}
	}
	s.poc = high + lsb
	if d.temporal == 0 && !(s.nal <= 14 && s.nal&1 == 0) && !(s.nal >= nalRADL && s.nal <= nalRASL) {
		d.lastPOC = s.poc
	}

	if fresh || len(d.refs) > 0 && d.refs[0].sps != q {
		d.dropRefs()
	}
	d.current(s.header)
	if fresh && (s.drop || s.nal == nalCRA) {
		// The standard gives up the pictures that wait in this case.
		for _, p := range d.waiting {
			p.waiting = false
			p.release()
		}
		d.waiting = d.waiting[:0]
	} else if fresh {
		d.flushOutput()
	}
	d.bump(q, true)

	p := newPicture(q)
	p.poc = s.poc
	p.pts, p.dur = d.pts, d.dur
	p.key = random
	if d.lossy {
		p.damaged.Store(true)
		d.lossy = false
	}
	return p
}

// current collects the reference pictures for a slice in d.near, and stops
// the use of the ones that it does not keep.
func (d *Decoder) current(h *header) {
	for i := range d.near {
		d.near[i] = d.near[i][:0]
	}
	for _, p := range d.refs {
		p.wanted = false
	}
	// Long term pictures go first, since others are looked for among those
	// for the short term.
	mask := int32(1)<<h.pocBits - 1
	for _, l := range h.long {
		poc := int32(l.poc)
		if l.full {
			poc += h.poc
		}
		var found *picture
		for _, p := range d.refs {
			if p.poc == poc || !l.full && p.poc&mask == poc {
				found = p
				break
			}
		}
		if found != nil {
			found.wanted, found.toLong = true, true
		}
		if l.used {
			d.near[2] = append(d.near[2], d.orNearest(found, poc))
		}
	}
	for i := range h.set.count {
		poc := h.poc + h.set.delta[i]
		var found *picture
		for _, p := range d.refs {
			if p.short && !p.toLong && p.poc == poc {
				found = p
				break
			}
		}
		if found != nil {
			found.wanted = true
		}
		if h.set.used[i] {
			k := 0
			if i >= h.set.before {
				k = 1
			}
			d.near[k] = append(d.near[k], d.orNearest(found, poc))
		}
	}
	n := 0
	for _, p := range d.refs {
		if !p.wanted {
			p.short, p.long = false, false
			p.release()
			continue
		}
		if p.toLong {
			p.short, p.long = false, true
		}
		d.refs[n] = p
		n++
	}
	clear(d.refs[n:])
	d.refs = d.refs[:n]
}

// candidate is a picture for a reference list.
type candidate struct {
	pic  *picture
	poc  int32
	lost bool // pic is something else
}

// orNearest replaces a picture that is missing.
func (d *Decoder) orNearest(p *picture, poc int32) candidate {
	if p != nil {
		return candidate{p, poc, false}
	}
	for _, q := range d.refs {
		if p == nil || distance(int(q.poc), int(poc)) < distance(int(p.poc), int(poc)) {
			p = q
		}
	}
	if p != nil {
		p.wanted = true // or it would be gone before its use
	}
	return candidate{p, poc, true}
}

// buildLists makes the reference picture lists of a slice.
func (d *Decoder) buildLists(h *header, cur *picture) error {
	n := len(d.near[0]) + len(d.near[1]) + len(d.near[2])
	if n == 0 {
		return broken("inter prediction without reference pictures")
	}
	if n != h.used() {
		return broken("slices with different reference pictures")
	}
	for l := range 2 {
		h.ids[l][31] = -1
		var all [48]candidate
		var long [48]bool
		var id [48]int8
		k := 0
		for _, g := range [3]int{l, 1 - l, 2} {
			base := 0
			for i := range g {
				base += len(d.near[i])
			}
			for i, c := range d.near[g] {
				if k < len(all) {
					all[k], long[k], id[k] = c, g == 2, int8(base+i)
					k++
				}
			}
		}
		for i := range h.refs[l] {
			j := i % k
			if h.changed[l] {
				if j = int(h.entry[l][i]); j >= k {
					return broken("reference picture list")
				}
			}
			c := all[j]
			d.lossy = d.lossy || c.lost
			if c.pic == nil {
				if d.blank == nil || d.blank.sps != h.sps {
					if d.blank != nil {
						d.blank.release()
					}
					d.blank = newPicture(h.sps)
					d.blank.blank()
				}
				c.pic = d.blank
			}
			h.lists[l][i], h.pocs[l][i], h.longTerm[l][i], h.ids[l][i] = c.pic, c.poc, long[j], id[j]
			h.backward = h.backward || c.poc > h.poc
			cur.use(c.pic)
		}
	}
	return nil
}

// use keeps a reference picture until this one is decoded.
func (p *picture) use(ref *picture) {
	for _, r := range p.refs {
		if r == ref {
			return
		}
	}
	ref.retain()
	p.refs = append(p.refs, ref)
}

func (d *Decoder) dropRefs() {
	for i, p := range d.refs {
		p.short, p.long = false, false
		p.release()
		d.refs[i] = nil
	}
	d.refs = d.refs[:0]
}

// bump outputs pictures until the rest are as few as the stream promises
// (clause C.5.2). Before a picture is decoded there must be room for it.
func (d *Decoder) bump(s *sps, before bool) {
	for len(d.waiting) > 0 {
		full := len(d.waiting) > s.reorder
		n := len(d.refs)
		for _, p := range d.waiting {
			full = full || s.latency > 0 && p.latency >= s.latency
			if !p.reference() {
				n++
			}
		}
		if !full && !(before && n >= s.buffering) {
			return
		}
		d.output()
	}
}

// output queues the waiting picture that comes first.
func (d *Decoder) output() {
	best := 0
	for i, p := range d.waiting {
		if p.poc < d.waiting[best].poc {
			best = i
		}
	}
	p := d.waiting[best]
	p.waiting = false
	d.waiting = append(d.waiting[:best], d.waiting[best+1:]...)
	d.queue = append(d.queue, p)
}

func (d *Decoder) flushOutput() {
	for len(d.waiting) > 0 {
		d.output()
	}
}
