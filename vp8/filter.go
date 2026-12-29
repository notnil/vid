package vp8

func absDiff(a, b uint8) int32 {
	d := int32(a) - int32(b)
	return max(d, -d)
}

func clampS8(v int32) int32 { return min(max(v, -128), 127) }
func clampS5(v int32) int32 { return min(max(v, -16), 15) }

// simpleEdge filters 16 pixels along an edge at p[o]. across steps over the
// edge and along follows it.
func simpleEdge(p []uint8, o, across, along int, limit uint8) {
	for range 16 {
		p1, p0, q0, q1 := p[o-2*across], p[o-across], p[o], p[o+across]
		if 4*absDiff(p0, q0)+absDiff(p1, q1) <= 2*int32(limit)+1 {
			a := 3*(int32(q0)-int32(p0)) + clampS8(int32(p1)-int32(q1))
			p[o] = clip8(int32(q0) - clampS5((a+4)>>3))
			p[o-across] = clip8(int32(p0) + clampS5((a+3)>>3))
		}
		o += along
	}
}

// edgeScalar filters 8 pixels along an edge that lies between p[3*across] and
// p[4*across].
func edgeScalar(p []uint8, across, along int, f filterParam, strong bool) {
	limit := int32(f.limit)
	if strong {
		limit += 4
	}
	limit = 2*limit + 1
	il, hev := int32(f.ilimit), int32(f.hev)
	for i := range 8 {
		o := i * along
		p3, p2, p1, p0 := p[o], p[o+across], p[o+2*across], p[o+3*across]
		q0, q1, q2, q3 := p[o+4*across], p[o+5*across], p[o+6*across], p[o+7*across]
		if 4*absDiff(p0, q0)+absDiff(p1, q1) > limit ||
			absDiff(p3, p2) > il || absDiff(p2, p1) > il || absDiff(p1, p0) > il ||
			absDiff(q3, q2) > il || absDiff(q2, q1) > il || absDiff(q1, q0) > il {
			continue
		}
		d := 3 * (int32(q0) - int32(p0))
		if absDiff(p1, p0) > hev || absDiff(q1, q0) > hev {
			a := d + clampS8(int32(p1)-int32(q1))
			p[o+4*across] = clip8(int32(q0) - clampS5((a+4)>>3))
			p[o+3*across] = clip8(int32(p0) + clampS5((a+3)>>3))
			continue
		}
		if strong {
			a := clampS8(d + clampS8(int32(p1)-int32(q1)))
			a1, a2, a3 := (27*a+63)>>7, (18*a+63)>>7, (9*a+63)>>7
			p[o+across] = clip8(int32(p2) + a3)
			p[o+2*across] = clip8(int32(p1) + a2)
			p[o+3*across] = clip8(int32(p0) + a1)
			p[o+4*across] = clip8(int32(q0) - a1)
			p[o+5*across] = clip8(int32(q1) - a2)
			p[o+6*across] = clip8(int32(q2) - a3)
			continue
		}
		a1, a2 := clampS5((d+4)>>3), clampS5((d+3)>>3)
		a3 := (a1 + 1) >> 1
		p[o+2*across] = clip8(int32(p1) + a3)
		p[o+3*across] = clip8(int32(p0) + a2)
		p[o+4*across] = clip8(int32(q0) - a1)
		p[o+5*across] = clip8(int32(q1) - a3)
	}
}

func filterVScalar(a, b []uint8, stride int, f filterParam, strong bool) {
	edgeScalar(a, 1, stride, f, strong)
	edgeScalar(b, 1, stride, f, strong)
}

func filterHScalar(a, b []uint8, stride int, f filterParam, strong bool) {
	edgeScalar(a, stride, 1, f, strong)
	edgeScalar(b, stride, 1, f, strong)
}

func innerVScalar(p []uint8, o, stride int, f filterParam) {
	for i := 4; i < 16; i += 4 {
		edgeScalar(p[o+i-4:], 1, stride, f, false)
		edgeScalar(p[o+i-4+8*stride:], 1, stride, f, false)
	}
}
