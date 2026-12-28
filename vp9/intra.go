package vp9

func average2[T sample](a, b T) T { return T((uint32(a) + uint32(b) + 1) >> 1) }

func average3[T sample](a, b, c T) T { return T((uint32(a) + 2*uint32(b) + uint32(c) + 2) >> 2) }

func fill[T sample](p []T, v T) {
	for i := range p {
		p[i] = v
	}
}

// predictIntra predicts the samples of a transform from those around it.
func (b *builder[T]) predictIntra(c, x, y int, mode uint8, tx int, hasLeft, hasRight bool) {
	j := b.j
	p := j.p
	pix, stride := b.pix[c], p.stride[c]
	n := 4 << tx
	at := y*stride + x
	base := T(128 << (j.h.depth - 8))
	hasTop := y > 0
	left, above := b.left[:n], &b.above

	if mode != vPred && mode != d45Pred && mode != d63Pred {
		if hasLeft {
			// Below the picture the last sample is repeated.
			m := min(n, j.rows*8>>p.shiftY(c)-y)
			o := at - 1
			for i := range left[:m] {
				left[i] = pix[o]
				o += stride
			}
			fill(left[m:], left[m-1])
		} else {
			fill(left, base+1)
		}
	}
	if mode != hPred && mode != d207Pred {
		most := n
		if mode == d45Pred || mode == d63Pred {
			most = 2 * n
		}
		if !hasTop {
			fill(above[:1+most], base-1)
		} else {
			line := b.lines[c]
			if o := x; y&(64>>p.shiftY(c)-1) != 0 {
				line = pix[at-stride-o:][:stride]
			}
			m := n
			if n == 4 && hasRight {
				m = most
			}
			m = min(m, j.cols*8>>p.shiftX(c)-x)
			copy(above[1:1+m], line[x:])
			fill(above[1+m:1+most], above[m])
			above[0] = base + 1
			if hasLeft {
				above[0] = line[x-1]
			}
		}
	}

	dst := pix[at:]
	top := above[1:]
	switch mode {
	case dcPred:
		s, count := uint32(0), 0
		if hasTop {
			for _, v := range top[:n] {
				s += uint32(v)
			}
			count += n
		}
		if hasLeft {
			for _, v := range left {
				s += uint32(v)
			}
			count += n
		}
		v := base
		if count > 0 {
			v = T((s + uint32(count)/2) / uint32(count))
		}
		for i := range n {
			fill(dst[i*stride:][:n], v)
		}
	case vPred:
		for i := range n {
			copy(dst[i*stride:][:n], top)
		}
	case hPred:
		for i, v := range left {
			fill(dst[i*stride:][:n], v)
		}
	case tmPred:
		limit := int32(1)<<j.h.depth - 1
		for i, l := range left {
			d := int32(l) - int32(above[0])
			row := dst[i*stride:][:n]
			for x := range row {
				row[x] = T(min(max(int32(top[x])+d, 0), limit))
			}
		}
	case d45Pred:
		// One line of 2n samples, of which each row begins one later.
		var line [64]T
		for i := range 2*n - 2 {
			line[i] = average3(top[i], top[i+1], top[i+2])
		}
		line[2*n-2] = top[2*n-1]
		for i := range n {
			copy(dst[i*stride:][:n], line[i:])
		}
	case d63Pred:
		b.predict63(dst, stride, n)
	case d207Pred:
		// Averages of two and of three take turns.
		var line [96]T
		for i := range n - 1 {
			line[2*i] = average2(left[i], left[i+1])
			line[2*i+1] = average3(left[i], left[i+1], left[min(i+2, n-1)])
		}
		fill(line[2*n-2:3*n], left[n-1])
		for i := range n {
			copy(dst[i*stride:][:n], line[2*i:])
		}
	default:
		// The samples from the bottom left to the top right in one line, with
		// the corner at n.
		var ring [65]T
		for i, v := range left {
			ring[n-1-i] = v
		}
		copy(ring[n:], above[:n+1])
		switch mode {
		case d135Pred:
			var line [64]T
			for i := range 2*n - 1 {
				line[i] = average3(ring[i], ring[i+1], ring[i+2])
			}
			for i := range n {
				copy(dst[i*stride:][:n], line[n-1-i:])
			}
		case d117Pred:
			// Rows in turn have averages of two and of three, and continue on
			// the left with every other average of three.
			var even, odd [48]T
			h := n / 2
			for i := range n {
				even[h+i] = average2(ring[n+i], ring[n+i+1])
				odd[h+i] = average3(ring[n+i-1], ring[n+i], ring[n+i+1])
			}
			for i := range h - 1 {
				even[h-1-i] = average3(ring[n-2-2*i], ring[n-1-2*i], ring[n-2*i])
				odd[h-1-i] = average3(ring[n-3-2*i], ring[n-2-2*i], ring[n-1-2*i])
			}
			for i := range h {
				copy(dst[2*i*stride:][:n], even[h-i:])
				copy(dst[(2*i+1)*stride:][:n], odd[h-i:])
			}
		default: // d153Pred
			var line [96]T
			for i := range n {
				line[2*i] = average2(ring[i], ring[i+1])
				line[2*i+1] = average3(ring[i], ring[i+1], ring[i+2])
			}
			for i := range n - 2 {
				line[2*n+i] = average3(ring[n+i], ring[n+i+1], ring[n+i+2])
			}
			for i := range n {
				copy(dst[i*stride:][:n], line[2*(n-1-i):])
			}
		}
	}
}

func (b *builder[T]) predict63(dst []T, stride, n int) {
	top := b.above[1:]
	var even, odd [48]T
	for i := range n + n/2 {
		even[i] = average2(top[i], top[i+1])
		odd[i] = average3(top[i], top[i+1], top[i+2])
	}
	for i := range n / 2 {
		copy(dst[2*i*stride:][:n], even[i:])
		copy(dst[(2*i+1)*stride:][:n], odd[i:])
	}
}
