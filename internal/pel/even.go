package pel

// Even reports if the errors of a prediction are spread evenly over the
// quarters of a block: none has more than most times its share. Dividing the
// transform of such a block promises little.
func (k *Kernels) Even(a []uint8, as int, b []uint8, bs int, w, h int, most float32) bool {
	w, h = w/2, h/2
	var sums [4]int32
	for i := range &sums {
		p, q := a[i>>1*h*as+i&1*w:], b[i>>1*h*bs+i&1*w:]
		if w >= 8 && h >= 8 {
			sums[i] = k.SSE(p, as, q, bs, w, h)
		} else {
			sums[i] = sseScalar(p, as, q, bs, w, h)
		}
	}
	top := max(sums[0], sums[1], sums[2], sums[3])
	return float32(4*top) < float32(most*float32(sums[0]+sums[1]+sums[2]+sums[3]))
}
