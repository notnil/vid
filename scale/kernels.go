package scale

// down computes a row of width len(dst) from len(coef) rows of the source, with
// rowBits bits.
func down[T uint8 | uint16](dst []int16, src []T, stride int, coef []int16, depth int) {
	x := 0
	if vector && len(dst) >= 16 {
		x = downVector(dst, src, stride, coef, depth)
	}
	shift := coefBits + depth - rowBits
	for ; x < len(dst); x++ {
		sum := int32(1) << (shift - 1)
		for j, c := range coef {
			if c != 0 { // the last row may not exist
				sum += int32(c) * int32(src[j*stride+x])
			}
		}
		dst[x] = int16(min(max(sum>>shift, -32768), 32767))
	}
}

// across computes a row of the result from one of down, which must have a.taps
// more values after its end.
func across[T uint8 | uint16](dst []T, row []int16, a *axis, depth int) {
	x := 0
	if vector {
		x = acrossVector(dst, row, a, depth)
	}
	shift := coefBits + rowBits - depth
	for ; x < len(dst); x++ {
		sum := int32(1) << (shift - 1)
		p := row[a.at[x]:][:a.taps]
		for j, v := range p {
			sum += int32(v) * int32(a.coef[a.index(true, x, j)])
		}
		dst[x] = T(min(max(sum>>shift, 0), 1<<depth-1))
	}
}
