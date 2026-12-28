package av1

// One-dimensional transform kinds.
const (
	kindDCT = iota
	kindADST
	kindFlip
	kindIdentity
)

// txKinds splits a transform type into its vertical and horizontal parts.
var txKinds = [nTxTypes][2]uint8{
	dctDct:           {kindDCT, kindDCT},
	adstDct:          {kindADST, kindDCT},
	dctAdst:          {kindDCT, kindADST},
	adstAdst:         {kindADST, kindADST},
	flipadstDct:      {kindFlip, kindDCT},
	dctFlipadst:      {kindDCT, kindFlip},
	flipadstFlipadst: {kindFlip, kindFlip},
	adstFlipadst:     {kindADST, kindFlip},
	flipadstAdst:     {kindFlip, kindADST},
	idtx:             {kindIdentity, kindIdentity},
	vDct:             {kindDCT, kindIdentity},
	hDct:             {kindIdentity, kindDCT},
	vAdst:            {kindADST, kindIdentity},
	hAdst:            {kindIdentity, kindADST},
	vFlipadst:        {kindFlip, kindIdentity},
	hFlipadst:        {kindIdentity, kindFlip},
}

var txShift = [nRectTxSizes]uint8{
	tx8x8: 1, tx16x16: 2, tx32x32: 2, tx64x64: 2,
	rtx8x16: 1, rtx16x8: 1, rtx16x32: 1, rtx32x16: 1, rtx32x64: 1, rtx64x32: 1,
	rtx4x16: 1, rtx16x4: 1, rtx8x32: 2, rtx32x8: 2, rtx16x64: 2, rtx64x16: 2,
}

// lanes holds up to 64 values for each of eight parallel transforms.
type lanes = [64][8]int32

type txScratch struct {
	rows [4]lanes // rows[y/8][x][y%8]
	cols [8]lanes // cols[x/8][y][x%8]
}

// addTransform dequantized coefficients through the inverse transform and
// adds the result to the prediction.
func addTransform[T sample](k *kernels[T], dst []T, st int, coefs []coef, tx, typ, depth int, s *txScratch) {
	d := &txDims[tx]
	w, h := int(d.w)*4, int(d.h)*4
	maxv := int32(1)<<depth - 1
	if typ == whtWht {
		addWalsh(dst, st, coefs, maxv)
		return
	}
	lw, lh := int(d.lw)+2, int(d.lh)+2
	shift := txShift[tx]
	round := int32(1) << shift >> 1
	rect2 := lw-lh == 1 || lh-lw == 1

	if typ == dctDct && len(coefs) == 1 && coefs[0].pos() == 0 {
		v := coefs[0].value()
		if rect2 {
			v = (v*2896 + 2048) >> 12
		}
		v = (v*2896 + 2048) >> 12
		v = (v + round) >> shift
		v = (v*2896 + 2048) >> 12
		k.addFlat(dst, st, w, h, (v+8)>>4, maxv)
		return
	}

	// Place the coefficients so that rows transform side by side.
	sh := min(lh, 5)
	mask := 1<<sh - 1
	maxX, maxY := 0, 0
	for _, c := range coefs {
		pos := c.pos()
		maxX, maxY = max(maxX, pos>>sh), max(maxY, pos&mask)
	}
	nx := min(w, 32)
	kinds := &txKinds[typ]
	low := maxX < 8 && kinds[1] == kindDCT
	if low {
		nx = min(w, 8)
	}
	groups := maxY>>3 + 1
	for g := range groups {
		clear(s.rows[g][:nx])
	}
	for _, c := range coefs {
		pos, v := c.pos(), c.value()
		if rect2 {
			v = (v*2896 + 2048) >> 12
		}
		y := pos & mask
		s.rows[y>>3&3][pos>>sh&63][y&7] = v
	}
	rowMax := int32(1)<<(depth+7) - 1
	colMax := int32(1)<<max(depth+5, 15) - 1
	for g := range groups {
		k.inverse(&s.rows[g], int(kinds[1]), lw, min(8, h), low, rowMax)
	}
	colLow := maxY < 8 && kinds[0] == kindDCT
	ny := h
	if colLow {
		ny = min(h, 8)
	}
	for x := 0; x < w; x += 8 {
		c := &s.cols[x>>3]
		for g := range groups {
			k.turn8((*[8][8]int32)(s.rows[g][x:x+8]), (*[8][8]int32)(c[g*8:g*8+8]), round, shift, colMax)
		}
		if n := groups * 8; n < ny {
			clear(c[n:min(ny, 32)])
		}
		k.inverse(c, int(kinds[0]), lh, min(8, w), colLow, colMax)
	}
	k.addResidue(dst, st, w, h, &s.cols, maxv)
}

func flipLanes(v *lanes, n int) {
	for i := range n / 2 {
		v[i], v[n-1-i] = v[n-1-i], v[i]
	}
}

func inverse(v *lanes, kind, lg, n int, low bool, limit int32) {
	lo, hi := ^limit, limit
	if kind == kindIdentity {
		size := 1 << lg
		for i := range v[:size] {
			for l, x := range v[i][:n] {
				switch lg {
				case 2:
					x += (x*1697 + 2048) >> 12
				case 3:
					x *= 2
				case 4:
					x = 2*x + (x*1697+1024)>>11
				default:
					x *= 4
				}
				v[i][l] = x
			}
		}
		return
	}
	f := scalarTransform(kind, lg, low)
	for l := range n {
		f(v, l, lo, hi)
	}
	if kind == kindFlip {
		flipLanes(v, 1<<lg)
	}
}

func scalarTransform(kind, lg int, low bool) func(*lanes, int, int32, int32) {
	if kind != kindDCT {
		switch lg {
		case 2:
			return iadst4Scalar
		case 3:
			return iadst8Scalar
		}
		return iadst16Scalar
	}
	switch lg {
	case 2:
		return idct4Scalar
	case 3:
		return idct8Scalar
	case 4:
		if low {
			return idct16lowScalar
		}
		return idct16Scalar
	case 5:
		if low {
			return idct32lowScalar
		}
		return idct32Scalar
	}
	if low {
		return idct64lowScalar
	}
	return idct64Scalar
}

func iadst4Scalar(v *lanes, l int, _, _ int32) {
	l &= 7
	a, b, c, d := v[0][l], v[1][l], v[2][l], v[3][l]
	v[0][l] = (1321*a+(3803-4096)*c+(2482-4096)*d+(3344-4096)*b+2048)>>12 + c + d + b
	v[1][l] = ((2482-4096)*a-1321*c-(3803-4096)*d+(3344-4096)*b+2048)>>12 + a - d + b
	v[2][l] = (209*(a-c+d) + 128) >> 8
	v[3][l] = ((3803-4096)*a+(2482-4096)*c-1321*d-(3344-4096)*b+2048)>>12 + a + c - b
}

func turn8(in, out *[8][8]int32, round int32, shift uint8, limit int32) {
	for x := range in {
		for y, v := range in[x] {
			out[y][x] = min(max((v+round)>>(shift&31), ^limit), limit)
		}
	}
}

func addResidue[T sample](dst []T, st, w, h int, c *[8]lanes, maxv int32) {
	for y := range h {
		row := dst[y*st:][:w]
		for x, p := range row {
			row[x] = T(min(max(int32(p)+(c[x>>3&7][y&63][x&7]+8)>>4, 0), maxv))
		}
	}
}

func addFlat[T sample](dst []T, st, w, h int, v, maxv int32) {
	for y := range h {
		row := dst[y*st:][:w]
		for x, p := range row {
			row[x] = T(min(max(int32(p)+v, 0), maxv))
		}
	}
}

// addWalsh is the lossless transform.
func addWalsh[T sample](dst []T, st int, coefs []coef, maxv int32) {
	var c [16]int32 // row by row
	for _, v := range coefs {
		pos := v.pos()
		c[pos>>2&3|pos&3<<2] = v.value() >> 2
	}
	turn := func(o, s int) {
		a, b, d, e := c[o], c[o+s], c[o+2*s], c[o+3*s]
		a += b
		d -= e
		t := (a - d) >> 1
		e = t - e
		b = t - b
		c[o], c[o+s], c[o+2*s], c[o+3*s] = a-e, e, b, d+b
	}
	for i := range 4 {
		turn(i*4, 1)
	}
	for i := range 4 {
		turn(i, 4)
	}
	for y := range 4 {
		row := dst[y*st:][:4]
		for x := range row {
			row[x] = T(min(max(int32(row[x])+c[y*4+x], 0), maxv))
		}
	}
}
