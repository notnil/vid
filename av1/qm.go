package av1

import "sync"

// qmTables returns the quantizer matrices of every transform size for each
// level and plane type, laid out column by column like the coefficients.
var qmTables = sync.OnceValue(func() *[15][2][nRectTxSizes][]uint8 {
	sub := func(src []uint8, h, hs, vs int) []uint8 {
		var d []uint8
		for y := (vs - 1) / 2; y < h; y += vs {
			for x := (hs - 1) / 2; x < 32; x += hs {
				d = append(d, src[y*32+x])
			}
		}
		return d
	}
	turn := func(src []uint8, w int) []uint8 {
		h := len(src) / w
		d := make([]uint8, len(src))
		for i, v := range src {
			d[i%w*h+i/w] = v
		}
		return d
	}
	t := new([15][2][nRectTxSizes][]uint8)
	for i := range t {
		for j := range t[i] {
			// The square matrix is symmetric and stored as a triangle.
			sq := make([]uint8, 32*32)
			n := 0
			for y := range 32 {
				for x := range y + 1 {
					sq[y*32+x] = qmTbl32x32T[i][j][n]
					sq[x*32+y] = qmTbl32x32T[i][j][n]
					n++
				}
			}
			r := qmTbl32x16[i][j][:]
			q := &t[i][j]
			q[tx4x4] = sub(sq, 32, 8, 8)
			q[tx8x8] = sub(sq, 32, 4, 4)
			q[tx16x16] = sub(sq, 32, 2, 2)
			q[tx32x32] = sq
			q[tx64x64], q[rtx64x32], q[rtx32x64] = sq, sq, sq
			q[rtx4x8] = sub(r, 16, 4, 4)
			q[rtx4x16] = sub(r, 16, 2, 4)
			q[rtx8x16] = sub(r, 16, 2, 2)
			q[rtx8x32] = sub(r, 16, 1, 2)
			q[rtx16x32], q[rtx16x64] = r, r
			q[rtx8x4] = turn(q[rtx4x8], 8)
			q[rtx16x4] = turn(q[rtx4x16], 16)
			q[rtx16x8] = turn(q[rtx8x16], 16)
			q[rtx32x8] = turn(q[rtx8x32], 32)
			q[rtx32x16] = turn(r, 32)
			q[rtx64x16] = q[rtx32x16]
		}
	}
	return t
})
