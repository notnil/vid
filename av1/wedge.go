package av1

import "sync"

// The masks for blocks that are cut in two by a line, and for blends with
// intra prediction. Positions are in eighths of the block.
type wedge struct{ dir, x, y uint8 }

const (
	wedgeHorizontal = iota
	wedgeVertical
	wedge27
	wedge63
	wedge117
	wedge153
)

// wedges has the lines for tall, wide and square blocks. All have the first
// four and the last eight in common.
var wedges = [3][16]wedge{
	{4: {wedgeHorizontal, 4, 2}, {wedgeHorizontal, 4, 4}, {wedgeHorizontal, 4, 6}, {wedgeVertical, 4, 4}},
	{4: {wedgeVertical, 2, 4}, {wedgeVertical, 4, 4}, {wedgeVertical, 6, 4}, {wedgeHorizontal, 4, 4}},
	{4: {wedgeHorizontal, 4, 2}, {wedgeHorizontal, 4, 6}, {wedgeVertical, 2, 4}, {wedgeVertical, 6, 4}},
}

func init() {
	for i := range wedges {
		copy(wedges[i][:], []wedge{{wedge27, 4, 4}, {wedge63, 4, 4}, {wedge117, 4, 4}, {wedge153, 4, 4}})
		copy(wedges[i][8:], []wedge{
			{wedge27, 4, 2}, {wedge27, 4, 6}, {wedge153, 4, 2}, {wedge153, 4, 6},
			{wedge63, 2, 4}, {wedge63, 6, 4}, {wedge117, 2, 4}, {wedge117, 6, 4},
		})
	}
}

// wedgeMasks has the masks by chroma layout (none, 4:2:2, 4:2:0), block size,
// sign and line.
type wedgeMasks [3][nBsSizes][2][16][]uint8

var allWedges = sync.OnceValue(func() *wedgeMasks {
	var lines [6][64][64]uint8
	profile := [3][8]uint8{{1, 2, 6, 18, 37, 53, 60, 63}, {1, 4, 11, 27, 46, 58, 62, 63}, {0, 2, 7, 21, 43, 57, 62, 64}}
	edge := func(row *[64]uint8, p *[8]uint8, center int) {
		for x := range row {
			switch i := x - center + 4; {
			case i >= 8:
				row[x] = 64
			case i >= 0:
				row[x] = p[i]
			}
		}
	}
	for y := range 64 {
		edge(&lines[wedgeVertical][y], &profile[2], 32)
		edge(&lines[wedge63][y], &profile[1-y&1], 48-(y+1)>>1)
	}
	for y := range 64 {
		for x := range 64 {
			lines[wedge27][x][y] = lines[wedge63][y][x]
			lines[wedgeHorizontal][x][y] = lines[wedgeVertical][y][x]
			lines[wedge117][y][63-x] = lines[wedge63][y][x]
		}
	}
	for y := range 64 {
		for x := range 64 {
			lines[wedge153][y][63-x] = lines[wedge27][y][x]
		}
	}
	m := new(wedgeMasks)
	for bs := range nBsSizes {
		if wedgeSizes>>bs&1 == 0 {
			continue
		}
		w, h := int(blockDimensions[bs][0])*4, int(blockDimensions[bs][1])*4
		shape, signs := 2, 0x7bfb
		if w < h {
			shape, signs = 0, 0x7beb
		} else if w > h {
			shape, signs = 1, 0x7beb
		}
		switch bs {
		case bs32x8:
			signs = 0x6beb
		case bs8x32:
			signs = 0x7aeb
		}
		for i, c := range wedges[shape] {
			full := make([]uint8, w*h)
			x0, y0 := 32-w*int(c.x)>>3, 32-h*int(c.y)>>3
			for y := range h {
				for x := range w {
					v := lines[c.dir][y0+y][x0+x]
					if signs>>i&1 != 0 {
						v = 64 - v
					}
					full[y*w+x] = v
				}
			}
			for sign := range 2 {
				m[0][bs][sign][i] = full
				for sy := range 2 {
					half := append([]uint8(nil), full...)
					shrinkMask(half, w, h, 1, sy, sign)
					m[1+sy][bs][sign][i] = half[:w*h>>(1+sy)]
				}
			}
		}
	}
	return m
})

func wedgeMask(b *block, sx, sy int) []uint8 {
	return allWedges()[sx+sy][b.bs][b.maskSign&1][b.wedge&15]
}

// blendMask returns how much intra prediction counts in each sample.
func blendMask(b *block, sx, sy int) []uint8 {
	if b.blend == blendWedge {
		return allWedges()[sx+sy][b.bs][0][b.wedge&15]
	}
	dim := &blockDimensions[b.bs]
	return allBlends()[blendKind(b.blendMode)][int(dim[2])-sx][int(dim[3])-sy]
}

func blendKind(mode uint8) int {
	switch mode {
	case dcPred:
		return 0
	case vertPred:
		return 1
	case horPred:
		return 2
	}
	return 3
}

// allBlends has masks by kind and the logarithms of width and height in units
// of four samples.
var allBlends = sync.OnceValue(func() *[4][4][4][]uint8 {
	weights := [32]uint8{
		60, 52, 45, 39, 34, 30, 26, 22, 19, 17, 15, 13, 11, 10, 8, 7,
		6, 6, 5, 4, 4, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1,
	}
	m := new([4][4][4][]uint8)
	for lw := range 4 {
		for lh := range 4 {
			w, h := 4<<lw, 4<<lh
			step := 32 / max(w, h)
			for kind := range 4 {
				t := make([]uint8, w*h)
				for y := range h {
					for x := range w {
						t[y*w+x] = [4]uint8{32, weights[y*step], weights[x*step], weights[min(x, y)*step]}[kind]
					}
				}
				m[kind][lw][lh] = t
			}
		}
	}
	return m
})
