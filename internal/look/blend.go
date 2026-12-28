package look

import (
	"math"
	"sync"
	"sync/atomic"

	"github.com/notnil/vid/internal/mem"
	"github.com/notnil/vid/internal/pel"
)

// Path returns the motion of a block of frame i from frame j of a series of
// frames, each of which follows the one before. It puts the steps in between
// together.
func Path(frames []*Frame, i, j, bx, by int) MV {
	x, y := 0, 0 // so far
	w, h := frames[i].W, frames[i].H
	step := func(k int) MV {
		m := frames[k].Hints(0, 1)
		if m == nil {
			return MV{}
		}
		cx, cy := bx+(x+32)>>6, by+(y+32)>>6
		return m[min(max(cy, 0), h-1)*w+min(max(cx, 0), w-1)]
	}
	for k := i; k > j; k-- {
		v := step(k)
		x, y = x+int(v.X), y+int(v.Y)
	}
	for k := i + 1; k <= j; k++ {
		v := step(k)
		x, y = x-int(v.X), y-int(v.Y)
	}
	return MV{int16(min(max(x, -8000), 8000)), int16(min(max(y, -8000), 8000))}
}

// Predictor fills a block of w by h samples, whose rows are 16 apart, from a
// plane. The vector is in eighths of a sample. Samples outside of the plane are
// like the nearest ones inside.
type Predictor func(dst []uint8, p []uint8, stride, pw, ph int, x, y, w, h, vx, vy int)

// Blend replaces frame c by an average over the frames around it, along the
// motion, which takes noise away. It gives frames less weight where they
// differ. A higher quantizer allows more difference.
func Blend(frames []*Frame, c int, qp float64, workers int, predictor func() Predictor) {
	f := frames[c]
	w, h := 16*f.W, 16*f.H
	k := pel.New()
	noise := noiseLevel(f)
	decay := 0.7 + math.Log1p(noise)
	quant := min(math.Exp2((qp-32)/6), 2)
	scale := float32(1 / (2 * blendStrength * decay * decay * quant))
	y := mem.Bytes.Get(len(f.Y))
	u, v := mem.Bytes.Get(len(f.U)), mem.Bytes.Get(len(f.V))
	var next atomic.Int32
	work := func() {
		b := &blender{k: &k, predict: predictor(), scale: scale}
		for {
			by := int(next.Add(1)) - 1
			if by >= f.H {
				return
			}
			b.last = MV{} // rows must not depend on which came before
			for bx := range f.W {
				b.reset(f, bx, by)
				for i := range frames {
					if i != c {
						b.add(frames[i], Path(frames, c, i, bx, by), w, h)
					}
				}
				b.result(y[16*by*w+16*bx:], u[8*by*w/2+8*bx:], v[8*by*w/2+8*bx:], w)
			}
		}
	}
	var wg sync.WaitGroup
	for range min(workers, f.H) - 1 {
		wg.Go(work)
	}
	work()
	wg.Wait()
	mem.Bytes.Put(f.Y)
	mem.Bytes.Put(f.U)
	mem.Bytes.Put(f.V)
	f.Y, f.U, f.V = y, u, v
}

// blendStrength is how much frames may differ in a Blend.
const blendStrength = 25

// noiseLevel estimates the standard deviation of noise from the places
// without edges.
func noiseLevel(f *Frame) float64 {
	w, h := 16*f.W, 16*f.H
	sum, n := 0, 0
	for y := 1; y < h-1; y += 2 {
		a, b, c := f.Y[(y-1)*w:][:w], f.Y[y*w:][:w], f.Y[(y+1)*w:][:w]
		for x := 1; x < w-1; x += 2 {
			at := func(r []uint8, d int) int { return int(r[x+d]) }
			gx := at(a, -1) - at(a, 1) + at(c, -1) - at(c, 1) + 2*(at(b, -1)-at(b, 1))
			gy := at(a, -1) - at(c, -1) + at(a, 1) - at(c, 1) + 2*(at(a, 0)-at(c, 0))
			if max(gx, -gx)+max(gy, -gy) > 50 {
				continue
			}
			l := 4*at(b, 0) - 2*(at(b, -1)+at(b, 1)+at(a, 0)+at(c, 0)) + at(a, -1) + at(a, 1) + at(c, -1) + at(c, 1)
			sum += max(l, -l)
			n++
		}
	}
	if n < 16 {
		return 0
	}
	return float64(sum) / float64(6*n) * math.Sqrt(math.Pi/2)
}

// blender averages one block of 16x16 samples at a time.
type blender struct {
	k       *pel.Kernels
	predict Predictor
	scale   float32
	x, y    int
	last    MV

	src    [3][256 + 16]uint8
	pred   [256 + 16]uint8
	sums   [3][256]float32
	weight [3][256]float32
}

func (b *blender) reset(f *Frame, bx, by int) {
	b.x, b.y = 16*bx, 16*by
	w := 16 * f.W
	for j := range 16 {
		copy(b.src[0][16*j:][:16], f.Y[(b.y+j)*w+b.x:])
	}
	for j := range 8 {
		copy(b.src[1][16*j:][:8], f.U[(b.y/2+j)*w/2+b.x/2:])
		copy(b.src[2][16*j:][:8], f.V[(b.y/2+j)*w/2+b.x/2:])
	}
	for c := range b.src {
		for i, v := range b.src[c][:256] {
			b.sums[c][i], b.weight[c][i] = float32(v), 1
		}
	}
}

// add mixes in a frame. The vector is a guess.
func (b *blender) add(r *Frame, v MV, w, h int) {
	src := b.src[0][:]
	inside := func(vx, vy int) bool {
		return b.x+vx >= -8 && b.y+vy >= -8 && b.x+vx <= w-8 && b.y+vy <= h-8
	}
	cost := func(vx, vy int) int32 {
		// Whole samples do not need a filter if they are inside.
		if vx&7 == 0 && vy&7 == 0 {
			if x, y := b.x+vx>>3, b.y+vy>>3; x >= 0 && y >= 0 && x+16 <= w && y+16 <= h {
				return b.k.SATD(src, 16, r.Y[y*w+x:], w, 16, 16)
			}
		}
		b.predict(b.pred[:], r.Y, w, w, h, b.x, b.y, 16, 16, vx, vy)
		return b.k.SATD(src, 16, b.pred[:], 16, 16, 16)
	}
	bx, by := 0, 0
	best := cost(0, 0)
	for _, s := range [2]MV{v, b.last} {
		x, y := (int(s.X)+2)>>2, (int(s.Y)+2)>>2
		if (x != 0 || y != 0) && inside(x, y) {
			if k := cost(8*x, 8*y); k < best {
				bx, by, best = 8*x, 8*y, k
			}
		}
	}
	for _, s := range [4]struct{ step, n int }{{16, 6}, {8, 3}, {4, 2}, {2, 2}} {
		for range s.n {
			cx, cy := bx, by
			for _, d := range [4][2]int{{-1, 0}, {1, 0}, {0, -1}, {0, 1}} {
				x, y := cx+d[0]*s.step, cy+d[1]*s.step
				if !inside(x>>3, y>>3) {
					continue
				}
				if k := cost(x, y); k < best {
					bx, by, best = x, y, k
				}
			}
			if bx == cx && by == cy {
				break
			}
		}
	}
	b.last = MV{int16(bx / 2), int16(by / 2)}
	b.predict(b.pred[:], r.Y, w, w, h, b.x, b.y, 16, 16, bx, by)
	b.mix(0, 16)
	// Chroma has half the size, so the vector is in sixteenths there.
	b.predict(b.pred[:], r.U, w/2, w/2, h/2, b.x/2, b.y/2, 8, 8, bx>>1, by>>1)
	b.mix(1, 8)
	b.predict(b.pred[:], r.V, w/2, w/2, h/2, b.x/2, b.y/2, 8, 8, bx>>1, by>>1)
	b.mix(2, 8)
}

// weights has exp(-i/16) for the weight of a sample.
var weights = func() (t [8 * 16]float32) {
	for i := range t {
		t[i] = float32(math.Exp(-float64(i) / 16))
	}
	return t
}()

// mix adds the prediction of a component with n rows and columns. The weight
// depends on the errors nearby, and to a smaller part on those of the block.
func (b *blender) mix(c, n int) {
	var d [18 * 18]int32 // squared errors, with a frame of zeros
	src := &b.src[c]
	total := int32(0)
	for y := range n {
		p, q, r := src[16*y:][:n], b.pred[16*y:][:n], d[18*(y+1)+1:][:n]
		for x, v := range p {
			e := int32(v) - int32(q[x])
			r[x] = e * e
			total += e * e
		}
	}
	block := float32(total) / float32(n*n)
	sums, weight := &b.sums[c], &b.weight[c]
	for y := range n {
		r0, r1, r2 := d[18*y:][:18], d[18*(y+1):][:18], d[18*(y+2):][:18]
		tall := float32(3)
		if y == 0 || y == n-1 {
			tall = 2
		}
		var col [18]int32
		for x := range n + 2 {
			col[x] = r0[x] + r1[x] + r2[x]
		}
		for x := range n {
			count := 3 * tall
			if x == 0 || x == n-1 {
				count = 2 * tall
			}
			near := float32(col[x]+col[x+1]+col[x+2]) / count
			e := (5*near + block) * (1.0 / 6) * b.scale
			if e >= 7 {
				continue
			}
			w := weights[int(e*16)&127]
			i := 16*y + x
			sums[i] += w * float32(b.pred[i])
			weight[i] += w
		}
	}
}

func (b *blender) result(y, u, v []uint8, stride int) {
	for c, p := range [3][]uint8{y, u, v} {
		n, stride := 16, stride
		if c > 0 {
			n, stride = 8, stride/2
		}
		for j := range n {
			for i := range n {
				k := 16*j + i
				p[j*stride+i] = uint8(b.sums[c][k]/b.weight[c][k] + 0.5)
			}
		}
	}
}
