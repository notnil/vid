package av1

import (
	"math"
)

// filterSpace is the memory of the filters that run after prediction.
type filterSpace[T sample] struct {
	narrow [3][]T      // the picture before super-resolution
	src    [3]plane[T] // lines as they are before CDEF
	top    [3]int      // the first of these
	apart  bool        // the picture does not have them yet
	block  cdefBlock
	params cdefParams
	edges  [3][]T // lines around the stripes that are restored
	lr     *lrScratch
	stripe []T // with a border of three samples
	line   []int32

	done    int // luma lines that are final
	stripes int // that are restored
}

func (r *builder[T]) startFilters() {
	d := r.d
	f := &r.filter
	f.done, f.stripes = 0, 0
	r.out = planesOf[T](d.p)
	r.pl = r.out
	if d.p.damaged.Load() {
		d.lf, d.cdefIdx, d.restore = [2][]uint8{}, nil, false
	}
	if d.h.w != d.h.upW {
		size := d.sbStep * 4
		aw, ah := (d.h.w+size-1)&^(size-1), (d.h.h+size-1)&^(size-1)
		for p := range d.planes() {
			sx, sy := subOf(p, d.sx), subOf(p, d.sy)
			st := aw>>sx + slack
			f.narrow[p] = resize(f.narrow[p], st*(ah>>sy)+margin)
			r.pl[p] = plane[T]{f.narrow[p], st, (d.h.w + sx) >> sx, r.out[p].h}
		}
	}
	if d.cdefIdx != nil {
		for p := range d.planes() {
			src := &f.src[p]
			src.stride = r.pl[p].stride
			src.pix = resize(src.pix, (d.sbStep*4+12)>>subOf(p, d.sy)*src.stride+margin)
		}
	}
	if d.restore {
		n := (d.h.h + 8 + 63) >> 6
		for p := range d.planes() {
			if d.h.lrType[p] != restoreNone {
				f.edges[p] = resize(f.edges[p], (4*n+4)*r.out[p].w)
			}
		}
	}
}

// filterRow applies the filters once all blocks above the line y1 exist, in
// units of four samples. As the blocks that follow change some lines above
// them, it leaves the last eight alone until then.
func (r *builder[T]) filterRow(y1 int) {
	d := r.d
	f := &r.filter
	y0 := (y1 - 1) &^ (d.sbStep - 1)
	if d.lf[0] != nil {
		for _, vertical := range [2]bool{true, false} {
			for p := range d.planes() {
				sy := subOf(p, d.sy)
				r.deblock(p, y0>>sy, y1>>sy, vertical)
			}
		}
	}
	last := y1 == d.bh
	from, end := f.done, y1*4-8
	if last {
		end = y1 * 4
	}
	if d.restore {
		for i := (from + 8) >> 6; i*64+56 <= end; i++ {
			if i*64+56 < d.h.h {
				r.saveEdges(i)
			}
		}
	}
	if d.cdefIdx != nil {
		r.cdef(from>>3, end>>3)
	}
	if d.h.w != d.h.upW {
		for p := range d.planes() {
			sy := subOf(p, d.sy)
			out := &r.out[p]
			for y := from >> sy; y < min(end>>sy, out.h); y++ {
				r.upscale(out.pix[y*out.stride:][:out.w], r.pl[p].pix[y*r.pl[p].stride:], p)
			}
		}
	}
	if d.restore {
		for ; f.stripes*64+56 <= end || last && f.stripes*64-8 < d.h.h; f.stripes++ {
			r.restoreStripe(f.stripes)
		}
	}
	f.done = end
	if last {
		end = math.MaxInt32
	}
	d.p.Advance(end)
}
