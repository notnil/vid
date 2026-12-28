package h264

import (
	"math"
	"sync"
	"sync/atomic"
	"time"

	"github.com/notnil/vid/internal/mem"
)

// Parts of a frame, as a bit set.
const (
	top    = 1
	bottom = 2
	whole  = 3
)

// mv is a motion vector in quarter samples.
type mv struct{ x, y int16 }

// Flags that pictures keep for each macroblock.
const (
	keptField = 1 << iota
)

// picture is a frame, or two fields, with what later pictures need of it.
//
// The goroutine that feeds the decoder owns the fields for reference marking
// and output. Another goroutine fills in the samples and motion; it announces
// finished rows through progress.
type picture struct {
	sps    *sps
	id     int32 // identifies the picture in refIDs
	fields bool  // coded as two fields
	coded  uint8 // the parts that have arrived

	p8     [3][]uint8  // samples of 8 bits
	p16    [3][]uint16 // or of more
	stride [3]int

	// Motion for direct prediction and deblocking: 16 vectors and 4 references
	// of each macroblock. The second field of a frame has the odd rows.
	mvs    [2][]mv
	refIdx [2][]int8
	refIDs [2][]int32
	kept   []uint8

	frameNum     int
	frameNumWrap int
	short, long  uint8 // the parts in use for reference
	longIdx      int
	poc          [2]int32
	missing      bool // stands in for a picture that was lost
	waiting      bool // to be output
	key          bool
	damaged      atomic.Bool
	pts, dur     time.Duration

	slices  [2][]*slice
	started bool
	done    chan struct{}

	users    atomic.Int32
	progress atomic.Int32
	waiters  atomic.Int32
	mu       sync.Mutex
	cond     sync.Cond
}

// order is the picture order count of the frame, or of the fields that exist.
func (p *picture) order() int32 {
	switch p.coded {
	case top:
		return p.poc[0]
	case bottom:
		return p.poc[1]
	}
	return min(p.poc[0], p.poc[1])
}

func (p *picture) reference() bool { return p.short|p.long != 0 }

// partOrder is the order count of a field or of the frame.
func (p *picture) partOrder(part uint8) int32 {
	switch part {
	case top:
		return p.poc[0]
	case bottom:
		return p.poc[1]
	}
	return p.order()
}

// wait returns once the rows of luma samples above row are final.
func (p *picture) wait(row int) {
	if p.progress.Load() >= int32(row) {
		return
	}
	p.waiters.Add(1)
	p.mu.Lock()
	for p.progress.Load() < int32(row) {
		p.cond.Wait()
	}
	p.mu.Unlock()
	p.waiters.Add(-1)
}

func (p *picture) advance(row int) {
	p.progress.Store(int32(row))
	if p.waiters.Load() > 0 {
		p.mu.Lock()
		p.mu.Unlock() //lint:ignore SA2001 waiters are between their check and Wait
		p.cond.Broadcast()
	}
}

func (p *picture) finish() { p.advance(math.MaxInt32) }

// Margin after the planes, so that vector code may read past the last sample.
const margin = 64

var (
	mvPool  mem.Pool[mv]
	idPool  mem.Pool[int32]
	refPool mem.Pool[int8]
)

func (d *Decoder) newPicture(s *sps, samples bool) *picture {
	p := &picture{sps: s, done: make(chan struct{})}
	d.nextID = (d.nextID + 1) & (1<<28 - 1)
	p.id = d.nextID
	p.cond.L = &p.mu
	p.users.Store(1)
	if !samples {
		return p
	}
	w, h := 16*s.mbw, 16*s.mbh
	for i := range 3 {
		if i > 0 {
			if s.chroma == 0 {
				break
			}
			w, h = chromaSize(s)
			w, h = w*s.mbw, h*s.mbh
		}
		p.stride[i] = w
		if s.depth[0] > 8 || s.depth[1] > 8 {
			p.p16[i] = mem.Uint16.Get(w*h + margin)
		} else {
			p.p8[i] = mem.Bytes.Get(w*h + margin)
		}
	}
	mbs := s.mbw * s.mbh
	for l := range 2 {
		p.mvs[l] = mvPool.Get(16 * mbs)
		p.refIdx[l] = refPool.Get(4 * mbs)
		p.refIDs[l] = idPool.Get(4 * mbs)
	}
	p.kept = mem.Bytes.Get(mbs)
	return p
}

// chromaSize is the size of a chroma block of a macroblock.
func chromaSize(s *sps) (w, h int) {
	switch s.chroma {
	case 1:
		return 8, 8
	case 2:
		return 8, 16
	case 3:
		return 16, 16
	}
	return 0, 0
}

func (p *picture) retain() { p.users.Add(1) }

func (p *picture) release() {
	if p.users.Add(-1) != 0 {
		return
	}
	for i := range 3 {
		mem.Bytes.Put(p.p8[i])
		mem.Uint16.Put(p.p16[i])
		p.p8[i], p.p16[i] = nil, nil
	}
	for l := range 2 {
		mvPool.Put(p.mvs[l])
		refPool.Put(p.refIdx[l])
		idPool.Put(p.refIDs[l])
		p.mvs[l], p.refIdx[l], p.refIDs[l] = nil, nil, nil
	}
	mem.Bytes.Put(p.kept)
	p.kept = nil
}

// sample is the type of a sample in memory.
type sample interface{ uint8 | uint16 }

func planes[T sample](p *picture) (t [3][]T) {
	switch v := any(&t).(type) {
	case *[3][]uint8:
		*v = p.p8
	case *[3][]uint16:
		*v = p.p16
	}
	return t
}
