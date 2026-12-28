package h265

import (
	"sync"
	"sync/atomic"

	"github.com/notnil/vid/internal/par"
)

// crew has the workers of an encoder.
type crew struct {
	tune  *tuning
	limit int           // rows of a picture at once
	slots chan struct{} // for goroutines that are not waiting; nil if there is only one
	mu    sync.Mutex
	idle  []*encWorker
	teams []*team
}

func newCrew(t *tuning, workers int) *crew {
	c := &crew{tune: t, limit: workers}
	if workers > 1 {
		c.slots = make(chan struct{}, workers)
	}
	return c
}

func (c *crew) hire() *encWorker {
	c.mu.Lock()
	defer c.mu.Unlock()
	if n := len(c.idle); n > 0 {
		x := c.idle[n-1]
		c.idle = c.idle[:n-1]
		return x
	}
	return newEncWorker(c)
}

func (c *crew) dismiss(x *encWorker) {
	c.mu.Lock()
	c.idle = append(c.idle, x)
	c.mu.Unlock()
}

func (c *crew) acquire() {
	if c.slots != nil {
		c.slots <- struct{}{}
	}
}

func (c *crew) release() {
	if c.slots != nil {
		<-c.slots
	}
}

// await waits until a gate has let n pass. Meanwhile another goroutine may
// work, or those that wait could keep the one they wait for from its work.
func (x *encWorker) await(g *par.Gate, n int) {
	if g.Passed(n) {
		return
	}
	x.crew.release()
	g.Wait(n)
	x.crew.acquire()
}

// record is what the search decided about a row of coding tree blocks.
type record struct {
	bins   []uint32
	marks  []int // where the bins of each coding tree block begin
	placed []placed
}

// teamRow is a row of coding tree blocks. Its gate counts the blocks that are
// done.
type teamRow struct {
	par.Gate
	ctx   contexts // after two blocks
	usual [4]float32
	record
	ready bool // for the filters
}

// team encodes a picture. Several workers search the rows, each a little
// behind the row above. The filters and the arithmetic coder follow in order,
// by whichever worker has made it possible for them to go on.
type team struct {
	job   *job
	first *encWorker // for the maps and what follows the search
	ctx   contexts   // at the start
	rows  []teamRow
	next  atomic.Int32 // the row to search next

	mu        sync.Mutex
	finishing bool
	finished  int
	spare     []record
}

// encode encodes a picture. It has to hold a slot.
func (c *crew) encode(j *job) {
	c.mu.Lock()
	var t *team
	if n := len(c.teams); n > 0 {
		t, c.teams = c.teams[n-1], c.teams[:n-1]
	} else {
		t = &team{first: newEncWorker(c)}
	}
	c.mu.Unlock()
	s := j.h.sps
	t.job, t.finished = j, 0
	t.next.Store(0)
	if len(t.rows) != s.ctbH {
		t.rows = make([]teamRow, s.ctbH)
	}
	for i := range t.rows {
		t.rows[i].Open()
	}
	first := t.first
	first.begin(j, first)
	t.ctx.init([3]int{sliceI: 0, sliceP: 1, sliceB: 2}[j.h.kind], j.h.qp)
	first.code.ctx = t.ctx
	first.code.out = append(first.code.out[:0], j.head...)
	first.code.start()
	first.quant = quantState{last: j.h.qp}
	var wg sync.WaitGroup
	work := func() {
		x := c.hire()
		x.begin(j, first)
		t.work(x)
		x.end(first)
		c.dismiss(x)
		c.release()
	}
	for range min(c.limit, s.ctbH, (s.ctbW+1)/2) - 1 {
		wg.Go(func() {
			c.acquire()
			work()
		})
	}
	work()
	wg.Wait()
	c.acquire()
	if inspect != nil {
		inspect(j)
	}
	n := len(j.prefix) + len(first.code.out)
	j.out = appendEscaped(append(make([]byte, 0, n+n/64+16), j.prefix...), first.code.out)
	j.Size = len(j.out)
	first.end(first)
	t.job = nil
	c.mu.Lock()
	c.teams = append(c.teams, t)
	c.mu.Unlock()
}

func (t *team) work(x *encWorker) {
	for {
		row := int(t.next.Add(1)) - 1
		if row >= len(t.rows) {
			return
		}
		x.searchRow(t, row)
		t.finish(x, row)
	}
}

// finish hands in a row and finishes all that can be.
func (t *team) finish(x *encWorker, row int) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.rows[row].record, t.rows[row].ready = x.record, true
	x.record = record{}
	if n := len(t.spare); n > 0 {
		x.record, t.spare = t.spare[n-1], t.spare[:n-1]
	}
	if t.finishing {
		return
	}
	t.finishing = true
	for t.finished < len(t.rows) && t.rows[t.finished].ready {
		r := &t.rows[t.finished]
		t.mu.Unlock()
		t.first.finishRow(t.job, t.finished, &r.record)
		t.mu.Lock()
		t.spare = append(t.spare, r.record)
		r.record, r.ready = record{}, false
		t.finished++
	}
	t.finishing = false
}
