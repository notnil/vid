package h265

import (
	"sync"
	"sync/atomic"
)

// gate lets goroutines wait for the progress of another one.
type gate struct {
	progress atomic.Int32
	waiters  atomic.Int32
	mu       sync.Mutex
	cond     sync.Cond
}

// open prepares a gate for use.
func (g *gate) open() {
	g.cond.L = &g.mu
	g.progress.Store(0)
}

func (g *gate) passed(n int) bool { return g.progress.Load() >= int32(n) }

// wait returns once the progress is at least n.
func (g *gate) wait(n int) {
	if g.passed(n) {
		return
	}
	g.waiters.Add(1)
	g.mu.Lock()
	for !g.passed(n) {
		g.cond.Wait()
	}
	g.mu.Unlock()
	g.waiters.Add(-1)
}

func (g *gate) advance(n int) {
	g.progress.Store(int32(n))
	if g.waiters.Load() > 0 {
		g.mu.Lock()
		g.mu.Unlock() //lint:ignore SA2001 waiters are between their check and Wait
		g.cond.Broadcast()
	}
}
