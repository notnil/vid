package par

import (
	"sync"
	"sync/atomic"
)

// Gate lets goroutines wait for the progress of another one.
type Gate struct {
	progress atomic.Int32
	waiters  atomic.Int32
	mu       sync.Mutex
	cond     sync.Cond
}

// Open prepares a gate for use.
func (g *Gate) Open() {
	g.cond.L = &g.mu
	g.progress.Store(0)
}

// Passed reports if the progress is at least n.
func (g *Gate) Passed(n int) bool { return g.progress.Load() >= int32(n) }

// Wait returns once the progress is at least n.
func (g *Gate) Wait(n int) {
	if g.Passed(n) {
		return
	}
	g.waiters.Add(1)
	g.mu.Lock()
	for !g.Passed(n) {
		g.cond.Wait()
	}
	g.mu.Unlock()
	g.waiters.Add(-1)
}

// Advance announces progress.
func (g *Gate) Advance(n int) {
	g.progress.Store(int32(n))
	if g.waiters.Load() > 0 {
		g.mu.Lock()
		g.mu.Unlock() //lint:ignore SA2001 waiters are between their check and Wait
		g.cond.Broadcast()
	}
}
