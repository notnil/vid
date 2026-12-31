// Package par provides the small set of goroutine helpers shared by the codecs.
package par

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// Workers resolves a user supplied concurrency limit. Zero or negative values
// select GOMAXPROCS.
func Workers(limit int) int {
	if limit > 0 {
		return limit
	}
	return runtime.GOMAXPROCS(0)
}

// Rows splits [0, n) into contiguous spans of at least minSpan items and calls
// fn on each of them, using at most Workers(limit) goroutines. It runs inline
// when a single span is enough.
func Rows(n, minSpan, limit int, fn func(lo, hi int)) {
	if n <= 0 {
		return
	}
	if minSpan < 1 {
		minSpan = 1
	}
	w := min(Workers(limit), n/minSpan)
	if w <= 1 {
		fn(0, n)
		return
	}
	var wg sync.WaitGroup
	for i := 1; i < w; i++ {
		lo, hi := i*n/w, (i+1)*n/w
		wg.Go(func() { fn(lo, hi) })
	}
	fn(0, n/w)
	wg.Wait()
}

// Each calls fn(i) for every i in [0, n), handing indices out dynamically to
// at most Workers(limit) goroutines. Use it when items have uneven cost.
func Each(n, limit int, fn func(i int)) {
	w := min(Workers(limit), n)
	if w <= 1 {
		for i := 0; i < n; i++ {
			fn(i)
		}
		return
	}
	var next atomic.Int64
	run := func() {
		for {
			i := int(next.Add(1)) - 1
			if i >= n {
				return
			}
			fn(i)
		}
	}
	var wg sync.WaitGroup
	for i := 1; i < w; i++ {
		wg.Go(run)
	}
	run()
	wg.Wait()
}

// Ordered calls work(i) for every i in [0, n) on at most Workers(limit)
// goroutines, and emit(i) for each result in order on the calling goroutine.
// Work stays at most a few items ahead of emit, which bounds the memory that
// waiting results take. It stops at the first error of emit and returns it.
func Ordered(n, limit int, work func(i int), emit func(i int) error) error {
	w := min(Workers(limit), n)
	if w <= 1 {
		for i := range n {
			work(i)
			if err := emit(i); err != nil {
				return err
			}
		}
		return nil
	}
	ready := make([]chan struct{}, 2*w) // for item i at i modulo the length
	free := make(chan struct{}, len(ready))
	for i := range ready {
		ready[i] = make(chan struct{}, 1)
		free <- struct{}{}
	}
	var next atomic.Int64
	var wg sync.WaitGroup
	for range w {
		wg.Go(func() {
			for range free {
				i := int(next.Add(1)) - 1
				if i >= n {
					return
				}
				work(i)
				ready[i%len(ready)] <- struct{}{}
			}
		})
	}
	var err error
	for i := range n {
		<-ready[i%len(ready)]
		if err = emit(i); err != nil {
			break
		}
		free <- struct{}{}
	}
	if err != nil {
		next.Store(int64(n))
	}
	close(free)
	wg.Wait()
	return err
}

// Ahead is how many frames a decoder works on at the same time: more than there
// are processors, as some wait for what others decode.
func Ahead() int {
	n := runtime.GOMAXPROCS(0)
	return n + n/2
}
