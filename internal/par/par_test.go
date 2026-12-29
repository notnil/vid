package par

import (
	"errors"
	"sync/atomic"
	"testing"
)

func TestOrdered(t *testing.T) {
	stop := errors.New("stop")
	for _, limit := range []int{1, 2, 7} {
		for _, n := range []int{0, 1, 5, 200} {
			for _, failAt := range []int{-1, 0, 3, n - 1} {
				results := make([]int, n)
				var ahead, seen atomic.Int64
				next := 0
				err := Ordered(n, limit, func(i int) {
					if d := int64(i) - seen.Load(); d > ahead.Load() {
						ahead.Store(d)
					}
					results[i] = i + 1
				}, func(i int) error {
					if i != next || results[i] != i+1 {
						t.Fatalf("limit %d: item %d with %d, want item %d", limit, i, results[i], next)
					}
					next++
					seen.Store(int64(next))
					if i == failAt {
						return stop
					}
					return nil
				})
				fails := failAt >= 0 && failAt < n
				if fails != (err == stop) || !fails && (err != nil || next != n) || fails && next != failAt+1 {
					t.Fatalf("limit %d, %d items, stop at %d: %v after %d", limit, n, failAt, err, next)
				}
				if d := ahead.Load(); d > int64(3*limit) {
					t.Fatalf("limit %d: work ran %d items ahead", limit, d)
				}
			}
		}
	}
}

func TestRowsAndEach(t *testing.T) {
	for _, limit := range []int{0, 1, 3} {
		for _, n := range []int{0, 1, 17, 1000} {
			hits := make([]atomic.Int32, n)
			Rows(n, 8, limit, func(lo, hi int) {
				for i := lo; i < hi; i++ {
					hits[i].Add(1)
				}
			})
			Each(n, limit, func(i int) { hits[i].Add(1) })
			for i := range hits {
				if hits[i].Load() != 2 {
					t.Fatalf("limit %d, %d items: item %d ran %d times", limit, n, i, hits[i].Load())
				}
			}
		}
	}
}
