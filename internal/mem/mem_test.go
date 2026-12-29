package mem

import "testing"

func TestClass(t *testing.T) {
	for n := smallest; n < 1<<20; n++ {
		c := class(n)
		if size(c) > n || size(c+1) <= n {
			t.Fatalf("class(%d) = %d, which holds %d", n, c, size(c))
		}
	}
	var p Pool[byte]
	if c := class(1<<31 - 1); c >= len(p.classes) {
		t.Fatalf("class %d is out of range", c)
	}
}

func TestPool(t *testing.T) {
	var p Pool[uint16]
	for n := range 3000 {
		s := p.Get(n)
		if len(s) != n {
			t.Fatalf("Get(%d) returned %d values", n, len(s))
		}
		for i := range s {
			s[i] = 1
		}
		p.Put(s)
		s = p.Zeroed(n / 2)
		for _, v := range s {
			if v != 0 {
				t.Fatal("Zeroed returned old data")
			}
		}
		p.Put(s)
	}
	big := p.Get(1 << 20)
	p.Put(big)
	// With the race detector, sync.Pool forgets things on purpose.
	if a := testing.AllocsPerRun(100, func() { p.Put(p.Get(1<<20 - 5)) }); a > 0.5 && !race {
		t.Errorf("%v allocations for each reuse", a)
	}
}
