package vp8

import (
	"bytes"
	"image"
	"math/rand/v2"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/notnil/vid"
	"github.com/notnil/vid/internal/par"
	"github.com/notnil/vid/ivf"
)

// TestMixed decodes streams with damaged packets and packets of other streams
// in them. What is left in memory from earlier frames depends on the number of
// workers, so the output must not depend on it.
func TestMixed(t *testing.T) {
	files, _ := filepath.Glob("testdata/*.ivf")
	var streams [][][]byte
	for _, name := range files {
		data, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		r, err := ivf.NewReader(bytes.NewReader(data))
		if err != nil {
			t.Fatal(err)
		}
		var packets [][]byte
		for p, err := r.Next(); err == nil && len(packets) < 12; p, err = r.Next() {
			packets = append(packets, bytes.Clone(p.Data))
		}
		streams = append(streams, packets)
	}
	decode := func(packets [][]byte, workers int) (sum []byte) {
		d := NewDecoder(&DecoderOptions{Workers: workers})
		add := func(frames []*vid.Frame) {
			for _, f := range frames {
				if len(sum) < 1<<20 {
					sum = append(raw(sum, f.Image.(*image.YCbCr)), 0)
					if f.Damaged {
						sum[len(sum)-1] = 1
					}
				}
				f.Release()
			}
		}
		for i, p := range packets {
			frames, _ := d.Decode(vid.Packet{Data: p, PTS: time.Duration(i)})
			add(frames)
		}
		frames, _ := d.Flush()
		add(frames)
		return sum
	}
	n := 1500
	if testing.Short() {
		n /= 10
	}
	var bad atomic.Int32
	par.Each(n, 4, func(round int) {
		r := rand.New(rand.NewPCG(1, uint64(round)))
		one := func() [][]byte { return streams[r.IntN(len(streams))] }
		packets := append([][]byte(nil), one()...)
		if r.IntN(3) == 0 {
			packets = append(packets, one()...)
		}
		for range 1 + r.IntN(1+r.IntN(9)) {
			i, j := r.IntN(len(packets)), r.IntN(len(packets))
			p := bytes.Clone(packets[i])
			switch r.IntN(6) {
			case 0:
				packets[i], packets[j] = packets[j], packets[i]
			case 1:
				packets[i] = packets[j]
			case 2:
				from := one()
				packets[i] = from[r.IntN(len(from))]
			case 3:
				packets[i] = p[:1+r.IntN(len(p))]
			case 4:
				for k := range min(6, len(p)) {
					p[(j*37+k)%len(p)] = byte(r.Uint32())
				}
				packets[i] = p
			default:
				k := r.IntN(len(p))
				if r.IntN(2) == 0 {
					k = r.IntN(min(len(p), 16))
				}
				p[k] ^= 1 << r.IntN(8)
				packets[i] = p
			}
		}
		if !bytes.Equal(decode(packets, 1), decode(packets, 2+r.IntN(3))) {
			t.Logf("round %d differs", round)
			bad.Add(1)
		}
	})
	if n := bad.Load(); n > 0 {
		t.Errorf("%d streams depend on the number of workers", n)
	}
}
