package h265

import (
	"bytes"
	"io"
	"os"
	"testing"

	"github.com/notnil/vid"
)

// BenchmarkDecode decodes the stream named by H265_FILE.
func BenchmarkDecode(b *testing.B) {
	data, err := os.ReadFile(os.Getenv("H265_FILE"))
	if err != nil {
		b.Skip("H265_FILE is not set")
	}
	r, err := NewReader(bytes.NewReader(data))
	if err != nil {
		b.Fatal(err)
	}
	var packets []vid.Packet
	for {
		p, err := r.Next()
		if err == io.EOF {
			break
		}
		p.Data = bytes.Clone(p.Data)
		packets = append(packets, p)
	}
	for _, workers := range []int{1, 4} {
		b.Run([]string{1: "Workers1", 4: "Workers4"}[workers], func(b *testing.B) {
			b.ReportAllocs()
			n := 0
			for b.Loop() {
				d, _ := NewDecoder(nil, &DecoderOptions{Workers: workers})
				for _, p := range packets {
					frames, err := d.Decode(p)
					if err != nil {
						b.Fatal(err)
					}
					for _, f := range frames {
						f.Release()
					}
					n += len(frames)
				}
				frames, _ := d.Flush()
				n += len(frames)
			}
			b.ReportMetric(float64(n)/b.Elapsed().Seconds(), "frames/s")
		})
	}
}
