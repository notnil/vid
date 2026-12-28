package bench

import (
	"bytes"
	"io"
	"os"
	"runtime"
	"testing"

	"github.com/gen2brain/h264/avc"
	"github.com/notnil/vid"
	"github.com/notnil/vid/h264"
	go264 "github.com/oops1/go.264"
	"github.com/thesyncim/goh264"
)

func ours(b *testing.B, data []byte) int {
	r, err := h264.NewReader(bytes.NewReader(data))
	if err != nil {
		b.Fatal(err)
	}
	d, _ := h264.NewDecoder(nil, nil)
	n := 0
	for {
		p, err := r.Next()
		var f []*vid.Frame
		if err == io.EOF {
			f, err = d.Flush()
			n += len(f)
			return n
		}
		if f, err = d.Decode(p); err != nil {
			b.Fatal(err)
		}
		for _, f := range f {
			f.Release()
		}
		n += len(f)
	}
}

func gen2brain(b *testing.B, data []byte) int {
	d := avc.Decoder{}
	n := 0
	for _, nal := range avc.SplitAnnexB(data) {
		p, err := d.DecodeNAL(nal)
		if err != nil {
			b.Fatal(err)
		}
		n += len(p)
		for _, p := range p {
			p.Release()
		}
	}
	return n + len(d.Flush())
}

func oops1(b *testing.B, data []byte) int {
	d := go264.NewDecoderWithConfig(go264.DecoderConfig{ForceSoftware: true})
	defer d.Close()
	n := 0
	r, _ := h264.NewReader(bytes.NewReader(data))
	for {
		p, err := r.Next()
		if err == io.EOF {
			break
		}
		f, err := d.Decode(p.Data)
		if err != nil {
			b.Fatal(err)
		}
		n += len(f)
	}
	f, err := d.Flush()
	if err != nil {
		b.Fatal(err)
	}
	return n + len(f)
}

func thesyncim(b *testing.B, data []byte) int {
	d := goh264.NewDecoder()
	n := 0
	r, _ := h264.NewReader(bytes.NewReader(data))
	for {
		p, err := r.Next()
		if err == io.EOF {
			break
		}
		f, err := d.DecodeAnnexBFrames(p.Data)
		if err != nil {
			b.Fatal(err)
		}
		n += len(f)
	}
	f, err := d.FlushDelayedFrames()
	if err != nil {
		b.Fatal(err)
	}
	return n + len(f)
}

func BenchmarkH264Decode(b *testing.B) {
	data, err := os.ReadFile(os.Getenv("H264_FILE"))
	if err != nil {
		b.Skip("H264_FILE is not set")
	}
	for _, l := range []struct {
		name string
		f    func(*testing.B, []byte) int
	}{{"notnil", ours}, {"gen2brain", gen2brain}, {"oops1", oops1}, {"thesyncim", thesyncim}} {
		b.Run(l.name, func(b *testing.B) {
			b.ReportAllocs()
			n := 0
			for b.Loop() {
				n += l.f(b, data)
			}
			b.ReportMetric(float64(n)/b.Elapsed().Seconds(), "frames/s")
			runtime.GC()
		})
	}
}
