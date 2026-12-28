package main

import (
	"bytes"
	"io"
	"os"
	"runtime"
	"testing"

	"github.com/gen2brain/h264/avc"
	"github.com/gen2brain/h265/hevc"
	"github.com/notnil/vid"
	"github.com/notnil/vid/h264"
	"github.com/notnil/vid/h265"
	go264 "github.com/oops1/go.264"
	"github.com/thesyncim/goh264"
)

func ours(b *testing.B, data []byte) int {
	r, err := h264.NewReader(bytes.NewReader(data))
	if err != nil {
		b.Fatal(err)
	}
	d, _ := h264.NewDecoder(nil, nil)
	return decode(b, r, d)
}

func decode(b *testing.B, r vid.Demuxer, d vid.Decoder) int {
	n := 0
	for {
		p, err := r.Next()
		var f []*vid.Frame
		if err == io.EOF {
			f, _ = d.Flush()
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

func oops1Decode(b *testing.B, data []byte) int {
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

// thesyncim takes the whole stream at once, as it does not keep its state
// between packets with start codes.
func thesyncim(b *testing.B, data []byte) int {
	d := goh264.NewDecoder()
	f, err := d.DecodeAnnexBFrames(data)
	if err != nil {
		b.Fatal(err)
	}
	more, err := d.FlushDelayedFrames()
	if err != nil {
		b.Fatal(err)
	}
	return len(f) + len(more)
}

func ours265(b *testing.B, data []byte) int {
	r, err := h265.NewReader(bytes.NewReader(data))
	if err != nil {
		b.Fatal(err)
	}
	d, _ := h265.NewDecoder(nil, nil)
	return decode(b, r, d)
}

func gen2brain265(b *testing.B, data []byte) int {
	d := hevc.Decoder{}
	d.Threads(runtime.GOMAXPROCS(0))
	d.FrameThreads(runtime.GOMAXPROCS(0))
	n := 0
	for _, nal := range hevc.SplitAnnexB(data) {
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

type library struct {
	name   string
	decode func(*testing.B, []byte) int
}

func BenchmarkH264Decode(b *testing.B) {
	compare(b, "H264_FILE", library{"notnil", ours}, library{"gen2brain", gen2brain}, library{"oops1", oops1Decode}, library{"thesyncim", thesyncim})
}

func BenchmarkH265Decode(b *testing.B) {
	compare(b, "H265_FILE", library{"notnil", ours265}, library{"gen2brain", gen2brain265})
}

func compare(b *testing.B, file string, list ...library) {
	data, err := os.ReadFile(os.Getenv(file))
	if err != nil {
		b.Skip(file + " is not set")
	}
	for _, l := range list {
		b.Run(l.name, func(b *testing.B) {
			b.ReportAllocs()
			n := 0
			for b.Loop() {
				n += l.decode(b, data)
			}
			b.ReportMetric(float64(n)/b.Elapsed().Seconds(), "frames/s")
			runtime.GC()
		})
	}
}
