package main

import (
	"bytes"
	"io"
	"os"
	"runtime"
	"testing"

	gen2av1 "github.com/gen2brain/gav1d/av1"
	"github.com/gen2brain/h264/avc"
	"github.com/gen2brain/h265/hevc"
	gen2vp8 "github.com/gen2brain/vpx/vp8"
	gen2vp9 "github.com/gen2brain/vpx/vp9"
	"github.com/notnil/vid"
	"github.com/notnil/vid/av1"
	"github.com/notnil/vid/h264"
	"github.com/notnil/vid/h265"
	"github.com/notnil/vid/ivf"
	"github.com/notnil/vid/vp8"
	"github.com/notnil/vid/vp9"
	go264 "github.com/oops1/go.264"
	"github.com/thesyncim/goh264"
	"github.com/thesyncim/govpx"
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

func ours8(b *testing.B, data []byte) int {
	r, err := ivf.NewReader(bytes.NewReader(data))
	if err != nil {
		b.Fatal(err)
	}
	return decode(b, r, vp8.NewDecoder(nil))
}

// packets calls fn for each packet of an IVF file.
func packets(b *testing.B, data []byte, fn func([]byte) error) {
	r, err := ivf.NewReader(bytes.NewReader(data))
	if err != nil {
		b.Fatal(err)
	}
	for {
		p, err := r.Next()
		if err == io.EOF {
			return
		}
		if err == nil {
			err = fn(p.Data)
		}
		if err != nil {
			b.Fatal(err)
		}
	}
}

func gen2brain8(b *testing.B, data []byte) int {
	v := gen2vp8.Video{}
	n := 0
	take := func(fs []*gen2vp8.Frame, err error) error {
		n += len(fs)
		for _, f := range fs {
			f.Release()
		}
		return err
	}
	packets(b, data, func(p []byte) error { return take(v.Decode(p)) })
	if err := take(v.Flush()); err != nil {
		b.Fatal(err)
	}
	return n
}

func thesyncim8(b *testing.B, data []byte) int {
	d, err := govpx.NewVP8Decoder(govpx.DecoderOptions{Threads: runtime.GOMAXPROCS(0)})
	if err != nil {
		b.Fatal(err)
	}
	defer d.Close()
	n := 0
	packets(b, data, func(p []byte) error {
		if err := d.Decode(p); err != nil {
			return err
		}
		if _, ok := d.NextFrame(); ok {
			n++
		}
		return nil
	})
	return n
}

func ours9(b *testing.B, data []byte) int {
	r, err := ivf.NewReader(bytes.NewReader(data))
	if err != nil {
		b.Fatal(err)
	}
	return decode(b, r, vp9.NewDecoder(nil))
}

func gen2brain9(b *testing.B, data []byte) int {
	d := gen2vp9.Decoder{Threads: runtime.GOMAXPROCS(0)}
	n := 0
	packets(b, data, func(p []byte) error {
		if err := d.Send(p); err != nil {
			return err
		}
		for {
			f, err := d.Receive()
			if f == nil {
				return err
			}
			f.Release()
			n++
		}
	})
	return n
}

func thesyncim9(b *testing.B, data []byte) int {
	d, err := govpx.NewVP9Decoder(govpx.VP9DecoderOptions{Threads: runtime.GOMAXPROCS(0)})
	if err != nil {
		b.Fatal(err)
	}
	defer d.Close()
	n := 0
	packets(b, data, func(p []byte) error {
		if err := d.Decode(p); err != nil {
			return err
		}
		if _, ok := d.NextFrame(); ok {
			n++
		}
		return nil
	})
	return n
}

func ours1(b *testing.B, data []byte) int {
	r, err := ivf.NewReader(bytes.NewReader(data))
	if err != nil {
		b.Fatal(err)
	}
	return decode(b, r, av1.NewDecoder(nil))
}

// gen2brain1 takes pictures a few packets late, so that the decoder can work
// on several at a time.
func gen2brain1(b *testing.B, data []byte) int {
	cpus := runtime.GOMAXPROCS(0)
	d := gen2av1.Decoder{Threads: cpus, FrameThreads: cpus}
	n, waiting := 0, 0
	take := func() error {
		p, err := d.Receive()
		if p != nil {
			p.Release()
			n++
		}
		waiting--
		return err
	}
	packets(b, data, func(p []byte) error {
		if err := d.Send(p); err != nil {
			return err
		}
		if waiting++; waiting >= cpus {
			return take()
		}
		return nil
	})
	for waiting > 0 {
		if err := take(); err != nil {
			b.Fatal(err)
		}
	}
	return n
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

func BenchmarkVP8Decode(b *testing.B) {
	compare(b, "VP8_FILE", library{"notnil", ours8}, library{"gen2brain", gen2brain8}, library{"thesyncim", thesyncim8})
}

func BenchmarkVP9Decode(b *testing.B) {
	compare(b, "VP9_FILE", library{"notnil", ours9}, library{"gen2brain", gen2brain9}, library{"thesyncim", thesyncim9})
}

func BenchmarkAV1Decode(b *testing.B) {
	compare(b, "AV1_FILE", library{"notnil", ours1}, library{"gen2brain", gen2brain1})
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
