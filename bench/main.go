// Command bench encodes a Y4M file for comparisons.
package main

import (
	"bufio"
	"bytes"
	"errors"
	"flag"
	"fmt"
	"image"
	"io"
	"log"
	"os"
	"runtime"
	"runtime/pprof"
	"strconv"
	"strings"
	"time"

	gav1d "github.com/gen2brain/gav1d/av1"
	"github.com/gen2brain/h265/hevc"
	gen2vp8 "github.com/gen2brain/vpx/vp8"
	"github.com/notnil/vid"
	"github.com/notnil/vid/av1"
	"github.com/notnil/vid/h264"
	"github.com/notnil/vid/h265"
	"github.com/notnil/vid/ivf"
	"github.com/notnil/vid/vp8"
	"github.com/notnil/vid/vp9"
	"github.com/notnil/vid/y4m"
	go264 "github.com/oops1/go.264"
	"github.com/thesyncim/govpx"
)

func main() {
	q := flag.Int("q", 0, "quality")
	effort := flag.Int("e", 0, "effort")
	workers := flag.Int("w", 0, "workers")
	rate := flag.Int("b", 0, "bits per second")
	limit := flag.Int("n", 1<<30, "frames")
	low := flag.Bool("low", false, "low latency")
	codec := flag.String("codec", "h264", "h264, h265, vp8, vp9 or av1")
	lib := flag.String("lib", "vid", "vid, or oops1, oops1-best, gen2brain, or govpx-N (two passes, cpu-used=N)")
	key := flag.Int("key", 0, "distance of key frames")
	prof := flag.String("prof", "", "CPU profile")
	flag.Parse()
	in, err := os.Open(flag.Arg(0))
	if err != nil {
		log.Fatal(err)
	}
	r, err := y4m.NewReader(bufio.NewReaderSize(in, 1<<20))
	if err != nil {
		log.Fatal(err)
	}
	var frames []*vid.Frame
	for len(frames) < *limit {
		f, err := r.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			log.Fatal(err)
		}
		frames = append(frames, f)
	}
	h := r.Header
	own := *q // the quality of others has other limits
	if *lib != "vid" {
		own = 0
	}
	var e vid.Encoder
	switch *codec {
	case "h264":
		e, err = h264.NewEncoder(h264.EncoderOptions{Width: h.Width, Height: h.Height, RateNum: h.RateNum, RateDen: h.RateDen,
			Quality: own, Effort: *effort, Workers: *workers, Bitrate: *rate, LowLatency: *low, KeyInterval: *key, StartCodes: true})
	case "h265":
		e, err = h265.NewEncoder(h265.EncoderOptions{Width: h.Width, Height: h.Height, RateNum: h.RateNum, RateDen: h.RateDen,
			Quality: own, Effort: *effort, Workers: *workers, Bitrate: *rate, LowLatency: *low, KeyInterval: *key, StartCodes: true})
	case "vp8":
		e, err = vp8.NewEncoder(vp8.EncoderOptions{Width: h.Width, Height: h.Height, RateNum: h.RateNum, RateDen: h.RateDen,
			Quality: own, Effort: *effort, Workers: *workers, Bitrate: *rate, LowLatency: *low, KeyInterval: *key})
	case "vp9":
		e, err = vp9.NewEncoder(vp9.EncoderOptions{Width: h.Width, Height: h.Height, RateNum: h.RateNum, RateDen: h.RateDen,
			Quality: own, Effort: *effort, Workers: *workers, Bitrate: *rate, LowLatency: *low, KeyInterval: *key})
	case "av1":
		e, err = av1.NewEncoder(av1.EncoderOptions{Width: h.Width, Height: h.Height, RateNum: h.RateNum, RateDen: h.RateDen,
			Quality: own, Effort: *effort, Workers: *workers, Bitrate: *rate, LowLatency: *low, KeyInterval: *key})
	default:
		log.Fatal("unknown codec")
	}
	if err != nil {
		log.Fatal(err)
	}
	if *prof != "" {
		f, _ := os.Create(*prof)
		pprof.StartCPUProfile(f)
	}
	var file bytes.Buffer
	var mux vid.Muxer
	if s := e.Stream(); s.Codec != vid.H264 && s.Codec != vid.H265 {
		if mux, err = ivf.NewWriter(&file, s, h.RateNum, h.RateDen); err != nil {
			log.Fatal(err)
		}
	}
	var before runtime.MemStats
	runtime.ReadMemStats(&before)
	var out []byte
	begin := time.Now()
	add := func(p []vid.Packet, err error) {
		if err != nil {
			log.Fatal(err)
		}
		for _, p := range p {
			if mux != nil {
				if err := mux.Write(p); err != nil {
					log.Fatal(err)
				}
				continue
			}
			out = append(out, p.Data...)
		}
	}
	if *codec == "vp8" && *lib == "gen2brain" {
		gen2brainVP8(frames, h, *q, *effort, *workers, add)
	} else if n, ok := strings.CutPrefix(*lib, "govpx-"); ok {
		cpu, _ := strconv.Atoi(n)
		if *codec == "vp9" {
			govpxVP9(frames, h, *q, cpu, *workers, add)
		} else {
			govpxVP8(frames, h, *q, cpu, *workers, add)
		}
	} else if *codec == "av1" && *lib == "gen2brain" {
		gen2brainAV1(frames, h, *q, *effort, *workers, add)
	} else if *lib == "gen2brain" {
		out = gen2brainEncode(frames, h, *q)
	} else if *lib != "vid" {
		out = oops1(frames, h, *q, *rate, *lib == "oops1-best")
	} else {
		for _, f := range frames {
			add(e.Encode(f))
		}
		add(e.Flush())
	}
	t := time.Since(begin)
	if mux != nil {
		out = file.Bytes()
	}
	if *prof != "" {
		pprof.StopCPUProfile()
	}
	if err := os.WriteFile(flag.Arg(1), out, 0o666); err != nil {
		log.Fatal(err)
	}
	fps := float64(h.RateNum) / float64(h.RateDen)
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	fmt.Printf("%.1f fps %.1f kbps %d allocs %d bytes\n", float64(len(frames))/t.Seconds(), float64(8*len(out))*fps/float64(len(frames))/1000,
		(m.Mallocs-before.Mallocs)/uint64(len(frames)), (m.TotalAlloc-before.TotalAlloc)/uint64(len(frames)))
}

// gen2brainEncode encodes with github.com/gen2brain/h265, which has key frames only.
func gen2brainEncode(frames []*vid.Frame, h y4m.Header, q int) (out []byte) {
	e, err := hevc.NewEncoder(hevc.EncoderOptions{Width: h.Width, Height: h.Height, QP: q, SAO: true})
	if err != nil {
		log.Fatal(err)
	}
	e.Threads(runtime.GOMAXPROCS(0))
	for _, f := range frames {
		m := f.Image.(*image.YCbCr)
		p, err := e.Encode(hevc.Frame{Y: m.Y, Cb: m.Cb, Cr: m.Cr, StrideY: m.YStride, StrideC: m.CStride})
		if err != nil {
			log.Fatal(err)
		}
		out = append(out, hevc.MarshalAnnexB(p)...)
	}
	return out
}

// gen2brainAV1 encodes with github.com/gen2brain/gav1d, which has key frames only.
func gen2brainAV1(frames []*vid.Frame, h y4m.Header, q, speed, workers int, add func([]vid.Packet, error)) {
	for _, f := range frames {
		m := f.Image.(*image.YCbCr)
		data := gav1d.Encode(gav1d.EncodeConfig{Width: h.Width, Height: h.Height, BitDepth: 8, QIndex: q, Speed: speed, Threads: workers,
			Src: m.Y, SrcStride: m.YStride, SrcU: m.Cb, SrcV: m.Cr, SrcUVStride: m.CStride})
		if len(data) == 0 {
			log.Fatal("gav1d: no data")
		}
		add([]vid.Packet{{Data: data, PTS: f.PTS, DTS: f.PTS, Key: true}}, nil)
	}
}

// oops1 encodes with github.com/oops1/go.264, with its defaults or with all
// that it has to make files smaller.
func oops1(frames []*vid.Frame, h y4m.Header, q, rate int, best bool) []byte {
	c := go264.EncoderConfig{Width: h.Width, Height: h.Height, FPSNum: h.RateNum, FPSDen: h.RateDen, GOPSize: 250,
		QP: q, BitrateKbps: rate / 1000, CABAC: true, Transform8x8: true, ForceSoftware: true}
	if best {
		c.BFrames, c.RefFrames, c.Trellis, c.ModeDecision = 2, 2, true, go264.ModeDecisionExhaustive
		c.AQMode = go264.AQVariance
	}
	e, err := go264.NewEncoder(c)
	if err != nil {
		log.Fatal(err)
	}
	var out []byte
	for _, f := range frames {
		m := f.Image.(*image.YCbCr)
		p, err := e.EncodeFrame(&go264.Frame{Y: m.Y, Cb: m.Cb, Cr: m.Cr, StrideY: m.YStride, StrideC: m.CStride, Width: h.Width, Height: h.Height}, nil, nil)
		if err != nil {
			log.Fatal(err)
		}
		out = append(out, p...)
	}
	p, err := e.Flush()
	if err != nil {
		log.Fatal(err)
	}
	return append(out, p...)
}

// gen2brainVP8 encodes with github.com/gen2brain/vpx: a key frame, then
// frames that refer to the one before.
func gen2brainVP8(frames []*vid.Frame, h y4m.Header, q, method, workers int, add func([]vid.Packet, error)) {
	var e gen2vp8.Encoder
	for i, f := range frames {
		m := f.Image.(*image.YCbCr)
		p := &gen2vp8.Picture{Y: m.Y, U: m.Cb, V: m.Cr, YStride: m.YStride, UVStride: m.CStride, Width: h.Width, Height: h.Height}
		o := gen2vp8.EncodeOptions{Quality: q, Method: method, Threads: workers}
		encode := e.EncodeInter
		if i%250 == 0 {
			encode = e.Encode
		}
		data, err := encode(p, o)
		add([]vid.Packet{{Data: data, PTS: f.PTS, DTS: f.PTS, Key: i%250 == 0}}, err)
	}
}

// govpxVP8 encodes with github.com/thesyncim/govpx, in two passes at a
// constant quality. AutoAltRef stays off: with it, version 0.5.3 returns an
// error or damaged pictures for two of our three clips.
func govpxVP8(frames []*vid.Frame, h y4m.Header, q, cpu, workers int, add func([]vid.Packet, error)) {
	o := govpx.EncoderOptions{Width: h.Width, Height: h.Height, TimebaseNum: h.RateDen, TimebaseDen: h.RateNum, Threads: workers,
		RateControlMode: govpx.RateControlCQ, TargetBitrateKbps: 100000, CQLevel: q, MinQuantizer: 0, MaxQuantizer: 63, QuantizerRangeSet: true,
		Deadline: govpx.DeadlineGoodQuality, CpuUsed: cpu, Tuning: govpx.TuneSSIM, KeyFrameInterval: 250}
	picture := func(f *vid.Frame) govpx.Image {
		m := f.Image.(*image.YCbCr)
		return govpx.Image{Width: h.Width, Height: h.Height, Y: m.Y, U: m.Cb, V: m.Cr, YStride: m.YStride, UStride: m.CStride, VStride: m.CStride}
	}
	first, err := govpx.NewVP8Encoder(o)
	if err != nil {
		log.Fatal(err)
	}
	var stats []govpx.FirstPassFrameStats
	for i, f := range frames {
		s, err := first.CollectFirstPassStats(picture(f), uint64(i), 1, 0)
		if err != nil {
			log.Fatal(err)
		}
		stats = append(stats, s)
	}
	o.TwoPassStats = govpx.FinalizeFirstPassStats(stats)
	e, err := govpx.NewVP8Encoder(o)
	if err != nil {
		log.Fatal(err)
	}
	buf := make([]byte, 4*h.Width*h.Height)
	packet := func(r govpx.EncodeResult, err error) bool {
		if errors.Is(err, govpx.ErrFrameNotReady) {
			return false
		}
		add([]vid.Packet{{Data: r.Data, Key: r.KeyFrame, PTS: frames[min(int(r.PTS), len(frames)-1)].PTS}}, err)
		return true
	}
	for i, f := range frames {
		packet(e.EncodeInto(buf, picture(f), uint64(i), 1, 0))
	}
	for packet(e.FlushInto(buf)) {
	}
}

// govpxVP9 encodes with github.com/thesyncim/govpx, in two passes at a
// constant quality. EnableTPL stays off: in version 0.5.3 it takes four times
// as long and saves nothing.
func govpxVP9(frames []*vid.Frame, h y4m.Header, q, cpu, workers int, add func([]vid.Packet, error)) {
	o := govpx.VP9EncoderOptions{Width: h.Width, Height: h.Height, TimebaseNum: h.RateDen, TimebaseDen: h.RateNum, Threads: max(workers, 1), RowMT: workers != 1,
		RateControlModeSet: true, RateControlMode: govpx.RateControlCQ, TargetBitrateKbps: 100000, CQLevel: q, MinQuantizer: 0, MaxQuantizer: 63,
		Deadline: govpx.DeadlineGoodQuality, CpuUsed: int8(cpu), MaxKeyframeInterval: 250,
		LookaheadFrames: 25, AutoAltRef: true, ARNRMaxFrames: 7, ARNRStrength: 5, ARNRType: 3}
	first, err := govpx.NewVP9Encoder(o)
	if err != nil {
		log.Fatal(err)
	}
	var stats []govpx.VP9FirstPassFrameStats
	for i, f := range frames {
		s, err := first.CollectFirstPassStats(f.Image.(*image.YCbCr), uint64(i), 1, 0)
		if err != nil {
			log.Fatal(err)
		}
		stats = append(stats, s)
	}
	o.TwoPassStats = govpx.FinalizeVP9FirstPassStats(stats)
	e, err := govpx.NewVP9Encoder(o)
	if err != nil {
		log.Fatal(err)
	}
	buf := make([]byte, 4*h.Width*h.Height)
	shown := 0
	packet := func(r govpx.VP9EncodeResult, err error) bool {
		if errors.Is(err, govpx.ErrFrameNotReady) {
			return false
		}
		add([]vid.Packet{{Data: r.Data, Key: r.KeyFrame, PTS: frames[min(shown, len(frames)-1)].PTS}}, err)
		if r.ShowFrame {
			shown++
		}
		return true
	}
	for _, f := range frames {
		packet(e.EncodeIntoWithResult(f.Image.(*image.YCbCr), buf))
	}
	for packet(e.FlushIntoWithResult(buf)) {
	}
}
