// Command bench encodes a Y4M file for comparisons.
package main

import (
	"bufio"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"runtime/pprof"
	"time"

	"github.com/notnil/vid"
	"github.com/notnil/vid/h264"
	"github.com/notnil/vid/y4m"
)

func main() {
	q := flag.Int("q", 0, "quality")
	effort := flag.Int("e", 0, "effort")
	workers := flag.Int("w", 0, "workers")
	rate := flag.Int("b", 0, "bits per second")
	limit := flag.Int("n", 1<<30, "frames")
	low := flag.Bool("low", false, "low latency")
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
	e, err := h264.NewEncoder(h264.EncoderOptions{Width: h.Width, Height: h.Height, RateNum: h.RateNum, RateDen: h.RateDen,
		Quality: *q, Effort: *effort, Workers: *workers, Bitrate: *rate, LowLatency: *low, StartCodes: true})
	if err != nil {
		log.Fatal(err)
	}
	if *prof != "" {
		f, _ := os.Create(*prof)
		pprof.StartCPUProfile(f)
	}
	var out []byte
	begin := time.Now()
	add := func(p []vid.Packet, err error) {
		if err != nil {
			log.Fatal(err)
		}
		for _, p := range p {
			out = append(out, p.Data...)
		}
	}
	for _, f := range frames {
		add(e.Encode(f))
	}
	add(e.Flush())
	t := time.Since(begin)
	if *prof != "" {
		pprof.StopCPUProfile()
	}
	if err := os.WriteFile(flag.Arg(1), out, 0o666); err != nil {
		log.Fatal(err)
	}
	fps := float64(h.RateNum) / float64(h.RateDen)
	fmt.Printf("%.1f fps %.1f kbps ", float64(len(frames))/t.Seconds(), float64(8*len(out))*fps/float64(len(frames))/1000)
}
