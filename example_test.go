package vid_test

import (
	"fmt"
	"image"
	"io"
	"log"
	"os"
	"time"

	"github.com/notnil/vid"
	"github.com/notnil/vid/h264"
	"github.com/notnil/vid/mp4"
)

// Make an MP4 file, then read its frames.
func Example() {
	file, err := os.CreateTemp("", "*.mp4")
	if err != nil {
		log.Fatal(err)
	}
	defer os.Remove(file.Name())
	defer file.Close()

	enc, err := h264.NewEncoder(h264.EncoderOptions{Width: 320, Height: 240, RateNum: 25, RateDen: 1})
	if err != nil {
		log.Fatal(err)
	}
	w, err := mp4.NewWriter(file, enc.Stream())
	if err != nil {
		log.Fatal(err)
	}
	write := func(packets []vid.Packet, err error) {
		if err != nil {
			log.Fatal(err)
		}
		for _, p := range packets {
			if err := w.Write(p); err != nil {
				log.Fatal(err)
			}
		}
	}
	const frame = time.Second / 25
	for i := range 50 {
		m := image.NewGray(image.Rect(0, 0, 320, 240))
		for y := range 240 {
			for x := range 320 {
				m.Pix[y*m.Stride+x] = uint8(x + y + 2*i)
			}
		}
		write(enc.Encode(&vid.Frame{Image: m, PTS: time.Duration(i) * frame, Duration: frame}))
	}
	write(enc.Flush())
	if err := w.Close(); err != nil {
		log.Fatal(err)
	}

	if _, err := file.Seek(0, io.SeekStart); err != nil {
		log.Fatal(err)
	}
	r, err := vid.Open(file)
	if err != nil {
		log.Fatal(err)
	}
	n := 0
	var last time.Duration
	for {
		f, err := r.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			log.Fatal(err)
		}
		n++
		last = f.PTS
		f.Release()
	}
	fmt.Println(r.Stream.Codec, r.Stream.Width, r.Stream.Height, n, last)
	// Output: h264 320 240 50 1.96s
}
