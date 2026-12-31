package hls_test

import (
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"time"

	"github.com/notnil/vid/hls"
	"github.com/notnil/vid/mp4"
)

// Split an MP4 file for streaming, without encoding it again.
func Example() {
	file, err := os.Open("../mp4/testdata/index.mp4")
	if err != nil {
		log.Fatal(err)
	}
	defer file.Close()
	r, err := mp4.NewReader(file)
	if err != nil {
		log.Fatal(err)
	}
	var tracks []hls.Track
	for _, s := range r.Streams() {
		tracks = append(tracks, hls.Track{Stream: s})
	}
	dir, err := os.MkdirTemp("", "")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)
	w, err := hls.NewWriter(hls.Dir(dir), &hls.Options{SegmentLength: time.Second}, tracks...)
	if err != nil {
		log.Fatal(err)
	}
	for {
		p, err := r.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			log.Fatal(err)
		}
		if err := w.Write(p); err != nil {
			log.Fatal(err)
		}
	}
	if err := w.Close(); err != nil {
		log.Fatal(err)
	}
	list, err := os.ReadFile(filepath.Join(dir, "video0", "index.m3u8"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Print(string(list))
	// Output:
	// #EXTM3U
	// #EXT-X-VERSION:7
	// #EXT-X-TARGETDURATION:2
	// #EXT-X-MEDIA-SEQUENCE:0
	// #EXT-X-PLAYLIST-TYPE:VOD
	// #EXT-X-INDEPENDENT-SEGMENTS
	// #EXT-X-MAP:URI="init.mp4"
	// #EXTINF:1.600000,
	// 0.m4s
	// #EXTINF:0.400000,
	// 1.m4s
	// #EXT-X-ENDLIST
}
