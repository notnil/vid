package h265

import (
	"bytes"
	"crypto/md5"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/notnil/vid"
	"github.com/notnil/vid/mp4"
)

// sums decodes a file and returns a checksum for each frame.
func sums(t *testing.T, f io.ReadSeeker) (s vid.Stream, out string) {
	t.Helper()
	r, err := vid.Open(f)
	if err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	for {
		f, err := r.Next()
		if err == io.EOF {
			return r.Stream, b.String()
		}
		if err != nil {
			t.Fatal(err)
		}
		if f.Damaged {
			t.Fatalf("the frame at %v is damaged", f.PTS)
		}
		fmt.Fprintf(&b, "%x\n", md5.Sum(raw(nil, f.Image)))
		f.Release()
	}
}

// TestMP4 reads files that FFmpeg wrote, with parameter sets outside and
// inside the packets.
func TestMP4(t *testing.T) {
	for _, name := range []string{"hvc1", "hev1"} {
		f, err := os.Open("testdata/" + name + ".mp4")
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		want, _ := os.ReadFile("testdata/" + name + ".md5")
		s, got := sums(t, f)
		if s.Codec != vid.H265 || s.Width != 152 || s.Height != 104 {
			t.Errorf("%s: %v %dx%d", name, s.Codec, s.Width, s.Height)
		}
		if got != string(want) {
			t.Errorf("%s: the frames differ:\n%s\n%s", name, got, want)
		}
	}
}

// TestWriteMP4 encodes into a file, which this package and FFmpeg must decode
// to the same frames.
func TestWriteMP4(t *testing.T) {
	name := filepath.Join(t.TempDir(), "x.mp4")
	frames := scenes(98, 82, 30)
	for _, o := range []EncoderOptions{{}, {Effort: 1, Bitrate: 200_000}, {Effort: 9, Quality: 20}, {LowLatency: true}} {
		f, err := os.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		o.Width, o.Height = 98, 82
		e, _ := NewEncoder(o)
		w, err := mp4.NewWriter(f, e.Stream())
		if err != nil {
			t.Fatal(err)
		}
		for _, p := range stream(t, o, frames) {
			if err := w.Write(p); err != nil {
				t.Fatal(err)
			}
		}
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
		f.Seek(0, io.SeekStart)
		_, got := sums(t, f)
		f.Close()
		if n := strings.Count(got, "\n"); n != len(frames) {
			t.Fatalf("%d frames, not %d", n, len(frames))
		}
		if _, err := exec.LookPath("ffmpeg"); err != nil {
			continue
		}
		cmd := exec.Command("ffmpeg", "-v", "warning", "-i", name, "-f", "rawvideo", "-")
		var log bytes.Buffer
		cmd.Stderr = &log
		all, err := cmd.Output()
		if err != nil || log.Len() > 0 {
			t.Fatalf("FFmpeg: %v\n%s", err, log.Bytes())
		}
		var want strings.Builder
		for n := len(all) / len(frames); len(all) > 0; all = all[n:] {
			fmt.Fprintf(&want, "%x\n", md5.Sum(all[:n]))
		}
		if got != want.String() {
			t.Errorf("%+v: FFmpeg decodes other frames", o)
		}
	}
}
