package h265

import (
	"crypto/md5"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/notnil/vid"
)

// TestDecode compares the frames of small streams, which x265 made, with the
// checksums that FFmpeg has for them.
func TestDecode(t *testing.T) {
	files, _ := filepath.Glob("testdata/*.265")
	if len(files) == 0 {
		t.Fatal("no files")
	}
	for _, name := range files {
		data, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		want, err := os.ReadFile(strings.TrimSuffix(name, ".265") + ".md5")
		if err != nil {
			t.Fatal(err)
		}
		for _, workers := range []int{1, 4} {
			var got strings.Builder
			err = decodeAll(data, workers, func(f *vid.Frame) error {
				fmt.Fprintf(&got, "%x\n", md5.Sum(raw(nil, f.Image)))
				return nil
			})
			if err != nil {
				t.Errorf("%s: %v", name, err)
			} else if got.String() != string(want) {
				t.Errorf("%s: with %d workers, the frames differ:\n%s\n%s", name, workers, got.String(), want)
			}
		}
	}
}
