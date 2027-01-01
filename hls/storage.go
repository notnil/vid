package hls

import (
	"bytes"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// Storage is where the files of a presentation go. Names have slashes between
// their parts, as those of io/fs do.
type Storage interface {
	// Put stores a file, or replaces it. A reader must see either all of the
	// old file or all of the new one. The data is not changed later.
	Put(name string, data []byte) error

	// Remove deletes a file.
	Remove(name string) error
}

// Dir returns a storage for files in a directory, which is made if it is
// missing. Serve it with Handler, or with any web server.
func Dir(dir string) Storage { return directory(dir) }

type directory string

func (d directory) Put(name string, data []byte) error {
	file := filepath.Join(string(d), filepath.FromSlash(name))
	if err := os.MkdirAll(filepath.Dir(file), 0o777); err != nil {
		return err
	}
	if err := os.WriteFile(file+".tmp", data, 0o666); err != nil {
		return err
	}
	// Windows refuses to replace a file while someone reads it.
	for try := 0; ; try++ {
		err := os.Rename(file+".tmp", file)
		if err == nil || try == 20 || !os.IsPermission(err) {
			return err
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func (d directory) Remove(name string) error {
	return os.Remove(filepath.Join(string(d), filepath.FromSlash(name)))
}

// Memory is a storage in memory that also serves its files over HTTP. It is
// meant for live streams with a Window, which need no disk then. The zero value
// is ready for use.
//
// With Options.PartLength, it holds requests for playlists and parts that are
// about to exist, as low-latency HLS asks for.
type Memory struct {
	mu    sync.RWMutex
	files map[string][]byte
	edges map[string]*edge // of low-latency tracks, by the names of their directories
}

func (m *Memory) Put(name string, data []byte) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.files == nil {
		m.files = map[string][]byte{}
	}
	m.files[name] = data
	return nil
}

func (m *Memory) Remove(name string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.files[name]; !ok {
		return &fs.PathError{Op: "remove", Path: name, Err: fs.ErrNotExist}
	}
	delete(m.files, name)
	return nil
}

// ServeHTTP serves the files, by the path of the URL. Use http.StripPrefix if
// they are not at the root.
func (m *Memory) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	name := strings.TrimPrefix(path.Clean("/"+r.URL.Path), "/")
	m.mu.RLock()
	data, ok := m.files[name]
	e := m.edges[path.Dir(name)]
	m.mu.RUnlock()
	age := 0 * time.Second
	if e != nil {
		var status int
		if data, age, status = m.wait(e, name, r); status != http.StatusOK {
			w.Header().Set("Cache-Control", "no-store")
			http.Error(w, http.StatusText(status), status)
			return
		}
	} else if !ok {
		http.NotFound(w, r)
		return
	}
	setHeaders(w, name)
	if age > 0 {
		w.Header().Set("Cache-Control", fmt.Sprintf("max-age=%d", int(age.Seconds())))
	}
	// No time of change: HTTP has only seconds, and playlists can change faster.
	http.ServeContent(w, r, "", time.Time{}, bytes.NewReader(data))
}

// Handler serves files that Dir has written, such as with
// Handler(os.DirFS(dir)), with the media types that players expect.
func Handler(files fs.FS) http.Handler {
	h := http.FileServerFS(files)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		setHeaders(w, r.URL.Path)
		h.ServeHTTP(w, r)
	})
}

func setHeaders(w http.ResponseWriter, name string) {
	switch path.Ext(name) {
	case ".m3u8":
		w.Header().Set("Content-Type", "application/vnd.apple.mpegurl")
		w.Header().Set("Cache-Control", "no-cache")
	case ".mpd":
		w.Header().Set("Content-Type", "application/dash+xml")
		w.Header().Set("Cache-Control", "no-cache")
	case ".mp4", ".m4s":
		w.Header().Set("Content-Type", "video/mp4")
	}
}
