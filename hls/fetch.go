package hls

import (
	"context"
	"crypto/aes"
	"crypto/cipher"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"strings"
	"time"

	"github.com/notnil/vid"
)

func unsupported(format string, args ...any) error {
	return fmt.Errorf("hls: "+format+": %w", append(args, vid.ErrUnsupported)...)
}

// Limits for what a server can make a reader keep in memory.
const (
	mostPlaylist = 32 << 20
	mostSegment  = 1 << 30
)

// source gets files, either over HTTP or from a directory. Addresses are
// relative to the playlist that they are in.
type source struct {
	client *http.Client
	files  fs.FS // nil for HTTP
	keys   map[string][]byte
}

// open returns a source, and the address of the playlist in it.
func open(address string, client *http.Client) (*source, *url.URL, error) {
	s := &source{client: client, keys: map[string][]byte{}}
	if s.client == nil {
		s.client = http.DefaultClient
	}
	low := strings.ToLower(address)
	if strings.HasPrefix(low, "http://") || strings.HasPrefix(low, "https://") {
		u, err := url.Parse(address)
		return s, u, err
	}
	s.files = os.DirFS(filepath.Dir(address))
	return s, &url.URL{Path: filepath.Base(address)}, nil
}

// resolve returns the address of uri in a playlist at base. A playlist from the
// web cannot refer to local files, and a local one only to files in the
// directory of the first playlist or below it.
func (s *source) resolve(base *url.URL, uri string) (*url.URL, error) {
	u, err := url.Parse(uri)
	if err != nil {
		return nil, broken("address %q", uri)
	}
	if s.files == nil {
		u = base.ResolveReference(u)
		if u.Scheme != "http" && u.Scheme != "https" {
			return nil, broken("address %q", uri)
		}
		return u, nil
	}
	name := path.Join(path.Dir(base.Path), u.Path)
	if u.Scheme != "" || u.Host != "" || u.Path == "" || u.Path[0] == '/' || !fs.ValidPath(name) {
		return nil, broken("address %q is outside of the directory", uri)
	}
	return &url.URL{Path: name}, nil
}

// errStatus is an answer of a server other than success.
type errStatus struct {
	code int
	url  string
}

func (e *errStatus) Error() string {
	return fmt.Sprintf("hls: %s for %s", http.StatusText(e.code), e.url)
}

// gone reports if a file is not there, which is normal for old parts of live
// video.
func gone(err error) bool {
	var s *errStatus
	return errors.Is(err, fs.ErrNotExist) || errors.As(err, &s) && (s.code == 404 || s.code == 410)
}

// get returns size bytes of a file from a position on, or all of it if size is
// zero, and the address after redirections. It tries again if the server or the
// connection fails.
func (s *source) get(ctx context.Context, u *url.URL, from, size int64, most int64) (data []byte, at *url.URL, err error) {
	if size > most {
		return nil, nil, broken("range of %d bytes", size)
	}
	if s.files != nil {
		data, err := s.local(u.Path, from, size, most)
		return data, u, err
	}
	for try := range 4 {
		if try > 0 {
			if err := wait(ctx, time.Duration(250<<try)*time.Millisecond); err != nil {
				return nil, nil, err
			}
		}
		var again bool
		if data, at, again, err = s.request(ctx, u, from, size, most); err == nil || !again || ctx.Err() != nil {
			break
		}
	}
	return data, at, err
}

func (s *source) local(name string, from, size, most int64) ([]byte, error) {
	f, err := s.files.Open(name)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	if from > 0 {
		k, ok := f.(io.Seeker)
		if !ok {
			return nil, fmt.Errorf("hls: cannot seek in %s", name)
		}
		if _, err := k.Seek(from, io.SeekStart); err != nil {
			return nil, err
		}
	}
	return readSome(f, size, most)
}

// readSome reads size bytes, or up to most until the end if size is zero.
func readSome(r io.Reader, size, most int64) ([]byte, error) {
	limit := size
	if size == 0 {
		limit = most + 1
	}
	data, err := io.ReadAll(io.LimitReader(r, limit))
	if err != nil {
		return nil, err
	}
	if size == 0 && int64(len(data)) > most {
		return nil, broken("file of more than %d bytes", most)
	}
	if int64(len(data)) < size {
		return nil, io.ErrUnexpectedEOF
	}
	return data, nil
}

func (s *source) request(ctx context.Context, u *url.URL, from, size, most int64) (data []byte, at *url.URL, again bool, err error) {
	r, err := http.NewRequestWithContext(ctx, "GET", u.String(), nil)
	if err != nil {
		return nil, nil, false, err
	}
	if size > 0 {
		r.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", from, from+size-1))
	}
	a, err := s.client.Do(r)
	if err != nil {
		return nil, nil, true, err
	}
	defer a.Body.Close()
	switch {
	case a.StatusCode == http.StatusOK && from > 0:
		// The server does not know ranges.
		if _, err := io.CopyN(io.Discard, a.Body, from); err != nil {
			return nil, nil, true, err
		}
	case a.StatusCode == http.StatusOK, a.StatusCode == http.StatusPartialContent && size > 0:
	default:
		return nil, nil, a.StatusCode >= 500 || a.StatusCode == http.StatusTooManyRequests, &errStatus{a.StatusCode, u.Redacted()}
	}
	data, err = readSome(a.Body, size, most)
	return data, a.Request.URL, true, err
}

func wait(ctx context.Context, d time.Duration) error {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

// segment gets a part of a playlist at base, and decrypts it.
func (s *source) segment(ctx context.Context, base *url.URL, p *part) ([]byte, error) {
	u, err := s.resolve(base, p.uri)
	if err != nil {
		return nil, err
	}
	data, _, err := s.get(ctx, u, p.from, p.size, mostSegment)
	if err != nil || p.key == nil {
		return data, err
	}
	k, err := s.resolve(base, p.key.uri)
	if err != nil {
		return nil, err
	}
	secret := s.keys[k.String()]
	if secret == nil {
		if secret, _, err = s.get(ctx, k, 0, 0, 1<<10); err != nil {
			return nil, err
		}
		if len(secret) != 16 {
			return nil, broken("key of %d bytes", len(secret))
		}
		if len(s.keys) > 1000 {
			clear(s.keys) // live video can change them for ever
		}
		s.keys[k.String()] = secret
	}
	iv := p.key.iv
	if iv == nil {
		iv = binary.BigEndian.AppendUint64(make([]byte, 8), uint64(p.number))
	}
	n := len(data)
	if n == 0 || n%16 != 0 {
		return nil, broken("encrypted segment of %d bytes", n)
	}
	c, err := aes.NewCipher(secret)
	if err != nil {
		return nil, err
	}
	cipher.NewCBCDecrypter(c, iv).CryptBlocks(data, data)
	pad := int(data[n-1])
	if pad == 0 || pad > 16 {
		return nil, broken("wrong key for an encrypted segment")
	}
	return data[:n-pad], nil
}
