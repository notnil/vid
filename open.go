package vid

import (
	"errors"
	"fmt"
	"io"
	"sync"
)

type container struct {
	name  string
	match func(head []byte) bool
	open  func(io.ReadSeeker) (Demuxer, error)
}

var registry struct {
	sync.RWMutex
	containers []container
	decoders   map[Codec]func(Stream) (Decoder, error)
}

// RegisterContainer adds a container to those that Open recognizes. Match gets
// the first 64 bytes of a file, or fewer if it is shorter.
func RegisterContainer(name string, match func(head []byte) bool, open func(io.ReadSeeker) (Demuxer, error)) {
	registry.Lock()
	defer registry.Unlock()
	registry.containers = append(registry.containers, container{name, match, open})
}

// RegisterDecoder sets the function that makes decoders for a codec.
func RegisterDecoder(c Codec, open func(Stream) (Decoder, error)) {
	registry.Lock()
	defer registry.Unlock()
	if registry.decoders == nil {
		registry.decoders = map[Codec]func(Stream) (Decoder, error){}
	}
	registry.decoders[c] = open
}

// NewDecoder returns a decoder for a stream. The package of its codec must be
// imported.
func NewDecoder(s Stream) (Decoder, error) {
	registry.RLock()
	open := registry.decoders[s.Codec]
	registry.RUnlock()
	if open == nil {
		return nil, fmt.Errorf("vid: no decoder for %q; is its package imported?", s.Codec)
	}
	return open(s)
}

// OpenDemuxer recognizes the container of a file and opens it.
func OpenDemuxer(r io.ReadSeeker) (d Demuxer, name string, err error) {
	var head [64]byte
	n, err := io.ReadFull(r, head[:])
	if err != nil && err != io.EOF && err != io.ErrUnexpectedEOF {
		return nil, "", err
	}
	if _, err := r.Seek(int64(-n), io.SeekCurrent); err != nil {
		return nil, "", err
	}
	registry.RLock()
	list := registry.containers
	registry.RUnlock()
	for _, c := range list {
		if c.match(head[:n]) {
			d, err := c.open(r)
			return d, c.name, err
		}
	}
	return nil, "", errors.New("vid: unknown container; is its package imported?")
}

// Reader returns the frames of the first video stream of a file.
type Reader struct {
	Stream Stream

	index   int
	demuxer Demuxer
	decoder Decoder
	ready   []*Frame
	end     error
}

// Open recognizes the container and codec of a file and prepares to decode its
// first video stream.
func Open(r io.ReadSeeker) (*Reader, error) {
	d, _, err := OpenDemuxer(r)
	if err != nil {
		return nil, err
	}
	for i, s := range d.Streams() {
		if s.Video() {
			dec, err := NewDecoder(s)
			if err != nil {
				return nil, err
			}
			return &Reader{Stream: s, index: i, demuxer: d, decoder: dec}, nil
		}
	}
	return nil, errors.New("vid: the file has no video")
}

// Next returns the next frame, or io.EOF after the last one.
func (r *Reader) Next() (*Frame, error) {
	for len(r.ready) == 0 {
		if r.end != nil {
			return nil, r.end
		}
		p, err := r.demuxer.Next()
		if err != nil {
			r.end = err
			var last error
			if r.ready, last = r.decoder.Flush(); last != nil && err == io.EOF {
				r.end = last
			}
			continue
		}
		if p.Stream != r.index {
			continue
		}
		if r.ready, err = r.decoder.Decode(p); err != nil {
			r.end = err
		}
	}
	f := r.ready[0]
	r.ready = r.ready[1:]
	return f, nil
}
