// Package vid has the types that the video codecs and containers of this
// module share: frames, packets, streams, and the interfaces between them.
//
// A container package such as mp4 splits a file into packets, and a codec
// package such as h264 turns packets into frames. Open does both for files
// whose container and codec packages the program imports:
//
//	import (
//		"github.com/notnil/vid"
//		_ "github.com/notnil/vid/h264"
//		_ "github.com/notnil/vid/mp4"
//	)
//
//	r, err := vid.Open(file)
//	for {
//		f, err := r.Next()
//		if err == io.EOF {
//			break
//		}
//		...
//		f.Release()
//	}
package vid

import (
	"errors"
	"fmt"
	"image"
	"time"
)

// Codec names the compression format of a stream.
type Codec string

// Codecs that containers can name. A stream may have a codec that this module
// cannot decode, as audio streams do.
const (
	H264 Codec = "h264"
	H265 Codec = "h265"
	VP8  Codec = "vp8"
	VP9  Codec = "vp9"
	AV1  Codec = "av1"
	AAC  Codec = "aac"
	Opus Codec = "opus"
	MP3  Codec = "mp3"
)

// Stream describes one track of a file.
type Stream struct {
	Codec Codec

	// Config holds the parameters that a decoder needs before the first
	// packet, in the form that the codec defines for MP4: for H.264 an
	// AVCDecoderConfigurationRecord, for AAC an AudioSpecificConfig.
	Config []byte

	// Width and Height are the size of the pictures; zero for audio.
	Width, Height int

	// Rotation is how far to turn the pictures clockwise to show them, in
	// degrees: 0, 90, 180 or 270. Phones store it instead of turning the
	// picture. Decoders ignore it.
	Rotation int

	// SampleRate and Channels describe audio; zero for video.
	SampleRate, Channels int

	// Duration is the length of the stream, or zero if it is not known.
	Duration time.Duration
}

// Video reports if the stream holds pictures.
func (s *Stream) Video() bool { return s.Width > 0 && s.Height > 0 }

// Packet is a compressed frame, or a piece of audio.
type Packet struct {
	// Stream is the index of the stream that the packet belongs to.
	Stream int

	Data []byte

	// PTS is when to show the frame. DTS is when to decode it, which differs
	// if frames are not stored in the order in which they are shown.
	PTS, DTS time.Duration

	// Duration is how long the frame lasts, or zero if it is not known.
	Duration time.Duration

	// Key marks frames that decode without the ones before them.
	Key bool
}

// Frame is an uncompressed picture.
type Frame struct {
	// Image is an *image.YCbCr, an *image.Gray, or a *YCbCr16 if samples have
	// more than eight bits. Later frames may be decoded from the same memory,
	// so treat what a decoder returns as read-only.
	Image image.Image

	PTS, Duration time.Duration

	// Key marks frames that decode without the ones before them. An encoder
	// makes such a frame if it is set.
	Key bool

	// Damaged is set if parts of the frame were missing or broken in the
	// stream and have been filled in.
	Damaged bool

	// OnRelease, if not nil, is called by the first call of Release.
	OnRelease func()
}

// Release lets the decoder use the memory of the frame again. Calling it is
// optional, and saves most allocations. Do not use Image after it.
func (f *Frame) Release() {
	if fn := f.OnRelease; fn != nil {
		f.OnRelease, f.Image = nil, nil
		fn()
	}
}

// Decoder turns packets into frames.
type Decoder interface {
	// Decode takes the next packet and returns the frames that are ready, in
	// the order in which they are shown. There may be none: decoders hold
	// frames back to sort them, and to work on several at once. The slice is
	// valid until the next call. The decoder does not keep the data.
	Decode(p Packet) ([]*Frame, error)

	// Flush returns the remaining frames. The next packet after it must be a
	// key frame. Call it at the end, and before jumping to another position.
	Flush() ([]*Frame, error)
}

// Encoder turns frames into packets.
type Encoder interface {
	// Encode takes the next frame and returns the packets that are ready.
	// The slice is valid until the next call; the data in it stays valid.
	// The encoder does not keep the image.
	Encode(f *Frame) ([]Packet, error)

	// Flush returns the remaining packets.
	Flush() ([]Packet, error)

	// Stream describes the output for a container.
	Stream() Stream
}

// Demuxer splits a container into packets.
type Demuxer interface {
	Streams() []Stream
	// Next returns the next packet, or io.EOF after the last one. Its data is
	// valid until the next call.
	Next() (Packet, error)
}

// Muxer writes packets to a container.
type Muxer interface {
	Write(p Packet) error
	// Close completes the file. It does not close the writer underneath.
	Close() error
}

// ErrUnsupported is wrapped by errors about features of a format that this
// module does not implement.
var ErrUnsupported = errors.New("unsupported feature")

// FormatError reports data that breaks the rules of its format.
type FormatError struct {
	Format string
	Reason string
}

func (e *FormatError) Error() string { return fmt.Sprintf("%s: %s", e.Format, e.Reason) }
