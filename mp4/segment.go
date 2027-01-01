package mp4

import (
	"math"

	"github.com/notnil/vid"
)

// Segmenter makes the files of streaming formats such as HLS and DASH: one
// header, and then segments that each play after the header alone.
//
// Unlike a Writer, it stores times as they are, so that streams from several
// segmenters play in step. No packet may have a DTS below zero.
type Segmenter struct {
	streams []*output
	number  uint32
}

// NewSegmenter returns a segmenter for the streams that each segment has.
func NewSegmenter(streams ...vid.Stream) (*Segmenter, error) {
	x, err := newWriter(nil, streams)
	if err != nil {
		return nil, err
	}
	return &Segmenter{streams: x.streams}, nil
}

// Header returns the file that a player needs before any segment, which HLS
// calls the media initialization section.
func (x *Segmenter) Header() []byte {
	b := boxes{}
	b.fileType("iso6", "iso6", "mp41")
	b.movie(x.streams, true)
	return b
}

// Segment returns a segment with the packets. Those of each stream must be in
// the order of DTS, and it is best to have the streams one after another. A
// packet lasts until the DTS of the next one of its stream, and the last one
// for its Duration.
func (x *Segmenter) Segment(packets []vid.Packet) ([]byte, error) {
	return x.segment(packets, true)
}

// Chunk returns a further part of a segment. A segment can be made in steps, to
// send its start while the rest does not exist yet: one call of Segment, then
// calls of Chunk. All of them in a row are the segment. A chunk also plays after
// the header, if it starts with a key frame.
func (x *Segmenter) Chunk(packets []vid.Packet) ([]byte, error) {
	return x.segment(packets, false)
}

func (x *Segmenter) segment(packets []vid.Packet, first bool) ([]byte, error) {
	for _, o := range x.streams {
		o.samples = o.samples[:0]
	}
	size, count := 0, 0
	for _, p := range packets {
		if p.Stream < 0 || p.Stream >= len(x.streams) {
			return nil, broken("there is no stream %d", p.Stream)
		}
		o := x.streams[p.Stream]
		dts, pts := fromTime(p.DTS, o.scale), fromTime(p.PTS, o.scale)
		if dts < 0 {
			return nil, broken("a packet of stream %d has a DTS below zero", p.Stream)
		}
		if n := len(o.samples); n > 0 {
			last := &o.samples[n-1]
			if dts < last.dts {
				return nil, broken("packets of stream %d are not in the order of DTS", p.Stream)
			}
			last.dur = dts - last.dts
			if last.dur > math.MaxUint32 {
				return nil, broken("gap in the times of stream %d", p.Stream)
			}
		}
		if pts < dts {
			return nil, broken("a packet of stream %d has a PTS before its DTS", p.Stream)
		}
		if pts-dts > math.MaxInt32 {
			return nil, broken("gap in the times of stream %d", p.Stream)
		}
		dur := fromTime(p.DTS+p.Duration, o.scale) - dts
		if dur < 0 || dur > math.MaxUint32 {
			return nil, broken("duration %v in stream %d", p.Duration, p.Stream)
		}
		// Offsets in the index have 31 bits.
		if len(p.Data) > math.MaxInt32-size {
			return nil, broken("segment with more than 2 GB")
		}
		o.samples = append(o.samples, fragment{size, len(p.Data), dts, pts - dts, dur, p.Key})
		size += len(p.Data)
		count++
	}
	if count == 0 {
		return nil, broken("segment without packets")
	}
	if count > (math.MaxInt32-size)/32-1000 {
		return nil, broken("segment with more than 2 GB")
	}
	b := make(boxes, 0, size+20*count+200+100*len(x.streams))
	if first {
		b.box("styp", func() { b.text("msdh"); b.u32(0); b.text("msdh"); b.text("msix") })
	}
	x.number++
	b.fragment(x.streams, x.number, size)
	for _, p := range packets {
		b = append(b, p.Data...)
	}
	return b, nil
}
