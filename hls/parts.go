package hls

import (
	"bytes"
	"fmt"
	"math"
	"net/http"
	"path"
	"strconv"
	"time"

	"github.com/notnil/vid"
)

// slack is how much longer than Options.PartLength a part may be, as some times
// are in milliseconds.
const slack = time.Millisecond

// parts are those of a segment that players may still use.
type parts struct {
	number int // of the segment
	list   []piece
	end    time.Duration // of the segment, in terms of track.total
}

type piece struct {
	length time.Duration
	key    bool
}

func partFile(segment, part int) string { return fmt.Sprintf("%d.%d.m4s", segment, part) }

// number is that of the current segment.
func (t *track) number() int { return t.first + len(t.segments) }

// settled reports if a packet that is in the queue of a track, but for which
// there is no cut, belongs to the current segment for sure.
func (x *Writer) settled(t *track, p *vid.Packet) bool {
	if t == x.lead || !p.Key {
		return true
	}
	if !x.lead.started {
		return false
	}
	at := p.PTS + tolerance
	if !t.Stream.Video() {
		at = p.PTS + p.Duration/2
	}
	return at < x.lead.last || at < x.lead.queue[0].PTS+x.o.SegmentLength-tolerance
}

// split writes the parts of the current segment of a track that are complete.
func (x *Writer) split(t *track) error {
	if x.o.PartLength == 0 {
		return nil
	}
	wrote := false
	limit := x.o.PartLength + slack
	for i := t.packed; i < len(t.queue); i++ {
		p := &t.queue[i]
		if i > 0 && !x.settled(t, p) {
			break
		}
		length := p.Duration
		if i+1 < len(t.queue) {
			length = t.queue[i+1].DTS - p.DTS
		} else if length == 0 {
			break // not known yet
		}
		n := i + 1
		start := t.queue[t.packed].DTS
		switch end := p.DTS + length; {
		case end-start > limit && i > t.packed:
			n = i // a longer frame than those before
		case end-start+length <= limit:
			continue // one more has room
		}
		if n < len(t.queue) {
			t.queue[n-1].Duration = t.queue[n].DTS - t.queue[n-1].DTS
		}
		if err := x.pack(t, n); err != nil {
			return err
		}
		wrote = true
		i = n - 1
	}
	if !wrote {
		return nil
	}
	return x.publish(t, false)
}

// pack writes a part with the packets of the queue up to n that are in none yet.
func (x *Writer) pack(t *track, n int) error {
	list := t.queue[t.packed:n]
	last := &list[len(list)-1]
	p := piece{length: last.DTS + last.Duration - list[0].DTS}
	for _, q := range list {
		p.key = p.key || q.Key
	}
	make := t.seg.Chunk
	if t.parts == 0 {
		make = t.seg.Segment
		t.recent = append(t.recent, parts{number: t.number()})
	}
	// The queue keeps its times.
	data, err := make(shifted(append([]vid.Packet(nil), list...)))
	if err != nil {
		return err
	}
	if err := x.files.Put(t.Name+"/"+partFile(t.number(), t.parts), data); err != nil {
		return err
	}
	for i := range list {
		list[i].Data = nil
	}
	r := &t.recent[len(t.recent)-1]
	r.list = append(r.list, p)
	t.body = append(t.body, data...)
	t.length += p.length
	t.parts++
	t.packed = n
	return nil
}

// endParts is for when a segment is complete.
func (x *Writer) endParts(t *track) {
	t.parts, t.packed, t.body, t.length = 0, 0, nil, 0
}

// edge is what a Memory knows of the end of a playlist.
type edge struct {
	delta  []byte // the playlist without its older segments
	open   int    // number of the segment that is not complete
	parts  int    // how many it has
	before int    // how many the segment before it has
	hint   string // the file that comes next
	ended  bool

	limit   int           // how many parts ahead a request may be
	timeout time.Duration // for requests
	changed chan struct{} // closed when there is a new playlist
}

// publishParts writes the playlist of a track with parts.
func (x *Writer) publishParts(t *track, name string, ended bool) error {
	target := time.Duration(x.target) * time.Second
	// The segment after the current one tells when this is complete.
	for i := range t.recent {
		if r := &t.recent[i]; r.end == 0 && r.number < t.number() {
			r.end = t.total
		}
	}
	for len(t.recent) > 0 && t.recent[0].end > 0 && t.recent[0].end <= t.total-6*target {
		for i := range t.recent[0].list {
			if err := x.files.Remove(t.Name + "/" + partFile(t.recent[0].number, i)); err != nil {
				return err
			}
		}
		t.recent = append(t.recent[:0], t.recent[1:]...)
	}
	e := &edge{open: t.number(), parts: t.parts, ended: ended, timeout: 3 * target,
		limit: max(3, int(math.Ceil(3/x.o.PartLength.Seconds())))}
	for _, r := range t.recent {
		if r.number == e.open-1 {
			e.before = len(r.list)
		}
	}
	if !ended {
		if h := x.hint(t); h != "" {
			e.hint = t.Name + "/" + h
		}
	}
	// Players that ask for it get only the end of a long playlist.
	skip, length := len(t.segments), t.length
	for skip > 0 && length < x.skipUntil() {
		skip--
		length += t.segments[skip].length
	}
	if skip > 0 && !ended {
		e.delta = x.playlist(t, skip, ended)
	}
	x.memory.publish(name, x.playlist(t, 0, ended), e)
	return nil
}

// skipUntil is how far from the end segments must be for players to get
// playlists without them.
func (x *Writer) skipUntil() time.Duration { return 6 * time.Duration(x.target) * time.Second }

// control writes what the server can do.
func (x *Writer) control(b *bytes.Buffer, t *track) {
	part := x.o.PartLength.Seconds()
	fmt.Fprintf(b, "#EXT-X-SERVER-CONTROL:CAN-BLOCK-RELOAD=YES,CAN-SKIP-UNTIL=%.1f,PART-HOLD-BACK=%.5f\n",
		x.skipUntil().Seconds(), 3*part)
	fmt.Fprintf(b, "#EXT-X-PART-INF:PART-TARGET=%.5f\n", part)
}

// listParts writes the parts of a segment, unless it is too old for that.
func (x *Writer) listParts(b *bytes.Buffer, t *track, number int) {
	for _, r := range t.recent {
		if r.number != number || r.end > 0 && r.end <= t.total-3*time.Duration(x.target)*time.Second {
			continue
		}
		for i, p := range r.list {
			fmt.Fprintf(b, "#EXT-X-PART:DURATION=%.5f,URI=%q", min(p.length, x.o.PartLength+slack/2).Seconds(), partFile(number, i))
			if p.key {
				b.WriteString(",INDEPENDENT=YES")
			}
			b.WriteByte('\n')
		}
	}
}

// listEdge writes what follows the last complete segment.
func (x *Writer) listEdge(b *bytes.Buffer, t *track) {
	if t.parts > 0 {
		if x.timed {
			fmt.Fprintf(b, "#EXT-X-PROGRAM-DATE-TIME:%s\n", x.date(t.queue[0].PTS))
		}
		x.listParts(b, t, t.number())
	}
	if h := x.hint(t); h != "" {
		fmt.Fprintf(b, "#EXT-X-PRELOAD-HINT:TYPE=PART,URI=%q\n", h)
	}
	for _, o := range x.tracks {
		if o == t || len(o.recent) == 0 {
			continue
		}
		r := o.recent[len(o.recent)-1]
		fmt.Fprintf(b, "#EXT-X-RENDITION-REPORT:URI=\"../%s/%s\",LAST-MSN=%d,LAST-PART=%d\n", o.Name, playlistFile, r.number, len(r.list)-1)
	}
}

// hint returns the name of the next part, or nothing if it is not clear whether
// that starts a segment.
func (x *Writer) hint(t *track) string {
	half := tolerance
	if !t.Stream.Video() && len(t.queue) > 0 {
		half = max(half, t.queue[0].Duration/2)
	}
	if t.length+half < x.o.SegmentLength-tolerance {
		return partFile(t.number(), t.parts)
	}
	// Most often all segments have the same length.
	if n := len(t.segments); n > 0 && (t.segments[n-1].length-t.length).Abs() <= tolerance {
		return partFile(t.number()+1, 0)
	}
	return ""
}

// publish stores the playlist of a track, and answers the requests that wait.
func (m *Memory) publish(name string, data []byte, e *edge) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.files[name] = data
	if m.edges == nil {
		m.edges = map[string]*edge{}
	}
	e.changed = make(chan struct{})
	dir := path.Dir(name)
	old := m.edges[dir]
	m.edges[dir] = e
	if old != nil {
		close(old.changed)
	}
}

// has reports if the playlist has a segment, or a part of it if that is not -1.
func (e *edge) has(segment, part int) bool {
	if e.ended || segment < e.open-1 || segment == e.open-1 && part < e.before {
		return true
	}
	if segment == e.open-1 {
		segment, part = e.open, 0 // after the last part comes the next segment
	}
	return segment == e.open && part >= 0 && part < e.parts
}

// wait returns a file of a track with parts once it exists, how long caches may
// keep it if that is known, and the status of the response.
func (m *Memory) wait(e *edge, name string, r *http.Request) ([]byte, time.Duration, int) {
	segment, part, skip := -1, -1, false
	list := path.Base(name) == playlistFile
	if list {
		q := r.URL.Query()
		for _, v := range []struct {
			key string
			to  *int
		}{{"_HLS_msn", &segment}, {"_HLS_part", &part}} {
			if s := q.Get(v.key); s != "" {
				n, err := strconv.ParseUint(s, 10, 31)
				if err != nil {
					return nil, 0, http.StatusBadRequest
				}
				*v.to = int(n)
			}
		}
		if part >= 0 && segment < 0 {
			return nil, 0, http.StatusBadRequest
		}
		skip = q.Get("_HLS_skip") == "YES" || q.Get("_HLS_skip") == "v2"
	}
	timeout := time.NewTimer(e.timeout)
	defer timeout.Stop()
	for first := true; ; first = false {
		m.mu.RLock()
		data, ok := m.files[name]
		e = m.edges[path.Dir(name)]
		m.mu.RUnlock()
		switch {
		case !list && ok:
			return data, 0, http.StatusOK
		case !list && e.hint != name:
			return nil, 0, http.StatusNotFound
		case list && (segment < 0 || e.has(segment, part)):
			if skip && e.delta != nil {
				data = e.delta
			}
			if segment >= 0 {
				return data, 2 * e.timeout, http.StatusOK
			}
			return data, 0, http.StatusOK
		case list && first && (segment > e.open+1+min(e.parts, 1) || segment == e.open && part >= e.parts+e.limit):
			return nil, 0, http.StatusBadRequest
		}
		select {
		case <-e.changed:
		case <-timeout.C:
			return nil, 0, http.StatusServiceUnavailable
		case <-r.Context().Done():
			return nil, 0, http.StatusServiceUnavailable
		}
	}
}
