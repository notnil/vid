package av1

import "math/bits"

// newSequence returns the header for streams of the encoder.
func newSequence(w, h int) *seqHeader {
	return &seqHeader{
		wBits: bits.Len(uint(w - 1)), hBits: bits.Len(uint(h - 1)), maxW: w, maxH: h,
		filterIntra: true, intraEdge: true, warped: true,
		orderHint: true, orderHintBits: 7, jointComp: true, refMVs: true,
		cdef: true, restoration: true,
		bitDepth: 8, pri: 2, trc: 2, mtrx: 2, subX: 1, subY: 1,
	}
}

// levels are the limits of the levels of the standard: samples in a picture,
// its sides, and samples in a second.
var levels = [...]struct {
	index, area, w, h int
	rate              float64
}{
	{0, 147456, 2048, 1152, 4423680}, {1, 278784, 2816, 1584, 8363520},
	{4, 665856, 4352, 2448, 19975680}, {5, 1065024, 5504, 3096, 31950720},
	{8, 2359296, 6144, 3456, 70778880}, {9, 2359296, 6144, 3456, 141557760},
	{12, 8912896, 8192, 4352, 267386880}, {13, 8912896, 8192, 4352, 534773760},
	{14, 8912896, 8192, 4352, 1069547520}, {16, 35651584, 16384, 8704, 1069547520},
	{17, 35651584, 16384, 8704, 2139095040}, {18, 35651584, 16384, 8704, 4278190080},
}

func levelFor(w, h int, rate float64) int {
	for _, l := range levels {
		if w*h <= l.area && w <= l.w && h <= l.h && float64(w*h)*rate <= l.rate {
			return l.index
		}
	}
	return 31 // no limits
}

// write is the counterpart of parseSeqHeader, for what newSequence sets.
func (h *seqHeader) write(level int) []byte {
	w := &bitWriter{}
	w.uint(h.profile, 3)
	w.flag(false) // more than one picture
	w.flag(false) // a full header
	w.flag(false) // no times
	w.flag(false)
	w.uint(0, 5) // one operating point
	w.uint(0, 12)
	w.uint(level, 5)
	if level > 7 {
		w.uint(0, 1)
	}
	w.uint(max(h.wBits, 1)-1, 4)
	w.uint(max(h.hBits, 1)-1, 4)
	w.uint(h.maxW-1, max(h.wBits, 1))
	w.uint(h.maxH-1, max(h.hBits, 1))
	w.flag(false) // no numbers for frames
	w.flag(h.sb128)
	w.flag(h.filterIntra)
	w.flag(h.intraEdge)
	w.flag(h.interIntra)
	w.flag(h.masked)
	w.flag(h.warped)
	w.flag(h.dualFilter)
	w.flag(h.orderHint)
	w.flag(h.jointComp)
	w.flag(h.refMVs)
	w.flag(false)
	w.uint(h.screenContent, 1)
	w.uint(h.orderHintBits-1, 3)
	w.flag(h.superRes)
	w.flag(h.cdef)
	w.flag(h.restoration)
	w.flag(false) // 8 bits
	w.flag(h.mono)
	w.flag(false) // no colors
	w.flag(h.fullRange)
	w.uint(0, 2) // where samples of chroma are
	w.flag(h.separateUV)
	w.flag(h.filmGrain)
	w.finish()
	return w.b
}

// config returns the configuration record that files have.
func (h *seqHeader) config(level int) []byte {
	return appendUnit([]byte{0x81, byte(h.profile<<5 | level), 1<<3 | 1<<2, 0}, obuSequence, h.write(level))
}

// setTiles divides a frame into the smallest number of tiles that is allowed,
// times 1<<more columns.
func (h *frameHeader) setTiles(more int) {
	sbw, sbh := (h.w+63)>>6, (h.h+63)>>6
	minCols := tileLog2(64, sbw)
	h.log2Cols = min(minCols+more, tileLog2(1, min(sbw, 64)))
	h.log2Rows = max(max(tileLog2(4096*2304>>12, sbw*sbh), minCols)-h.log2Cols, 0)
	starts := func(n, log int) (s []int) {
		size := 1 + (n-1)>>log
		for x := 0; x < n; x += size {
			s = append(s, x)
		}
		return append(s, n)
	}
	h.colStart, h.rowStart = starts(sbw, h.log2Cols), starts(sbh, h.log2Rows)
	h.tileCols, h.tileRows = len(h.colStart)-1, len(h.rowStart)-1
	h.tileSizeBytes = 4
}

// write is the counterpart of parseHeader, for what the encoder uses. pairs
// tells if skip mode is possible.
func (h *frameHeader) write(w *bitWriter, s *seqHeader, pairs bool) {
	w.flag(false) // a new frame
	w.uint(h.typ, 2)
	if !w.flag(h.show) {
		w.flag(true) // it can be shown later
	}
	if h.typ != frameKey || !h.show {
		w.flag(h.resilient)
	}
	w.flag(h.noCDFUpdate)
	w.flag(false) // the size is that of the sequence
	w.uint(h.hint, s.orderHintBits)
	if !h.resilient && !h.intra {
		w.uint(h.primary, 3)
	}
	if h.typ != frameKey || !h.show {
		w.uint(h.refresh, 8)
	}
	if h.intra {
		w.flag(false) // it is shown at its size
	} else {
		w.flag(false) // all references follow
		for _, n := range h.refs {
			w.uint(n, 3)
		}
		w.flag(false)
		w.flag(h.fineMV)
		if !w.flag(h.filter == filterSwitchable) {
			w.uint(h.filter, 2)
		}
		w.flag(h.switchMotion)
		w.flag(h.refMVs)
	}
	if !h.noCDFUpdate {
		w.flag(!h.saveCDF)
	}

	sbw, sbh := (h.w+63)>>6, (h.h+63)>>6
	w.flag(true) // tiles of one size
	count := func(least, n, most int) {
		for ; least < most; least++ {
			if !w.flag(least < n) {
				break
			}
		}
	}
	minCols := tileLog2(64, sbw)
	count(minCols, h.log2Cols, tileLog2(1, min(sbw, 64)))
	count(max(max(tileLog2(4096*2304>>12, sbw*sbh), minCols)-h.log2Cols, 0), h.log2Rows, tileLog2(1, min(sbh, 64)))
	if h.log2Cols+h.log2Rows > 0 {
		w.uint(h.contextTile, h.log2Cols+h.log2Rows)
		w.uint(h.tileSizeBytes-1, 2)
	}

	w.uint(h.qidx, 8)
	w.delta(h.qd[0][0], 7)
	w.delta(h.qd[1][0], 7)
	w.delta(h.qd[1][1], 7)
	w.flag(false) // no matrices
	if w.flag(h.segEnabled) {
		if h.primary != noPrimary {
			w.flag(h.segUpdate)
			w.flag(h.segTemporal)
			w.flag(true) // new values
		}
		for i := range h.seg {
			// The last segment with a value, if only zero, ends the list.
			v := h.seg[i].deltaQ
			if w.flag(v != 0 || i == h.segLast) {
				w.uint(v&(1<<9-1), 9)
			}
			w.uint(0, 7)
		}
	}
	w.flag(false) // no changes of the quantizer between superblocks
	w.uint(h.lfLevel[0], 6)
	w.uint(h.lfLevel[1], 6)
	if h.lfLevel[0]|h.lfLevel[1] != 0 {
		w.uint(h.lfLevel[2], 6)
		w.uint(h.lfLevel[3], 6)
	}
	w.uint(h.sharpness, 3)
	w.flag(false) // all blocks have the same level
	w.uint(h.cdefDamping-3, 2)
	w.uint(h.cdefBits, 2)
	for i := range 1 << h.cdefBits {
		w.uint(h.cdefY[i], 6)
		w.uint(h.cdefUV[i], 6)
	}
	for _, t := range h.lrType {
		w.uint(t, 2)
	}
	if h.lrType != [3]int{} {
		if w.flag(h.lrUnit[0] > 6) {
			w.flag(h.lrUnit[0] > 7)
		}
		if h.lrType[1]|h.lrType[2] != 0 {
			w.flag(h.lrUnit[1] < h.lrUnit[0])
		}
	}
	w.flag(h.txSwitchable)
	if !h.intra {
		w.flag(h.compound)
		if pairs {
			w.flag(h.skipMode)
		}
		if !h.resilient {
			w.flag(h.warped)
		}
	}
	w.flag(h.reducedTx)
	if !h.intra {
		for range h.global {
			w.flag(false)
		}
	}
}
