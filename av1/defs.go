package av1

import "math/bits"

// Transform sizes, named by width and height.
const (
	tx4x4 = iota
	tx8x8
	tx16x16
	tx32x32
	tx64x64
	rtx4x8
	rtx8x4
	rtx8x16
	rtx16x8
	rtx16x32
	rtx32x16
	rtx32x64
	rtx64x32
	rtx4x16
	rtx16x4
	rtx8x32
	rtx32x8
	rtx16x64
	rtx64x16
	nRectTxSizes
	nTxSizes = tx64x64 + 1
)

// Block levels, from the 128x128 superblock down.
const (
	bl128x128 = iota
	bl64x64
	bl32x32
	bl16x16
	bl8x8
	nBlLevels
)

// Transform types, named vertical first.
const (
	dctDct = iota
	adstDct
	dctAdst
	adstAdst
	flipadstDct
	dctFlipadst
	flipadstFlipadst
	adstFlipadst
	flipadstAdst
	idtx
	vDct
	hDct
	vAdst
	hAdst
	vFlipadst
	hFlipadst
	nTxTypes
	whtWht         = nTxTypes
	nTxTypesPlusLl = nTxTypes + 1
)

const (
	txClass2d = iota
	txClassH
	txClassV
)

// Intra prediction modes.
const (
	dcPred = iota
	vertPred
	horPred
	diagDownLeftPred
	diagDownRightPred
	vertRightPred
	horDownPred
	horUpPred
	vertLeftPred
	smoothPred
	smoothVPred
	smoothHPred
	paethPred
	nIntraPredModes
	cflPred           = nIntraPredModes
	filterPred        = nIntraPredModes
	nUvIntraPredModes = nIntraPredModes + 1
)

const (
	partitionNone = iota
	partitionH
	partitionV
	partitionSplit
	partitionTTopSplit
	partitionTBottomSplit
	partitionTLeftSplit
	partitionTRightSplit
	partitionH4
	partitionV4
	nPartitions
	nSub8x8Partitions = partitionTTopSplit
)

// Block sizes.
const (
	bs128x128 = iota
	bs128x64
	bs64x128
	bs64x64
	bs64x32
	bs64x16
	bs32x64
	bs32x32
	bs32x16
	bs32x8
	bs16x64
	bs16x32
	bs16x16
	bs16x8
	bs16x4
	bs8x32
	bs8x16
	bs8x8
	bs8x4
	bs4x16
	bs4x8
	bs4x4
	nBsSizes
)

// Loop restoration types as the frame header codes them.
const (
	restoreNone = iota
	restoreSwitchable
	restoreWiener
	restoreSgrproj
)

const maxSegments = 8

// Chroma layouts, in the order the size tables use.
const (
	layout400 = iota
	layout420
	layout422
	layout444
)

// txInfo describes a transform size: its sides in units of four samples, their
// logarithms, the next size down and its coefficient context class.
type txInfo struct {
	w, h, lw, lh, min, max, sub, ctx uint8
}

var txDims = [nRectTxSizes]txInfo{
	tx4x4:    {1, 1, 0, 0, 0, 0, tx4x4, 0},
	tx8x8:    {2, 2, 1, 1, 1, 1, tx4x4, 1},
	tx16x16:  {4, 4, 2, 2, 2, 2, tx8x8, 2},
	tx32x32:  {8, 8, 3, 3, 3, 3, tx16x16, 3},
	tx64x64:  {16, 16, 4, 4, 4, 4, tx32x32, 4},
	rtx4x8:   {1, 2, 0, 1, 0, 1, tx4x4, 1},
	rtx8x4:   {2, 1, 1, 0, 0, 1, tx4x4, 1},
	rtx8x16:  {2, 4, 1, 2, 1, 2, tx8x8, 2},
	rtx16x8:  {4, 2, 2, 1, 1, 2, tx8x8, 2},
	rtx16x32: {4, 8, 2, 3, 2, 3, tx16x16, 3},
	rtx32x16: {8, 4, 3, 2, 2, 3, tx16x16, 3},
	rtx32x64: {8, 16, 3, 4, 3, 4, tx32x32, 4},
	rtx64x32: {16, 8, 4, 3, 3, 4, tx32x32, 4},
	rtx4x16:  {1, 4, 0, 2, 0, 2, rtx4x8, 1},
	rtx16x4:  {4, 1, 2, 0, 0, 2, rtx8x4, 1},
	rtx8x32:  {2, 8, 1, 3, 1, 3, rtx8x16, 2},
	rtx32x8:  {8, 2, 3, 1, 1, 3, rtx16x8, 2},
	rtx16x64: {4, 16, 2, 4, 2, 4, rtx16x32, 3},
	rtx64x16: {16, 4, 4, 2, 2, 4, rtx32x16, 3},
}

var scans [nRectTxSizes][]uint16

// loCtxOff gives, for each scan position of a two-dimensional transform, the
// part of the coefficient context that depends only on the position.
var loCtxOff [nRectTxSizes][]uint8

func init() {
	scans = [nRectTxSizes][]uint16{
		tx4x4: scan4x4[:], tx8x8: scan8x8[:], tx16x16: scan16x16[:], tx32x32: scan32x32[:],
		tx64x64: scan32x32[:], rtx4x8: scan4x8[:], rtx8x4: scan8x4[:], rtx8x16: scan8x16[:],
		rtx16x8: scan16x8[:], rtx16x32: scan16x32[:], rtx32x16: scan32x16[:],
		rtx32x64: scan32x32[:], rtx64x32: scan32x32[:], rtx4x16: scan4x16[:],
		rtx16x4: scan16x4[:], rtx8x32: scan8x32[:], rtx32x8: scan32x8[:],
		rtx16x64: scan16x32[:], rtx64x16: scan32x16[:],
	}
	for tx, scan := range scans {
		shift := min(int(txDims[tx].lh), 3) + 2
		shape := 0
		if tx >= rtx4x8 {
			shape = 1 + tx&1
		}
		t := make([]uint8, len(scan))
		for i, rc := range scan {
			x, y := int(rc)>>shift, int(rc)&(1<<shift-1)
			t[i] = loCtxOffsets[shape][min(y, 4)][min(x, 4)]
		}
		loCtxOff[tx] = t
	}
}

func log2(v uint32) int { return bits.Len32(v) - 1 }

func b2i(v bool) int {
	if v {
		return 1
	}
	return 0
}

func clip(v, lo, hi int) int { return min(max(v, lo), hi) }

func abs(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

func fill[T any](s []T, v T) {
	for i := range s {
		s[i] = v
	}
}
