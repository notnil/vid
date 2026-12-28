package vid

import (
	"image"
	"image/color"
)

// YCbCr16 is an image of Y'CbCr samples with more than eight bits.
type YCbCr16 struct {
	Y, Cb, Cr      []uint16
	YStride        int
	CStride        int
	SubsampleRatio image.YCbCrSubsampleRatio
	Rect           image.Rectangle

	// Depth is the number of bits in use, counted from the lowest.
	Depth int

	// Mono is set if there is no color; Cb and Cr are nil then.
	Mono bool
}

func (m *YCbCr16) ColorModel() color.Model { return color.RGBA64Model }

func (m *YCbCr16) Bounds() image.Rectangle { return m.Rect }

// YOffset is the index in Y of the sample at x, y.
func (m *YCbCr16) YOffset(x, y int) int {
	return (y-m.Rect.Min.Y)*m.YStride + x - m.Rect.Min.X
}

// COffset is the index in Cb and Cr of the sample at x, y.
func (m *YCbCr16) COffset(x, y int) int {
	c := image.YCbCr{CStride: m.CStride, SubsampleRatio: m.SubsampleRatio, Rect: m.Rect}
	return c.COffset(x, y)
}

// At converts with the BT.601 matrix and full range, as image.YCbCr does.
func (m *YCbCr16) At(x, y int) color.Color {
	if !(image.Point{X: x, Y: y}).In(m.Rect) {
		return color.RGBA64{}
	}
	top := int64(1)<<m.Depth - 1
	scale := func(v int64) uint16 { return uint16(min(max(v>>16, 0), top) * 65535 / top) }
	l := int64(m.Y[m.YOffset(x, y)])<<16 + 1<<15
	if m.Mono {
		return color.RGBA64{scale(l), scale(l), scale(l), 65535}
	}
	o := m.COffset(x, y)
	b, r := int64(m.Cb[o])-1<<(m.Depth-1), int64(m.Cr[o])-1<<(m.Depth-1)
	return color.RGBA64{scale(l + 91881*r), scale(l - 22554*b - 46802*r), scale(l + 116130*b), 65535}
}
