// Package sound reads the headers of audio frames in raw streams.
package sound

// Frame is what the header of an audio frame says.
type Frame struct {
	Head, Size     int // in bytes; the header is not part of a packet
	Samples        int
	Rate, Channels int
	Config         []byte
}

var rates = [16]int{96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350}

// ADTS reads the header of a frame of AAC.
func ADTS(b []byte) (f Frame, ok bool) {
	if len(b) < 7 || b[0] != 0xFF || b[1]&0xF6 != 0xF0 {
		return f, false
	}
	kind, rate, channels := b[2]>>6+1, b[2]>>2&15, b[2]&1<<2|b[3]>>6
	f = Frame{Head: 7, Size: int(b[3]&3)<<11 | int(b[4])<<3 | int(b[5]>>5), Samples: 1024 * (int(b[6]&3) + 1), Rate: rates[rate], Channels: int(channels)}
	if b[1]&1 == 0 {
		f.Head = 9
	}
	if channels == 7 {
		f.Channels = 8
	}
	// Channels can be described in the frame itself instead, which nobody does.
	// Several blocks in a frame are as rare, and MP4 files cannot have them.
	if f.Rate == 0 || channels == 0 || b[6]&3 != 0 || f.Size <= f.Head {
		return f, false
	}
	f.Config = []byte{kind<<3 | rate>>1, rate<<7 | channels<<3}
	return f, true
}

var bitrates = [2][3][16]int{
	{{0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448}, {0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384},
		{0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320}},
	{{0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256}, {0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160},
		{0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160}},
}

// MPEG reads the header of a frame of MPEG audio.
func MPEG(b []byte) (f Frame, ok bool) {
	if len(b) < 4 || b[0] != 0xFF || b[1]&0xE0 != 0xE0 {
		return f, false
	}
	version, layer, rate := b[1]>>3&3, 4-int(b[1]>>1&3), int(b[2]>>2&3)
	if version == 1 || layer == 4 || rate == 3 {
		return f, false
	}
	low := 0
	if version != 3 {
		low = 1
	}
	f.Rate = [3]int{44100, 48000, 32000}[rate] >> low
	if version == 0 {
		f.Rate >>= 1
	}
	bits := bitrates[low][layer-1][b[2]>>4] * 1000
	if bits == 0 {
		return f, false
	}
	pad := int(b[2] >> 1 & 1)
	switch {
	case layer == 1:
		f.Samples, f.Size = 384, (12*bits/f.Rate+pad)*4
	case layer == 3 && low == 1:
		f.Samples, f.Size = 576, 72*bits/f.Rate+pad
	default:
		f.Samples, f.Size = 1152, 144*bits/f.Rate+pad
	}
	f.Channels = 2
	if b[3]>>6 == 3 {
		f.Channels = 1
	}
	return f, true
}
