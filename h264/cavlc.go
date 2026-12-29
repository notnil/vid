package h264

import "math/bits"

// Lookup tables for the variable length codes, made from the code tables.
var (
	// tokens is indexed by the number of leading zeros and the three bits
	// after the first one. Entries are length<<8 | total<<2 | trailing ones.
	tokens      [3][16 * 8]uint16
	tokensDC    [256]uint16
	tokensDC422 [1 << 13]uint16
	// Zeros by the next bits: value<<4 | length.
	zeros      [15][512]uint8
	zerosDC    [3][8]uint8
	zerosDC422 [7][32]uint8
	runs       [7][8]uint8
)

func init() {
	for t := range tokens {
		for total := range 17 {
			for ones := range min(total, 3) + 1 {
				n := int(tokenLen[t][total][ones])
				code := uint32(tokenBits[t][total][ones]) << (32 - n)
				lz := bits.LeadingZeros32(code)
				rest := n - lz - 1
				if rest > 3 || code == 0 {
					panic("h264: token code")
				}
				from := code << (lz + 1) >> 29
				for i := range 1 << (3 - rest) {
					tokens[t][lz*8+int(from)+i] = uint16(n<<8 | total<<2 | ones)
				}
			}
		}
	}
	spread := func(put func(i int), bits, n, code int) {
		if n > 0 {
			for i := range 1 << (bits - n) {
				put(code<<(bits-n) | i)
			}
		}
	}
	for total := range 5 {
		for ones := range min(total, 3) + 1 {
			n := int(tokenLenDC[total][ones])
			spread(func(i int) { tokensDC[i] = uint16(n<<8 | total<<2 | ones) }, 8, n, int(tokenBitsDC[total][ones]))
		}
	}
	for total := range 9 {
		for ones := range min(total, 3) + 1 {
			n := int(tokenLenDC422[total][ones])
			spread(func(i int) { tokensDC422[i] = uint16(n<<8 | total<<2 | ones) }, 13, n, int(tokenBitsDC422[total][ones]))
		}
	}
	for t := range zeros {
		for v := range 16 - t {
			n := int(zerosLen[t][v])
			spread(func(i int) { zeros[t][i] = uint8(v<<4 | n) }, 9, n, int(zerosBits[t][v]))
		}
	}
	for t := range zerosDC {
		for v := range 4 - t {
			n := int(zerosLenDC[t][v])
			spread(func(i int) { zerosDC[t][i] = uint8(v<<4 | n) }, 3, n, int(zerosBitsDC[t][v]))
		}
	}
	for t := range zerosDC422 {
		for v := range 8 - t {
			n := int(zerosLenDC422[t][v])
			spread(func(i int) { zerosDC422[t][i] = uint8(v<<4 | n) }, 5, n, int(zerosBitsDC422[t][v]))
		}
	}
	for t := range runs {
		for v := range min(t+2, 7) {
			n := int(runLen[t][v])
			spread(func(i int) { runs[t][i] = uint8(v<<4 | n) }, 3, n, int(runBits[t][v]))
		}
	}
}

// Contexts of coeff_token for the DC coefficients of chroma.
const (
	tokenDC    = -1
	tokenDC422 = -2
)

// residual decodes one block; see cabac.residual. Context is nC of the
// standard. It returns -1 if the data is broken.
func (r *bitReader) residual(out []int32, scan []uint8, quant []int32, shift uint, context int) int {
	v := r.peek()
	var token uint16
	switch {
	case context == tokenDC:
		token = tokensDC[v>>24]
	case context == tokenDC422:
		token = tokensDC422[v>>19]
	case context >= 8:
		t := v >> 26
		if t == 3 {
			token = 6 << 8
		} else {
			token = uint16(6<<8 | (t>>2+1)<<2 | t&3)
		}
	default:
		lz := bits.LeadingZeros32(v)
		if lz > 15 {
			return -1
		}
		token = tokens[min(uint(context)/2, 2)][lz<<3|int(v<<(lz+1)>>29)]
	}
	if token == 0 {
		return -1
	}
	r.pos += int(token >> 8)
	total, ones := int(token>>2&63), int(token&3)
	if total == 0 {
		return 0
	}
	if total > len(scan) || ones > total {
		return -1
	}
	var levels [16]int32
	v = r.peek()
	for i := range ones {
		levels[i] = 1 - 2*int32(v>>31)
		v <<= 1
	}
	r.pos += ones
	length := 0
	if total > 10 && ones < 3 {
		length = 1
	}
	for i := ones; i < total; i++ {
		v := r.peek()
		prefix := bits.LeadingZeros32(v)
		if prefix > 25 {
			return -1
		}
		r.pos += prefix + 1
		size := length
		if prefix == 14 && length == 0 {
			size = 4
		} else if prefix >= 15 {
			size = prefix - 3
		}
		code := int32(min(prefix, 15) << length)
		if size > 0 {
			code += int32(r.bits(size))
		}
		if prefix >= 15 && length == 0 {
			code += 15
		}
		if prefix >= 16 {
			code += 1<<(prefix-3) - 4096
		}
		if i == ones && ones < 3 {
			code += 2
		}
		level := (code + 2) >> 1
		if code&1 != 0 {
			level = (-code - 1) >> 1
		}
		levels[i&15] = level
		if length == 0 {
			length = 1
		}
		if max(level, -level) > 3<<(length-1) && length < 6 {
			length++
		}
	}
	left := 0
	if total < len(scan) {
		v := r.peek()
		var e uint8
		switch context {
		case tokenDC:
			e = zerosDC[total-1][v>>29]
		case tokenDC422:
			e = zerosDC422[total-1][v>>27]
		default:
			e = zeros[total-1][v>>23]
		}
		if e == 0 {
			return -1
		}
		r.pos += int(e & 15)
		left = int(e >> 4)
	}
	at := left + total - 1
	if at >= len(scan) {
		return -1
	}
	for i := range total {
		p := int(scan[at])
		if quant != nil {
			out[p] = (levels[i&15]*quant[p] + 1<<(shift-1)) >> shift
		} else {
			out[p] = levels[i&15]
		}
		at--
		if left > 0 && i < total-1 {
			v := r.peek()
			run := 0
			if left > 6 && v>>29 == 0 {
				run = bits.LeadingZeros32(v) + 4
				r.pos += run - 3
			} else {
				e := runs[min(left, 7)-1][v>>29]
				r.pos += int(e & 15)
				run = int(e >> 4)
			}
			if left -= run; left < 0 {
				return -1
			}
			at -= run
		}
	}
	return total
}
