//go:build goexperiment.simd && amd64 && !nosimd

package av1

import (
	"math/bits"
	"simd/archsimd"
	"unsafe"
)

// symbolLanes has constants for alphabets of n+1 symbols.
type symbolLanes struct {
	floor [16]uint16 // what each symbol gets at least
	used  [16]uint16 // all ones for the lanes with probabilities
	count [16]uint16 // 1 in the lane that counts
}

var lanesFor = func() (t [16]symbolLanes) {
	for n := range t {
		for i := range n {
			t[n].floor[i] = uint16(4 * (n - i))
			t[n].used[i] = 0xffff
		}
		t[n].count[n] = 1
	}
	return
}()

// symbolVector is symbolScalar for more than four symbols. Distributions have
// 8 words, or 16 if they do not fit.
func (s *symDecoder) symbolVector(cdf []uint16, n int) int {
	type x8 = archsimd.Uint16x8
	_ = cdf[n|7]
	p := unsafe.Pointer(&cdf[0])
	l := &lanesFor[n&15]
	c, r := uint32(s.dif>>48), s.rng>>8
	count := uint32(cdf[n])
	rate := 5 + count>>4
	half := archsimd.BroadcastUint16x8(32768)
	at, scale := archsimd.BroadcastUint16x8(uint16(c)), archsimd.BroadcastUint16x8(uint16(r<<8))
	speed := archsimd.BroadcastUint16x8(1 << (16 - rate&15))

	part := func(k uintptr) (q x8, past archsimd.Mask16x8) {
		q = archsimd.LoadUint16x8Array((*[8]uint16)(unsafe.Add(p, k)))
		v := q.ShiftAllRight(6).ShiftAllLeft(7).MulHigh(scale).Add(archsimd.LoadUint16x8Array((*[8]uint16)(unsafe.Add(unsafe.Pointer(&l.floor), k))))
		return q, v.Max(at).Equal(at)
	}
	adapt := func(k uintptr, q x8, past archsimd.Mask16x8) {
		m := past.ToInt16x8().ToBits()
		d := q.IfElse(past, half.Sub(q)).MulHigh(speed).And(archsimd.LoadUint16x8Array((*[8]uint16)(unsafe.Add(unsafe.Pointer(&l.used), k))))
		// Up before the symbol, down from there on.
		q = q.Add(d.Xor(m).Sub(m))
		if count < 32 {
			q = q.Add(archsimd.LoadUint16x8Array((*[8]uint16)(unsafe.Add(unsafe.Pointer(&l.count), k))))
		}
		q.StoreArray((*[8]uint16)(unsafe.Add(p, k)))
	}
	mask := func(m archsimd.Mask16x8) uint32 {
		return uint32(m.ToInt16x8().AsInt8x16().ToMask().ToBits())
	}

	q, past := part(0)
	found := mask(past)
	var q2 x8
	var past2 archsimd.Mask16x8
	if n > 7 {
		q2, past2 = part(16)
		found |= mask(past2) << 16
	}
	val := bits.TrailingZeros32(found) >> 1
	v := r*uint32(cdf[val]>>6)>>1 + 4*uint32(n-val)
	u := s.rng
	if val > 0 {
		u = r*uint32(cdf[val-1]>>6)>>1 + 4*uint32(n-val+1)
	}
	if !s.keep {
		adapt(0, q, past)
		if n > 7 {
			adapt(16, q2, past2)
		}
	}
	s.norm(s.dif-uint64(v)<<48, u-v)
	return val
}
