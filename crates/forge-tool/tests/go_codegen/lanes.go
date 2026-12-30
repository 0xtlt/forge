package k

import (
	"math"
	"math/bits"
)

// Minima and maxima.

//go:noinline
func MinI8(x []int8) int8 {
	m := int8(1<<7 - 1)
	for _, v := range x {
		if v < m {
			m = v
		}
	}
	return m
}

//go:noinline
func MaxI8(x []int8) int8 {
	m := int8(-1 << 7)
	for _, v := range x {
		m = max(m, v)
	}
	return m
}

//go:noinline
func MinU8(x []uint8) uint8 {
	m := ^uint8(0)
	for _, v := range x {
		if v < m {
			m = v
		}
	}
	return m
}

//go:noinline
func MaxU8(x []uint8) uint8 {
	m := uint8(0)
	for _, v := range x {
		m = max(m, v)
	}
	return m
}

//go:noinline
func MinI16(x []int16) int16 {
	m := int16(1<<15 - 1)
	for _, v := range x {
		if v < m {
			m = v
		}
	}
	return m
}

//go:noinline
func MaxI16(x []int16) int16 {
	m := int16(-1 << 15)
	for _, v := range x {
		m = max(m, v)
	}
	return m
}

//go:noinline
func MinU16(x []uint16) uint16 {
	m := ^uint16(0)
	for _, v := range x {
		if v < m {
			m = v
		}
	}
	return m
}

//go:noinline
func MaxU16(x []uint16) uint16 {
	m := uint16(0)
	for _, v := range x {
		m = max(m, v)
	}
	return m
}

//go:noinline
func MinI32(x []int32) int32 {
	m := int32(1<<31 - 1)
	for _, v := range x {
		if v < m {
			m = v
		}
	}
	return m
}

//go:noinline
func MaxI32(x []int32) int32 {
	m := int32(-1 << 31)
	for _, v := range x {
		m = max(m, v)
	}
	return m
}

//go:noinline
func MinU32(x []uint32) uint32 {
	m := ^uint32(0)
	for _, v := range x {
		if v < m {
			m = v
		}
	}
	return m
}

//go:noinline
func MaxU32(x []uint32) uint32 {
	m := uint32(0)
	for _, v := range x {
		m = max(m, v)
	}
	return m
}

//go:noinline
func MinI64(x []int64) int64 {
	m := int64(1<<63 - 1)
	for _, v := range x {
		if v < m {
			m = v
		}
	}
	return m
}

//go:noinline
func MaxI64(x []int64) int64 {
	m := int64(-1 << 63)
	for _, v := range x {
		m = max(m, v)
	}
	return m
}

//go:noinline
func MinU64(x []uint64) uint64 {
	m := ^uint64(0)
	for _, v := range x {
		if v < m {
			m = v
		}
	}
	return m
}

//go:noinline
func MaxU64(x []uint64) uint64 {
	m := uint64(0)
	for _, v := range x {
		m = max(m, v)
	}
	return m
}

//go:noinline
func MinFirst(x []int32) int32 {
	m := x[0]
	for _, v := range x {
		if v < m {
			m = v
		}
	}
	return m
}

//go:noinline
func MaxFrom(x []uint16, m uint16) uint16 {
	for i := 0; i < len(x); i++ {
		if x[i] >= m {
			m = x[i]
		}
	}
	return m
}

//go:noinline
func MaxMixed(x, y []uint32) uint32 {
	var m uint32
	y = y[:len(x)]
	for i := range x {
		m = max(m, x[i]^y[i])
	}
	return m
}

// Counts.

//go:noinline
func CountU8(x []uint8, t uint8) int {
	n := 0
	for _, v := range x {
		if v == t {
			n++
		}
	}
	return n
}

//go:noinline
func CountU16(x []uint16, t uint16) int {
	n := 0
	for _, v := range x {
		if v == t {
			n++
		}
	}
	return n
}

//go:noinline
func CountU32(x []uint32, t uint32) int {
	n := 0
	for _, v := range x {
		if v == t {
			n++
		}
	}
	return n
}

//go:noinline
func CountU64(x []uint64, t uint64) int {
	n := 0
	for _, v := range x {
		if v == t {
			n++
		}
	}
	return n
}

//go:noinline
func CountRange(x []byte, lo, hi byte) int {
	n := 0
	for _, v := range x {
		if v >= lo && v <= hi {
			n++
		}
	}
	return n
}

//go:noinline
func CountNot(x []int32, t int32, n uint32) uint32 {
	for _, v := range x {
		if v != t {
			n++
		}
	}
	return n
}

//go:noinline
func CountSame(x, y []uint64) int {
	n := 0
	y = y[:len(x)]
	for i, v := range x {
		if v == y[i] {
			n++
		}
	}
	return n
}

//go:noinline
func CountAbove(x []float64, t float64) int {
	n := 0
	for _, v := range x {
		if v > t {
			n++
		}
	}
	return n
}

// CountUnlike counts with !=, which a NaN meets: Go's != is "unordered or
// not equal".
//
//go:noinline
func CountUnlike(x []float64, t float64) int {
	n := 0
	for _, v := range x {
		if v != t {
			n++
		}
	}
	return n
}

//go:noinline
func CountNewlines(x []byte) int32 {
	var n int32
	for i := range x {
		if x[i] == '\n' || x[i] == '\r' {
			n++
		}
	}
	return n
}

//go:noinline
func CountOutside(x []int16, lo, hi int16) int {
	n := 0
	for _, v := range x {
		if !(v >= lo && v <= hi || v == 7) {
			n++
		}
	}
	return n
}

// Maps of integers.

//go:noinline
func XorU8s(x []uint8, k uint8) {
	for i := range x {
		x[i] ^= k
	}
}

//go:noinline
func AddU8(dst, a, b []uint8) {
	for i := range dst {
		dst[i] = a[i] + b[i]
	}
}

//go:noinline
func XorU16(x []uint16, k uint16) {
	for i := range x {
		x[i] ^= k
	}
}

//go:noinline
func AddU16(dst, a, b []uint16) {
	for i := range dst {
		dst[i] = a[i] + b[i]
	}
}

//go:noinline
func XorU32(x []uint32, k uint32) {
	for i := range x {
		x[i] ^= k
	}
}

//go:noinline
func AddU32(dst, a, b []uint32) {
	for i := range dst {
		dst[i] = a[i] + b[i]
	}
}

//go:noinline
func XorU64(x []uint64, k uint64) {
	for i := range x {
		x[i] ^= k
	}
}

//go:noinline
func AddU64(dst, a, b []uint64) {
	for i := range dst {
		dst[i] = a[i] + b[i]
	}
}

//go:noinline
func SubInto(dst, a []int64) {
	for i, v := range a {
		dst[i] -= v
	}
}

//go:noinline
func AndNot(dst, a, b []uint64) {
	a, b = a[:len(dst)], b[:len(dst)]
	for i := range dst {
		dst[i] = a[i] &^ b[i]
	}
}

//go:noinline
func MulAdd(dst, a []uint32, k, c uint32) {
	for i, v := range a {
		dst[i] = v*k + c
	}
}

//go:noinline
func Whiten(x []uint32, k uint32) {
	for i, v := range x {
		v ^= v >> 13
		v = bits.RotateLeft32(v+k, 7)
		x[i] = ^v ^ v<<5
	}
}

//go:noinline
func ClampI32(x []int32, lo, hi int32) {
	for i, v := range x {
		if v < lo {
			v = lo
		}
		if v > hi {
			v = hi
		}
		x[i] = v
	}
}

//go:noinline
func ClampU8(dst, x []uint8, lo, hi uint8) {
	for i, v := range x {
		dst[i] = min(max(v, lo), hi)
	}
}

//go:noinline
func Pick(dst, a, b []int64) {
	for i := range dst {
		if a[i] < b[i] {
			dst[i] = a[i] - b[i]
		} else {
			dst[i] = -a[i]
		}
	}
}

//go:noinline
func First(dst, a []uint32, n int) {
	for i := 0; i < n; i++ {
		dst[i] = a[i] | 1
	}
}

// Maps of floats.

//go:noinline
func SaxpyF64(a float64, x, y []float64) {
	for i := range y {
		y[i] = a*x[i] + y[i]
	}
}

//go:noinline
func ScaleF64(dst, src []float64, k, b float64) {
	for i := range src {
		dst[i] = src[i]*k + b
	}
}

//go:noinline
func ClampF64(x []float64, lo, hi float64) {
	for i, v := range x {
		if v < lo {
			v = lo
		}
		if v > hi {
			v = hi
		}
		x[i] = v
	}
}

//go:noinline
func ResidualF64(dst, a, b []float64, k float64) {
	for i := range dst {
		dst[i] = b[i] - k*a[i]
	}
}

//go:noinline
func SaxpyF32(a float32, x, y []float32) {
	for i := range y {
		y[i] = a*x[i] + y[i]
	}
}

//go:noinline
func ScaleF32(dst, src []float32, k, b float32) {
	for i := range src {
		dst[i] = src[i]*k + b
	}
}

//go:noinline
func ClampF32(x []float32, lo, hi float32) {
	for i, v := range x {
		if v < lo {
			v = lo
		}
		if v > hi {
			v = hi
		}
		x[i] = v
	}
}

//go:noinline
func ResidualF32(dst, a, b []float32, k float32) {
	for i := range dst {
		dst[i] = b[i] - k*a[i]
	}
}

//go:noinline
func Normalize(x []float64, mean, dev float64) {
	for i := range x {
		x[i] = (x[i] - mean) / dev
	}
}

//go:noinline
func RoundedSaxpy(a float64, x, y []float64) {
	for i := range y {
		y[i] = float64(a*x[i]) + y[i]
	}
}

//go:noinline
func ProductLess(dst, a, b []float64, c float64) {
	for i := range dst {
		dst[i] = a[i]*b[i] - c
	}
}

//go:noinline
func Hypot(dst, a []float64) {
	for i, v := range a {
		dst[i] = math.Sqrt(math.Abs(v) + 1)
	}
}

func clamped(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

//go:noinline
func ClampInlined(dst, a []float64, lo, hi float64) {
	for i, v := range a {
		dst[i] = clamped(v, lo, hi)
	}
}

//go:noinline
func KeepUnlike(dst, a []float32, c float32) {
	for i, v := range a {
		w := float32(1)
		if v != c {
			w = v
		}
		dst[i] = w
	}
}

//go:noinline
func Negate(x []float32) {
	for i, v := range x {
		x[i] = -v
	}
}

//go:noinline
func Relu(x []float32) {
	for i, v := range x {
		if !(v > 0) {
			x[i] = 0
		} else {
			x[i] = v
		}
	}
}

//go:noinline
func ClampBuiltin(x []float64, lo, hi float64) {
	for i, v := range x {
		x[i] = min(max(v, lo), hi)
	}
}

// Loops whose body knows how long the slice is, or that start with an element
// they do not reduce as it is: a long one is not the sum of its parts.

//go:noinline
func Flip(x []int) {
	for i, v := range x {
		x[i] = len(x) - v
	}
}

//go:noinline
func Below(x []int) (n int) {
	for _, v := range x {
		if v < len(x) {
			n++
		}
	}
	return
}

//go:noinline
func CountFromLen(x []int32, t int32) int {
	n := len(x)
	for _, v := range x {
		if v == t {
			n++
		}
	}
	return n
}

//go:noinline
func MinFrom(x, y []int32) int32 {
	m := y[0]
	for _, v := range x {
		if v < m {
			m = v
		}
	}
	return m
}

//go:noinline
func MaxByteFromFirst(x []int32) int32 {
	m := x[0]
	for _, v := range x {
		if v&0xff > m {
			m = v & 0xff
		}
	}
	return m
}

// Changed shapes: Forge must leave each to Go.

//go:noinline
func SumF64(x []float64) float64 {
	var s float64
	for _, v := range x {
		s += v
	}
	return s
}

//go:noinline
func DotF32(x, y []float32) float32 {
	var s float32
	for i, v := range x {
		s += v * y[i]
	}
	return s
}

//go:noinline
func MinF64(x []float64) float64 {
	m := math.Inf(1)
	for _, v := range x {
		m = min(m, v)
	}
	return m
}

//go:noinline
func Blend(dst, a, b []float64, t float64) {
	for i := range dst {
		dst[i] = a[i]*t + b[i]*(1-t)
	}
}

//go:noinline
func Shifted(x []uint32) {
	for i := 0; i+1 < len(x); i++ {
		x[i] = x[i+1] ^ 1
	}
}

//go:noinline
func SomeStores(x []int32) {
	for i, v := range x {
		if v < 0 {
			x[i] = -v
		}
	}
}

//go:noinline
func TwoStores(x, y []uint32) {
	for i, v := range x {
		x[i] = y[i] + 1
		y[i] = v + 1
	}
}

//go:noinline
func Copy(dst, a []uint32) {
	for i, v := range a {
		dst[i] = v
	}
}

//go:noinline
func Fill(dst []uint32, v uint32) {
	for i := range dst {
		dst[i] = v * 3
	}
}

//go:noinline
func CountBits(x []uint64) int {
	n := 0
	for _, v := range x {
		n += bits.OnesCount64(v)
	}
	return n
}

//go:noinline
func CountTwice(x []byte, t byte) int {
	n := 0
	for _, v := range x {
		if v == t {
			n += 2
		}
	}
	return n
}

//go:noinline
func MinIndex(x []int32) int {
	m := 0
	for i, v := range x {
		if v < x[m] {
			m = i
		}
	}
	return m
}

//go:noinline
func ShiftBy(x []uint32, s uint) {
	for i := range x {
		x[i] <<= s
	}
}

//go:noinline
func Widen(dst []uint32, a []uint16) {
	for i, v := range a {
		dst[i] = uint32(v) + 1
	}
}

//go:noinline
func MulU64(x []uint64, k uint64) {
	for i := range x {
		x[i] *= k
	}
}

//go:noinline
func Reverse(x []uint32) {
	for i := len(x) - 1; i >= 0; i-- {
		x[i] ^= 5
	}
}
