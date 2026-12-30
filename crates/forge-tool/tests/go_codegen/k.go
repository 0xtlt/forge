// Package k holds the kernels Forge accelerates, and changed ones it must not.
package k

import "math/bits"

//go:noinline
func Mix(a, b uint64) uint64 { return (a*b + b) ^ a<<7 ^ a>>3 }

//go:noinline
func Shifts(a uint64, s uint) uint64 { return a<<s | a>>(64-s) }

//go:noinline
func Sar(a int64, s uint8) int64 { return a>>s + int64(uint32(a)<<(s&31)) }

//go:noinline
func Rot(a uint32, s int) uint32 { return bits.RotateLeft32(a, s) * 0x9e3779b9 }

//go:noinline
func SumU32(x []uint32) uint32 {
	var a uint32
	for _, v := range x {
		a += v
	}
	return a
}

//go:noinline
func SumU64(x []uint64) uint64 {
	var a uint64
	for i := 0; i < len(x); i++ {
		a += x[i]
	}
	return a
}

//go:noinline
func SumI32(x []int32) int32 {
	var a int32 = -5
	for _, v := range x {
		a += v
	}
	return a
}

//go:noinline
func SumU8(x []uint8) uint8 {
	var a uint8
	for _, v := range x {
		a += v
	}
	return a
}

//go:noinline
func SumWide(x []uint32) uint64 {
	var a uint64
	for _, v := range x {
		a += uint64(v)
	}
	return a
}

//go:noinline
func XorU8(x []uint8) uint8 {
	var a uint8
	for _, v := range x {
		a ^= v
	}
	return a
}

//go:noinline
func OrU64(x []uint64) uint64 {
	var a uint64
	for _, v := range x {
		a |= v
	}
	return a
}

//go:noinline
func AndU32(x []uint32) uint32 {
	a := ^uint32(0)
	for _, v := range x {
		a &= v
	}
	return a
}

//go:noinline
func Dot(a, b []uint32) uint32 {
	var acc uint32
	for i := range a {
		acc += a[i] * b[i]
	}
	return acc
}

//go:noinline
func DotI32(a, b []int32) int32 {
	var acc int32
	for i := range a {
		acc += a[i] * b[i]
	}
	return acc
}

//go:noinline
func DotU64(a, b []uint64) uint64 {
	var acc uint64
	for i := range a {
		acc += a[i] * b[i]
	}
	return acc
}

//go:noinline
func DotN(a, b []int64, n int) int64 {
	var acc int64
	for i := 0; i < n; i++ {
		acc += a[i] * b[i]
	}
	return acc
}

// Changed shapes: Forge must leave each to Go.

var Seen int

//go:noinline
func SumPlusOne(x []uint32) uint32 {
	var a uint32
	for _, v := range x {
		a += v + 1
	}
	return a
}

//go:noinline
func SumSide(x []uint32) uint32 {
	var a uint32
	for _, v := range x {
		a += v
		Seen++
	}
	return a
}

//go:noinline
func SumStore(x []uint32) uint32 {
	var a uint32
	for i, v := range x {
		a += v
		x[i] = a
	}
	return a
}

//go:noinline
func SumStride(x []uint32) uint32 {
	var a uint32
	for i := 0; i < len(x); i += 2 {
		a += x[i]
	}
	return a
}

//go:noinline
func SumSub(x []uint32) uint32 {
	var a uint32
	for _, v := range x {
		a -= v
	}
	return a
}

//go:noinline
func SumNext(x []uint32) uint32 {
	var a uint32
	for i := 0; i+1 < len(x); i++ {
		a += x[i+1]
	}
	return a
}

//go:noinline
func helper(v uint32) uint32 { return v*3 + 1 }

//go:noinline
func SumCall(x []uint32) uint32 {
	var a uint32
	for _, v := range x {
		a += helper(v)
	}
	return a
}
