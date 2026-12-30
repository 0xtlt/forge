// Command diff prints the results of every kernel over many inputs: the
// output of a stock build and of a Forge build must be the same.
package main

import (
	"bufio"
	"fmt"
	"os"

	"example.com/forgecodegen/k"
)

var state uint64 = 0x9e3779b97f4a7c15

func next() uint64 {
	state ^= state << 13
	state ^= state >> 7
	state ^= state << 17
	return state
}

func main() {
	w := bufio.NewWriter(os.Stdout)
	defer w.Flush()
	lengths := []int{0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 257, 1000, 1023, 1024, 4095, 4096, 4097, 4100, 9000}
	for n := 0; n <= 4100; n += 37 {
		lengths = append(lengths, n)
	}
	const pad = 4
	u32 := make([]uint32, 9000+pad)
	u32b := make([]uint32, 9000+pad)
	i32 := make([]int32, 9000+pad)
	i32b := make([]int32, 9000+pad)
	u64 := make([]uint64, 9000+pad)
	u64b := make([]uint64, 9000+pad)
	i64 := make([]int64, 9000+pad)
	i64b := make([]int64, 9000+pad)
	u8 := make([]uint8, 9000+pad)
	for i := range u32 {
		r := next()
		u32[i], u32b[i] = uint32(r), uint32(r>>32)
		i32[i], i32b[i] = int32(r), int32(r>>32)
		u64[i], u64b[i] = r, next()
		i64[i], i64b[i] = int64(r), int64(next())
		u8[i] = uint8(r >> 11)
	}
	// Wrapping values: the largest and the smallest.
	for i := 0; i < 300; i++ {
		u32[i], i32[i], u64[i], u8[i], i64[i] = ^uint32(0), -1<<31, ^uint64(0), 255, -1<<63
	}
	for _, n := range lengths {
		for off := 0; off < pad; off++ {
			a32, b32 := u32[off:off+n], u32b[pad-off:pad-off+n]
			s32, t32 := i32[off:off+n], i32b[pad-off:pad-off+n]
			a64, b64 := u64[off:off+n], u64b[pad-off:pad-off+n]
			c64, d64 := i64[off:off+n], i64b[pad-off:pad-off+n]
			a8 := u8[off : off+n]
			fmt.Fprintln(w, n, off, k.SumU32(a32), k.SumU64(a64), k.SumI32(s32), k.SumU8(a8), k.SumWide(a32),
				k.XorU8(a8), k.OrU64(a64), k.AndU32(a32), k.Dot(a32, b32), k.DotI32(s32, t32), k.DotU64(a64, b64),
				k.DotN(c64, d64, n), k.DotN(c64, d64, n/2), k.SumPlusOne(a32), k.SumSide(a32), k.SumStride(a32),
				k.SumSub(a32), k.SumNext(a32), k.SumCall(a32))
			// Capacity beyond the length is never read either: a sub-slice
			// of a longer array sums its own elements only.
			fmt.Fprintln(w, k.SumU32(u32[off:off+n:off+n]), k.Dot(a32, u32b[:n+pad]))
		}
	}
	fmt.Fprintln(w, "nil", k.SumU32(nil), k.SumU64(nil), k.SumU8(nil), k.XorU8(nil), k.AndU32(nil), k.Dot(nil, nil), k.DotN(nil, nil, 0))
	st := append([]uint32(nil), u32[:5000]...)
	fmt.Fprintln(w, "store", k.SumStore(st), st[0], st[4999], k.Seen)
	for i := 0; i < 2000; i++ {
		a, b := next(), next()
		fmt.Fprintln(w, k.Mix(a, b), k.Shifts(a, uint(b%140)), k.Sar(int64(a), uint8(b)), k.Rot(uint32(a), int(int8(b))))
	}
	// A bound beyond a slice: the guards send it to Go, whose bounds check
	// panics. Dot and DotI32 have Forge's code, DotN is Go's alone.
	for _, dot := range []func() any{
		func() any { return k.Dot(u32[:100], u32b[:50]) },
		func() any { return k.DotI32(i32[:4096], i32b[:4095]) },
		func() any { return k.DotN(i64[:100], i64b[:50], 100) },
	} {
		func() {
			defer func() { fmt.Fprintln(w, "recovered:", recover()) }()
			fmt.Fprintln(w, dot())
		}()
	}
}
