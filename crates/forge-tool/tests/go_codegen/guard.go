// Command guard runs the kernels on slices that start right after, and end
// right before, a page no access is allowed to: a read or a write outside the
// slice crashes.
package main

import (
	"fmt"
	"syscall"
	"unsafe"

	"example.com/forgecodegen/k"
)

func fenced(size int) []byte {
	page := syscall.Getpagesize()
	pages := (size+page-1)/page + 1
	mem, err := syscall.Mmap(-1, 0, (pages+2)*page, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		panic(err)
	}
	if err := syscall.Mprotect(mem[:page], syscall.PROT_NONE); err != nil {
		panic(err)
	}
	if err := syscall.Mprotect(mem[(pages+1)*page:], syscall.PROT_NONE); err != nil {
		panic(err)
	}
	return mem[page : (pages+1)*page]
}

func view[T any](b []byte, n int) []T {
	var zero T
	size := int(unsafe.Sizeof(zero))
	if n == 0 {
		return []T{}
	}
	return unsafe.Slice((*T)(unsafe.Pointer(&b[0])), len(b)/size)[:n]
}

func main() {
	buf, out := fenced(4100*8), fenced(4100*8)
	for i := range buf {
		buf[i] = byte(i*7 + i>>8)
	}
	total := uint64(0)
	for n := 0; n <= 4100; n++ {
		if n > 70 && n%61 != 0 && n != 4095 && n != 4096 && n != 4097 {
			continue
		}
		for _, end := range []bool{false, true} {
			at := func(size int) []byte {
				if end {
					return buf[len(buf)-n*size:]
				}
				return buf
			}
			u32, u64, u8 := view[uint32](at(4), n), view[uint64](at(8), n), view[uint8](at(1), n)
			i32, i64 := view[int32](at(4), n), view[int64](at(8), n)
			total += uint64(k.SumU32(u32)) + k.SumU64(u64) + uint64(k.SumU8(u8)) + uint64(k.XorU8(u8)) + k.OrU64(u64)
			total += uint64(k.AndU32(u32)) + k.SumWide(u32) + uint64(k.SumI32(i32)) + uint64(k.Dot(u32, u32))
			total += uint64(k.DotI32(i32, i32)) + k.DotU64(u64, u64) + uint64(k.DotN(i64, i64, n))
			total += uint64(k.MinI32(i32)) + k.MaxU64(u64) + uint64(k.MaxU8(u8)) + uint64(k.MaxI16(view[int16](at(2), n)))
			total += uint64(k.CountU8(u8, 3)+k.CountU64(u64, 3)+k.CountRange(u8, 3, 9)) + uint64(k.CountNot(i32, 3, 0))
			total += uint64(k.CountAbove(view[float64](at(8), n), 1))
			to := func(size int) []byte {
				if end {
					return out[len(out)-n*size:]
				}
				return out
			}
			o8, o32, o64 := view[uint8](to(1), n), view[uint32](to(4), n), view[uint64](to(8), n)
			k.AddU8(o8, u8, u8)
			k.XorU8s(o8, 9)
			total += uint64(k.SumU8(o8))
			k.MulAdd(o32, u32, 5, 7)
			k.Whiten(o32, 3)
			total += uint64(k.SumU32(o32))
			k.AndNot(o64, u64, o64)
			total += k.SumU64(o64)
			f64, g64 := view[float64](at(8), n), view[float64](to(8), n)
			k.ScaleF64(g64, f64, 2, 1)
			k.SaxpyF64(3, f64, g64)
			k.ClampF64(g64, -1e9, 1e9)
			for _, v := range g64 {
				if v == v { // The bits of a NaN of two are not Go's to say.
					total += uint64(int64(v))
				}
			}
		}
	}
	fmt.Println("guard pages untouched", total)
}
