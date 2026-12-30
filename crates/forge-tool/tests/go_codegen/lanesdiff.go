// Command lanes prints a digest of what every kernel of k/lanes.go returns
// and writes, over many lengths, offsets and overlaps: the output of a stock
// build and of a Forge build must be the same.
package main

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"unsafe"

	"example.com/forgecodegen/k"
)

const (
	dense   = 4100   // every length up to it is run
	longest = 100001 // the most of far
	margin  = 16     // elements around each array, which nothing may write
)

// far is lengths around the multiples of the 4096 elements one call runs.
var far = []int{5000, 8191, 8192, 8193, 8200, 12287, 12288, 12289, 16384, 20000, longest}

var state uint64 = 0x9e3779b97f4a7c15

func next() uint64 {
	state ^= state << 13
	state ^= state >> 7
	state ^= state << 17
	return state
}

type number interface {
	~int | ~int8 | ~uint8 | ~int16 | ~uint16 | ~int32 | ~uint32 | ~int64 | ~uint64 | ~float32 | ~float64
}

// digest mixes the bits of the elements, whatever their type.
func digest[T number](x []T) uint64 {
	h := uint64(len(x))
	if len(x) == 0 {
		return h
	}
	b := unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), len(x)*int(unsafe.Sizeof(x[0])))
	for ; len(b) >= 8; b = b[8:] {
		h = (h ^ *(*uint64)(unsafe.Pointer(&b[0]))) * 0x9e3779b97f4a7c15
		h ^= h >> 29
	}
	for _, c := range b {
		h = (h ^ uint64(c)) * 0x9e3779b97f4a7c15
		h ^= h >> 29
	}
	return h
}

// Numbers of every kind: zeros, infinities, denormals, the largest and, when
// nans is set, NaNs with payloads. Only one operand of an operation is a NaN:
// which payload two give is up to Go's register allocation.
func float64s(nans bool) []float64 {
	x := make([]float64, longest+2*margin)
	for i := range x {
		r := next()
		switch r >> 60 {
		case 0:
			x[i] = math.Float64frombits(r << 63)
		case 1:
			x[i] = math.Float64frombits(0x7ff<<52 | r<<63)
		case 2:
			x[i] = math.Float64frombits(r<<63 | r>>20&0xffff)
		case 3:
			x[i] = math.MaxFloat64 * (1 - 2*float64(r&1))
		case 4:
			x[i] = 1 + float64(r&0xff)*0x1p-52
		case 5:
			if nans {
				x[i] = math.Float64frombits(0x7ff8<<48 | r<<63 | r>>16&0xffffff)
			}
		default:
			x[i] = float64(int64(r<<8)>>8) * 0x1p-40
		}
	}
	return x
}

func float32s(nans bool) []float32 {
	x := make([]float32, longest+2*margin)
	for i, v := range float64s(nans) {
		switch {
		case v != v:
			x[i] = math.Float32frombits(0x7fc00000 | uint32(math.Float64bits(v)&0xffff))
		case math.Abs(v) < 1e-300 && v != 0:
			x[i] = math.Float32frombits(uint32(math.Float64bits(v) & 0xffff))
		default:
			x[i] = float32(v)
		}
	}
	return x
}

func ints[T number]() []T {
	x := make([]T, longest+2*margin)
	for i := range x {
		r := next()
		v := r >> 8
		if r&0xff < 40 {
			v &= 3 // Some equal elements.
		}
		x[i] = *(*T)(unsafe.Pointer(&v))
	}
	return x
}

type kernel struct {
	name string
	run  func(n, off int) uint64
}

var kernels []kernel

func reduces[T, R number](name string, x []T, f func(x []T) R) {
	kernels = append(kernels, kernel{name, func(n, off int) uint64 { return digest([]R{f(x[off : off+n])}) }})
}

func reduces2[T, R number](name string, x, y []T, f func(x, y []T) R) {
	kernels = append(kernels, kernel{name, func(n, off int) uint64 { return digest([]R{f(x[off:off+n], y[margin-off:margin-off+n])}) }})
}

// maps runs f, which writes its first argument, on a copy of x, of which it
// may write n elements.
func maps[T number](name string, x []T, f func(dst []T, off int)) {
	buf := make([]T, len(x))
	kernels = append(kernels, kernel{name, func(n, off int) uint64 {
		all := buf[:n+2*margin]
		copy(all, x)
		f(all[margin:margin+n], off)
		return digest(all)
	}})
}

func maps2[T number](name string, x, a []T, f func(dst, a []T)) {
	maps(name, x, func(dst []T, off int) { f(dst, a[off:off+len(dst)]) })
}

func maps3[T number](name string, x, a, b []T, f func(dst, a, b []T)) {
	maps(name, x, func(dst []T, off int) { f(dst, a[off:off+len(dst)], b[margin-off:margin-off+len(dst)]) })
	// The array written is also one of those read.
	maps(name+"=", x, func(dst []T, off int) { f(dst, dst, b[margin-off:margin-off+len(dst)]) })
	maps(name+"==", x, func(dst []T, off int) { f(dst, a[off:off+len(dst)], dst) })
}

func define() {
	i8, u8, i16, u16 := ints[int8](), ints[uint8](), ints[int16](), ints[uint16]()
	i32, u32, i64, u64 := ints[int32](), ints[uint32](), ints[int64](), ints[uint64]()
	v8, v16, v32, v64, w64, w32 := ints[uint8](), ints[uint16](), ints[uint32](), ints[uint64](), ints[int64](), ints[int32]()
	f64, g64, f32, g32 := float64s(true), float64s(false), float32s(true), float32s(false)
	h64, h32 := float64s(false), float32s(false)

	reduces("MinI8", i8, k.MinI8)
	reduces("MaxI8", i8, k.MaxI8)
	reduces("MinU8", u8, k.MinU8)
	reduces("MaxU8", u8, k.MaxU8)
	reduces("MinI16", i16, k.MinI16)
	reduces("MaxI16", i16, k.MaxI16)
	reduces("MinU16", u16, k.MinU16)
	reduces("MaxU16", u16, k.MaxU16)
	reduces("MinI32", i32, k.MinI32)
	reduces("MaxI32", i32, k.MaxI32)
	reduces("MinU32", u32, k.MinU32)
	reduces("MaxU32", u32, k.MaxU32)
	reduces("MinI64", i64, k.MinI64)
	reduces("MaxI64", i64, k.MaxI64)
	reduces("MinU64", u64, k.MinU64)
	reduces("MaxU64", u64, k.MaxU64)
	reduces("MinFirst", i32, func(x []int32) int32 {
		if len(x) == 0 {
			return 0
		}
		return k.MinFirst(x)
	})
	reduces("MaxFrom", u16, func(x []uint16) uint16 { return k.MaxFrom(x, 60000) })
	reduces2("MaxMixed", u32, v32, k.MaxMixed)
	reduces("CountU8", u8, func(x []uint8) int { return k.CountU8(x, 1) })
	reduces("CountU16", u16, func(x []uint16) int { return k.CountU16(x, 2) })
	reduces("CountU32", u32, func(x []uint32) int { return k.CountU32(x, 3) })
	reduces("CountU64", u64, func(x []uint64) int { return k.CountU64(x, 0) })
	reduces("CountRange", u8, func(x []uint8) int { return k.CountRange(x, 2, 200) })
	reduces("CountOutside", i16, func(x []int16) int { return k.CountOutside(x, 0, 30000) })
	reduces("CountNot", i32, func(x []int32) uint32 { return k.CountNot(x, 1, math.MaxUint32-5) })
	reduces2("CountSame", u64, v64, k.CountSame)
	reduces("CountAbove", f64, func(x []float64) int { return k.CountAbove(x, 1) })
	// Zeros of both signs, which are equal, infinities and NaNs.
	reduces("CountUnlike", f64, func(x []float64) int { return k.CountUnlike(x, 0) })
	reduces("CountUnlikeNaN", f64, func(x []float64) int { return k.CountUnlike(x, math.NaN()) })
	reduces("CountNewlines", u8, k.CountNewlines)
	ones := []byte(strings.Repeat("\n", longest+2*margin))
	reduces("CountNewlines!", ones, k.CountNewlines)

	maps("XorU8s", u8, func(x []uint8, off int) { k.XorU8s(x, uint8(off*37+1)) })
	maps("XorU16", u16, func(x []uint16, off int) { k.XorU16(x, uint16(off*4099+1)) })
	maps("XorU32", u32, func(x []uint32, off int) { k.XorU32(x, uint32(off)*0x9e3779b9+1) })
	maps("XorU64", u64, func(x []uint64, off int) { k.XorU64(x, uint64(off)*0x9e3779b97f4a7c15+1) })
	maps3("AddU8", u8, v8, u8, k.AddU8)
	maps3("AddU16", u16, v16, u16, k.AddU16)
	maps3("AddU32", u32, v32, u32, k.AddU32)
	maps3("AddU64", u64, v64, u64, k.AddU64)
	maps2("SubInto", i64, w64, k.SubInto)
	maps3("AndNot", u64, v64, u64, k.AndNot)
	maps2("MulAdd", u32, v32, func(dst, a []uint32) { k.MulAdd(dst, a, 2654435761, 12345) })
	maps("Whiten", u32, func(x []uint32, off int) { k.Whiten(x, uint32(off)) })
	maps("ClampI32", i32, func(x []int32, off int) { k.ClampI32(x, -1000-int32(off), 1<<20) })
	maps2("ClampU8", u8, v8, func(dst, a []uint8) { k.ClampU8(dst, a, 10, 200) })
	maps3("Pick", i64, w64, i64, k.Pick)
	maps("First", v32, func(x []uint32, off int) { k.First(x, u32[off:], len(x)-len(x)/9) })

	maps2("SaxpyF64", g64, f64, func(y, x []float64) { k.SaxpyF64(1.1, x, y) })
	maps2("SaxpyF32", g32, f32, func(y, x []float32) { k.SaxpyF32(-0.7, x, y) })
	maps("SaxpyF64=", f64, func(y []float64, _ int) { k.SaxpyF64(0x1p-1040, y, y) })
	maps2("ScaleF64", g64, f64, func(dst, a []float64) { k.ScaleF64(dst, a, 3.3, -0.1) })
	maps2("ScaleF32", g32, f32, func(dst, a []float32) { k.ScaleF32(dst, a, 1e-30, 2.5) })
	maps("ClampF64", f64, func(x []float64, _ int) { k.ClampF64(x, -1000.5, math.Copysign(0, -1)) })
	maps("ClampF32", f32, func(x []float32, _ int) { k.ClampF32(x, 0, 1) })
	maps3("ResidualF64", g64, f64, h64, func(dst, a, b []float64) { k.ResidualF64(dst, a, b, 1.7) })
	maps3("ResidualF32", g32, f32, h32, func(dst, a, b []float32) { k.ResidualF32(dst, a, b, 1.7) })
	maps("Normalize", f64, func(x []float64, _ int) { k.Normalize(x, 12.5, -3) })
	maps2("RoundedSaxpy", g64, f64, func(y, x []float64) { k.RoundedSaxpy(1.1, x, y) })
	maps3("ProductLess", g64, f64, h64, func(dst, a, b []float64) { k.ProductLess(dst, a, b, 0.3) })
	maps2("Hypot", g64, f64, k.Hypot)
	maps2("ClampInlined", g64, f64, func(dst, a []float64) { k.ClampInlined(dst, a, -2, 3) })
	maps2("KeepUnlike", g32, f32, func(dst, a []float32) { k.KeepUnlike(dst, a, 0) })
	maps2("KeepUnlikeNaN", g32, f32, func(dst, a []float32) { k.KeepUnlike(dst, a, float32(math.NaN())) })
	maps("Negate", f32, func(x []float32, _ int) { k.Negate(x) })
	maps("Relu", f32, func(x []float32, _ int) { k.Relu(x) })
	maps("ClampBuiltin", f64, func(x []float64, _ int) { k.ClampBuiltin(x, math.Copysign(0, -1), 1e6) })

	// Numbers around the lengths, so that what a loop makes of its length shows.
	near, least, first, large := make([]int, longest+2*margin), ints[int32](), ints[int32](), ints[int32]()
	for i := range near {
		near[i] = int(next() % 20000)
		least[i] &= math.MaxInt32
		large[i] &= 0xffff
		first[i] = -1
		if i < 2*margin { // Where a slice may start.
			first[i], large[i] = math.MaxInt32, large[i]&0xff
		}
	}
	maps("Flip", near, func(x []int, _ int) { k.Flip(x) })
	reduces("Below", near, k.Below)
	reduces("CountFromLen", i32, func(x []int32) int { return k.CountFromLen(x, 1) })
	reduces2("MinFrom", least, first, func(x, y []int32) int32 {
		if len(x) == 0 {
			return 0
		}
		return k.MinFrom(x, y)
	})
	reduces("MaxByteFromFirst", large, func(x []int32) int32 {
		if len(x) == 0 {
			return 0
		}
		return k.MaxByteFromFirst(x)
	})

	reduces("SumF64", g64, k.SumF64)
	reduces2("DotF32", g32, h32, k.DotF32)
	reduces("MinF64", g64, k.MinF64)
	maps3("Blend", g64, f64, h64, func(dst, a, b []float64) { k.Blend(dst, a, b, 0.25) })
	maps("Shifted", u32, func(x []uint32, _ int) { k.Shifted(x) })
	maps("SomeStores", w32, func(x []int32, _ int) { k.SomeStores(x) })
	maps2("TwoStores", u32, append([]uint32(nil), v32...), k.TwoStores)
	maps2("Copy", u32, v32, k.Copy)
	maps("Fill", u32, func(x []uint32, off int) { k.Fill(x, uint32(off)) })
	reduces("CountBits", u64, k.CountBits)
	reduces("CountTwice", u8, func(x []uint8) int { return k.CountTwice(x, 1) })
	reduces("MinIndex", i32, func(x []int32) int {
		if len(x) == 0 {
			return 0
		}
		return k.MinIndex(x)
	})
	maps("ShiftBy", u32, func(x []uint32, off int) { k.ShiftBy(x, uint(off)) })
	maps("Widen", u32, func(x []uint32, off int) { k.Widen(x, u16[off:off+len(x)]) })
	maps("MulU64", u64, func(x []uint64, off int) { k.MulU64(x, uint64(off)*0x9e3779b97f4a7c15) })
	maps("Reverse", u32, func(x []uint32, _ int) { k.Reverse(x) })
}

// shifted runs f with its output at every small distance from its input, in
// bytes: Go's loop reads what it wrote when they overlap.
func shifted[T number](w *bufio.Writer, name string, x []T, f func(dst, a []T)) {
	var zero T
	size := int(unsafe.Sizeof(zero))
	const room = 160
	buf := make([]T, longest+2*room)
	for _, n := range []int{1, 7, 8, 9, 16, 31, 64, 100, 333, 4096, 4097, 9001} {
		h := uint64(0)
		at := func(by int) []T { return unsafe.Slice((*T)(unsafe.Add(unsafe.Pointer(&buf[0]), by)), n) }
		for d := -room * size; d <= room*size; d++ {
			if d%size != 0 && (d > 3*size || d < -3*size) || n > 1000 && d > 80*size {
				continue
			}
			copy(buf[:n+2*room], x)
			f(at(room*size+d), at(room*size))
			h = h*31 + digest(buf[:n+2*room])
		}
		// Right before and right after.
		for _, d := range []int{-n, 1 - n, -1 - n, n, n - 1, n + 1} {
			if room+d < 0 || room+d+n > 2*(n+room) {
				continue
			}
			copy(buf[:2*(n+room)], x)
			f(at((room+d)*size), at(room*size))
			h = h*31 + digest(buf[:2*(n+room)])
		}
		fmt.Fprintf(w, "overlap %s %d %x\n", name, n, h)
	}
}

// panics runs f, whose second slice is shorter than the first says: Go's
// bounds checks fail, after the elements before were written.
func panics[T number](w *bufio.Writer, name string, x []T, f func(x []T)) {
	buf := append([]T(nil), x...)
	defer func() { fmt.Fprintf(w, "recovered: %s: %v %x\n", name, recover(), digest(buf)) }()
	f(buf)
	fmt.Fprintln(w, name, "did not panic")
}

func main() {
	w := bufio.NewWriterSize(os.Stdout, 1<<20)
	defer w.Flush()
	define()
	if len(os.Args) > 1 { // The kernels to run, and no more.
		var some []kernel
		for _, t := range kernels {
			if slices.Contains(os.Args[1:], strings.TrimRight(t.name, "=!")) {
				some = append(some, t)
			}
		}
		kernels = some
	}
	lengths := far
	for n := dense; n >= 0; n-- {
		lengths = append(lengths, n)
	}
	for _, t := range kernels {
		for _, n := range lengths {
			h := t.run(n, n%margin)
			if n <= 130 {
				for off := 0; off < margin; off++ {
					h = h*31 + t.run(n, off)
				}
			}
			fmt.Fprintf(w, "%s %d %x\n", t.name, n, h)
		}
	}
	f64, f32, u32, u8, u64 := float64s(false), float32s(false), ints[uint32](), ints[uint8](), ints[uint64]()
	shifted(w, "MulAdd", u32, func(dst, a []uint32) { k.MulAdd(dst, a, 3, 1) })
	shifted(w, "AddU8", u8, func(dst, a []uint8) { k.AddU8(dst, a, a) })
	shifted(w, "AddU64", u64, func(dst, a []uint64) { k.AddU64(dst, dst, a) })
	shifted(w, "SaxpyF64", f64, func(y, x []float64) { k.SaxpyF64(0.5, x, y) })
	shifted(w, "ScaleF32", f32, func(dst, a []float32) { k.ScaleF32(dst, a, 0.5, 1) })
	shifted(w, "ClampU8", u8, func(dst, a []uint8) { k.ClampU8(dst, a, 3, 99) })
	panics(w, "MulAdd", u32, func(x []uint32) { k.MulAdd(x[:500], x[1000:2000], 3, 1) })
	panics(w, "AddU32", u32, func(x []uint32) { k.AddU32(x[:1000], x[1000:1999], x[2000:3000]) })
	panics(w, "AddU32", u32, func(x []uint32) { k.AddU32(x[:1000], x[1000:2000], x[2000:2008]) })
	panics(w, "AndNot", u64, func(x []uint64) { k.AndNot(x[:1000], x[1000:2000], x[2000:2500:2500]) })
	panics(w, "SaxpyF64", f64, func(x []float64) { k.SaxpyF64(2, x[3000:3063], x[:64]) })
	panics(w, "MaxMixed", u32, func(x []uint32) { k.MaxMixed(x[:64], x[100:163:163]) })
	panics(w, "First", u32, func(x []uint32) { k.First(x[:100], x[200:300], 101) })
	panics(w, "First", u32, func(x []uint32) { k.First(x[:9000], x[9000:], 9001) })
	panics(w, "AddU32", u32, func(x []uint32) { k.AddU32(x[:9000], x[9000:18000], x[10000:18999:18999]) })
	panics(w, "AndNot", u64, func(x []uint64) { k.AndNot(x[:9000], x[9000:17192:17192], x[10000:19000]) })
	panics(w, "MaxMixed", u32, func(x []uint32) { k.MaxMixed(x[:8192], x[100:8291:8291]) })
	panics(w, "MinFirst", u32, func(x []uint32) { k.MinFirst(nil) })
}
