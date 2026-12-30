// Command native calls a library of Rust and C through cgo, next to the
// kernels Forge compiles in Go, under the runtime's pressure: goroutines,
// callbacks into Go, collections, stacks that grow.
package main

/*
#include <stdint.h>
#include <stddef.h>
uint64_t native_digest(const uint64_t *, size_t);
void native_axpy(double, const double *, double *, size_t);
uint64_t native_each(uint64_t (*)(uintptr_t, uint64_t), uintptr_t, const uint64_t *, size_t);
uint8_t *native_histogram(const uint8_t *, size_t, size_t *);
void native_free(uint8_t *, size_t);
uint64_t goStep(uintptr_t, uint64_t);
*/
import "C"

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"runtime/cgo"
	"runtime/debug"
	"strings"
	"sync"
	"unsafe"

	"example.com/forgecodegen/k"
)

type step struct {
	calls int
	seen  []uint64
}

//export goStep
func goStep(context C.uintptr_t, v C.uint64_t) C.uint64_t {
	s := cgo.Handle(context).Value().(*step)
	s.calls++
	s.seen = append(s.seen, uint64(v)) // Go's heap, from a callback.
	if s.calls%64 == 0 {
		runtime.Gosched()
	}
	return v ^ 0xff
}

func digest(x []uint64) uint64 {
	h := uint64(len(x))
	for _, v := range x {
		h = (h ^ v) * 0x9e3779b97f4a7c15
		h ^= h >> 29
	}
	return h
}

func histogram(x []byte) string {
	var counts [256]int
	for _, b := range x {
		counts[b]++
	}
	var text strings.Builder
	for b, n := range counts {
		if n > 0 {
			fmt.Fprintf(&text, "%d:%d ", b, n)
		}
	}
	return text.String()
}

func check(what string, ok bool) {
	if !ok {
		fmt.Println("MISMATCH", what)
		os.Exit(1)
	}
}

// round does the same work in Go and in the library, on slices of its own.
func round(g, it int) uint64 {
	n := 1 + (g*131+it*37)%3000
	x, y, z := make([]float64, n), make([]float64, n), make([]float64, n)
	u, b := make([]uint64, n), make([]byte, n)
	for i := range x {
		v := uint64(i*g+it) * 0x9e3779b97f4a7c15
		x[i], y[i], u[i], b[i] = float64(v>>40)*0.25, float64(v&0xffff)-3, v, byte(v>>60)
	}
	copy(z, y)
	C.native_axpy(1.75, (*C.double)(&x[0]), (*C.double)(&y[0]), C.size_t(n))
	k.RoundedSaxpy(1.75, x, z)
	for i := range y {
		check("axpy", math.Float64bits(y[i]) == math.Float64bits(z[i]))
	}
	got := uint64(C.native_digest((*C.uint64_t)(&u[0]), C.size_t(n)))
	check("digest", got == digest(u))
	k.XorU64(u, 0xff)
	s := &step{}
	h := cgo.NewHandle(s)
	sum := uint64(C.native_each((*[0]byte)(C.goStep), C.uintptr_t(h), (*C.uint64_t)(&u[0]), C.size_t(n)))
	h.Delete()
	k.XorU64(u, 0xff)
	check("callbacks", s.calls == n && sum == k.SumU64(u) && digest(u) == got)
	var size C.size_t
	p := C.native_histogram((*C.uint8_t)(&b[0]), C.size_t(n), &size)
	text := string(unsafe.Slice((*byte)(p), int(size)))
	C.native_free(p, size)
	check("histogram", text == histogram(b))
	for v := range 16 {
		check("count", k.CountU8(b, byte(v)) == strings.Count(string(b), string([]byte{byte(v)})))
	}
	return got + sum
}

// deep calls the library from the bottom of a stack that has grown.
func deep(d int) uint64 {
	var pad [128]byte
	pad[d%128] = byte(d)
	if d == 0 {
		return round(3, 5)
	}
	return deep(d-1) + uint64(pad[d%128]) - uint64(byte(d))
}

func main() {
	debug.SetGCPercent(10)
	totals := make([]uint64, 16)
	var wg sync.WaitGroup
	for g := range totals {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for it := range 40 {
				totals[g] += round(g+1, it)
				if it%16 == 0 {
					runtime.GC()
				}
			}
		}()
	}
	wg.Wait()
	check("deep", deep(2000) == round(3, 5))
	// A bounds check that fails right after the library ran.
	func() {
		defer func() { fmt.Println("recovered:", recover()) }()
		x := make([]float64, 64)
		C.native_axpy(2, (*C.double)(&x[0]), (*C.double)(&x[0]), 64)
		k.SaxpyF64(2, x[:40], x)
	}()
	fmt.Printf("native ok %x\n", totals)
}
