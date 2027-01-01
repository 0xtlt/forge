// Command checked compares the value of a packed load and the original Go
// source position of a nil pointer panic, including one far from offset zero.
package main

import (
	"fmt"
	"runtime"
	"strings"
)

//go:noinline
func ReadSmall(p *[4]uint16) uint32 {
	return uint32(p[0]) | uint32(p[1])<<16
}

//go:noinline
func ReadFar(p *[8192]byte) byte {
	return p[8191]
}

//go:noinline
func ReadAfterStore(p *[4]uint16, dst *uint16) uint16 {
	*dst = 41
	return p[0]
}

func check(f func()) {
	defer func() {
		x := recover()
		if x == nil {
			panic("expected nil pointer panic")
		}
		var pcs [16]uintptr
		frames := runtime.CallersFrames(pcs[:runtime.Callers(1, pcs[:])])
		for {
			frame, more := frames.Next()
			if strings.HasPrefix(frame.Function, "main.Read") {
				fmt.Printf("%s:%d %v\n", frame.Function, frame.Line, x)
				return
			}
			if !more {
				panic("missing caller")
			}
		}
	}()
	f()
}

func main() {
	var a [8192]byte
	a[8191] = 91
	var dst uint16
	check(func() { ReadSmall(nil) })
	check(func() { ReadFar(nil) })
	check(func() { ReadAfterStore(nil, &dst) })
	fmt.Println(dst, ReadFar(&a), ReadSmall(&[4]uint16{0xfafa, 0xface}))
}
