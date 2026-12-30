// Command hot spends its time in one kernel, and calls another one once. With
// an argument it writes a CPU profile of that to the file.
package main

import (
	"fmt"
	"os"
	"runtime/pprof"
	"time"

	"example.com/forgecodegen/k"
)

func main() {
	x := make([]uint32, 4096)
	for i := range x {
		x[i] = uint32(i) * 2654435761
	}
	total := k.Dot(x, x)
	if len(os.Args) > 1 {
		f, err := os.Create(os.Args[1])
		if err == nil {
			err = pprof.StartCPUProfile(f)
		}
		if err != nil {
			panic(err)
		}
		defer f.Close()
		defer pprof.StopCPUProfile()
		// A second, and at least about half of one at work on a busy machine.
		for start, n := time.Now(), 0; n < 500 || time.Since(start) < time.Second; n++ {
			for range 1000 {
				k.SumU32(x)
			}
		}
	}
	fmt.Println(total, k.SumU32(x))
}
