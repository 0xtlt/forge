// Command stress runs the kernels, and functions compiled whole, under the
// runtime's pressure: goroutines, channels, reflection, stacks that grow and
// move, heap pointers, panics, collections, and loops that must let others run.
package main

import (
	"fmt"
	"os"
	"reflect"
	"runtime"
	"runtime/debug"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"example.com/forgecodegen/k"
	"example.com/forgecodegen/w"
)

// wide is the elements of x in pairs.
func wide(x []uint32) []uint64 {
	if len(x) < 2 {
		return nil
	}
	return unsafe.Slice((*uint64)(unsafe.Pointer(&x[0])), len(x)/2)
}

// slowMax is MaxU32 from the end, a loop Forge leaves to Go.
func slowMax(x []uint32) uint32 {
	m := uint32(0)
	for i := len(x) - 1; i >= 0; i-- {
		m = max(m, x[i])
	}
	return m
}

type node struct {
	sum  uint32
	next *node
	data []uint32
}

var keep []*node

func check(what string, got, want uint32) {
	if got != want {
		fmt.Println("MISMATCH", what, got, want)
		os.Exit(1)
	}
}

// want has what the functions of w return when nothing disturbs them.
type want struct {
	crc   uint32
	walk  int
	best  *w.Rec
	count [256]uint32
	mixed [25]uint64
}

// whole is the input of the functions of w, and what they make of it.
type whole struct {
	bytes []byte
	list  *w.Node
	recs  []*w.Rec
	want  want
}

func newWhole() *whole {
	in := &whole{bytes: make([]byte, 150000)}
	for i := range in.bytes {
		in.bytes[i] = byte(i * i >> 3)
	}
	for i := range 20000 {
		in.list = &w.Node{Next: in.list, V: i}
		in.recs = append(in.recs, &w.Rec{Kind: uint8(i % 3), Score: float32(i * 7919 % 10007)})
	}
	in.want = in.run()
	return in
}

// run gives them memory of every kind: of the heap, and of this stack, which
// moves when it grows, and when a collection finds it too large. Their
// pointers into it must move with it.
func (in *whole) run() (out want) {
	var count [256]uint32
	var mixed [25]uint64
	w.Histogram(&count, in.bytes)
	for i := range 3 {
		mixed[i] ^= uint64(count[i])
		w.KeccakF(&mixed)
	}
	out.crc = w.CRC32(in.bytes)
	out.walk, _ = w.Walk(in.list)
	out.best, _ = w.Best(in.recs, 1)
	out.count, out.mixed = count, mixed
	return out
}

// deep runs them at the bottom of a stack of its own, at a depth of d.
func (in *whole) deep(d int) want {
	var pad [100]byte
	pad[d%100] = 1
	if d > 0 {
		out := in.deep(d - 1)
		out.crc += uint32(pad[(d+1)%100])
		return out
	}
	return in.run()
}

// panics has w fail next to frames of its own, whose defers then call it.
func (in *whole) panics(i int) (got want) {
	defer func() {
		if e := fmt.Sprint(recover()); e != "runtime error: index out of range [50] with length 50" {
			fmt.Println("MISMATCH panic", e)
			os.Exit(1)
		}
		got = in.run()
	}()
	var mixed [25]uint64
	w.KeccakF(&mixed)
	small := make([]int, 50)
	w.Fill(small, 50+i%2+1, 1)
	return
}

// shares checks that others run while busy does, on one processor, for as long
// as it lasts: they get their turn when the loop lets them, at the latest
// after the 10 ms the scheduler grants a goroutine.
func shares(what string, busy func()) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	var done atomic.Bool
	start := time.Now()
	go func() {
		busy()
		done.Store(true)
	}()
	turns, longest, last := 0, time.Duration(0), start
	for !done.Load() {
		runtime.Gosched()
		now := time.Now()
		turns++
		longest, last = max(longest, now.Sub(last)), now
	}
	// A slow machine may take long to come back, not every time.
	if all := time.Since(start); all > 400*time.Millisecond && turns < 4 || longest > all/2 && all > time.Second {
		fmt.Println("MISMATCH", what, "ran", all, "with", turns, "turns for the others, after", longest, "at most")
		os.Exit(1)
	}
}

func fill(ps []w.Pair) {
	for i := range ps {
		ps[i] = w.Pair{A: uint64(i) * 0x9e3779b97f4a7c15, B: uint64(i) ^ 0x5555}
	}
}

// grow makes the stack of its goroutine larger than what comes next needs.
//
//go:noinline
func grow(d int) byte {
	var pad [1024]byte
	pad[d%1024] = byte(d)
	if d == 0 {
		return pad[1]
	}
	return grow(d-1) + pad[(d+1)%1024]
}

// onStack goes over an array of its own stack, which a collection makes
// smaller, and moves, at the first place that lets it.
//
//go:noinline
func onStack() (h, at uint64) {
	grow(4000)
	var ps [6000]w.Pair
	fill(ps[:])
	for range 40 {
		h, at = w.Mix(ps[:]), w.MixAt(ps[:])
	}
	return
}

// cursors runs loops over elements Go goes over by address, on stacks that
// move and over memory nothing else keeps, while collections run. With
// GODEBUG=efence=1, what was freed cannot be read at all.
func cursors(heap bool) {
	var stop atomic.Bool
	var busy sync.WaitGroup
	for range 2 {
		busy.Add(1)
		go func() {
			defer busy.Done()
			for !stop.Load() {
				runtime.GC()
			}
		}()
	}
	var ps [6000]w.Pair
	fill(ps[:])
	want := w.MixAt(ps[:])
	var all sync.WaitGroup
	for range 16 {
		all.Add(1)
		go func() {
			defer all.Done()
			if h, at := onStack(); h != want || at != want {
				fmt.Println("MISMATCH on a stack that moves", h, at, want)
				os.Exit(1)
			}
		}()
	}
	all.Wait()
	if heap {
		const size = 1 << 18
		large := make([]w.Pair, size)
		fill(large)
		want := w.MixAt(large) + 5
		// What is freed is written again at once.
		var last atomic.Pointer[[]w.Pair]
		busy.Add(1)
		go func() {
			defer busy.Done()
			for !stop.Load() {
				over := make([]w.Pair, size)
				for i := 0; i < size; i += 16 {
					over[i].A = ^uint64(0)
				}
				last.Store(&over)
			}
		}()
		for range 60 {
			back := make(chan uint64)
			go func() {
				ps := make([]w.Pair, size)
				fill(ps)
				back <- w.Two(ps, &w.Node{V: 5})
			}()
			if got := <-back; got != want {
				fmt.Println("MISMATCH over memory that was freed", got, want)
				os.Exit(1)
			}
		}
	}
	stop.Store(true)
	busy.Wait()
}

func main() {
	debug.SetGCPercent(10)
	if len(os.Args) > 1 && os.Args[1] == "stacks" {
		cursors(false)
		fmt.Println("stacks ok")
		return
	}
	cursors(true)
	in := newWhole()
	var busy sync.WaitGroup
	for g := range 8 {
		busy.Add(1)
		go func() {
			defer busy.Done()
			for i := range 12 {
				got := in.want
				switch i % 3 {
				case 0:
					got = in.run()
				case 1:
					// On a new stack, which starts small.
					back := make(chan want)
					go func() { back <- in.deep(g*40 + i) }()
					got = <-back
				case 2:
					got = in.panics(g)
				}
				if got != in.want {
					fmt.Println("MISMATCH whole", g, i)
					os.Exit(1)
				}
				runtime.GC() // Shrinks the stacks, the others' in their loops.
			}
		}()
	}
	busy.Wait()
	// One call each, of a second or so.
	shares("Mandel", func() {
		if n := w.Mandel(2, 2, 400_000_000); n < 400_000_000 {
			fmt.Println("MISMATCH Mandel", n)
			os.Exit(1)
		}
	})
	many := make([]uint32, 10_000_000)
	for i := range many {
		many[i] = uint32(i)
	}
	shares("SumU32", func() {
		for range 300 {
			check("10M", k.SumU32(many), uint32(len(many)*(len(many)-1)/2&0xffffffff))
		}
	})
	data := make([]uint32, 4096)
	for i := range data {
		data[i] = uint32(i*2654435761 + 12345)
	}
	// Prefix sums and dot products the slow way: a loop that stores.
	prefix := make([]uint32, len(data)+1)
	dots := make([]uint32, len(data)+1)
	for i := 1; i <= len(data); i++ {
		prefix[i] = prefix[i-1] + data[i-1]
		dots[i] = dots[i-1] + data[i-1]*data[i-1]
	}
	results := make(chan uint32, 64)
	done := make(chan uint64)
	go func() {
		var acc uint64
		for r := range results {
			acc += uint64(r)
		}
		done <- acc
	}()
	var wg sync.WaitGroup
	var mu sync.Mutex
	for g := 0; g < 32; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			var head *node
			for it := 0; it < 3000; it++ {
				n := (g*131 + it*17) % (len(data) + 1)
				got := k.SumU32(data[:n])
				check("sum", got, prefix[n])
				check("dot", k.Dot(data[:n], data[:n]), dots[n])
				// A map into memory the collector has just handed out, and
				// its inverse.
				fresh := make([]uint32, n)
				k.MulAdd(fresh, data[:n], 1, uint32(g))
				k.XorU32(fresh, ^uint32(0))
				check("map", k.SumU32(fresh), -got-uint32(n)*uint32(g+1))
				k.XorU32(fresh, ^uint32(0))
				same := uint32(0) // Every pair differs, unless nothing was added.
				if g == 0 {
					same = uint32(n / 2)
				}
				check("count", uint32(k.CountSame(wide(fresh), wide(data[:n]))), same)
				check("max", k.MaxU32(fresh), slowMax(fresh))
				head = &node{sum: got, next: head, data: make([]uint32, 8)}
				if it%64 == 0 {
					mu.Lock()
					keep = append(keep, head)
					if len(keep) > 256 {
						keep = keep[128:]
					}
					mu.Unlock()
					head = nil
				}
				if it%500 == 0 {
					runtime.GC()
				}
				results <- got
			}
		}(g)
	}
	// Reflection.
	out := reflect.ValueOf(k.SumU32).Call([]reflect.Value{reflect.ValueOf(data)})
	check("reflect", uint32(out[0].Uint()), prefix[len(data)])
	// A deep stack: the goroutine's stack grows and moves under the calls.
	var rec func(d int) uint32
	rec = func(d int) uint32 {
		var pad [64]byte
		pad[d%64] = byte(d)
		if d == 0 {
			return k.SumU32(data) + uint32(pad[0])
		}
		return rec(d-1) + uint32(pad[d%64]) - uint32(byte(d))
	}
	check("recursion", rec(512), prefix[len(data)])
	// Panics: a bound beyond the second slice goes to Go, which panics.
	a, b := make([]int64, 100), make([]int64, 50)
	for i := 0; i < 10; i++ {
		for _, dot := range []func(){func() { k.Dot(data[:100], data[:50]) }, func() { k.DotN(a, b, 100) }} {
			func() {
				defer func() {
					if got := fmt.Sprint(recover()); got != "runtime error: index out of range [50] with length 50" {
						fmt.Println("MISMATCH panic", got)
						os.Exit(1)
					}
				}()
				dot()
			}()
		}
	}
	wg.Wait()
	close(results)
	acc := <-done
	fmt.Println("stress ok", acc != 0)
}
