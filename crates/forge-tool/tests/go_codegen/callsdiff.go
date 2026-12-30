// Command calls runs the functions of calls.go: what they return is printed,
// for a stock build and one of Forge's to be compared. `torture` runs them on
// many goroutines while the collector works without a rest, `stacks` on stacks
// that grow and move, and `spin` runs loops that never end.
package main

import (
	"bytes"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"runtime"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"example.com/forgecodegen/c"
)

func expression(r *rand.Rand, b *strings.Builder, depth int) {
	if depth == 0 {
		fmt.Fprint(b, r.IntN(1000))
		return
	}
	b.WriteByte('(')
	expression(r, b, depth-1)
	b.WriteByte("+-*"[r.IntN(3)])
	expression(r, b, depth-1-r.IntN(depth))
	b.WriteByte(')')
}

func records(r *rand.Rand, n int) []c.Record {
	rs := make([]c.Record, n)
	for i := range rs {
		rs[i] = c.Record{ID: r.Uint64() >> r.IntN(64), Score: int32(r.Uint32()), Name: make([]byte, r.IntN(40))}
		for k := range rs[i].Name {
			rs[i].Name[k] = byte('a' + r.IntN(26))
		}
		for range r.IntN(9) {
			rs[i].Tags = append(rs[i].Tags, r.Uint32()>>r.IntN(32))
		}
	}
	return rs
}

func texts(r *rand.Rand, n int) []byte {
	words := []string{"the ", "stack ", "heap ", "pointer ", "barrier ", "of ", "a ", "collector\n"}
	var b []byte
	for len(b) < n {
		b = append(b, words[r.IntN(len(words))]...)
	}
	return b[:n]
}

// callers are the names of the functions on the stack, as a panic prints them.
func callers() string {
	pcs := make([]uintptr, 64)
	frames := runtime.CallersFrames(pcs[:runtime.Callers(2, pcs)])
	var names []string
	for {
		f, more := frames.Next()
		if _, name, ok := strings.Cut(f.Function, "forgecodegen/c."); ok {
			names = append(names, name)
		}
		if !more {
			return strings.Join(names, " ")
		}
	}
}

func try(name string, f func() any) {
	defer func() {
		if e := recover(); e != nil {
			fmt.Printf("%s panics: %v\n", name, e)
		}
	}()
	fmt.Printf("%s = %v\n", name, f())
}

// work runs everything once, and says what came out.
func work(seed uint64, out *strings.Builder) {
	r := rand.New(rand.NewPCG(seed, 2))
	for _, n := range []int{0, 1, 2, 12, 13, 100, 3000} {
		a := make([]int, n)
		for i := range a {
			a[i] = r.IntN(5000) - 2500
		}
		m := c.MergeSort(a)
		c.QuickSort(a)
		fmt.Fprintln(out, "sort", n, slices.IsSorted(a), slices.Equal(a, m), c.Apply(m, func(x int) int { return x*x - n }), cap(m) >= len(m))
	}
	var b strings.Builder
	expression(r, &b, 9)
	p := c.Parser{Src: b.String()}
	fmt.Fprintln(out, "expression", len(b.String()), c.Eval(p.Sum()), p.At)

	rs := records(r, 300)
	code := c.Encode(nil, rs)
	back := c.Decode(code)
	same := len(back) == len(rs)
	for i := range back {
		same = same && back[i].ID == rs[i].ID && back[i].Score == rs[i].Score && bytes.Equal(back[i].Name, rs[i].Name) && slices.Equal(back[i].Tags, rs[i].Tags)
	}
	fmt.Fprintln(out, "records", len(code), c.Hash(code, seed), same, c.Decode(code[:len(code)/2]) == nil)

	var table [1 << 12]int32
	text := texts(r, 20000)
	small := c.Compress(nil, text, &table)
	fmt.Fprintln(out, "compress", len(small), c.Hash(small, 1), bytes.Equal(c.Expand(nil, small), text), c.Hash(text, 3))
	fmt.Fprintln(out, "calls", c.Even(1001), c.Odd(77), c.Fib(17), c.Ackermann(2, 40))
	x, y, k, odd := c.Mixed(20, 1.5, -2.25, uint8(seed))
	fmt.Fprintln(out, "mixed", x, y, k, odd)
	fmt.Fprintln(out, c.Seven(func(a, b, c, d, e, g, h int) int { return a*int(seed) - b + c*d ^ e + g*h }, 50))

	name := "circle"
	shapes := []c.Shape{&c.Square{Side: 2}, &c.Circle{R: 1.5, Name: &name}, &c.Square{Side: 0.5}}
	sum, last := c.Areas(shapes, 3)
	fmt.Fprintln(out, "areas", sum, last.Area())
	for _, f := range []float64{-2, 0, 1, 3} {
		fmt.Fprintln(out, "choice", c.Choose(last, f).Area())
	}
	fmt.Fprintln(out, "rows", rows(0), c.Totals(nil, nil))
	held, first := c.Holder(func(a *c.Item, kept []*c.Item) *c.Item {
		n := a.Val
		for _, it := range kept {
			if it != nil {
				n = n*3 + it.Val
			}
		}
		return &c.Item{Val: n % 1009, Prev: a}
	}, 40)
	fmt.Fprintln(out, "holder", held, first.Val, first.Prev.Val)
	graph(r, out)
}

// graph changes lists, trees and slices of pointers.
func graph(r *rand.Rand, out *strings.Builder) {
	const n = 1000
	l := &c.List{}
	var items []*c.Item
	for i := range n {
		items = append(items, l.PushBack(i))
	}
	for i := 0; i < n; i += 3 {
		l.MoveToBack(items[i])
	}
	c.Turn(items)
	for i := 0; i < n; i += 5 {
		l.Remove(items[i])
		items[i] = nil
	}
	sum := l.Len
	for it := l.Head; it != nil; it = it.Next {
		sum = sum*31 + it.Val
	}
	for it := l.Tail; it != nil; it = it.Prev {
		sum = sum*31 + it.Val
	}
	var t *c.Tree
	for i := range n {
		t = c.Insert(t, r.IntN(4000), &c.Item{Val: i})
		if i%16 == 0 {
			t = c.Rotate(t)
		}
	}
	nodes := c.Mirror(t)
	fmt.Fprintln(out, "graph", sum, nodes, c.Weigh(t, 1))
	src, dst := make([]c.Item, 200), make([]c.Item, 250)
	for i := range src {
		src[i].Val = i
		src[i].Next = &c.Item{Val: i * 2}
		c.Label(&src[i], fmt.Sprint("n", i), i)
	}
	sum = c.Copy(dst, src)
	c.Clear(src)
	for i := range src {
		sum = sum*31 + dst[i].Next.Val + len(dst[i].Name) + dst[i].Data[1] + dst[i].Any.(int)
		if src[i].Next != nil || src[i].Data != nil || src[i].Any != nil {
			sum++
		}
	}
	for i, b := range c.Grow(nil, 500) {
		sum = sum*31 + b[0] - i + len(b)
	}
	fmt.Fprintln(out, "items", sum)
}

// deep has the stack grow under functions that hold pointers into it.
func deep(n int, f func(int)) string {
	x := 3
	it := &c.Item{Val: 5}
	sum := c.Deep(n, &x, it, f)
	return fmt.Sprintln("deep", n, sum, x, it.Val)
}

// Keep the array on the stack, then grow that stack from the first
// iteration and check the values the remaining iterations see.
func rows(depth int) int64 {
	var a [31]c.Row
	for i := range a {
		a[i] = c.Row{A: int64(i), B: int64(i + 2), C: int64(i * 3)}
	}
	return c.Totals(a[:], func(x int64) int64 {
		if x == 0 && depth != 0 {
			_ = deep(depth, func(int) {})
			runtime.GC()
		}
		return x * 7
	})
}

// collect runs the collector without a rest until the function it returns is
// called, which says how many times it did.
func collect() func() int64 {
	debug.SetGCPercent(5)
	var stop atomic.Bool
	var n atomic.Int64
	done := make(chan bool)
	go func() {
		for !stop.Load() {
			runtime.GC()
			n.Add(1)
		}
		close(done)
	}()
	return func() int64 { stop.Store(true); <-done; return n.Load() }
}

// repeat runs f on some goroutines for a while: it must say the same each time.
func repeat(what string, long time.Duration, f func() string) {
	want := f()
	end := time.Now().Add(long)
	var all sync.WaitGroup
	for range 4 {
		all.Add(1)
		go func() {
			defer all.Done()
			for turns := 0; turns < 2 || time.Now().Before(end); turns++ {
				if got := f(); got != want {
					fmt.Printf("MISMATCH %s\n%s\n%s\n", what, got, want)
					os.Exit(1)
				}
			}
		}()
	}
	all.Wait()
}

func main() {
	mode, long := "", 2*time.Second
	if len(os.Args) > 1 {
		mode = os.Args[1]
	}
	if len(os.Args) > 2 {
		long, _ = time.ParseDuration(os.Args[2])
	}
	switch mode {
	case "torture":
		stop := collect()
		repeat("work", long, func() string {
			var out strings.Builder
			work(7, &out)
			return out.String()
		})
		fmt.Println("torture ok", stop() > 2)
	case "stacks":
		stop := collect()
		repeat("stacks", long, func() string {
			back := make(chan string)
			go func() {
				// A stack of its own, that starts small. Collections make it
				// smaller again where it is called back.
				if rows(3000) != 5177 {
					panic("wrong rows after stack growth")
				}
				s := deep(3000, func(n int) {
					if n%256 == 0 {
						runtime.Gosched()
					}
				})
				runtime.GC()
				back <- s + deep(100, func(int) { runtime.GC() })
			}()
			return <-back
		})
		fmt.Println("stacks ok", stop() > 2)
	case "spin":
		spin()
	default:
		var out strings.Builder
		for seed := range uint64(4) {
			work(seed, &out)
		}
		fmt.Print(out.String())
		for _, n := range []int{0, 1, 63, 64, 1000, 20000} {
			fmt.Print(deep(n, func(int) {}))
		}
		fails()
	}
}

// fails has functions panic in what they call, and prints who called whom.
func fails() {
	a := []int{4, 2, 0, 9, 7}
	for _, ij := range [][2]int{{0, 1}, {1, 3}, {5, 0}, {2, 5}, {3, 0}, {-1, 0}, {2, math.MinInt}} {
		try(fmt.Sprint("Index ", ij), func() any { return c.Index(a, ij[0], ij[1]) })
	}
	try("Eval nil", func() any { return c.Eval(nil) })
	try("Eval half", func() any { return c.Eval(&c.Expr{Op: '+', L: &c.Expr{Op: 'n'}}) })
	try("Areas nil", func() any { s, _ := c.Areas([]c.Shape{&c.Square{Side: 1}, nil}, 1); return s })
	try("Apply nil", func() any { return c.Apply(a, nil) })
	try("Remove nil", func() any { (&c.List{}).Remove(nil); return 0 })
	try("Parser nil", func() any { return (*c.Parser)(nil).Sum() })
	stacks := map[string]bool{}
	c.Apply(a, func(x int) int { stacks[callers()] = true; return x })
	c.Seven(func(a, b, c, d, e, g, h int) int { stacks[callers()] = true; return 1 }, 2)
	deep(3, func(int) { stacks[callers()] = true })
	for _, s := range slices.Sorted(func(yield func(string) bool) {
		for s := range stacks {
			if !yield(s) {
				return
			}
		}
	}) {
		fmt.Println("callers:", s)
	}
}

// spin runs loops whose counters wrap, on one processor: the others get their
// turn all the same, and collections run.
func spin() {
	runtime.GOMAXPROCS(1)
	var never bool
	var ends atomic.Int32
	for _, f := range []func(){
		func() { c.Wraps8(&never) },
		func() { c.Wraps32(math.MaxInt32) },
		func() { c.Wraps64(math.MinInt64) },
	} {
		go func() { f(); ends.Add(1) }()
	}
	for range 20 {
		time.Sleep(time.Millisecond)
		runtime.GC()
	}
	fmt.Println("spin ok", ends.Load(), never, c.Wraps32(100), c.Wraps64(-100))
}
