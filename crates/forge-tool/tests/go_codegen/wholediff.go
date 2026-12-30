// Command whole prints what the functions of whole.go return, write and panic
// with, over many inputs: the output of a stock build and of a Forge build must
// be the same.
package main

import (
	"fmt"
	"hash/adler32"
	"hash/crc32"
	"hash/fnv"
	"math"
	"math/rand/v2"
	"os"

	"example.com/forgecodegen/w"
)

func try(name string, f func() any) {
	defer func() {
		if e := recover(); e != nil {
			fmt.Printf("%s panics: %v\n", name, e)
		}
	}()
	fmt.Printf("%s = %v\n", name, f())
}

func list(v ...any) any { return fmt.Sprint(v...) }

func main() {
	algorithms()
	shapes()
}

func algorithms() {
	r := rand.New(rand.NewPCG(1, 2))
	for _, n := range []int{0, 1, 3, 7, 8, 15, 31, 32, 33, 100, 1000, 5552, 70000, 300001} {
		p := make([]byte, n)
		f := make([]float64, n)
		v := make([]uint32, n)
		ps := make([]w.Point, n)
		for i := range p {
			p[i] = byte(r.Uint32())
			f[i] = r.NormFloat64()
			v[i] = r.Uint32()
			ps[i] = w.Point{r.Float64(), r.Float64(), r.Float64()}
		}
		if w.CRC32(p) != crc32.ChecksumIEEE(p) || w.CRC32Bitwise(p) != crc32.ChecksumIEEE(p) || w.Adler32(p) != adler32.Checksum(p) {
			fmt.Println("WRONG", n)
			os.Exit(1)
		}
		h := fnv.New64a()
		h.Write(p)
		if w.FNV1a(p) != h.Sum64() {
			fmt.Println("WRONG fnv", n)
			os.Exit(1)
		}
		var hist [256]uint32
		w.Histogram(&hist, p)
		sum, lo, hi, below := w.Stats(f)
		ph, odd := w.Polyhash(v, 31)
		cx, cy, cz := w.Centroid(ps)
		a, b, c, d := w.Classify(p)
		fmt.Println(n, w.CRC32(p), w.Adler32(p), w.FNV1a(p), w.XXH64(p, 42), hist[0], hist[77], sum, lo, hi, below, ph, odd, cx, cy, cz, a, b, c, d, w.Local(p))
	}
	for _, n := range []int{0, 1, 2, 5, 16, 64, 200} {
		a, b, c := make([]float64, n*n), make([]float64, n*n), make([]float64, n*n)
		for i := range a {
			a[i], b[i] = r.NormFloat64(), r.NormFloat64()
		}
		w.MatMul(c, a, b, n)
		h := uint64(0)
		for _, x := range c {
			h = h*31 + math.Float64bits(x)
		}
		fmt.Println("matmul", n, h)
	}
	var m, a, b [16]float64
	for i := range a {
		a[i], b[i] = r.NormFloat64(), r.NormFloat64()
	}
	w.Mat4(&m, &a, &b)
	fmt.Println(m)
	var in, out [16]uint32
	for i := range in {
		in[i] = r.Uint32()
	}
	w.ChaChaBlock(&out, &in)
	fmt.Println(out)
	fmt.Println(w.QuarterRound(0x11111111, 0x01020304, 0x9b8d6f43, 0x01234567))
	for range 5 {
		fmt.Println(w.Twiddle(r.Uint64()))
		fmt.Println(w.Collatz(r.Uint64N(1 << 40)))
		fmt.Println(w.GCD(int64(r.Uint64()), int64(r.Uint64()>>3)))
	}
	fmt.Println(w.GCD(math.MinInt64, -1), w.GCD(6, 0))
	fmt.Println(w.Primes(make([]bool, 300000)), w.Primes(nil), w.Primes(make([]bool, 3)))
	s := make([]int64, 1000)
	for i := range s {
		s[i] = int64(i * 3)
	}
	fmt.Println(w.Search(s, 300))
	fmt.Println(w.Search(s, 301))
	fmt.Println(w.Search(nil, 301))
	q := make([]int32, 3000)
	for i := range q {
		q[i] = r.Int32()
	}
	w.Sort(q)
	for i := 1; i < len(q); i++ {
		if q[i-1] > q[i] {
			fmt.Println("WRONG sort")
		}
	}
	list := (*w.Node)(nil)
	for i := range 100000 {
		list = &w.Node{list, i}
	}
	fmt.Println(w.Walk(list))
	fmt.Println(w.Walk(nil))
	x := []int{1, 2, 3, 4, 5, 6}
	for _, i := range []int{0, 3, 4, 5, 6, -1, math.MaxInt} {
		try(fmt.Sprint("At ", i), func() any { return w.At(x, i) })
	}
	try("Nil 0", func() any { return w.Nil(nil, 0) })
	try("Nil 3", func() any { return w.Nil(nil, 3) })
	try("Nil ok", func() any { return w.Nil(&w.Node{nil, 7}, 3) })
	try("MatMul short", func() any { w.MatMul(make([]float64, 3), make([]float64, 4), make([]float64, 4), 2); return 0 })
}

func shapes() {
	r := rand.New(rand.NewPCG(1, 2))
	var st [25]uint64
	for i := range st {
		st[i] = r.Uint64()
	}
	for range 5 {
		w.KeccakF(&st)
	}
	fmt.Println(st)
	try("keccak nil", func() any { w.KeccakF(nil); return 0 })
	block := make([]byte, 64*9+5)
	for i := range block {
		block[i] = byte(r.Uint32())
	}
	s := [8]uint32{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19}
	fmt.Println(w.SHA256(&s, block), s)
	try("sha nil", func() any { return w.SHA256(nil, block) })
	try("sha nil, no block", func() any { return w.SHA256(nil, block[:5]) })

	code := make([]byte, 64)
	for i := range 3000 {
		for j := range code {
			code[j] = byte(r.Uint32() % 12)
			if r.Uint32()%8 == 0 {
				code[j] = byte(r.Uint32() % 64)
			}
		}
		mem := make([]int64, 8+i%32)
		try("machine", func() any { return list(w.Machine(code, mem, 5000)) })
		if i%64 == 0 || i > 2900 {
			fmt.Println(mem)
		}
	}
	for _, n := range []int{0, 1, 2, 3, 8, 17, 1000, 70001} {
		x, y := make([]uint64, n), make([]uint64, n+1)
		a, b := make([]int8, n), make([]uint16, n)
		d, f, g := make([]int32, n), make([]float64, n), make([]float32, n)
		p := make([]byte, n)
		for i := range x {
			x[i], y[i], a[i], b[i], d[i], f[i], g[i], p[i] = r.Uint64(), r.Uint64(), int8(r.Uint32()), uint16(r.Uint32()), int32(r.Uint32()), r.NormFloat64()*100, float32(r.NormFloat64()), byte(r.Uint32())
		}
		if n > 100 {
			d[5], d[6], f[7], f[8], f[9], g[10] = math.MinInt32, math.MaxInt32, math.Inf(1), math.Copysign(0, -1), math.NaN(), float32(math.Inf(-1))
		}
		try("wide", func() any { return list(w.Wide(x, y)) })
		for _, s := range []uint8{0, 3, 8, 15, 16, 19, 200} {
			try("small", func() any { return list(w.Small(a, b, s)) })
		}
		for _, v := range []int32{1, -1, 7, -9, 0, math.MinInt32} {
			try("divide", func() any { return list(w.Divide(d, v, int64(v))) })
		}
		try("divide 2", func() any { return list(w.Divide(d, 5, 0)) })
		if n <= 100 {
			try("floats", func() any { return list(w.Floats(f, g)) })
		} else {
			try("floats", func() any { return list(w.Floats(f[10:], g[11:])) })
			f[7], f[9] = 1, 2
			try("floats", func() any { return list(w.Floats(f, g)) })
		}
		try("fma", func() any { return w.FMA(f, f[n/2:], f) })
		try("fma", func() any { return w.FMA(f[n/2:], f, f) })
		try("folds", func() any { return w.Folds(f) })
		try("many", func() any { return list(w.Many(n, 1.5, p, 3, 4, 5, n&1 == 0, 7, 8)) })
		for _, m := range []int{0, n, n + 1} {
			c := make([]int32, n)
			try("spread", func() any { return w.Spread(d, d[:n:n], c, m, int8(n)) })
			h := uint32(0)
			for _, x := range c {
				h = h*31 + uint32(x)
			}
			fmt.Println(h)
		}
		var t [8]float32
		try("spill", func() any {
			s := string(p)
			return w.Spill(s, s, s, s, s, b, &t, int16(n), 0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.25)
		})
		fmt.Println(t)
		for _, size := range []int{1, 3, 10, 64, -1} {
			try("find", func() any { return list(w.Find(p, size)) })
			try("window", func() any { return list(w.Window(d, size)) })
		}
		w.Reverse(b)
		try("reverse", func() any { _, y, _, _ := w.Small(a, b, 1); return y })
		try("str", func() any { return list(w.CountStr(string(p), 7)) })
		pairs := make([]w.Pair, n)
		for i := range pairs {
			pairs[i] = w.Pair{A: x[i], B: y[i]}
		}
		fmt.Println(w.Mix(pairs), w.Two(pairs, &w.Node{V: 5}), w.MixAt(pairs))
		q := make([]int, n)
		try("fill", func() any { return w.Fill(q, n, 3) })
		try("fill over", func() any { return w.Fill(q, n+1, 4) })
		try("fill nothing", func() any { return w.Fill(q, -4, 5) })
		if n > 0 {
			fmt.Println(q[n-1], q[n/2])
		}
	}
	var rows [65][2048]byte
	for i := range rows {
		for j := range rows[i] {
			rows[i][j] = byte(r.Uint32())
		}
	}
	w.Rows(&rows)
	h := fnv.New64a()
	for i := range rows {
		h.Write(rows[i][:])
	}
	fmt.Println(h.Sum64())
	try("rows nil", func() any { w.Rows(nil); return 0 })
	var recs []*w.Rec
	for i := range 100 {
		recs = append(recs, &w.Rec{ID: int32(i), Kind: uint8(i % 5), OK: i%7 == 0, Score: r.Float32()})
		if i > 0 {
			recs[i-1].Next = recs[i]
		}
	}
	for k := range 6 {
		b, n := w.Best(recs, uint8(k))
		fmt.Println(b.ID, n)
	}
	try("best of none", func() any { b, n := w.Best(nil, 1); return list(b == nil, n) })
	recs[50], recs[51] = recs[51], nil
	try("best with nil", func() any { b, n := w.Best(recs, 1); return list(b.ID, n) })
	try("chain", func() any { b, n := w.Chain(recs[0], 60); return list(b.ID, n) })
	try("chain off", func() any { b, n := w.Chain(recs[0], 101); return list(b.ID, n) })
	try("chain end", func() any { b, n := w.Chain(recs[0], 100); return list(b == nil, n) })
	fmt.Println(recs[99].Score, recs[0].Score, recs[99].OK)
	g, g2 := make([]uint8, 100*80), make([]uint8, 100*80)
	for i := range g {
		g[i] = uint8(r.Uint32() % 2)
	}
	for range 10 {
		fmt.Print(w.Life(g2, g, 100, 80), " ")
		g, g2 = g2, g
	}
	fmt.Println()
	try("life", func() any { return w.Life(g2, g, 101, 80) })
	try("life", func() any { return w.Life(g2, g[:50], 10, 8) })
	fmt.Println(w.Mandel(120, 80, 200), w.Mandel(3, 3, 1000000))
}
