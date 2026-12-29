// Package w has functions Forge compiles whole: their loops, branches and
// bounds checks, spilled numbers and several results. Every one is called for
// real, so none is inlined.
package w

import (
	"math"
	"math/bits"
)

var crcTable = func() (t [256]uint32) {
	for i := range t {
		c := uint32(i)
		for range 8 {
			if c&1 == 1 {
				c = c>>1 ^ 0xedb88320
			} else {
				c >>= 1
			}
		}
		t[i] = c
	}
	return
}()

//go:noinline
func CRC32(p []byte) uint32 {
	c := ^uint32(0)
	for _, b := range p {
		c = crcTable[byte(c)^b] ^ c>>8
	}
	return ^c
}

//go:noinline
func CRC32Bitwise(p []byte) uint32 {
	c := ^uint32(0)
	for _, b := range p {
		c ^= uint32(b)
		for range 8 {
			c = c>>1 ^ 0xedb88320&-(c&1)
		}
	}
	return ^c
}

//go:noinline
func Adler32(p []byte) uint32 {
	a, b := uint32(1), uint32(0)
	for len(p) > 0 {
		n := min(len(p), 5552)
		for _, x := range p[:n] {
			a += uint32(x)
			b += a
		}
		a %= 65521
		b %= 65521
		p = p[n:]
	}
	return b<<16 | a
}

//go:noinline
func FNV1a(p []byte) uint64 {
	h := uint64(14695981039346656037)
	for _, c := range p {
		h ^= uint64(c)
		h *= 1099511628211
	}
	return h
}

const (
	p1 = 11400714785074694791
	p2 = 14029467366897019727
	p3 = 1609587929392839161
	p4 = 9650029242287828579
	p5 = 2870177450012600261
)

func u64(b []byte) uint64 {
	_ = b[7]
	return uint64(b[0]) | uint64(b[1])<<8 | uint64(b[2])<<16 | uint64(b[3])<<24 | uint64(b[4])<<32 | uint64(b[5])<<40 | uint64(b[6])<<48 | uint64(b[7])<<56
}

func u32(b []byte) uint32 {
	_ = b[3]
	return uint32(b[0]) | uint32(b[1])<<8 | uint32(b[2])<<16 | uint32(b[3])<<24
}

func xround(acc, in uint64) uint64 { return bits.RotateLeft64(acc+in*p2, 31) * p1 }
func merge(acc, v uint64) uint64   { return (acc^xround(0, v))*p1 + p4 }

//go:noinline
func XXH64(b []byte, seed uint64) uint64 {
	n := len(b)
	var h uint64
	if n >= 32 {
		v1, v2, v3, v4 := seed+p1, seed+p2, seed, seed-p1
		v1 += p2
		for len(b) >= 32 {
			v1 = xround(v1, u64(b[0:8:len(b)]))
			v2 = xround(v2, u64(b[8:16:len(b)]))
			v3 = xround(v3, u64(b[16:24:len(b)]))
			v4 = xround(v4, u64(b[24:32:len(b)]))
			b = b[32:len(b):len(b)]
		}
		h = bits.RotateLeft64(v1, 1) + bits.RotateLeft64(v2, 7) + bits.RotateLeft64(v3, 12) + bits.RotateLeft64(v4, 18)
		h = merge(h, v1)
		h = merge(h, v2)
		h = merge(h, v3)
		h = merge(h, v4)
	} else {
		h = seed + p5
	}
	h += uint64(n)
	for ; len(b) >= 8; b = b[8:] {
		h ^= xround(0, u64(b[:8]))
		h = bits.RotateLeft64(h, 27)*p1 + p4
	}
	if len(b) >= 4 {
		h ^= uint64(u32(b[:4])) * p1
		h = bits.RotateLeft64(h, 23)*p2 + p3
		b = b[4:]
	}
	for _, c := range b {
		h ^= uint64(c) * p5
		h = bits.RotateLeft64(h, 11) * p1
	}
	h ^= h >> 33
	h *= p2
	h ^= h >> 29
	h *= p3
	h ^= h >> 32
	return h
}

func quarter(a, b, c, d uint32) (uint32, uint32, uint32, uint32) {
	a += b
	d = bits.RotateLeft32(d^a, 16)
	c += d
	b = bits.RotateLeft32(b^c, 12)
	a += b
	d = bits.RotateLeft32(d^a, 8)
	c += d
	b = bits.RotateLeft32(b^c, 7)
	return a, b, c, d
}

//go:noinline
func QuarterRound(a, b, c, d uint32) (uint32, uint32, uint32, uint32) { return quarter(a, b, c, d) }

//go:noinline
func ChaChaBlock(out, in *[16]uint32) {
	x0, x1, x2, x3 := in[0], in[1], in[2], in[3]
	x4, x5, x6, x7 := in[4], in[5], in[6], in[7]
	x8, x9, x10, x11 := in[8], in[9], in[10], in[11]
	x12, x13, x14, x15 := in[12], in[13], in[14], in[15]
	for range 10 {
		x0, x4, x8, x12 = quarter(x0, x4, x8, x12)
		x1, x5, x9, x13 = quarter(x1, x5, x9, x13)
		x2, x6, x10, x14 = quarter(x2, x6, x10, x14)
		x3, x7, x11, x15 = quarter(x3, x7, x11, x15)
		x0, x5, x10, x15 = quarter(x0, x5, x10, x15)
		x1, x6, x11, x12 = quarter(x1, x6, x11, x12)
		x2, x7, x8, x13 = quarter(x2, x7, x8, x13)
		x3, x4, x9, x14 = quarter(x3, x4, x9, x14)
	}
	out[0], out[1], out[2], out[3] = x0+in[0], x1+in[1], x2+in[2], x3+in[3]
	out[4], out[5], out[6], out[7] = x4+in[4], x5+in[5], x6+in[6], x7+in[7]
	out[8], out[9], out[10], out[11] = x8+in[8], x9+in[9], x10+in[10], x11+in[11]
	out[12], out[13], out[14], out[15] = x12+in[12], x13+in[13], x14+in[14], x15+in[15]
}

//go:noinline
func Histogram(h *[256]uint32, p []byte) {
	for _, b := range p {
		h[b]++
	}
}

//go:noinline
func MatMul(c, a, b []float64, n int) {
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			s := 0.0
			for k := 0; k < n; k++ {
				s += a[i*n+k] * b[k*n+j]
			}
			c[i*n+j] = s
		}
	}
}

//go:noinline
func Mat4(c, a, b *[16]float64) {
	for i := 0; i < 4; i++ {
		for j := 0; j < 4; j++ {
			c[i*4+j] = a[i*4]*b[j] + a[i*4+1]*b[4+j] + a[i*4+2]*b[8+j] + a[i*4+3]*b[12+j]
		}
	}
}

//go:noinline
func Twiddle(x uint64) (int, uint64, uint64) {
	n := 0
	y := x
	for y != 0 {
		y &= y - 1
		n++
	}
	r := bits.Reverse64(x) ^ bits.ReverseBytes64(x)
	g := x ^ x>>1
	return n + bits.TrailingZeros64(x|1<<63) + bits.Len64(x), r, g
}

//go:noinline
func Stats(v []float64) (sum, lo, hi float64, below int) {
	lo, hi = math.Inf(1), math.Inf(-1)
	for _, x := range v {
		sum += x
		if x < lo {
			lo = x
		}
		if x > hi {
			hi = x
		}
		if x < 0 {
			below++
		}
	}
	return
}

//go:noinline
func Polyhash(p []uint32, m uint32) (h uint32, odd int) {
	for i, x := range p {
		h = h*m + x ^ uint32(i)
		if h&1 != 0 {
			odd++
		}
	}
	return
}

//go:noinline
func Collatz(n uint64) (steps int, peak uint64) {
	for n != 1 {
		if n&1 == 0 {
			n >>= 1
		} else {
			n = 3*n + 1
		}
		peak = max(peak, n)
		steps++
	}
	return
}

//go:noinline
func Primes(sieve []bool) int {
	for i := range sieve {
		sieve[i] = true
	}
	n := 0
	for i := 2; i < len(sieve); i++ {
		if !sieve[i] {
			continue
		}
		n++
		for j := i * i; j < len(sieve); j += i {
			sieve[j] = false
		}
	}
	return n
}

//go:noinline
func Search(a []int64, x int64) (int, bool) {
	lo, hi := 0, len(a)
	for lo < hi {
		m := int(uint(lo+hi) >> 1)
		if a[m] < x {
			lo = m + 1
		} else {
			hi = m
		}
	}
	return lo, lo < len(a) && a[lo] == x
}

//go:noinline
func GCD(a, b int64) int64 {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

//go:noinline
func Sort(a []int32) {
	for i := 1; i < len(a); i++ {
		x := a[i]
		j := i - 1
		for ; j >= 0 && a[j] > x; j-- {
			a[j+1] = a[j]
		}
		a[j+1] = x
	}
}

//go:noinline
func At(a []int, i int) int {
	return a[i]*a[i+1] + a[i+2]<<3 ^ a[i]>>2
}

type Point struct{ X, Y, Z float64 }

//go:noinline
func Centroid(ps []Point) (x, y, z float64) {
	for i := range ps {
		x += ps[i].X
		y += ps[i].Y
		z += ps[i].Z
	}
	n := float64(len(ps))
	return x / n, y / n, z / n
}

//go:noinline
func Classify(p []byte) (letters, digits, spaces, other int) {
	for _, c := range p {
		switch {
		case c >= 'a' && c <= 'z', c >= 'A' && c <= 'Z':
			letters++
		case c >= '0' && c <= '9':
			digits++
		case c == ' ', c == '\n', c == '\t':
			spaces++
		default:
			other++
		}
	}
	return
}

type Node struct {
	Next *Node
	V    int
}

//go:noinline
func Walk(n *Node) (sum, count int) {
	for ; n != nil; n = n.Next {
		sum += n.V
		count++
	}
	return
}

//go:noinline
func Nil(n *Node, k int) int {
	s := 0
	for i := 0; i < k; i++ {
		s += n.V * i
	}
	return s
}

//go:noinline
func Local(p []byte) int {
	var seen [64]uint16
	best := 0
	for i, c := range p {
		seen[c&63]++
		if int(seen[c&63]) > best {
			best = int(seen[c&63]) + i&1
		}
	}
	return best
}

var rc = [24]uint64{
	0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000, 0x000000000000808B, 0x0000000080000001,
	0x8000000080008081, 0x8000000000008009, 0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
	0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003, 0x8000000000008002, 0x8000000000000080,
	0x000000000000800A, 0x800000008000000A, 0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
}

// KeccakF has 25 values live around its loop: more than the registers.
//
//go:noinline
func KeccakF(a *[25]uint64) {
	for round := range 24 {
		var c, d [5]uint64
		c[0] = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20]
		c[1] = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21]
		c[2] = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22]
		c[3] = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23]
		c[4] = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24]
		d[0] = c[4] ^ bits.RotateLeft64(c[1], 1)
		d[1] = c[0] ^ bits.RotateLeft64(c[2], 1)
		d[2] = c[1] ^ bits.RotateLeft64(c[3], 1)
		d[3] = c[2] ^ bits.RotateLeft64(c[4], 1)
		d[4] = c[3] ^ bits.RotateLeft64(c[0], 1)
		b0 := a[0] ^ d[0]
		b1 := bits.RotateLeft64(a[6]^d[1], 44)
		b2 := bits.RotateLeft64(a[12]^d[2], 43)
		b3 := bits.RotateLeft64(a[18]^d[3], 21)
		b4 := bits.RotateLeft64(a[24]^d[4], 14)
		b5 := bits.RotateLeft64(a[3]^d[3], 28)
		b6 := bits.RotateLeft64(a[9]^d[4], 20)
		b7 := bits.RotateLeft64(a[10]^d[0], 3)
		b8 := bits.RotateLeft64(a[16]^d[1], 45)
		b9 := bits.RotateLeft64(a[22]^d[2], 61)
		b10 := bits.RotateLeft64(a[1]^d[1], 1)
		b11 := bits.RotateLeft64(a[7]^d[2], 6)
		b12 := bits.RotateLeft64(a[13]^d[3], 25)
		b13 := bits.RotateLeft64(a[19]^d[4], 8)
		b14 := bits.RotateLeft64(a[20]^d[0], 18)
		b15 := bits.RotateLeft64(a[4]^d[4], 27)
		b16 := bits.RotateLeft64(a[5]^d[0], 36)
		b17 := bits.RotateLeft64(a[11]^d[1], 10)
		b18 := bits.RotateLeft64(a[17]^d[2], 15)
		b19 := bits.RotateLeft64(a[23]^d[3], 56)
		b20 := bits.RotateLeft64(a[2]^d[2], 62)
		b21 := bits.RotateLeft64(a[8]^d[3], 55)
		b22 := bits.RotateLeft64(a[14]^d[4], 39)
		b23 := bits.RotateLeft64(a[15]^d[0], 41)
		b24 := bits.RotateLeft64(a[21]^d[1], 2)
		a[0] = b0 ^ (b2 &^ b1) ^ rc[round]
		a[1] = b1 ^ (b3 &^ b2)
		a[2] = b2 ^ (b4 &^ b3)
		a[3] = b3 ^ (b0 &^ b4)
		a[4] = b4 ^ (b1 &^ b0)
		a[5] = b5 ^ (b7 &^ b6)
		a[6] = b6 ^ (b8 &^ b7)
		a[7] = b7 ^ (b9 &^ b8)
		a[8] = b8 ^ (b5 &^ b9)
		a[9] = b9 ^ (b6 &^ b5)
		a[10] = b10 ^ (b12 &^ b11)
		a[11] = b11 ^ (b13 &^ b12)
		a[12] = b12 ^ (b14 &^ b13)
		a[13] = b13 ^ (b10 &^ b14)
		a[14] = b14 ^ (b11 &^ b10)
		a[15] = b15 ^ (b17 &^ b16)
		a[16] = b16 ^ (b18 &^ b17)
		a[17] = b17 ^ (b19 &^ b18)
		a[18] = b18 ^ (b15 &^ b19)
		a[19] = b19 ^ (b16 &^ b15)
		a[20] = b20 ^ (b22 &^ b21)
		a[21] = b21 ^ (b23 &^ b22)
		a[22] = b22 ^ (b24 &^ b23)
		a[23] = b23 ^ (b20 &^ b24)
		a[24] = b24 ^ (b21 &^ b20)
	}
}

var k256 = [64]uint32{
	0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
	0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
	0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
	0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
}

// SHA256 runs over any number of blocks.
//
//go:noinline
func SHA256(h *[8]uint32, p []byte) int {
	var w [64]uint32
	n := 0
	for ; len(p) >= 64; p = p[64:] {
		for i := range 16 {
			w[i] = uint32(p[i*4])<<24 | uint32(p[i*4+1])<<16 | uint32(p[i*4+2])<<8 | uint32(p[i*4+3])
		}
		for i := 16; i < 64; i++ {
			a, b := w[i-15], w[i-2]
			w[i] = w[i-16] + w[i-7] + (bits.RotateLeft32(a, -7) ^ bits.RotateLeft32(a, -18) ^ a>>3) + (bits.RotateLeft32(b, -17) ^ bits.RotateLeft32(b, -19) ^ b>>10)
		}
		a, b, c, d, e, f, g, hh := h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]
		for i := range 64 {
			t1 := hh + (bits.RotateLeft32(e, -6) ^ bits.RotateLeft32(e, -11) ^ bits.RotateLeft32(e, -25)) + (e&f ^ ^e&g) + k256[i] + w[i]
			t2 := (bits.RotateLeft32(a, -2) ^ bits.RotateLeft32(a, -13) ^ bits.RotateLeft32(a, -22)) + (a&b ^ a&c ^ b&c)
			hh, g, f, e, d, c, b, a = g, f, e, d+t1, c, b, a, t1+t2
		}
		h[0] += a
		h[1] += b
		h[2] += c
		h[3] += d
		h[4] += e
		h[5] += f
		h[6] += g
		h[7] += hh
		n++
	}
	return n
}

// Machine is a small interpreter: a switch in a loop, and stores before a
// panic that stay visible after it.
//
//go:noinline
func Machine(code []byte, mem []int64, budget int) (acc int64, pc int) {
	for budget > 0 {
		budget--
		op := code[pc]
		pc++
		switch op {
		case 0:
			return acc, pc
		case 1:
			acc += int64(code[pc])
			pc++
		case 2:
			mem[code[pc]] = acc
			pc++
		case 3:
			acc = mem[code[pc]]
			pc++
		case 4:
			acc *= 3
		case 5:
			if acc&1 == 0 {
				pc = int(code[pc])
			} else {
				pc++
			}
		case 6:
			acc = acc / int64(code[pc]-100)
			pc++
		case 7:
			acc ^= acc >> 7
		case 8:
			acc = int64(int8(acc))
		case 9:
			if acc < 0 {
				acc = -acc
			}
		default:
			acc -= int64(op)
		}
	}
	return acc, -1
}

//go:noinline
func Wide(x, y []uint64) (lo, hi, carry uint64) {
	for i := range min(len(x), len(y)) {
		h, l := bits.Mul64(x[i], y[i])
		var c uint64
		lo, c = bits.Add64(lo, l, 0)
		hi, c = bits.Add64(hi, h, c)
		carry += c
	}
	return
}

//go:noinline
func Small(a []int8, b []uint16, s uint8) (x int8, y uint16, z int16, n int) {
	for i, v := range a {
		w := b[i]
		x += v<<(s&15) ^ int8(w)
		y = y>>(s%20) + w*w
		z -= int16(v) * int16(y)
		if int8(w) < v {
			n++
		}
		if w > uint16(uint8(v)) {
			n += 2
		}
	}
	return
}

//go:noinline
func Divide(a []int32, d int32, e int64) (q, r, c int32, l int64) {
	for _, v := range a {
		q ^= v / d
		r += v % d
		c += v/7 + v%10 + v/-3
		l += int64(v) / e
		l ^= int64(uint32(v) % uint32(d))
	}
	return
}

//go:noinline
func Floats(v []float64, f []float32) (a, b float64, c float32, i int, u uint32, n int) {
	b = math.Inf(1)
	for k, x := range v {
		y := f[k]
		a += math.Sqrt(math.Abs(x))*0.5 + math.Floor(x) - math.Trunc(x*3)
		b = min(b, x*x-float64(y))
		c = max(c, y*2-float32(x))
		i += int(x * 100)
		u ^= uint32(math.Abs(x))
		a -= float64(k) / 8
		c += float32(int32(k))
		if x != x || y < 0 || !(x < float64(y)) {
			n++
		}
		a = math.Copysign(a, x)
	}
	return
}

//go:noinline
func FMA(a, b, c []float64) (s float64) {
	for i := range a {
		s = math.FMA(a[i], b[i], s) + c[i]
		s -= a[i] * c[i]
		s = a[i]*b[i] - s/3
	}
	return
}

// Folds has more floats at once than registers.
//
//go:noinline
func Folds(v []float64) (s float64) {
	for i := 0; i+20 <= len(v); i += 20 {
		w := v[i : i+20]
		a, b, c, d, e := w[0]*1.5, w[1]+w[0], w[2]-3, w[3]*w[1], w[4]+0.5
		f, g, h, j, k := w[5]*a, w[6]+b, w[7]-c, w[8]*d, w[9]+e
		l, m, n, o, p := w[10]*f, w[11]+g, w[12]-h, w[13]*j, w[14]+k
		q, r, t, u, x := w[15]*l, w[16]+m, w[17]-n, w[18]*o, w[19]+p
		s = s/2 + (a-x)/(b+u) + (c-t)/(d+r) + (e-q)/(f+p) + (g-o)/(h+n) + (j-m)/(k+l)
	}
	return
}

type Rec struct {
	ID    int32
	Kind  uint8
	OK    bool
	Score float32
	Next  *Rec
}

// Best returns a pointer, and steps over a nil in the list.
//
//go:noinline
func Best(list []*Rec, kind uint8) (best *Rec, n int) {
	for _, r := range list {
		if r.Kind != kind && !r.OK {
			continue
		}
		n++
		if best == nil || r.Score > best.Score {
			best = r
		}
	}
	return
}

//go:noinline
func Chain(r *Rec, k int) (*Rec, int32) {
	s := int32(0)
	for ; k > 0; k-- {
		r.Score += float32(k)
		r.OK = !r.OK
		s = s*31 + r.ID
		r = r.Next
	}
	return r, s
}

// Many has more arguments than most, some of them unused.
//
//go:noinline
func Many(a int, b float64, c []byte, d uint8, e int16, f float32, g bool, h, _ uint32) (int, float64, uint8, int16, float32, bool, uint32) {
	for i, x := range c {
		a += int(x) * i
		b *= 1.0000001
		d ^= x
		e = e<<1 | int16(x>>7)
		f += float32(d)
		if g {
			h++
		}
		g = g != (x&1 == 1)
	}
	return a, b, d, e, f, g, h
}

// Spread has arguments on the stack, where Go puts those its registers have no
// room for: n and k on amd64, n of both on arm64 too.
//
//go:noinline
func Spread(a, b, c []int32, n int, k int8) (s int64) {
	for i := 0; i < n; i++ {
		s += int64(a[i]) * int64(k)
		c[i] = b[i] ^ int32(s)
	}
	return
}

// Spill is Spread where arm64's registers are full as well.
//
//go:noinline
func Spill(_, _, _, _, _ string, a []uint16, b *[8]float32, k int16, f float32, _, _, _, _, _, _, _, _, _, _, _, _, _, _, g float64) (s float64) {
	for i, x := range a {
		b[i&7] += float32(int16(x)/k) * f
		s += float64(b[i&7]) * g
	}
	return
}

// Find leaves two loops at once, or starts the outer one again.
//
//go:noinline
func Find(grid []uint8, w int) (x, y, seen int) {
outer:
	for y = 0; (y+1)*w <= len(grid); y++ {
		row := grid[y*w : (y+1)*w]
		for x = range row {
			seen++
			switch {
			case row[x] == 255:
				break outer
			case row[x] > 200:
				continue outer
			}
		}
	}
	return
}

//go:noinline
func Reverse(p []uint16) {
	for i, j := 0, len(p)-1; i < j; i, j = i+1, j-1 {
		p[i], p[j] = p[j], p[i]
	}
}

// Window checks slices with three indexes.
//
//go:noinline
func Window(p []int32, w int) (best int64, at int) {
	best = math.MinInt64
	for i := 0; i+w <= len(p); i += 3 {
		s := int64(0)
		for _, v := range p[i : i+w : len(p)] {
			s += int64(v)
		}
		if s > best {
			best, at = s, i
		}
	}
	return
}

//go:noinline
func CountStr(s string, c byte) (n, last int) {
	last = -1
	for i := 0; i < len(s); i++ {
		if s[i] == c {
			n++
			last = i
		}
	}
	return
}

// Fill writes before it panics.
//
//go:noinline
func Fill(p []int, n, v int) int {
	for i := 0; i < n; i++ {
		p[i] = v
		v = v*5 + 1
	}
	return v
}

//go:noinline
func Life(dst, src []uint8, w, h int) (alive int) {
	for y := 1; y < h-1; y++ {
		for x := 1; x < w-1; x++ {
			n := src[(y-1)*w+x-1] + src[(y-1)*w+x] + src[(y-1)*w+x+1] + src[y*w+x-1] + src[y*w+x+1] + src[(y+1)*w+x-1] + src[(y+1)*w+x] + src[(y+1)*w+x+1]
			v := uint8(0)
			if n == 3 || n == 2 && src[y*w+x] == 1 {
				v = 1
				alive++
			}
			dst[y*w+x] = v
		}
	}
	return
}

//go:noinline
func Mandel(w, h, limit int) (total int) {
	for py := range h {
		for px := range w {
			x0, y0 := float64(px)/float64(w)*3.5-2.5, float64(py)/float64(h)*2-1
			x, y := 0.0, 0.0
			i := 0
			for ; i < limit && x*x+y*y <= 4; i++ {
				x, y = x*x-y*y+x0, 2*x*y+y0
			}
			total += i
		}
	}
	return
}

type Pair struct{ A, B uint64 }

func mix(h uint64, p Pair) uint64 {
	h = (h^p.A)*0x100000001b3 + p.B
	return h ^ h>>29
}

// Mix goes over elements of 16 bytes by the address of the next one, which Go
// keeps as a number: Forge leaves it to Go, or a collection at a yield would
// not see what the number is the address of.
//
//go:noinline
func Mix(ps []Pair) (h uint64) {
	for _, p := range ps {
		h = mix(h, p)
	}
	return
}

// Two is Mix with a loop after it, which keeps its slice no longer.
//
//go:noinline
func Two(ps []Pair, n *Node) (h uint64) {
	for _, p := range ps {
		h = mix(h, p)
	}
	for ; n != nil; n = n.Next {
		h += uint64(n.V)
	}
	return
}

// MixAt is Mix by index: every address it makes is a pointer.
//
//go:noinline
func MixAt(ps []Pair) (h uint64) {
	for i := range ps {
		p := ps[i]
		h = mix(h, p)
	}
	return
}

// Rows has few turns, but each copies 2048 bytes: it lets others run too.
//
//go:noinline
func Rows(t *[65][2048]byte) {
	for i := 0; i < 64; i++ {
		t[i] = t[i+1]
	}
}
