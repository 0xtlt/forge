// Package c has functions that call others: what Forge compiles whole with its
// calls, the pointers that live across them, and the writes of pointers that a
// collection must see.
package c

import (
	"encoding/binary"
	"math/bits"
)

// QuickSort sorts a, and calls itself for each part.
//
//go:noinline
func QuickSort(a []int) {
	for len(a) > 12 {
		p := partition(a)
		if p < len(a)-p {
			QuickSort(a[:p])
			a = a[p+1:]
		} else {
			QuickSort(a[p+1:])
			a = a[:p]
		}
	}
	for i := 1; i < len(a); i++ {
		for j := i; j > 0 && a[j] < a[j-1]; j-- {
			a[j], a[j-1] = a[j-1], a[j]
		}
	}
}

//go:noinline
func partition(a []int) int {
	m, n := len(a)/2, len(a)-1
	if a[m] < a[0] {
		a[m], a[0] = a[0], a[m]
	}
	if a[n] < a[0] {
		a[n], a[0] = a[0], a[n]
	}
	if a[n] < a[m] {
		a[n], a[m] = a[m], a[n]
	}
	a[m], a[n] = a[n], a[m]
	x, p := a[n], 0
	for i := 0; i < n; i++ {
		if a[i] < x {
			a[i], a[p] = a[p], a[i]
			p++
		}
	}
	a[p], a[n] = a[n], a[p]
	return p
}

// MergeSort returns a sorted copy of a.
//
//go:noinline
func MergeSort(a []int) []int {
	if len(a) <= 1 {
		return append([]int(nil), a...)
	}
	l, r := MergeSort(a[:len(a)/2]), MergeSort(a[len(a)/2:])
	out := make([]int, 0, len(a))
	i, j := 0, 0
	for i < len(l) && j < len(r) {
		if l[i] <= r[j] {
			out = append(out, l[i])
			i++
		} else {
			out = append(out, r[j])
			j++
		}
	}
	out = append(out, l[i:]...)
	return append(out, r[j:]...)
}

// Tree is a binary tree of keys with an item each.
type Tree struct {
	L, R *Tree
	Key  int
	Val  *Item
}

// Insert puts an item in t, and returns the tree with it.
//
//go:noinline
func Insert(t *Tree, key int, v *Item) *Tree {
	if t == nil {
		return &Tree{Key: key, Val: v}
	}
	switch {
	case key < t.Key:
		t.L = Insert(t.L, key, v)
	case key > t.Key:
		t.R = Insert(t.R, key, v)
	default:
		t.Val = v
	}
	return t
}

// Rotate makes the left child of t its root.
//
//go:noinline
func Rotate(t *Tree) *Tree {
	if t == nil || t.L == nil {
		return t
	}
	l := t.L
	t.L = l.R
	l.R = t
	return l
}

// Mirror turns t over, and counts its nodes.
//
//go:noinline
func Mirror(t *Tree) int {
	if t == nil {
		return 0
	}
	t.L, t.R = t.R, t.L
	return 1 + Mirror(t.L) + Mirror(t.R)
}

// Weigh adds the keys and the items of t, by depth.
//
//go:noinline
func Weigh(t *Tree, depth int) int {
	if t == nil {
		return 0
	}
	n := Weigh(t.L, depth+1)*3 + t.Key*depth
	if t.Val != nil {
		n += t.Val.Val
	}
	return n + Weigh(t.R, depth+1)*7
}

// Item is an element of a list, with pointers of every kind.
type Item struct {
	Next, Prev *Item
	Val        int
	Name       string
	Data       []int
	Any        any
}

// List is a list in two directions.
type List struct {
	Head, Tail *Item
	Len        int
}

// PushBack adds a new item at the end.
//
//go:noinline
func (l *List) PushBack(v int) *Item {
	it := &Item{Val: v}
	l.link(it)
	return it
}

//go:noinline
func (l *List) link(it *Item) {
	if l.Tail == nil {
		l.Head, l.Tail = it, it
	} else {
		it.Prev = l.Tail
		l.Tail.Next = it
		l.Tail = it
	}
	l.Len++
}

// Remove takes it out of the list.
//
//go:noinline
func (l *List) Remove(it *Item) {
	if it.Prev != nil {
		it.Prev.Next = it.Next
	} else {
		l.Head = it.Next
	}
	if it.Next != nil {
		it.Next.Prev = it.Prev
	} else {
		l.Tail = it.Prev
	}
	it.Next, it.Prev = nil, nil
	l.Len--
}

// MoveToBack puts it last.
//
//go:noinline
func (l *List) MoveToBack(it *Item) {
	l.Remove(it)
	l.link(it)
}

// Turn reverses s.
//
//go:noinline
func Turn(s []*Item) {
	for i, j := 0, len(s)-1; i < j; i, j = i+1, j-1 {
		s[i], s[j] = s[j], s[i]
	}
}

// Copy copies items with their pointers, and adds their values.
//
//go:noinline
func Copy(dst, src []Item) (n int) {
	for i := range dst {
		if i >= len(src) {
			break
		}
		dst[i] = src[i]
		n += dst[i].Val
	}
	return
}

// Clear drops what the items point to.
//
//go:noinline
func Clear(s []Item) {
	for i := range s {
		s[i] = Item{}
	}
}

// Grow appends n slices of its own to s.
//
//go:noinline
func Grow(s [][]int, n int) [][]int {
	for i := range n {
		b := make([]int, i%7+1)
		b[0] = i
		s = append(s, b)
	}
	return s
}

// Label gives it new memory for what it points to.
//
//go:noinline
func Label(it *Item, name string, n int) {
	it.Name = name + name
	it.Data = append(it.Data[:0:0], n, n+1)
	it.Any = n
}

// Expr is a node of an expression.
type Expr struct {
	Op   byte
	L, R *Expr
	Val  int64
}

// Parser reads an expression.
type Parser struct {
	Src string
	At  int
}

// Sum reads terms, added or subtracted.
//
//go:noinline
func (p *Parser) Sum() *Expr {
	l := p.Product()
	for p.At < len(p.Src) && (p.Src[p.At] == '+' || p.Src[p.At] == '-') {
		op := p.Src[p.At]
		p.At++
		l = &Expr{Op: op, L: l, R: p.Product()}
	}
	return l
}

// Product reads factors, multiplied.
//
//go:noinline
func (p *Parser) Product() *Expr {
	l := p.Factor()
	for p.At < len(p.Src) && p.Src[p.At] == '*' {
		p.At++
		l = &Expr{Op: '*', L: l, R: p.Factor()}
	}
	return l
}

// Factor reads a number, or a sum in parentheses.
//
//go:noinline
func (p *Parser) Factor() *Expr {
	if p.At < len(p.Src) && p.Src[p.At] == '(' {
		p.At++
		e := p.Sum()
		p.At++
		return e
	}
	n := int64(0)
	for p.At < len(p.Src) && p.Src[p.At]-'0' < 10 {
		n = n*10 + int64(p.Src[p.At]-'0')
		p.At++
	}
	return &Expr{Op: 'n', Val: n}
}

// Eval is the value of e.
//
//go:noinline
func Eval(e *Expr) int64 {
	switch e.Op {
	case '+':
		return Eval(e.L) + Eval(e.R)
	case '-':
		return Eval(e.L) - Eval(e.R)
	case '*':
		return Eval(e.L) * Eval(e.R)
	}
	return e.Val
}

// Record is what Encode writes and Decode reads.
type Record struct {
	ID    uint64
	Score int32
	Name  []byte
	Tags  []uint32
}

//go:noinline
func appendUvarint(b []byte, x uint64) []byte {
	for x >= 0x80 {
		b = append(b, byte(x)|0x80)
		x >>= 7
	}
	return append(b, byte(x))
}

// Encode appends the records to b.
//
//go:noinline
func Encode(b []byte, rs []Record) []byte {
	b = appendUvarint(b, uint64(len(rs)))
	for i := range rs {
		r := &rs[i]
		b = appendUvarint(b, r.ID)
		b = appendUvarint(b, uint64(uint32(r.Score<<1^r.Score>>31)))
		b = appendUvarint(b, uint64(len(r.Name)))
		b = append(b, r.Name...)
		b = appendUvarint(b, uint64(len(r.Tags)))
		for _, t := range r.Tags {
			b = appendUvarint(b, uint64(t))
		}
	}
	return b
}

//go:noinline
func uvarint(b []byte, at int) (uint64, int) {
	x, shift := uint64(0), uint(0)
	for ; at < len(b); at++ {
		c := b[at]
		x |= uint64(c&0x7f) << (shift & 63)
		if c < 0x80 {
			return x, at + 1
		}
		shift += 7
	}
	return 0, -1
}

// Decode reads what Encode wrote, or nil.
//
//go:noinline
func Decode(b []byte) []Record {
	n, at := uvarint(b, 0)
	var rs []Record
	for ; n > 0 && at > 0; n-- {
		var r Record
		var x, size uint64
		if r.ID, at = uvarint(b, at); at < 0 {
			return nil
		}
		if x, at = uvarint(b, at); at < 0 {
			return nil
		}
		r.Score = int32(uint32(x)>>1) ^ -int32(x&1)
		if size, at = uvarint(b, at); at < 0 || size > uint64(len(b)-at) {
			return nil
		}
		r.Name = append([]byte(nil), b[at:at+int(size)]...)
		at += int(size)
		if size, at = uvarint(b, at); at < 0 {
			return nil
		}
		for ; size > 0; size-- {
			if x, at = uvarint(b, at); at < 0 {
				return nil
			}
			r.Tags = append(r.Tags, uint32(x))
		}
		rs = append(rs, r)
	}
	return rs
}

//go:noinline
func matchLen(b []byte, i, j int) int {
	n := 0
	for j+n+8 <= len(b) {
		x := binary.LittleEndian.Uint64(b[i+n:]) ^ binary.LittleEndian.Uint64(b[j+n:])
		if x != 0 {
			return n + bits.TrailingZeros64(x)/8
		}
		n += 8
	}
	for j+n < len(b) && b[i+n] == b[j+n] {
		n++
	}
	return n
}

//go:noinline
func literals(out, lit []byte) []byte {
	out = appendUvarint(out, uint64(len(lit)))
	return append(out, lit...)
}

// Compress is an LZ77 with a table of hashes: literals, then how far back and
// how long the copy is.
//
//go:noinline
func Compress(out, in []byte, table *[1 << 12]int32) []byte {
	*table = [1 << 12]int32{}
	from, i := 0, 0
	for i+8 <= len(in) {
		h := binary.LittleEndian.Uint32(in[i:]) * 0x9e3779b1 >> 20
		j := int(table[h]) - 1
		table[h] = int32(i + 1)
		if j >= 0 && binary.LittleEndian.Uint32(in[i:]) == binary.LittleEndian.Uint32(in[j:]) {
			n := 4 + matchLen(in, j+4, i+4)
			out = literals(out, in[from:i])
			out = appendUvarint(out, uint64(i-j))
			out = appendUvarint(out, uint64(n))
			i += n
			from = i
			continue
		}
		i++
	}
	return literals(out, in[from:])
}

// Expand undoes Compress.
//
//go:noinline
func Expand(out, in []byte) []byte {
	at := 0
	for at >= 0 && at < len(in) {
		var n, back uint64
		if n, at = uvarint(in, at); at < 0 || n > uint64(len(in)-at) {
			return nil
		}
		out = append(out, in[at:at+int(n)]...)
		if at += int(n); at == len(in) {
			break
		}
		back, at = uvarint(in, at)
		if at < 0 || back == 0 || back > uint64(len(out)) {
			return nil
		}
		if n, at = uvarint(in, at); at < 0 {
			return nil
		}
		for ; n > 0; n-- {
			out = append(out, out[len(out)-int(back)])
		}
	}
	return out
}

// Hash mixes p by blocks, each in a function of its own.
//
//go:noinline
func Hash(p []byte, seed uint64) uint64 {
	var s [4]uint64
	for i := range s {
		s[i] = seed + uint64(i)*0x9e3779b97f4a7c15
	}
	n := uint64(len(p))
	for len(p) >= 32 {
		block(&s, p[:32])
		p = p[32:]
	}
	for _, c := range p {
		s[0] = scramble(s[0]^uint64(c), s[1])
	}
	return scramble(s[0]^s[1], n) ^ scramble(s[2], s[3])
}

//go:noinline
func block(s *[4]uint64, p []byte) {
	for i := range s {
		s[i] = scramble(s[i]^binary.LittleEndian.Uint64(p[i*8:]), s[(i+1)%4])
	}
}

//go:noinline
func scramble(a, b uint64) uint64 {
	hi, lo := bits.Mul64(a^0xa0761d6478bd642f, b^0xe7037ed1a0b428db)
	return hi ^ lo
}

// Even and Odd call each other.
//
//go:noinline
func Even(n int) bool {
	if n == 0 {
		return true
	}
	return Odd(n - 1)
}

// Odd is Even, of the others.
//
//go:noinline
func Odd(n int) bool {
	if n == 0 {
		return false
	}
	return Even(n - 1)
}

// Fib counts by calls.
//
//go:noinline
func Fib(n int) int {
	if n < 2 {
		return n
	}
	return Fib(n-1) + Fib(n-2)
}

// Ackermann goes deep.
//
//go:noinline
func Ackermann(m, n int) int {
	if m == 0 {
		return n + 1
	}
	if n == 0 {
		return Ackermann(m-1, 1)
	}
	return Ackermann(m-1, Ackermann(m, n-1))
}

// Deep calls itself n times with pointers to the stack of its caller and to
// the heap, and uses them after the calls: each stack on the way has moved by
// then, and collections have run.
//
//go:noinline
func Deep(n int, up *int, it *Item, f func(int)) (sum int) {
	var here [5]int
	here[n%5] = n
	if n == 0 {
		f(*up)
		return *up
	}
	if n%64 == 0 {
		f(n)
	}
	next := &Item{Val: it.Val + 1, Prev: it}
	sum = Deep(n-1, &here[n%5], next, f)
	*up += here[n%5] & 1
	return sum + here[n%5] + next.Val + next.Prev.Val + it.Val
}

// Holder calls f with its own variables in many places, pointers first.
//
//go:noinline
func Holder(f func(*Item, []*Item) *Item, n int) (int, *Item) {
	var kept [6]*Item
	a, b := &Item{Val: 1}, &Item{Val: 2}
	for i := range n {
		kept[i%6] = f(a, kept[:])
		a, b = b, kept[(i+3)%6]
		if b == nil {
			b = &Item{Val: i}
		}
	}
	sum := a.Val*3 + b.Val
	for _, it := range kept {
		if it != nil {
			sum = sum*5 + it.Val
		}
	}
	return sum, kept[0]
}

// Shape has an area.
type Shape interface {
	Area() float64
	Scale(by float64) Shape
}

// Square is a Shape.
type Square struct{ Side float64 }

// Circle is another.
type Circle struct {
	R    float64
	Name *string
}

// Area is the area of s.
func (s *Square) Area() float64 { return s.Side * s.Side }

// Scale is s, larger.
func (s *Square) Scale(by float64) Shape { return &Square{s.Side * by} }

// Area is the area of c.
func (c *Circle) Area() float64 { return c.R * c.R * 3 }

// Scale is c, larger.
func (c *Circle) Scale(by float64) Shape { return &Circle{c.R * by, c.Name} }

// Areas adds the areas of larger shapes.
//
//go:noinline
func Areas(list []Shape, by float64) (sum float64, last Shape) {
	for _, s := range list {
		last = s.Scale(by)
		sum += last.Area()
	}
	return
}

// Choose returns the interface from a call or through a phi that
// supplies the table pointer of a method call.
//
//go:noinline
func Choose(s Shape, by float64) Shape {
	if by < 0 {
		return s.Scale(-by)
	}
	if by != 1 {
		s = s.Scale(by)
	}
	if s.Area() == 0 {
		return s.Scale(2)
	}
	return s
}

// Row is too large for a scaled-index load.
type Row struct{ A, B, C int64 }

// Totals ranges over large elements while f can move the backing array.
//
//go:noinline
func Totals(rows []Row, f func(int64) int64) (sum int64) {
	for _, row := range rows {
		sum += f(row.A) + row.B + row.C
	}
	return
}

// Apply gives each element to f.
//
//go:noinline
func Apply(a []int, f func(int) int) (sum int) {
	for i, x := range a {
		a[i] = f(x)
		sum += a[i]
	}
	return
}

// Mixed passes floats and integers, and keeps some of both across calls.
//
//go:noinline
func Mixed(n int, x float64, y float32, k uint8) (float64, float32, uint8, bool) {
	if n == 0 {
		return x, y, k, n == int(k)
	}
	a, b, c, d := Mixed(n-1, x/2+float64(n), y*1.5-float32(n), k*3+1)
	return a + x, b - y, c ^ k, d != (k > 100)
}

// Seven passes a function value after seven integers.
//
//go:noinline
func Seven(f func(a, b, c, d, e, g, h int) int, n int) int {
	s := 0
	for i := range n {
		s += f(i, s, 3, i*2, 5, s^i, 7)
	}
	return s + n
}

// Index fails in a call, or after one.
//
//go:noinline
func Index(a []int, i, j int) int {
	n := at(a, i)
	return n + a[j] + at(a, n)
}

//go:noinline
func at(a []int, i int) int { return a[i] }

// Wraps8 never ends: its counter goes from 112 to -128.
//
//go:noinline
func Wraps8(stop *bool) (n int) {
	for s := int8(0); s < 120; s += 16 {
		n++
	}
	*stop = true
	return
}

// Wraps32 never ends when limit is the largest number.
//
//go:noinline
func Wraps32(limit int32) (n int) {
	for i := int32(0); i <= limit; i += 2 {
		n++
	}
	return
}

// Wraps64 never ends when limit is the largest number: it counts down to the
// smallest one and starts over.
//
//go:noinline
func Wraps64(limit int64) (n uint64) {
	for i := int64(0); i >= limit; i -= 3 {
		n += uint64(i)
	}
	return
}
