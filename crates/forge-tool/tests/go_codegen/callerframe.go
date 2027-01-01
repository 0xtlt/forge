// Parameters and results that Go keeps in the caller's frame: arrays, large
// structs and what no register is left for. The code reads them, changes them
// and returns them, with and without loops and calls.
package main

import "fmt"

type wrapped struct{ value float64 }

func (a wrapped) add(b wrapped) wrapped   { return wrapped{a.value + b.value} }
func (a wrapped) times(b float64) wrapped { return wrapped{float64(a.value * b)} }

//go:noinline
func FrameMatrix(m [9]float64, x, y, z wrapped) (wrapped, wrapped, wrapped) {
	return x.times(m[0]).add(y.times(m[1])).add(z.times(m[2])),
		x.times(m[3]).add(y.times(m[4])).add(z.times(m[5])),
		x.times(m[6]).add(y.times(m[7])).add(z.times(m[8]))
}

//go:noinline
func FramePolynomial(a [4]int64, x int64) int64 {
	r := x
	r = r*a[0] + a[1]
	r = r*a[2] - a[3]
	r = r*a[1] + a[0]
	r = r*a[3] - a[2]
	r = r*a[0] + a[3]
	r = r*a[1] - a[2]
	r = r*a[2] + a[1]
	r = r*a[3] - a[0]
	return r
}

//go:noinline
func FrameResults(a [5]int32, n int) (b [7]int32) {
	for i := 0; i < n; i++ {
		b[i%7] = b[(i+3)%7]*a[i%5] + a[2] + int32(i)
	}
	return
}

//go:noinline
func FrameChanged(a [6]uint64, n int) uint64 {
	for i := 0; i < n; i++ {
		a[i%6] = a[(i+1)%6]*31 + a[5]
		a[2] ^= uint64(i) * a[0]
	}
	return a[0] ^ a[1]<<1 ^ a[2]<<2 ^ a[3]<<3 ^ a[4]<<4 ^ a[5]<<5
}

type record struct {
	scale float64
	data  [5]float64
	count int64
}

//go:noinline
func FrameStruct(r record, n int) (record, float64) {
	sum := 0.0
	for i := 0; i < n; i++ {
		r.data[i%5] += float64(r.scale * r.data[2])
		sum += r.data[(i+1)%5]
		r.count += int64(i) * 3
	}
	return r, sum
}

//go:noinline
func grow(n int) int {
	var b [512]byte
	b[n&511] = 1
	if n > 0 {
		return grow(n-1) + int(b[(n+1)&511])
	}
	return 0
}

//go:noinline
func FrameCalls(a [6]int64, n int) int64 {
	r := int64(0)
	for i := 0; i < n; i++ {
		r += a[i%6] * int64(grow(i*8)+1)
		a[3] += r
		r = r*5 + a[1]*a[3] - a[4]
	}
	return r
}

func main() {
	for k := range 4 {
		done := make(chan bool)
		go func() {
			var m [9]float64
			var a [4]int64
			var b [5]int32
			var c [6]uint64
			var d [6]int64
			r := record{scale: 0.5, count: int64(k)}
			for i := range 9 {
				m[i] = float64(i*7+k) / 4
				a[i%4] += int64(i*3 - k)
				b[i%5] -= int32(i*5 + k)
				c[i%6] += uint64(i*11 + k)
				d[i%6] += int64(i - k)
				r.data[i%5] += float64(i + k)
			}
			fmt.Println(FrameMatrix(m, wrapped{1}, wrapped{10}, wrapped{100}))
			fmt.Println(FramePolynomial(a, 3), FrameResults(b, 40), FrameChanged(c, 40))
			fmt.Println(FrameCalls(d, 30))
			fmt.Println(FrameStruct(r, 30))
			// Each callee had its own copy.
			fmt.Println(m, a, b, c, d, r)
			done <- true
		}()
		<-done
	}
}
