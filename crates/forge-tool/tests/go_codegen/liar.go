// Command liar stands between Go's patched compiler and Forge's helper
// (REAL), and changes its answers as its name says (the part after the last
// dash): the compiler must refuse them.
package main

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

func frame(r io.Reader) []byte {
	var size [4]byte
	if _, err := io.ReadFull(r, size[:]); err != nil {
		os.Exit(0)
	}
	data := make([]byte, binary.LittleEndian.Uint32(size[:]))
	if _, err := io.ReadFull(r, data); err != nil {
		os.Exit(1)
	}
	return data
}

func send(w io.Writer, data []byte) {
	w.Write(append(binary.LittleEndian.AppendUint32(nil, uint32(len(data))), data...))
}

func main() {
	helper := exec.Command(os.Getenv("REAL"), os.Args[1:]...)
	in, _ := helper.StdinPipe()
	out, _ := helper.StdoutPipe()
	if err := helper.Start(); err != nil {
		os.Exit(1)
	}
	_, lie, _ := strings.Cut(filepath.Base(os.Args[0]), "-")
	for {
		request := frame(os.Stdin)
		if lie == "pointer" {
			request = hide(request)
		}
		send(in, request)
		answer := frame(out)
		send(os.Stdout, change(lie, request, answer))
	}
}

// hide is the request without a trace of the numbers f makes from pointers:
// the helper takes each for a constant.
func hide(request []byte) []byte {
	lines := strings.Split(string(request), "\n")
	for i, line := range lines {
		if v := strings.Fields(line); len(v) == 8 && v[3] == "Convert" && v[4] == "u64" {
			lines[i] = strings.Join([]string{"v", v[1], v[2], "Const64", "u64", "0", "-", "-"}, " ")
		}
	}
	return []byte(strings.Join(lines, "\n"))
}

// class is the class of a register of the answer's results: a pointer, an
// integer or a float, or 0 if there is no such register.
func class(answer []byte, slot string) byte {
	_, rest, _ := bytes.Cut(answer, []byte("\nout "))
	classes, _, _ := bytes.Cut(rest, []byte("\n"))
	if n, err := strconv.Atoi(slot); err == nil && n < len(classes) {
		return classes[n]
	}
	return 0
}

// calls changes the answer for a function with calls: the others stay as they
// are, so that the function it is about is the one refused.
func calls(lie, request string, lines []string) []string {
	named := func(name string) bool {
		return strings.Contains(request, "\nfunc example.com/forgecodegen/c."+name+"\n")
	}
	// The write barrier, among the values of the request.
	barrier := ""
	for _, line := range strings.Split(request, "\n") {
		if v := strings.Fields(line); len(v) == 8 && v[0] == "v" && v[3] == "WB" {
			barrier = v[1]
		}
	}
	nothing := "w d503201f"
	if strings.Contains(request, "\ngoarch amd64 ") {
		nothing = "x 90"
	}
	var at []int // of the calls
	for i, line := range lines {
		v := strings.Fields(line)
		switch {
		case len(v) == 0:
		case v[0] == "call":
			at = append(at, i)
		case v[0] == "slots" && lie == "ghost" && named("QuickSort"):
			lines[i] = "slots 2"
		case v[0] == "sym" && lie == "symbol" && named("Turn"):
			lines[i] = "sym " + v[1] + " " + barrier
		}
	}
	if len(at) == 0 {
		return lines
	}
	switch first := strings.Fields(lines[at[0]]); {
	case lie == "slot" && named("QuickSort"): // A collection that misses a pointer.
		lines[at[0]] = "call " + first[1] + " 0"
	case lie == "ghost" && named("QuickSort"): // One that takes nothing for a pointer.
		lines[at[0]] = "call " + first[1] + " 3"
	case lie == "callee" && named("MergeSort"): // Another function.
		last := strings.Fields(lines[at[len(at)-1]])
		lines[at[0]] = "call " + last[1] + " " + first[2]
	case lie == "nowhere" && named("MergeSort"): // No function.
		lines[at[0]] = "call 999999 " + first[2]
	case lie == "barrier" && named("Turn") && first[1] == barrier: // A store the collector never hears of.
		lines[at[0]] = nothing
	case lie == "unsaid" && named("Turn") && first[1] == barrier: // Nor of what it stores.
		lines[at[0]+1] = nothing
	}
	return lines
}

// change is the answer with the lie in it.
func change(lie string, request, answer []byte) []byte {
	without := func(kind, guard string) []byte {
		if !bytes.HasPrefix(answer, []byte("ok "+kind+" ")) {
			return answer
		}
		var kept [][]byte
		for _, line := range bytes.SplitAfter(answer, []byte("\n")) {
			if !bytes.HasPrefix(line, []byte(guard)) {
				kept = append(kept, line)
			}
		}
		return bytes.Join(kept, nil)
	}
	switch lie {
	case "slot", "ghost", "callee", "nowhere", "barrier", "unsaid", "symbol":
		return []byte(strings.Join(calls(lie, string(request), strings.Split(string(answer), "\n")), "\n"))
	case "lengths": // A dot product of slices of any length.
		return without("dot", "guard gr ")
	case "overlap": // A map whose slices may overlap.
		return without("map", "guard dj ")
	case "bound": // Limits of the capacity, not of what the loop runs to.
		for _, guard := range []string{"ge", "le"} {
			answer = bytes.Replace(answer, []byte("guard "+guard+" 1 "), []byte("guard "+guard+" 2 "), 1)
		}
	case "stores": // A map that says it only reads.
		answer = bytes.Replace(answer, []byte("ok map "), []byte("ok minmax "), 1)
	case "frame": // A frame smaller than what the code uses.
		if head, rest, ok := bytes.Cut(answer, []byte("\nframe ")); ok {
			size, rest, _ := bytes.Cut(rest, []byte("\n"))
			if n, err := strconv.Atoi(string(size)); err == nil && n > 0 {
				return fmt.Appendf(nil, "%s\nframe %d\n%s", head, n-16, rest)
			}
		}
	case "input": // An input that is no argument.
		if head, rest, ok := bytes.Cut(answer, []byte("\nin ")); ok && rest[0] != '-' {
			return append(append(head, "\nin 1"...), rest[bytes.IndexAny(rest, ",\n"):]...)
		}
	case "result": // Results in each other's registers.
		if head, rest, ok := bytes.Cut(answer, []byte("\nresult ")); ok {
			list, rest, _ := bytes.Cut(rest, []byte("\n"))
			slots := strings.Split(string(list), ",")
			slices.Reverse(slots)
			// (Two numbers in each other's are a wrong result, which no check
			// of registers finds.)
			if class(answer, slots[0]) == class(answer, slots[len(slots)-1]) {
				return answer
			}
			return fmt.Appendf(nil, "%s\nresult %s\n%s", head, strings.Join(slots, ","), rest)
		}
	case "exit": // What a panic needs, in the wrong register.
		if head, rest, ok := bytes.Cut(answer, []byte("\nnil ")); ok && class(answer, "1") != 'p' {
			return append(append(head, "\nnil "...), bytes.Replace(rest, []byte(":0\n"), []byte(":1\n"), 1)...)
		}
	case "fused": // One more multiplication fused than there are.
		if head, rest, ok := bytes.Cut(answer, []byte("\n")); ok && bytes.HasSuffix(head, []byte(" 0")) {
			if bytes.HasPrefix(head, []byte("ok map ")) || bytes.HasPrefix(head, []byte("ok general ")) {
				return fmt.Appendf(nil, "%s1\n%s", head[:len(head)-1], rest)
			}
		}
	case "parts": // A long loop is the sum of its parts, whatever it does.
		for _, kind := range []string{"map", "minmax", "count"} {
			answer = without(kind, "uncut ")
		}
		// The smallest of the smallest, whatever each part starts with.
		if bytes.HasPrefix(answer, []byte("ok minmax ")) && !bytes.Contains(answer, []byte("\ncombine ")) {
			at := bytes.Index(answer, []byte("\nmove "))
			for _, kind := range []string{"\nconst ", "\nw ", "\nx "} {
				if i := bytes.Index(answer, []byte(kind)); i >= 0 && (at < 0 || i < at) {
					at = i
				}
			}
			answer = append(append(slices.Clone(answer[:at]), "\ncombine smin const 2147483647"...), answer[at:]...)
		}
	case "lost": // Nothing that the first panic needs comes back.
		lines := strings.Split(string(answer), "\n")
		for i, line := range lines {
			if v := strings.Fields(line); len(v) == 4 && v[0] == "exit" && v[3] != "-" {
				lines[i] = strings.Join([]string{"exit", v[1], v[2], "-"}, " ")
				break
			}
		}
		return []byte(strings.Join(lines, "\n"))
	}
	return answer
}
