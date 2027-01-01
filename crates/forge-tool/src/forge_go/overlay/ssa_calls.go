// The calls in Forge's whole functions, added to cmd/compile/internal/ssa by
// the compiler overlay that `forge go --forge-mode=forge` builds from the local
// GOROOT. It is not part of the Go distribution.
//
// The code of a whole function calls what the function calls, in the same
// registers. Package ssagen emits each call as Go's own CALL, with a stack map
// of its own. The collector and whatever moves the stack believe that map, so
// the pointers that must outlive a call are in variables of the wrapper, the
// pointer slots, and nowhere else. The helper chooses which ones each call's
// map names. Nothing here believes that: forgeFlow follows the pointers through
// the machine code, with code that shares nothing with the helper's (flow.rs).
//
// Go's write barrier is the same here as in Go's code, in the same order: the
// test of runtime.writeBarrier, gcWriteBarrierN for room in its buffer, the old
// and the new pointers into it, and only then the store. The writebarrier pass
// made all of it before the helper sees the function.

package ssa

import (
	"fmt"
	"math/bits"
	"strconv"
	"strings"

	"cmd/compile/internal/abi"
	"cmd/compile/internal/base"
	"cmd/compile/internal/ir"
	"cmd/compile/internal/types"
	"cmd/internal/obj"
	"cmd/internal/src"
)

// The most pointer slots of a function: the bits of ForgeCall.Slots.
const forgeMaxSlots = 64

// ForgeCall is a call in the code of a whole function.
type ForgeCall struct {
	Fn *obj.LSym // what it calls, or nil for what register Code has the address of
	// For how many pointers it makes room, when it is Go's write barrier.
	Room int
	// The registers, as package obj numbers them, of the address of the code
	// and of the function value, for Closure calls.
	Code, Value int16
	Closure     bool
	Pause       bool  // only when something wants the goroutine to stop
	Width       int64 // the bytes of the caller's frame it needs
	Pos         src.XPos
	Safepoint   bool   // the stack may move, and a collection run
	Slots       uint64 // the pointer slots that hold a pointer there
	Map         int    // the index of its stack map, which package liveness sets

	value   *Value
	passed  string // the classes of the function's arguments
	in, out string // the classes of what the call takes, and leaves
}

// forgeNever are the functions of the runtime that only Go's code may call:
// they look at the frame of their caller, or make it run twice.
var forgeNever = map[string]string{
	"runtime.deferproc":      "defer",
	"runtime.deferprocStack": "defer",
	"runtime.deferprocat":    "defer",
	"runtime.deferconvert":   "defer",
	"runtime.deferrangefunc": "defer",
	"runtime.deferreturn":    "defer",
	"runtime.gorecover":      "recover",
	"runtime.newproc":        "a go statement",
	"runtime.cgocall":        "cgo",
	"runtime.cgocallback":    "cgo",
	"runtime.asmcgocall":     "cgo",
}

// forgeTables gives the type of a pointer to the first words of interfaces that
// f uses as addresses or mixes with some. Go calls them numbers, for they lead
// to what no collection frees and nothing moves. To Forge's code they are
// pointers like any other. The function it returns takes that back.
func forgeTables(f *Func) func() {
	word := func(v *Value) bool { return v.Type.Kind() == types.TUINTPTR && !forgeConstant(v.Op) }
	joins := func(v *Value) bool { return v.Op == OpPhi || v.Op == OpCopy }
	var seeds []*Value
	into := map[*Value][]*Value{} // the phis and copies that take each value
	for _, b := range f.Blocks {
		for _, v := range b.Values {
			switch {
			case v.Op == OpOffPtr, v.Op == OpLoad, v.Op == OpStore, v.Op == OpNilCheck:
				if word(v.Args[0]) {
					seeds = append(seeds, v.Args[0])
				}
			case joins(v) && word(v):
				for _, a := range v.Args {
					if into[a] = append(into[a], v); a.Type.IsPtrShaped() {
						seeds = append(seeds, v)
					}
				}
			}
		}
	}
	// One return has the table of an interface as a pointer, and another one
	// as a number.
	var returns []*Value
	for _, b := range f.Blocks {
		if b.Kind == BlockRet && b.Controls[0] != nil && b.Controls[0].Op == OpMakeResult {
			returns = append(returns, b.Controls[0])
		}
	}
	// The words of different returns also join, at the caller.
	// An interface word may acquire its pointer type only when
	// the walk below reaches a phi. Connect the corresponding
	// return words now so the same proof reaches each of them.
	var out []*types.Type
	if len(returns) > 1 && f.OwnAux != nil && f.OwnAux.ABIInfo() != nil {
		out = abi.RegisterTypes(f.OwnAux.ABIInfo().OutParams())
	}
	first := make(map[int]*Value)
	for _, r := range returns {
		for i, a := range r.Args {
			if a.Type.Kind() != types.TUINTPTR {
				continue
			}
			if i < len(out) && out[i].IsPtrShaped() && word(a) {
				if b := first[i]; b == nil {
					first[i] = a
				} else if a != b {
					into[a] = append(into[a], b)
					into[b] = append(into[b], a)
				}
			}
			for _, other := range returns {
				if i < len(other.Args) && other.Args[i].Type.IsPtrShaped() {
					seeds = append(seeds, a)
					break
				}
			}
		}
	}
	old, seen := map[*Value]*types.Type{}, map[*Value]bool{}
	for _, seed := range seeds {
		if seen[seed] {
			continue
		}
		seen[seed] = true
		tables, known := []*Value{seed}, true
		add := func(v *Value) {
			if word(v) && !seen[v] {
				seen[v] = true
				tables = append(tables, v)
			}
		}
		for i := 0; i < len(tables); i++ {
			v := tables[i]
			for _, n := range into[v] {
				add(n)
			}
			switch {
			case joins(v):
				for _, a := range v.Args {
					add(a)
				}
			case v.Op != OpArgIntReg && v.Op != OpArg && v.Op != OpLoad && v.Op != OpSelectN && v.Op != OpAddr && v.Op != OpConstNil:
				known = false // It is computed.
			}
		}
		for _, v := range tables {
			if known {
				old[v], v.Type = v.Type, types.Types[types.TUNSAFEPTR]
			}
		}
	}
	return func() {
		for v, t := range old {
			v.Type = t
		}
	}
}

// forgeInFrame changes each question of f whether a pointer is to its own frame,
// which Go asks before it returns a slice it built there. Go compares it with
// the two ends of the frame. Forge's code has addresses of variables instead:
// the pointer is to one of those, or to none. The function it returns takes
// that back.
func forgeInFrame(f *Func) func() {
	var variables, asks []*Value
	seen := map[*ir.Name]bool{}
	less := func(v *Value, op Op) bool {
		return v.Op == OpSub64 && v.Args[1].Op == OpSP && v.Args[0].Op == op
	}
	for _, b := range f.Blocks {
		for _, v := range b.Values {
			switch {
			case v.Op == OpLocalAddr:
				if n, ok := v.Aux.(*ir.Name); ok && n.Class == ir.PAUTO && !seen[n] {
					seen[n] = true
					variables = append(variables, v)
				}
			case v.Op == OpLess64U && less(v.Args[0], OpConvert) && less(v.Args[1], OpGetCallerSP):
				asks = append(asks, v)
			}
		}
	}
	if len(asks) == 0 || len(variables) > 8 {
		return nil
	}
	type was struct {
		v *Value
		x [2]*Value
	}
	var old []was
	boolean, number := types.Types[types.TBOOL], types.Types[types.TUINTPTR]
	for _, v := range asks {
		b, x := v.Block, v.Args[0].Args[0]
		mem := v.Args[1].Args[0].Args[0]
		var in *Value
		for _, a := range variables {
			at := b.NewValue2A(v.Pos, OpLocalAddr, a.Type, a.Aux, a.Args[0], mem)
			off := b.NewValue2(v.Pos, OpSub64, number, x, b.NewValue2(v.Pos, OpConvert, number, at, mem))
			one := b.NewValue2(v.Pos, OpLeq64U, boolean, off, f.ConstInt64(number, a.Aux.(*ir.Name).Type().Size()))
			if in == nil {
				in = one
			} else {
				in = b.NewValue2(v.Pos, OpOrB, boolean, in, one)
			}
		}
		if in == nil {
			// Whether it is an address of the first page, which none is: the
			// code keeps the call that Go makes if so.
			off := b.NewValue2(v.Pos, OpSub64, number, x, f.ConstInt64(number, 1))
			in = b.NewValue2(v.Pos, OpLeq64U, boolean, off, f.ConstInt64(number, 4094))
		}
		old = append(old, was{v, [2]*Value{v.Args[0], v.Args[1]}})
		v.reset(OpCopy)
		v.AddArg(in)
	}
	return func() {
		for _, o := range old {
			o.v.reset(OpLess64U)
			o.v.AddArgs(o.x[0], o.x[1])
		}
	}
}

// forgeCallOf is v, a call or a write barrier of f, as Forge's code may have it,
// or why it may not.
func forgeCallOf(f *Func, v *Value) (*ForgeCall, string) {
	if v.Op == OpWB {
		if v.AuxInt < 1 || int(v.AuxInt) > len(ir.Syms.GCWriteBarrier) {
			return nil, "a write barrier of " + strconv.FormatInt(v.AuxInt, 10) + " pointers"
		}
		return &ForgeCall{Fn: ir.Syms.GCWriteBarrier[v.AuxInt-1], Room: int(v.AuxInt), Pos: v.Pos, Map: -1, value: v}, ""
	}
	aux, ok := v.Aux.(*AuxCall)
	if !ok || aux.ABIInfo() == nil || !v.Type.IsResults() {
		return nil, "a call of operation " + v.Op.String()
	}
	c := &ForgeCall{Width: v.AuxInt, Pos: v.Pos, Safepoint: true, Map: -1, value: v}
	first := 0 // of the arguments
	switch v.Op {
	case OpStaticCall:
		c.Fn = aux.Fn
		if c.Fn == nil {
			return nil, "a call of nothing"
		}
		if what := forgeNever[c.Fn.Name]; what != "" {
			return nil, what
		}
		c.Safepoint = c.Fn != ir.Syms.WBZero && c.Fn != ir.Syms.WBMove
	case OpClosureCall:
		c.Closure, first = true, 2
	case OpInterCall:
		first = 1
	default:
		return nil, "a call of operation " + v.Op.String()
	}
	if c.Fn == nil && base.Flag.Cfg.SpectreIndex {
		return nil, "an indirect call with -spectre"
	}
	if base.Flag.Cfg.Instrumenting {
		return nil, "instrumented calls"
	}
	info := aux.ABIInfo()
	if aux.ABI().Which() != obj.ABIInternal {
		return nil, "a call of another calling convention"
	}
	var args, results []*types.Type
	for _, a := range v.Args[first : len(v.Args)-1] {
		args = append(args, a.Type)
	}
	for i := range v.Type.NumFields() - 1 {
		results = append(results, v.Type.FieldType(i))
	}
	for _, n := range v.Block.Values {
		// Go has the table of an interface as a number or as a pointer, and
		// what reads it decides, for Go's stack maps too.
		if n.Op == OpSelectN && n.Args[0] == v && n.AuxInt >= 0 && int(n.AuxInt) < len(results) && forgeWord(n.Type) && forgeWord(results[n.AuxInt]) {
			results[n.AuxInt] = n.Type
		}
	}
	var why string
	if c.passed, why = forgePassed(f, info.InParams(), args); why != "" {
		return nil, "a call with " + why
	}
	if c.out, why = forgePassed(f, info.OutParams(), results); why != "" {
		return nil, "a call that returns " + why
	}
	c.in = c.passed
	if c.Fn == nil {
		// The helper puts them after the arguments. A function value goes to
		// the register Go's convention has for it, where no other may be yet.
		extra := "p"
		if c.Closure {
			extra = "pp"
			if f.Config.arch == "amd64" && forgeIntegers(c.in) == 7 {
				extra = "ipp"
			}
		}
		regs, ok := forgeRegs(f, c.in+extra)
		if !ok {
			return nil, "a call with many arguments"
		}
		c.Code = f.Config.registers[regs[len(regs)-1]].objNum
		if c.Closure {
			c.Value = f.Config.registers[regs[len(regs)-2]].objNum
		}
		c.in += extra
	}
	return c, ""
}

// forgeWord says whether t is a pointer or a number of its size.
func forgeWord(t *types.Type) bool { return t.IsPtrShaped() || t.Kind() == types.TUINTPTR }

// forgeIntegers counts the integers and pointers of classes.
func forgeIntegers(classes string) int {
	return strings.Count(classes, "p") + strings.Count(classes, "i")
}

// forgePassed gives the classes of what a call passes one way, when each part
// is in the register of Go's convention that Forge's has too: the next one of
// its kind.
func forgePassed(f *Func, params []abi.ABIParamAssignment, list []*types.Type) (string, string) {
	nint, ints, floats := len(f.Config.intParamRegs), 0, 0
	var classes []byte
	for _, p := range params {
		if len(p.Registers) == 0 && p.Type.Size() != 0 {
			return "", "values on the stack"
		}
		for _, r := range p.Registers {
			if len(classes) == len(list) {
				return "", "other registers"
			}
			class, float := forgeClass(list[len(classes)]), int(r) >= nint
			if class == 0 {
				return "", "a value of no register"
			}
			if float != (class == 's' || class == 'd') || float && int(r)-nint != floats || !float && int(r) != ints {
				return "", "other registers"
			}
			if float {
				floats++
			} else {
				ints++
			}
			classes = append(classes, class)
		}
	}
	if len(classes) != len(list) {
		return "", "other registers"
	}
	if f.Config.arch == "amd64" && (ints > 8 || floats > 14) {
		return "", "many values" // The next ones are not where Forge's code has them.
	}
	return string(classes), ""
}

// forgeCallAux tells the helper what a call is.
func forgeCallAux(c *ForgeCall) string {
	list := func(classes string) string {
		if classes == "" {
			return "-"
		}
		return classes
	}
	how, safepoint := "s", 0
	switch {
	case c.Closure:
		how = "c"
	case c.Fn == nil:
		how = "i"
	}
	if c.Safepoint {
		safepoint = 1
	}
	return fmt.Sprintf("call:%s:%s:%s:%d", how, list(c.passed), list(c.out), safepoint)
}

// forgeParseCall reads `call value slots`: one more place where the code calls
// what value v of f does.
func forgeParseCall(f *Func, hot map[ID]bool, v *Value, slots string, count int) (*ForgeCall, string) {
	if v == nil || !hot[v.Block.ID] || v.Op != OpWB && !v.Op.IsCall() {
		return nil, "a call of something else"
	}
	c, why := forgeCallOf(f, v)
	if why != "" {
		return nil, why
	}
	mask, err := strconv.ParseUint(slots, 16, 64)
	if err != nil || bits.Len64(mask) > count || mask != 0 && !c.Safepoint {
		return nil, "a call with other pointer slots"
	}
	c.Slots = mask
	return c, ""
}

// forgePause reads `pause slots`: where a loop of f calls the scheduler, if it
// or the collector wants the goroutine to stop.
func forgePause(f *Func, slots string, count int) (*ForgeCall, string) {
	mask, err := strconv.ParseUint(slots, 16, 64)
	if err != nil || bits.Len64(mask) > count {
		return nil, "a pause with other pointer slots"
	}
	return &ForgeCall{Fn: f.fe.Syslook("goschedguarded"), Pause: true, Pos: f.Entry.Pos, Safepoint: true, Slots: mask, Map: -1}, ""
}

// forgeAllCalled says whether the code misses a call of f on the way to its
// returns, or a write barrier with its test.
func forgeAllCalled(f *Func, hot map[ID]bool, items []ForgeItem) string {
	has, tests := map[*Value]bool{}, false
	for _, it := range items {
		if it.Call != nil {
			has[it.Call.value] = true
		}
		tests = tests || it.Kind == ForgeSymbol && it.Symbol == ir.Syms.WriteBarrier
	}
	for _, b := range f.Blocks {
		for _, v := range b.Values {
			if !hot[b.ID] || v.Op != OpWB && !v.Op.IsCall() {
				continue
			}
			if !has[v] {
				return "code without a call of " + v.LongString()
			}
			if v.Op == OpWB && !tests {
				return "a write barrier without its test"
			}
		}
	}
	return ""
}

// forgeCheckCalls checks what the code of a whole function f calls, and where
// its pointers are then.
func forgeCheckCalls(f *Func, hot map[ID]bool, w *forgeWhole, items []ForgeItem) string {
	calls := false
	for _, it := range items {
		calls = calls || it.Call != nil
	}
	if why := forgeAllCalled(f, hot, items); why != "" || !calls {
		if why == "" && w.slots != 0 {
			why = "pointer slots without a call"
		}
		return why
	}
	in, out := w.passes()
	return forgeFlow(f, items, in, out, w.frame, w.slots)
}

// What a register or a word of the frame has, as far as a collection and a move
// of the stack are concerned. Where two ways through the code meet, the larger
// holds.
const (
	forgeIsNumber = iota // computed from no address
	forgeIsStatic        // the address of something that never moves
	forgeIsLoaded        // read from memory since the last call: a pointer or not
	forgeIsPointer
	forgeIsOld   // read from memory before a call: no pointer anymore
	forgeIsStale // a pointer from before a call: it may lead nowhere
	forgeIsNothing
)

// forgeHeld is what is known at a place in the code.
type forgeHeld struct {
	regs    [32]uint8 // as the instruction set numbers them
	vectors uint32    // those with a value
	words   [forgeMaxFrame / 8]uint8
	slots   uint64 // the pointer slots with a pointer
	// The registers with the address of the room that the write barrier made,
	// and the pointers that are still to go there.
	room, owed uint32
}

// join adds what holds on another way to the same place.
func (h *forgeHeld) join(o *forgeHeld) {
	for i := range h.regs {
		h.regs[i] = max(h.regs[i], o.regs[i])
	}
	for i := range h.words {
		h.words[i] = max(h.words[i], o.words[i])
	}
	h.vectors &= o.vectors
	h.slots &= o.slots
	h.room &= o.room
	h.owed |= o.owed
}

func (h *forgeHeld) set(reg int, is uint8) {
	h.regs[reg] = is
	h.room &^= 1 << reg
}

// forgeEach calls do for each register of mask.
func forgeEach(mask uint32, do func(int)) {
	for ; mask != 0; mask &= mask - 1 {
		do(bits.TrailingZeros32(mask))
	}
}

// forgeAct is what one instruction does with registers, which are the bits of
// these sets, and with memory.
type forgeAct struct {
	reads, writes   uint32
	vreads, vwrites uint32
	// What it makes is an address if one of these is, or if it loads one
	// (addresses). A vector's bits are none.
	from      uint32
	addresses bool
	vector    bool
	copies    bool // it copies a register, and no more
	chooses   bool // it makes one of those it reads: no matter that the other has nothing, until something uses it
	loads     bool
	stores    bool
	// Its operand in memory: the registers of the address, the one the offset
	// counts from (-1 when there is none or an index too), and its size.
	memory bool
	base   uint32
	from0  int
	offset int64
	size   int64
	steps  uint32 // the registers of the address it changes
	frame  bool   // the operand is in the frame, at offset
}

// forgeNumbers are the numbers of the integer registers of Forge's code, in
// order (forgeIntsARM64, forgeIntsAMD64).
func forgeNumbers(arm64 bool) []int {
	if arm64 {
		return []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 19, 20, 21, 22, 23, 24, 25}
	}
	return []int{0, 3, 1, 7, 6, 8, 9, 10, 2, 12, 13}
}

// forgeFlow follows every way through the code of a whole function with calls,
// which takes registers of the classes in and leaves out, and says what is
// wrong with it. After a call, no register has a value but those of its
// results, and no pointer outside the slots that the call's stack map names is
// one: a value the code uses then must come from there, and whatever it uses as
// an address must have one.
func forgeFlow(f *Func, items []ForgeItem, in, out string, frame int64, slots int) string {
	arm64 := f.Config.arch == "arm64"
	numbers := forgeNumbers(arm64)
	start := &forgeHeld{}
	for i := range start.regs {
		start.regs[i] = forgeIsNothing
	}
	if arm64 {
		start.regs[31] = forgeIsNumber // the zero register
	}
	give := func(h *forgeHeld, classes string) {
		ints, floats := 0, 0
		for _, c := range []byte(classes) {
			switch c {
			case 'p':
				h.set(numbers[ints], forgeIsPointer)
				ints++
			case 'i':
				h.set(numbers[ints], forgeIsNumber)
				ints++
			default:
				h.vectors |= 1 << floats
				floats++
			}
		}
	}
	takes := func(h *forgeHeld, classes string) string {
		ints, floats := 0, 0
		for _, c := range []byte(classes) {
			switch c {
			case 'p', 'i':
				is := h.regs[numbers[ints]]
				if is > forgeIsOld || c == 'p' && is > forgeIsPointer {
					return fmt.Sprintf("register %d of %s without its value", ints, classes)
				}
				ints++
			default:
				if h.vectors>>floats&1 == 0 {
					return fmt.Sprintf("float register %d of %s without its value", floats, classes)
				}
				floats++
			}
		}
		return ""
	}
	give(start, in)

	acts := make([]forgeAct, len(items))
	leads := make([]bool, len(items))
	for i, it := range items {
		if it.Kind >= ForgeB {
			leads[it.Target] = true
		}
		acts[i] = forgeActOf(it, arm64)
	}
	known := make([]*forgeHeld, len(items))
	var work []int
	queued := make([]bool, len(items))
	reach := func(at int, h *forgeHeld) {
		if known[at] == nil {
			c := *h
			known[at] = &c
		} else {
			before := *known[at]
			known[at].join(h)
			if *known[at] == before {
				return
			}
		}
		if !queued[at] {
			queued[at] = true
			work = append(work, at)
		}
	}
	reach(0, start)
	for len(work) > 0 {
		at := work[len(work)-1]
		work = work[:len(work)-1]
		queued[at] = false
		h := *known[at]
		for {
			it, why, next := &items[at], "", true
			switch it.Kind {
			case ForgeRet:
				if why, next = takes(&h, out), false; why == "" && h.owed != 0 {
					why = "a write barrier without its pointers"
				}
			case ForgeB, ForgeJ, ForgeCBZ, ForgeCBNZ, ForgeTBZ, ForgeTBNZ:
				if it.Kind != ForgeB && it.Kind != ForgeJ && h.regs[it.Reg] > forgeIsOld {
					why = "a branch on nothing"
				}
				reach(it.Target, &h)
				next = !(it.Kind == ForgeB && it.Cond == 14 || it.Kind == ForgeJ && it.Cond == 16)
			case ForgeCalls:
				if why = takes(&h, it.Call.in); why == "" {
					why = h.call(it.Call, arm64)
					give(&h, it.Call.out)
				}
			case ForgeSymbol:
				h.set(int(it.Reg), forgeIsStatic)
			case ForgeSlotLoad:
				if h.slots>>it.Offset&1 == 0 {
					why = "a pointer slot without a pointer"
				}
				h.set(int(it.Reg), forgeIsPointer)
			case ForgeSlotStore:
				if h.regs[it.Reg] > forgeIsPointer || int(it.Offset) >= slots {
					why = "a pointer slot for another value"
				}
				h.slots |= 1 << it.Offset
			default:
				why = h.act(&acts[at], frame)
			}
			if why != "" {
				return fmt.Sprintf("%s, at instruction %d", why, at)
			}
			if !next {
				break
			}
			if at++; at == len(items) {
				return "code that goes on past its end"
			}
			if leads[at] {
				reach(at, &h)
				break
			}
		}
	}
	return ""
}

// call is what a call changes.
func (h *forgeHeld) call(c *ForgeCall, arm64 bool) string {
	if h.owed != 0 {
		return "a call before a write barrier has its pointers"
	}
	h.room = 0
	if c.Room > 0 {
		// Go's write barrier keeps every general register but those of its
		// result and of the linker. The result goes to the first one.
		h.vectors = 0
		if arm64 {
			h.regs[16], h.regs[17], h.regs[25] = forgeIsNothing, forgeIsNothing, forgeIsNothing
		} else {
			h.regs[11] = forgeIsNothing
		}
		h.regs[0] = forgeIsStatic
		h.room, h.owed = 1, 1<<c.Room-1
		return ""
	}
	if c.Slots&^h.slots != 0 {
		return "a stack map with a pointer slot that has none"
	}
	if c.Safepoint {
		h.slots = c.Slots
		for i, is := range h.words {
			switch is {
			case forgeIsLoaded:
				h.words[i] = forgeIsOld
			case forgeIsPointer:
				h.words[i] = forgeIsStale
			}
		}
	}
	for i := range h.regs {
		h.regs[i] = forgeIsNothing
	}
	if arm64 {
		h.regs[31] = forgeIsNumber
	}
	h.vectors = 0
	return ""
}

// act is what another instruction changes.
func (h *forgeHeld) act(a *forgeAct, frame int64) string {
	why := ""
	forgeEach(a.reads, func(r int) {
		if h.regs[r] > forgeIsOld {
			why = fmt.Sprintf("register %d is read and has nothing", r)
		}
	})
	if a.vreads&^h.vectors != 0 {
		return "a vector register is read and has nothing"
	}
	if why != "" && a.chooses {
		forgeEach(a.writes, func(r int) { h.set(r, forgeIsNothing) })
		return ""
	}
	if why != "" {
		return why
	}
	// What is closest to an address among what makes it is what it is.
	made := uint8(forgeIsNumber)
	add := func(is uint8) {
		order := [...]int{forgeIsNumber: 0, forgeIsOld: 1, forgeIsStatic: 2, forgeIsLoaded: 3, forgeIsPointer: 4}
		if order[is] > order[made] {
			made = is
		}
	}
	forgeEach(a.from, func(r int) { add(h.regs[r]) })
	if a.vector {
		made = forgeIsOld
	}
	var words []uint8
	if a.frame {
		if a.offset < 0 || a.offset+a.size > frame {
			return "an access out of the frame"
		}
		words = h.words[a.offset/8 : (a.offset+a.size+7)/8]
	} else if a.memory {
		address := false
		forgeEach(a.base, func(r int) { address = address || h.regs[r] >= forgeIsStatic && h.regs[r] <= forgeIsPointer })
		if !address {
			return "an address without a pointer"
		}
	}
	if a.loads && !a.frame && a.addresses {
		add(forgeIsLoaded)
	}
	if a.loads {
		for _, is := range words {
			if is == forgeIsStale {
				return "a pointer from before a call in the frame"
			}
			if a.addresses {
				add(is)
			}
		}
	}
	if a.stores && a.frame {
		is := uint8(forgeIsOld)
		if a.size == 8 && a.offset%8 == 0 {
			is = made
		}
		for i := range words {
			words[i] = is
		}
	}
	if a.stores && a.memory && a.from0 >= 0 && h.room>>a.from0&1 == 1 {
		for n := int64(0); n < a.size; n += 8 {
			at := a.offset + n
			if at < 0 || at%8 != 0 || a.size%8 != 0 || at/8 > 31 || h.owed>>(at/8)&1 == 0 {
				return "a store out of the room of a write barrier"
			}
			h.owed &^= 1 << (at / 8)
		}
	}
	room := a.copies && h.room&a.reads != 0
	h.room &^= a.steps
	forgeEach(a.writes, func(r int) { h.set(r, made) })
	if room {
		h.room |= a.writes
	}
	h.vectors |= a.vwrites
	return ""
}

// forgeActOf is what an item does that is neither a branch, a call nor an
// access to a pointer slot.
func forgeActOf(it ForgeItem, arm64 bool) forgeAct {
	switch it.Kind {
	case ForgeWord:
		return forgeActARM64(it.Word)
	case ForgeBytes:
		return forgeActAMD64(it.Bytes, -1)
	case ForgeFrame:
		inst := append(append(append([]byte{}, it.Bytes...), 0, 0, 0, 0), it.After...)
		return forgeActAMD64(inst, int64(it.Offset))
	case ForgeLoad, ForgeStore:
		a := forgeAct{frame: true, memory: true, from0: -1, offset: int64(it.Offset), size: int64(it.Size), loads: it.Kind == ForgeLoad, stores: it.Kind == ForgeStore}
		reg := uint32(1) << it.Reg
		switch {
		case it.Float && a.loads:
			a.vwrites = reg
		case it.Float:
			a.vreads, a.vector = reg, true
		case a.loads:
			a.writes, a.addresses = reg&^(1<<31), true
		default:
			a.reads, a.from = reg, reg
		}
		return a
	}
	return forgeAct{from0: -1}
}

// forgeActARM64 is what an instruction does that forgeWordOK let through.
func forgeActARM64(w uint32) forgeAct {
	reg := func(lo int) uint32 { return 1 << (w >> lo & 31) }
	is := func(mask, value uint32) bool { return w&mask == value }
	const zero = uint32(1) << 31
	d, n, m, r := reg(0), reg(5), reg(16), reg(10)
	a := forgeAct{from0: -1}
	// What most write, and what they read.
	makes := func(reads, from uint32) forgeAct {
		a.reads, a.from, a.writes = reads, from, d&^zero
		return a
	}
	switch w >> 25 & 15 {
	case 4, 6, 12, 14:
		return forgeActAccess(w)
	case 7, 15:
		return forgeActVector(w)
	case 8, 9:
		switch w >> 23 & 7 {
		case 2, 4: // ADD, SUB, AND, ORR, EOR
			a.copies = is(0xfffffc00, 0x91000000)
			return makes(n, n)
		case 5: // MOVN, MOVZ, MOVK, which keeps the rest of the register
			if w>>29&3 == 3 {
				return makes(d, 0)
			}
			return makes(0, 0)
		case 6: // BFM keeps it too.
			if w>>29&3 == 1 {
				return makes(n|d, 0)
			}
			return makes(n, 0)
		}
		return makes(n|m, 0) // EXTR
	case 5, 13:
		switch {
		case is(0x1f000000, 0x0a000000): // AND, ORR, EOR and the like
			a.copies = is(0xffe0ffe0, 0xaa0003e0)
			return makes(n|m, (n|m)&^zero)
		case is(0x1f000000, 0x0b000000): // ADD, SUB
			return makes(n|m, n|m)
		case is(0x3fe00800, 0x3a400800): // CCMP with a constant
			a.reads = n
			return a
		case is(0x3fe00800, 0x3a400000):
			a.reads = n | m
			return a
		case is(0x1fe00000, 0x1a800000): // CSEL and the like
			a.chooses = true
			return makes(n|m, n|m)
		case is(0x7fe00000, 0x5ac00000): // RBIT, REV, CLZ
			return makes(n, 0)
		case is(0x1f000000, 0x1b000000): // MADD, MSUB
			return makes(n|m|r, r)
		}
		return makes(n|m, 0) // ADC, SBC, DIV, shifts, CRC32
	}
	return a // NOP
}

// forgeActAccess is forgeActARM64 of the loads and the stores.
func forgeActAccess(w uint32) forgeAct {
	reg := func(lo int) uint32 { return 1 << (w >> lo & 31) }
	is := func(mask, value uint32) bool { return w&mask == value }
	signed := func(lo, width int) int64 { return int64(w) << (64 - lo - width) >> (64 - width) }
	const zero = uint32(1) << 31
	d, n, m := reg(0), reg(5), reg(16)
	float := w>>26&1 == 1
	a := forgeAct{memory: true, base: n, reads: n, from0: int(w >> 5 & 31), size: 8}
	data, whole := d, true // the registers it loads or stores, and whether 8 bytes each
	switch {
	case is(0x3a000000, 0x28000000): // LDP, STP
		opc, mode := w>>30, w>>23&3
		a.loads, whole, data = w>>22&1 == 1, opc == 2, d|reg(10)
		each := int64(4) << (opc >> 1)
		if float {
			each = 4 << opc
		}
		a.size, a.offset = 2*each, signed(15, 7)*each
		if mode == 1 { // The base changes after it.
			a.offset = 0
		}
		if mode&1 == 1 {
			a.steps = n
		}
	case is(0xbe000000, 0x0c000000): // LD1 to LD4, of one lane or all
		count := 1
		if w>>24&1 == 0 {
			count = [16]int{0: 4, 2: 4, 4: 3, 6: 3, 8: 2, 10: 2, 7: 1}[w>>12&15]
		}
		data = 0
		for i := range max(count, 1) {
			data |= 1 << ((int(w&31) + i) % 32)
		}
		a.loads, float = true, true
		if w>>23&1 == 1 {
			a.steps = n
			if m != zero {
				a.reads |= m
			}
		}
	default:
		size, opc := w>>30, w>>22&3
		a.size, whole = 1<<size, size == 3
		a.loads = opc != 0
		if float {
			a.loads = opc&1 == 1
			if opc > 1 {
				a.size = 16
			}
		}
		switch {
		case is(0x3b200c00, 0x38200800): // at a register
			a.reads, a.base, a.from0 = n|m, n|m, -1
		case is(0x3b000000, 0x39000000):
			a.offset = int64(w>>10&0xfff) * a.size
		default:
			mode := w >> 10 & 3
			if a.offset = signed(12, 9); mode == 1 {
				a.offset = 0
			}
			if mode&1 == 1 {
				a.steps = n
			}
		}
	}
	a.stores = !a.loads
	switch {
	case float && a.loads:
		a.vwrites = data
	case float:
		a.vreads, a.vector = data, true
	case a.loads:
		a.writes, a.addresses = data&^zero, whole
	default:
		a.reads |= data
		a.from = data
	}
	return a
}

// forgeActVector is forgeActARM64 of what computes with vector registers.
func forgeActVector(w uint32) forgeAct {
	at := func(hi, lo int) uint32 { return w >> lo & (1<<(hi-lo+1) - 1) }
	is := func(mask, value uint32) bool { return w&mask == value }
	const zero = uint32(1) << 31
	d, n, m, r := uint32(1)<<at(4, 0), uint32(1)<<at(9, 5), uint32(1)<<at(20, 16), uint32(1)<<at(14, 10)
	of := func(reads uint32) forgeAct { return forgeAct{from0: -1, vreads: reads, vwrites: d} }
	out := forgeAct{from0: -1, vreads: n, writes: d &^ zero, vector: true} // to a general register
	in := forgeAct{from0: -1, reads: n &^ zero, vwrites: d}                // from one
	switch {
	case at(31, 24) == 0x1f: // FMADD
		return of(n | m | r)
	case is(0x7f20fc00, 0x1e200000): // FCVT, FMOV
		if op := at(18, 16); op == 2 || op == 3 || op == 7 {
			return in
		}
		return out
	case is(0xff200000, 0x1e200000): // scalar floats
		switch at(11, 10) {
		case 0:
			switch {
			case at(12, 12) == 1: // a constant
				return of(0)
			case at(13, 13) == 1: // FCMP
				if at(3, 3) == 1 {
					return forgeAct{from0: -1, vreads: n}
				}
				return forgeAct{from0: -1, vreads: n | m}
			}
			return of(n)
		case 1: // FCCMP
			return forgeAct{from0: -1, vreads: n | m}
		}
		return of(n | m)
	case is(0x9fe08400, 0x0e000400): // DUP, INS, SMOV, UMOV
		if at(29, 29) == 0 {
			switch at(14, 11) {
			case 1, 3:
				return in
			case 5, 7:
				return out
			}
		}
		return of(n)
	case is(0xdfe08400, 0x5e000400): // DUP of a lane
		return of(n)
	case is(0x9f800400, 0x0f000400), is(0xdf800400, 0x5f000400): // constants and shifts
		if at(22, 19) == 0 {
			return of(0)
		}
		return of(n)
	case is(0x9f000400, 0x0f000000), is(0xdf000400, 0x5f000000): // by a lane of one of 16 registers, or of 32
		if at(23, 22) == 1 {
			m = 1 << at(19, 16)
		}
		return of(n | m)
	case at(21, 17) == 0x10 && at(11, 10) == 2, at(21, 17) == 0x18 && at(11, 10) == 2: // of one register
		return of(n)
	}
	return of(n | m)
}

// forgeActAMD64 is what an instruction does that forgeBytesOK let through.
// Where its operand is in the frame, frame is the offset there, and -1 otherwise.
func forgeActAMD64(inst []byte, frame int64) forgeAct {
	const ax, cx, dx = 1 << 0, 1 << 1, 1 << 2
	b := append(append([]byte{}, inst...), 0, 0, 0, 0, 0, 0, 0) // so that nothing reads past its end
	a := forgeAct{from0: -1}
	var pp, rex byte
	for b[0] == 0x66 || b[0] == 0xf2 || b[0] == 0xf3 {
		pp, b = b[0], b[1:]
	}
	if b[0]&0xf0 == 0x40 {
		rex, b = b[0], b[1:]
	}
	m, vex, long, v := 0, false, false, byte(0)
	switch {
	case b[0] == 0xc5 || b[0] == 0xc4:
		p := b[1]
		vex, m, rex = true, 1, ^p>>5&4
		if b[0] == 0xc4 {
			m, rex, p, b = int(p&31), ^p>>5&7, b[2], b[1:]
			rex |= p >> 4 & 8
		}
		long, v, pp, b = p&4 != 0, ^p>>3&15, [4]byte{0, 0x66, 0xf3, 0xf2}[p&3], b[2:]
	case b[0] == 0x0f && b[1] == 0x38:
		m, b = 2, b[2:]
	case b[0] == 0x0f && b[1] == 0x3a:
		m, b = 3, b[2:]
	case b[0] == 0x0f:
		m, b = 1, b[1:]
	}
	op, mr := b[0], b[1]
	group, wide := mr>>3&7, rex&8 != 0
	low := uint32(1) << (op&7 | rex&1<<3) // of those with a register in the opcode
	switch {                              // without ModRM
	case m == 0 && op < 0x40 && op&7 >= 4:
		if a.reads, a.from = ax, ax; op < 0x38 {
			a.writes = ax
		}
		return a
	case m == 0 && op == 0x98:
		a.reads, a.writes = ax, ax
		return a
	case m == 0 && op == 0x99:
		a.reads, a.writes = ax, dx
		return a
	case m == 0 && (op == 0xa8 || op == 0xa9):
		a.reads = ax
		return a
	case m == 0 && op >= 0xb0 && op < 0xc0:
		a.writes = low
		return a
	case m == 1 && op >= 0xc8 && op < 0xd0:
		a.reads, a.writes = low, low
		return a
	case m == 0 && op == 0x90, m == 1 && op == 0x77, m == 1 && op == 0x1f:
		return a
	}
	reg, rm, vv := uint32(1)<<(group|rex&4<<1), uint32(1)<<(mr&7|rex&1<<3), uint32(1)<<v
	inReg, inRM, inV := forgeOperands(m, op, pp, vex)
	if v == 0 && inV == forgeVector {
		inV = forgeNothing
	}
	register := mr>>6 == 3
	size := int64(4)
	switch {
	case wide:
		size = 8
	case pp == 0x66 && !vex:
		size = 2
	}

	// Which operands it reads and writes, what else it reads and writes, and
	// whether what it makes may be an address.
	var use struct {
		reg, rm, v       bool // read
		toReg, toRM, toV bool // written
		also, makes      uint32
		keeps            bool
	}
	u := &use
	switch {
	case m == 0:
		if op&1 == 0 && (op < 0x40 || op >= 0x80) && op != 0x8d {
			size = 1
		}
		switch {
		case op < 0x40:
			u.reg, u.rm, u.keeps = true, true, true
			if op < 0x38 { // CMP writes none.
				u.toRM, u.toReg = op&2 == 0, op&2 != 0
			}
			// Of a register with itself: 0, or the carry.
			if kind := op >> 3; register && reg == rm && (kind == 3 || kind == 5 || kind == 6) {
				u.reg, u.rm, u.keeps = false, false, false
			}
		case op == 0x63:
			size, u.rm, u.toReg = 4, true, true
		case op == 0x69, op == 0x6b:
			u.rm, u.toReg = true, true
		case op == 0x80, op == 0x81, op == 0x83:
			u.rm, u.toRM, u.keeps = true, group != 7, true
		case op == 0x84, op == 0x85:
			u.reg, u.rm = true, true
		case op == 0x88, op == 0x89:
			u.reg, u.toRM, u.keeps = true, true, size == 8
			a.copies = register && wide
		case op == 0x8a, op == 0x8b:
			u.rm, u.toReg, u.keeps = true, true, size == 8
			a.copies = register && wide
		case op == 0x8d:
			u.toReg = true
		case op == 0xc0, op == 0xc1, op == 0xd0, op == 0xd1:
			u.rm, u.toRM = true, true
		case op == 0xd2, op == 0xd3:
			u.rm, u.toRM, u.also = true, true, cx
		case op == 0xc6, op == 0xc7:
			u.toRM = true
		case op == 0xf6, op == 0xf7:
			u.rm = true
			switch group {
			case 2, 3:
				u.toRM = true
			case 4, 5:
				u.also, u.makes = ax, ax|dx
			case 6, 7:
				u.also, u.makes = ax|dx, ax|dx
			}
		default: // INC, DEC
			u.rm, u.toRM, u.keeps = true, true, true
		}
	case m == 1 && inReg == forgeGeneral && inRM == forgeGeneral:
		u.rm, u.toReg = true, true
		switch {
		case op >= 0x40 && op < 0x50: // CMOV
			u.reg, u.keeps, a.chooses = true, true, register
		case op == 0xa3: // BT
			u.reg, u.toReg = true, false
		case op == 0xa4, op == 0xac, op == 0xa5, op == 0xad: // SHLD, SHRD
			if u.reg, u.toReg, u.toRM = true, false, true; op&1 == 1 {
				u.also = cx
			}
		case op == 0xaf:
			u.reg = true
		case op == 0xb6, op == 0xbe:
			size = 1
		case op == 0xb7, op == 0xbf:
			size = 2
		}
	case m == 1 && inReg == forgeNothing && inRM == forgeGeneral:
		if op >= 0x90 && op < 0xa0 { // SETcc
			u.toRM, size = true, 1
		} else { // BT of a constant, and what changes the bit
			u.rm, u.toRM = true, register || group > 4
		}
	case m == 2 && inRM == forgeGeneral, m == 3 && inReg == forgeGeneral:
		u.rm, u.v, u.toReg = true, true, true
		switch {
		case m == 3: // RORX
			u.v = false
		case op == 0xf3: // BLSR, BLSMSK, BLSI
			u.v, u.toReg, u.toV = false, false, true
		case op == 0xf6: // MULX
			u.v, u.toV, u.also = false, true, dx
		case op == 0xf2: // ANDN
			u.keeps = register
		}
	default:
		return forgeActSSE(b, forgeSSE{m: m, op: op, pp: pp, vex: vex, long: long, size: size, inReg: inReg, inRM: inRM, inV: inV}, reg, rm, vv, rex, frame)
	}
	if u.reg {
		a.reads |= reg
	}
	if u.v {
		a.reads |= vv
	}
	if u.rm && register {
		a.reads |= rm
	}
	if u.keeps {
		a.from = a.reads
	}
	a.reads |= u.also
	a.writes = u.makes
	if u.toReg {
		a.writes |= reg
	}
	if u.toV {
		a.writes |= vv
	}
	if register {
		if u.toRM {
			a.writes |= rm
		}
		return a
	}
	a.operand(b[1:], rex, frame)
	if m == 0 && op == 0x8d { // LEA reads no memory.
		a.reads, a.from, a.memory, a.base, a.from0 = a.base, a.base, false, 0, -1
		return a
	}
	a.size, a.loads, a.stores, a.addresses = size, u.rm, u.toRM, u.keeps && size == 8
	if size != 8 {
		a.from = 0
	}
	return a
}

// operand reads the operand in memory of an amd64 instruction, from its ModRM
// byte on.
func (a *forgeAct) operand(b []byte, rex byte, frame int64) {
	a.memory = true
	if frame >= 0 {
		a.frame, a.offset = true, frame
		return
	}
	mod, base, none := b[0]>>6, b[0]&7, false
	index := byte(4)
	b = b[1:]
	if base == 4 {
		index, base, none = b[0]>>3&7|rex&2<<2, b[0]&7, b[0]&7 == 5 && mod == 0
		b = b[1:]
	}
	if !none {
		a.base |= 1 << (base | rex&1<<3)
	}
	if index != 4 {
		a.base |= 1 << index
	} else if !none {
		a.from0 = int(base | rex&1<<3)
	}
	switch mod {
	case 1:
		a.offset = int64(int8(b[0]))
	case 2:
		a.offset = int64(int32(uint32(b[0]) | uint32(b[1])<<8 | uint32(b[2])<<16 | uint32(b[3])<<24))
	}
	a.reads |= a.base
}

// forgeSSE is the form of an instruction with a vector register.
type forgeSSE struct {
	m                int
	op, pp           byte
	vex, long        bool
	size             int64 // of a general register it uses
	inReg, inRM, inV int
}

// forgeActSSE is forgeActAMD64 of those.
func forgeActSSE(b []byte, s forgeSSE, reg, rm, vv uint32, rex byte, frame int64) forgeAct {
	a, op := forgeAct{from0: -1, size: 16}, s.op
	register := b[1]>>6 == 3
	// Those with a prefix for one float that have more than that: MOVDQU,
	// PSHUFHW, MOVSHDUP, CVTPD2DQ and the like.
	packed := s.m == 1 && (op == 0x6f || op == 0x7f || op == 0x70 || op == 0xe6 || op == 0x16 || op == 0x12 && s.pp == 0xf3)
	switch {
	case s.pp == 0xf3 && !packed:
		a.size = 4
		if s.m == 1 && op == 0x7e {
			a.size = 8
		}
	case s.pp == 0xf2 && !packed:
		a.size = 8
	case s.long:
		a.size = 32
	}
	one := func(m int, ops ...byte) bool {
		for _, o := range ops {
			if s.m == m && op == o {
				return true
			}
		}
		return false
	}
	// Those that write ModRM.rm, and those that write nothing but the flags.
	toRM := one(1, 0x11, 0x13, 0x17, 0x29, 0x7f, 0xd6) || one(1, 0x7e) && s.pp != 0xf3 || s.m == 3 && (op >= 0x14 && op < 0x18 || op == 0x19 || op == 0x39)
	flags := one(1, 0x2e, 0x2f) || one(2, 0x17) || s.vex && one(2, 0x0e, 0x0f)
	if s.inV == forgeVector {
		a.vreads |= vv
	}
	if s.inRM == forgeGeneral {
		a.size = s.size
	}
	switch {
	case toRM:
		a.vreads |= reg
		a.vector = true
		switch {
		case one(1, 0x13, 0x17, 0xd6):
			a.size = 8
		case s.m == 3 && op < 0x18:
			a.size = max(4, s.size)
		case s.m == 3, one(1, 0x29, 0x7f) && !s.long:
			a.size = 16
		case one(1, 0x29, 0x7f):
			a.size = 32
		}
		if register && s.inRM == forgeGeneral {
			a.writes = rm
		} else if register {
			a.vwrites = rm
		}
	case s.inReg == forgeNothing: // a shift by a constant
		a.vreads, a.vwrites = rm, rm
		if s.vex {
			a.vwrites = vv
		}
		return a
	default:
		if flags {
			a.vreads |= reg
			if s.m == 1 && s.pp == 0 {
				a.size = 4
			} else if s.m == 1 {
				a.size = 8
			}
		} else if s.inReg == forgeGeneral {
			a.writes = reg
			a.vector = register
		} else {
			a.vwrites = reg
		}
		if register && s.inRM == forgeGeneral {
			a.reads = rm
		} else if register {
			a.vreads |= rm
		}
		// What selects: XMM0, or the register in the last byte.
		selects := uint32(0)
		if !s.vex && one(2, 0x10, 0x14, 0x15) {
			selects = 1
		} else if s.vex && s.m == 3 && op >= 0x4a && op < 0x4d {
			selects = 1 << (b[len(b)-8] >> 4)
		}
		// Nothing of a register compared with itself, or taken from it.
		other := reg
		if s.vex {
			other = vv
		}
		if register && other == rm && (one(1, 0x55, 0x57, 0x5c, 0x74, 0x75, 0x76, 0xdf, 0xef, 0xf8, 0xf9, 0xfa, 0xfb) || one(2, 0x29)) {
			a.vreads = 0
		}
		a.vreads |= selects
	}
	if !register {
		a.operand(b[1:], rex, frame)
		a.loads, a.stores = !toRM, toRM
	}
	return a
}
