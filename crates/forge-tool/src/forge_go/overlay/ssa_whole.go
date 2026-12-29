// Forge's whole functions, added to cmd/compile/internal/ssa by the compiler
// overlay that `forge go --forge-mode=forge` builds from the local GOROOT.
// It is not part of the Go distribution.
//
// A whole function is compiled by Forge and wrapped by Go. Its SSA form is
// replaced by one operation that stands for Forge's code (a static call, for
// the register allocator and the stack maps; genssa emits the code in its
// place) and by what only Go can do around it:
//
//	start:  r = code(inputs, state, resume)
//	        what r says:
//	        done:   return the results
//	        yield:  let the scheduler and the garbage collector run when they
//	                ask for it; go on with code(inputs, state of r, loop)
//	        exit n: one of the function's own ways to a panic, as Go compiled
//	                it, with the values of r it needs
//
// A yield is a safepoint like any call: the stack may move there and what no
// pointer of the state leads to is freed. So no number made from a pointer may
// be part of the state (forgeHidden).
//
// The wrapper is an ordinary Go function: its prologue grows the stack, its
// frame and its stack maps are Go's, and it keeps the pointers the code is
// given while the code runs. The code has no safepoint, so it runs for some
// tens of microseconds at most before it yields. The frame it spills to is a
// variable of the wrapper, without pointers.
//
// The kernels (forge_overlay.go) bound their work instead: they run loops of
// up to forgeChunk turns, and forgeChunks makes a function cut a longer one
// into calls of itself, each of which begins with Go's prologue.

package ssa

import (
	"fmt"
	"slices"
	"sort"

	"cmd/compile/internal/base"
	"cmd/compile/internal/ir"
	"cmd/compile/internal/types"
	"internal/buildcfg"
)

const (
	// The largest frame of a whole function, in bytes.
	forgeMaxFrame = 1024
	// The most turns of a kernel's loop.
	forgeChunk = 4096
	// The fewest turns of a part of a longer loop (forgeChunks).
	forgeLeast = forgeChunk / 2
)

// forgeFrames are the types of the frames: 16 bytes, 32, and so on. They are
// made before functions are compiled, at once, because no type may be then.
var forgeFrames [forgeMaxFrame / 16]*types.Type

// forgeConfig runs once, before any function is compiled.
func forgeConfig() {
	forgeWarm()
	for i := range forgeFrames {
		t := types.NewArray(types.Types[types.TUINT64], int64(i+1)*2)
		types.CalcSize(t)
		forgeFrames[i] = t
	}
}

// forgeWhole is what the helper answers for a whole function.
type forgeWhole struct {
	frame   int64
	slots   int // how many pointer slots
	inputs  []*Value
	state   string   // the classes of the registers: p, i, d, s
	start   []*Value // what each register of the state holds at first, or nil
	out     string
	yields  []*Block // the headers of the loops that yield, by number from 1 on
	results []int    // the register in out of each result
	exits   []forgeExit
}

// forgeExit is a way out of the code: the successor succ of block from, or a
// nil check that fails. live says in which register of out each value is.
type forgeExit struct {
	from  *Block
	succ  int
	check *Value
	live  map[*Value]int
}

// forgeHot finds the blocks from which f may return. The others only panic,
// and stay Go's.
func forgeHot(f *Func) map[ID]bool {
	hot := map[ID]bool{}
	var work []*Block
	for _, b := range f.Blocks {
		if b.Kind == BlockRet {
			hot[b.ID] = true
			work = append(work, b)
		}
	}
	for len(work) > 0 {
		b := work[len(work)-1]
		work = work[:len(work)-1]
		for _, e := range b.Preds {
			if !hot[e.b.ID] {
				hot[e.b.ID] = true
				work = append(work, e.b)
			}
		}
	}
	return hot
}

// forgeClass is the class of the register a value of type t is in, or 0.
func forgeClass(t *types.Type) byte {
	switch {
	case t.IsPtrShaped():
		return 'p'
	case t.IsInteger(), t.IsBoolean():
		return 'i'
	case t.IsFloat() && t.Size() == 8:
		return 'd'
	case t.IsFloat():
		return 's'
	}
	return 0
}

// forgeClasses are the types of registers of these classes.
func forgeClasses(classes string) []*types.Type {
	list := make([]*types.Type, len(classes))
	for i, c := range []byte(classes) {
		switch c {
		case 'p':
			list[i] = types.Types[types.TUNSAFEPTR]
		case 'i':
			list[i] = types.Types[types.TUINT64]
		case 'd':
			list[i] = types.Types[types.TFLOAT64]
		default:
			list[i] = types.Types[types.TFLOAT32]
		}
	}
	return list
}

// The registers Forge's code takes its arguments and leaves its results in,
// in order: those of package forge_x86_64 and forge_aarch64, as their calling
// convention `gocc` has them.
var (
	forgeIntsARM64 = []string{"R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11", "R12", "R13", "R14", "R15",
		"R19", "R20", "R21", "R22", "R23", "R24", "R25"}
	forgeIntsAMD64 = []string{"AX", "BX", "CX", "DI", "SI", "R8", "R9", "R10", "DX", "R12", "R13"}
)

// forgeRegs gives each of the classes its register, or says there are too
// many.
func forgeRegs(f *Func, classes string) ([]register, bool) {
	ints, floats, prefix := forgeIntsARM64, 16, "F"
	if f.Config.arch == "amd64" {
		ints, floats, prefix = forgeIntsAMD64, 14, "X"
	}
	var list []register
	nextInt, nextFloat := 0, 0
	for _, c := range []byte(classes) {
		name := ""
		if c == 'p' || c == 'i' {
			if nextInt == len(ints) {
				return nil, false
			}
			name = ints[nextInt]
			nextInt++
		} else {
			if nextFloat == floats {
				return nil, false
			}
			name = fmt.Sprint(prefix, nextFloat)
			nextFloat++
		}
		found := false
		for i := range f.Config.registers {
			if f.Config.registers[i].name == name {
				list = append(list, register(i))
				found = true
			}
		}
		if !found {
			return nil, false
		}
	}
	return list, true
}

// forgeCall is what the register allocator knows of the operation: where its
// arguments and results are, and that it changes what a call does.
func forgeCall(f *Func, in, out string) *AuxCall {
	op := OpARM64CALLstatic
	if f.Config.arch == "amd64" {
		op = OpAMD64CALLstatic
	}
	reg := &regInfo{clobbers: opcodeTable[op].reg.clobbers}
	from, ok1 := forgeRegs(f, in)
	to, ok2 := forgeRegs(f, out)
	if !ok1 || !ok2 {
		return nil
	}
	for i, r := range from {
		reg.inputs = append(reg.inputs, inputInfo{idx: i, regs: forgeMask(r)})
	}
	for i, r := range to {
		reg.outputs = append(reg.outputs, outputInfo{idx: i, regs: forgeMask(r)})
	}
	return &AuxCall{Fn: f.OwnAux.Fn, reg: reg, abiInfo: f.ABIDefault.ABIAnalyzeTypes(nil, nil)}
}

// forgeSplit moves everything but f's arguments and constants out of its
// entry block, to a block that takes its place.
func forgeSplit(f *Func) *Block {
	entry := f.Entry
	rest := f.NewBlock(entry.Kind)
	rest.Pos = entry.Pos
	var kept []*Value
	for _, v := range entry.Values {
		switch {
		case v.Op == OpInitMem, v.Op == OpSP, v.Op == OpSB, v.Op == OpArgIntReg, v.Op == OpArgFloatReg, v.Op == OpArg, v.InCache && len(v.Args) == 0:
			kept = append(kept, v)
		default:
			v.Block = rest
			rest.Values = append(rest.Values, v)
		}
	}
	for i := len(kept); i < len(entry.Values); i++ {
		entry.Values[i] = nil
	}
	copy(entry.Values, kept)
	entry.Values = entry.Values[:len(kept)]
	rest.Aux, rest.AuxInt, rest.Likely = entry.Aux, entry.AuxInt, entry.Likely
	for _, c := range entry.ControlValues() {
		rest.AddControl(c)
	}
	for i, e := range entry.Succs {
		rest.Succs = append(rest.Succs, e)
		e.b.Preds[e.i] = Edge{rest, i}
	}
	entry.Succs = entry.Succs[:0]
	entry.Reset(BlockPlain)
	entry.Likely = BranchUnknown
	f.invalidateCFG()
	return rest
}

// forgeMemory is f's memory when it starts.
func forgeMemory(f *Func) *Value {
	for _, v := range f.Entry.Values {
		if v.Op == OpInitMem {
			return v
		}
	}
	return nil
}

// forgeKept says whether Go can hold n, a variable on the stack with pointers,
// while Forge's code uses it: cleared before the code starts, the collector may
// read it wherever the code calls.
func forgeKept(n *ir.Name) bool {
	return n.Class == ir.PAUTO && n.Type().Size() <= 1024
}

// forgeCheckWhole says what is wrong with an answer about f, before f
// changes: each input is one Go computes without the function's own code, each
// register has the class of what it holds, and each exit is one f has.
func forgeCheckWhole(f *Func, w *forgeWhole) string {
	hot := forgeHot(f)
	checked := false
	for _, v := range w.inputs {
		switch v.Op {
		case OpArgIntReg, OpArgFloatReg, OpArg, OpAddr:
		case OpNilCheck:
			if checked || v.Block != f.Entry || f.Entry.Kind != BlockRet || len(v.Args) != 2 ||
				v.Args[0].Op != OpArgIntReg || v.Args[1].Op != OpInitMem ||
				forgeClass(v.Args[0].Type) != 'p' || forgeClass(v.Type) != 'p' ||
				len(w.yields) != 0 || len(w.exits) != 0 {
				return "a nil check that cannot start the function"
			}
			checked = true
		case OpLocalAddr:
			if n, ok := v.Aux.(*ir.Name); !ok || n.Type().HasPointers() && !forgeKept(n) {
				return "an input that is a variable with pointers"
			}
		default:
			return "an input of operation " + v.Op.String()
		}
		if forgeClass(v.Type) == 0 {
			return "an input of no register"
		}
	}
	if len(w.start) != len(w.state) {
		return "a state without a start"
	}
	for i, v := range w.start {
		if v == nil {
			continue
		}
		if v.Op != OpArgIntReg && v.Op != OpArgFloatReg && v.Op != OpArg || forgeClass(v.Type) != w.state[i] || w.state[i] != 's' && v.Type.Size() != 8 {
			return "a state that starts with another value"
		}
	}
	if len(hot) == 0 {
		return "a function that does not return"
	}
	for _, b := range f.Blocks {
		if b.Kind != BlockRet {
			continue
		}
		mr := forgeCopied(b.Controls[0])
		if mr.Op != OpMakeResult || len(mr.Args) != len(w.results)+1 {
			return "another number of results"
		}
		for i, slot := range w.results {
			if slot < 0 || slot >= len(w.out) || forgeClass(mr.Args[i].Type) != w.out[slot] {
				return "a result in another register"
			}
		}
	}
	held := map[*Value]int{}
	for _, e := range w.exits {
		if e.check != nil {
			if e.check.Op != OpNilCheck || !hot[e.check.Block.ID] || len(e.live) != 1 {
				return "an exit at no nil check"
			}
		} else if !hot[e.from.ID] || e.succ < 0 || e.succ >= len(e.from.Succs) || hot[e.from.Succs[e.succ].b.ID] {
			return "an exit that is no way to a panic"
		}
		for v, slot := range e.live {
			if slot < 0 || slot >= len(w.out) || forgeClass(v.Type) != w.out[slot] || v.Type.Size() > 8 {
				return "a value in another register"
			}
			if at, ok := held[v]; ok && at != slot {
				return "a value in two registers"
			}
			held[v] = slot
		}
	}
	if len(w.yields) > 0 {
		for _, b := range w.yields {
			if !hot[b.ID] || len(b.Preds) < 2 {
				return "a yield at no loop"
			}
		}
		if why := forgeHidden(f, hot, w.yields); why != "" {
			return why
		}
		for _, c := range []byte("pids") {
			in, out := 0, 0
			for i := range w.state {
				if w.state[i] == c {
					in++
				}
			}
			for i := range w.out {
				if w.out[i] == c {
					out++
				}
			}
			if in > out {
				return "a state that does not leave"
			}
		}
	} else if w.state != "" {
		return "a state without a loop"
	}
	if w.frame > forgeMaxFrame {
		return "a large frame"
	}
	return ""
}

// forgeHidden says whether a number made from a pointer is live where the code
// yields, at the start of one of the blocks yields. The stack maps do not show
// the collector such a number: what it is the address of may be freed, or move
// with the stack. Go's own `for _, x := range s` has one, the address of the
// next element, when those have another size than 1, 2, 4 and 8 bytes.
func forgeHidden(f *Func, hot map[ID]bool, yields []*Block) string {
	const found = "a number made from a pointer is live where a loop yields"
	// Through copies, phis and arithmetic, until it is a pointer again or
	// only says whether two are equal.
	hidden := map[*Value]bool{}
	for changed := true; changed; {
		changed = false
		for _, b := range f.Blocks {
			for _, v := range b.Values {
				t := v.Type
				if !hot[b.ID] || hidden[v] || v.Op == OpLoad || t.IsPtrShaped() || t.IsMemory() || t.IsBoolean() || t.IsResults() {
					continue
				}
				for _, a := range v.Args {
					if a.Type.IsPtrShaped() || hidden[a] {
						hidden[v], changed = true, true
					}
				}
			}
		}
	}
	stops := map[*Block]bool{}
	for _, b := range yields {
		stops[b] = true
		for _, v := range b.Values {
			if v.Op == OpPhi && hidden[v] {
				return found
			}
		}
	}
	// From each use back to the definition: is one of the blocks entered on
	// the way?
	type place struct {
		v *Value
		b *Block
	}
	var work []place // v is needed at the end of b
	seen := map[place]bool{}
	entered := func(v *Value, b *Block) bool { // v is needed at the start of b
		for _, e := range b.Preds {
			work = append(work, place{v, e.b})
		}
		return stops[b]
	}
	for _, b := range f.Blocks {
		for _, v := range b.Values {
			for i, a := range v.Args {
				switch {
				case !hidden[a]:
				case v.Op == OpPhi:
					work = append(work, place{a, b.Preds[i].b})
				case a.Block != b && entered(a, b):
					return found
				}
			}
		}
		for _, c := range b.ControlValues() {
			if hidden[c] && c.Block != b && entered(c, b) {
				return found
			}
		}
	}
	for len(work) > 0 {
		p := work[len(work)-1]
		work = work[:len(work)-1]
		if seen[p] || p.v.Block == p.b {
			continue
		}
		seen[p] = true
		if entered(p.v, p.b) {
			return found
		}
	}
	return ""
}

// forgeFusesWhole says whether fast, a whole function, fuses another number of
// multiplications with an addition than Go's code for f would: each rounds
// once, not twice. Go fuses when it lowers the function, always on arm64
// (ARM64.rules) and where GOAMD64 has the instruction on amd64 (AMD64.rules).
// What only leads to a panic stays Go's.
func forgeFusesWhole(f *Func, fast *ForgeFast) string {
	hot, arm64, n := forgeHot(f), f.Config.arch == "arm64", 0
	product := func(v *Value) bool {
		v = forgeCopied(v)
		for arm64 && (v.Op == OpNeg32F || v.Op == OpNeg64F) { // FNMUL
			v = forgeCopied(v.Args[0])
		}
		return v.Op == OpMul32F || v.Op == OpMul64F
	}
	for _, b := range f.Blocks {
		if !hot[b.ID] {
			continue
		}
		for _, v := range b.Values {
			fuses := false
			switch v.Op {
			case OpFMA:
				n++
			case OpAdd32F, OpAdd64F:
				fuses = arm64 || buildcfg.GOAMD64 >= 3
			case OpSub32F, OpSub64F:
				fuses = arm64
			}
			if fuses && base.FmaHash == nil && (product(v.Args[0]) || product(v.Args[1])) {
				n++
			}
		}
	}
	if n != fast.Fused {
		return fmt.Sprintf("%d fused multiplications for Go's %d", fast.Fused, n)
	}
	return ""
}

// passes gives the classes of the registers the code takes and leaves.
func (w *forgeWhole) passes() (in, out string) {
	for _, v := range w.inputs {
		in += string(forgeClass(v.Type))
	}
	in, out = in+w.state, w.out
	if len(w.yields) > 0 {
		in += "i"
	}
	if len(w.yields) > 0 || len(w.exits) > 0 {
		out += "i"
	}
	return in, out
}

// forgeWrap replaces f's code by the wrapper of fast, which forgeCheckWhole
// let through. When it cannot, it says why, and f is as it was.
func forgeWrap(f *Func, fast *ForgeFast, w *forgeWhole) string {
	hot := forgeHot(f)
	status := len(w.yields) > 0 || len(w.exits) > 0
	in, out := w.passes()
	aux := forgeCall(f, in, out)
	mem0 := forgeMemory(f)
	if aux == nil || mem0 == nil {
		return "too many registers"
	}
	if why := forgeLost(f, w, hot); why != "" {
		return why
	}
	var ret *Value
	var retPos = f.Entry.Pos
	for _, b := range f.Blocks {
		if b.Kind == BlockRet {
			ret, retPos = forgeCopied(b.Controls[0]), b.Pos
			break
		}
	}
	if ret == nil {
		return "no return" // forgeCheckWhole refused it.
	}
	// From here on f changes.
	pos := f.Entry.Pos
	rest := forgeSplit(f)
	hot[rest.ID] = true
	entry := f.Entry
	for i := range w.exits {
		if w.exits[i].from == entry {
			w.exits[i].from = rest
		}
	}
	boolean, word := types.Types[types.TBOOL], types.Types[types.TUINT64]
	sp, sb := f.spSb()

	// What the code is given.
	mem := mem0
	if w.frame > 0 {
		fast.Frame = f.NewLocal(pos, forgeFrames[(w.frame-1)/16])
		fast.FrameSize = fast.Frame.Type().Size()
		mem = entry.NewValue1A(pos, OpVarDef, types.TypeMem, fast.Frame, mem)
		mem = entry.NewValue1A(pos, OpVarLive, types.TypeMem, fast.Frame, mem)
	}
	for range w.slots {
		// A pointer that the collector finds only where a call's stack map
		// says so (package liveness).
		n := f.NewLocal(pos, types.Types[types.TUNSAFEPTR])
		n.SetNonMergeable(true)
		mem = entry.NewValue1A(pos, OpVarDef, types.TypeMem, n, mem)
		mem = entry.NewValue1A(pos, OpVarLive, types.TypeMem, n, mem)
		fast.Slots = append(fast.Slots, n)
	}
	for _, v := range w.inputs {
		if v.Op != OpLocalAddr {
			continue
		}
		n := v.Aux.(*ir.Name)
		n.SetNonMergeable(true)
		if n.Type().HasPointers() && !slices.Contains(fast.Kept, n) {
			fast.Kept = append(fast.Kept, n)
			mem = entry.NewValue1A(pos, OpVarDef, types.TypeMem, n, mem)
			at := entry.NewValue2A(pos, OpLocalAddr, v.Type, n, sp, mem)
			mem = entry.NewValue2IA(pos, OpZero, types.TypeMem, n.Type().Size(), n.Type(), at, mem)
		}
	}
	var args []*Value
	for _, v := range w.inputs {
		switch v.Op {
		case OpNilCheck:
			// Go keeps the panic at its source line. The check leaves
			// the pointer itself unchanged in its argument register.
			entry.NewValue2(v.Pos, OpNilCheck, v.Type, v.Args[0], mem0)
			v = v.Args[0]
		case OpAddr:
			v = entry.NewValue1IA(v.Pos, OpAddr, v.Type, v.AuxInt, v.Aux, sb)
		case OpLocalAddr:
			v = entry.NewValue2IA(v.Pos, OpLocalAddr, v.Type, v.AuxInt, v.Aux, sp, mem)
		}
		args = append(args, v)
	}

	// The code. Where it calls, what was inlined tells the tracebacks so.
	run := f.NewBlock(BlockPlain)
	run.Pos = pos
	calls := false
	for _, it := range fast.Items {
		calls = calls || it.Call != nil
	}
	if calls {
		forgeInlined(f, hot, entry, mem)
	}
	entry.AddEdgeTo(run)
	var phis []*Value
	if len(w.yields) > 0 {
		for i, t := range forgeClasses(w.state) {
			first := w.start[i]
			switch {
			case first != nil:
			case w.state[i] == 'p':
				first = f.ConstNil(t)
			case w.state[i] == 'i':
				first = f.ConstInt64(t, 0)
			case w.state[i] == 'd':
				first = f.ConstFloat64(t, 0)
			default:
				first = f.ConstFloat32(t, 0)
			}
			phis = append(phis, run.NewValue1(pos, OpPhi, t, first))
		}
		phis = append(phis, run.NewValue1(pos, OpPhi, word, f.ConstInt64(word, 0)))
		args = append(args, phis...)
		mem = run.NewValue1(pos, OpPhi, types.TypeMem, mem)
		phis = append(phis, mem)
	}
	results := forgeClasses(out)
	op := run.NewValue0A(pos, OpStaticCall, types.NewResults(append(results[:len(results):len(results)], types.TypeMem)), aux)
	op.AddArgs(args...)
	op.AddArg(mem)
	fast.Op = op
	regs := make([]*Value, len(results))
	for i, t := range results {
		regs[i] = run.NewValue1I(pos, OpSelectN, t, int64(i), op)
	}
	mem = run.NewValue1I(pos, OpSelectN, types.TypeMem, int64(len(results)), op)

	// as makes a register a value of type t, in block b.
	as := func(b *Block, at int, t *types.Type) *Value {
		if w.out[at] == 'i' {
			switch t.Size() {
			case 1:
				return b.NewValue1(pos, OpTrunc64to8, t, regs[at])
			case 2:
				return b.NewValue1(pos, OpTrunc64to16, t, regs[at])
			case 4:
				return b.NewValue1(pos, OpTrunc64to32, t, regs[at])
			}
		}
		return regs[at]
	}

	// The return.
	done := f.NewBlock(BlockRet)
	done.Pos = retPos
	mr := done.NewValue0(retPos, OpMakeResult, ret.Type)
	for i, slot := range w.results {
		mr.AddArg(as(done, slot, ret.Args[i].Type))
	}
	mr.AddArg(mem)
	done.SetControl(mr)
	run.AddEdgeTo(done)
	if status {
		says := regs[len(regs)-1]
		other := f.NewBlock(BlockPlain)
		other.Pos = pos
		run.Kind = BlockIf
		run.SetControl(run.NewValue2(pos, OpEq64, boolean, says, f.ConstInt64(word, 0)))
		run.Likely = BranchLikely
		run.AddEdgeTo(other)
		next := other
		if len(w.yields) > 0 {
			yield := f.NewBlock(BlockPlain)
			yield.Pos = pos
			if len(w.exits) > 0 {
				next.Kind = BlockIf
				next.SetControl(next.NewValue2(pos, OpLeq64U, boolean, says, f.ConstInt64(word, int64(len(w.yields)))))
				next.Likely = BranchLikely
				next.AddEdgeTo(yield)
				cold := f.NewBlock(BlockPlain)
				cold.Pos = pos
				next.AddEdgeTo(cold)
				next = cold
			} else {
				next.AddEdgeTo(yield)
			}
			forgeYield(f, yield, run, mem, fast.Kept, func(i int) *Value {
				switch {
				case i == len(phis)-2:
					return says
				case i == len(phis)-1:
					return nil
				}
				return regs[forgeNth(w.out, w.state, i)]
			}, phis)
		}
		if len(w.exits) > 0 && !calls {
			forgeInlined(f, hot, next, mem)
		}
		forgeExits(f, w, hot, next, says, mem, as)
	}
	deadcode(f)
	return ""
}

// forgeNth is the register in out of the same class and number within it as
// register i of the state.
func forgeNth(out, state string, i int) int {
	n := 0
	for k := range i {
		if state[k] == state[i] {
			n++
		}
	}
	for k := range out {
		if out[k] == state[i] {
			if n == 0 {
				return k
			}
			n--
		}
	}
	return -1
}

// forgeYield makes block b go to block to, whose phis take what value says of
// each, or the memory. On the way, when the scheduler or the garbage collector
// wants the goroutine to stop, it stops.
func forgeYield(f *Func, b, to *Block, mem *Value, kept []*ir.Name, value func(int) *Value, phis []*Value) {
	pos, uintptr := b.Pos, f.Config.Types.Uintptr
	sp, _ := f.spSb()
	g := b.NewValue1(pos, OpGetG, uintptr, mem)
	limit := b.NewValue2(pos, OpLoad, uintptr, b.NewValue1I(pos, OpOffPtr, uintptr, 2*uintptr.Size(), g), mem)
	b.Kind = BlockIf
	b.SetControl(b.NewValue2(pos, OpLess64U, types.Types[types.TBOOL], sp, limit))
	b.Likely = BranchUnlikely
	stop := f.NewBlock(BlockPlain)
	stop.Pos = pos
	b.AddEdgeTo(stop)
	b.AddEdgeTo(to)
	aux := StaticAuxCall(f.fe.Syslook("goschedguarded"), f.ABIDefault.ABIAnalyzeTypes(nil, nil))
	call := stop.NewValue1A(pos, OpStaticCall, types.TypeResultMem, aux, mem)
	after := stop.NewValue1I(pos, OpSelectN, types.TypeMem, 0, call)
	for _, n := range kept {
		after = stop.NewValue1A(pos, OpVarLive, types.TypeMem, n, after)
	}
	stop.AddEdgeTo(to)
	for i, phi := range phis {
		if v := value(i); v != nil {
			phi.AddArg(v)
			phi.AddArg(v)
		} else {
			phi.AddArg(mem)
			phi.AddArg(after)
		}
	}
}

// forgeAgain says whether the wrapper makes v, a value of the code Forge
// replaces, again itself: an address or a constant.
func forgeAgain(v *Value) bool {
	switch v.Op {
	case OpSP, OpSB, OpAddr, OpLocalAddr:
		return true
	}
	return len(v.Args) == 0 && opcodeTable[v.Op].rematerializeable || forgeConstant(v.Op)
}

// forgeLost says which value f's own blocks behind an exit need that the code
// does not leave in a register, if there is one.
func forgeLost(f *Func, w *forgeWhole, hot map[ID]bool) string {
	kept := map[*Value]bool{}
	for _, e := range w.exits {
		for v := range e.live {
			kept[v] = true
		}
	}
	lost := ""
	need := func(v *Value) {
		v = forgeCopied(v)
		if hot[v.Block.ID] && !v.Type.IsMemory() && !kept[v] && !forgeAgain(v) {
			lost = "an exit without " + v.Op.String()
		}
	}
	for _, e := range w.exits {
		if e.check != nil {
			need(e.check.Args[0])
			continue
		}
		edge := e.from.Succs[e.succ]
		for _, v := range edge.b.Values {
			if v.Op == OpPhi {
				need(v.Args[edge.i])
			}
		}
	}
	for _, b := range f.Blocks {
		if hot[b.ID] || !forgeReached(w, hot, b) {
			continue
		}
		for _, v := range b.Values {
			for i, a := range v.Args {
				if v.Op != OpPhi || !hot[b.Preds[i].b.ID] {
					need(a)
				}
			}
		}
		for _, c := range b.ControlValues() {
			need(c)
		}
	}
	return lost
}

// forgeExits makes the exits: from block b, each to f's own blocks, where the
// values of the code Forge replaced are now those it left in registers. None
// is missing (forgeLost).
func forgeExits(f *Func, w *forgeWhole, hot map[ID]bool, b *Block, says, mem *Value, as func(*Block, int, *types.Type) *Value) {
	if len(w.exits) == 0 {
		return
	}
	first, pos := b, b.Pos
	slots := map[*Value]int{}
	for _, e := range w.exits {
		for v, slot := range e.live {
			slots[v] = slot
		}
	}
	made := map[*Value]*Value{}
	sp, sb := f.spSb()
	instead := func(v *Value) *Value {
		v = forgeCopied(v)
		switch {
		case !hot[v.Block.ID]:
			return v
		case v.Type.IsMemory():
			return mem
		}
		if made[v] == nil {
			slot, ok := slots[v]
			switch {
			case ok:
				made[v] = as(first, slot, v.Type)
			case v.Op == OpSP:
				made[v] = sp
			case v.Op == OpSB:
				made[v] = sb
			case v.Op == OpAddr:
				made[v] = first.NewValue1IA(v.Pos, v.Op, v.Type, v.AuxInt, v.Aux, sb)
			case v.Op == OpLocalAddr:
				made[v] = first.NewValue2IA(v.Pos, v.Op, v.Type, v.AuxInt, v.Aux, sp, mem)
			case forgeAgain(v):
				made[v] = first.NewValue0IA(v.Pos, v.Op, v.Type, v.AuxInt, v.Aux)
			default:
				f.Fatalf("forge: an exit without %s", v.LongString())
			}
		}
		return made[v]
	}
	var cold []*Block
	for _, b := range f.Blocks {
		if b != first && !hot[b.ID] && b.Kind != BlockRet && forgeReached(w, hot, b) {
			cold = append(cold, b)
		}
	}
	for i, e := range w.exits {
		at := b
		if i+1 < len(w.exits) {
			at = f.NewBlock(BlockPlain)
			at.Pos = pos
			b.Kind = BlockIf
			b.SetControl(b.NewValue2(pos, OpEq64, types.Types[types.TBOOL], says, f.ConstInt64(says.Type, int64(len(w.yields)+i+1))))
			b.AddEdgeTo(at)
			next := f.NewBlock(BlockPlain)
			next.Pos = pos
			b.AddEdgeTo(next)
			b = next
		}
		if e.check != nil {
			at.Pos = e.check.Pos
			at.NewValue2(e.check.Pos, OpNilCheck, e.check.Type, instead(e.check.Args[0]), mem)
			at.Kind = BlockExit
			at.SetControl(mem)
			continue
		}
		edge := e.from.Succs[e.succ]
		at.AddEdgeTo(edge.b)
		for _, v := range edge.b.Values {
			if v.Op == OpPhi {
				v.AddArg(instead(v.Args[edge.i]))
			}
		}
	}
	for _, b := range cold {
		for _, v := range b.Values {
			for i, a := range v.Args {
				if v.Op == OpPhi && (i >= len(b.Preds) || hot[b.Preds[i].b.ID]) {
					continue // Goes with the edge.
				}
				if x := instead(a); x != a {
					v.SetArg(i, x)
				}
			}
		}
		for i, c := range b.ControlValues() {
			if x := instead(c); x != c {
				b.ReplaceControl(i, x)
			}
		}
	}
}

// forgeInlined puts in block b the marks of where calls were inlined in the
// code Forge replaces, for the tracebacks from there.
func forgeInlined(f *Func, hot map[ID]bool, b *Block, mem *Value) {
	for _, c := range f.Blocks {
		if !hot[c.ID] || c == b {
			continue
		}
		for _, v := range c.Values {
			if v.Op == OpInlMark {
				b.NewValue1I(v.Pos, OpInlMark, v.Type, v.AuxInt, mem)
			}
		}
	}
}

// forgeReached says whether b is one of f's own blocks behind an exit.
func forgeReached(w *forgeWhole, hot map[ID]bool, b *Block) bool {
	seen := map[ID]bool{}
	var work []*Block
	for _, e := range w.exits {
		if e.check == nil {
			work = append(work, e.from.Succs[e.succ].b)
		}
	}
	for len(work) > 0 {
		c := work[len(work)-1]
		work = work[:len(work)-1]
		if c == b {
			return true
		}
		if seen[c.ID] || hot[c.ID] {
			continue
		}
		seen[c.ID] = true
		for _, e := range c.Succs {
			work = append(work, e.b)
		}
	}
	return false
}

func forgeConstant(op Op) bool {
	switch op {
	case OpConst8, OpConst16, OpConst32, OpConst64, OpConst32F, OpConst64F, OpConstBool, OpConstNil:
		return true
	}
	return false
}

// forgeCombine is how the results of two parts of a kernel's loop make one:
// by an operation, after taking away what the second started with.
type forgeCombine struct {
	op    string // add, xor, or, and, smin, smax, umin, umax, or "" for a map
	start int64
	arg   int16 // the integer argument it starts with, instead of start, or -1
}

// forgeChunks makes f, for which Forge has a kernel, do a loop of more than
// forgeChunk turns by calling itself for that many at a time:
//
//	if n > 4096 && every other length >= n {
//		for i := 0; i < n; i += 4096 {
//			acc = combine(acc, f(a[i:][:min(n-i, 4096)], ...))
//		}
//		return acc
//	}
//
// Each call begins with Go's prologue, where a goroutine stops when the
// scheduler or the garbage collector asks, and its kernel does not stop. When a
// part would mean something else than the same turns of the whole loop, it says
// why, and f keeps its own loop for more turns.
func forgeChunks(f *Func, counter *Value, bound int16, lengths []int16, how forgeCombine) string {
	if why := forgeParts(f, counter, bound, lengths, how); why != "" {
		return why
	}
	info := f.OwnAux.ABIInfo()
	given := map[int64]*Value{}
	for _, v := range f.Entry.Values {
		if v.Op == OpArgIntReg || v.Op == OpArgFloatReg {
			kind := int64(0)
			if v.Op == OpArgFloatReg {
				kind = 1 << 32
			}
			given[kind|v.AuxInt] = v
		}
	}
	n := given[int64(bound)]
	mem0 := forgeMemory(f)
	if n == nil || mem0 == nil || n.Type.Size() != 8 {
		return "a loop without its bound"
	}
	var ret *Value
	for _, b := range f.Blocks {
		if b.Kind == BlockRet {
			ret = forgeCopied(b.Controls[0])
		}
	}
	if ret == nil || len(ret.Args) > 2 || (len(ret.Args) == 2) != (how.op != "") {
		return "a loop of other results"
	}
	var result *types.Type
	var start *Value
	if len(ret.Args) == 2 {
		result = ret.Args[0].Type
		if !result.IsInteger() {
			return "a loop of other results"
		}
		start = forgeInt(f, result, how.start)
		if how.arg >= 0 {
			start = given[int64(how.arg)]
		}
		if start == nil || start.Type.Size() != result.Size() {
			return "a loop without its start"
		}
	}
	sort.Slice(lengths, func(i, j int) bool { return lengths[i] < lengths[j] })
	// The kernel compares lengths f itself does not use.
	for _, p := range info.InParams() {
		if p.Type.IsSlice() && len(p.Registers) == 3 && given[int64(p.Registers[1])] == nil {
			l := int64(p.Registers[1])
			given[l] = f.Entry.NewValue0IA(f.Entry.Pos, OpArgIntReg, types.Types[types.TINT], l, &AuxNameOffset{p.Name, int64(types.PtrSize)})
		}
	}
	for _, l := range lengths {
		if given[int64(l)] == nil {
			return "a loop without a length"
		}
	}

	pos, boolean, word := f.Entry.Pos, types.Types[types.TBOOL], n.Type
	rest := forgeSplit(f)
	b := f.Entry
	test := func(x, y *Value) { // goes on in a new block when x <= y
		b.Kind = BlockIf
		b.SetControl(b.NewValue2(pos, OpLeq64, boolean, x, y))
		b.Likely = BranchUnlikely
		next := f.NewBlock(BlockPlain)
		next.Pos = pos
		b.AddEdgeTo(next)
		b.AddEdgeTo(rest)
		b = next
	}
	test(f.ConstInt64(word, forgeChunk+1), n)
	for i, l := range lengths {
		if l != bound && (i == 0 || l != lengths[i-1]) {
			test(n, given[int64(l)])
		}
	}

	loop := f.NewBlock(BlockPlain)
	loop.Pos = pos
	b.AddEdgeTo(loop)
	at := loop.NewValue1(pos, OpPhi, word, f.ConstInt64(word, 0))
	mem := loop.NewValue1(pos, OpPhi, types.TypeMem, mem0)
	var acc *Value
	if result != nil {
		acc = loop.NewValue1(pos, OpPhi, result, start)
	}
	// The last call has some turns left, more than any index f checks before
	// its loop: one of more than forgeChunk and less than twice that does half.
	left := loop.NewValue2(pos, OpSub64, word, n, at)
	chunk, half := f.ConstInt64(word, forgeChunk), f.ConstInt64(word, forgeLeast)
	most := loop.NewValue3(pos, OpCondSelect, word, half, chunk, loop.NewValue2(pos, OpLess64, boolean, left, f.ConstInt64(word, 2*forgeChunk)))
	turns := loop.NewValue3(pos, OpCondSelect, word, left, most, loop.NewValue2(pos, OpLeq64, boolean, left, chunk))
	counts := map[int64]bool{int64(bound): true}
	for _, l := range lengths {
		counts[int64(l)] = true
	}
	var args []*Value
	nint := len(f.Config.intParamRegs)
	for _, p := range info.InParams() {
		size := int64(0)
		if p.Type.IsSlice() {
			size = p.Type.Elem().Size()
		}
		for i, r := range p.Registers {
			key := int64(r)
			if int(r) >= nint {
				key = 1<<32 | int64(int(r)-nint)
			}
			v := given[key]
			switch {
			case size > 0 && i == 0 && v != nil:
				by := loop.NewValue2(pos, OpMul64, word, at, f.ConstInt64(word, size))
				v = loop.NewValue2(pos, OpAddPtr, v.Type, v, by)
			case size > 0 && i > 0, counts[key]:
				v = turns
			case v == nil && int(r) >= nint:
				// Not used: any number will do.
				v = f.ConstFloat64(types.Types[types.TFLOAT64], 0)
			case v == nil:
				v = f.ConstInt64(types.Types[types.TUINT64], 0)
			}
			args = append(args, v)
		}
	}
	list := []*types.Type{types.TypeMem}
	if result != nil {
		list = []*types.Type{result, types.TypeMem}
	}
	call := loop.NewValue0A(pos, OpStaticCall, types.NewResults(list), StaticAuxCall(f.OwnAux.Fn, info))
	call.AuxInt = info.ArgWidth()
	call.AddArgs(args...)
	call.AddArg(mem)
	after := loop.NewValue1I(pos, OpSelectN, types.TypeMem, int64(len(list)-1), call)
	mem.AddArg(after)
	next := loop.NewValue2(pos, OpAdd64, word, at, turns)
	at.AddArg(next)
	var sum *Value
	if result != nil {
		sum = forgeMerge(loop, how.op, acc, loop.NewValue1I(pos, OpSelectN, result, 0, call), start)
		acc.AddArg(sum)
	}
	loop.Kind = BlockIf
	loop.SetControl(loop.NewValue2(pos, OpLess64, boolean, next, n))
	loop.Likely = BranchLikely
	done := f.NewBlock(BlockRet)
	done.Pos = pos
	loop.AddEdgeTo(loop)
	loop.AddEdgeTo(done)
	mr := done.NewValue0(pos, OpMakeResult, ret.Type)
	if result != nil {
		mr.AddArg(sum)
	}
	mr.AddArg(after)
	done.SetControl(mr)
	f.invalidateCFG()
	return ""
}

// forgeParts says why calls of f for a part of its loop each do not make the
// whole loop, if they do not. Each starts counting at 0, with slices that start
// at its first element, and with its number of turns for the bound and for
// every length. So f may use its counter and those pointers only to load and
// store the element of the turn, and the lengths only for the loop's condition
// and for bounds checks. An element loaded before the loop is another one in
// each call: it must be one the loop goes over, and the result the smallest or
// the largest of those as they are.
func forgeParts(f *Func, counter *Value, bound int16, lengths []int16, how forgeCombine) string {
	counts := map[int64]bool{int64(bound): true}
	for _, l := range lengths {
		counts[int64(l)] = true
	}
	sizes := map[int64]int64{} // of the elements, by the register of the slice's pointer
	for _, p := range f.OwnAux.ABIInfo().InParams() {
		switch {
		case len(p.Registers) == 0 && p.Type.Size() > 0:
			return "an argument in memory"
		case p.Type.IsSlice() && len(p.Registers) == 3:
			sizes[int64(p.Registers[0])] = p.Type.Elem().Size()
			counts[int64(p.Registers[1])], counts[int64(p.Registers[2])] = true, true
		}
	}
	if how.arg >= 0 && counts[int64(how.arg)] {
		return "it computes with a length"
	}
	if counter == nil {
		return "a loop without its counter"
	}
	// What a value is of the turn: 0 is nothing.
	const (
		count   = iota + 1 // a length
		start              // the pointer of a slice
		turn               // the counter
		next               // the counter's next value
		scaled             // the counter times the size of an element
		element            // the address of the element of the turn
	)
	constant := func(v *Value, c int64) bool {
		v = forgeCopied(v)
		return v.Op == OpConst64 && v.AuxInt == c
	}
	// offset is whether v is the counter times size.
	offset := func(v *Value, size int64) bool {
		v = forgeCopied(v)
		switch v.Op {
		case OpLsh64x64:
			for shift := range int64(8) {
				if 1<<shift == size && constant(v.Args[1], shift) {
					return forgeCopied(v.Args[0]) == counter
				}
			}
		case OpMul64:
			x, y := forgeCopied(v.Args[0]), forgeCopied(v.Args[1])
			return x == counter && constant(y, size) || y == counter && constant(x, size)
		}
		return v == counter && size == 1
	}
	kind := func(v *Value) int {
		switch v = forgeCopied(v); v.Op {
		case OpArgIntReg:
			if _, ok := sizes[v.AuxInt]; ok {
				return start
			} else if counts[v.AuxInt] {
				return count
			}
		case OpAdd64:
			x, y := forgeCopied(v.Args[0]), forgeCopied(v.Args[1])
			if x == counter && constant(y, 1) || y == counter && constant(x, 1) {
				return next
			}
		case OpLsh64x64, OpMul64:
			if forgeCopied(v.Args[0]) == counter || forgeCopied(v.Args[1]) == counter {
				return scaled
			}
		case OpAddPtr:
			if p := forgeCopied(v.Args[0]); p.Op == OpArgIntReg && sizes[p.AuxInt] > 0 && offset(v.Args[1], sizes[p.AuxInt]) {
				return element
			}
		}
		if v == counter {
			return turn
		}
		return 0
	}
	var first *Value // a load before the loop
	for _, b := range f.Blocks {
		for _, c := range b.ControlValues() {
			if kind(c) != 0 {
				return "it decides by a length or by its counter"
			}
		}
		for _, v := range b.Values {
			if v.Op == OpCopy {
				continue
			}
			for i, a := range v.Args {
				k, ok := kind(a), false
				switch k {
				case 0:
					continue
				case count:
					ok = v.Op == OpLess64 && i == 1 && kind(v.Args[0]) == turn
				case start:
					ok = kind(v) == element
					if v.Op == OpLoad && first == nil {
						first, ok = v, true
					}
				case turn:
					ok = v.Op == OpLess64 && i == 0 && kind(v.Args[1]) == count || kind(v) == next || kind(v) == scaled || kind(v) == element
				case next:
					ok = v == counter
				case scaled:
					ok = kind(v) == element
				case element:
					ok = (v.Op == OpLoad || v.Op == OpStore) && i == 0
				}
				if k == count || k == turn {
					ok = ok || v.Op == OpIsInBounds || v.Op == OpIsSliceInBounds || v.Op == OpPanicBounds
				}
				switch {
				case ok:
				case k == count:
					return "it computes with a length"
				case k == start:
					return "it uses another element than that of the turn"
				default:
					return "it computes with its counter"
				}
			}
		}
	}
	if first != nil && !forgeReduces(f, counter, first, how, func(v *Value) bool { return kind(v) == element }) {
		return "it starts with an element it does not reduce"
	}
	return ""
}

// forgeReduces says whether first, the first element of a slice, is only what
// f's loop starts with to find the smallest or the largest of that slice's
// elements: after each turn it has what it had or the element, as it is.
func forgeReduces(f *Func, counter, first *Value, how forgeCombine, element func(*Value) bool) bool {
	switch how.op {
	case "smin", "smax", "umin", "umax":
	default:
		return false
	}
	var acc *Value
	for _, b := range f.Blocks {
		for _, v := range b.Values {
			for _, a := range v.Args {
				if v.Op == OpCopy || forgeCopied(a) != first {
					continue
				}
				if v.Op != OpPhi || v.Block != counter.Block || acc != nil {
					return false
				}
				acc = v
			}
		}
	}
	if acc == nil {
		return false
	}
	seen, work := map[*Value]bool{first: true, acc: true}, append([]*Value{}, acc.Args...)
	for len(work) > 0 {
		v := forgeCopied(work[len(work)-1])
		work = work[:len(work)-1]
		if seen[v] {
			continue
		}
		seen[v] = true
		switch {
		case v.Op == OpPhi && v.Block != counter.Block:
			work = append(work, v.Args...)
		case v.Op == OpCondSelect:
			work = append(work, v.Args[:2]...)
		case v.Op != OpLoad || !element(v.Args[0]) || v.Type.Size() != first.Type.Size() || forgePointer(v.Args[0]) != forgePointer(first.Args[0]):
			return false
		}
	}
	return true
}

// forgeInt is a constant of type t.
func forgeInt(f *Func, t *types.Type, c int64) *Value {
	switch t.Size() {
	case 1:
		return f.ConstInt8(t, int8(c))
	case 2:
		return f.ConstInt16(t, int16(c))
	case 4:
		return f.ConstInt32(t, int32(c))
	}
	return f.ConstInt64(t, c)
}

// forgeMerge combines the results x and y of two parts that both started with
// the value start, which counts once.
func forgeMerge(b *Block, op string, x, y, start *Value) *Value {
	t := x.Type
	size := map[int64]int{1: 0, 2: 1, 4: 2, 8: 3}[t.Size()]
	two := func(x, y *Value, ops ...Op) *Value { return b.NewValue2(b.Pos, ops[size], t, x, y) }
	switch op {
	case "add":
		return two(x, two(y, start, OpSub8, OpSub16, OpSub32, OpSub64), OpAdd8, OpAdd16, OpAdd32, OpAdd64)
	case "xor":
		return two(x, two(y, start, OpXor8, OpXor16, OpXor32, OpXor64), OpXor8, OpXor16, OpXor32, OpXor64)
	case "or":
		return two(x, y, OpOr8, OpOr16, OpOr32, OpOr64)
	case "and":
		return two(x, y, OpAnd8, OpAnd16, OpAnd32, OpAnd64)
	}
	// The smaller or the larger: no size but the last has every operation.
	wide, less := types.Types[types.TINT64], OpLess64
	if op[0] == 'u' {
		wide, less = types.Types[types.TUINT64], OpLess64U
	}
	extended := func(x *Value) *Value {
		switch {
		case size == 3:
			return x
		case op[0] == 'u':
			return b.NewValue1(b.Pos, [...]Op{OpZeroExt8to64, OpZeroExt16to64, OpZeroExt32to64}[size], wide, x)
		}
		return b.NewValue1(b.Pos, [...]Op{OpSignExt8to64, OpSignExt16to64, OpSignExt32to64}[size], wide, x)
	}
	x, y = extended(x), extended(y)
	smaller := b.NewValue2(b.Pos, less, types.Types[types.TBOOL], x, y)
	if op[1:] == "max" {
		x, y = y, x
	}
	if size == 3 {
		return b.NewValue3(b.Pos, OpCondSelect, t, x, y, smaller)
	}
	r := b.NewValue3(b.Pos, OpCondSelect, wide, x, y, smaller)
	return b.NewValue1(b.Pos, [...]Op{OpTrunc64to8, OpTrunc64to16, OpTrunc64to32}[size], t, r)
}

// forgeWholeOK says whether f may be compiled whole: it is not part of the
// runtime, which runs the goroutines themselves, and no register belongs to
// its module.
func forgeWholeOK(f *Func) bool {
	return !base.Flag.CompilingRuntime && !f.Config.ctxt.Flag_dynlink
}
