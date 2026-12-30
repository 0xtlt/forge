// Forge's addition to cmd/compile/internal/ssa, added by the compiler
// overlay that `forge go --forge-mode=forge` builds from the local GOROOT.
// It is not part of the Go distribution.
//
// Right before `lower`, a candidate function is described to a Forge
// helper process (`forge go --forge-internal-codegen`), which
// matches it against a few verified loop and arithmetic shapes, the kernels, or
// translates it whole, compiles it with Forge and checks the machine code. The
// answer is kept on the function; genssa emits it with Go's own code (ssagen's
// forge_overlay.go): a kernel beside the function's code, behind guards, and a
// whole function in its place (forge_whole.go). Every function the helper
// declines, and every failure of the helper, keeps Go's code alone. An answer
// that does not pass the checks here (forgeParse, forge_check.go) is a failure
// of the helper.

package ssa

import (
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"cmd/compile/internal/base"
	"cmd/compile/internal/ir"
	"cmd/compile/internal/types"
	"cmd/internal/obj"
	"internal/buildcfg"
)

// The protocol between this compiler and the helper.
const forgeProtocol = "forge-go-codegen 4"

const (
	// The most values a candidate has: larger functions are no candidates.
	forgeMaxValues = 1536
	// The most bytes of an answer, and the most instructions of a kernel and of
	// a whole function, which may have some twice (an arm64 pair of loads).
	forgeMaxAnswer = 1 << 20
	forgeMaxItems  = 1024
	forgeMaxWhole  = 8192
	// How long one answer may take.
	forgeTimeout = 60 * time.Second
)

func init() {
	// `forge go` checks that a built compiler has this file.
	if os.Getenv("__FORGE_GO_OVERLAY_PROBE") != "" {
		fmt.Println(forgeProtocol)
		os.Exit(0)
	}
}

// Kinds of ForgeItem. Those from ForgeB on are branches.
const (
	ForgeWord      = iota // an arm64 instruction, as is
	ForgeBytes            // an amd64 instruction, as is
	ForgeRet              // return (Go's own RET, with its epilogue), or the end of a whole function's code
	ForgeLoad             // arm64 load of Size bytes of register Reg (a float one if Float) at Offset in the frame
	ForgeStore            // the same, storing
	ForgeFrame            // an amd64 instruction with an operand in the frame: Bytes, 4 bytes for its place, After
	ForgeCalls            // the call Call
	ForgeSymbol           // the address of Symbol, so many bytes on (Place), to register Reg
	ForgeSlotLoad         // pointer slot Offset to register Reg
	ForgeSlotStore        // the same, the other way
	ForgeB                // arm64 branch: Cond 0..13, or 14 for always
	ForgeCBZ              // compare Reg with zero and branch (Wide: 64 bits)
	ForgeCBNZ
	ForgeTBZ // test bit Bit of Reg and branch
	ForgeTBNZ
	ForgeJ // amd64 jump: Cond 0..15 as the instruction set numbers them, or 16 for always
)

// ForgeFast is verified machine code: a fast path or a whole function. When
// every guard of a fast path holds at the entry of the function, Items run in
// its place and return; otherwise Go's code runs. The code of a whole function
// is that of the operation Op.
type ForgeFast struct {
	Direct bool // no Go body for a verified register-only integer leaf
	Kind   string
	Align  int
	Fused  int // multiplications fused with an addition (see forgeFused)
	Guards []ForgeGuard
	// Moves put arguments and constants where the items read them, once the
	// guards hold.
	Moves []ForgeMove
	Items []ForgeItem
	// What ssagen keeps between the start and the end of the function.
	Pending any

	// Of a whole function: the operation, and the variable that is its frame.
	Op        *Value
	Frame     *ir.Name
	FrameSize int64
	// The pointer slots: variables of one pointer each.
	Slots []*ir.Name
	// Kept are the variables with pointers that the code has the addresses of.
	Kept []*ir.Name

	whole   *forgeWhole  // what forgeWrap needs
	combine forgeCombine // what forgeChunks needs
	uncut   string       // why it must not do a longer loop in parts, or ""
}

// ForgeGuard holds when integer argument register Reg is, as a signed
// number, at least ("ge") or at most ("le") Imm, or at least register Reg2
// ("gr"); when the arrays of Len elements of 1<<Imm bytes that Reg and Reg2
// point to are the same or have no byte in common ("dj"); or when the
// processor has SSE4.1 ("sse41", amd64). Registers are numbered as Go's
// integer arguments are.
type ForgeGuard struct {
	Cond string
	Reg  int16
	Reg2 int16
	Len  int16
	Imm  int64
}

// ForgeMove copies integer argument register From, or the constant Imm when
// From is -1, to To: the register of an integer argument on arm64, and of an
// argument of the C calling convention on amd64 (0 to 5: DI, SI, DX, CX, R8,
// R9).
type ForgeMove struct {
	To, From int16
	Imm      int64
}

// ForgeItem is one instruction of the fast path. Branches name the index
// of their target item.
type ForgeItem struct {
	Kind   uint8
	Word   uint32
	Bytes  []byte
	Cond   uint8
	Reg    int16
	Wide   bool
	Bit    uint8
	Target int
	Float  bool
	Size   uint8
	Offset int32
	After  []byte
	Call   *ForgeCall
	Symbol *obj.LSym
	Place  int64
}

var forgeConnect func(string) *os.File

var forge struct {
	once   sync.Once
	socket string // optional Unix socket owned by this build
	helper string // the forge executable: "" when Forge's code generation is off
	only   bool   // explicitly requested functions can be arbitrarily small
	stats  string // where the outcomes go, or ""
	failed string // created when the helper fails, or ""

	mu     sync.Mutex
	cmd    *exec.Cmd
	in     *os.File
	out    *os.File
	broken string // why the helper is gone

	peerMu sync.Mutex
	peer   *os.File // second stream, opened only for overlapping requests

	logMu     sync.Mutex
	log       *os.File
	logFailed bool
}

func forgeInit() {
	forge.helper = os.Getenv("__FORGE_GO_CODEGEN")
	if conn, ok := strings.CutPrefix(forge.helper, "unix:"); ok {
		forge.socket, forge.helper, _ = strings.Cut(conn, "\n")
	}
	forge.only = os.Getenv("__FORGE_GO_ONLY") != ""
	forge.stats = os.Getenv("__FORGE_GO_STATS")
	forge.failed = os.Getenv("__FORGE_GO_FAILED")
}

// forgeBeforePass runs before every pass.
func forgeBeforePass(f *Func, pass string) {
	switch pass {
	case "lower":
		forgeBeforeLower(f)
	case "schedule":
		forgeFused(f)
	}
}

// forgeFused drops a fast path that does not fuse as many multiplications
// with additions as f's own code now does: each rounds once, not twice. For a
// whole function, which has no code of its own by now, forgeFusesWhole did.
func forgeFused(f *Func) {
	fast := f.ForgeFast
	if fast == nil || fast.Op != nil || fast.Direct {
		return
	}
	n := 0
	for _, b := range f.Blocks {
		for _, v := range b.Values {
			switch v.Op.String() { // By name: Go 1.24 has no VFMADD231SS.
			case "VFMADD231SS", "VFMADD231SD", "FMADDS", "FMADDD", "FMSUBS", "FMSUBD", "FNMADDS", "FNMADDD", "FNMSUBS", "FNMSUBD":
				n++
			}
		}
	}
	if n != fast.Fused {
		f.ForgeFast = nil
		forgeLog(f, "rejected", fast.Kind, fmt.Sprintf("%d fused multiplications for Go's %d", fast.Fused, n))
		return
	}
	forgeLog(f, "emitted", fast.Kind, "-")
}

// forgeBeforeLower runs right before the lower pass.
func forgeBeforeLower(f *Func) {
	forge.once.Do(forgeInit)
	if forge.helper == "" || f.Config.arch != "arm64" && f.Config.arch != "amd64" || !f.Config.optimize {
		return
	}
	if why := forgeCandidate(f); why != "" {
		forgeLog(f, "rejected", "-", why)
		return
	}
	// Drop unreachable values before borrowing any of them. In particular,
	// forgeInFrame must still be able to restore the original controls after
	// declining a checked answer. A deadcode pass during validation could
	// recycle the values saved for that rollback.
	deadcode(f)
	if !forge.only && forgeTooSmall(f) {
		forgeLog(f, "rejected", "-", "too little work")
		return
	}
	var tables, frame func()
	whole := false
	if forgeWholeOK(f) {
		tables, frame = forgeTables(f), forgeInFrame(f)
		defer func() {
			if !whole {
				tables()
				if frame != nil {
					frame()
				}
			}
		}()
	}
	request, why := forgeRequest(f, frame != nil)
	if why != "" {
		forgeLog(f, "rejected", "-", why)
		return
	}
	fast, kind, why, err := forgeAsk(f, request)
	if err != nil {
		forgeLog(f, "fallback", "-", "helper: "+err.Error())
		return
	}
	if fast == nil {
		outcome, why, _ := strings.Cut(why, " ")
		if outcome == "reject" {
			outcome = "rejected"
		}
		_, why, _ = strings.Cut(why, " ") // the shape, which is kind
		forgeLog(f, outcome, kind, why)
		return
	}
	if fast.whole != nil {
		// Both leave f alone when they say why its own code stays.
		why := forgeFusesWhole(f, fast)
		if why == "" {
			why = forgeWrap(f, fast, fast.whole)
		}
		if why != "" {
			forgeLog(f, "rejected", fast.Kind, why)
			return
		}
		fast.whole, whole = nil, true
		forgeLog(f, "emitted", fast.Kind, "-")
	} else if frame == nil && forgeDiscardLeaf(f, fast) {
		fast.Direct = true
		forgeLog(f, "emitted", fast.Kind, "-")
	} else if fast.Kind != "scalar" && forgeWholeOK(f) {
		bound, why := fast.Guards[0].Reg, fast.uncut
		loop, _ := forgeBound(f)
		lengths, _ := forgeLengths(f, &forgeLoop{counter: loop, bound: bound, least: fast.Guards[0].Imm})
		if why == "" {
			why = forgeChunks(f, loop, bound, lengths, fast.combine)
		}
		if why != "" {
			forgeLog(f, "note", fast.Kind, "long loops stay Go's: "+why)
		}
	}
	f.ForgeFast = fast
}

// No optional instruction-selection or scheduling work remains for a
// register-only leaf or an already replaced single-block wrapper. Keep
// required passes for ABI, GC liveness, frame layout and debug metadata.
func forgeTrivial(f *Func) bool {
	fast := f.ForgeFast
	return forgeDirectLeaves && fast != nil && len(f.Blocks) == 1 && (fast.Direct || fast.Op != nil)
}

// forgeDiscardLeaf replaces only arithmetic with no observable effect except
// the single result already computed by the checked Forge instructions.
// Keep a typed return for the required Go passes. forgeLeaf must either emit
// those instructions or abort the compiler, never emit the placeholder.
func forgeDiscardLeaf(f *Func, fast *ForgeFast) bool {
	if !forgeDirectLeaves || fast.Kind != "scalar" || fast.Fused != 0 || len(fast.Guards) != 0 ||
		len(f.Blocks) != 1 || f.Entry.Kind != BlockRet || !forgeWholeOK(f) {
		return false
	}
	mr := f.Entry.Controls[0]
	if mr == nil || mr.Op != OpMakeResult || len(mr.Args) != 2 || mr.Args[1].Op != OpInitMem || !mr.Args[0].Type.IsInteger() {
		return false
	}
	for _, p := range f.OwnAux.ABIInfo().InParams() {
		if len(p.Registers) != 1 || !p.Type.IsInteger() {
			return false
		}
	}
	for _, v := range f.Entry.Values {
		if v.Op == OpInlMark || v.Op.IsCall() || v != mr && v.Op != OpInitMem && v.Type.IsMemory() {
			return false
		}
	}
	mr.SetArg(0, forgeInt(f, mr.Args[0].Type, 0))
	deadcode(f)
	return true
}

// forgeLog notes what became of a function, when `forge go` counts.
func forgeLog(f *Func, outcome, kind, detail string) {
	if forge.stats == "" {
		return
	}
	forge.logMu.Lock()
	defer forge.logMu.Unlock()
	if forge.logFailed {
		return
	}
	if forge.log == nil {
		name := fmt.Sprintf("%s/codegen-%d.log", forge.stats, os.Getpid())
		file, err := os.OpenFile(name, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
		if err != nil {
			forge.logFailed = true
			return
		}
		forge.log = file
	}
	clean := func(s string) string {
		if !strings.ContainsAny(s, "\t\n") {
			return s
		}
		return strings.ReplaceAll(strings.ReplaceAll(s, "\t", " "), "\n", " ")
	}
	line := fmt.Sprintf("%s\t%s\t%s\t%s.%s\n", outcome, clean(kind), clean(detail), base.Ctxt.Pkgpath, clean(f.Name))
	forge.log.WriteString(line)
}

// forgeType names a type for the helper.
func forgeType(t *types.Type) string {
	switch {
	case t == nil:
		return "other"
	case t.IsResults():
		return "results"
	case t.IsTuple():
		return "tuple"
	case t.IsMemory():
		return "mem"
	case t.IsBoolean():
		return "bool"
	case t.IsInteger():
		sign := "u"
		if t.IsSigned() {
			sign = "i"
		}
		return sign + strconv.FormatInt(t.Size()*8, 10)
	case t.IsFloat():
		return "f" + strconv.FormatInt(t.Size()*8, 10)
	case t.IsPtrShaped():
		return "ptr"
	}
	return "other"
}

// Avoid preparing interface tables and frame checks for functions
// that cannot use this calling convention.
func forgeCandidate(f *Func) string {
	fn := f.fe.Func()
	switch {
	case fn == nil:
		return "no function"
	case fn.Pragma&^(ir.Noinline|ir.Noescape) != 0:
		return "pragma"
	case fn.Sym().Linkname != "":
		return "linkname"
	case fn.OClosure != nil:
		return "closure"
	case fn.Wrapper() || fn.ABIWrapper():
		return "wrapper"
	case fn.Dupok():
		return "generic or dupok"
	case fn.IsPackageInit():
		return "init"
	case f.NoSplit:
		return "nosplit"
	case f.ABISelf != f.ABI1 || f.OwnAux == nil:
		return "not ABIInternal"
	}
	if fn.HasDefer() {
		return "defer" // What it defers may return from it.
	}
	count := 0
	for _, b := range f.Blocks {
		count += len(b.Values)
		if count > forgeMaxValues {
			return "too large"
		}
	}
	return ""
}

// forgeRequest describes f to the helper, or says why it is no candidate.
func forgeRequest(f *Func, frame bool) ([]byte, string) {
	// A function may be compiled whole when what it calls on the way to its
	// returns takes and returns all in registers; one that calls nothing,
	// writes no pointers and panics in no way but on its bounds checks may
	// have a kernel.
	whole, hot, values := forgeWholeOK(f), forgeHot(f), 0
	calls := map[*Value]*ForgeCall{}
	for _, b := range f.Blocks {
		for _, v := range b.Values {
			values++
			switch {
			case v.Op == OpPanicBounds:
				// A bounds check: the helper proves it, declines, or leaves it
				// to Go's code.
			case v.Op == OpMakeResult:
				// The results and the memory: the helper checks the memory is
				// the function's initial one, or its one store's.
			case (v.Op.IsCall() || v.Op == OpWB) && !whole:
				return nil, "calls"
			case (v.Op.IsCall() || v.Op == OpWB) && hot[b.ID]:
				c, why := forgeCallOf(f, v)
				if why != "" {
					return nil, why
				}
				calls[v] = c
			case v.Op == OpStore && forgeStored(v) != nil:
				// Numbers only: no write barrier, nothing a collection reads.
			case v.Type.IsMemory() && v.Op != OpInitMem && v.Op != OpPhi && !whole:
				return nil, "memory effects"
			}
		}
	}
	// The frame check may have added values.
	if values > forgeMaxValues {
		return nil, "too large"
	}
	info := f.OwnAux.ABIInfo()
	if info == nil {
		return nil, "no ABI"
	}
	level := 0
	if f.Config.arch == "amd64" {
		level = buildcfg.GOAMD64
	}
	fma := 1
	if base.FmaHash != nil {
		fma = 0 // Go fuses some multiply-adds and not others (GOFMAHASH).
	}
	// Only the temporary frame queries can have left dead values since
	// deadcode. Keep them out of the request without mutating the graph.
	var live []bool
	if frame {
		_, live = findlive(f)
		defer f.Cache.freeBoolSlice(live)
	}
	// Single allocation for typical functions. Keep the existing wire
	// format without building a string for every list of operands.
	// Reserve the frame header so sending this request needs no second copy.
	buf := make([]byte, 4, 192+40*values+24*len(f.Blocks))
	buf = fmt.Appendf(buf, "%s\nfunc %s.%s\ngoos %s\ngoarch %s %d %d\n", forgeProtocol, base.Ctxt.Pkgpath, f.Name, buildcfg.GOOS, f.Config.arch, level, fma)
	nint := len(f.Config.intParamRegs)
	next, nextFloat := 0, 0
	for _, p := range info.InParams() {
		if len(p.Registers) == 0 {
			if p.Type.Size() != 0 {
				if !whole {
					return nil, "stack arguments"
				}
				buf = append(buf, "param stack\n"...)
			}
			continue
		}
		kind := "other"
		switch {
		case p.Type.IsSlice():
			kind = "slice " + strconv.FormatInt(p.Type.Elem().Size(), 10)
		case p.Type.IsInteger(), p.Type.IsFloat():
			kind = forgeType(p.Type)
		}
		buf = append(buf, "param "...)
		buf = append(buf, kind...)
		for _, r := range p.Registers {
			if n := int(r) - nint; n >= 0 {
				if n != nextFloat {
					return nil, "argument registers"
				}
				nextFloat++
				buf = fmt.Appendf(buf, " f%d", n)
				continue
			}
			if int(r) != next {
				return nil, "argument registers"
			}
			next++
			buf = fmt.Appendf(buf, " %d", r)
		}
		buf = append(buf, '\n')
	}
	result := "-"
	for i, out := range info.OutParams() {
		if len(out.Registers) == 0 && out.Type.Size() != 0 {
			return nil, "stack results"
		}
		// One integer, for a kernel.
		if i == 0 && len(out.Registers) == 1 && out.Registers[0] == 0 && out.Type.IsInteger() {
			result = forgeType(out.Type)
			continue
		}
		if !whole {
			return nil, "result"
		}
		result = "other"
	}
	general := 0
	if whole {
		general = 1
	}
	buf = fmt.Appendf(buf, "result %s\ngeneral %d\nentry %d\n", result, general, f.Entry.ID)
	locals := map[*ir.Name]int{}
	ids := func(n int, id func(int) ID) {
		buf = append(buf, ' ')
		if n == 0 {
			buf = append(buf, '-')
			return
		}
		for i := 0; i < n; i++ {
			if i != 0 {
				buf = append(buf, ',')
			}
			buf = strconv.AppendInt(buf, int64(id(i)), 10)
		}
	}
	for _, b := range f.Blocks {
		controls := b.ControlValues()
		// Which way is the rare one, among those that go on or call first.
		kind := b.Kind.String()
		if b.Kind == BlockIf && len(calls) != 0 {
			kind += map[BranchPrediction]string{BranchLikely: "+", BranchUnlikely: "-"}[b.Likely]
		}
		buf = append(buf, "block "...)
		buf = strconv.AppendInt(buf, int64(b.ID), 10)
		buf = append(buf, ' ')
		buf = append(buf, kind...)
		ids(len(b.Succs), func(i int) ID { return b.Succs[i].Block().ID })
		ids(len(b.Preds), func(i int) ID { return b.Preds[i].Block().ID })
		ids(len(controls), func(i int) ID { return controls[i].ID })
		buf = append(buf, '\n')
		for _, v := range b.Values {
			if live != nil && !live[v.ID] {
				continue
			}
			aux := "-"
			if v.Aux != nil {
				aux = "aux"
			}
			switch t, _ := v.Aux.(*types.Type); {
			case v.Op == OpStore:
				aux = "type:" + forgeType(t)
			case (v.Op == OpZero || v.Op == OpMove) && t != nil && !t.HasPointers():
				aux = "plain"
			}
			if c := calls[v]; c != nil && c.Room == 0 {
				aux = forgeCallAux(c)
			}
			if n, ok := v.Aux.(*ir.Name); ok && n != nil && v.Op != OpArg {
				if _, ok := locals[n]; !ok {
					locals[n] = len(locals)
				}
				// Whether the variable has to stay in Go's frame: the collector
				// finds pointers only there, and the caller has written the
				// parameters and reads the results in its own frame.
				stays := 0
				if n.Type().HasPointers() {
					if stays = 1; v.Op == OpLocalAddr && hot[b.ID] && !forgeKept(n) {
						return nil, "a variable on the stack with pointers"
					}
				}
				if n.Class != ir.PAUTO {
					stays = 1
				}
				aux = fmt.Sprintf("local:%d:%d:%d", locals[n], n.Type().Size(), stays)
			}
			buf = append(buf, 'v', ' ')
			buf = strconv.AppendInt(buf, int64(v.ID), 10)
			buf = append(buf, ' ')
			buf = strconv.AppendInt(buf, int64(b.ID), 10)
			buf = append(buf, ' ')
			buf = append(buf, v.Op.String()...)
			buf = append(buf, ' ')
			buf = append(buf, forgeType(v.Type)...)
			buf = append(buf, ' ')
			buf = strconv.AppendInt(buf, v.AuxInt, 10)
			buf = append(buf, ' ')
			buf = append(buf, aux...)
			ids(len(v.Args), func(i int) ID { return v.Args[i].ID })
			buf = append(buf, '\n')
		}
	}
	return append(buf, "end\n"...), ""
}

// forgeStored is the type a store writes, when that is a number.
func forgeStored(v *Value) *types.Type {
	if t, ok := v.Aux.(*types.Type); ok && (t.IsInteger() || t.IsFloat()) && t.Size() <= 8 {
		return t
	}
	return nil
}

// forgeAsk sends one request to the helper, which it starts the first
// time, and reads the answer (see forgeParse). A helper that fails, or whose
// answer this compiler refuses, is not asked again: every later request
// fails, and `forge go` compiles the package again with Go's compiler.
func forgeAsk(f *Func, request []byte) (fast *ForgeFast, kind, why string, err error) {
	// If another backend thread is waiting on the worker, overlap a second
	// request on its own ordered stream. Keep validation, failure handling
	// and the per-process fallback serialized under the original lock.
	var answer []byte
	if !forge.mu.TryLock() {
		if forge.socket != "" && forgeConnect != nil && base.Flag.PgoProfile == "" && forge.peerMu.TryLock() {
			if forge.peer == nil {
				forge.peer = forgeConnect(forge.socket)
			}
			if forge.peer != nil {
				answer, err = forgeIO(forge.peer, forge.peer, request)
				if err != nil {
					forge.peer.Close()
					forge.peer = nil
				}
			}
			forge.peerMu.Unlock()
		}
		forge.mu.Lock()
	}
	defer forge.mu.Unlock()
	if forge.broken != "" {
		return nil, "-", "", errors.New(forge.broken)
	}
	if answer == nil && err == nil {
		answer, err = forgeExchange(request)
	}
	if err == nil {
		fast, kind, why, err = forgeParse(f, answer)
	}
	if err != nil {
		forge.broken = err.Error()
		if forge.cmd != nil && forge.cmd.Process != nil {
			forge.cmd.Process.Kill()
		}
		if forge.failed != "" {
			if file, e := os.Create(forge.failed); e == nil {
				file.WriteString(forge.broken + "\n")
				file.Close()
			}
		}
		return nil, "-", "", err
	}
	return fast, kind, why, nil
}

// The SSA configuration is made after the compiler has parsed its
// flags. Let the helper load while Go prepares its first functions.
// The first request still takes the lock, starts the helper itself on
// a missed start, and uses the same timeout and verification path.
func forgeWarm() {
	if runtime.GOOS != "darwin" || runtime.GOARCH != "arm64" || runtime.GOMAXPROCS(0) < 2 {
		return
	}
	forge.once.Do(forgeInit)
	if forge.helper == "" || base.Flag.PgoProfile != "" || os.Getenv("__FORGE_GO_PROFILE") != "" {
		return
	}
	go func() {
		forge.mu.Lock()
		defer forge.mu.Unlock()
		if forge.in == nil && forge.broken == "" {
			_ = forgeStart()
		}
	}()
}

// Caller holds forge.mu.
func forgeStart() error {
	// Go passes a different profile to each PGO compile. Keep it private.
	if forge.socket != "" && forgeConnect != nil && base.Flag.PgoProfile == "" {
		if conn := forgeConnect(forge.socket); conn != nil {
			forge.in, forge.out = conn, conn
			return nil
		}
	}
	childIn, in, err := os.Pipe()
	if err != nil {
		return err
	}
	out, childOut, err := os.Pipe()
	if err != nil {
		childIn.Close()
		in.Close()
		return err
	}
	cmd := exec.Command(forge.helper, "go", "--forge-internal-codegen")
	if base.Flag.PgoProfile != "" {
		cmd.Env = append(os.Environ(), "__FORGE_GO_PGO="+base.Flag.PgoProfile)
	}
	cmd.Stdin = childIn
	cmd.Stdout = childOut
	err = cmd.Start()
	childIn.Close()
	childOut.Close()
	if err != nil {
		in.Close()
		out.Close()
		return err
	}
	forge.cmd, forge.in, forge.out = cmd, in, out
	return nil
}

func forgeExchange(request []byte) ([]byte, error) {
	if forge.in == nil {
		if err := forgeStart(); err != nil {
			return nil, err
		}
	}
	return forgeIO(forge.in, forge.out, request)
}

func forgeIO(in, out *os.File, request []byte) ([]byte, error) {
	deadline := time.Now().Add(forgeTimeout)
	in.SetWriteDeadline(deadline)
	out.SetReadDeadline(deadline)
	binary.LittleEndian.PutUint32(request, uint32(len(request)-4))
	if _, err := in.Write(request); err != nil {
		return nil, err
	}
	var size [4]byte
	if _, err := io.ReadFull(out, size[:]); err != nil {
		return nil, err
	}
	n := binary.LittleEndian.Uint32(size[:])
	if n > forgeMaxAnswer {
		return nil, fmt.Errorf("an answer of %d bytes", n)
	}
	answer := make([]byte, n)
	if _, err := io.ReadFull(out, answer); err != nil {
		return nil, err
	}
	return answer, nil
}

// forgeParse reads an answer about f: a fast path, or nil with the shape the
// helper recognized ("-" for none) and the line that declines it ("reject", or
// "cold" for a function a profile says does not matter). An answer that is
// neither, or that the checks here refuse, is an error.
func forgeParse(f *Func, answer []byte) (*ForgeFast, string, string, error) {
	lines := strings.Split(strings.TrimSuffix(string(answer), "\n"), "\n")
	head := strings.Fields(lines[0])
	if len(head) >= 2 && (head[0] == "reject" || head[0] == "cold") {
		return nil, head[1], strings.Join(head, " "), nil
	}
	bad := func(why string) (*ForgeFast, string, string, error) {
		return nil, "-", "", errors.New("go check: " + why)
	}
	if len(head) != 4 || head[0] != "ok" || lines[len(lines)-1] != "end" {
		return bad("malformed answer")
	}
	align, err := strconv.Atoi(head[2])
	if err != nil || align < 1 || align > 64 || align&(align-1) != 0 {
		return bad("malformed answer")
	}
	fused, err := strconv.ParseUint(head[3], 10, 16)
	if err != nil {
		return bad("malformed answer")
	}
	fast := &ForgeFast{Kind: head[1], Align: align, Fused: int(fused)}
	fast.combine.arg = -1
	arm64 := f.Config.arch == "arm64"
	var whole *forgeWhole
	most, frame, divides := forgeMaxItems, int64(-1), false
	if fast.Kind == "general" {
		if !forgeWholeOK(f) {
			return bad("a whole function that cannot be")
		}
		if whole, lines, err = forgeParseWhole(f, lines); err != nil {
			return bad(err.Error())
		}
		fast.whole, most, frame = whole, forgeMaxWhole, whole.frame
	}
	// What f does, its code may do.
	stores := fast.Kind == "map"
	if whole != nil {
		for _, b := range f.Blocks {
			for _, v := range b.Values {
				stores = stores || v.Op == OpStore || v.Op == OpZero || v.Op == OpMove
				divides = divides || forgeDivides(v.Op)
			}
		}
	}
	// The integer arguments that may be in registers, and the registers a
	// move may write.
	args, slots := int64(len(f.Config.intParamRegs)), int64(6)
	isSlot := func(arg int64) bool { return arg >= 2 && arg < 7 } // not AX, BX, R10, R11
	if arm64 {
		slots = 8
		isSlot = func(arg int64) bool { return arg < slots }
	}
	// Each is written once, and no move reads one.
	var filled [8]bool
	num := func(s string, lo, hi int64) (int64, bool) {
		n, err := strconv.ParseInt(s, 10, 64)
		return n, err == nil && n >= lo && n <= hi
	}
	// What calls and addresses name, and a register for a pointer.
	fn, hot, named := f, forgeHot(f), map[string]*Value{}
	if whole != nil {
		for _, b := range f.Blocks {
			for _, v := range b.Values {
				named[strconv.Itoa(int(v.ID))] = v
			}
		}
	}
	general := func(s string, store bool) (int16, bool) {
		n, ok := num(s, 0, 31)
		if arm64 {
			return int16(n), ok && (n == 31 && store || n != 31 && forgeReserved>>n&1 == 0)
		}
		return int16(n), ok && n < 14 && n != 4 && n != 5
	}
	for _, line := range lines[1 : len(lines)-1] {
		f := strings.Fields(line)
		if len(f) == 0 {
			return bad("empty line")
		}
		switch {
		case whole != nil && (f[0] == "guard" || f[0] == "move" || f[0] == "const" || f[0] == "combine"):
			return bad("a whole function with guards")
		case f[0] == "combine" && len(f) == 4:
			imm, err := strconv.ParseInt(f[3], 10, 64)
			fast.combine = forgeCombine{op: f[1], start: imm, arg: -1}
			if f[2] == "arg" {
				arg, ok := num(f[3], 0, args-1)
				fast.combine.arg = int16(arg)
				if !ok {
					return bad("combination")
				}
			}
			switch f[1] {
			case "add", "xor", "or", "and", "smin", "smax", "umin", "umax":
			default:
				return bad("combination")
			}
			if err != nil || f[2] != "arg" && f[2] != "const" {
				return bad("combination")
			}
		case f[0] == "uncut" && len(f) > 1 && whole == nil:
			fast.uncut = strings.Join(f[1:], " ")
		case f[0] == "guard" && len(f) == 2 && f[1] == "sse41" && !arm64:
			fast.Guards = append(fast.Guards, ForgeGuard{Cond: "sse41"})
		case f[0] == "guard" && len(f) == 4:
			reg, ok1 := num(f[2], 0, args-1)
			var g ForgeGuard
			switch f[1] {
			case "ge", "le":
				imm, ok2 := num(f[3], 0, 4096)
				if !ok1 || !ok2 {
					return bad("guard")
				}
				g = ForgeGuard{Cond: f[1], Reg: int16(reg), Reg2: -1, Imm: imm}
			case "gr":
				reg2, ok2 := num(f[3], 0, args-1)
				if !ok1 || !ok2 {
					return bad("guard")
				}
				g = ForgeGuard{Cond: "gr", Reg: int16(reg), Reg2: int16(reg2)}
			default:
				return bad("guard")
			}
			fast.Guards = append(fast.Guards, g)
		case f[0] == "guard" && len(f) == 6 && f[1] == "dj":
			reg, ok1 := num(f[2], 0, args-1)
			reg2, ok2 := num(f[3], 0, args-1)
			length, ok3 := num(f[4], 0, args-1)
			shift, ok4 := num(f[5], 0, 3)
			if !ok1 || !ok2 || !ok3 || !ok4 || reg == reg2 {
				return bad("guard")
			}
			fast.Guards = append(fast.Guards, ForgeGuard{Cond: "dj", Reg: int16(reg), Reg2: int16(reg2), Len: int16(length), Imm: shift})
		case f[0] == "move" && len(f) == 3:
			to, ok1 := num(f[1], 0, slots-1)
			from, ok2 := num(f[2], 0, args-1)
			if !ok1 || !ok2 || isSlot(from) || filled[to] || len(fast.Items) != 0 {
				return bad("move")
			}
			filled[to] = true
			fast.Moves = append(fast.Moves, ForgeMove{To: int16(to), From: int16(from)})
		case f[0] == "const" && len(f) == 3:
			to, ok := num(f[1], 0, slots-1)
			imm, err := strconv.ParseUint(f[2], 16, 64)
			if !ok || err != nil || filled[to] || len(fast.Items) != 0 {
				return bad("constant")
			}
			filled[to] = true
			fast.Moves = append(fast.Moves, ForgeMove{To: int16(to), From: -1, Imm: int64(imm)})
		case f[0] == "w" && len(f) == 2 && arm64:
			w, err := strconv.ParseUint(f[1], 16, 32)
			writes, ok := forgeWordOK(uint32(w), whole != nil)
			if whole != nil && buildcfg.GOOS == "darwin" && forgeChecksumOK(uint32(w)) {
				ok = true // Every Mac has them.
			}
			if err != nil || !ok {
				return bad("instruction " + f[1])
			}
			if writes && !stores {
				return bad("a store in a " + fast.Kind)
			}
			fast.Items = append(fast.Items, ForgeItem{Kind: ForgeWord, Word: uint32(w)})
		case f[0] == "x" && len(f) == 2 && !arm64:
			inst, err := hex.DecodeString(f[1])
			if err != nil {
				return bad("instruction " + f[1])
			}
			writes, ok := forgeBytesOK(inst, -1, divides)
			if !ok {
				return bad("instruction " + f[1])
			}
			if writes && !stores {
				return bad("a store in a " + fast.Kind)
			}
			fast.Items = append(fast.Items, ForgeItem{Kind: ForgeBytes, Bytes: inst})
		case f[0] == "xs" && len(f) == 4 && !arm64 && whole != nil:
			// As one instruction, with its place in the frame.
			before, err := hex.DecodeString(f[1])
			offset, ok := num(f[2], 0, frame-1)
			var after []byte
			var err2 error
			if f[3] != "-" {
				after, err2 = hex.DecodeString(f[3])
			}
			if err != nil || err2 != nil || !ok {
				return bad("instruction " + line)
			}
			inst := append(binary.LittleEndian.AppendUint32(append([]byte{}, before...), uint32(offset)), after...)
			if !forgeFrameOK(inst, len(before), frame, divides) {
				return bad("instruction " + line)
			}
			fast.Items = append(fast.Items, ForgeItem{Kind: ForgeFrame, Bytes: before, Offset: int32(offset), After: after})
		case (f[0] == "ld" || f[0] == "st") && len(f) == 4 && arm64 && whole != nil && len(f[1]) > 1:
			reg, ok := num(f[2], 0, 31)
			size, ok2 := num(f[1][1:], 1, 16)
			offset, ok3 := num(f[3], 0, frame-1)
			float := f[1][0] == 'f'
			known := size == 4 || size == 8 || size == 16 && float || size <= 2 && !float
			if !ok || !ok2 || !ok3 || !known || !float && f[1][0] != 'r' || offset%size != 0 || offset+size > frame {
				return bad("an access out of the frame")
			}
			kind := uint8(ForgeStore)
			if f[0] == "ld" {
				kind = ForgeLoad
			}
			if !float && forgeReserved>>reg&1 == 1 {
				return bad("a register Go reserves in the frame")
			}
			fast.Items = append(fast.Items, ForgeItem{Kind: kind, Float: float, Size: uint8(size), Reg: int16(reg), Offset: int32(offset)})
		case f[0] == "call" && len(f) == 3 && whole != nil:
			c, why := forgeParseCall(fn, hot, named[f[1]], f[2], whole.slots)
			if why != "" {
				return bad(why)
			}
			fast.Items = append(fast.Items, ForgeItem{Kind: ForgeCalls, Call: c})
		case f[0] == "pause" && len(f) == 2 && whole != nil:
			c, why := forgePause(fn, f[1], whole.slots)
			if why != "" {
				return bad(why)
			}
			fast.Items = append(fast.Items, ForgeItem{Kind: ForgeCalls, Call: c})
		case f[0] == "sym" && len(f) == 3 && whole != nil:
			reg, ok := general(f[1], false)
			v := named[f[2]]
			if !ok || v == nil || v.Op != OpAddr || !hot[v.Block.ID] {
				return bad("another address")
			}
			sym, ok := v.Aux.(*obj.LSym)
			if !ok || sym == nil {
				return bad("another address")
			}
			fast.Items = append(fast.Items, ForgeItem{Kind: ForgeSymbol, Reg: reg, Symbol: sym, Place: v.AuxInt})
		case (f[0] == "sl" || f[0] == "ss") && len(f) == 3 && whole != nil:
			reg, ok := general(f[1], f[0] == "ss")
			slot, ok2 := num(f[2], 0, int64(whole.slots)-1)
			if !ok || !ok2 {
				return bad("another pointer slot")
			}
			kind := uint8(ForgeSlotStore)
			if f[0] == "sl" {
				kind = ForgeSlotLoad
			}
			fast.Items = append(fast.Items, ForgeItem{Kind: kind, Reg: reg, Offset: int32(slot)})
		case f[0] == "ret" && len(f) == 1:
			fast.Items = append(fast.Items, ForgeItem{Kind: ForgeRet})
		case f[0] == "j" && len(f) == 3 && !arm64:
			cond, ok := num(f[1], 0, 16)
			target, ok2 := num(f[2], 0, forgeMaxWhole)
			if !ok || !ok2 {
				return bad("branch")
			}
			fast.Items = append(fast.Items, ForgeItem{Kind: ForgeJ, Cond: uint8(cond), Target: int(target)})
		case f[0] == "b" && len(f) == 3 && arm64:
			cond, ok := num(f[1], 0, 14)
			target, ok2 := num(f[2], 0, forgeMaxWhole)
			if !ok || !ok2 {
				return bad("branch")
			}
			fast.Items = append(fast.Items, ForgeItem{Kind: ForgeB, Cond: uint8(cond), Target: int(target)})
		case (f[0] == "cbz" || f[0] == "cbnz") && len(f) == 4 && (f[1] == "x" || f[1] == "w") && arm64:
			reg, ok := num(f[2], 0, 30)
			target, ok2 := num(f[3], 0, forgeMaxWhole)
			if !ok || !ok2 || forgeReserved>>reg&1 == 1 {
				return bad("branch")
			}
			kind := uint8(ForgeCBZ)
			if f[0] == "cbnz" {
				kind = ForgeCBNZ
			}
			fast.Items = append(fast.Items, ForgeItem{Kind: kind, Reg: int16(reg), Wide: f[1] == "x", Target: int(target)})
		case (f[0] == "tbz" || f[0] == "tbnz") && len(f) == 4 && arm64:
			bit, ok := num(f[1], 0, 63)
			reg, ok2 := num(f[2], 0, 30)
			target, ok3 := num(f[3], 0, forgeMaxWhole)
			if !ok || !ok2 || !ok3 || forgeReserved>>reg&1 == 1 {
				return bad("branch")
			}
			kind := uint8(ForgeTBZ)
			if f[0] == "tbnz" {
				kind = ForgeTBNZ
			}
			fast.Items = append(fast.Items, ForgeItem{Kind: kind, Bit: uint8(bit), Reg: int16(reg), Target: int(target)})
		default:
			return bad("line " + strconv.Quote(line))
		}
		if len(fast.Items) > most {
			return bad("too many instructions")
		}
	}
	n := len(fast.Items)
	if n == 0 {
		return bad("no instructions")
	}
	rets := 0
	for _, it := range fast.Items {
		if it.Kind == ForgeRet {
			rets++
		}
		if it.Kind >= ForgeB && it.Target >= n {
			return bad("branch out of the fast path")
		}
	}
	last := fast.Items[n-1]
	if rets == 0 || !(last.Kind == ForgeRet || last.Kind == ForgeB && last.Cond == 14 || last.Kind == ForgeJ && last.Cond == 16) {
		return bad("the fast path does not end in a return")
	}
	if !arm64 && forgeUppersLeft(fast.Items) {
		return bad("a return without vzeroupper")
	}
	if whole != nil {
		if why := forgeCheckWhole(f, whole); why != "" {
			return bad(why)
		}
		if why := forgeCheckCalls(f, hot, whole, fast.Items); why != "" {
			return bad(why)
		}
		return fast, fast.Kind, "", nil
	}
	if why := forgeUnguarded(f, fast); why != "" {
		return bad(why)
	}
	return fast, fast.Kind, "", nil
}

// forgeParseWhole reads what an answer says of a whole function before its
// instructions, and returns the lines without it.
func forgeParseWhole(f *Func, lines []string) (*forgeWhole, []string, error) {
	values, blocks := map[int64]*Value{}, map[int64]*Block{}
	for _, b := range f.Blocks {
		blocks[int64(b.ID)] = b
		for _, v := range b.Values {
			values[int64(v.ID)] = v
		}
	}
	var failed error
	num := func(s string) int64 {
		n, err := strconv.ParseInt(s, 10, 32)
		if err != nil || n < 0 {
			failed = errors.New("number " + s)
		}
		return n
	}
	list := func(s string) []string {
		if s == "-" {
			return nil
		}
		return strings.Split(s, ",")
	}
	classes := func(s string) string {
		if s == "-" {
			return ""
		}
		if strings.Trim(s, "pids") != "" || len(s) > 64 {
			failed = errors.New("registers " + s)
		}
		return s
	}
	value := func(s string) *Value {
		v := values[num(s)]
		if v == nil {
			failed = errors.New("value " + s)
		}
		return v
	}
	live := func(s string) map[*Value]int {
		at := map[*Value]int{}
		for _, pair := range list(s) {
			v, slot, _ := strings.Cut(pair, ":")
			at[value(v)] = int(num(slot))
		}
		return at
	}
	w := &forgeWhole{}
	seen := map[string]bool{}
	kept := []string{lines[0]}
	for i, line := range lines[1:] {
		f := strings.Fields(line)
		if len(f) == 0 {
			return nil, nil, errors.New("empty line")
		}
		switch {
		case f[0] == "frame" && len(f) == 2:
			w.frame = num(f[1])
			if w.frame > forgeMaxFrame || w.frame%16 != 0 {
				return nil, nil, errors.New("a large frame")
			}
		case f[0] == "slots" && len(f) == 2:
			w.slots = int(num(f[1]))
			if w.slots > forgeMaxSlots {
				return nil, nil, errors.New("many pointer slots")
			}
		case f[0] == "in" && len(f) == 2:
			for _, id := range list(f[1]) {
				w.inputs = append(w.inputs, value(id))
			}
		case f[0] == "state" && len(f) == 2:
			w.state = classes(f[1])
		case f[0] == "start" && len(f) == 2:
			for _, id := range list(f[1]) {
				var v *Value
				if id != "0" {
					v = value(id)
				}
				w.start = append(w.start, v)
			}
		case f[0] == "out" && len(f) == 2:
			w.out = classes(f[1])
		case f[0] == "yields" && len(f) == 2:
			for _, id := range list(f[1]) {
				b := blocks[num(id)]
				if b == nil {
					return nil, nil, errors.New("block " + id)
				}
				w.yields = append(w.yields, b)
			}
		case f[0] == "result" && len(f) == 2:
			for _, slot := range list(f[1]) {
				w.results = append(w.results, int(num(slot)))
			}
		case f[0] == "exit" && len(f) == 4:
			from := blocks[num(f[1])]
			if from == nil {
				return nil, nil, errors.New("block " + f[1])
			}
			w.exits = append(w.exits, forgeExit{from: from, succ: int(num(f[2])), live: live(f[3])})
		case f[0] == "nil" && len(f) == 3:
			w.exits = append(w.exits, forgeExit{check: value(f[1]), live: live(f[2])})
		default:
			for _, what := range []string{"frame", "slots", "in", "state", "start", "out", "yields", "result"} {
				if !seen[what] {
					return nil, nil, errors.New("no " + what)
				}
			}
			return w, append(kept, lines[i+1:]...), failed
		}
		if seen[f[0]] && f[0] != "exit" && f[0] != "nil" {
			return nil, nil, errors.New(f[0] + " twice")
		}
		seen[f[0]] = true
		if failed != nil {
			return nil, nil, failed
		}
	}
	return nil, nil, errors.New("no instructions")
}

// forgeDivides says whether op is a division of integers.
func forgeDivides(op Op) bool {
	switch op {
	case OpDiv8, OpDiv16, OpDiv32, OpDiv64, OpDiv8u, OpDiv16u, OpDiv32u, OpDiv64u,
		OpMod8, OpMod16, OpMod32, OpMod64, OpMod8u, OpMod16u, OpMod32u, OpMod64u:
		return true
	}
	return false
}

// forgeUnguarded says what the guards of a fast path leave open, if
// anything, from f itself and not from what the helper says of it. A loop's
// guards start with both limits of its bound, the register f's loop compares
// its counter with (forgeBound). Every length f depends on (forgeLengths) is
// the bound or is guarded to be at least the bound, and the array f writes is
// guarded to be apart from every other one it reads. Only a function of one
// block that reads no slice may go without guards.
func forgeUnguarded(f *Func, fast *ForgeFast) string {
	g := fast.Guards
	if fast.Kind == "scalar" {
		lengths, why := forgeLengths(f, nil)
		if why != "" {
			return why
		}
		if len(g) != 0 || len(f.Blocks) != 1 || len(lengths) != 0 {
			return "a scalar answer for another shape"
		}
		return ""
	}
	switch fast.Kind {
	case "reduce", "dot", "minmax", "count", "map":
	default:
		return "unknown shape"
	}
	if len(g) < 2 || g[0].Cond != "ge" || g[0].Imm < 1 || g[1].Cond != "le" || g[1].Reg != g[0].Reg {
		return fast.Kind + " without guards on its bound"
	}
	counter, bound := forgeBound(f)
	if counter == nil {
		return fast.Kind + " of no counted loop"
	}
	if g[0].Reg != bound {
		return fast.Kind + " with guards on another register than its bound"
	}
	lengths, why := forgeLengths(f, &forgeLoop{counter: counter, bound: bound, least: g[0].Imm})
	if why != "" {
		return why
	}
	if len(lengths) == 0 {
		return fast.Kind + " of no slice"
	}
	for _, n := range lengths {
		guarded := n == bound
		for _, h := range g[2:] {
			guarded = guarded || h.Cond == "gr" && h.Reg == n && h.Reg2 == bound
		}
		if !guarded {
			return fast.Kind + " without a guard on a length"
		}
	}
	return forgeOverlaps(f, fast, bound)
}

// forgeBound finds f's loop: the one block that compares a counter, from 0
// by steps of 1, with an argument, and goes on while it is less. It returns
// the counter and the argument's register.
func forgeBound(f *Func) (*Value, int16) {
	var counter *Value
	var bound int16
	for _, b := range f.Blocks {
		if b.Kind != BlockIf || len(b.Preds) != 2 {
			continue
		}
		less := b.Controls[0]
		if less.Op != OpLess64 {
			continue
		}
		iv, limit := forgeCopied(less.Args[0]), forgeCopied(less.Args[1])
		if iv.Op != OpPhi || iv.Block != b || limit.Op != OpArgIntReg {
			continue
		}
		for i, start := range iv.Args {
			next := forgeCopied(iv.Args[1-i])
			if start = forgeCopied(start); start.Op != OpConst64 || start.AuxInt != 0 || next.Op != OpAdd64 {
				continue
			}
			x, one := forgeCopied(next.Args[0]), forgeCopied(next.Args[1])
			if x != iv {
				x, one = one, x
			}
			if x != iv || one.Op != OpConst64 || one.AuxInt != 1 {
				continue
			}
			if counter != nil {
				return nil, 0 // Two loops.
			}
			counter, bound = iv, int16(limit.AuxInt)
			break
		}
	}
	return counter, bound
}

func forgeCopied(v *Value) *Value {
	for v.Op == OpCopy {
		v = v.Args[0]
	}
	return v
}

// forgeLoop is what forgeLengths knows of f's loop: its counter, the
// register of its bound and the least bound the guards let through.
type forgeLoop struct {
	counter *Value
	bound   int16
	least   int64
}

// forgePointer is the argument register of the slice pointer an address is
// computed from, and -1 for any other address.
func forgePointer(ptr *Value) int64 {
	for ptr.Op == OpAddPtr || ptr.Op == OpPtrIndex || ptr.Op == OpOffPtr || ptr.Op == OpCopy {
		ptr = ptr.Args[0]
	}
	if ptr.Op != OpArgIntReg {
		return -1
	}
	return ptr.AuxInt
}

// forgeLengths finds the argument registers of the lengths f depends on: of
// every slice it loads from or stores to, and the limit of every bounds
// check, whose index must be the loop's counter, its bound, or a constant
// below every bound the guards let through and every number of turns that
// forgeChunks makes a part of the loop of.
func forgeLengths(f *Func, loop *forgeLoop) ([]int16, string) {
	length := map[int64]int16{} // by the register of the slice's pointer
	for _, p := range f.OwnAux.ABIInfo().InParams() {
		if p.Type.IsSlice() && len(p.Registers) == 3 {
			length[int64(p.Registers[0])] = int16(p.Registers[1])
		}
	}
	var regs []int16
	for _, b := range f.Blocks {
		for _, v := range b.Values {
			switch v.Op {
			case OpLoad, OpStore:
				n, ok := length[forgePointer(v.Args[0])]
				if !ok {
					return nil, "an access to no slice argument"
				}
				regs = append(regs, n)
			case OpIsInBounds, OpIsSliceInBounds:
				index, limit := forgeCopied(v.Args[0]), forgeCopied(v.Args[1])
				known := loop != nil && (index == loop.counter ||
					index.Op == OpConst64 && index.AuxInt >= 0 && index.AuxInt < min(loop.least, forgeLeast) ||
					v.Op == OpIsSliceInBounds && index.Op == OpArgIntReg && int16(index.AuxInt) == loop.bound)
				if !known {
					return nil, "a bounds check of another index"
				}
				if limit.Op != OpArgIntReg {
					return nil, "a bounds check against no argument"
				}
				regs = append(regs, int16(limit.AuxInt))
			}
		}
	}
	return regs, ""
}

// forgeOverlaps checks that a fast path that writes is for a function that
// does, and that a guard keeps the array f writes apart from each array it
// reads through another argument.
func forgeOverlaps(f *Func, fast *ForgeFast, bound int16) string {
	written, read := map[int64]int64{}, map[int64]int64{} // the widest access, by pointer register
	for _, b := range f.Blocks {
		for _, v := range b.Values {
			switch v.Op {
			case OpStore:
				ptr, t := forgePointer(v.Args[0]), forgeStored(v)
				if t == nil {
					return "a store of no number"
				}
				written[ptr] = max(written[ptr], t.Size())
			case OpLoad:
				ptr := forgePointer(v.Args[0])
				read[ptr] = max(read[ptr], v.Type.Size())
			}
		}
	}
	if fast.Kind != "map" {
		if len(written) != 0 {
			return "a " + fast.Kind + " answer for a function that writes"
		}
		return ""
	}
	if len(written) != 1 {
		return "a map of no single slice"
	}
	for w, size := range written {
		for r, n := range read {
			apart := w == r
			for _, g := range fast.Guards {
				pair := int64(g.Reg) == w && int64(g.Reg2) == r || int64(g.Reg) == r && int64(g.Reg2) == w
				apart = apart || g.Cond == "dj" && pair && g.Len == bound && max(size, n) <= 1<<g.Imm
			}
			if !apart {
				return "a map without a guard on an overlap"
			}
		}
	}
	return ""
}

// An upper bound on the work counted by general::Build.pays. It can only
// exclude a straight-line or branching function with no cycle. Count all
// branches, even cold ones. If a cycle might exist or a scalar kernel
// might match, leave the decision to the helper.
func forgeTooSmall(f *Func) bool {
	scalar := len(f.Blocks) == 1
	ordered := true
	n := 0
	for _, b := range f.Blocks {
		for _, e := range b.Succs {
			if e.Block().ID <= b.ID {
				ordered = false
			}
		}
		for _, v := range b.Values {
			switch v.Op {
			case OpGetCallerSP:
				// forgeInFrame may still introduce work at this query.
				return false
			case OpInitMem, OpMakeResult, OpArgIntReg, OpCopy, OpInlMark:
				continue
			case OpPhi, OpSP, OpSB, OpArgFloatReg, OpArg, OpAddr, OpLocalAddr, OpOffPtr, OpVarDef, OpVarLive, OpSelect0, OpSelect1, OpSelectN, OpWBend, OpKeepAlive:
				scalar = false
				continue
			}
			if v.Type == types.TypeMem || v.Op.IsCall() || v.Op == OpWB {
				scalar = false
				continue
			}
			if !forgeConstant(v.Op) {
				n++
				if n >= forgeMinWork {
					return false
				}
			}
		}
	}
	if scalar && n != 0 {
		return false
	}
	return ordered || forgeAcyclic(f)
}

// Block IDs are assigned when a block is created, not in topological order.
// Check small out-of-order graphs with a bounded work list. Any remaining
// cycle, including irreducible control flow, requires a full request.
func forgeAcyclic(f *Func) bool {
	const limit = 128
	if f.NumBlocks() > limit {
		return false
	}
	var degree [limit]int
	var ready [limit]*Block
	n := 0
	for _, b := range f.Blocks {
		degree[b.ID] = len(b.Preds)
		if len(b.Preds) == 0 {
			ready[n] = b
			n++
		}
	}
	for i := 0; i < n; i++ {
		for _, e := range ready[i].Succs {
			b := e.Block()
			degree[b.ID]--
			if degree[b.ID] == 0 {
				ready[n] = b
				n++
			}
		}
	}
	return n == len(f.Blocks)
}
