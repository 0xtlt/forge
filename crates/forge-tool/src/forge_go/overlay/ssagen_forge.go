// Forge's addition to cmd/compile/internal/ssagen, added by the compiler
// overlay that `forge go --forge-mode=forge` builds from the local GOROOT.
// It is not part of the Go distribution.

package ssagen

import (
	"encoding/binary"

	"cmd/compile/internal/base"
	"cmd/compile/internal/ir"
	"cmd/compile/internal/objw"
	"cmd/compile/internal/ssa"
	"cmd/internal/obj"
	"cmd/internal/obj/arm64"
	"cmd/internal/obj/x86"
	"cmd/internal/sys"
)

// forgeBranches are the conditional branches by condition code, the one that
// always branches last.
var forgeBranches = [...]obj.As{
	arm64.ABEQ, arm64.ABNE, arm64.ABHS, arm64.ABLO, arm64.ABMI, arm64.ABPL, arm64.ABVS,
	arm64.ABVC, arm64.ABHI, arm64.ABLS, arm64.ABGE, arm64.ABLT, arm64.ABGT, arm64.ABLE, obj.AJMP,
}

var forgeJumps = [...]obj.As{
	x86.AJOS, x86.AJOC, x86.AJCS, x86.AJCC, x86.AJEQ, x86.AJNE, x86.AJLS, x86.AJHI,
	x86.AJMI, x86.AJPL, x86.AJPS, x86.AJPC, x86.AJLT, x86.AJGE, x86.AJLE, x86.AJGT, obj.AJMP,
}

// The registers of Go's integer arguments on amd64, and those of the C
// calling convention Forge's code takes its arguments in.
var (
	forgeArgs  = [...]int16{x86.REG_AX, x86.REG_BX, x86.REG_CX, x86.REG_DI, x86.REG_SI, x86.REG_R8, x86.REG_R9, x86.REG_R10, x86.REG_R11}
	forgeSlots = [...]int16{x86.REG_DI, x86.REG_SI, x86.REG_DX, x86.REG_CX, x86.REG_R8, x86.REG_R9}
)

// forgeTail is what the start of a function leaves for its end.
type forgeTail struct {
	entry   *obj.Prog // the branch to the fast path
	goStart *obj.Prog // Go's code
}

// forgeValid checks a fast path again before any of it is emitted.
func forgeValid(fast *ssa.ForgeFast) bool {
	if fast == nil || len(fast.Items) == 0 || len(fast.Items) > 8192 {
		return false
	}
	amd64 := Arch.LinkArch.Family == sys.AMD64
	for _, it := range fast.Items {
		if it.Kind > ssa.ForgeJ || it.Kind >= ssa.ForgeB && (it.Target < 0 || it.Target >= len(fast.Items)) {
			return false
		}
		switch it.Kind {
		case ssa.ForgeRet:
		case ssa.ForgeCalls:
			if fast.Op == nil || it.Call == nil || it.Call.Fn == nil && it.Call.Code == 0 || it.Call.Safepoint != (it.Call.Map >= 0) {
				return false
			}
		case ssa.ForgeSymbol:
			if fast.Op == nil || it.Symbol == nil {
				return false
			}
		case ssa.ForgeSlotLoad, ssa.ForgeSlotStore:
			if int(it.Offset) >= len(fast.Slots) {
				return false
			}
		default:
			if amd64 != (it.Kind == ssa.ForgeBytes || it.Kind == ssa.ForgeFrame || it.Kind == ssa.ForgeJ) {
				return false
			}
		}
		if it.Kind >= ssa.ForgeLoad && it.Kind <= ssa.ForgeFrame && (fast.Frame == nil || it.Offset < 0 || int64(it.Offset) >= fast.FrameSize) {
			return false
		}
	}
	args, slots := 16, 8
	if amd64 {
		args, slots = len(forgeArgs), len(forgeSlots)
	}
	for i, g := range fast.Guards {
		switch g.Cond {
		case "ge", "le":
		case "gr", "dj", "sse41":
			if i == 0 {
				return false
			}
		default:
			return false
		}
		if g.Cond != "sse41" && (int(g.Reg) >= args || int(g.Reg2) >= args || int(g.Len) >= args) {
			return false
		}
	}
	for _, m := range fast.Moves {
		if int(m.To) >= slots || int(m.From) >= args {
			return false
		}
	}
	return true
}

// forgeReg is the register of Go's integer argument n.
func forgeReg(n int16) int16 {
	if Arch.LinkArch.Family == sys.AMD64 {
		return forgeArgs[n]
	}
	return arm64.REG_R0 + n
}

// forgeOp emits `as from, to`, of registers.
func forgeOp(pp *objw.Progs, as obj.As, from, to int16) *obj.Prog {
	p := pp.Prog(as)
	p.From.Type = obj.TYPE_REG
	p.From.Reg = from
	p.To.Type = obj.TYPE_REG
	p.To.Reg = to
	return p
}

// forgeOpConst emits `as $c, to`.
func forgeOpConst(pp *objw.Progs, as obj.As, c int64, to int16) {
	p := pp.Prog(as)
	p.From.SetConst(c)
	p.To.Type = obj.TYPE_REG
	p.To.Reg = to
}

// forgeCompare emits the comparison of a "ge", "le" or "gr" guard.
func forgeCompare(pp *objw.Progs, g ssa.ForgeGuard) {
	if Arch.LinkArch.Family == sys.AMD64 {
		p := pp.Prog(x86.ACMPQ)
		p.From.Type = obj.TYPE_REG
		p.From.Reg = forgeReg(g.Reg)
		if g.Cond == "gr" {
			p.To.Type = obj.TYPE_REG
			p.To.Reg = forgeReg(g.Reg2)
		} else {
			p.To.Type = obj.TYPE_CONST
			p.To.Offset = g.Imm
		}
		return
	}
	p := pp.Prog(arm64.ACMP)
	if g.Cond == "gr" {
		p.From.Type = obj.TYPE_REG
		p.From.Reg = forgeReg(g.Reg2)
	} else {
		p.From.Type = obj.TYPE_CONST
		p.From.Offset = g.Imm
	}
	p.Reg = forgeReg(g.Reg)
}

// forgeSigned are the branches taken when the compared value is at least, at
// most, less and greater.
func forgeSigned() (ge, le, lt, gt obj.As) {
	if Arch.LinkArch.Family == sys.AMD64 {
		return x86.AJGE, x86.AJLE, x86.AJLT, x86.AJGT
	}
	return arm64.ABGE, arm64.ABLE, arm64.ABLT, arm64.ABGT
}

// forgeGuard emits a guard that goes to goStart when it fails. At the entry
// of the function only its arguments are live, which leaves two registers
// that take no argument for "dj".
func forgeGuard(pp *objw.Progs, g ssa.ForgeGuard, goStart *obj.Prog) {
	fail := func(as obj.As) {
		b := pp.Prog(as)
		b.To.Type = obj.TYPE_BRANCH
		b.To.SetTarget(goStart)
	}
	amd64 := Arch.LinkArch.Family == sys.AMD64
	_, _, lt, gt := forgeSigned()
	switch g.Cond {
	case "ge", "gr":
		forgeCompare(pp, g)
		fail(lt)
	case "le":
		forgeCompare(pp, g)
		fail(gt)
	case "sse41":
		p := pp.Prog(x86.ACMPB)
		p.From.Type = obj.TYPE_MEM
		p.From.Name = obj.NAME_EXTERN
		p.From.Sym = ir.Syms.X86HasSSE41
		p.To.Type = obj.TYPE_CONST
		p.To.Offset = 0
		fail(x86.AJEQ)
	case "dj":
		// Two arrays of n bytes whose addresses differ by d share a byte
		// when -n < d < n, that is when d+n-1 < 2n-1, unsigned. The same
		// array twice (d is 0) is fine.
		var same *obj.Prog
		if amd64 {
			d, n := int16(x86.REG_R12), int16(x86.REG_R13)
			forgeOp(pp, x86.AMOVQ, forgeReg(g.Reg), d)
			forgeOp(pp, x86.AMOVQ, forgeReg(g.Len), n)
			forgeOpConst(pp, x86.ASHLQ, g.Imm, n)
			forgeOp(pp, x86.ASUBQ, forgeReg(g.Reg2), d)
			same = pp.Prog(x86.AJEQ)
			forgeOp(pp, x86.AADDQ, n, d)
			forgeOp(pp, x86.AADDQ, n, n)
			forgeOpConst(pp, x86.ASUBQ, 1, d)
			forgeOpConst(pp, x86.ASUBQ, 1, n)
			forgeOp(pp, x86.ACMPQ, d, n)
			fail(x86.AJCS)
		} else {
			d, n := int16(arm64.REG_R16), int16(arm64.REG_R17)
			sub := pp.Prog(arm64.ASUB)
			sub.From.Type = obj.TYPE_REG
			sub.From.Reg = forgeReg(g.Reg2)
			sub.Reg = forgeReg(g.Reg)
			sub.To.Type = obj.TYPE_REG
			sub.To.Reg = d
			same = pp.Prog(arm64.ACBZ)
			same.From.Type = obj.TYPE_REG
			same.From.Reg = d
			shift := pp.Prog(arm64.ALSL)
			shift.From.SetConst(g.Imm)
			shift.Reg = forgeReg(g.Len)
			shift.To.Type = obj.TYPE_REG
			shift.To.Reg = n
			forgeOp(pp, arm64.AADD, n, d)
			forgeOp(pp, arm64.AADD, n, n)
			forgeOpConst(pp, arm64.ASUB, 1, d)
			forgeOpConst(pp, arm64.ASUB, 1, n)
			p := pp.Prog(arm64.ACMP)
			p.From.Type = obj.TYPE_REG
			p.From.Reg = n
			p.Reg = d
			fail(arm64.ABLO)
		}
		same.To.Type = obj.TYPE_BRANCH
		same.To.SetTarget(pp.Next)
	}
}

// forgeEmit runs at the start of f's code, before any of Go's blocks. A
// fast path without guards replaces Go's code, which follows unreachable.
// Otherwise the first guard branches to the rest, emitted after Go's blocks
// (forgeEmitTail): when it fails (a short slice), Go's code runs at the
// cost of one branch not taken.
func forgeEmit(s *State, f *ssa.Func) {
	fast := f.ForgeFast
	if fast != nil && (fast.Op != nil || fast.Direct) {
		return // At its operation (forgeValue) or in place of its block (forgeLeaf).
	}
	if !forgeValid(fast) {
		f.ForgeFast = nil
		return
	}
	pp := s.pp
	if len(fast.Guards) == 0 {
		f.ForgeFast = nil
		forgeEmitItems(s, fast)
		return
	}
	g := fast.Guards[0]
	forgeCompare(pp, g)
	ge, le, _, _ := forgeSigned()
	holds := ge
	if g.Cond == "le" {
		holds = le
	}
	entry := pp.Prog(holds)
	entry.To.Type = obj.TYPE_BRANCH
	fast.Pending = &forgeTail{entry: entry, goStart: pp.Next}
}

// forgeLeaf replaces the only block of a verified integer leaf. Its incoming
// registers are live up to the first instruction. No variable location from
// the discarded arithmetic is valid inside the Forge body.
func forgeLeaf(s *State, f *ssa.Func, after []*obj.Prog) bool {
	fast := f.ForgeFast
	if fast == nil || !fast.Direct {
		return false
	}
	if len(f.Blocks) != 1 || len(fast.Guards) != 0 || fast.Op != nil || !forgeValid(fast) {
		base.Fatalf("invalid Forge leaf after lowering")
	}
	entry := s.pp.Next
	s.bstart[f.Entry.ID] = entry
	if after != nil {
		for _, v := range f.Entry.Values {
			after[v.ID] = entry
		}
	}
	f.ForgeFast = nil
	s.SetPos(f.Entry.Pos)
	forgeEmitItems(s, fast)
	return true
}

// forgeEmitTail runs after Go's blocks: the other guards, which go back to
// Go's code when one fails, then the fast path, which returns.
func forgeEmitTail(s *State, f *ssa.Func) {
	fast := f.ForgeFast
	if fast != nil && fast.Op != nil {
		if fast.Pending == nil {
			base.Fatalf("forge: %s without its code", f.Name)
		}
		return
	}
	f.ForgeFast = nil
	if fast == nil {
		return
	}
	tail, ok := fast.Pending.(*forgeTail)
	if !ok {
		return
	}
	pp := s.pp
	saved := pp.NextUnsafe
	// The tail is an unsafe point: no asynchronous preemption, its work is
	// bounded by the guards. The first Prog marks it (PCDATA $0, $-2).
	pp.NextUnsafe = true
	tail.entry.To.SetTarget(pp.Next)
	for _, g := range fast.Guards[1:] {
		forgeGuard(pp, g, tail.goStart)
	}
	forgeEmitItems(s, fast)
	pp.NextUnsafe = saved
}

// forgeValue emits the code of a whole function, when v is the operation that
// stands for it.
func forgeValue(s *State, f *ssa.Func, v *ssa.Value) bool {
	fast := f.ForgeFast
	if fast == nil || fast.Op != v {
		return false
	}
	if !forgeValid(fast) || fast.Pending != nil || len(fast.Guards) != 0 || len(fast.Moves) != 0 {
		base.Fatalf("forge: %s has no valid code", f.Name)
	}
	fast.Pending = forgeEmitItems(s, fast)
	return true
}

// forgePlaces puts in the instructions of a whole function that use its frame
// where that is, once the size of the stack frame is known. On arm64 Go's
// assembler does.
func forgePlaces(s *State, f *ssa.Func) {
	fast := f.ForgeFast
	if fast == nil || fast.Op == nil {
		return
	}
	f.ForgeFast = nil
	places, _ := fast.Pending.([]forgePlace)
	if len(places) == 0 {
		return
	}
	// The address of a variable is this far from SP, whatever the assembler
	// saves above the frame (see obj6.go, NAME_AUTO).
	size := s.pp.Text.To.Offset
	at := fast.Frame.FrameOffset() + size
	if at < 0 || at+fast.FrameSize > size {
		base.Fatalf("forge: the frame of %s is at %d of %d", f.Name, at, size)
	}
	for _, p := range places {
		p.prog.From.SetConst(at + p.offset)
	}
}

// forgePlace is the displacement of an amd64 instruction: offset in the frame.
type forgePlace struct {
	prog   *obj.Prog
	offset int64
}

// forgeAccess emits an arm64 load or store of the frame.
func forgeAccess(pp *objw.Progs, fast *ssa.ForgeFast, it ssa.ForgeItem) *obj.Prog {
	as, reg := arm64.AMOVD, arm64.REG_R0+it.Reg // R31 is the zero register.
	switch {
	case it.Float:
		as, reg = map[uint8]obj.As{4: arm64.AFMOVS, 8: arm64.AFMOVD, 16: arm64.AFMOVQ}[it.Size], arm64.REG_F0+it.Reg
	case it.Kind == ssa.ForgeLoad && it.Size < 8:
		as = map[uint8]obj.As{1: arm64.AMOVBU, 2: arm64.AMOVHU, 4: arm64.AMOVWU}[it.Size]
	case it.Size < 8:
		as = map[uint8]obj.As{1: arm64.AMOVB, 2: arm64.AMOVH, 4: arm64.AMOVW}[it.Size]
	}
	p := pp.Prog(as)
	mem, other := &p.To, &p.From
	if it.Kind == ssa.ForgeLoad {
		mem, other = other, mem
	}
	mem.Type = obj.TYPE_MEM
	mem.Name = obj.NAME_AUTO
	mem.Sym = fast.Frame.Linksym()
	mem.Reg = int16(Arch.REGSP)
	mem.Offset = fast.Frame.FrameOffset() + int64(it.Offset)
	other.Type = obj.TYPE_REG
	other.Reg = reg
	return p
}

// forgeGeneral is general register reg, as the instruction set numbers them.
func forgeGeneral(reg int16) int16 {
	if Arch.LinkArch.Family == sys.AMD64 {
		return x86.REG_AX + reg
	}
	if reg == 31 {
		return arm64.REGZERO
	}
	return arm64.REG_R0 + reg
}

// forgeMove is the instruction that moves 8 bytes.
func forgeMove() obj.As {
	if Arch.LinkArch.Family == sys.AMD64 {
		return x86.AMOVQ
	}
	return arm64.AMOVD
}

// forgeSlot emits a load or a store of a pointer slot.
func forgeSlot(pp *objw.Progs, fast *ssa.ForgeFast, it ssa.ForgeItem) *obj.Prog {
	p := pp.Prog(forgeMove())
	mem, other := &p.To, &p.From
	if it.Kind == ssa.ForgeSlotLoad {
		mem, other = other, mem
	}
	n := fast.Slots[it.Offset]
	mem.Type = obj.TYPE_MEM
	mem.Name = obj.NAME_AUTO
	mem.Sym = n.Linksym()
	mem.Reg = int16(Arch.REGSP)
	mem.Offset = n.FrameOffset()
	other.Type = obj.TYPE_REG
	other.Reg = forgeGeneral(it.Reg)
	return p
}

// forgeSymbol emits the address of a variable or a function.
func forgeSymbol(pp *objw.Progs, it ssa.ForgeItem) *obj.Prog {
	as := obj.As(arm64.AMOVD)
	if Arch.LinkArch.Family == sys.AMD64 {
		as = x86.ALEAQ
	}
	p := pp.Prog(as)
	p.From.Type = obj.TYPE_ADDR
	if Arch.LinkArch.Family == sys.AMD64 {
		p.From.Type = obj.TYPE_MEM
	}
	p.From.Name = obj.NAME_EXTERN
	p.From.Sym = it.Symbol
	p.From.Offset = it.Place
	p.To.Type = obj.TYPE_REG
	p.To.Reg = forgeGeneral(it.Reg)
	return p
}

// forgeCall emits a call, as State.Call does, with the stack map of this call.
func forgeCall(s *State, c *ssa.ForgeCall) *obj.Prog {
	pp := s.pp
	amd64 := Arch.LinkArch.Family == sys.AMD64
	saved := pp.Pos
	pp.Pos = c.Pos.WithNotStmt()
	s.UseArgs(c.Width)
	var first *obj.Prog
	if c.Closure {
		// Where a function finds its value.
		to := int16(arm64.REGCTXT)
		if amd64 {
			to = x86.REGCTXT
		}
		first = forgeOp(pp, forgeMove(), c.Value, to)
	}
	var skip *obj.Prog
	if c.Pause {
		first, skip = forgeAsks(pp)
	}
	if c.Safepoint {
		pp.NextLive = objw.StackMapIndex(c.Map)
	}
	p := pp.Prog(obj.ACALL)
	switch {
	case c.Fn != nil:
		p.To.Type = obj.TYPE_MEM
		p.To.Name = obj.NAME_EXTERN
		p.To.Sym = c.Fn
	case amd64:
		p.To.Type = obj.TYPE_REG
		p.To.Reg = c.Code
	default:
		p.To.Type = obj.TYPE_MEM
		p.To.Reg = c.Code
	}
	if first == nil {
		first = p
	}
	if c.Room > 0 {
		// The room in the buffer, where Forge's code has a result.
		if amd64 {
			forgeOp(pp, x86.AMOVQ, x86.REG_R11, x86.REG_AX)
		} else {
			forgeOp(pp, arm64.AMOVD, arm64.REG_R25, arm64.REG_R0)
		}
	}
	if skip != nil {
		skip.To.SetTarget(pp.Prog(obj.ANOP))
	}
	pp.Pos = saved
	return first
}

// forgeAsks emits the test of whether something wants the goroutine to stop: it
// raises the limit of the stack then, as for what calls that start by looking at
// it. It returns where that starts, and the branch when nothing does.
func forgeAsks(pp *objw.Progs) (first, skip *obj.Prog) {
	limit := 2 * int64(Arch.LinkArch.PtrSize) // g.stackguard0
	if Arch.LinkArch.Family == sys.AMD64 {
		first = pp.Prog(x86.ACMPQ)
		first.From.Type, first.From.Reg = obj.TYPE_REG, x86.REG_SP
		first.To.Type, first.To.Reg, first.To.Offset = obj.TYPE_MEM, x86.REGG, limit
		skip = pp.Prog(x86.AJHI)
	} else {
		first = pp.Prog(arm64.AMOVD)
		first.From.Type, first.From.Reg, first.From.Offset = obj.TYPE_MEM, arm64.REGG, limit
		first.To.Type, first.To.Reg = obj.TYPE_REG, arm64.REG_R16
		p := pp.Prog(arm64.ACMP)
		p.From.Type, p.From.Reg = obj.TYPE_REG, arm64.REG_R16
		p.Reg = arm64.REGSP
		skip = pp.Prog(arm64.ABHI)
	}
	skip.To.Type = obj.TYPE_BRANCH
	return first, skip
}

// forgeEmitBytes emits the bytes of one amd64 instruction.
func forgeEmitBytes(pp *objw.Progs, b []byte) *obj.Prog {
	var first *obj.Prog
	for len(b) > 0 {
		as, n, v := x86.ABYTE, 1, uint64(b[0])
		switch {
		case len(b) >= 8:
			as, n, v = x86.AQUAD, 8, binary.LittleEndian.Uint64(b)
		case len(b) >= 4:
			as, n, v = x86.ALONG, 4, uint64(binary.LittleEndian.Uint32(b))
		case len(b) >= 2:
			as, n, v = x86.AWORD, 2, uint64(binary.LittleEndian.Uint16(b))
		}
		p := pp.Prog(as)
		p.From.SetConst(int64(v))
		if first == nil {
			first = p
		}
		b = b[n:]
	}
	return first
}

// forgeEmitItems emits the instructions of a fast path, or of a whole
// function, as an unsafe point. It returns the places in the frame to fill.
func forgeEmitItems(s *State, fast *ssa.ForgeFast) []forgePlace {
	pp := s.pp
	saved := pp.NextUnsafe
	pp.NextUnsafe = true
	for _, m := range fast.Moves {
		as, to := obj.As(arm64.AMOVD), arm64.REG_R0+m.To
		if Arch.LinkArch.Family == sys.AMD64 {
			as, to = x86.AMOVQ, forgeSlots[m.To]
		}
		if m.From < 0 {
			forgeOpConst(pp, as, m.Imm, to)
		} else {
			forgeOp(pp, as, forgeReg(m.From), to)
		}
	}
	if fast.Align > 4 {
		p := pp.Prog(obj.APCALIGN)
		p.From.SetConst(int64(min(fast.Align, 16)))
	}
	progs := make([]*obj.Prog, len(fast.Items))
	places := []forgePlace{}
	var ends []*obj.Prog // the branches to what follows the code
	for i, it := range fast.Items {
		var p *obj.Prog
		switch it.Kind {
		case ssa.ForgeWord:
			p = pp.Prog(arm64.AWORD)
			p.To.Type = obj.TYPE_CONST
			p.To.Offset = int64(it.Word)
		case ssa.ForgeBytes:
			p = forgeEmitBytes(pp, it.Bytes)
		case ssa.ForgeFrame:
			p = forgeEmitBytes(pp, it.Bytes)
			at := pp.Prog(x86.ALONG)
			at.From.SetConst(0)
			places = append(places, forgePlace{at, int64(it.Offset)})
			forgeEmitBytes(pp, it.After)
		case ssa.ForgeLoad, ssa.ForgeStore:
			p = forgeAccess(pp, fast, it)
		case ssa.ForgeSlotLoad, ssa.ForgeSlotStore:
			p = forgeSlot(pp, fast, it)
		case ssa.ForgeSymbol:
			p = forgeSymbol(pp, it)
		case ssa.ForgeCalls:
			p = forgeCall(s, it.Call)
		case ssa.ForgeRet:
			if fast.Op != nil && i == len(fast.Items)-1 {
				p = pp.Prog(obj.ANOP) // What follows the code is next.
				break
			}
			if fast.Op != nil {
				p = pp.Prog(obj.AJMP)
				p.To.Type = obj.TYPE_BRANCH
				ends = append(ends, p)
				break
			}
			p = pp.Prog(obj.ARET)
		case ssa.ForgeJ:
			p = pp.Prog(forgeJumps[it.Cond])
		case ssa.ForgeB:
			p = pp.Prog(forgeBranches[it.Cond])
		case ssa.ForgeCBZ, ssa.ForgeCBNZ:
			as := arm64.ACBZ
			switch {
			case it.Kind == ssa.ForgeCBZ && !it.Wide:
				as = arm64.ACBZW
			case it.Kind == ssa.ForgeCBNZ && it.Wide:
				as = arm64.ACBNZ
			case it.Kind == ssa.ForgeCBNZ:
				as = arm64.ACBNZW
			}
			p = pp.Prog(as)
			p.From.Type = obj.TYPE_REG
			p.From.Reg = arm64.REG_R0 + it.Reg
		case ssa.ForgeTBZ, ssa.ForgeTBNZ:
			as := arm64.ATBZ
			if it.Kind == ssa.ForgeTBNZ {
				as = arm64.ATBNZ
			}
			p = pp.Prog(as)
			p.From.SetConst(int64(it.Bit))
			p.Reg = arm64.REG_R0 + it.Reg
		}
		progs[i] = p
	}
	for i, it := range fast.Items {
		if it.Kind >= ssa.ForgeB {
			progs[i].To.Type = obj.TYPE_BRANCH
			progs[i].To.SetTarget(progs[it.Target])
		}
	}
	for _, p := range ends {
		p.To.SetTarget(pp.Next)
	}
	// What follows marks the end of the unsafe region (PCDATA $0, $-1).
	pp.NextUnsafe = saved
	return places
}
