// Forge's check of machine code, added to cmd/compile/internal/ssa by the
// compiler overlay that `forge go --forge-mode=forge` builds from the local
// GOROOT. It is not part of the Go distribution.
//
// The helper checks the code it answers with (a64.rs, x64.rs). Nothing here
// believes it: each instruction is read again, by code that shares nothing
// with the helper's, before the compiler takes it. What passes computes, loads,
// and stores where the function may. It does not branch (branches come as items
// the assembler resolves), call or enter the system, and it writes no register
// Go reserves: not the stack pointer, the goroutine, the frame pointer or the
// link register. It uses the stack only at constant places inside the frame
// the compiler made for it.

package ssa

// forgeReserved are the arm64 registers Go reserves: platform, closure
// context, assembler temporary, g, frame pointer and link register.
const forgeReserved = 1<<18 | 1<<26 | 1<<27 | 1<<28 | 1<<29 | 1<<30

// forgeWordOK checks, independently of the helper, an arm64 instruction: one
// of an explicit list of classes that compute on registers, load, or store
// from a register (it says whether it does). It may name no reserved register
// and not use SP at all: accesses to the frame come as items of their own.
// Only the code of a whole function computes with scalar floats.
func forgeWordOK(w uint32, whole bool) (stores, ok bool) {
	stores, ok = forgeClassOK(w, whole)
	return stores, ok && forgeReadsOK(w)
}

// forgeReadsOK is whether an instruction of the classes of forgeClassOK reads
// no reserved register: the goroutine and the frames of other functions are no
// business of the code's.
func forgeReadsOK(w uint32) bool {
	free := func(lo int) bool { return forgeReserved>>(w>>lo&31)&1 == 0 }
	is := func(mask, value uint32) bool { return w&mask == value }
	d, n, m, a := free(0), free(5), free(16), free(10)
	switch general := w>>26&1 == 0; w >> 25 & 15 {
	case 8, 9: // an immediate
		return w>>23&7 == 5 || n && (w>>23&7 != 7 || m)
	case 4, 6, 12, 14: // loads and stores: what is stored, the base, the offset
		switch {
		case is(0x3a000000, 0x28000000):
			return n && (!general || d && a)
		case is(0xbe000000, 0x0c000000):
			return n && (w>>23&1 == 0 || m)
		}
		return n && (!general || d) && (!is(0x3b200c00, 0x38200800) || m)
	case 5, 13: // registers
		switch {
		case is(0x3fe00c00, 0x3a400800), is(0x7fe00000, 0x5ac00000): // CCMP with a constant, one source
			return n
		case is(0x1f000000, 0x1b000000):
			return n && m && a
		}
		return n && m
	case 7, 15: // from a general register: SCVTF, UCVTF, FMOV, DUP, INS
		op := w >> 16 & 7
		from := is(0x7f20fc00, 0x1e200000) && (op == 2 || op == 3 || op == 7)
		return n || !from && !is(0xbfe0fc00, 0x0e000c00) && !is(0xffe0fc00, 0x4e001c00)
	}
	return true
}

// forgeClassOK is forgeWordOK but for the reserved registers an instruction
// reads.
func forgeClassOK(w uint32, whole bool) (stores, ok bool) {
	at := func(hi, lo int) uint32 { return w >> lo & (1<<(hi-lo+1) - 1) }
	bit := func(n int) bool { return w>>n&1 == 1 }
	is := func(mask, value uint32) bool { return w&mask == value }
	// Register 31 is the zero register in one, and SP in the other.
	zr := func(r uint32) bool { return r == 31 || forgeReserved>>r&1 == 0 }
	sp := func(r uint32) bool { return r != 31 && forgeReserved>>r&1 == 0 }
	rd, rn, sf := at(4, 0), at(9, 5), bit(31)
	switch at(28, 25) {
	case 8, 9: // data processing, with an immediate
		switch at(25, 23) {
		case 2: // ADD, ADDS, SUB, SUBS
			return false, rn != 31 && (bit(29) && zr(rd) || sp(rd))
		case 4: // AND, ORR, EOR, ANDS
			return false, (sf || !bit(22)) && (at(30, 29) == 3 && zr(rd) || sp(rd))
		case 5: // MOVN, MOVZ, MOVK
			return false, at(30, 29) != 1 && (sf || !bit(22)) && zr(rd)
		case 6: // SBFM, BFM, UBFM
			return false, at(30, 29) != 3 && bit(22) == sf && zr(rd)
		case 7: // EXTR
			return false, at(30, 29) == 0 && !bit(21) && bit(22) == sf && (sf || !bit(15)) && zr(rd)
		}
		return false, false
	case 10, 11: // branches, exceptions, system: NOP
		return false, w == 0xd503201f
	case 4, 6, 12, 14:
		return forgeAccessOK(w, zr, sp)
	case 5, 13: // data processing, of registers
		switch {
		case is(0x1f000000, 0x0a000000): // AND, BIC, ORR, ORN, EOR, EON, ANDS, BICS
			return false, (sf || !bit(15)) && zr(rd)
		case is(0x1f200000, 0x0b000000): // ADD, ADDS, SUB, SUBS (shifted)
			return false, at(23, 22) != 3 && (sf || !bit(15)) && zr(rd)
		case is(0x1f200000, 0x0b200000): // the same (extended)
			return false, at(23, 22) == 0 && at(12, 10) <= 4 && rn != 31 && (bit(29) && zr(rd) || sp(rd))
		case is(0x1fe0fc00, 0x1a000000): // ADC, ADCS, SBC, SBCS
			return false, zr(rd)
		case is(0x3fe00410, 0x3a400000): // CCMN, CCMP
			return false, true
		case is(0x3fe00800, 0x1a800000): // CSEL, CSINC, CSINV, CSNEG
			return false, zr(rd)
		case is(0x7fe00000, 0x1ac00000): // UDIV, SDIV, LSLV, LSRV, ASRV, RORV
			op := at(15, 10)
			return false, (op == 2 || op == 3 || op >= 8 && op < 12) && zr(rd)
		case is(0x7fe00000, 0x5ac00000): // RBIT, REV16, REV32, REV, CLZ, CLS
			op := at(15, 10)
			return false, at(20, 16) == 0 && op < 6 && (sf || op != 3) && zr(rd)
		case is(0x1f000000, 0x1b000000): // MADD, MSUB and the long ones
			op, o0 := at(23, 21), bit(15)
			known := op == 0 || sf && (op&3 == 1 || op&3 == 2 && !o0)
			return false, at(30, 29) == 0 && known && zr(rd)
		}
		return false, false
	case 7, 15:
		return false, whole && forgeFloatOK(w, zr) || forgeVectorOK(w, zr)
	}
	return false, false
}

// forgeChecksumOK is forgeWordOK of CRC32 and CRC32C of a register, which are
// no part of the first arm64 processors.
func forgeChecksumOK(w uint32) bool {
	rd := w & 31
	return w&0x7fe0e000 == 0x1ac04000 && (w>>31 == 1) == (w>>10&3 == 3) && forgeReserved>>rd&1 == 0 && forgeReadsOK(w)
}

// forgeAccessOK is forgeWordOK of the loads and the stores.
func forgeAccessOK(w uint32, zr, sp func(uint32) bool) (stores, ok bool) {
	at := func(hi, lo int) uint32 { return w >> lo & (1<<(hi-lo+1) - 1) }
	is := func(mask, value uint32) bool { return w&mask == value }
	rt, rn, rt2, float := at(4, 0), at(9, 5), at(14, 10), w>>26&1 == 1
	if rn == 31 {
		return false, false
	}
	switch {
	case is(0x3a000000, 0x28000000): // LDP, LDNP, LDPSW, STP
		opc, mode, load := at(31, 30), at(24, 23), w>>22&1 == 1
		valid := opc == 0 || opc == 2 || opc == 1 && mode != 0 && load
		if float {
			valid = opc != 3
		}
		if mode&1 == 1 { // The base is written.
			valid = valid && sp(rn) && (float || rt != rn && rt2 != rn)
		}
		if load {
			return false, valid && rt != rt2 && (float || zr(rt) && zr(rt2))
		}
		return true, valid && mode != 0
	case is(0xbfff0000, 0x0c400000), is(0xbfe00000, 0x0cc00000): // LD1 to LD4
		op := at(15, 12)
		known := op&1 == 0 && op <= 10 || op == 7
		return false, known && (at(11, 10) != 3 || w>>30&1 == 1 || op == 7) && (w>>23&1 == 0 || sp(rn))
	case is(0xbfff0000, 0x0d400000), is(0xbfe00000, 0x0dc00000): // LD1 of a lane, LD1R
		op, s, size := at(15, 13), w>>12&1 == 1, at(11, 10)
		known := op == 0 || op == 2 && size&1 == 0 || op == 4 && (size == 0 || size == 1 && !s) || op == 6 && !s
		return false, known && (w>>23&1 == 0 || sp(rn))
	}
	// LDR and STR: at an unsigned offset, an offset of a register, a signed
	// offset, or changing the base.
	changes := false
	switch {
	case is(0x3b000000, 0x39000000), is(0x3b200c00, 0x38000000):
	case is(0x3b200c00, 0x38200800):
		if w>>14&1 == 0 {
			return false, false
		}
	case is(0x3b200400, 0x38000400):
		changes = true
	default:
		return false, false
	}
	if changes && (!sp(rn) || !float && rt == rn) {
		return false, false
	}
	size, opc := at(31, 30), at(23, 22)
	if float {
		return opc == 0 || opc == 2 && size == 0, opc < 2 || size == 0
	}
	if opc == 0 {
		return true, true
	}
	return false, (opc == 1 || opc == 2 && size < 3 || opc == 3 && size < 2) && zr(rt)
}

// forgeFloatOK is forgeWordOK of what computes with scalar floats of 32 and 64
// bits.
func forgeFloatOK(w uint32, zr func(uint32) bool) bool {
	at := func(hi, lo int) uint32 { return w >> lo & (1<<(hi-lo+1) - 1) }
	double := at(23, 22) == 1
	if at(23, 22) > 1 {
		return false
	}
	switch {
	case w>>24 == 0x1f: // FMADD, FMSUB, FNMADD, FNMSUB
		return true
	case w&0x7f20fc00 == 0x1e200000: // FCVT to and from general registers, FMOV
		mode, op := at(20, 19), at(18, 16)
		switch {
		case op < 2, mode == 0 && (op == 4 || op == 5), mode == 0 && op == 6 && w>>31 == at(22, 22):
			return zr(at(4, 0))
		}
		return mode == 0 && (op == 2 || op == 3 || op == 7 && w>>31 == at(22, 22))
	case w&0xff200000 != 0x1e200000:
		return false
	}
	switch at(11, 10) {
	case 0:
		switch {
		case at(12, 5) == 0x80: // FMOV of a constant
			return true
		case at(15, 10) == 8: // FCMP, FCMPE
			return at(2, 0) == 0 && (at(3, 3) == 0 || at(20, 16) == 0)
		case at(14, 10) == 16: // of one register
			op := at(20, 15)
			return op < 4 || op >= 8 && op < 16 && op != 13 || double && op == 4 || !double && op == 5
		}
		return false
	case 2: // FMUL, FDIV, FADD, FSUB, FMAX, FMIN, FMAXNM, FMINNM, FNMUL
		return at(15, 12) < 9
	}
	return true // FCCMP, FCSEL
}

// forgeVectorOK is forgeWordOK of Advanced SIMD, which writes vector registers,
// and of the moves from them to general ones.
func forgeVectorOK(w uint32, zr func(uint32) bool) bool {
	at := func(hi, lo int) uint32 { return w >> lo & (1<<(hi-lo+1) - 1) }
	for _, class := range [...][2]uint32{
		{0x9f200400, 0x0e200400}, // three same
		{0x9f200c00, 0x0e200000}, // three different
		{0x9f3e0c00, 0x0e200800}, // two-register miscellaneous
		{0x9f3e0c00, 0x0e300800}, // across lanes
		{0x9f800400, 0x0f000400}, // modified immediate, shift by immediate
		{0x9f000400, 0x0f000000}, // by element
		{0xbf208c00, 0x0e000800}, // permute
		{0xbf208400, 0x2e000000}, // extract
		{0xbf208c00, 0x0e000000}, // table lookup
		{0xdf3e0c00, 0x5e300800}, // scalar: pairwise
		{0xdf200400, 0x5e200400}, // three same
		{0xdf200c00, 0x5e200000}, // three different
		{0xdf3e0c00, 0x5e200800}, // two-register miscellaneous
		{0xdfe08400, 0x5e000400}, // copy
		{0xdf000400, 0x5f000000}, // by element
	} {
		if w&class[0] == class[1] {
			return true
		}
	}
	switch {
	case w&0xdf800400 == 0x5f000400: // scalar shift by immediate
		return at(22, 19) != 0
	case w&0x9fe08400 == 0x0e000400: // DUP, INS, SMOV, UMOV
		op := at(14, 11)
		switch {
		case at(19, 16) == 0:
			return false
		case w>>29&1 == 1, op == 0, op == 1, op == 3:
			return true
		}
		return (op == 5 || op == 7) && zr(at(4, 0))
	case w&0x7f20fc00 == 0x1e200000: // FMOV
		kind := [3]uint32{w >> 31, at(23, 22), at(20, 19)}
		if kind != [3]uint32{0, 0, 0} && kind != [3]uint32{1, 1, 0} && kind != [3]uint32{1, 2, 1} {
			return false
		}
		return at(18, 16) == 7 || at(18, 16) == 6 && zr(at(4, 0))
	}
	return false
}

// forgeBytesOK checks, independently of the helper, that inst is exactly one
// amd64 instruction, by its length, and no jump, call, return, interrupt,
// system instruction, push or pop, and addresses no memory relative to the
// PC. No register it names is one Go reserves (SP, BP, R14, R15, X15), with one
// exception: in the code of a whole function, which has a frame of that many
// bytes (-1 for a kernel, which has none), the address may be SP and a
// displacement of 4 bytes, inside the frame. It says whether it may write
// other memory. An instruction that divides needs a function that does.
func forgeBytesOK(inst []byte, frame int64, divides bool) (stores, ok bool) {
	b := inst
	if len(b) == 0 || len(b) > 15 {
		return false, false
	}
	next := func() byte {
		if len(b) == 0 {
			b = nil
			return 0
		}
		c := b[0]
		b = b[1:]
		return c
	}
	var rex, pp byte
	m, vex, w, l, v := 0, false, false, false, byte(0)
	for len(b) > 0 && (b[0] == 0x66 || b[0] == 0xf2 || b[0] == 0xf3) {
		// With two, the size of an immediate depends on which one counts.
		if pp != 0 {
			return false, false
		}
		pp = next()
	}
	if len(b) > 0 && b[0]&0xf0 == 0x40 {
		rex = next()
	}
	if len(b) < 1 {
		return false, false
	}
	op := next()
	switch {
	case op == 0xc5 || op == 0xc4:
		if rex != 0 || pp != 0 || len(b) < 2 {
			return false, false
		}
		vex, m = true, 1
		p := next()
		rex = ^p >> 5 & 4
		if op == 0xc4 {
			m = int(p & 31)
			rex = ^p >> 5 & 7
			p = next()
			w = p&0x80 != 0
		}
		l, v = p&4 != 0, ^p>>3&15
		pp = [4]byte{0, 0x66, 0xf3, 0xf2}[p&3]
		op = next()
	case op == 0x0f:
		m, op = 1, next()
		if op == 0x38 {
			m, op = 2, next()
		} else if op == 0x3a {
			m, op = 3, next()
		}
	}
	modrm, imm := true, 0
	named := func(kind int, r byte) bool { // whether an operand may be r
		switch kind {
		case forgeGeneral:
			return r != 4 && r != 5 && r < 14
		case forgeVector:
			return r < 15
		}
		return true
	}
	switch m {
	case 0:
		switch {
		case op < 0x40 && op&7 < 4:
			stores = op&7 < 2 && op < 0x38
		case op < 0x40 && op&7 < 6:
			modrm, imm = false, 1
			if op&1 == 1 {
				imm = 4
			}
		case op == 0x63, op == 0x84, op == 0x85, op == 0x8a, op == 0x8b, op == 0x8d:
		case op == 0x69:
			imm = 4
		case op == 0x6b:
			imm = 1
		case op == 0x80, op == 0x81, op == 0x83: // the last of the group is CMP
			stores, imm = len(b) > 0 && b[0]>>3&7 != 7, 1
			if op == 0x81 {
				imm = 4
			}
		case op == 0xc0, op == 0xc1:
			stores, imm = true, 1
		case op == 0xc6, op == 0xc7:
			// The rest of the group starts and ends transactions.
			if len(b) == 0 || b[0]>>3&7 != 0 {
				return false, false
			}
			stores, imm = true, 1
			if op == 0xc7 {
				imm = 4
			}
		case op == 0x88, op == 0x89, op >= 0xd0 && op <= 0xd3, op == 0xfe:
			stores = true
		case op == 0x90 && pp != 0xf3, op == 0x98, op == 0x99:
			modrm = false
		case op == 0xa8:
			modrm, imm = false, 1
		case op == 0xa9:
			modrm, imm = false, 4
		case op >= 0xb0 && op < 0xc0 && !named(forgeGeneral, op&7|rex&1<<3):
			return false, false
		case op >= 0xb0 && op < 0xb8:
			modrm, imm = false, 1
		case op >= 0xb8 && op < 0xc0:
			modrm, imm = false, 4
			if rex&8 != 0 {
				imm = 8
			}
		case op == 0xf6, op == 0xf7:
			if len(b) > 0 && b[0]>>3&7 > 5 && !divides {
				return false, false
			}
			stores = len(b) > 0 && (b[0]>>3&7 == 2 || b[0]>>3&7 == 3)
			if len(b) > 0 && b[0]>>3&7 < 2 {
				imm = 1
				if op == 0xf7 {
					imm = 4
				}
			}
		case op == 0xff:
			// INC and DEC: the rest of the group calls, jumps and pushes.
			if len(b) == 0 || b[0]>>3&7 > 1 {
				return false, false
			}
			stores = true
		default:
			return false, false
		}
		// 0x66 makes the operand 16 bits, unless REX.W makes it 64 bits:
		// then the immediate stays 4 bytes.
		if imm == 4 && pp == 0x66 && rex&8 == 0 {
			imm = 2
		}
	case 1:
		if op == 0x77 { // VZEROUPPER: of 256 bits it is VZEROALL.
			return false, vex && !l && pp == 0 && v == 0 && len(b) == 0
		}
		// The rest are those the helper's own check lists, but for BSWAP, which
		// has its operand in the opcode.
		if swaps := !vex && pp == 0 && op >= 0xc8 && op < 0xd0; !swaps && (len(b) == 0 || !forgeForm(forgeMap1(op, pp, vex, l, v, b[0]>>3&7, b[0]>>6 == 3), b[0])) {
			return false, false
		}
		switch {
		case op == 0x10, op == 0x12, op == 0x14, op == 0x15, op == 0x16, op == 0x1f, op >= 0x28 && op < 0x30 && op != 0x29 && op != 0x2b:
		case op == 0x11, op == 0x13, op == 0x17, op == 0x29, op == 0x7f, op == 0x7e && pp != 0xf3, op == 0xd6:
			stores = true
		case op >= 0x40 && op < 0x70, op >= 0x74 && op < 0x77, op == 0x7e:
		case op >= 0x70 && op < 0x74, op == 0xc2, op >= 0xc4 && op < 0xc7:
			imm = 1
		case op >= 0x90 && op < 0xa0:
			stores = true
		case op == 0xa4, op == 0xac:
			stores, imm = true, 1
		case op == 0xba:
			stores, imm = len(b) > 0 && b[0]>>3&7 > 4, 1
		case op == 0xa5, op == 0xad:
			stores = true
		case op == 0xa3, op == 0xaf, op == 0xb6, op == 0xb7, op == 0xb8, op == 0xbc, op == 0xbd, op == 0xbe, op == 0xbf:
		case op >= 0xc8 && op < 0xd0:
			if !named(forgeGeneral, op&7|rex&1<<3) {
				return false, false
			}
			modrm = false
		case op > 0xd0 && op < 0xff && op != 0xe7 && op != 0xf7:
		default:
			return false, false
		}
	case 2:
		// Only what the helper's own check lists: none of them stores.
		if len(b) == 0 || !forgeForm(forgeMap2(op, pp, vex, w, l, b[0]>>3&7), b[0]) {
			return false, false
		}
	case 3:
		// The same.
		if len(b) == 0 || !forgeForm(forgeMap3(op, pp, vex, w, l, v), b[0]) {
			return false, false
		}
		imm = 1
		stores = op >= 0x14 && op < 0x18 || op == 0x19 || op == 0x39
	default:
		return false, false
	}
	if modrm {
		if len(b) == 0 {
			return false, false
		}
		mr := next()
		mod, rm := mr>>6, mr&7
		inReg, inRM, inV := forgeOperands(m, op, pp, vex)
		if !named(inReg, mr>>3&7|rex&4<<1) || !named(inV, v) {
			return false, false
		}
		if mod == 3 {
			stores = false
			if !named(inRM, rm|rex&1<<3) {
				return false, false
			}
		} else {
			disp := [3]int{0, 1, 4}[mod]
			base := rm | rex&1<<3
			inFrame := false
			if rm == 4 {
				if len(b) == 0 {
					return false, false
				}
				sib := next()
				index := sib>>3&7 | rex&2<<2 // 4 is no index
				if index == 5 || index >= 14 {
					return false, false
				}
				base = sib&7 | rex&1<<3
				inFrame = base == 4 && index == 4 && mod == 2
				if sib&7 == 5 && mod == 0 {
					if m != 0 || op != 0x8d {
						return false, false // absolute
					}
					base, disp = 0, 4
				}
			} else if rm == 5 && mod == 0 {
				return false, false // relative to the PC
			}
			if len(b) < disp {
				return false, false
			}
			if inFrame {
				at := int64(int32(uint32(b[0]) | uint32(b[1])<<8 | uint32(b[2])<<16 | uint32(b[3])<<24))
				size := int64(16) // The most but for 256 bits.
				if l {
					size = 32
				}
				if m == 0 && op == 0x8d || at < 0 || at+size > frame {
					return false, false
				}
				stores = false
			} else if !named(forgeGeneral, base) {
				return false, false
			}
			b = b[disp:]
		}
	}
	return stores, len(b) == imm
}

// forgeFrameOK is forgeBytesOK of an instruction with an operand in the frame,
// whose displacement is at disp: the bytes there must be what it reads as one.
func forgeFrameOK(inst []byte, disp int, frame int64, divides bool) bool {
	if _, ok := forgeBytesOK(inst, frame, divides); !ok || disp < 2 || disp+4 > len(inst) {
		return false
	}
	// ModRM: a displacement of 4 bytes and an index byte: SP, without index.
	if inst[disp-1] != 0x24 || inst[disp-2]>>6 != 2 || inst[disp-2]&7 != 4 {
		return false
	}
	// Were these not its operand, the instruction would stay the same out of
	// the frame.
	changed := append([]byte{}, inst...)
	for i := range 4 {
		changed[disp+i] = 0xff
	}
	_, ok := forgeBytesOK(changed, frame, divides)
	return !ok
}

// What an operand of an amd64 instruction names.
const (
	forgeNothing = iota // part of the opcode
	forgeGeneral
	forgeVector
)

// forgeOperands says what ModRM.reg, ModRM.rm when it is no memory, and
// VEX.vvvv name, of the instructions forgeBytesOK lets through.
func forgeOperands(m int, op, pp byte, vex bool) (reg, rm, v int) {
	switch {
	case m == 0:
		reg, rm = forgeGeneral, forgeGeneral
		if op >= 0x80 && op < 0x84 || op == 0xc0 || op == 0xc1 || op >= 0xc6 && op < 0xd4 || op >= 0xf6 {
			reg = forgeNothing
		}
		return reg, rm, forgeNothing
	case m == 1:
		reg, rm = forgeVector, forgeVector
		switch {
		case op == 0x2a, op == 0x6e, op == 0x7e && pp != 0xf3, op == 0xc4:
			rm = forgeGeneral
		case op == 0x2c, op == 0x2d, op == 0x50, op == 0xc5, op == 0xd7:
			reg = forgeGeneral
		case op >= 0x40 && op < 0x50, op >= 0xa3 && op < 0xc0 && op != 0xba:
			reg, rm = forgeGeneral, forgeGeneral
		case op >= 0x90 && op < 0xa0, op == 0xba, op == 0x1f:
			reg, rm = forgeNothing, forgeGeneral
		case op >= 0x71 && op < 0x74:
			reg = forgeNothing
		}
	case m == 2 && op >= 0xf0: // BMI1, BMI2
		reg, rm = forgeGeneral, forgeGeneral
		if op == 0xf3 {
			reg = forgeNothing
		}
		return reg, rm, forgeGeneral
	case m == 3 && op == 0xf0: // RORX
		return forgeGeneral, forgeGeneral, forgeNothing
	case m == 3 && (op >= 0x14 && op < 0x18 || op == 0x20 || op == 0x22):
		reg, rm = forgeVector, forgeGeneral
	default:
		reg, rm = forgeVector, forgeVector
	}
	if vex {
		v = forgeVector // Unused, it is 0.
	}
	return reg, rm, v
}

// What forgeMap1, forgeMap2 and forgeMap3 allow of an instruction of the 0f,
// 0f 38 and 0f 3a maps: nothing, a register or a memory operand in ModRM.rm,
// only a register (such as of an SSE instruction that faults on an unaligned
// address), or only memory.
const (
	forgeFormNo = iota
	forgeFormAny
	forgeFormRegister
	forgeFormMemory
)

// forgeForm says whether form allows the operand of this ModRM byte.
func forgeForm(form int, modrm byte) bool {
	return form == forgeFormAny || form == forgeFormRegister && modrm>>6 == 3 || form == forgeFormMemory && modrm>>6 != 3
}

// forgeMap1 is the list of the 0f instructions of the helper's check (x64.rs,
// two_byte and vex_0f) but for BSWAP and VZEROUPPER, with their prefix (pp),
// VEX.L, the group in ModRM.reg and whether ModRM.rm is a register, where
// those choose the instruction, and VEX.vvvv, 0 when it has no such operand.
func forgeMap1(op, pp byte, vex, l bool, v, group byte, register bool) int {
	scalar := pp == 0xf2 || pp == 0xf3
	when := func(ok bool, form int) int {
		if !ok {
			return forgeFormNo
		}
		return form
	}
	packed := op >= 0xd1 && op <= 0xd5 || op >= 0xd8 && op <= 0xe5 || op >= 0xe8 && op <= 0xef || op >= 0xf1 && op <= 0xf6 || op >= 0xf8 && op <= 0xfe
	shifts := (op == 0x71 || op == 0x72) && (group == 2 || group == 4 || group == 6) || op == 0x73 && (group == 2 || group == 3 || group == 6 || group == 7)
	if !vex {
		// Of 16 bytes in memory, it faults on an unaligned address.
		aligned := func(ok, unless bool) int {
			if unless {
				return when(ok, forgeFormAny)
			}
			return when(ok, forgeFormRegister)
		}
		switch {
		case op == 0x10, op == 0x11:
			return forgeFormAny
		case op == 0x12, op == 0x16:
			switch pp {
			case 0:
				return forgeFormAny
			case 0x66:
				return forgeFormMemory
			case 0xf2:
				return when(op == 0x12, forgeFormAny)
			}
			return forgeFormRegister
		case op == 0x13, op == 0x17:
			return when(!scalar, forgeFormMemory)
		case op == 0x1f:
			return when(!scalar && group == 0, forgeFormAny)
		case op == 0x14, op == 0x15, op == 0x28, op == 0x29, op == 0x50, op >= 0x54 && op <= 0x57, op == 0xa3, op == 0xc6:
			return when(!scalar, forgeFormRegister)
		case op == 0x2a, op == 0x2c, op == 0x2d:
			return when(scalar, forgeFormAny)
		case op == 0x2e, op == 0x2f, op >= 0x40 && op < 0x50, op == 0xa4, op == 0xa5, op >= 0xac && op <= 0xaf && op != 0xae, op == 0xb6, op == 0xb7, op == 0xbe, op == 0xbf:
			return when(!scalar, forgeFormAny)
		case op == 0x51, op == 0x58, op == 0x59, op == 0x5a, op >= 0x5c && op <= 0x5f, op == 0xc2:
			return aligned(true, scalar || op == 0x5a && pp == 0)
		case op == 0x5b:
			return when(pp != 0xf2, forgeFormRegister)
		case op >= 0x60 && op <= 0x6d, op >= 0x74 && op <= 0x76, op == 0xc5, op == 0xd7, packed, shifts:
			return when(pp == 0x66, forgeFormRegister)
		case op == 0x6e, op == 0xc4, op == 0xd6:
			return when(pp == 0x66, forgeFormAny)
		case op == 0x6f, op == 0x7f:
			return aligned(pp == 0x66 || pp == 0xf3, pp == 0xf3)
		case op == 0x70:
			return when(pp != 0, forgeFormRegister)
		case op == 0x7e:
			return when(pp == 0x66 || pp == 0xf3, forgeFormAny)
		case op >= 0x90 && op < 0xa0:
			return when(pp == 0, forgeFormAny)
		case op == 0xb8:
			return when(pp == 0xf3, forgeFormAny)
		case op == 0xba:
			if group == 4 {
				return when(!scalar, forgeFormAny)
			}
			return when(!scalar && group > 4, forgeFormRegister)
		case op == 0xbc, op == 0xbd:
			return when(pp != 0xf2, forgeFormAny)
		case op == 0xe6:
			return aligned(pp != 0, pp == 0xf3)
		}
		return forgeFormNo
	}
	// With two operands, VEX.vvvv is none.
	two, short := v == 0, !l
	switch {
	case op == 0x10, op == 0x11:
		return when(two || scalar && register, forgeFormAny)
	case op == 0x12 && scalar, op == 0x16 && pp == 0xf3, op == 0x51 && !scalar, op == 0x5a && !scalar:
		return when(two, forgeFormAny)
	case op == 0x12, op == 0x16:
		if pp == 0x66 {
			return when(short, forgeFormMemory)
		}
		return when(short && pp == 0, forgeFormAny)
	case op == 0x13, op == 0x17:
		return when(!scalar && short && two, forgeFormMemory)
	case op == 0x14, op == 0x15, op >= 0x54 && op <= 0x57, op == 0xc6:
		return when(!scalar, forgeFormAny)
	case op == 0x28, op == 0x29, op == 0x50:
		return when(!scalar && two, forgeFormRegister)
	case op == 0x2a:
		return when(scalar, forgeFormAny)
	case op == 0x2c, op == 0x2d:
		return when(scalar && two, forgeFormAny)
	case op == 0x2e, op == 0x2f:
		return when(!scalar && two, forgeFormAny)
	case op == 0x51, op >= 0x58 && op <= 0x5a, op >= 0x5c && op <= 0x5f, op == 0xc2:
		return forgeFormAny
	case op == 0x5b:
		return when(pp != 0xf2 && two, forgeFormAny)
	case op >= 0x60 && op <= 0x6d, op >= 0x74 && op <= 0x76, packed:
		return when(pp == 0x66, forgeFormAny)
	case op == 0x6e, op == 0xd6:
		return when(pp == 0x66 && short && two, forgeFormAny)
	case op == 0x6f, op == 0x7f:
		if pp == 0x66 {
			return when(two, forgeFormRegister)
		}
		return when(pp == 0xf3 && two, forgeFormAny)
	case op == 0x70, op == 0xe6:
		return when(pp != 0 && two, forgeFormAny)
	case shifts:
		return when(pp == 0x66, forgeFormRegister)
	case op == 0x7e:
		return when((pp == 0x66 || pp == 0xf3) && short && two, forgeFormAny)
	case op == 0xc4:
		return when(pp == 0x66 && short, forgeFormAny)
	case op == 0xc5:
		return when(pp == 0x66 && short && two, forgeFormRegister)
	case op == 0xd7:
		return when(pp == 0x66 && two, forgeFormRegister)
	}
	return forgeFormNo
}

// forgeMap3 is the list of the 0f 3a instructions of the helper's check
// (x64.rs, map_0f3a and vex_0f3a), as forgeMap1 is for the 0f map. Some of
// them store: PEXTRB, PEXTRW, PEXTRD, EXTRACTPS, VEXTRACTF128 and
// VEXTRACTI128. Anything else of the map is refused, such as VCVTPS2PH, which
// stores too, PCMPESTRI and its like, which write RCX or XMM0, and the
// instructions for AES, SHA and GFNI.
func forgeMap3(op, pp byte, vex, w, l bool, v byte) int {
	two := v == 0
	switch {
	case vex && op == 0xf0 && pp == 0xf2 && !l && two: // RORX
		return forgeFormAny
	case pp != 0x66:
	case !vex:
		switch {
		case op == 0x08, op == 0x09, op >= 0x0c && op <= 0x0f: // ROUNDPS, ROUNDPD, the blends, PALIGNR
			return forgeFormRegister
		case op == 0x0a, op == 0x0b, op >= 0x14 && op <= 0x17, op >= 0x20 && op <= 0x22: // ROUNDSS, ROUNDSD, PEXTR, PINSR
			return forgeFormAny
		}
	case op >= 0x0a && op <= 0x0f, op == 0x02, // VROUNDSS, VROUNDSD, the blends, VPALIGNR
		(op == 0x04 || op == 0x05 || op == 0x08 || op == 0x09) && two, // VPERMILPS, VPERMILPD, VROUNDPS, VROUNDPD
		(op == 0x00 || op == 0x01) && w && l && two,                   // VPERMQ, VPERMPD
		(op == 0x06 || op == 0x18 || op == 0x38 || op == 0x46) && l,   // VPERM2F128, VINSERTF128, VINSERTI128, VPERM2I128
		op >= 0x14 && op <= 0x17 && !l && two,                         // VPEXTR
		(op == 0x19 || op == 0x39) && l && two,                        // VEXTRACTF128, VEXTRACTI128
		op >= 0x20 && op <= 0x22 && !l,                                // VPINSR, VINSERTPS
		op >= 0x4a && op <= 0x4c && !w:                                // VBLENDVPS, VBLENDVPD, VPBLENDVB
		return forgeFormAny
	}
	return forgeFormNo
}

// What an amd64 instruction does to the upper halves of the 256-bit registers.
const (
	forgeUpperKept = iota
	forgeUpperWritten
	forgeUpperCleared
)

// forgeUpper says that of one that forgeBytesOK let through.
func forgeUpper(inst []byte) int {
	m, p := byte(1), byte(0)
	switch {
	case len(inst) > 2 && inst[0] == 0xc5:
		p, inst = inst[1], inst[2:]
	case len(inst) > 3 && inst[0] == 0xc4:
		m, p, inst = inst[1]&31, inst[2], inst[3:]
	default:
		return forgeUpperKept
	}
	switch op := inst[0]; {
	case m == 1 && op == 0x77:
		return forgeUpperCleared
	case p&4 == 0, // of 128 bits
		m == 1 && (op >= 0x2c && op <= 0x2f || op == 0x50 || op == 0xd7), // to a general register, or the flags
		m == 2 && (op == 0x0e || op == 0x0f || op == 0x17):
		return forgeUpperKept
	}
	return forgeUpperWritten
}

// forgeUppersLeft says whether a way through amd64 code returns with the upper
// halves of the 256-bit registers in use, which slows down the SSE code of Go
// that runs next.
func forgeUppersLeft(items []ForgeItem) bool {
	type place struct {
		at   int
		used bool
	}
	seen, work := map[place]bool{}, []place{{}}
	for len(work) > 0 {
		p := work[len(work)-1]
		work = work[:len(work)-1]
		if p.at >= len(items) || seen[p] {
			continue
		}
		seen[p] = true
		it, next := &items[p.at], place{p.at + 1, p.used}
		switch it.Kind {
		case ForgeRet, ForgeCalls:
			if p.used {
				return true
			}
			if it.Kind == ForgeRet {
				continue
			}
		case ForgeJ:
			work = append(work, place{it.Target, p.used})
			if it.Cond == 16 {
				continue
			}
		case ForgeBytes, ForgeFrame:
			switch forgeUpper(it.Bytes) {
			case forgeUpperWritten:
				next.used = true
			case forgeUpperCleared:
				next.used = false
			}
		}
		work = append(work, next)
	}
	return false
}

// forgeMap2 is the list of the 0f 38 instructions of the helper's check
// (x64.rs, map_0f38 and vex_0f38), with their prefix (pp), VEX.W, VEX.L and
// the group in ModRM.reg where those choose the instruction. None of them
// writes memory: anything else of the map is refused, such as MOVBE, CRC32,
// MOVDIRI, MOVDIR64B, AADD, WRSS, the masked loads and stores, the gathers,
// CMPccXADD and the AMX tile instructions.
func forgeMap2(op, pp byte, vex, w, l bool, group byte) int {
	if !vex {
		if pp != 0x66 {
			return forgeFormNo
		}
		switch {
		case op >= 0x20 && op <= 0x25, op >= 0x30 && op <= 0x35: // PMOVSX, PMOVZX
			return forgeFormAny
		case op <= 0x0b, op == 0x10, op == 0x14, op == 0x15, op == 0x17, op >= 0x1c && op <= 0x1e,
			op == 0x28, op == 0x29, op == 0x2b, op >= 0x37 && op <= 0x41:
			return forgeFormRegister
		}
		return forgeFormNo
	}
	long := func(want bool, then int) int {
		if l != want {
			return forgeFormNo
		}
		return then
	}
	if pp == 0x66 {
		switch {
		case op <= 0x0d, op == 0x28, op == 0x29, op == 0x2b, op >= 0x37 && op <= 0x40, op >= 0x45 && op <= 0x47,
			op == 0x0e, op == 0x0f, op == 0x17, op == 0x18, op >= 0x1c && op <= 0x1e, op >= 0x20 && op <= 0x25,
			op >= 0x30 && op <= 0x35, op == 0x58, op == 0x59, op == 0x78, op == 0x79,
			op >= 0x96 && op <= 0x9f, op >= 0xa6 && op <= 0xaf, op >= 0xb6 && op <= 0xbf: // FMA
			return forgeFormAny
		case op == 0x16, op == 0x36: // VPERMPS, VPERMD
			if w {
				return forgeFormNo
			}
			return long(true, forgeFormAny)
		case op == 0x19:
			return long(true, forgeFormAny)
		case op == 0x1a, op == 0x5a: // VBROADCASTF128, VBROADCASTI128
			return long(true, forgeFormMemory)
		case op == 0x41:
			return long(false, forgeFormAny)
		}
	}
	// BMI1 and BMI2, of general registers.
	switch {
	case op == 0xf2 && pp == 0, op == 0xf5 && pp != 0x66, op == 0xf7, op == 0xf6 && pp == 0xf2:
		return long(false, forgeFormAny)
	case op == 0xf3 && pp == 0 && group >= 1 && group <= 3:
		return long(false, forgeFormAny)
	}
	return forgeFormNo
}
