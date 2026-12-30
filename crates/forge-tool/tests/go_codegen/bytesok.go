// Command bytesok runs the checks Go's patched compiler makes of each
// instruction of Forge's code (the test copies them here from the overlay),
// on instructions whose length and stores llvm-objdump gives, and prints
// where they err.
package main

import (
	"encoding/hex"
	"fmt"
	"os"
	"strings"
)

// What forgeBytesOK must say of each in a kernel: "ok", "store", or "no" for an instruction
// it refuses or reads with another length.
var cases = []struct{ hex, want, what string }{
	// 0x66 makes the operand 16 bits, unless REX.W makes it 64 bits: then
	// an immediate of the operand size has 4 bytes.
	{"66480500000000", "ok", "add rax, 0x0"},
	{"66480d01000000", "ok", "or rax, 0x1"},
	{"664869c001000000", "ok", "imul rax, rax, 0x1"},
	{"664881c001000000", "ok", "add rax, 0x1"},
	{"6648a901000000", "ok", "test rax, 0x1"},
	{"6648c7c001000000", "ok", "mov rax, 0x1"},
	{"6648c70701000000", "store", "mov qword ptr [rdi], 0x1"},
	{"6648f7c001000000", "ok", "test rax, 0x1"},
	{"6648b80100000000000000", "ok", "movabs rax, 0x1"},
	{"66050100", "ok", "add ax, 0x1"},
	{"6669c00100", "ok", "imul ax, ax, 0x1"},
	{"6681c00100", "ok", "add ax, 0x1"},
	{"66a90100", "ok", "test ax, 0x1"},
	{"66c7c00100", "ok", "mov ax, 0x1"},
	{"66f7c00100", "ok", "test ax, 0x1"},
	{"66b80100", "ok", "mov ax, 0x1"},
	// Read with 2 bytes of immediate, the first would end inside the
	// movabs the processor reads into it, and hide its syscall:
	// add rax, -0x47b80000; syscall.
	{"6648050000", "no", "add rax, 0x0, cut short"},
	{"48b80f05909090909090", "ok", "movabs rax, 0x909090909090050f"},
	{"664805000000", "no", "add rax, 0x0, cut short"},
	// With two prefixes, 0x66 counts whatever their order: 5 bytes.
	{"66f30501000000", "no", "rep add ax, 0x1; add byte ptr [rax], al"},
	{"f366050100", "no", "rep add ax, 0x1"},
	// Under a mask, and gathers.
	{"c4e2752e07", "no", "vmaskmovps ymmword ptr [rdi], ymm1, ymm0"},
	{"c4e2752f07", "no", "vmaskmovpd ymmword ptr [rdi], ymm1, ymm0"},
	{"c4e2752c07", "no", "vmaskmovps ymm0, ymm1, ymmword ptr [rdi]"},
	{"c4e2752d07", "no", "vmaskmovpd ymm0, ymm1, ymmword ptr [rdi]"},
	{"c4e2758c07", "no", "vpmaskmovd ymm0, ymm1, ymmword ptr [rdi]"},
	{"c4e2758e17", "no", "vpmaskmovd ymmword ptr [rdi], ymm1, ymm2"},
	{"c4e26d90040f", "no", "vpgatherdd ymm0, dword ptr [rdi + ymm1], ymm2"},
	{"c4e2ed91040f", "no", "vpgatherqq ymm0, qword ptr [rdi + ymm1], ymm2"},
	{"c4e26d92040f", "no", "vgatherdps ymm0, dword ptr [rdi + ymm1], ymm2"},
	{"c4e2ed93040f", "no", "vgatherqpd ymm0, qword ptr [rdi + ymm1], ymm2"},
	// The 0f 38 map is a list: stores and system instructions of the map
	// that the list does not name are refused, with or without VEX.
	{"0f38f907", "no", "movdiri dword ptr [rdi], eax"},
	{"480f38f907", "no", "movdiri qword ptr [rdi], rax"},
	{"660f38f807", "no", "movdir64b rax, zmmword ptr [rdi]"},
	{"0f38fc07", "no", "aadd dword ptr [rdi], eax"},
	{"0f38f607", "no", "wrssd dword ptr [rdi], eax"},
	{"660f38f507", "no", "wrussd dword ptr [rdi], eax"},
	{"0f38f107", "no", "movbe dword ptr [rdi], eax"},
	{"f20f38f1c1", "no", "crc32 eax, ecx"},
	{"0f3800c1", "no", "pshufb mm0, mm1"},
	{"c4e279e007", "no", "cmpoxadd dword ptr [rdi], eax, eax"},
	{"c4e27a4b0407", "no", "tilestored tmmword ptr [rdi + rax], tmm0"},
	{"c4e2fd36c1", "no", "vpermd with VEX.W set"},
	{"c4e27136c1", "no", "vpermd of 128 bits"},
	{"c4e27d1ac1", "no", "vbroadcastf128 of a register"},
	{"c4e278f3c1", "no", "group 0 of BLSR, BLSMSK and BLSI"},
	// SSE instructions that fault on unaligned memory take registers only.
	{"660f381707", "no", "ptest xmm0, xmmword ptr [rdi]"},
	{"660f380007", "no", "pshufb xmm0, xmmword ptr [rdi]"},
	{"660f3800c1", "ok", "pshufb xmm0, xmm1"},
	{"660f382007", "ok", "pmovsxbw xmm0, qword ptr [rdi]"},
	{"660f3840c1", "ok", "pmulld xmm0, xmm1"},
	{"660f3839c1", "ok", "pminsd xmm0, xmm1"},
	{"660f3837c1", "ok", "pcmpgtq xmm0, xmm1"},
	{"c4e27536c1", "ok", "vpermd ymm0, ymm1, ymm1"},
	{"c4e27d1a07", "ok", "vbroadcastf128 ymm0, xmmword ptr [rdi]"},
	{"c4e2795807", "ok", "vpbroadcastd xmm0, dword ptr [rdi]"},
	{"c4e278f3c9", "ok", "blsr eax, ecx"},
	{"c4e2f3f6c1", "ok", "mulx rax, rcx, rcx"},
	{"c4e2f2f7c1", "ok", "sarx rax, rcx, rcx"},
	{"c4e270f2c2", "ok", "andn eax, ecx, edx"},
	// What Forge's code has stays.
	{"c4e27d58c1", "ok", "vpbroadcastd ymm0, xmm1"},
	{"c4e27d5807", "ok", "vpbroadcastd ymm0, dword ptr [rdi]"},
	{"c4e2edb8cb", "ok", "vfmadd231pd ymm1, ymm2, ymm3"},
	{"c5fc1107", "store", "vmovups ymmword ptr [rdi], ymm0"},
	// So is the 0f 3a map: what it stores and changes besides its operands
	// depends on the instruction.
	{"c4e3791d0700", "no", "vcvtps2ph qword ptr [rdi], xmm0, 0x0"},
	{"c4e37d1d0700", "no", "vcvtps2ph xmmword ptr [rdi], ymm0, 0x0"},
	{"c4e3791dc100", "no", "vcvtps2ph xmm1, xmm0, 0x0"},
	{"660f3a60c100", "no", "pcmpestrm xmm0, xmm1, 0x0"},
	{"660f3a61c100", "no", "pcmpestri xmm0, xmm1, 0x0"},
	{"660f3a62c100", "no", "pcmpistrm xmm0, xmm1, 0x0"},
	{"660f3a63c100", "no", "pcmpistri xmm0, xmm1, 0x0"},
	{"660f3adfc100", "no", "aeskeygenassist xmm0, xmm1, 0x0"},
	{"660f3a44c100", "no", "pclmulqdq xmm0, xmm1, 0x0"},
	{"660f3acec100", "no", "gf2p8affineqb xmm0, xmm1, 0x0"},
	{"0f3accc100", "no", "sha1rnds4 xmm0, xmm1, 0x0"},
	{"0f3a0fc108", "no", "palignr mm0, mm1, 0x8"},
	{"c4e37939c101", "no", "vextracti128 of 128 bits"},
	{"c4e37d140701", "no", "vpextrb of 256 bits"},
	{"c4e371390701", "no", "vextracti128 with VEX.vvvv set, of 128 bits"},
	{"c4e375390701", "no", "vextracti128 with VEX.vvvv set"},
	{"c4e37d00c1ee", "no", "vpermq without VEX.W"},
	{"c4e3f54bc230", "no", "vblendvpd with VEX.W set"},
	{"c4e3fff0c105", "no", "rorx of 256 bits"},
	{"660f3a0f0708", "no", "palignr xmm0, xmmword ptr [rdi], 0x8"},
	{"660f3a080700", "no", "roundps xmm0, xmmword ptr [rdi], 0x0"},
	{"660f3a0e0701", "no", "pblendw xmm0, xmmword ptr [rdi], 0x1"},
	{"660f3a0fc108", "ok", "palignr xmm0, xmm1, 0x8"},
	{"660f3a08c100", "ok", "roundps xmm0, xmm1, 0x0"},
	{"660f3a0b0700", "ok", "roundsd xmm0, qword ptr [rdi], 0x0"},
	{"660f3a21c110", "ok", "insertps xmm0, xmm1, 0x10"},
	{"660f3a220701", "ok", "pinsrd xmm0, dword ptr [rdi], 0x1"},
	{"660f3a16c001", "ok", "pextrd eax, xmm0, 0x1"},
	{"660f3a160701", "store", "pextrd dword ptr [rdi], xmm0, 0x1"},
	{"660f3a170701", "store", "extractps dword ptr [rdi], xmm0, 0x1"},
	{"c4e379160701", "store", "vpextrd dword ptr [rdi], xmm0, 0x1"},
	{"c4e37d190701", "store", "vextractf128 xmmword ptr [rdi], ymm0, 0x1"},
	{"c4e37d390701", "store", "vextracti128 xmmword ptr [rdi], ymm0, 0x1"},
	{"c4e37d39c101", "ok", "vextracti128 xmm1, ymm0, 0x1"},
	{"c4e3fd00c1ee", "ok", "vpermq ymm0, ymm1, 0xee"},
	{"c4e37d08c100", "ok", "vroundps ymm0, ymm1, 0x0"},
	{"c4e3754bc230", "ok", "vblendvpd ymm0, ymm1, ymm2, ymm3"},
	{"c4e37546c131", "ok", "vperm2i128 ymm0, ymm1, ymm1, 0x31"},
	{"c4e37122c001", "ok", "vpinsrd xmm0, xmm1, eax, 0x1"},
	{"c4e3fbf0c105", "ok", "rorx rax, rcx, 0x5"},
	// And the 0f map. Without VEX, what faults on an unaligned address takes
	// registers only; with it, only the moves that say so fault.
	{"0f2807", "no", "movaps xmm0, xmmword ptr [rdi]"},
	{"0f2907", "no", "movaps xmmword ptr [rdi], xmm0"},
	{"660f6f07", "no", "movdqa xmm0, xmmword ptr [rdi]"},
	{"660f7f07", "no", "movdqa xmmword ptr [rdi], xmm0"},
	{"660ffe07", "no", "paddd xmm0, xmmword ptr [rdi]"},
	{"0f5807", "no", "addps xmm0, xmmword ptr [rdi]"},
	{"660f70070e", "no", "pshufd xmm0, xmmword ptr [rdi], 0xe"},
	{"f30f1607", "no", "movshdup xmm0, xmmword ptr [rdi]"},
	{"c5fd6f07", "no", "vmovdqa ymm0, ymmword ptr [rdi]"},
	{"c5fd7f07", "no", "vmovdqa ymmword ptr [rdi], ymm0"},
	{"0f28c1", "ok", "movaps xmm0, xmm1"},
	{"660ffec1", "ok", "paddd xmm0, xmm1"},
	{"f30f6f07", "ok", "movdqu xmm0, xmmword ptr [rdi]"},
	{"f30f7f07", "store", "movdqu xmmword ptr [rdi], xmm0"},
	{"f20f5807", "ok", "addsd xmm0, qword ptr [rdi]"},
	{"c5fe6f07", "ok", "vmovdqu ymm0, ymmword ptr [rdi]"},
	{"c5fdfe07", "ok", "vpaddd ymm0, ymm0, ymmword ptr [rdi]"},
	{"c5fc5807", "ok", "vaddps ymm0, ymm0, ymmword ptr [rdi]"},
	{"0ffec1", "no", "paddd mm0, mm1"},
	{"0f6fc1", "no", "movq mm0, mm1"},
	{"0f7ec0", "no", "movd eax, mm0"},
	{"0f2ac1", "no", "cvtpi2ps xmm0, mm1"},
	{"0f77", "no", "emms"},
	{"0fa307", "no", "bt dword ptr [rdi], eax"},
	{"0fba2f01", "no", "bts dword ptr [rdi], 0x1"},
	{"0f0d07", "no", "prefetch byte ptr [rdi]"},
	{"0f1807", "no", "prefetchnta byte ptr [rdi]"},
	{"c5f26f07", "no", "vmovdqu with VEX.vvvv set"},
	// VZEROUPPER has no operand, and VZEROALL is it of 256 bits.
	{"c5f877", "ok", "vzeroupper"},
	{"c4e17877", "ok", "vzeroupper"},
	{"c5fc77", "no", "vzeroall"},
	{"c5f977", "no", "vzeroupper with a prefix"},
	{"c5f077", "no", "vzeroupper with VEX.vvvv set"},
	{"0f05", "no", "syscall"},
}

// The same in a whole function with a frame of 64 bytes: the stack pointer is
// the base of an address inside the frame or nothing at all, and the
// registers Go reserves are not named.
var framed = []struct{ hex, want, what string }{
	{"488b842430000000", "ok", "mov rax, qword ptr [rsp + 0x30]"},
	{"4889842430000000", "ok", "mov qword ptr [rsp + 0x30], rax"},
	{"4889842400000000", "ok", "mov qword ptr [rsp + 0x0], rax"},
	{"0f11842430000000", "ok", "movups xmmword ptr [rsp + 0x30], xmm0"},
	{"c5fc11842420000000", "ok", "vmovups ymmword ptr [rsp + 0x20], ymm0"},
	{"4889842431000000", "no", "mov past the end of the frame"},
	{"c5fc11842430000000", "no", "vmovups past the end of the frame"},
	{"48898424f8ffffff", "no", "mov qword ptr [rsp - 0x8], rax"},
	{"48898424f0ffff7f", "no", "mov qword ptr [rsp + 0x7ffffff0], rax"},
	{"4889442408", "no", "mov qword ptr [rsp + 0x8], rax, of 1 byte"},
	{"48890424", "no", "mov qword ptr [rsp], rax"},
	{"4889840410000000", "no", "mov qword ptr [rsp + rax + 0x10], rax"},
	{"488d842410000000", "no", "lea rax, [rsp + 0x10]"},
	{"4889c4", "no", "mov rsp, rax"},
	{"4883c408", "no", "add rsp, 0x8"},
	{"4883ec20", "no", "sub rsp, 0x20"},
	{"488d6008", "no", "lea rsp, [rax + 0x8]"},
	{"bc01000000", "no", "mov esp, 0x1"},
	{"0fcc", "no", "bswap esp"},
	{"4894", "no", "xchg rax, rsp"},
	{"50", "no", "push rax"},
	{"58", "no", "pop rax"},
	{"c9", "no", "leave"},
	{"c3", "no", "ret"},
	{"4889c5", "no", "mov rbp, rax"},
	{"488b4508", "no", "mov rax, qword ptr [rbp + 0x8]"},
	{"488b0428", "no", "mov rax, qword ptr [rax + rbp]"},
	{"4989c6", "no", "mov r14, rax"},
	{"4c89f0", "no", "mov rax, r14"},
	{"498b4610", "no", "mov rax, qword ptr [r14 + 0x10]"},
	{"4989c7", "no", "mov r15, rax"},
	{"4531ff", "no", "xor r15d, r15d"},
	{"66450fefff", "no", "pxor xmm15, xmm15"},
	{"c57deff9", "no", "vpxor ymm15, ymm0, ymm1"},
	{"498b442408", "ok", "mov rax, qword ptr [r12 + 0x8]"},
	{"488907", "store", "mov qword ptr [rdi], rax"},
	{"48f7f1", "ok", "div rcx"},
	{"f7f9", "ok", "idiv ecx"},
	{"4899", "ok", "cqo"},
}

// What forgeWordOK must say of each arm64 instruction: "ok", "store", "whole"
// for one only a whole function has, or "no".
var words = []struct {
	word       uint32
	want, what string
}{
	// Accesses to the frame come as items, never as words.
	{0xf94007e0, "no", "ldr x0, [sp, #8]"},
	{0xf90003e0, "no", "str x0, [sp]"},
	{0xa9bf07e0, "no", "stp x0, x1, [sp, #-16]!"},
	{0xfd4007e0, "no", "ldr d0, [sp, #8]"},
	{0x9100001f, "no", "mov sp, x0"},
	{0x910043ff, "no", "add sp, sp, #16"},
	{0xd10043ff, "no", "sub sp, sp, #16"},
	{0x910043e0, "no", "add x0, sp, #16"},
	{0x8b2063ff, "no", "add sp, sp, x0"},
	// The registers Go reserves.
	{0xaa0003fc, "no", "mov x28, x0"},
	{0xf940001c, "no", "ldr x28, [x0]"},
	{0xaa0003f2, "no", "mov x18, x0"},
	{0x9100041a, "no", "add x26, x0, #1"},
	{0x8b01001b, "no", "add x27, x0, x1"},
	{0xa940781d, "no", "ldp x29, x30, [x0]"},
	{0xaa0003fe, "no", "mov x30, x0"},
	{0x9e66001c, "no", "fmov x28, d0"},
	{0x9e78001c, "no", "fcvtzs x28, d0"},
	{0x4e083c1c, "no", "mov x28, v0.d[0]"},
	{0xf8408780, "no", "ldr x0, [x28], #8"},
	// Not even to read them, wherever an instruction has a source.
	{0xaa1c03e0, "no", "mov x0, x28"},
	{0x910023a0, "no", "add x0, x29, #8"},
	{0xf9400380, "no", "ldr x0, [x28]"},
	{0xf81f83a0, "no", "stur x0, [x29, #-8]"},
	{0xf900003c, "no", "str x28, [x1]"},
	{0xa9007840, "no", "stp x0, x30, [x2]"},
	{0xf87c6840, "no", "ldr x0, [x2, x28]"},
	{0x3dc003a0, "no", "ldr q0, [x29]"},
	{0x4cdc7820, "no", "ld1.4s { v0 }, [x1], x28"},
	{0x9b027020, "no", "madd x0, x1, x2, x28"},
	{0xdac01380, "no", "clz x0, x28"},
	{0x93dc0c20, "no", "extr x0, x1, x28, #3"},
	{0xfa5c0040, "no", "ccmp x2, x28, #0, eq"},
	{0x9e670380, "no", "fmov d0, x28"},
	{0x9e6203a0, "no", "scvtf d0, x29"},
	{0x4e080f80, "no", "dup.2d v0, x28"},
	{0x4e081f80, "no", "mov.d v0[0], x28"},
	// The same bits where they are no register.
	{0xfa5c0840, "ok", "ccmp x2, #28, #0, eq"},
	{0xd2870380, "ok", "mov x0, #0x381c"},
	{0x4eb8873c, "ok", "add.4s v28, v25, v24"},
	// What branches, calls, or reaches the system or other threads.
	{0xd61f0000, "no", "br x0"},
	{0xd63f0000, "no", "blr x0"},
	{0xd65f03c0, "no", "ret"},
	{0xd4000001, "no", "svc #0"},
	{0xd4200000, "no", "brk #0"},
	{0x14000000, "no", "b ."},
	{0xb4000000, "no", "cbz x0, ."},
	{0x10000000, "no", "adr x0, ."},
	{0x90000000, "no", "adrp x0, ."},
	{0xd50b7420, "no", "dc zva, x0"},
	{0xd53bd040, "no", "mrs x0, tpidr_el0"},
	{0xd51bd040, "no", "msr tpidr_el0, x0"},
	{0xc85f7c20, "no", "ldxr x0, [x1]"},
	{0xc8007c41, "no", "stxr w0, x1, [x2]"},
	{0xf8200041, "no", "ldadd x0, x1, [x2]"},
	{0xc8a07c41, "no", "cas x0, x1, [x2]"},
	{0x1e63c000, "no", "fcvt h0, d0"},
	{0x1ee22820, "no", "fadd h0, h1, h2"},
	// What Forge's code has.
	{0xf8408420, "ok", "ldr x0, [x1], #8"},
	{0xf9000020, "store", "str x0, [x1]"},
	{0xad010440, "store", "stp q0, q1, [x2, #32]"},
	{0x9ac20820, "ok", "udiv x0, x1, x2"},
	{0x9b020c20, "ok", "madd x0, x1, x2, x3"},
	{0x4ea28420, "ok", "add v0.4s, v1.4s, v2.4s"},
	{0xd503201f, "ok", "nop"},
	{0x1e622820, "whole", "fadd d0, d1, d2"},
	{0x1f020c20, "whole", "fmadd s0, s1, s2, s3"},
	{0x9e780020, "whole", "fcvtzs x0, d1"},
	{0x9e620020, "whole", "scvtf d0, x1"},
	{0x1e612000, "whole", "fcmp d0, d1"},
	{0x1e620c20, "whole", "fcsel d0, d1, d2, eq"},
	{0x1e6e1000, "whole", "fmov d0, #1.0"},
}

// Of an instruction with an operand in the frame, the place of its
// displacement, which the compiler changes.
var places = []struct {
	hex  string
	at   int
	want bool
}{
	{"488b842430000000", 4, true},
	{"0f11842430000000", 4, true},
	{"c5fc11842420000000", 5, true},
	{"488b842430000000", 3, false},
	{"488b842430000000", 5, false},
	{"488b842440000000", 4, false},
	// mov qword ptr [rdi], 0x24840030: the bytes are its immediate.
	{"48c70784240000", 4, false},
	{"4881848424000000", 4, false},
	{"488907", 0, false},
}

// What the compiler knows of the items of an answer, for forgeUppersLeft.
type ForgeItem struct {
	Kind, Cond uint8
	Bytes      []byte
	Target     int
}

const (
	ForgeBytes = iota
	ForgeFrame
	ForgeRet
	ForgeCalls
	ForgeJ
)

// Whether a way through code returns with the upper halves of the 256-bit
// registers in use. "j 4 2" jumps to item 2 on condition 4, 16 being always.
var returns = []struct {
	code string
	want bool
}{
	{"660ffec1 ret", false},
	{"c5f9fec1 ret", false}, // vpaddd xmm0, xmm0, xmm1
	{"c5fdfec1 ret", true},  // vpaddd ymm0, ymm0, ymm1
	{"c5fdfec1 c5f877 ret", false},
	{"c5f877 c5fdfec1 ret", true},
	{"c4e27d58c1 ret", true},  // vpbroadcastd ymm0, xmm1
	{"c5fdd7c0 ret", false},   // vpmovmskb eax, ymm0
	{"c4e27d17c0 ret", false}, // vptest ymm0, ymm0
	{"c4e3fbf0c105 ret", false},
	// One way clears them, the other does not.
	{"c5fdfec1 j:4:3 c5f877 ret", true},
	{"c5fdfec1 j:4:4 c5f877 ret c5f877 ret", false},
	{"j:4:2 ret c5fdfec1 j:16:1", true},
	// A loop that uses them, and clears them after.
	{"c5fdfec1 j:5:0 c5f877 ret", false},
}

func main() {
	wrong := 0
	say := func(stores, ok bool) string {
		switch {
		case ok && stores:
			return "store"
		case ok:
			return "ok"
		}
		return "no"
	}
	check := func(code any, what, got, want string) {
		if got != want {
			fmt.Printf("%x (%s): %s, not %s\n", code, what, got, want)
			wrong++
		}
	}
	bytes := func(s string) []byte {
		b, err := hex.DecodeString(s)
		if err != nil {
			panic(err)
		}
		return b
	}
	for _, c := range cases {
		inst := bytes(c.hex)
		check(inst, c.what, say(forgeBytesOK(inst, -1, false)), c.want)
	}
	for _, c := range framed {
		inst := bytes(c.hex)
		check(inst, c.what, say(forgeBytesOK(inst, 64, true)), c.want)
		// A kernel has no frame, and divides nothing.
		if c.want == "ok" && c.hex != "498b442408" && c.hex != "4899" {
			check(inst, c.what+" in a kernel", say(forgeBytesOK(inst, -1, false)), "no")
		}
	}
	for _, c := range words {
		kernel, whole := c.want, c.want
		if c.want == "whole" {
			kernel, whole = "no", "ok"
		}
		check(c.word, c.what, say(forgeWordOK(c.word, false)), kernel)
		check(c.word, c.what+" in a whole function", say(forgeWordOK(c.word, true)), whole)
	}
	for _, c := range places {
		got := fmt.Sprint(forgeFrameOK(bytes(c.hex), c.at, 64, true))
		check(c.hex, fmt.Sprint("displacement at ", c.at), got, fmt.Sprint(c.want))
	}
	for _, c := range returns {
		var items []ForgeItem
		for _, s := range strings.Fields(c.code) {
			it := ForgeItem{Kind: ForgeRet}
			if jump, ok := strings.CutPrefix(s, "j:"); ok {
				it.Kind = ForgeJ
				fmt.Sscanf(jump, "%d:%d", &it.Cond, &it.Target)
			} else if s != "ret" {
				it = ForgeItem{Kind: ForgeBytes, Bytes: bytes(s)}
			}
			items = append(items, it)
		}
		check([]byte(nil), c.code+" returns with upper halves in use", fmt.Sprint(forgeUppersLeft(items)), fmt.Sprint(c.want))
	}
	if wrong > 0 {
		os.Exit(1)
	}
	fmt.Println(len(cases)+len(framed)+len(words)+len(places)+len(returns), "instructions")
}
