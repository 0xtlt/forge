//! The inline assembly Forge accepts, with the exact operands it needs.
//!
//! * an empty template without operands (or with immediate-only `"n"` marker
//!   operands, such as Swift's trap-site differentiators): nothing, or with a
//!   `memory` clobber a compiler barrier, lowered to a (stronger) sequentially
//!   consistent fence;
//! * an empty template with one output tied to its input (a "value
//!   barrier"): a round trip through a volatile stack slot, which hides the
//!   value from the optimizer;
//! * an empty template with one register input and a `memory` clobber
//!   (`"", "r,~{memory}"`, such as Blood's `std.mem.volatile_zero` DSE barrier):
//!   a volatile store of the input to a stack slot followed by a sequentially
//!   consistent fence, keeping the input live and ordering preceding writes;
//! * layout directives and `nop` without operands: nothing;
//! * `mov fp, fp`, which Swift and Objective-C put after a call to tell the
//!   Objective-C runtime that the caller takes the object it returns: nothing.
//!   Without it the runtime autoreleases the object, and the caller's
//!   `objc_retainAutoreleasedReturnValue` retains it;
//! * AArch64 bit reversal, CRC updates and high-lane polynomial multiply;
//! * a system call of 64-bit Linux, its operands named by their registers;
//! * the x86-64 instructions of [`FIXED_X86_64`], which only have operands in
//!   registers of their own;
//! * an x86-64 comparison and the conditional move that uses it. C has them in
//!   assembly to be sure that they do not become a branch: cryptography, whose
//!   time must not tell what is compared, and choices that no processor
//!   predicts. A `select` could become one, so this is an operation of its own
//!   ([`CompareMove`](forge_ir::x86_intrinsic::X86IntrinsicKind::CompareMove)),
//!   the same two instructions with the registers left to choose.
//!
//! And two that Zig's `std.debug` is made of, word for word: every program
//! with a panic handler that prints a stack trace has them.
//!
//! * the registers stored in an array, where a stack walk starts
//!   (`cpu_context.Native.current`);
//! * the pointer authentication code taken off a return address
//!   (`stripInstructionPtrAuthCode`).

use forge_ir::a64_intrinsic::{A64_ASM_PREFIX, A64_SAVE_REGISTERS, A64_SYSCALL, XPACLRI};
use forge_ir::x86_intrinsic::{X86_ASM_PREFIX, X86_COMPARE_MOVE_PREFIX};
use forge_ir::{AtomicOrdering, IntCC, MemFlags};

use super::error::{LResult, ReasonKind, unsupported};
use super::func::{Fx, LV};
use super::target::Arch;
use super::ty::{Sc, sc_of};
use crate::ast::{CallArg, Constant, InlineAsm, Operand, Type};

/// What an accepted template does.
#[derive(Debug, PartialEq, Eq)]
enum Shape {
    /// No operands, or immediate-only `"n"` markers with an empty template; `barrier`: a `memory` clobber.
    Nothing { barrier: bool, immediates: usize },
    /// `=r,0` or AArch64 `=w,0`: returns its argument.
    Identity { barrier: bool, simd: bool },
    /// `"", "r,~{memory}"`: observes one register input across a memory barrier.
    Observe,
    /// An AArch64 rbit of this width, without side effects.
    ReverseBits(u32),
    /// A pure PMULL2 consumes the high halves of two vector registers.
    PmullHigh,
    /// The data register precedes the tied input in LLVM's call arguments.
    Crc { wide: bool },
    /// Stores all general registers and the program counter at its argument.
    SaveRegisters(Arch),
    /// Its argument without the authentication code (AArch64).
    StripAuthCode,
    /// The kernel's answer to a call: its number, then its arguments.
    SystemCall(Arch),
    /// An instruction of [`FIXED_X86_64`]: its code, the registers of the results and those
    /// of the arguments, and those it changes besides.
    Fixed { code: &'static str, outputs: Vec<u8>, inputs: Vec<u8>, clobbers: Vec<u8> },
    /// The third argument if the second one compares so to the first, or the last one.
    CompareMove(IntCC),
}

/// Instructions with operands in registers of their own, their machine code and the
/// registers they write.
const FIXED_X86_64: [(&str, &str, &[u8]); 4] =
    [("cpuid", "0fa2", &[0, 1, 2, 3]), ("xgetbv", "0f01d0", &[0, 2]), ("rdtsc", "0f31", &[0, 2]), ("rdtscp", "0f01f9", &[0, 1, 2])];
/// `cpuid` in the `<cpuid.h>` of Clang, which returns rbx in another register.
const CPUID_X86_64: &str = "xchgq %rbx,${1:q}
cpuid
xchgq %rbx,${1:q}";

/// Where Linux takes the number and the arguments of a system call.
const SYSCALL_X86_64: [&str; 7] = ["{rax}", "{rdi}", "{rsi}", "{rdx}", "{r10}", "{r8}", "{r9}"];
const SYSCALL_AARCH64: [&str; 7] = ["{x8}", "{x0}", "{x1}", "{x2}", "{x3}", "{x4}", "{x5}"];
/// `syscall`, its result in rax and what it takes in those registers, with rcx
/// and r11 changed.
const SYSCALL_X86_64_CODE: &str = "0f05_oq0";
const SYSCALL_X86_64_INPUTS: [&str; 7] = ["_iq0", "_iq7", "_iq6", "_iq2", "_iq10", "_iq8", "_iq9"];
const SYSCALL_X86_64_CLOBBERS: &str = "_kg1_kg11";

/// `cpu_context.X86_64.current`, and its machine code.
const SAVE_X86_64: &str = "movq %rax, 0x00(%rdi)
movq %rdx, 0x08(%rdi)
movq %rcx, 0x10(%rdi)
movq %rbx, 0x18(%rdi)
movq %rsi, 0x20(%rdi)
movq %rdi, 0x28(%rdi)
movq %rbp, 0x30(%rdi)
movq %rsp, 0x38(%rdi)
movq %r8, 0x40(%rdi)
movq %r9, 0x48(%rdi)
movq %r10, 0x50(%rdi)
movq %r11, 0x58(%rdi)
movq %r12, 0x60(%rdi)
movq %r13, 0x68(%rdi)
movq %r14, 0x70(%rdi)
movq %r15, 0x78(%rdi)
leaq (%rip), %rax
movq %rax, 0x80(%rdi)";
const SAVE_X86_64_CODE: &str = "4889074889570848894f1048895f184889772048897f2848896f3048896738\
    4c8947404c894f484c8957504c895f584c8967604c896f684c8977704c897f78488d050000000048898780000000";

/// `cpu_context.Aarch64.current`.
const SAVE_AARCH64: &str = "stp x0, x1, [x0, #0x000]
stp x2, x3, [x0, #0x010]
stp x4, x5, [x0, #0x020]
stp x6, x7, [x0, #0x030]
stp x8, x9, [x0, #0x040]
stp x10, x11, [x0, #0x050]
stp x12, x13, [x0, #0x060]
stp x14, x15, [x0, #0x070]
stp x16, x17, [x0, #0x080]
stp x18, x19, [x0, #0x090]
stp x20, x21, [x0, #0x0a0]
stp x22, x23, [x0, #0x0b0]
stp x24, x25, [x0, #0x0c0]
stp x26, x27, [x0, #0x0d0]
stp x28, x29, [x0, #0x0e0]
str x30, [x0, #0x0f0]
mov x1, sp
str x1, [x0, #0x0f8]
adr x1, .
str x1, [x0, #0x100]";

/// `xpaclri` on x15, with x30 saved around it.
const STRIP_AUTH_CODE: &str = "mov x16, x30
mov x30, x15
hint 0x07
mov x15, x30
mov x30, x16";

/// True if `template` is the statements of `lines`, whatever the spaces.
fn says(template: &str, lines: &str) -> bool {
    let text = template.replace("\\0A", "\n").replace("\\09", "\t");
    let mut want = lines.lines();
    text.trim().lines().all(|l| want.next().is_some_and(|w| l.split_whitespace().eq(w.split(' ')))) && want.next().is_none()
}

/// The number of the register a constraint or a clobber names (`{ax}`).
fn fixed_x86_64(name: &str) -> Option<u8> {
    let name = name.strip_prefix('{')?.strip_suffix('}')?;
    let name = name.strip_prefix(['r', 'e']).unwrap_or(name);
    ["ax", "cx", "dx", "bx"].iter().position(|n| *n == name).map(|n| n as u8)
}

/// An instruction of [`FIXED_X86_64`] with these operands.
fn fixed_instruction(template: &str, operands: &[&str]) -> Option<Shape> {
    let swapped = says(template, CPUID_X86_64) && operands.get(1) == Some(&"=r");
    let (_, code, writes) = FIXED_X86_64.iter().find(|(name, ..)| if swapped { *name == "cpuid" } else { says(template, name) })?;
    let (mut outputs, mut inputs, mut clobbers) = (Vec::new(), Vec::new(), writes.to_vec());
    for (at, c) in operands.iter().enumerate() {
        if let Some(name) = c.strip_prefix('=') {
            let output = if swapped && at == 1 { 3 } else { fixed_x86_64(name)? };
            // (A register the instruction does not write, and one with two results.)
            let left = clobbers.iter().position(|r| *r == output)?;
            clobbers.remove(left);
            outputs.push(output);
        } else if let Some(name) = c.strip_prefix('~') {
            let clobber = fixed_x86_64(name)?;
            if !writes.contains(&clobber) {
                clobbers.push(clobber);
            }
        } else {
            let input = match c.parse::<usize>() {
                Ok(tied) if !(swapped && tied == 1) => *outputs.get(tied)?,
                _ => fixed_x86_64(c)?,
            };
            if inputs.contains(&input) || (swapped && input == 3) {
                return None;
            }
            inputs.push(input);
        }
    }
    Some(Shape::Fixed { code, outputs, inputs, clobbers })
}

/// The condition of `cmp $1, $2; cmovcc $3, $0`.
fn compare_move(template: &str) -> Option<IntCC> {
    let text = template.replace("\\0A", "\n").replace("\\09", "\t");
    let op = text.split(['\n', ';']).nth(1)?.split_whitespace().next()?;
    let cc = match op.strip_prefix("cmov")? {
        "a" => IntCC::Ugt,
        "ae" => IntCC::Uge,
        "b" => IntCC::Ult,
        "be" => IntCC::Ule,
        "g" => IntCC::Sgt,
        "ge" => IntCC::Sge,
        "l" => IntCC::Slt,
        "le" => IntCC::Sle,
        "e" => IntCC::Eq,
        "ne" => IntCC::Ne,
        _ => return None,
    };
    says(&text.replace(';', "\n"), &format!("cmp $1, $2\n{op} $3, $0")).then_some(cc)
}

/// True if the template only aligns code or executes `nop`s (`mov fp, fp` is
/// one).
fn is_layout_only(template: &str) -> bool {
    let text = template.replace("\\0A", "\n").replace("\\09", "\t").replace("\\0a", "\n");
    text.split(['\n', ';']).all(|stmt| {
        let stmt = stmt.split("//").next().unwrap_or("");
        let mut words = stmt.trim().splitn(2, [' ', '\t']);
        let op = words.next().unwrap_or("");
        let args = words.next().unwrap_or("").trim();
        match op {
            "" => true,
            "nop" => args.is_empty(),
            "mov" => args == "fp, fp",
            ".p2align" | ".balign" | ".align" => {
                !args.is_empty() && args.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b',' | b' '))
            }
            _ => false,
        }
    })
}

/// Whether `inputs` are the number and the first arguments of a system call.
fn takes(inputs: &[&str], registers: &[&str; 7]) -> bool {
    !inputs.is_empty() && registers.starts_with(inputs)
}

/// Linux can discard SVE state on entry to the kernel. Forge allocates
/// no predicate registers. The backend treats all V registers (the low
/// 128 bits of Z) as clobbered across a system call.
fn aarch64_syscall(operands: &[&str]) -> bool {
    let n = operands.iter().take_while(|c| !c.starts_with('~')).count();
    takes(&operands[..n], &SYSCALL_AARCH64) && operands[n..].iter().all(|c| {
        let Some(reg) = c.strip_prefix("~{").and_then(|r| r.strip_suffix('}')) else { return false };
        let (limit, index) = match reg.as_bytes() {
            [b'p', ..] => (16, &reg[1..]),
            [b'z', ..] => (32, &reg[1..]),
            _ => return false,
        };
        index.parse::<u8>().is_ok_and(|i| i < limit)
    })
}

fn classify(asm: &InlineAsm<'_>) -> Option<Shape> {
    if asm.unwind {
        return None;
    }
    let mut barrier = false;
    let mut operands = Vec::new();
    for c in asm.constraints.split(',').filter(|c| !c.is_empty()) {
        match c {
            "~{memory}" => barrier = true,
            // Flags carry nothing across an LLVM instruction, and the
            // templates accepted here do not touch them.
            "~{cc}" | "~{dirflag}" | "~{fpsr}" | "~{flags}" => {}
            c => operands.push(c),
        }
    }
    match operands[..] {
        [] if is_layout_only(asm.template) => Some(Shape::Nothing { barrier, immediates: 0 }),
        ref inputs if !inputs.is_empty() && inputs.iter().all(|c| *c == "n") && asm.template.trim().is_empty() => {
            Some(Shape::Nothing { barrier, immediates: inputs.len() })
        }
        [reg @ ("=r" | "=w"), "0"] if asm.template.trim().is_empty() => {
            Some(Shape::Identity { barrier, simd: reg == "=w" })
        }
        ["r"] if barrier && asm.template.trim().is_empty() => Some(Shape::Observe),
        ["=r", "r" | "0"] if !barrier && !asm.has_side_effects && !asm.align_stack && !asm.inteldialect => {
            if says(asm.template, "rbit ${0:w}, ${1:w}") {
                Some(Shape::ReverseBits(32))
            } else if says(asm.template, "rbit $0, $1") || says(asm.template, "rbit ${0:x}, ${1:x}") {
                Some(Shape::ReverseBits(64))
            } else {
                None
            }
        }
        ["=w", "w", "w"]
            if !barrier
                && !asm.has_side_effects
                && !asm.align_stack
                && !asm.inteldialect
                && says(asm.template, "pmull2 $0.1q, $1.2d, $2.2d") =>
        {
            Some(Shape::PmullHigh)
        }
        ["=r", "r", "0"] if !barrier && !asm.align_stack && !asm.inteldialect => {
            let op = asm.template.split_whitespace().next()?;
            let wide = op.ends_with('x');
            let suffix = if wide { "${0:w}, ${0:w}, ${1:x}" } else { "${0:w}, ${0:w}, ${1:w}" };
            (op.starts_with("crc32") && says(asm.template, &format!("{op} {suffix}"))).then_some(Shape::Crc { wide })
        }
        ["{x0}", "~{x1}"] if barrier && says(asm.template, SAVE_AARCH64) => Some(Shape::SaveRegisters(Arch::AArch64)),
        ["{rdi}", "~{rax}"] if barrier && says(asm.template, SAVE_X86_64) => Some(Shape::SaveRegisters(Arch::X86_64)),
        // (Zig says so of the memory for every call.)
        ["={rax}", ref inputs @ .., "~{rcx}", "~{r11}"] if barrier && asm.template.trim() == "syscall" && takes(inputs, &SYSCALL_X86_64) => {
            Some(Shape::SystemCall(Arch::X86_64))
        }
        ["={x0}", ref inputs @ ..] if barrier && asm.template.trim() == "svc #0" && aarch64_syscall(inputs) => {
            Some(Shape::SystemCall(Arch::AArch64))
        }
        ["=r", "r", "r", "r", "0"] if !barrier && !asm.align_stack && !asm.inteldialect => compare_move(asm.template).map(Shape::CompareMove),
        [_, ..] if !asm.align_stack && !asm.inteldialect && FIXED_X86_64.iter().any(|(name, ..)| asm.template.contains(name)) => {
            fixed_instruction(asm.template, &operands)
        }
        ["={x15}", "{x15}", "~{x16}"] if !barrier && says(asm.template, STRIP_AUTH_CODE) => Some(Shape::StripAuthCode),
        _ => None,
    }
}

pub(crate) fn lower<'a>(
    fx: &mut Fx<'_, '_, 'a>,
    asm: &InlineAsm<'a>,
    ret_ty: &Type<'a>,
    args: &[CallArg<'a>],
) -> LResult<Option<LV>> {
    let refuse = || {
        let t: String = asm.template.chars().take(60).collect();
        unsupported(ReasonKind::InlineAsm, format!("\"{t}\", \"{}\"", asm.constraints))
    };
    match classify(asm) {
        Some(Shape::Nothing { barrier, immediates })
            if args.len() == immediates
                && ret_ty.is_void()
                && args.iter().all(|a| {
                    matches!(a.ty, Type::Int(_))
                        && matches!(
                            a.val,
                            Operand::Const(
                                Constant::Int(_) | Constant::Bool(_) | Constant::ZeroInitializer | Constant::Undef | Constant::Poison
                            )
                        )
                }) =>
        {
            if barrier {
                fx.b.fence(AtomicOrdering::SeqCst);
            }
            Ok(None)
        }
        Some(Shape::Identity { barrier, simd }) if args.len() == 1 && args[0].ty == *ret_ty => {
            let sc = match (simd, sc_of(ret_ty)?) {
                (false, Some(sc @ (Sc::Int(8 | 16 | 32 | 64) | Sc::Ptr))) => sc,
                (true, Some(sc @ (Sc::Float | Sc::Double | Sc::Vec { .. })))
                    if fx.cx.target.arch == Arch::AArch64 && matches!(sc.store_bytes(), 4 | 8 | 16) => sc,
                _ => return refuse(),
            };
            let v = fx.val(ret_ty, &args[0].val)?;
            if barrier {
                fx.b.fence(AtomicOrdering::SeqCst);
            }
            // The IR keeps the low lanes of short vectors in a full SIMD register.
            let size = if matches!(sc, Sc::Vec { .. }) { 16 } else { sc.store_bytes() };
            let slot = fx.b.func.create_stack_slot(size, size);
            let p = fx.b.stack_addr(slot, 0);
            let flags = MemFlags(MemFlags::ALIGNED.0 | MemFlags::VOLATILE.0);
            fx.b.store(flags, v, p, 0);
            Ok(Some(LV::S(fx.b.load(sc.ty(), flags, p, 0))))
        }
        Some(Shape::Observe) if ret_ty.is_void() && args.len() == 1 => {
            let Some(sc @ (Sc::Int(8 | 16 | 32 | 64) | Sc::Ptr)) = sc_of(&args[0].ty)? else {
                return refuse();
            };
            let v = fx.val(&args[0].ty, &args[0].val)?;
            let size = sc.store_bytes();
            let slot = fx.b.func.create_stack_slot(size, size);
            let p = fx.b.stack_addr(slot, 0);
            let flags = MemFlags(MemFlags::ALIGNED.0 | MemFlags::VOLATILE.0);
            fx.b.store(flags, v, p, 0);
            fx.b.fence(AtomicOrdering::SeqCst);
            Ok(None)
        }
        Some(Shape::ReverseBits(bits))
            if fx.cx.target.arch == Arch::AArch64 && args.len() == 1 && *ret_ty == Type::Int(bits) && args[0].ty == *ret_ty =>
        {
            let v = fx.val(ret_ty, &args[0].val)?;
            Ok(Some(LV::S(fx.b.unary(forge_ir::UnaryOp::Bitrev, fx.b.ty(v), v))))
        }
        Some(Shape::PmullHigh)
            if fx.cx.target.arch == Arch::AArch64
                && args.len() == 2
                && [ret_ty, &args[0].ty, &args[1].ty].iter().all(|ty| {
                    sc_of(ty).ok().flatten().and_then(Sc::vec_bits) == Some(128)
                }) =>
        {
            // The input lane types can differ. The instruction reads
            // bits 127:64 of each register, independent of those types.
            let a = fx.val(&args[0].ty, &args[0].val)?;
            let b = fx.val(&args[1].ty, &args[1].val)?;
            let x = fx.b.extract_lane(forge_ir::VecShape::I64x2, a, 1);
            let y = fx.b.extract_lane(forge_ir::VecShape::I64x2, b, 1);
            Ok(Some(LV::S(fx.pseudo("__forge_a64_pmull64", &[x, y], forge_ir::Type::V128))))
        }
        Some(Shape::Crc { wide })
            if fx.cx.target.arch == Arch::AArch64
                && args.len() == 2
                && matches!(ret_ty, Type::Int(32 | 64))
                && args[1].ty == *ret_ty
                && args[0].ty == Type::Int(if wide { 64 } else { 32 }) =>
        {
            let op = asm.template.split_whitespace().next().unwrap();
            let acc = fx.val(ret_ty, &args[1].val)?;
            let data = fx.val(&args[0].ty, &args[0].val)?;
            let ty = fx.b.ty(acc);
            if let Some(name) = forge_ir::a64_intrinsic::crc_asm(op, ty, fx.b.ty(data)) {
                return Ok(Some(LV::S(fx.pseudo(&name, &[acc, data], ty))));
            }
            refuse()
        }
        Some(Shape::SaveRegisters(arch)) if arch == fx.cx.target.arch && args.len() == 1 && args[0].ty.is_ptr() && ret_ty.is_void() => {
            let to = fx.val(&args[0].ty, &args[0].val)?;
            let name = match arch {
                Arch::AArch64 => A64_SAVE_REGISTERS.to_string(),
                // The address in rdi (register 7), rax (0) clobbered.
                Arch::X86_64 => format!("{X86_ASM_PREFIX}{SAVE_X86_64_CODE}_iq7_kg0"),
            };
            fx.pseudo_call(&name, &[to], &[]);
            Ok(None)
        }
        Some(Shape::StripAuthCode) if fx.cx.target.arch == Arch::AArch64 && args.len() == 1 && *ret_ty == Type::Int(64) && args[0].ty == *ret_ty => {
            let v = fx.val(ret_ty, &args[0].val)?;
            let name = format!("{A64_ASM_PREFIX}{XPACLRI:08x}_Dn_ll");
            Ok(Some(LV::S(fx.pseudo(&name, &[v], forge_ir::Type::I64))))
        }
        Some(Shape::SystemCall(arch))
            if arch == fx.cx.target.arch
                && fx.cx.target.elf()
                && *ret_ty == Type::Int(64)
                && (1..=7).contains(&args.len())
                && args.iter().all(|a| a.ty == *ret_ty) =>
        {
            let vals = args.iter().map(|a| fx.val(&a.ty, &a.val)).collect::<LResult<Vec<_>>>()?;
            let name = match arch {
                Arch::AArch64 => A64_SYSCALL.to_string(),
                Arch::X86_64 => {
                    let inputs = SYSCALL_X86_64_INPUTS[..vals.len()].concat();
                    format!("{X86_ASM_PREFIX}{SYSCALL_X86_64_CODE}{inputs}{SYSCALL_X86_64_CLOBBERS}")
                }
            };
            Ok(Some(LV::S(fx.pseudo(&name, &vals, forge_ir::Type::I64))))
        }
        Some(Shape::Fixed { code, outputs, inputs, clobbers }) if fx.cx.target.arch == Arch::X86_64 && args.len() == inputs.len() => {
            let one = std::slice::from_ref(ret_ty);
            let results = match ret_ty {
                Type::Void => &[],
                Type::Struct { packed: false, fields } => &fields[..],
                _ => one,
            };
            let word = |ty: &Type<'_>| matches!(ty, Type::Int(32 | 64));
            if results.len() != outputs.len() || !results.iter().chain(args.iter().map(|a| &a.ty)).all(word) {
                return refuse();
            }
            let bits = |ty: &Type<'_>| if *ty == Type::Int(32) { 32 } else { 64 };
            let mut vals = Vec::with_capacity(args.len());
            for a in args {
                let v = fx.val(&a.ty, &a.val)?;
                vals.push(fx.int_resize(v, bits(&a.ty), 64, false));
            }
            let mut name = format!("{X86_ASM_PREFIX}{code}");
            for (token, registers) in [("oq", &outputs), ("iq", &inputs), ("kg", &clobbers)] {
                name.extend(registers.iter().map(|r| format!("_{token}{r}")));
            }
            let call = fx.pseudo_call(&name, &vals, &vec![forge_ir::Type::I64; outputs.len()]);
            let mut values = Vec::with_capacity(outputs.len());
            for (i, ty) in results.iter().enumerate() {
                let v = fx.b.func.result(call, i);
                values.push(fx.int_resize(v, 64, bits(ty), false));
            }
            Ok(match ret_ty {
                Type::Void => None,
                Type::Struct { .. } => Some(LV::Agg(values.into())),
                _ => Some(LV::S(values[0])),
            })
        }
        Some(Shape::CompareMove(cc))
            if fx.cx.target.arch == Arch::X86_64
                && args.len() == 4
                && [(&args[0].ty, &args[1].ty), (&args[2].ty, ret_ty), (&args[3].ty, ret_ty)].iter().all(|(a, b)| a == b)
                && [&args[0].ty, ret_ty].iter().all(|ty| matches!(ty, Type::Int(32 | 64) | Type::Ptr(0))) =>
        {
            let mut vals = [None; 4];
            for (v, a) in vals.iter_mut().zip(args) {
                *v = Some(fx.val(&a.ty, &a.val)?);
            }
            let [Some(first), Some(second), Some(moved), Some(kept)] = vals else { return refuse() };
            let [compared, chosen] = [first, moved].map(|v| fx.b.ty(v));
            let name = format!("{X86_COMPARE_MOVE_PREFIX}{}_{}_{}", compared.bits(), chosen.bits(), cc as u8);
            Ok(Some(LV::S(fx.pseudo(&name, &[second, first, moved, kept], chosen))))
        }
        _ => refuse(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asm<'a>(template: &'a str, constraints: &'a str) -> InlineAsm<'a> {
        InlineAsm { has_side_effects: true, align_stack: false, inteldialect: false, unwind: false, template, constraints }
    }

    #[test]
    fn accepted_shapes() {
        let barrier = classify(&asm("", "~{memory},~{dirflag},~{fpsr},~{flags}"));
        assert_eq!(barrier, Some(Shape::Nothing { barrier: true, immediates: 0 }));
        assert_eq!(classify(&asm("", "n")), Some(Shape::Nothing { barrier: false, immediates: 1 }));
        assert_eq!(classify(&asm("", "n,~{memory}")), Some(Shape::Nothing { barrier: true, immediates: 1 }));
        assert_eq!(classify(&asm("", "n,n")), Some(Shape::Nothing { barrier: false, immediates: 2 }));
        assert_eq!(
            classify(&asm("", "=r,0,~{dirflag},~{fpsr},~{flags}")),
            Some(Shape::Identity {
                barrier: false,
                simd: false
            })
        );
        assert_eq!(classify(&asm("", "r,~{memory}")), Some(Shape::Observe));
        assert_eq!(classify(&asm("", "r,~{memory},~{dirflag},~{fpsr},~{flags}")), Some(Shape::Observe));
        assert_eq!(classify(&asm(".p2align 5\\0A\\09nop", "")), Some(Shape::Nothing { barrier: false, immediates: 0 }));
        assert_eq!(classify(&asm(".p2align 4,,15", "~{cc}")), Some(Shape::Nothing { barrier: false, immediates: 0 }));
        let marker = "mov\\09fp, fp\\09\\09// marker for objc_retainAutoreleaseReturnValue";
        assert_eq!(classify(&asm(marker, "")), Some(Shape::Nothing { barrier: false, immediates: 0 }));
    }

    #[test]
    fn what_zig_s_stack_walk_is_made_of() {
        let ir = |s: &str| s.lines().map(|l| format!(" {}", l.replacen(", ", ",  ", 1))).collect::<Vec<_>>().join("\\0A");
        let save = classify(&asm(&ir(SAVE_AARCH64), "{x0},~{memory},~{x1}"));
        assert_eq!(save, Some(Shape::SaveRegisters(Arch::AArch64)));
        let save = classify(&asm(&ir(SAVE_X86_64), "{rdi},~{memory},~{rax},~{dirflag},~{fpsr},~{flags}"));
        assert_eq!(save, Some(Shape::SaveRegisters(Arch::X86_64)));
        assert_eq!(classify(&asm(&ir(STRIP_AUTH_CODE), "={x15},{x15},~{x16}")), Some(Shape::StripAuthCode));
        // Another register, another order, one statement less.
        assert_eq!(classify(&asm(&ir(SAVE_AARCH64), "{x1},~{memory},~{x0}")), None);
        assert_eq!(classify(&asm(&ir(&SAVE_AARCH64.replace("#0x0f8", "#0x0f0")), "{x0},~{memory},~{x1}")), None);
        assert_eq!(classify(&asm(&ir(SAVE_X86_64.rsplit_once('\n').unwrap().0), "{rdi},~{memory},~{rax}")), None);
    }

    #[test]
    fn system_calls() {
        let x86 = |c: &str| classify(&asm("syscall", &format!("{c},~{{memory}},~{{rcx}},~{{r11}},~{{dirflag}},~{{fpsr}},~{{flags}}")));
        assert_eq!(x86("={rax},{rax}"), Some(Shape::SystemCall(Arch::X86_64)));
        assert_eq!(x86("={rax},{rax},{rdi},{rsi},{rdx},{r10},{r8},{r9}"), Some(Shape::SystemCall(Arch::X86_64)));
        assert_eq!(x86("={rax},{rax},{rsi}"), None);
        assert_eq!(x86("={rax}"), None);
        assert_eq!(classify(&asm("syscall", "={rax},{rax},~{memory},~{rcx}")), None);
        assert_eq!(classify(&asm("syscall", "={rax},{rax},~{rcx},~{r11}")), None);
        let arm = |c: &str| classify(&asm("svc #0", c));
        assert_eq!(arm("={x0},{x8},~{memory}"), Some(Shape::SystemCall(Arch::AArch64)));
        assert_eq!(arm("={x0},{x8},{x0},{x1},{x2},{x3},{x4},{x5},~{memory}"), Some(Shape::SystemCall(Arch::AArch64)));
        assert_eq!(arm("={x0},{x8},{x1},~{memory}"), None);
        assert_eq!(arm("={x0},{x8},~{memory},~{x1}"), None);
        assert_eq!(classify(&asm("svc #0x80", "={x0},{x8},~{memory}")), None);
    }

    #[test]
    fn instructions_with_registers_of_their_own() {
        let fixed = |code, outputs: &[u8], inputs: &[u8], clobbers: &[u8]| {
            Some(Shape::Fixed { code, outputs: outputs.into(), inputs: inputs.into(), clobbers: clobbers.into() })
        };
        let flags = "~{dirflag},~{fpsr},~{flags}";
        let of = |t: &str, c: &str| classify(&asm(t, &format!("{c},{flags}")));
        assert_eq!(of("cpuid\\0A\\09", "={ax},={bx},={cx},={dx},0,2"), fixed("0fa2", &[0, 3, 1, 2], &[0, 1], &[]));
        assert_eq!(of("cpuid", "={ax},{ax},~{ebx},~{ecx},~{edx}"), fixed("0fa2", &[0], &[0], &[1, 2, 3]));
        assert_eq!(of("cpuid", "={ax},={bx},={cx},{ax},{cx},~{edx},~{memory}"), fixed("0fa2", &[0, 3, 1], &[0, 1], &[2]));
        // What the instruction changes, said or not.
        assert_eq!(of("cpuid", "={eax},{eax}"), fixed("0fa2", &[0], &[0], &[1, 2, 3]));
        assert_eq!(of("xgetbv", "={ax},={dx},{cx}"), fixed("0f01d0", &[0, 2], &[1], &[]));
        assert_eq!(of("rdtsc", "={ax},={dx}"), fixed("0f31", &[0, 2], &[], &[]));
        assert_eq!(of("rdtscp", "={ax},={dx},~{rcx}"), fixed("0f01f9", &[0, 2], &[], &[1]));
        let swap = "  xchgq  %rbx,${1:q}\\0A  cpuid\\0A  xchgq  %rbx,${1:q}";
        assert_eq!(of(swap, "={ax},=r,={cx},={dx},0,2"), fixed("0fa2", &[0, 3, 1, 2], &[0, 1], &[]));
        for (t, c) in [
            ("cpuid", "={ax},=r,={cx},={dx},0"),
            ("cpuid", "=r,0"),
            ("cpuid", "={ax},={ax},0"),
            ("cpuid", "={ax},0,{ax}"),
            ("cpuid", "={si},{ax}"),
            ("rdtsc", "={ax},={cx}"),
            ("cpuid; hlt", "={ax},0"),
            ("rdtsc", "=*m,={dx}"),
            ("rdtsc", "=&{ax},={dx}"),
            (swap, "={ax},={bx},={cx},={dx},0,2"),
            (swap, "={ax},=r,={cx},={dx},0,1"),
        ] {
            assert_eq!(of(t, c), None, "{t:?} {c:?}");
        }
    }

    #[test]
    fn comparisons_with_a_conditional_move() {
        let of = |t: &str| classify(&asm(t, "=r,r,r,r,0,~{dirflag},~{fpsr},~{flags}"));
        assert_eq!(of("cmp $1, $2\\0Acmova $3, $0\\0A"), Some(Shape::CompareMove(IntCC::Ugt)));
        assert_eq!(of("cmp $1, $2; cmovle $3, $0"), Some(Shape::CompareMove(IntCC::Sle)));
        for t in ["cmp $2, $1\\0Acmova $3, $0", "cmp $1, $2\\0Acmova $0, $3", "cmp $1, $2\\0Acmovp $3, $0", "cmp $1, $2", "test $1, $2\\0Acmove $3, $0"] {
            assert_eq!(of(t), None, "{t:?}");
        }
        assert_eq!(classify(&asm("cmp $1, $2\\0Acmova $3, $0", "=&r,r,r,r,0")), None);
        assert_eq!(classify(&asm("cmp $1, $2\\0Acmova $3, $0", "=r,r,r,r,0,~{memory}")), None);
    }

    #[test]
    fn refused_shapes() {
        for (t, c) in [
            ("pause", "~{memory}"),
            ("nop", "n"),
            ("", "r"),
            ("", "r,r,~{memory}"),
            ("", "=r,r"),
            ("", "={ax},0"),
            ("", "~{rbx}"),
            ("mov $0, $1", "=r,0"),
            (".p2align 4\\0Ahlt", ""),
            (".globl foo", ""),
            ("mov fp, sp", ""),
        ] {
            assert_eq!(classify(&asm(t, c)), None, "{t:?} {c:?}");
        }
    }

    #[test]
    fn observe_barrier_lowers_with_volatile_store_and_fence() {
        use forge_ir::InstData;

        let ir = r#"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
define void @wipe(ptr %p) {
  call void asm sideeffect "", "r,~{memory}"(ptr nocapture %p) nounwind
  ret void
}
"#;
        let module = crate::parse_module(ir).unwrap();
        let lowered = crate::lower::lower_module(&module, &crate::LowerOptions::default()).unwrap();
        let body = lowered.module.defined_funcs().next().unwrap().1;
        let mut saw_volatile_store = false;
        let mut saw_fence = false;
        for (_, inst) in body.layout_insts() {
            match body.inst(inst) {
                InstData::Store { flags, .. } if flags.0 & MemFlags::VOLATILE.0 != 0 => {
                    saw_volatile_store = true;
                }
                InstData::Fence {
                    order: AtomicOrdering::SeqCst,
                    ..
                } => saw_fence = true,
                _ => {}
            }
        }
        assert!(saw_volatile_store && saw_fence);

        // Non-scalar/float inputs and non-void returns remain refused.
        let bad_float = ir
            .replace("ptr %p", "double %p")
            .replace("ptr nocapture %p", "double %p");
        let parsed = crate::parse_module(&bad_float).unwrap();
        assert!(crate::lower::lower_module(&parsed, &crate::LowerOptions::default()).is_err());
    }
}
