//! AMD64 argument classification. Win64 allocates the first four arguments by
//! position (RCX/RDX/R8/R9, or XMM0–3 for scalar floats) and reserves 32 bytes
//! of home space. A `v128` argument is passed by reference in its position's
//! integer register or stack slot.
//! rustc passes 1-, 2-, 4- and 8-byte C aggregates as integers, and larger
//! or odd-sized aggregates and C i128 arguments by reference.
//!
//! System V (Linux, macOS, BSDs):
//!
//! * Integer/pointer arguments in rdi, rsi, rdx, rcx, r8, r9; floats and
//!   vectors in xmm0-xmm7 (`ymm` for a `v256`, `zmm` for a `v512`); the
//!   rest on the stack in 8-byte slots (16-byte aligned 16-byte slots for
//!   `i128` and `v128`, 32 and 64 bytes aligned to their size for `v256`
//!   and `v512`). An anonymous variadic `v512` is an ABI error.
//!
//! Win64 passes every vector by reference, returns one in `xmm0` (`ymm0`,
//! `zmm0`), and keeps only the low 128 bits of `xmm6`-`xmm15` across calls.
//! * `ArgPurpose::StructReturn` is an ordinary first integer argument; the
//!   callee also returns the pointer in rax.
//! * `ArgPurpose::SwiftSelf` goes in r13 and `ArgPurpose::SwiftError` in r12,
//!   which is also where the error comes back. They take no register of the
//!   other arguments. With `CallConv::Swift` the struct-return pointer goes in
//!   rax, and does not come back.
//! * `CallConv::SwiftTail` and `ArgPurpose::SwiftAsync` are an error.
//! * `i128` takes two consecutive GPRs when two are left, otherwise a
//!   16-byte stack slot (the remaining GPR stays available).
//! * C-variadic calls pass arguments like fixed ones; `al` holds the number
//!   of vector registers used. A call may stop short of the parameters its
//!   signature lists after `...`: those take no register or stack slot.
//! * A C-variadic definition that reads its arguments spills the argument
//!   registers its named parameters leave free to a register save area,
//!   and `variadic_start` is the address of its initial `va_list`
//!   (`lower_params`). On Win64 it is the address of the first anonymous
//!   argument, in the home slots.
//! * Returns: integers in rax, rdx, rcx (the order LLVM uses), then r8, r9
//!   (Forge-internal only); floats/vectors in xmm0-xmm3.
//! * Narrow (< 32-bit) integer arguments and returns with `ArgExt` are
//!   extended to 32 bits by the producer (what clang and LLVM do).

use forge_codegen::{CodegenError, PReg};
use forge_ir::{Signature, Type};
use smallvec::SmallVec;

use crate::regs::*;

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum ArgLoc {
    Reg(PReg),
    /// Byte offset from the stack pointer at the call.
    Stack(u32),
    /// Low half in the first register, high half in the second (i128).
    RegPair(PReg, PReg),
    RegStack(PReg, u32),
    /// 16-byte slot (i128 on the stack).
    StackPair(u32),
    /// The by-value object itself at this offset, with its unpadded size.
    StackValue { off: u32, size: u32 },
}

#[derive(Clone, Debug, Default)]
pub struct AbiInfo {
    pub args: SmallVec<[ArgLoc; 8]>,
    pub rets: SmallVec<[ArgLoc; 2]>,
    /// Bytes of stack arguments (rounded up to 16).
    pub stack_size: u32,
    pub stack_align: u32,
    /// Number of xmm registers used by arguments (`al` for variadic calls).
    pub num_xmm: u8,
    /// Number of System V integer registers used by arguments.
    pub num_gpr: u8,
    /// System V: bytes of stack arguments before rounding, i.e. the offset
    /// of the first anonymous stack argument of a variadic definition.
    pub stack_used: u32,
}

pub const WIN_ARGS: [PReg; 4] = [RCX, RDX, R8, R9];
pub const INT_ARGS: [PReg; 6] = [RDI, RSI, RDX, RCX, R8, R9];
pub const INT_RETS: [PReg; 5] = [RAX, RDX, RCX, R8, R9];

/// System V register save area of a variadic definition: the six integer
/// argument registers, then (from this offset) `xmm0`-`xmm7`, 16 bytes each.
pub const VA_XMM_OFFSET: i32 = 48;
/// Offset of the initial `va_list` in the scratch slot of a System V
/// variadic definition, just past the 176-byte register save area.
pub const VA_LIST_OFFSET: i32 = 176;

fn align_up(v: u32, a: u32) -> u32 {
    (v + a - 1) & !(a - 1)
}

pub(crate) fn uses_win64(sig: &Signature, windows: bool) -> bool {
    sig.call_conv == forge_ir::CallConv::Win64 || (windows && !matches!(sig.call_conv, forge_ir::CallConv::SysV64 | forge_ir::CallConv::Go))
}

/// Classifies `sig` for a call; `extra_tys` are the types of variadic
/// arguments beyond the signature's parameters.
pub fn classify(sig: &Signature, extra_tys: &[Type], windows: bool) -> Result<AbiInfo, CodegenError> {
    classify_prefix(sig, sig.params.len(), extra_tys, windows)
}

/// The number of leading parameters of `sig` that `nargs` flattened call
/// arguments cover (an `i128` parameter takes two), and how many arguments
/// those take. A variadic call may stop short of the parameters its
/// signature lists after `...`; `None` if a fixed parameter is missing.
pub fn covered_params(sig: &Signature, nargs: usize) -> Option<(usize, usize)> {
    let fixed = sig.variadic_from.map_or(sig.params.len(), usize::from);
    let (mut nparams, mut used) = (0, 0);
    for p in &sig.params {
        let n = if p.ty == Type::I128 { 2 } else { 1 };
        if used + n > nargs {
            break;
        }
        used += n;
        nparams += 1;
    }
    (nparams >= fixed).then_some((nparams, used))
}

/// [`classify`] for the first `nparams` parameters of `sig` only, followed
/// by `extra_tys`: a variadic call passes a prefix of the parameters its
/// signature lists, and the omitted ones take no register or stack slot.
pub fn classify_prefix(sig: &Signature, nparams: usize, extra_tys: &[Type], windows: bool) -> Result<AbiInfo, CodegenError> {
    if sig.call_conv == forge_ir::CallConv::Go {
        return classify_go(sig, nparams, extra_tys);
    }
    let win64 = uses_win64(sig, windows);
    let mut info = AbiInfo::default();
    let (mut ni, mut nf, mut off) = (0usize, 0u8, 0u32);
    let params = &sig.params[..nparams];
    let swift = sig.call_conv == forge_ir::CallConv::Swift;
    if win64 && (swift || sig.uses_swift_regs()) {
        return Err(CodegenError::Abi("the Swift calling convention on Windows".into()));
    }
    // Its callees take their stack arguments away, in a layout that counts the
    // return address, and an asynchronous frame has the context next to a
    // marked frame pointer. None of it is here.
    if sig.is_swift_tail() || sig.params.iter().any(|p| p.purpose == forge_ir::ArgPurpose::SwiftAsync) {
        return Err(CodegenError::Abi("Swift's asynchronous functions (swifttailcc) on x86-64".into()));
    }
    if win64 && (params.iter().chain(&sig.returns).any(|p| p.ty == Type::F128) || extra_tys.contains(&Type::F128)) {
        return Err(CodegenError::Abi("binary128 requires the System V floating-point convention".into()));
    }
    let tys = params.iter().map(|p| p.ty).chain(extra_tys.iter().copied());
    // LLVM lowers Rust i128 into two consecutive Win64 argument positions,
    // including the r9/stack boundary. C's indirect i128 parameter is a
    // pointer here: the frontend applies rustc's FnAbi before classification.
    let mut position = 0;
    let fixed = sig.variadic_from.map_or(usize::MAX, usize::from);
    for (i, ty) in tys.enumerate() {
        // An anonymous `__m512` goes on the System V stack, where `va_arg`
        // would have to find it 64-byte aligned. Not implemented: refuse it
        // rather than guess.
        if ty == Type::V512 && i >= fixed && !win64 {
            return Err(CodegenError::Abi("a variadic 512-bit vector argument is not supported".into()));
        }
        if win64 {
            // Win64 passes a by-value aggregate as a pointer to a private
            // copy in the argument position, which is what LLVM lowers
            // `byval` to on this target; the caller makes the copy. A `v128`
            // is passed the same way.
            if let Some(forge_ir::ArgPurpose::ByVal { size, align }) = params.get(i).map(|p| p.purpose) {
                if ty != Type::PTR || !align.is_power_of_two() || size == 0 {
                    return Err(CodegenError::Abi("invalid byval parameter".into()));
                }
                // The copy lives in an ordinary frame slot, and a Win64 frame
                // keeps 16-byte stack alignment: `emit` caps slot alignment
                // there, so a more-aligned object would get an under-aligned
                // pointer. Refuse it rather than hand the callee one.
                if align > 16 {
                    return Err(CodegenError::Abi(format!(
                        "invalid byval parameter: alignment {align} exceeds the Win64 stack slot alignment"
                    )));
                }
            }
            let loc = match (ty, position) {
                (Type::I128, 0..=2) => ArgLoc::RegPair(WIN_ARGS[position], WIN_ARGS[position + 1]),
                (Type::I128, 3) => ArgLoc::RegStack(R9, 32),
                (Type::I128, _) => ArgLoc::StackPair(8 * position as u32),
                (_, 0..=3) if ty.uses_fp_regs() && !ty.is_vector() => ArgLoc::Reg(xmm(position as u8)),
                (_, 0..=3) => ArgLoc::Reg(WIN_ARGS[position]),
                _ => ArgLoc::Stack(8 * position as u32),
            };
            info.args.push(loc);
            position += if ty == Type::I128 { 2 } else { 1 };
            continue;
        }
        if let Some(forge_ir::ArgPurpose::ByVal { size, align }) = params.get(i).map(|p| p.purpose) {
            if ty != Type::PTR || !align.is_power_of_two() || size == 0 {
                return Err(CodegenError::Abi("invalid byval parameter".into()));
            }
            let align = align.max(8);
            off = off.checked_next_multiple_of(align).ok_or_else(|| CodegenError::Abi("byval offset too large".into()))?;
            info.args.push(ArgLoc::StackValue { off, size });
            off = off.checked_add(size).and_then(|n| n.checked_next_multiple_of(8))
                .filter(|&n| n <= i32::MAX as u32 - 16).ok_or_else(|| CodegenError::Abi("byval arguments too large".into()))?;
            info.stack_align = info.stack_align.max(align);
            continue;
        }
        let own_reg = match params.get(i).map(|p| p.purpose) {
            Some(forge_ir::ArgPurpose::SwiftSelf) => Some(SWIFT_SELF),
            Some(forge_ir::ArgPurpose::SwiftError) => Some(SWIFT_ERROR),
            Some(forge_ir::ArgPurpose::StructReturn) if swift => Some(RAX),
            _ => None,
        };
        if let Some(reg) = own_reg {
            info.args.push(ArgLoc::Reg(reg));
            continue;
        }
        if ty == Type::I128 {
            if ni + 2 <= INT_ARGS.len() {
                info.args.push(ArgLoc::RegPair(INT_ARGS[ni], INT_ARGS[ni + 1]));
                ni += 2;
            } else {
                off = align_up(off, 16);
                info.args.push(ArgLoc::StackPair(off));
                off += 16;
            }
            continue;
        }
        if ty.uses_fp_regs() {
            if nf < 8 {
                info.args.push(ArgLoc::Reg(xmm(nf)));
                nf += 1;
                continue;
            }
        } else if ni < INT_ARGS.len() {
            info.args.push(ArgLoc::Reg(INT_ARGS[ni]));
            ni += 1;
            continue;
        }
        let size = match ty {
            Type::V512 => 64,
            Type::V256 => 32,
            Type::F128 | Type::V128 => 16,
            _ => 8,
        };
        off = align_up(off, size);
        info.args.push(ArgLoc::Stack(off));
        off += size;
        if size > 16 {
            info.stack_align = info.stack_align.max(size);
        }
    }
    info.stack_size = if win64 { align_up(8 * (position as u32).max(4), 16) } else { align_up(off, 16) };
    info.num_xmm = nf;
    info.num_gpr = ni as u8;
    info.stack_used = off;
    let (mut ri, mut rf) = (0usize, 0u8);
    for r in &sig.returns {
        if r.purpose == forge_ir::ArgPurpose::SwiftError {
            info.rets.push(ArgLoc::Reg(SWIFT_ERROR));
        } else if r.ty == Type::I128 {
            if ri + 2 > INT_RETS.len() {
                return Err(CodegenError::Abi("too many integer return values".into()));
            }
            info.rets.push(ArgLoc::RegPair(INT_RETS[ri], INT_RETS[ri + 1]));
            ri += 2;
        } else if r.ty.uses_fp_regs() {
            if rf >= 4 {
                return Err(CodegenError::Abi("more than 4 float return values".into()));
            }
            info.rets.push(ArgLoc::Reg(xmm(rf)));
            rf += 1;
        } else {
            if ri >= INT_RETS.len() {
                return Err(CodegenError::Abi("more than 5 integer return values".into()));
            }
            info.rets.push(ArgLoc::Reg(INT_RETS[ri]));
            ri += 1;
        }
    }
    Ok(info)
}

/// [`forge_ir::CallConv::Go`]: integers and floats in registers only, up to
/// 64 bits each.
fn classify_go(sig: &Signature, nparams: usize, extra_tys: &[Type]) -> Result<AbiInfo, CodegenError> {
    let refuse = || CodegenError::Abi("gocc passes scalars of up to 64 bits in registers only".into());
    if sig.variadic_from.is_some() || !extra_tys.is_empty() || nparams != sig.params.len() {
        return Err(refuse());
    }
    let place = |params: &[forge_ir::AbiParam]| {
        let (mut ints, mut floats) = (GO_INTS.iter(), 0..GO_XSCRATCH);
        params
            .iter()
            .map(|p| {
                if p.purpose != forge_ir::ArgPurpose::Normal || p.ty.bytes() > 8 {
                    return Err(refuse());
                }
                let reg = if p.ty.uses_fp_regs() { floats.next().map(xmm) } else { ints.next().copied() };
                reg.map(ArgLoc::Reg).ok_or_else(refuse)
            })
            .collect::<Result<Vec<_>, _>>()
    };
    let (args, rets) = (place(&sig.params)?, place(&sig.returns)?);
    let mut info = AbiInfo::default();
    info.args.extend(args);
    info.rets.extend(rets);
    Ok(info)
}

/// The Win64 home-space location of the first variadic argument of `sig`:
/// `(byte offset, first home slot)`. Each argument position is one 8-byte
/// slot and an `i128` takes two, so the positions are counted from the
/// classified locations rather than from the parameter index. `sig`'s
/// variadic marker must be at the end of its parameters.
pub fn variadic_home(sig: &Signature, windows: bool) -> Result<(u32, u32), CodegenError> {
    let abi = classify(sig, &[Type::I64], windows)?;
    match abi.args.last() {
        // A register argument is homed at its position among the four.
        Some(&ArgLoc::Reg(p)) => {
            let at = WIN_ARGS.iter().position(|&r| r == p).ok_or_else(|| CodegenError::Abi("invalid variadic function signature".into()))?;
            Ok((8 * at as u32, at as u32))
        }
        Some(&ArgLoc::Stack(off)) => Ok((off, 4)),
        _ => Err(CodegenError::Abi("invalid variadic function signature".into())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_sysv_and_win64_classification() {
        let mut params = vec![Type::F16; 10];
        params.push(Type::I64);
        let sig = Signature::new(&params, &[Type::F16]);

        // System V: xmm0..xmm7, then 8-byte stack slots; i64 uses rdi.
        let sysv = classify(&sig, &[], false).unwrap();
        assert_eq!(sysv.num_xmm, 8);
        for i in 0..8u8 {
            assert_eq!(sysv.args[i as usize], ArgLoc::Reg(xmm(i)));
        }
        assert_eq!(sysv.args[8], ArgLoc::Stack(0));
        assert_eq!(sysv.args[9], ArgLoc::Stack(8));
        assert_eq!(sysv.args[10], ArgLoc::Reg(RDI));
        assert_eq!(sysv.rets.as_slice(), &[ArgLoc::Reg(xmm(0))]);

        // Win64: positional xmm0..xmm3, then 8-byte stack slots after 32-byte home space.
        let win = classify(&sig, &[], true).unwrap();
        for i in 0..4u8 {
            assert_eq!(win.args[i as usize], ArgLoc::Reg(xmm(i)));
        }
        assert_eq!(win.args[4], ArgLoc::Stack(32));
        assert_eq!(win.args[9], ArgLoc::Stack(72));
        assert_eq!(win.args[10], ArgLoc::Stack(80));
        assert_eq!(win.rets.as_slice(), &[ArgLoc::Reg(xmm(0))]);

        // Win64 mixed int + f16 uses positional slot assignment.
        let mixed = Signature::new(&[Type::I32, Type::F16, Type::I64, Type::F16, Type::F16], &[Type::F16]);
        let win_mixed = classify(&mixed, &[], true).unwrap();
        assert_eq!(
            win_mixed.args.as_slice(),
            &[ArgLoc::Reg(RCX), ArgLoc::Reg(xmm(1)), ArgLoc::Reg(R8), ArgLoc::Reg(xmm(3)), ArgLoc::Stack(32)]
        );
        assert_eq!(win_mixed.rets.as_slice(), &[ArgLoc::Reg(xmm(0))]);
    }

    /// Swift's `self` and error have registers of their own, and its
    /// struct-return pointer another one than C's.
    #[test]
    fn swift_registers() {
        use forge_ir::{AbiParam, ArgPurpose, CallConv};
        let own = |purpose| AbiParam::with_purpose(Type::I64, purpose);
        let mut sig = Signature::new(&[Type::I64, Type::I64], &[Type::I64, Type::I64, Type::I64, Type::I64]);
        sig.params.insert(1, own(ArgPurpose::SwiftSelf));
        sig.params.push(own(ArgPurpose::SwiftError));
        sig.returns.push(own(ArgPurpose::SwiftError));
        let abi = classify(&sig, &[], false).unwrap();
        assert_eq!(abi.args.as_slice(), &[ArgLoc::Reg(RDI), ArgLoc::Reg(R13), ArgLoc::Reg(RSI), ArgLoc::Reg(R12)]);
        assert_eq!(abi.rets.as_slice(), &[ArgLoc::Reg(RAX), ArgLoc::Reg(RDX), ArgLoc::Reg(RCX), ArgLoc::Reg(R8), ArgLoc::Reg(R12)]);
        assert!(classify(&sig, &[], true).is_err());

        let mut sret = Signature::new(&[Type::I64], &[]);
        sret.params.insert(0, own(ArgPurpose::StructReturn));
        assert_eq!(classify(&sret, &[], false).unwrap().args.as_slice(), &[ArgLoc::Reg(RDI), ArgLoc::Reg(RSI)]);
        sret.call_conv = CallConv::Swift;
        assert_eq!(classify(&sret, &[], false).unwrap().args.as_slice(), &[ArgLoc::Reg(RAX), ArgLoc::Reg(RDI)]);
    }

    /// A variadic call covers a prefix of the parameters listed after
    /// `...`; a prototyped `i128` takes two flattened arguments or none.
    #[test]
    fn covered_params_stop_at_the_arguments_passed() {
        let mut sig = Signature::new(&[Type::I64, Type::I64, Type::I128, Type::F64], &[]);
        assert_eq!(covered_params(&sig, 5), Some((4, 5)));
        assert_eq!(covered_params(&sig, 7), Some((4, 5)));
        // Not variadic: every parameter is fixed.
        assert_eq!(covered_params(&sig, 4), None);
        sig.variadic_from = Some(1);
        assert_eq!(covered_params(&sig, 0), None);
        assert_eq!(covered_params(&sig, 1), Some((1, 1)));
        assert_eq!(covered_params(&sig, 2), Some((2, 2)));
        // One more argument cannot be half of the `i128`.
        assert_eq!(covered_params(&sig, 3), Some((2, 2)));
        assert_eq!(covered_params(&sig, 4), Some((3, 4)));
    }

    /// Omitted parameters take no register and no stack slot.
    #[test]
    fn classify_prefix_ignores_omitted_parameters() {
        let mut sig = Signature::new(&[Type::I64, Type::F64, Type::I128, Type::I64], &[Type::I32]);
        sig.variadic_from = Some(1);
        for windows in [false, true] {
            let short = classify_prefix(&sig, 1, &[Type::I64], windows).unwrap();
            let exact = classify(&Signature::new(&[Type::I64, Type::I64], &[Type::I32]), &[], windows).unwrap();
            assert_eq!(short.args, exact.args);
            assert_eq!((short.num_xmm, short.num_gpr, short.stack_size), (exact.num_xmm, exact.num_gpr, exact.stack_size));
            let all = classify_prefix(&sig, 4, &[], windows).unwrap();
            assert_eq!(all.args, classify(&sig, &[], windows).unwrap().args);
        }
    }

    /// What a System V `va_start` needs: the registers the named
    /// parameters use, and where their stack arguments end.
    #[test]
    fn sysv_named_parameter_usage() {
        let abi = |params: &[Type]| classify(&Signature::new(params, &[]), &[], false).unwrap();
        let none = abi(&[]);
        assert_eq!((none.num_gpr, none.num_xmm, none.stack_used), (0, 0, 0));
        let mixed = abi(&[Type::I64, Type::F64, Type::I32, Type::F32]);
        assert_eq!((mixed.num_gpr, mixed.num_xmm, mixed.stack_used), (2, 2, 0));
        // The seventh integer and the ninth float are stack arguments.
        let full = abi(&[[Type::I64; 7].as_slice(), [Type::F64; 9].as_slice()].concat());
        assert_eq!((full.num_gpr, full.num_xmm, full.stack_used), (6, 8, 16));
        // An `i128` with one register left goes to an aligned stack slot
        // and leaves that register to the next integer.
        let wide = abi(&[Type::I64, Type::I64, Type::I64, Type::I64, Type::I64, Type::I128]);
        assert_eq!((wide.num_gpr, wide.stack_used), (5, 16));
        let after = abi(&[Type::I64, Type::I64, Type::I64, Type::I64, Type::I64, Type::I64, Type::I64, Type::I128]);
        assert_eq!((after.num_gpr, after.stack_used), (6, 32));
    }

    #[test]
    fn binary128_sysv_registers_and_overflow_area() {
        let mut params = [Type::F128; 11];
        params[8] = Type::F64;
        let sig = Signature::new(&params, &[Type::F128]);
        let abi = classify(&sig, &[], false).unwrap();
        assert_eq!(abi.num_xmm, 8);
        for i in 0..8u8 {
            assert_eq!(abi.args[i as usize], ArgLoc::Reg(xmm(i)));
        }
        assert_eq!(&abi.args[8..], &[ArgLoc::Stack(0), ArgLoc::Stack(16), ArgLoc::Stack(32)]);
        assert_eq!(abi.rets.as_slice(), &[ArgLoc::Reg(xmm(0))]);
        assert!(classify(&sig, &[], true).is_err());
    }

    #[test]
    fn variadic_home_counts_argument_positions() {
        let home = |tys: &[Type]| variadic_home(&Signature::new(tys, &[]), true).unwrap();
        // One slot per fixed argument: the first variadic argument follows them.
        assert_eq!(home(&[]), (0, 0));
        assert_eq!(home(&[Type::I64, Type::F64]), (16, 2));
        // An i128 takes two slots (RCX and RDX): the cursor starts in R8.
        assert_eq!(home(&[Type::I128]), (16, 2));
        // i128 at position 3: R9 and the first stack slot; the cursor is at 40.
        assert_eq!(home(&[Type::I64, Type::I64, Type::I64, Type::I128]), (40, 4));
        // Past the home space the cursor is the stack argument itself.
        assert_eq!(home(&[Type::I64; 5]), (40, 4));
    }

    #[test]
    fn win64_byval_takes_one_argument_position() {
        // A by-value aggregate travels as a pointer in the next argument
        // position, in a register or on the stack, like any pointer.
        let byval = |ty| forge_ir::AbiParam {
            ty,
            ext: forge_ir::ArgExt::None,
            purpose: forge_ir::ArgPurpose::ByVal { size: 16, align: 16 },
        };
        let mut sig = Signature::new(&[Type::PTR, Type::I64, Type::PTR, Type::I64, Type::PTR], &[]);
        sig.params[0] = byval(Type::PTR);
        sig.params[2] = byval(Type::PTR);
        sig.params[4] = byval(Type::PTR);
        let abi = classify(&sig, &[], true).unwrap();
        assert_eq!(
            abi.args.as_slice(),
            &[ArgLoc::Reg(RCX), ArgLoc::Reg(RDX), ArgLoc::Reg(R8), ArgLoc::Reg(R9), ArgLoc::Stack(32)]
        );
        assert_eq!(abi.stack_size, 48);
    }

    #[test]
    fn explicit_win64_works_off_windows() {
        let sig = forge_ir::Signature::new(&[], &[]);
        assert!(!uses_win64(&sig, false));
        let mut sig = sig;
        sig.call_conv = forge_ir::CallConv::Win64;
        assert!(uses_win64(&sig, false));
        assert_eq!(classify(&sig, &[], false).unwrap().stack_size, 32);
    }

    /// A Win64 byval aggregate is copied to an ordinary frame slot, whose
    /// alignment `emit` caps at 16 bytes: a more-aligned object would get an
    /// under-aligned pointer, so classification refuses it. System V places
    /// the object itself and keeps the full alignment.
    #[test]
    fn win64_byval_rejects_alignment_over_16() {
        let byval = |align| forge_ir::AbiParam {
            ty: Type::PTR,
            ext: forge_ir::ArgExt::None,
            purpose: forge_ir::ArgPurpose::ByVal { size: 32, align },
        };
        let mut sig = Signature::new(&[Type::PTR], &[]);
        for align in [8, 16, 32, 64] {
            sig.params[0] = byval(align);
            match classify(&sig, &[], true) {
                Ok(_) => assert!(align <= 16, "align {align} must be rejected on Win64"),
                Err(e) => assert!(
                    align > 16 && e.to_string().contains(&format!("alignment {align} exceeds the Win64 stack slot alignment")),
                    "align {align}: {e}"
                ),
            }
        }
        sig.params[0] = byval(64);
        assert_eq!(classify(&sig, &[], false).unwrap().stack_align, 64);
    }
}
