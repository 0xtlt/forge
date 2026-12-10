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
//!   16-byte vectors in xmm0-xmm7; the rest on the stack in 8-byte slots
//!   (16-byte aligned 16-byte slots for `i128` and `v128`).
//! * `ArgPurpose::StructReturn` is an ordinary first integer argument; the
//!   callee also returns the pointer in rax.
//! * `i128` takes two consecutive GPRs when two are left, otherwise a
//!   16-byte stack slot (the remaining GPR stays available).
//! * C-variadic calls pass arguments like fixed ones; `al` holds the number
//!   of vector registers used.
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
}

pub const WIN_ARGS: [PReg; 4] = [RCX, RDX, R8, R9];
pub const INT_ARGS: [PReg; 6] = [RDI, RSI, RDX, RCX, R8, R9];
pub const INT_RETS: [PReg; 5] = [RAX, RDX, RCX, R8, R9];

fn align_up(v: u32, a: u32) -> u32 {
    (v + a - 1) & !(a - 1)
}

pub(crate) fn uses_win64(sig: &Signature, windows: bool) -> bool {
    sig.call_conv == forge_ir::CallConv::Win64 || (windows && sig.call_conv != forge_ir::CallConv::SysV64)
}

/// Classifies `sig` for a call; `extra_tys` are the types of variadic
/// arguments beyond the signature's parameters.
pub fn classify(sig: &Signature, extra_tys: &[Type], windows: bool) -> Result<AbiInfo, CodegenError> {
    let win64 = uses_win64(sig, windows);
    let mut info = AbiInfo::default();
    let (mut ni, mut nf, mut off) = (0usize, 0u8, 0u32);
    let tys = sig.params.iter().map(|p| p.ty).chain(extra_tys.iter().copied());
    // LLVM lowers Rust i128 into two consecutive Win64 argument positions,
    // including the r9/stack boundary. C's indirect i128 parameter is a
    // pointer here: the frontend applies rustc's FnAbi before classification.
    let mut position = 0;
    for (i, ty) in tys.enumerate() {
        if win64 {
            // Win64 passes a by-value aggregate as a pointer to a private
            // copy in the argument position, which is what LLVM lowers
            // `byval` to on this target; the caller makes the copy. A `v128`
            // is passed the same way.
            if let Some(forge_ir::ArgPurpose::ByVal { size, align }) = sig.params.get(i).map(|p| p.purpose)
                && (ty != Type::PTR || !align.is_power_of_two() || size == 0)
            {
                return Err(CodegenError::Abi("invalid byval parameter".into()));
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
        if let Some(forge_ir::ArgPurpose::ByVal { size, align }) = sig.params.get(i).map(|p| p.purpose) {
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
            Type::V256 => 32,
            Type::V128 => 16,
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
    let (mut ri, mut rf) = (0usize, 0u8);
    for r in &sig.returns {
        if r.ty == Type::I128 {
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
}
