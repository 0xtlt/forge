//! Apple arm64 (DarwinPCS) / AAPCS64 argument classification.
//!
//! * Integer/pointer arguments in x0-x7, floats in v0-v7, the rest on the
//!   stack. On Darwin stack arguments are packed at their natural size and
//!   alignment; standard AAPCS64 uses 8-byte slots.
//! * `ArgPurpose::StructReturn` goes in x8.
//! * C-variadic arguments (Darwin): always on the stack, 8-byte slots (16
//!   for the 16-byte aligned `i128` and `v128`).
//! * Returns: integers in x0-x7 and floats in v0-v7, in order.
//! * `ArgPurpose::SwiftSelf` goes in x20 and `ArgPurpose::SwiftError` in x21,
//!   which is also where the error comes back. They take no register of the
//!   other arguments.
//! * `i128` takes two consecutive GPRs (no even-register alignment on
//!   Darwin) or a 16-byte aligned stack slot.
//! * `v128` (16-byte short vectors such as `uint8x16_t`) takes the next
//!   vector register (one q register, sharing the v0-v7 counter with
//!   floats) or a 16-byte aligned 16-byte stack slot; it is returned in the
//!   next vector register. A variadic `v128` argument is an ordinary one:
//!   in a vector register (AAPCS64) or a 16-byte aligned stack slot
//!   (Darwin and AAPCS64). Windows variadic functions reject it: their
//!   integer home area has no vector registers for `va_arg` to read.
//! * A C-variadic definition on standard AAPCS64 saves the argument
//!   registers its named parameters leave free, and hands out the five-field
//!   `va_list` that describes them ([`VA_LIST_OFFSET`]).
//! * Narrow (< 32-bit) integer arguments with `ArgExt` are extended to 32
//!   bits by the caller (Darwin); returns with `ArgExt` are extended by the
//!   callee.

use forge_codegen::{CodegenError, PReg};
use forge_ir::{ArgPurpose, Signature, Type};
use smallvec::SmallVec;

use crate::regs::{SWIFT_ASYNC, SWIFT_ERROR, SWIFT_SELF, X8, v, x};

/// The platform's flavour of the AArch64 procedure call standard.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Platform {
    /// Apple arm64 (DarwinPCS).
    Darwin,
    /// Standard AAPCS64 (ELF).
    Linux,
    /// Windows on ARM: AAPCS64, except that a variadic function takes all
    /// its arguments as if they were integers (floats in x registers).
    Windows,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum ArgLoc {
    Reg(PReg),
    /// Byte offset from the stack pointer at the call.
    Stack(u32),
    /// Low half in the first register, high half in the second (i128).
    RegPair(PReg, PReg),
    /// 16-byte slot (i128 on the stack).
    StackPair(u32),
}

#[derive(Clone, Debug, Default)]
pub struct AbiInfo {
    pub args: SmallVec<[ArgLoc; 8]>,
    pub rets: SmallVec<[ArgLoc; 2]>,
    /// Bytes of stack arguments (rounded up to 16).
    pub stack_size: u32,
    /// What the named parameters take.
    pub named: NamedArgs,
}

/// The argument registers and stack bytes the named parameters of a
/// signature take: the optional arguments of a call start after them.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct NamedArgs {
    /// x registers (AAPCS64 NGRN).
    pub gprs: u8,
    /// v registers (AAPCS64 NSRN).
    pub fprs: u8,
    /// Stack bytes (AAPCS64 NSAA, relative to the stack pointer at the call).
    pub stack: u32,
}

/// The frame slot of an AAPCS64 variadic definition (AAPCS64 appendix B),
/// 16-byte aligned:
///
/// ```text
/// slot +   0  x0 .. x7, 8 bytes each
/// slot +  64  q0 .. q7, 16 bytes each
/// slot + 192  __stack:   address of the next stack argument     (va_list)
/// slot + 200  __gr_top:  end of the x register save area
/// slot + 208  __vr_top:  end of the q register save area
/// slot + 216  __gr_offs: i32, next x register minus __gr_top
/// slot + 220  __vr_offs: i32, next q register minus __vr_top
/// ```
pub const VA_AREA_SIZE: u32 = VA_LIST_OFFSET + 32;
/// The q register save area in the slot: also the end of the x registers'.
pub const VA_VR_OFFSET: u32 = 64;
/// The `va_list` in the slot: also the end of the q register save area.
pub const VA_LIST_OFFSET: u32 = VA_VR_OFFSET + 128;

/// `f` builds an AAPCS64 `va_list`: its frame needs the slot of
/// [`VA_AREA_SIZE`] bytes.
pub fn needs_va_area(f: &forge_ir::Function, platform: Platform) -> bool {
    platform == Platform::Linux
        && f.sig.variadic_from.is_some()
        && f.layout_insts().any(|(_, i)| matches!(f.inst(i), forge_ir::InstData::VariadicStart))
}

fn align_up(v: u32, a: u32) -> u32 {
    (v + a - 1) & !(a - 1)
}

/// Classifies `sig` for a call passing `nargs` arguments (more than the
/// signature's params only for variadic calls; extra args use `extra_tys`).
pub fn classify(sig: &Signature, extra_tys: &[Type], platform: Platform) -> Result<AbiInfo, CodegenError> {
    match sig.call_conv {
        forge_ir::CallConv::SysV64 => return Err(CodegenError::Abi("sysv64 requires an x86-64 target".into())),
        forge_ir::CallConv::Win64 => return Err(CodegenError::Abi("win64cc requires an x86-64 target".into())),
        _ => {}
    }
    if sig.call_conv == forge_ir::CallConv::Go {
        return classify_go(sig, extra_tys);
    }
    if platform == Platform::Windows && (sig.params.iter().chain(&sig.returns).any(|p| p.ty == Type::F128) || extra_tys.contains(&Type::F128)) {
        return Err(CodegenError::Abi("binary128 requires the AAPCS64 floating-point convention".into()));
    }
    let darwin = platform == Platform::Darwin;
    // Windows: no argument of a variadic function, named or not, uses the
    // floating-point registers.
    let no_fp_regs = platform == Platform::Windows && sig.variadic_from.is_some();
    let mut info = AbiInfo::default();
    let (mut ngrn, mut nsrn, mut off) = (0u8, 0u8, 0u32);
    let nfixed = sig.variadic_from.map_or(sig.params.len(), |v| v as usize);
    let tys = sig.params.iter().map(|p| (p.ty, p.purpose)).chain(extra_tys.iter().map(|&t| (t, ArgPurpose::Normal)));
    let mut args = tys.enumerate();
    let mut named = None;
    while let Some((i, (ty, purpose))) = args.next() {
        if i == nfixed {
            named = Some(NamedArgs { gprs: ngrn, fprs: nsrn, stack: off });
        }
        if matches!(purpose, ArgPurpose::ByVal { .. }) {
            return Err(CodegenError::Abi("stack by-value parameters require SysV x86-64".into()));
        }
        if let ArgPurpose::Aggregate { members, stride, align } = purpose {
            let n = usize::from(members);
            let (stride, align) = (u32::from(stride), u32::from(align));
            let Some(group) = sig.params.get(i..i + n) else {
                return Err(CodegenError::Abi("incomplete AArch64 composite argument".into()));
            };
            if !(1..=4).contains(&n) || !matches!(stride, 2 | 4 | 8 | 16) || !matches!(align, 1 | 2 | 4 | 8 | 16)
                || group.iter().any(|p| p.ty.bytes() > stride || p.ty == Type::I128 || p.ty.uses_fp_regs() != ty.uses_fp_regs())
            {
                return Err(CodegenError::Abi("invalid AArch64 composite argument".into()));
            }
            // AAPCS64 stages B and C allocate the entire composite before
            // considering the next argument. Its members remain adjacent
            // in memory, even where a standalone scalar takes an 8-byte slot.
            let stack_vararg = darwin && i >= nfixed;
            let fp = ty.uses_fp_regs() && !no_fp_regs;
            let reg = if fp { &mut nsrn } else { &mut ngrn };
            if !stack_vararg && *reg + members <= 8 {
                for _ in group {
                    info.args.push(ArgLoc::Reg(if fp { v(*reg) } else { x(*reg) }));
                    *reg += 1;
                }
            } else {
                if !stack_vararg {
                    *reg = 8;
                }
                let slot_align = if darwin && !stack_vararg { align } else { align.max(8) };
                off = align_up(off, slot_align);
                for _ in group {
                    info.args.push(ArgLoc::Stack(off));
                    off += stride;
                }
                if !darwin || stack_vararg {
                    off = align_up(off, 8);
                }
            }
            if n > 1 {
                args.nth(n - 2);
            }
            continue;
        }
        if i >= nfixed && sig.variadic_from.is_some() && darwin {
            // One 8-byte slot per argument, and two for the 16-byte ones
            // (`i128`, `v128`): LLVM's CC_AArch64_DarwinPCS_VarArg gives
            // them CCAssignToStack<8, 16> and CCAssignToStack<16, 16>.
            let (size, align) = if matches!(ty, Type::I128 | Type::V128 | Type::F128) { (16, 16) } else { (8, 8) };
            off = align_up(off, align);
            info.args.push(if ty == Type::I128 { ArgLoc::StackPair(off) } else { ArgLoc::Stack(off) });
            off += size;
            continue;
        }
        if purpose == ArgPurpose::StructReturn {
            info.args.push(ArgLoc::Reg(X8));
            continue;
        }
        let swift = match purpose {
            ArgPurpose::SwiftSelf => Some(SWIFT_SELF),
            ArgPurpose::SwiftError => Some(SWIFT_ERROR),
            ArgPurpose::SwiftAsync => Some(SWIFT_ASYNC),
            _ => None,
        };
        if let Some(reg) = swift {
            info.args.push(ArgLoc::Reg(reg));
            continue;
        }
        if no_fp_regs && matches!(ty, Type::V128 | Type::F128) {
            return Err(CodegenError::Unsupported("v128 argument of a variadic function".into()));
        }
        let fp = ty.uses_fp_regs() && !no_fp_regs;
        if ty == Type::I128 {
            // AAPCS64 starts a 16-byte-aligned argument at an even register;
            // Apple's ABI does not (clang passes `__int128` in x1:x2).
            if !darwin {
                ngrn = (ngrn + 1) & !1;
            }
            if ngrn + 2 <= 8 {
                info.args.push(ArgLoc::RegPair(x(ngrn), x(ngrn + 1)));
                ngrn += 2;
            } else {
                ngrn = 8;
                off = align_up(off, 16);
                info.args.push(ArgLoc::StackPair(off));
                off += 16;
            }
            continue;
        }
        let in_reg = if fp { nsrn < 8 } else { ngrn < 8 };
        if in_reg {
            if fp {
                info.args.push(ArgLoc::Reg(v(nsrn)));
                nsrn += 1;
            } else {
                info.args.push(ArgLoc::Reg(x(ngrn)));
                ngrn += 1;
            }
        } else {
            // Binary128 and 16-byte vectors: 16-byte aligned slot on both ABIs.
            let size = if darwin || matches!(ty, Type::V128 | Type::F128) { ty.bytes() } else { 8 };
            off = align_up(off, size);
            info.args.push(ArgLoc::Stack(off));
            off += size;
        }
    }
    info.stack_size = align_up(off, 16);
    info.named = named.unwrap_or(NamedArgs { gprs: ngrn, fprs: nsrn, stack: off });
    let (mut ri, mut rf) = (0u8, 0u8);
    for r in &sig.returns {
        if r.purpose == ArgPurpose::SwiftError {
            info.rets.push(ArgLoc::Reg(SWIFT_ERROR));
        } else if r.ty == Type::I128 {
            if ri + 2 > 8 {
                return Err(CodegenError::Abi("too many integer return values".into()));
            }
            info.rets.push(ArgLoc::RegPair(x(ri), x(ri + 1)));
            ri += 2;
        } else if r.ty.uses_fp_regs() {
            if rf >= 8 {
                return Err(CodegenError::Abi("more than 8 float return values".into()));
            }
            info.rets.push(ArgLoc::Reg(v(rf)));
            rf += 1;
        } else {
            if ri >= 8 {
                return Err(CodegenError::Abi("more than 8 integer return values".into()));
            }
            info.rets.push(ArgLoc::Reg(x(ri)));
            ri += 1;
        }
    }
    Ok(info)
}

/// [`forge_ir::CallConv::Go`]: integers and floats in registers only, up to
/// 64 bits each.
fn classify_go(sig: &Signature, extra_tys: &[Type]) -> Result<AbiInfo, CodegenError> {
    let refuse = || CodegenError::Abi("gocc passes scalars of up to 64 bits in registers only".into());
    if sig.variadic_from.is_some() || !extra_tys.is_empty() {
        return Err(refuse());
    }
    let place = |params: &[forge_ir::AbiParam]| {
        let (mut ints, mut floats) = (crate::regs::GO_INTS.iter(), 0..crate::regs::GO_FLOATS);
        params
            .iter()
            .map(|p| {
                if p.purpose != ArgPurpose::Normal || p.ty.bytes() > 8 {
                    return Err(refuse());
                }
                let reg = if p.ty.uses_fp_regs() { floats.next().map(v) } else { ints.next().map(|&r| x(r)) };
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

#[cfg(test)]
mod half_tests {
    use super::*;
    #[test]
    fn binary128_registers_and_overflow_area() {
        let mut params = [Type::F128; 11];
        params[8] = Type::F64;
        let sig = Signature::new(&params, &[Type::F128]);
        for platform in [Platform::Darwin, Platform::Linux] {
            let abi = classify(&sig, &[], platform).unwrap();
            for i in 0..8u8 {
                assert_eq!(abi.args[i as usize], ArgLoc::Reg(v(i)));
            }
            assert_eq!(&abi.args[8..], &[ArgLoc::Stack(0), ArgLoc::Stack(16), ArgLoc::Stack(32)]);
            assert_eq!(abi.rets.as_slice(), &[ArgLoc::Reg(v(0))]);
        }
        let mut sig = Signature::new(&[Type::F128, Type::F64, Type::F128], &[]);
        sig.variadic_from = Some(1);
        let abi = classify(&sig, &[], Platform::Darwin).unwrap();
        assert_eq!(abi.args.as_slice(), &[ArgLoc::Reg(v(0)), ArgLoc::Stack(0), ArgLoc::Stack(16)]);
        assert!(classify(&sig, &[], Platform::Windows).is_err());
    }

    #[test]
    fn half_hfa_and_darwin_variadic_slots() {
        let mut sig = Signature::new(&[Type::F16; 4], &[Type::F16]);
        sig.params[0].purpose = ArgPurpose::Aggregate { members: 4, stride: 2, align: 2 };
        let abi = classify(&sig, &[], Platform::Darwin).unwrap();
        assert_eq!(abi.args.as_slice(), &[ArgLoc::Reg(v(0)), ArgLoc::Reg(v(1)), ArgLoc::Reg(v(2)), ArgLoc::Reg(v(3))]);
        assert_eq!(abi.rets.as_slice(), &[ArgLoc::Reg(v(0))]);
        let mut sig = Signature::new(&[Type::F16, Type::F64], &[]);
        sig.variadic_from = Some(1);
        let abi = classify(&sig, &[], Platform::Darwin).unwrap();
        assert_eq!(abi.args.as_slice(), &[ArgLoc::Reg(v(0)), ArgLoc::Stack(0)]);
    }

    /// A block starts where its alignment says and has no gap, whatever its
    /// stride. Slots of 8 bytes have that alignment at least.
    #[test]
    fn blocks_start_at_their_own_alignment() {
        use Platform::{Darwin, Linux};
        let place = |ty: Type, stride, align, platform, fixed: Option<u16>| {
            let mut sig = Signature::new(&[[Type::F64; 8].as_slice(), &[Type::F32, ty, ty, Type::F32]].concat(), &[]);
            sig.params[9].purpose = ArgPurpose::Aggregate { members: 2, stride, align };
            sig.variadic_from = fixed;
            let abi = classify(&sig, &[], platform).unwrap();
            abi.args[8..].iter().map(|a| if let ArgLoc::Stack(off) = a { *off } else { panic!("{a:?}") }).collect::<Vec<_>>()
        };
        for (ty, stride, align, darwin, linux) in [
            (Type::F32, 4, 4, [0, 4, 8, 12], [0, 8, 12, 16]),
            (Type::F32, 4, 8, [0, 8, 12, 16], [0, 8, 12, 16]),
            (Type::F64, 8, 4, [0, 4, 12, 20], [0, 8, 16, 24]),
            (Type::V128, 16, 16, [0, 16, 32, 48], [0, 16, 32, 48]),
            (Type::V128, 16, 8, [0, 8, 24, 40], [0, 8, 24, 40]),
            (Type::V128, 16, 1, [0, 4, 20, 36], [0, 8, 24, 40]),
        ] {
            assert_eq!(place(ty, stride, align, Darwin, None), darwin, "{ty:?} {align}");
            assert_eq!(place(ty, stride, align, Linux, None), linux, "{ty:?} {align}");
            // An anonymous one of macOS has slots of 8 bytes too.
            assert_eq!(place(ty, stride, align, Darwin, Some(9)), linux, "{ty:?} {align}");
        }
        let mut sig = Signature::new(&[Type::F32; 2], &[]);
        sig.params[0].purpose = ArgPurpose::Aggregate { members: 2, stride: 4, align: 0 };
        assert!(classify(&sig, &[], Darwin).is_err());
    }

    #[test]
    fn win64_call_conv_rejected_on_aarch64() {
        let mut sig = Signature::new(&[Type::I64], &[Type::I64]);
        sig.call_conv = forge_ir::CallConv::Win64;
        let err = classify(&sig, &[], Platform::Linux).unwrap_err();
        assert!(err.to_string().contains("win64cc"), "{err}");
    }
}
