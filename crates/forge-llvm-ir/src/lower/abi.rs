//! LLVM function types and parameter attributes to `forge_ir::Signature`.
//!
//! Clang has already lowered the C calling convention to LLVM types: a struct
//! returned in registers is a first-class aggregate (`{ double, double }`,
//! `[2 x i64]`), an AArch64 composite argument is an array (`[2 x double]`,
//! `[2 x i64]`), a large struct is a pointer with `byval` or `sret`. What is
//! left here is the mapping LLVM's own back ends apply to those types:
//!
//! * a scalar is one Forge parameter (`zeroext`/`signext` become [`ArgExt`]);
//! * an aggregate is one parameter per scalar leaf, in memory order; on
//!   AArch64 an array of what fills a register travels as a block (all leaves
//!   in consecutive registers or all on the stack), which is Forge's
//!   [`ArgPurpose::Aggregate`] on the first leaf;
//! * on AArch64 an integer of fewer than 32 bits is an `i32`, but for some
//!   scalars ([`param_ty`]): on the stack of macOS that decides its place;
//! * on arm64 macOS `alignstack` says where such a block starts on the stack,
//!   and nothing about any other argument (Linux: [`lower_param`]);
//! * a signature where LLVM has two answers is refused ([`has_two_places`]);
//! * an aggregate return is one Forge return value per leaf.

use forge_ir::{AbiParam, ArgExt, ArgPurpose, CallConv as FCallConv, Signature};

use super::error::{LResult, ReasonKind, malformed, unsupported};
use super::target::{Arch, Target, VaListKind};
use super::ty::{Sc, leaves, lerr, sc_of};
use crate::ast::{Attr, CallConv, Function, Type};
use crate::layout::TypeLayouts;

/// How one LLVM parameter maps to Forge parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamAbi {
    /// Index of its first Forge parameter.
    pub start: usize,
    /// Scalar kind of each of its Forge parameters (one for a scalar). The
    /// parameter can be of a wider integer type ([`param_ty`]).
    pub leaves: Vec<Sc>,
    /// The LLVM type is a scalar (its value is one Forge value).
    pub scalar: bool,
    /// `zeroext` / `signext`.
    pub ext: ArgExt,
}

/// An LLVM function type with its ABI attributes, as Forge sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AbiSig {
    pub sig: Signature,
    /// One entry per LLVM parameter (fixed ones, then the variadic ones of a call).
    pub params: Vec<ParamAbi>,
    /// Scalar kind of each Forge return value (empty for `void`).
    pub ret: Vec<Sc>,
    /// The LLVM return type is a scalar.
    pub ret_scalar: bool,
    pub ret_ext: ArgExt,
}

/// One LLVM parameter: its type and attributes.
#[derive(Debug, Clone, Copy)]
pub struct ParamIn<'t, 'a> {
    pub ty: &'t Type<'a>,
    pub attrs: &'t [Attr<'a>],
}

/// Maps an LLVM calling convention to Forge's.
pub fn call_conv(cc: CallConv) -> LResult<FCallConv> {
    match cc {
        CallConv::C => Ok(FCallConv::Default),
        CallConv::Fast => Ok(FCallConv::Fast),
        CallConv::SysV64 => Ok(FCallConv::SysV64),
        CallConv::Win64 => Ok(FCallConv::Win64),
        // Who calls such a function may assume less than it promises. One that
        // others call has to keep the promise (`declare_functions`).
        CallConv::CxxFastTls => Ok(FCallConv::Default),
        // The C convention, with registers of its own for `swiftself` and
        // `swifterror` (an `ArgPurpose`), and more of them for a result.
        // `lower_sig_of` refuses what else LLVM does under this name.
        CallConv::Swift => Ok(FCallConv::Default),
        CallConv::SwiftTail => Ok(FCallConv::SwiftTail),
        other => unsupported(ReasonKind::CallingConvention, format!("{other:?}")),
    }
}

/// Whether a parameter or an argument is a Swift error register.
pub(crate) fn is_swift_error(attrs: &[Attr<'_>]) -> bool {
    attrs.iter().any(|a| matches!(a, Attr::Other("swifterror")))
}

/// Builds the Forge signature of an LLVM function type. `params` holds every
/// argument of the call (or every parameter of the definition); the first
/// `fixed` are the named ones, and `variadic` says whether the type has `...`.
#[allow(clippy::too_many_arguments)]
pub fn lower_sig(
    layouts: &mut TypeLayouts<'_, '_>,
    target: &Target,
    ret_ty: &Type<'_>,
    ret_attrs: &[Attr<'_>],
    params: &[ParamIn<'_, '_>],
    fixed: usize,
    variadic: bool,
    cc: CallConv,
) -> LResult<AbiSig> {
    lower_sig_of(layouts, target, ret_ty, ret_attrs, params, fixed, variadic, cc, false)
}

/// Whether `f`, defined here with local linkage, passes an `<N x i1>`
/// argument or result as its bits ([`lower_sig_of`]): a convention no
/// other module knows, so no other module may call it.
pub(crate) fn passes_mask_bits(f: &Function<'_>) -> bool {
    let mask = |ty: &Type<'_>| matches!(sc_of(ty), Ok(Some(Sc::Mask { .. })));
    f.cconv == CallConv::Fast && (mask(&f.ret_ty) || f.params.iter().any(|p| mask(&p.ty)))
}

/// [`lower_sig`] for a function only this module calls: a `fastcc` function
/// of local linkage, or a direct call to one (Zig's functions of
/// `callconv(.auto)`). Its `<N x i1>` arguments and results travel as their
/// bits, with 16-lane AArch64 arguments kept in a SIMD register. The
/// other masks use the integer of [`Sc::Mask`]. No other code sees the convention.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lower_sig_of(
    layouts: &mut TypeLayouts<'_, '_>,
    target: &Target,
    ret_ty: &Type<'_>,
    ret_attrs: &[Attr<'_>],
    params: &[ParamIn<'_, '_>],
    fixed: usize,
    variadic: bool,
    cc: CallConv,
    local: bool,
) -> LResult<AbiSig> {
    let call_conv = call_conv(cc)?;
    let own_masks = local && cc == CallConv::Fast;
    // Both sides of a direct, local fastcc call are ours. Pass wide vectors
    // low part first in full-width SIMD registers on AArch64.
    let own_vectors = own_masks && !variadic && target.arch == Arch::AArch64;
    let tail = cc == CallConv::SwiftTail;
    let swift = cc == CallConv::Swift || tail;
    if super::ty::i128_lanes(ret_ty).is_some() || params.iter().any(|p| super::ty::i128_lanes(p.ty).is_some()) {
        return unsupported(ReasonKind::WideVector, "vector of i128 in a function signature");
    }
    if swift && variadic {
        return unsupported(ReasonKind::CallingConvention, "variadic swiftcc function");
    }
    if tail && !ret_ty.is_void() {
        return unsupported(ReasonKind::CallingConvention, "swifttailcc function with a result");
    }
    let mut sig = Signature { params: Vec::new(), returns: Vec::new(), call_conv, variadic_from: None };
    let mut out_params = Vec::with_capacity(params.len());
    // Floating-point and vector registers used so far: a 64-bit vector past
    // them goes on the stack, where LLVM gives it an 8-byte slot and Forge a
    // 16-byte one (`v128`).
    let mut fp_regs = 0usize;
    for (i, p) in params.iter().enumerate() {
        if i == fixed {
            sig.variadic_from = Some(sig.params.len() as u16);
        }
        // What macOS passes on the stack, whatever its type.
        let anonymous = i >= fixed && target.va_list() == VaListKind::Pointer;
        let mut pa = lower_param(layouts, target, p, anonymous, &mut sig.params, own_masks)?;
        // Preserve a whole register of comparison results. A scalar
        // bitmask would require a pack and an expansion at every call.
        if own_vectors && pa.scalar && matches!(pa.leaves.as_slice(), [Sc::Mask { lanes: 16 }]) {
            sig.params[pa.start] = AbiParam::new(forge_ir::Type::V128);
        }
        if own_vectors && pa.scalar && split_vector(&mut pa.leaves) {
            sig.params.truncate(pa.start);
            sig.params.extend(pa.leaves.iter().map(|sc| AbiParam::new(sc.ty())));
        }
        let purpose = sig.params[pa.start].purpose;
        if tail && matches!(purpose, ArgPurpose::SwiftError | ArgPurpose::StructReturn) {
            return unsupported(ReasonKind::AbiAttribute, "result of a swifttailcc function");
        }
        if matches!(purpose, ArgPurpose::SwiftSelf | ArgPurpose::SwiftError | ArgPurpose::SwiftAsync) {
            if !swift || (purpose == ArgPurpose::SwiftAsync && !tail) {
                return unsupported(ReasonKind::AbiAttribute, "Swift register in another calling convention");
            }
            if sig.params[..pa.start].iter().any(|p| p.purpose == purpose) {
                return malformed("two parameters in one Swift register");
            }
        }
        let fp = pa.leaves.iter().filter(|l| l.is_float() || matches!(l, Sc::Vec { .. })).count();
        let stack = fp_regs + fp > 8 || anonymous;
        if pa.leaves.iter().any(is_short) {
            return unsupported(ReasonKind::WideVector, "vector argument narrower than 64 bits or of three lanes");
        }
        if stack && pa.leaves.iter().any(|l| l.vec_bits() == Some(64)) {
            return unsupported(ReasonKind::AbiAttribute, "64-bit vector argument passed on the stack");
        }
        // A variadic function takes even its named ones on the stack.
        if pa.leaves.iter().any(is_wide) && (!wide_registers(target, cc, pa.scalar) || stack || variadic) {
            return unsupported(ReasonKind::WideVector, "argument wider than 128 bits");
        }
        // An AArch64 composite that does not fit ends the use of registers.
        fp_regs = if fp_regs + fp > 8 && !pa.scalar { 8 } else { fp_regs + fp };
        out_params.push(pa);
    }
    if variadic && sig.variadic_from.is_none() {
        sig.variadic_from = Some(sig.params.len() as u16);
    }
    if !target.optimized_clang && has_two_places(target, &sig, &out_params, fixed) {
        return unsupported(
            ReasonKind::AbiAttribute,
            "i1, i8 or i16 member of an argument, or array of one member with alignstack, with two places on the stack of macOS in clang",
        );
    }
    // Returns.
    let mut ret = Vec::new();
    let mut ret_scalar = true;
    let mut ret_ext = ArgExt::None;
    if !ret_ty.is_void() {
        for a in ret_attrs {
            match a {
                Attr::ZeroExt => ret_ext = ArgExt::Zext,
                Attr::SignExt => ret_ext = ArgExt::Sext,
                Attr::InReg => return unsupported(ReasonKind::AbiAttribute, "inreg return"),
                _ => {}
            }
        }
        match sc_of(ret_ty)? {
            Some(Sc::Mask { .. }) if !own_masks => return unsupported(ReasonKind::VectorMask, "returned <N x i1>"),
            Some(sc) => ret.push(sc),
            None => {
                ret_scalar = false;
                for (sc, _) in leaves(layouts, ret_ty)? {
                    if matches!(sc, Sc::Mask { .. }) {
                        return unsupported(ReasonKind::VectorMask, "<N x i1> in a returned aggregate");
                    }
                    ret.push(sc);
                }
            }
        }
        if own_vectors && ret_scalar {
            split_vector(&mut ret);
        }
        check_return_regs(target, &ret, cc)?;
        if ret.iter().any(is_short) {
            return unsupported(ReasonKind::WideVector, "returned vector narrower than 64 bits or of three lanes");
        }
        if ret.iter().any(is_wide) && !wide_registers(target, cc, ret_scalar) {
            return unsupported(ReasonKind::WideVector, "return value wider than 128 bits");
        }
        for (k, sc) in ret.iter().enumerate() {
            let ext = if k == 0 && ret_scalar { int_ext(sc.ty(), ret_ext) } else { ArgExt::None };
            sig.returns.push(AbiParam::ext(sc.ty(), ext));
        }
    }
    if swift && sig.params.iter().chain(&sig.returns).any(|p| p.ty == forge_ir::Type::F128) {
        return unsupported(ReasonKind::FloatFormat, "fp128 in a non-C register convention");
    }
    if swift && sig.params.iter().any(|p| p.purpose == ArgPurpose::StructReturn) {
        if !ret.is_empty() {
            return unsupported(ReasonKind::AbiAttribute, "swiftcc function with both sret and a result");
        }
        if target.arch == Arch::X86_64 {
            // The pointer goes in another register than in C.
            sig.call_conv = FCallConv::Swift;
        }
    }
    if sig.params.iter().any(|p| p.purpose == ArgPurpose::SwiftError) {
        // (Not one of `ret`: it is no part of the value LLVM returns.)
        sig.returns.push(AbiParam::with_purpose(forge_ir::Type::I64, ArgPurpose::SwiftError));
    }
    Ok(AbiSig { sig, params: out_params, ret, ret_scalar, ret_ext })
}

/// A scalar LLVM vector is represented by two or four ABI leaves.
fn split_vector(leaves: &mut Vec<Sc>) -> bool {
    let [Sc::Vec { elem, lanes }] = leaves[..] else { return false };
    let n = lanes * elem.bits() / 128;
    if n < 2 {
        return false;
    }
    leaves.clear();
    leaves.resize(n as usize, Sc::Vec { elem, lanes: lanes / n });
    true
}

/// A vector of less than 64 bits or of three lanes, which each target widens
/// in its own way.
fn is_short(sc: &Sc) -> bool {
    sc.vec_bits().is_some_and(|b| b < 64 || !b.is_power_of_two())
}

/// A vector of more than 128 bits.
fn is_wide(sc: &Sc) -> bool {
    sc.vec_bits().is_some_and(|b| b > 128)
}

/// True if a value with vectors of more than 128 bits travels in one
/// register: `__m256` and `__m512` alone do on x86-64 System V.
fn wide_registers(target: &Target, cc: CallConv, scalar: bool) -> bool {
    target.arch == Arch::X86_64 && cc != CallConv::Win64 && scalar
}

/// The type of the Forge parameter for `sc`, a scalar argument or a leaf of
/// an aggregate one.
///
/// LLVM's AArch64 back end makes an `i32` of every integer of fewer bits; only
/// `zeroext` and `signext` say what the other bits are. On the stack, an `i1`,
/// `i8` or `i16` that is the whole argument has its own size again. A member
/// of an aggregate does not, nor does an odd width (`_BitInt(7)` in C): macOS
/// has these 4 bytes apart. (Every slot is of 8 bytes on Linux.) That is
/// SelectionDAG; for the members GlobalISel has another idea
/// ([`has_two_places`]).
fn param_ty(target: &Target, sc: Sc, scalar: bool) -> forge_ir::Type {
    match sc {
        Sc::Int(bits) if target.arch == Arch::AArch64 && bits < 32 && !(scalar && matches!(bits, 1 | 8 | 16)) => forge_ir::Type::I32,
        _ => sc.ty(),
    }
}

/// Whether LLVM has two places on the stack of macOS for one of the first
/// `fixed` parameters of `sig`.
///
/// Its two instruction selectors disagree about an `i1`, `i8` or `i16` member
/// of an aggregate: it takes 4 bytes in SelectionDAG, as in Forge, and its own
/// size, as if it were the whole argument, in GlobalISel. They disagree about
/// an array of one member with `alignstack` too (`struct { float x; }` in C
/// with `-mabi=aapcs`): a block that starts where the attribute says in
/// SelectionDAG, as in Forge, and the member alone, without the attribute, in
/// GlobalISel. For macOS `clang` has the first at `-O1` and above and the
/// second at `-O0`, except for a function GlobalISel gives up. Nothing in a
/// module tells which one is on the other side of a call, and the wrong one
/// reads other values without an error. So neither is chosen, whatever the
/// linkage: the address of a local function can reach another module too.
/// (`forge cc` does choose the first one, Forge's own: it stands for a `clang`
/// that has it, [`super::LowerOptions::optimized_clang`].)
///
/// Members in registers, or whose place is the same either way, are no
/// problem. Nor are anonymous arguments: both selectors have the same places
/// in one, and the first starts at a multiple of 8 bytes, which is the same
/// one if the last named argument had one place.
///
/// The registers and the packing are those of `forge_aarch64::abi::classify`.
fn has_two_places(target: &Target, sig: &Signature, params: &[ParamAbi], fixed: usize) -> bool {
    let own_ty = |sc: Sc| param_ty(target, sc, true);
    let two_sizes = |pa: &ParamAbi| !pa.scalar && pa.leaves.iter().any(|&sc| own_ty(sc) != param_ty(target, sc, false));
    let two_starts = |pa: &ParamAbi| matches!(sig.params[pa.start].purpose, ArgPurpose::Aggregate { members: 1, .. });
    // Almost every signature ends here.
    if target.arch != Arch::AArch64 || !target.macho() || !params.iter().take(fixed).any(|pa| two_sizes(pa) || two_starts(pa)) {
        return false;
    }
    let (mut ints, mut fps) = (0u32, 0u32);
    // Where the next argument on the stack can start, for each selector.
    let (mut dag, mut gisel) = (0u32, 0u32);
    for pa in params.iter().take(fixed) {
        let abi = &sig.params[pa.start..];
        // A block is in registers if they all are there, and else on the
        // stack, from where each selector starts it and without a gap.
        let (mut together, mut block) = match abi.first().map(|p| p.purpose) {
            Some(ArgPurpose::Normal) => (1, None),
            Some(ArgPurpose::Aggregate { members, stride, align }) => {
                (u32::from(members), Some((u32::from(align), u32::from(if members == 1 { stride } else { align }))))
            }
            // In a register that is not one of the eight.
            _ => continue,
        };
        for (p, sc) in abi.iter().zip(&pa.leaves) {
            let regs = if p.ty.uses_fp_regs() { &mut fps } else { &mut ints };
            let takes = if p.ty == forge_ir::Type::I128 { 2 } else { 1 };
            if *regs + takes.max(together) <= 8 {
                *regs += takes;
                together = 1;
                continue;
            }
            // Nothing after it is in a register of this kind.
            *regs = 8;
            let (size, own) = (p.ty.bytes(), own_ty(*sc).bytes());
            let (to, own_to) = block.unwrap_or((size, own));
            block = block.map(|_| (1, 1));
            (dag, gisel) = (dag.next_multiple_of(to), gisel.next_multiple_of(own_to));
            if dag != gisel {
                return true;
            }
            (dag, gisel) = (dag + size, gisel + own);
        }
    }
    false
}

/// The extension Forge applies, only for integers narrower than 32 bits.
/// (an odd width held in an `i32` is extended within it by the caller).
fn int_ext(ty: forge_ir::Type, ext: ArgExt) -> ArgExt {
    if ty.is_int() && ty.bits() < 32 { ext } else { ArgExt::None }
}

/// LLVM returns an aggregate in registers only while they last; beyond that it
/// demotes the return to a hidden pointer Forge does not add. AArch64 has eight
/// integer and eight vector registers. x86-64 has `rax`, `rdx` and then `rcx`
/// for integers, in `ccc` and `fastcc` alike (`RetCC_X86Common`): one more than
/// the C ABI ever uses, but Blood returns its 24-byte values in all three. It
/// has `xmm0` and `xmm1` for `float` and `double`, and `xmm2` in `fastcc` only
/// (`RetCC_X86_32_Fast`, which LLVM tries next): a third one of `ccc` is on the
/// x87 stack. `swiftcc` has four of each there, and Swift never asks for more.
fn check_return_regs(target: &Target, ret: &[Sc], cc: CallConv) -> LResult<()> {
    let (mut ints, mut fps, mut scalars) = (0usize, 0usize, true);
    for sc in ret {
        scalars &= !matches!(sc, Sc::Vec { .. }) && sc.ty() != forge_ir::Type::F16;
        match sc {
            Sc::Int(bits) if *bits > 64 => ints += 2,
            s if s.is_float() || matches!(s, Sc::Vec { .. }) => fps += 1,
            _ => ints += 1,
        }
    }
    let (max_int, max_fp) = match target.arch {
        _ if matches!(cc, CallConv::Swift | CallConv::SwiftTail) => (4, 4),
        Arch::X86_64 if cc == CallConv::Fast && scalars => (3, 3),
        Arch::X86_64 => (3, 2),
        Arch::AArch64 => (8, 8),
    };
    if ints > max_int || fps > max_fp {
        return unsupported(ReasonKind::AbiAttribute, format!("return value in {ints} integer and {fps} vector registers"));
    }
    Ok(())
}

fn lower_param(
    layouts: &mut TypeLayouts<'_, '_>,
    target: &Target,
    p: &ParamIn<'_, '_>,
    anonymous: bool,
    out: &mut Vec<AbiParam>,
    own_masks: bool,
) -> LResult<ParamAbi> {
    let start = out.len();
    let mut ext = ArgExt::None;
    let mut byval: Option<&Type<'_>> = None;
    let mut sret = false;
    let mut own_reg = None;
    let mut align = 0u64;
    let mut aligned_16 = false;
    let mut block_align = None;
    for a in p.attrs {
        match a {
            Attr::ZeroExt => ext = ArgExt::Zext,
            Attr::SignExt => ext = ArgExt::Sext,
            Attr::InReg => return unsupported(ReasonKind::AbiAttribute, "inreg"),
            Attr::ByVal(Some(t)) => byval = Some(t),
            Attr::ByVal(None) => return unsupported(ReasonKind::AbiAttribute, "byval without a type"),
            Attr::StructRet(_) => sret = true,
            Attr::ByRef(_) => return unsupported(ReasonKind::AbiAttribute, "byref"),
            Attr::Preallocated(_) => return unsupported(ReasonKind::AbiAttribute, "preallocated"),
            Attr::InAlloca(_) => return unsupported(ReasonKind::AbiAttribute, "inalloca"),
            Attr::Align(n) => align = *n,
            // Clang writes it on every C structure of `float`s or vectors, with
            // the calling convention of Linux or with `-mabi=aapcs` for macOS.
            // 16 is on one of 128-bit vectors (`uint8x16x2_t`), whose slots
            // have that alignment as they are.
            //
            // On Linux it only moves a block of 128-bit vectors (a packed
            // structure in C), from a multiple of 16 bytes to one of 8. Rust
            // passes that structure at 16, in rustc as in Forge, and nothing
            // here says which language is on the other side. Forge has its C
            // where its Rust is: not where Clang and GCC have it.
            Attr::AlignStack(n) => match n {
                Some(n @ (1 | 2 | 4 | 8)) if target.arch == Arch::AArch64 => block_align = target.macho().then_some(*n as u8),
                Some(16) if target.arch == Arch::AArch64 => aligned_16 = true,
                _ => return unsupported(ReasonKind::AbiAttribute, "alignstack"),
            },
            Attr::Other("swiftself") => own_reg = Some(ArgPurpose::SwiftSelf),
            Attr::Other("swifterror") => own_reg = Some(ArgPurpose::SwiftError),
            Attr::Other("swiftasync") => own_reg = Some(ArgPurpose::SwiftAsync),
            // (`swiftcoro` is the register of the allocator of a coroutine.)
            Attr::Other(w) if matches!(*w, "swiftcoro" | "nest") => {
                return unsupported(ReasonKind::AbiAttribute, *w);
            }
            _ => {}
        }
    }
    if aligned_16 {
        let vectors = match sc_of(p.ty)? {
            Some(sc) => sc.vec_bits() == Some(128),
            None => leaves(layouts, p.ty)?.iter().all(|(sc, _)| sc.vec_bits() == Some(128)),
        };
        if !vectors {
            return unsupported(ReasonKind::AbiAttribute, "alignstack");
        }
    }
    if let Some(t) = byval {
        if target.arch != Arch::X86_64 {
            return unsupported(ReasonKind::AbiAttribute, "byval on AArch64");
        }
        if !p.ty.is_ptr() {
            return unsupported(ReasonKind::AbiAttribute, "byval on a non-pointer");
        }
        let size = layouts.size_of(t).map_err(lerr)?;
        let natural = layouts.abi_align_of(t).map_err(lerr)?;
        let align = if align != 0 { align } else { natural };
        let (Ok(size), Ok(align)) = (u32::try_from(size), u32::try_from(align)) else {
            return unsupported(ReasonKind::AbiAttribute, "byval object too large");
        };
        out.push(AbiParam { ty: forge_ir::Type::I64, ext: ArgExt::None, purpose: ArgPurpose::ByVal { size, align } });
        return Ok(ParamAbi { start, leaves: vec![Sc::Ptr], scalar: true, ext: ArgExt::None });
    }
    if let Some(purpose) = own_reg {
        let sc = sc_of(p.ty)?;
        let fits = match sc {
            Some(Sc::Ptr) => true,
            Some(Sc::Int(64)) => purpose == ArgPurpose::SwiftSelf,
            _ => false,
        };
        let (Some(sc), true) = (sc, fits && !sret) else {
            return unsupported(ReasonKind::AbiAttribute, "Swift register with something else than a pointer");
        };
        out.push(AbiParam::with_purpose(forge_ir::Type::I64, purpose));
        return Ok(ParamAbi { start, leaves: vec![sc], scalar: true, ext: ArgExt::None });
    }
    if sret {
        if !p.ty.is_ptr() {
            return unsupported(ReasonKind::AbiAttribute, "sret on a non-pointer");
        }
        out.push(AbiParam::sret_for(forge_ir::Type::I64));
        return Ok(ParamAbi { start, leaves: vec![Sc::Ptr], scalar: true, ext: ArgExt::None });
    }
    match sc_of(p.ty)? {
        Some(Sc::Mask { .. }) if !own_masks => unsupported(ReasonKind::VectorMask, "<N x i1> argument"),
        Some(sc) => {
            let ty = param_ty(target, sc, true);
            out.push(AbiParam::ext(ty, int_ext(ty, ext)));
            Ok(ParamAbi { start, leaves: vec![sc], scalar: true, ext })
        }
        None => {
            let ls: Vec<Sc> = leaves(layouts, p.ty)?.into_iter().map(|(sc, _)| sc).collect();
            if ls.is_empty() {
                return unsupported(ReasonKind::AbiAttribute, "empty aggregate argument");
            }
            if ls.iter().any(|s| matches!(s, Sc::Mask { .. })) {
                return unsupported(ReasonKind::VectorMask, "<N x i1> in an aggregate argument");
            }
            for sc in &ls {
                out.push(AbiParam::new(param_ty(target, *sc, false)));
            }
            // `alignstack` moves a block and nothing else. For one of LLVM's
            // selectors an array of a single member is a block too, unless it
            // is of `i32` or less, as below ([`has_two_places`]).
            if let (Some(align), [sc], Type::Array(..)) = (block_align, ls.as_slice(), p.ty)
                && sc.vec_bits() != Some(64)
            {
                let ty = out[start].ty;
                match ty.bytes() as u8 {
                    size if ty == forge_ir::Type::I32 || size == align => {}
                    // (An anonymous one has two places with any `align`.)
                    16 if anonymous || ty == forge_ir::Type::I128 => return unsupported(ReasonKind::AbiAttribute, "alignstack"),
                    _ if anonymous => {}
                    stride => out[start].purpose = ArgPurpose::Aggregate { members: 1, stride, align },
                }
            }
            if target.arch == Arch::AArch64 && matches!(p.ty, Type::Array(..)) && ls.len() > 1 {
                let ty = out[start].ty;
                let narrow = ty == forge_ir::Type::I32;
                let same = ls.iter().all(|s| *s == ls[0]);
                // LLVM keeps an array together, but not one of `i32`: each is
                // an argument of its own then, in a register while there is
                // one. (`CC_AArch64_Custom_Block`; the anonymous arguments of
                // macOS have `CC_AArch64_Custom_Stack_Block`, for any type.)
                if narrow && same && !anonymous {
                    return Ok(ParamAbi { start, leaves: ls, scalar: false, ext: ArgExt::None });
                }
                let stride = if narrow { 4 } else { ls[0].store_bytes() };
                // 64-bit vectors go to one register each. The caller refuses
                // the ones that would go on the stack.
                let short = ls[0].vec_bits() == Some(64);
                if !same || ls.len() > 4 || (ty.bytes() != stride && !short) || ty == forge_ir::Type::I128 {
                    return unsupported(ReasonKind::AbiAttribute, format!("argument of type [{} x {:?}]", ls.len(), ls[0]));
                }
                if short {
                    return Ok(ParamAbi { start, leaves: ls, scalar: false, ext: ArgExt::None });
                }
                let stride = stride as u8;
                out[start].purpose = ArgPurpose::Aggregate { members: ls.len() as u8, stride, align: block_align.unwrap_or(stride) };
            }
            Ok(ParamAbi { start, leaves: ls, scalar: false, ext: ArgExt::None })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::DataLayout;
    use rustc_hash::FxHashMap;

    #[test]
    fn alignstack_says_where_a_block_starts() {
        let dl = DataLayout::parse("e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128").unwrap();
        let named = FxHashMap::default();
        let mut layouts = TypeLayouts::new(&dl, &named);
        let [arm, mac, x86] =
            ["aarch64-unknown-linux-gnu", "arm64-apple-macosx15.0.0", "x86_64-unknown-linux-gnu"].map(|t| Target::parse(t).unwrap());
        let vector = Type::Vector { count: 16, scalable: false, elem: Box::new(Type::Int(8)) };
        let vectors = Type::Array(2, Box::new(vector.clone()));
        let floats = Type::Array(2, Box::new(Type::Float));
        let mut sig = |target: &Target, ty: &Type<'_>, align: Option<u64>| {
            let attrs: Vec<Attr<'_>> = align.map(|n| Attr::AlignStack(Some(n))).into_iter().collect();
            // Five of them: the last ones are on the stack.
            let params = [ParamIn { ty, attrs: &attrs }; 5];
            lower_sig(&mut layouts, target, &Type::Void, &[], &params, 5, false, CallConv::C).map(|s| s.sig)
        };
        for arm in [&arm, &mac] {
            for ty in [&vector, &vectors] {
                assert_eq!(sig(arm, ty, Some(16)).unwrap(), sig(arm, ty, None).unwrap());
                assert!(sig(arm, ty, Some(32)).is_err());
            }
            for (ty, stride) in [(&floats, 4), (&vectors, 16)] {
                for attr in [None, Some(1), Some(2), Some(4), Some(8)] {
                    let align = attr.filter(|_| arm.macho()).map_or(stride, |n| n as u8);
                    assert_eq!(sig(arm, ty, attr).unwrap().params[0].purpose, ArgPurpose::Aggregate { members: 2, stride, align });
                }
            }
            assert!(sig(arm, &floats, Some(16)).is_err());
            assert!(sig(arm, &Type::Int(128), Some(16)).is_err());
            // LLVM looks at it for blocks only.
            let pair = Type::Struct { packed: false, fields: vec![Type::Float, Type::Float] };
            let words = Type::Array(2, Box::new(Type::Int(32)));
            for ty in [&Type::Float, &Type::Int(64), &vector, &pair, &words, &Type::Array(1, Box::new(Type::Int(32)))] {
                assert_eq!(sig(arm, ty, Some(8)).unwrap(), sig(arm, ty, None).unwrap(), "{ty:?}");
            }
            assert!(sig(arm, &floats, Some(3)).is_err());
        }
        assert!(sig(&x86, &Type::Int(64), Some(8)).is_err());
    }

    /// What decides the place of a narrow integer: its type here, and that
    /// only arrays of what fills a register stay together.
    #[test]
    fn aarch64_narrow_integers_are_arguments_of_32_bits() {
        use forge_ir::Type::{F16, I8, I16, I32, I64};
        let dl = DataLayout::parse("e-m:o-i64:64-i128:128-n32:64-S128").unwrap();
        let named = FxHashMap::default();
        let mut layouts = TypeLayouts::new(&dl, &named);
        let int = |bits| Type::Int(bits);
        let array = |n, bits| Type::Array(n, Box::new(Type::Int(bits)));
        let pair = Type::Struct { packed: false, fields: vec![int(16), int(8)] };
        let block = |members, stride| ArgPurpose::Aggregate { members, stride, align: stride };
        let [mac, linux, x86] =
            ["arm64-apple-macosx15.0.0", "aarch64-unknown-linux-gnu", "x86_64-apple-macosx15.0.0"].map(|t| Target::parse(t).unwrap());
        let mut params = |target: &Target, ty: &Type<'_>, attr: Option<Attr<'_>>, fixed| {
            let attrs: Vec<Attr<'_>> = attr.into_iter().collect();
            let s = lower_sig(&mut layouts, target, &Type::Void, &[], &[ParamIn { ty, attrs: &attrs }], fixed, fixed == 0, CallConv::C)?;
            Ok::<_, crate::LowerError>((s.sig.params[0].purpose, s.sig.params.iter().map(|p| (p.ty, p.ext)).collect::<Vec<_>>()))
        };
        let (alone, no) = (ArgPurpose::Normal, ArgExt::None);
        for target in [&mac, &linux] {
            for (ty, purpose, want) in [
                (int(1), alone, vec![I8]),
                (int(7), alone, vec![I32]),
                (int(8), alone, vec![I8]),
                (int(12), alone, vec![I32]),
                (int(16), alone, vec![I16]),
                (pair.clone(), alone, vec![I32; 2]),
                (array(4, 16), alone, vec![I32; 4]),
                (array(6, 8), alone, vec![I32; 6]),
                (array(3, 24), alone, vec![I32; 3]),
                (array(4, 32), alone, vec![I32; 4]),
                (array(3, 64), block(3, 8), vec![I64; 3]),
                (Type::Array(2, Box::new(Type::Half)), block(2, 2), vec![F16; 2]),
            ] {
                let want = want.into_iter().map(|t| (t, no)).collect();
                assert_eq!(params(target, &ty, None, 1).unwrap(), (purpose, want), "{ty:?}");
            }
            assert_eq!(params(target, &int(8), Some(Attr::SignExt), 1).unwrap().1, [(I8, ArgExt::Sext)]);
            assert_eq!(params(target, &int(7), Some(Attr::SignExt), 1).unwrap().1, [(I32, no)]);
            assert!(params(target, &array(2, 48), None, 1).is_err());
        }
        // An anonymous argument of macOS is together in memory, whatever it is.
        assert_eq!(params(&mac, &array(4, 16), None, 0).unwrap(), (block(4, 4), vec![(I32, no); 4]));
        assert_eq!(params(&linux, &array(4, 16), None, 0).unwrap(), (alone, vec![(I32, no); 4]));
        assert!(params(&mac, &array(5, 32), None, 0).is_err());
        // x86-64 has slots of 8 bytes.
        assert_eq!(params(&x86, &array(4, 16), None, 1).unwrap(), (alone, vec![(I16, no); 4]));
        assert_eq!(params(&x86, &int(7), Some(Attr::ZeroExt), 1).unwrap().1, [(I8, ArgExt::Zext)]);
    }

    #[test]
    fn aarch64_composites_and_x86_returns() {
        let dl = DataLayout::parse("e-m:o-i64:64-i128:128-n32:64-S128").unwrap();
        let named = FxHashMap::default();
        let mut layouts = TypeLayouts::new(&dl, &named);
        let a64 = Target::parse("arm64-apple-macosx15.0.0").unwrap();
        let arr = Type::Array(2, Box::new(Type::Double));
        let p = [ParamIn { ty: &arr, attrs: &[] }];
        let s = lower_sig(&mut layouts, &a64, &Type::Void, &[], &p, 1, false, CallConv::C).unwrap();
        assert_eq!(s.sig.params.len(), 2);
        assert_eq!(s.sig.params[0].purpose, ArgPurpose::Aggregate { members: 2, stride: 8, align: 8 });
        let x86 = Target::parse("x86_64-unknown-linux-gnu").unwrap();
        let three = Type::Struct { packed: false, fields: vec![Type::Double, Type::Double, Type::Double] };
        assert!(lower_sig(&mut layouts, &x86, &three, &[], &[], 0, false, CallConv::C).is_err());
        let two = Type::Struct { packed: false, fields: vec![Type::Int(64), Type::Double] };
        let s = lower_sig(&mut layouts, &x86, &two, &[], &[], 0, false, CallConv::C).unwrap();
        assert_eq!(s.sig.returns.len(), 2);
        // Three integer registers in every convention but Swift's, and no
        // fourth: LLVM returns that through a hidden pointer. An `i128` takes
        // two of them, whatever comes before it.
        let ints = |bits: &[u32]| Type::Struct { packed: false, fields: bits.iter().map(|&b| Type::Int(b)).collect() };
        for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-macosx15.0.0"] {
            let x86 = Target::parse(triple).unwrap();
            for cc in [CallConv::C, CallConv::Fast] {
                let mut sig = |ty: &Type<'_>| lower_sig(&mut layouts, &x86, ty, &[], &[], 0, false, cc).map(|s| s.sig.returns.len());
                for (bits, returns) in [(&[64, 64, 64][..], 3), (&[8, 32, 64], 3), (&[64, 128], 2), (&[128, 64], 2)] {
                    assert_eq!(sig(&ints(bits)).unwrap(), returns, "{cc:?} {bits:?}");
                }
                for bits in [&[64, 64, 64, 64][..], &[8, 8, 8, 8], &[128, 128], &[64, 128, 64]] {
                    assert!(sig(&ints(bits)).is_err(), "{cc:?} {bits:?}");
                }
            }
        }
        // The third `double` is in a vector register in `fastcc` only.
        let floats = |ty: Type<'static>, n| Type::Struct { packed: false, fields: vec![ty; n] };
        let mut sig = |ty: &Type<'_>, cc| lower_sig(&mut layouts, &x86, ty, &[], &[], 0, false, cc).map(|s| s.sig.returns.len());
        for ty in [Type::Double, Type::Float] {
            assert_eq!(sig(&floats(ty.clone(), 3), CallConv::Fast).unwrap(), 3);
            assert!(sig(&floats(ty.clone(), 4), CallConv::Fast).is_err());
            assert!(sig(&floats(ty, 3), CallConv::C).is_err());
        }
        let vector = Type::Vector { count: 2, scalable: false, elem: Box::new(Type::Double) };
        assert!(sig(&floats(vector, 3), CallConv::Fast).is_err());
        let b = Type::Int(1);
        let attrs = [Attr::ZeroExt];
        let p = [ParamIn { ty: &b, attrs: &attrs }];
        let s = lower_sig(&mut layouts, &x86, &b, &attrs, &p, 1, true, CallConv::C).unwrap();
        assert_eq!(s.sig.params[0].ext, ArgExt::Zext);
        assert_eq!(s.sig.returns[0].ext, ArgExt::Zext);
        assert_eq!(s.sig.variadic_from, Some(1));
        let attrs = [Attr::InReg];
        let p = [ParamIn { ty: &b, attrs: &attrs }];
        assert!(lower_sig(&mut layouts, &x86, &Type::Void, &[], &p, 1, false, CallConv::C).is_err());
        assert!(lower_sig(&mut layouts, &x86, &Type::Void, &[], &[], 0, false, CallConv::Other(92)).is_err());
    }
}
