//! Portable SIMD intrinsics (`simd_*`) and target LLVM vector intrinsics.

use forge_ir::{BinaryOp, FloatCC, IntCC, MemFlags, Type, UnaryOp, Value, VecShape};
use rustc_abi::BackendRepr;
use rustc_middle::mir::ConstValue;
use rustc_middle::mir::interpret::{alloc_range, read_target_uint};
use rustc_middle::mir::{self, Operand};
use rustc_middle::ty::layout::{HasTypingEnv, TyAndLayout};
use rustc_middle::ty::{self, Ty};
use rustc_span::{Span, Spanned, Symbol};

use crate::base::{FunctionCx, codegen_operand};
use crate::place::{CPlace, CValue, Pointer};

mod avx512;
mod widening;

pub(crate) use widening::{Chains as WideningChains, codegen_chain_step, find_chains};

/// IR type used for packed in-body copies of a SIMD vector (stack-to-stack /
/// `CValue::load_scalar`). Cross-function ABI lowering lives in `crate::abi`.
pub(crate) fn simd_copy_type(tcx: ty::TyCtxt<'_>, layout: TyAndLayout<'_>) -> Type {
    match layout.size.bytes() {
        1 => Type::I8,
        2 => Type::I16,
        4 => Type::I32,
        8 => Type::F64,
        16 => Type::V128,
        32 if tcx.sess.target.arch == rustc_target::spec::Arch::X86_64 => Type::V256,
        64 if tcx.sess.target.arch == rustc_target::spec::Arch::X86_64 => Type::V512,
        n => tcx.dcx().fatal(format!(
            "rustc_codegen_forge: {n}-byte SIMD vectors ({}) are not supported yet",
            layout.ty
        )),
    }
}

struct Lanes<'tcx> {
    count: u64,
    layout: TyAndLayout<'tcx>,
    ty: Type,
}

fn lanes<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>) -> Lanes<'tcx> {
    let (count, lane_ty) = ty.simd_size_and_type(fx.tcx);
    let layout = fx.layout_of(lane_ty);
    let ir = match layout.backend_repr {
        BackendRepr::Scalar(_) if fx.tcx.sess.target.arch == rustc_target::spec::Arch::X86_64
            && matches!(lane_ty.kind(), ty::Float(ty::FloatTy::F16)) => Type::I16,
        BackendRepr::Scalar(s) => fx.scalar_ty(s),
        _ => panic!("non-scalar SIMD lane"),
    };
    Lanes { count, layout, ty: ir }
}

fn lane_ptr(fx: &mut FunctionCx<'_, '_, '_>, base: Pointer, l: &Lanes<'_>, i: u64) -> Pointer {
    base.offset_i64(fx, (i * l.layout.size.bytes()) as i64)
}

fn read_lane(fx: &mut FunctionCx<'_, '_, '_>, base: Pointer, l: &Lanes<'_>, i: u64) -> Value {
    let p = lane_ptr(fx, base, l, i);
    p.load(fx, l.ty, MemFlags::default())
}

fn write_lane(fx: &mut FunctionCx<'_, '_, '_>, base: Pointer, l: &Lanes<'_>, i: u64, v: Value) {
    let p = lane_ptr(fx, base, l, i);
    p.store(fx, v, MemFlags::default())
}

fn mem<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, v: CValue<'tcx>) -> Pointer {
    v.force_stack(fx).0
}

/// Destination memory for a SIMD result; writes go through a temporary if `ret` is not memory.
struct Dest<'tcx> {
    ret: CPlace<'tcx>,
    tmp: Option<CPlace<'tcx>>,
    ptr: Pointer,
}

fn dest<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, ret: CPlace<'tcx>) -> Dest<'tcx> {
    match ret.try_to_ptr() {
        Some(ptr) => Dest { ret, tmp: None, ptr },
        None => {
            let tmp = CPlace::new_stack_slot(fx, ret.layout());
            Dest { ret, tmp: Some(tmp), ptr: tmp.to_ptr() }
        }
    }
}

fn finish_dest<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, d: Dest<'tcx>) {
    if let Some(tmp) = d.tmp {
        let v = tmp.to_cvalue(fx);
        d.ret.write_cvalue(fx, v);
    }
}

fn bool_to_mask(fx: &mut FunctionCx<'_, '_, '_>, b: Value, ty: Type) -> Value {
    let w = fx.bcx.int_cast(b, ty.as_int(), false);
    let m = fx.bcx.unary(UnaryOp::Ineg, ty.as_int(), w);
    fx.bitcast_to(m, ty)
}

fn is_signed(ty: Ty<'_>) -> bool {
    matches!(ty.kind(), ty::Int(_))
}

/// Extracts an integer constant value through `Trunc`/`Uext`/`Sext` chains.
fn const_int_bits(func: &forge_ir::Function, v: Value) -> Option<(u64, u32)> {
    let mask = |bits: u32| if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    match *func.value_inst_data(v)? {
        forge_ir::InstData::Iconst { ty, imm } if ty.is_int() && ty.bits() <= 64 => Some((imm as u64 & mask(ty.bits()), ty.bits())),
        forge_ir::InstData::Unary { op: UnaryOp::Trunc, ty, arg } if ty.is_int() && ty.bits() <= 64 => {
            Some((const_int_bits(func, arg)?.0 & mask(ty.bits()), ty.bits()))
        }
        forge_ir::InstData::Unary { op: UnaryOp::Uext, ty, arg } if ty.is_int() && ty.bits() <= 64 => {
            Some((const_int_bits(func, arg)?.0, ty.bits()))
        }
        forge_ir::InstData::Unary { op: UnaryOp::Sext, ty, arg } if ty.is_int() && ty.bits() <= 64 => {
            let (val, from_bits) = const_int_bits(func, arg)?;
            let shift = 64 - from_bits;
            Some(((((val << shift) as i64 >> shift) as u64) & mask(ty.bits()), ty.bits()))
        }
        _ => None,
    }
}

/// Extracts an integer constant operand, looking through integer cast chains.
fn const_int_operand(func: &forge_ir::Function, v: Value) -> Option<i64> {
    const_int_bits(func, v).map(|(val, _)| val as i64)
}

/// Alignment flags for `simd_masked_load` / `simd_masked_store` from the
/// `const ALIGN: SimdAlign` generic argument (`0 = Unaligned`, `1 = Element`,
/// `2 = Vector`). Never sets `NOTRAP`: masked-off lanes may point anywhere.
fn simd_align_flags<'tcx>(args: crate::intrinsics::GenericArgs<'tcx>, idx: usize) -> MemFlags {
    #[cfg(all(forge_rustc_1_100, not(forge_rustc_1_102)))]
    use rustc_middle::ty::consts::ConstExt;
    if args.len() <= idx {
        return MemFlags::default();
    }
    let discr = args.const_at(idx).to_value().to_branch()[0].to_leaf();
    match discr.to_bits(discr.size()) {
        1 | 2 => MemFlags::ALIGNED,
        _ => MemFlags::default(),
    }
}

fn const_operand_bytes<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, op: &Operand<'tcx>, len: u64) -> Option<Vec<u8>> {
    let c = op.constant()?;
    let cv = fx.monomorphize(c.const_);
    let val = cv.eval(fx.tcx, fx.typing_env(), c.span).ok()?;
    match val {
        ConstValue::Indirect { alloc_id, offset } => {
            let alloc = fx.tcx.global_alloc(alloc_id).unwrap_memory();
            let bytes = alloc
                .inner()
                .get_bytes_strip_provenance(fx, alloc_range(offset, rustc_abi::Size::from_bytes(len)))
                .ok()?;
            Some(bytes.to_vec())
        }
        ConstValue::Scalar(rustc_middle::mir::interpret::Scalar::Int(i)) => {
            let size = i.size().bytes();
            if len > size {
                return None;
            }
            Some(i.to_bits(i.size()).to_le_bytes()[..len as usize].to_vec())
        }
        _ => None,
    }
}

fn const_operand_u128<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, op: &Operand<'tcx>) -> Option<u128> {
    let c = op.constant()?;
    let cv = fx.monomorphize(c.const_);
    match cv.eval(fx.tcx, fx.typing_env(), c.span).ok()? {
        ConstValue::Scalar(rustc_middle::mir::interpret::Scalar::Int(i)) => Some(i.to_bits(i.size())),
        _ => None,
    }
}

fn shuffle_const_generic_indices<'tcx>(
    generic_args: crate::intrinsics::GenericArgs<'tcx>,
) -> Option<Vec<u32>> {
    #[cfg(all(forge_rustc_1_100, not(forge_rustc_1_102)))]
    use rustc_middle::ty::consts::ConstExt;
    Some(generic_args.get(2)?.as_const()?.to_value().to_branch().iter().map(|e| e.to_leaf().to_u32()).collect())
}

/// Maps a baseline WebAssembly SIMD128 LLVM intrinsic to its `__forge_wasm_*` import.
pub(crate) fn wasm_simd128_import(llvm_name: &str) -> Option<&'static str> {
    match llvm_name {
        "llvm.minimum.v4f32" => return Some("__forge_wasm_f32x4_min"),
        "llvm.maximum.v4f32" => return Some("__forge_wasm_f32x4_max"),
        "llvm.minimum.v2f64" => return Some("__forge_wasm_f64x2_min"),
        "llvm.maximum.v2f64" => return Some("__forge_wasm_f64x2_max"),
        _ => {}
    }
    Some(match llvm_name.strip_prefix("llvm.wasm.")? {
        "anytrue.v16i8" => "__forge_wasm_v128_any_true",
        "alltrue.v16i8" => "__forge_wasm_i8x16_all_true",
        "alltrue.v8i16" => "__forge_wasm_i16x8_all_true",
        "alltrue.v4i32" => "__forge_wasm_i32x4_all_true",
        "alltrue.v2i64" => "__forge_wasm_i64x2_all_true",
        "dot" => "__forge_wasm_i32x4_dot_i16x8_s",
        "avgr.unsigned.v16i8" => "__forge_wasm_i8x16_avgr_u",
        "avgr.unsigned.v8i16" => "__forge_wasm_i16x8_avgr_u",
        "extadd.pairwise.signed.v8i16" => "__forge_wasm_i16x8_extadd_pairwise_i8x16_s",
        "extadd.pairwise.unsigned.v8i16" => "__forge_wasm_i16x8_extadd_pairwise_i8x16_u",
        "extadd.pairwise.signed.v4i32" => "__forge_wasm_i32x4_extadd_pairwise_i16x8_s",
        "extadd.pairwise.unsigned.v4i32" => "__forge_wasm_i32x4_extadd_pairwise_i16x8_u",
        _ => return None,
    })
}

/// Maps a WebAssembly relaxed SIMD LLVM intrinsic to its `__forge_wasm_*` import.
pub(crate) fn wasm_relaxed_simd_import(llvm_name: &str) -> Option<&'static str> {
    Some(match llvm_name.strip_prefix("llvm.wasm.relaxed.")? {
        "swizzle" => "__forge_wasm_relaxed_swizzle",
        "trunc.signed" => "__forge_wasm_relaxed_trunc_f32x4_s",
        "trunc.unsigned" => "__forge_wasm_relaxed_trunc_f32x4_u",
        "trunc.signed.zero" => "__forge_wasm_relaxed_trunc_f64x2_s_zero",
        "trunc.unsigned.zero" => "__forge_wasm_relaxed_trunc_f64x2_u_zero",
        "madd.v4f32" => "__forge_wasm_relaxed_madd_f32x4",
        "nmadd.v4f32" => "__forge_wasm_relaxed_nmadd_f32x4",
        "madd.v2f64" => "__forge_wasm_relaxed_madd_f64x2",
        "nmadd.v2f64" => "__forge_wasm_relaxed_nmadd_f64x2",
        "laneselect.v16i8" => "__forge_wasm_relaxed_laneselect_i8x16",
        "laneselect.v8i16" => "__forge_wasm_relaxed_laneselect_i16x8",
        "laneselect.v4i32" => "__forge_wasm_relaxed_laneselect_i32x4",
        "laneselect.v2i64" => "__forge_wasm_relaxed_laneselect_i64x2",
        "min.v4f32" => "__forge_wasm_relaxed_min_f32x4",
        "max.v4f32" => "__forge_wasm_relaxed_max_f32x4",
        "min.v2f64" => "__forge_wasm_relaxed_min_f64x2",
        "max.v2f64" => "__forge_wasm_relaxed_max_f64x2",
        "q15mulr.signed" => "__forge_wasm_relaxed_q15mulr_s",
        "dot.i8x16.i7x16.signed" => "__forge_wasm_relaxed_dot_i8x16_i7x16_s",
        "dot.i8x16.i7x16.add.signed" => "__forge_wasm_relaxed_dot_i8x16_i7x16_add_s",
        _ => return None,
    })
}


/// A SIMD type that maps onto (the low half of) one `v128` register.
#[derive(Clone, Copy, PartialEq, Eq)]
struct VecTy {
    shape: VecShape,
    count: u64,
    /// 8 or 16.
    bytes: u64,
    signed: bool,
}

fn vec_ty<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>) -> Option<VecTy> {
    if !ty.is_simd() {
        return None;
    }
    let (count, lane_ty) = ty.simd_size_and_type(fx.tcx);
    if !matches!(lane_ty.kind(), ty::Int(_) | ty::Uint(_) | ty::Float(ty::FloatTy::F32 | ty::FloatTy::F64)) {
        return None;
    }
    let lane = fx.layout_of(lane_ty);
    let bytes = fx.layout_of(ty).size.bytes();
    if (bytes != 8 && bytes != 16) || count * lane.size.bytes() != bytes {
        return None;
    }
    let BackendRepr::Scalar(s) = lane.backend_repr else { return None };
    let shape = VecShape::from_lane(fx.scalar_ty(s))?;
    Some(VecTy { shape, count, bytes, signed: is_signed(lane_ty) })
}

/// [`vec_ty`] for a `simd_shuffle`, which only moves the bits of its lanes:
/// half lanes have no [`VecShape`] and move as `i16`.
fn shuffle_vec_ty<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>) -> Option<VecTy> {
    match half_lane_count(fx, ty) {
        Some(count) => matches!(count, 4 | 8).then_some(VecTy { shape: VecShape::I16x8, count, bytes: count * 2, signed: false }),
        None => vec_ty(fx, ty),
    }
}

/// [`wide_ty`] for a `simd_shuffle`, as [`shuffle_vec_ty`].
fn shuffle_wide_ty<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>) -> Option<(VecTy, u64)> {
    match half_lane_count(fx, ty) {
        Some(count) => ((16..=512).contains(&count) && count % 8 == 0)
            .then_some((VecTy { shape: VecShape::I16x8, count: 8, bytes: 16, signed: false }, count / 8)),
        None => wide_ty(fx, ty),
    }
}

/// Number of lanes of a vector of half lanes on x86-64, `None` for any
/// other type or target.
fn half_lane_count<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>) -> Option<u64> {
    if !is_x86_64(fx) || !ty.is_simd() {
        return None;
    }
    let (count, lane) = ty.simd_size_and_type(fx.tcx);
    matches!(lane.kind(), ty::Float(ty::FloatTy::F16)).then_some(count)
}

/// The vector as a `v128` (8-byte vectors are duplicated into both halves).
fn load_v<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, v: CValue<'tcx>, vt: VecTy) -> Value {
    let s = v.load_scalar(fx);
    if vt.bytes == 16 {
        return s;
    }
    let d = fx.bitcast_to(s, Type::F64);
    fx.bcx.splat(VecShape::F64x2, d)
}

fn store_v<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, ret: CPlace<'tcx>, v: Value, vt: VecTy) {
    let s = if vt.bytes == 16 { v } else { fx.bcx.extract_lane(VecShape::F64x2, v, 0) };
    ret.write_cvalue(fx, CValue::by_val(s, ret.layout()));
}

/// `FORGE_NO_V256=1` disables native 256-bit `Type::V256` emission inside
/// function bodies and falls back to 128-bit chunks (for A/B parity checks),
/// while keeping `Type::V256` at ABI boundaries where the C/SysV/Win64 ABI
/// requires `ymm`.
pub(crate) fn v256_allowed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::env_flag("FORGE_NO_V256"))
}

/// Whether the current x86-64 function enables AVX (or a feature implying AVX).
pub(crate) fn fn_has_avx(fx: &FunctionCx<'_, '_, '_>) -> bool {
    is_x86_64(fx)
        && fx.target_features().any(|f| {
            matches!(
                f,
                "avx" | "avx2" | "avxvnni" | "fma" | "f16c" | "vaes" | "vpclmulqdq" | "avx512f" | "avx512bw" | "avx512vl" | "avx512dq"
            )
        })
}

/// Whether the current x86-64 function enables AVX2 (or a feature implying AVX2).
pub(crate) fn fn_has_avx2(fx: &FunctionCx<'_, '_, '_>) -> bool {
    is_x86_64(fx)
        && fx.target_features().any(|f| {
            matches!(f, "avx2" | "avxvnni" | "vaes" | "avx512f" | "avx512bw" | "avx512vl" | "avx512dq")
        })
}

/// Whether the current x86-64 function enables VPCLMULQDQ, the 256-bit
/// `VEX`-encoded carry-less multiply (the feature implies AVX, not AVX2).
pub(crate) fn fn_has_vpclmulqdq(fx: &FunctionCx<'_, '_, '_>) -> bool {
    is_x86_64(fx) && fx.target_features().any(|f| f == "vpclmulqdq")
}

/// Whether the current function may emit `Type::V256` IR instructions.
pub(crate) fn v256_enabled(fx: &FunctionCx<'_, '_, '_>) -> bool {
    v256_allowed() && fn_has_avx(fx)
}

/// Whether the current function may emit AVX2-only 256-bit integer `VEX.256` ops.
pub(crate) fn v256_avx2_enabled(fx: &FunctionCx<'_, '_, '_>) -> bool {
    v256_allowed() && fn_has_avx2(fx)
}

/// `FORGE_NO_V512=1` disables native 512-bit `Type::V512` emission inside
/// function bodies, which keep the 128- and 256-bit lowering they had
/// before (for A/B parity checks), while keeping `Type::V512` at ABI
/// boundaries where the SysV and Win64 conventions put an `__m512` in a
/// `zmm` register.
pub(crate) fn v512_allowed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::env_flag("FORGE_NO_V512"))
}

/// Whether the current x86-64 function enables AVX512F (every other
/// AVX-512 feature implies it).
pub(crate) fn fn_has_avx512f(fx: &FunctionCx<'_, '_, '_>) -> bool {
    is_x86_64(fx)
        && fx.target_features().any(|f| {
            matches!(f, "avx512f" | "avx512vl" | "avx512bw" | "avx512dq" | "avx512ifma" | "avx512cd" | "avx512vbmi" | "avx512vpopcntdq" | "avx512bf16")
        })
}

/// Whether the current function may emit `Type::V512` IR instructions.
pub(crate) fn v512_enabled(fx: &FunctionCx<'_, '_, '_>) -> bool {
    v512_allowed() && fn_has_avx512f(fx)
}

/// Maps a primitive scalar lane type onto its 256-bit `VecShape` for AVX2 splats.
pub(crate) fn v256_splat_shape(ty: Ty<'_>) -> Option<VecShape> {
    Some(match ty.kind() {
        ty::Int(ty::IntTy::I8) | ty::Uint(ty::UintTy::U8) => VecShape::I8x32,
        ty::Int(ty::IntTy::I16) | ty::Uint(ty::UintTy::U16) => VecShape::I16x16,
        ty::Int(ty::IntTy::I32) | ty::Uint(ty::UintTy::U32) => VecShape::I32x8,
        ty::Int(ty::IntTy::I64) | ty::Uint(ty::UintTy::U64) => VecShape::I64x4,
        ty::Float(ty::FloatTy::F32) => VecShape::F32x8,
        ty::Float(ty::FloatTy::F64) => VecShape::F64x4,
        _ => return None,
    })
}

/// Maps a primitive scalar lane type onto its 512-bit `VecShape` for AVX-512 splats.
pub(crate) fn v512_splat_shape(ty: Ty<'_>) -> Option<VecShape> {
    v256_splat_shape(ty)?.wider()
}

fn vreg_ty<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>, bits: u32) -> Option<VecTy> {
    if !ty.is_simd() {
        return None;
    }
    let (count, lane_ty) = ty.simd_size_and_type(fx.tcx);
    if !matches!(lane_ty.kind(), ty::Int(_) | ty::Uint(_) | ty::Float(ty::FloatTy::F32 | ty::FloatTy::F64)) {
        return None;
    }
    let lane = fx.layout_of(lane_ty);
    let expected = u64::from(bits / 8);
    let bytes = fx.layout_of(ty).size.bytes();
    if bytes != expected || count * lane.size.bytes() != expected {
        return None;
    }
    let BackendRepr::Scalar(s) = lane.backend_repr else { return None };
    let shape = VecShape::with_lane(fx.scalar_ty(s), bits)?;
    Some(VecTy { shape, count, bytes: expected, signed: is_signed(lane_ty) })
}

fn v256_ty<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>) -> Option<VecTy> {
    vreg_ty(fx, ty, 256)
}

fn load_vreg<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, v: CValue<'tcx>, ty: Type) -> Value {
    if let Some(val) = v.try_scalar()
        && fx.bcx.ty(val) == ty
    {
        return val;
    }
    mem(fx, v).load(fx, ty, MemFlags::default())
}

fn load_v512<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, v: CValue<'tcx>) -> Value {
    load_vreg(fx, v, Type::V512)
}

fn load_v256<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, v: CValue<'tcx>) -> Value {
    load_vreg(fx, v, Type::V256)
}

fn store_vreg<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, ret: CPlace<'tcx>, v: Value) {
    ret.write_cvalue(fx, CValue::by_val(v, ret.layout()));
}

fn store_v256<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, ret: CPlace<'tcx>, v: Value) {
    store_vreg(fx, ret, v);
}

/// A 64-byte constant as one `v512`: two `vconst256_bytes` halves.
pub(crate) fn vconst512_bytes(fx: &mut FunctionCx<'_, '_, '_>, bytes: [u8; 64]) -> Value {
    let lo = vconst256_bytes(fx, bytes[..32].try_into().unwrap());
    let hi = vconst256_bytes(fx, bytes[32..].try_into().unwrap());
    fx.bcx.vconcat(lo, hi)
}

pub(crate) fn vconst256_bytes(fx: &mut FunctionCx<'_, '_, '_>, bytes: [u8; 32]) -> Value {
    let lo = u128::from_le_bytes(bytes[0..16].try_into().unwrap());
    let hi = u128::from_le_bytes(bytes[16..32].try_into().unwrap());
    let vlo = fx.bcx.vconst(lo);
    let vhi = fx.bcx.vconst(hi);
    fx.bcx.vconcat(vlo, vhi)
}

fn is_const_zero<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, op: &Operand<'tcx>, len: u64) -> bool {
    const_operand_bytes(fx, op, len).is_some_and(|b| b.iter().all(|&x| x == 0))
}

/// A SIMD type of several times 16 bytes (AVX2, AVX-512 and wide portable
/// vectors, up to 64 chunks) whose 16-byte chunks each map onto a `v128`:
/// the type of a chunk and the number of chunks.
fn wide_ty<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>) -> Option<(VecTy, u64)> {
    if !ty.is_simd() {
        return None;
    }
    let (count, lane_ty) = ty.simd_size_and_type(fx.tcx);
    if !matches!(lane_ty.kind(), ty::Int(_) | ty::Uint(_) | ty::Float(ty::FloatTy::F32 | ty::FloatTy::F64)) {
        return None;
    }
    let lane = fx.layout_of(lane_ty);
    let bytes = fx.layout_of(ty).size.bytes();
    if !(32..=1024).contains(&bytes) || bytes % 16 != 0 || count * lane.size.bytes() != bytes {
        return None;
    }
    let BackendRepr::Scalar(s) = lane.backend_repr else { return None };
    let shape = VecShape::from_lane(fx.scalar_ty(s))?;
    let chunks = bytes / 16;
    Some((VecTy { shape, count: count / chunks, bytes: 16, signed: is_signed(lane_ty) }, chunks))
}

/// The 16-byte chunks of a wide vector, each as a `v128`.
fn load_chunks<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, v: CValue<'tcx>, chunks: u64) -> Vec<Value> {
    let p = mem(fx, v);
    (0..chunks).map(|h| p.offset_i64(fx, 16 * h as i64).load(fx, Type::V128, MemFlags::default())).collect()
}

fn store_chunks<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, ret: CPlace<'tcx>, vals: &[Value]) {
    let d = dest(fx, ret);
    for (h, &v) in vals.iter().enumerate() {
        d.ptr.offset_i64(fx, 16 * h as i64).store(fx, v, MemFlags::default());
    }
    finish_dest(fx, d);
}

fn x86_fma_128(fx: &mut FunctionCx<'_, '_, '_>, shape: VecShape, a: Value, b: Value, c: Value) -> Value {
    let name = if shape == VecShape::F32x4 { "__forge_x86_vfmadd_ps_128" } else { "__forge_x86_vfmadd_pd_128" };
    fx.lib_call(name, &[Type::V128; 3], &[Type::V128], &[a, b, c])[0]
}

fn x86_fma_256(fx: &mut FunctionCx<'_, '_, '_>, shape: VecShape, a: Value, b: Value, c: Value) -> Value {
    let name = if shape == VecShape::F32x4 || shape == VecShape::F32x8 {
        "__forge_x86_vfmadd_ps_256"
    } else {
        "__forge_x86_vfmadd_pd_256"
    };
    fx.lib_call(name, &[Type::V256; 3], &[Type::V256], &[a, b, c])[0]
}

fn is_x86_64(fx: &FunctionCx<'_, '_, '_>) -> bool {
    fx.tcx.sess.target.arch == rustc_target::spec::Arch::X86_64
}

pub(crate) fn has_x86_feature(fx: &FunctionCx<'_, '_, '_>, feat: &str) -> bool {
    is_x86_64(fx)
        && fx.target_features().any(|f| f == feat)
}

/// AVX512CD may be requested explicitly for VPLZCNT while remaining out
/// of cfg/CPUID advertisement: the rest of the family is not lowered.
pub(crate) fn x86_cd_cli(sess: &rustc_session::Session) -> bool {
    let features = &sess.opts.cg.target_feature;
    if sess.target.arch != rustc_target::spec::Arch::X86_64 || !features.contains("+avx512cd") {
        return false;
    }
    let implied = |feature: &str| {
        sess.target.rust_target_features().iter().find(|&&(name, ..)| name == feature).map_or(&[][..], |&(_, _, implied)| implied)
    };
    let needs = crate::implied_closure("avx512cd", &implied);
    features.split(',').map(str::trim).fold(false, |enabled, token| {
        if token == "+avx512cd" {
            true
        } else if let Some(off) = token.strip_prefix('-') {
            enabled && !needs.contains(&off)
        } else {
            enabled
        }
    })
}

fn is_aarch64(fx: &FunctionCx<'_, '_, '_>) -> bool {
    fx.tcx.sess.target.arch == rustc_target::spec::Arch::AArch64
}

pub(crate) fn has_a64_feature(fx: &FunctionCx<'_, '_, '_>, feat: &str) -> bool {
    if !is_aarch64(fx) {
        return false;
    }
    if fx.tcx.codegen_instance_attrs(fx.instance.def).target_features.iter().any(|f| f.name.as_str() == feat) {
        return true;
    }
    if let Some(cli) = fx.tcx.sess.opts.cg.target_feature.split(',').rev().find_map(|f| {
        if f.strip_prefix('+') == Some(feat) {
            Some(true)
        } else if f.strip_prefix('-') == Some(feat) {
            Some(false)
        } else {
            None
        }
    }) {
        return cli;
    }
    fx.tcx.sess.internal_target_features.iter().any(|f| f.as_str() == feat)
}

fn is_wasm32(fx: &FunctionCx<'_, '_, '_>) -> bool {
    fx.tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32
}

fn wasm_simd_enabled(fx: &FunctionCx<'_, '_, '_>) -> bool {
    !is_wasm32(fx)
        || fx.mcx.module.decls.wasm_simd()
        || fx.target_features().any(|f| f == "simd128")
}

/// Whether the function may use relaxed SIMD: the crate's target features
/// (`-Ctarget-feature=+relaxed-simd`, `-Ctarget-cpu=bleeding-edge`) or its
/// own `#[target_feature(enable = "relaxed-simd")]`.
fn wasm_relaxed_simd_enabled(fx: &FunctionCx<'_, '_, '_>) -> bool {
    fx.mcx.module.decls.wasm_features.contains(forge_ir::WasmFeatures::RELAXED_SIMD)
        || fx.target_features().any(|f| f == "relaxed-simd")
}

fn wasm_supports_vbinary(op: BinaryOp, shape: VecShape) -> bool {
    let float = shape.is_float();
    match op {
        BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor => true,
        BinaryOp::Swizzle => shape == VecShape::I8x16,
        BinaryOp::Iadd | BinaryOp::Isub => !float,
        BinaryOp::Imul => matches!(shape, VecShape::I16x8 | VecShape::I32x4 | VecShape::I64x2),
        BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => {
            matches!(shape, VecShape::I8x16 | VecShape::I16x8 | VecShape::I32x4)
        }
        BinaryOp::Sqrdmulh => shape == VecShape::I16x8,
        BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul | BinaryOp::Fdiv | BinaryOp::Fmin | BinaryOp::Fmax => float,
        _ => false,
    }
}

fn wasm_supports_vunary(op: UnaryOp, shape: VecShape) -> bool {
    let float = shape.is_float();
    match op {
        UnaryOp::Bnot => true,
        UnaryOp::Ineg => !float,
        UnaryOp::Popcnt => shape == VecShape::I8x16,
        UnaryOp::Fabs
        | UnaryOp::Fneg
        | UnaryOp::Sqrt
        | UnaryOp::Ceil
        | UnaryOp::Floor
        | UnaryOp::FTrunc
        | UnaryOp::Nearest => float,
        UnaryOp::SToF | UnaryOp::UToF => shape == VecShape::F32x4,
        UnaryOp::FToSSat | UnaryOp::FToUSat => shape == VecShape::I32x4,
        _ => false,
    }
}

fn wasm_supports_vicmp(cc: IntCC, shape: VecShape) -> bool {
    !shape.is_float()
        && (shape != VecShape::I64x2
            || matches!(cc, IntCC::Eq | IntCC::Ne | IntCC::Slt | IntCC::Sgt | IntCC::Sle | IntCC::Sge))
}

fn wasm_supports_vfcmp(cc: FloatCC, shape: VecShape) -> bool {
    shape.is_float()
        && matches!(cc, FloatCC::Eq | FloatCC::Ne | FloatCC::Lt | FloatCC::Gt | FloatCC::Le | FloatCC::Ge)
}

fn wasm_supports_vreduce(op: BinaryOp, shape: VecShape) -> bool {
    match op {
        BinaryOp::Iadd => !shape.is_float(),
        BinaryOp::Fadd => shape.is_float(),
        _ => false,
    }
}

/// Encoding of the NEON saturating add or subtract of whole registers with
/// `bits`-wide lanes. "Three same": 0 Q U 01110 size 1 Rm opcode 1 Rn Rd.
fn saturating_word(add: bool, signed: bool, bits: u32) -> u32 {
    let opcode = if add { 0b00001 } else { 0b00101 };
    0x4E20_0400 | (u32::from(!signed) << 29) | ((bits.trailing_zeros() - 3) << 22) | (opcode << 11)
}

/// Lane-wise saturating addition or subtraction, if the target does it
/// without going through scalars.
fn saturating<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, n: &str, vt: VecTy) -> Option<impl Fn(&mut FunctionCx<'_, '_, 'tcx>, Value, Value) -> Value + use<'tcx>> {
    let neon = is_aarch64(fx);
    if vt.shape.is_float() || (!neon && vt.shape.lane_bits() > 32) {
        return None;
    }
    let add = n == "simd_saturating_add";
    let VecTy { shape, signed, .. } = vt;
    Some(move |fx: &mut FunctionCx<'_, '_, 'tcx>, a, b| {
        if neon {
            let name = format!("__forge_a64_raw_{:08x}_Dnm_v128v128v128", saturating_word(add, signed, shape.lane_bits()));
            return fx.lib_call(&name, &[Type::V128; 2], &[Type::V128], &[a, b])[0];
        }
        saturating_ops(&mut fx.bcx, shape, add, signed, a, b)
    })
}

/// [`saturating`] in terms of other vector operations.
fn saturating_ops(bcx: &mut forge_ir::builder::FunctionBuilder<'_>, shape: VecShape, add: bool, signed: bool, a: Value, b: Value) -> Value {
    use BinaryOp::{Band, Bxor, Iadd, Isub, Umin};
    match (signed, add) {
        // a + min(b, MAX - a)
        (false, true) => {
            let room = bcx.vunary(UnaryOp::Bnot, shape, a);
            let b = bcx.vbinary(Umin, shape, b, room);
            bcx.vbinary(Iadd, shape, a, b)
        }
        // a - min(a, b)
        (false, false) => {
            let b = bcx.vbinary(Umin, shape, a, b);
            bcx.vbinary(Isub, shape, a, b)
        }
        // Overflow: the result's sign differs from the first operand's, and
        // the operands' signs are equal (add) or differ (sub). It is then
        // opposite to the exact result's.
        (true, _) => {
            let r = bcx.vbinary(if add { Iadd } else { Isub }, shape, a, b);
            let ar = bcx.vbinary(Bxor, shape, a, r);
            let other = bcx.vbinary(Bxor, shape, b, if add { r } else { a });
            let of = bcx.vbinary(Band, shape, ar, other);
            let zero = bcx.vconst(0);
            let of = bcx.vicmp(IntCC::Slt, shape, of, zero);
            let negative = bcx.vicmp(IntCC::Slt, shape, r, zero);
            let lane = shape.lane_ty();
            let min = bcx.iconst(lane, 1i64 << (lane.bits() - 1));
            let min = bcx.splat(shape, min);
            let sat = bcx.vbinary(Bxor, shape, negative, min);
            bcx.vselect(of, sat, r)
        }
    }
}

/// `a * b + c` per lane, rounded once (NEON `fmla`, on baseline AArch64).
fn fused_multiply_add(fx: &mut FunctionCx<'_, '_, '_>, shape: VecShape, a: Value, b: Value, c: Value) -> Value {
    let word = fused_word(shape);
    // The accumulator goes last, as the tied operand.
    let name = format!("__forge_a64_raw_{word:08x}_Dnmt_v128v128v128v128");
    fx.lib_call(&name, &[Type::V128; 3], &[Type::V128], &[a, b, c])[0]
}

/// Float "three same": 0 Q U 01110 a sz 1 Rm opcode 1 Rn Rd.
fn fused_word(shape: VecShape) -> u32 {
    0x4E20_CC00 | (u32::from(shape == VecShape::F64x2) << 22)
}

/// Encoding of NEON `sli` / `sri` (shift left/right and insert, immediate).
/// Vector: `0 Q 1 011110 immh immb opcode 1 Rn Rd`.
/// Scalar (64-bit, single lane): `0 1 1 111110 immh immb opcode 1 Rn Rd`.
fn shift_insert_word(left: bool, lane: u32, bytes: u64, amount: u32) -> u32 {
    let opcode = if left { 0b01010 } else { 0b01000 };
    let imm = if left { lane + amount } else { 2 * lane - amount };
    let scalar = lane == 64 && bytes == 8;
    let q = u32::from(bytes == 16 || scalar);
    0x2F00_0400 | (q << 30) | (u32::from(scalar) << 28) | (imm << 16) | (opcode << 11)
}


fn emit_xar_fallback(bcx: &mut forge_ir::builder::FunctionBuilder<'_>, a: Value, b: Value, n: Value) -> Value {
    let n = bcx.int_cast(n, Type::I64, false);
    let x = bcx.vbinary(BinaryOp::Bxor, VecShape::I64x2, a, b);
    let mut out = bcx.vconst(0);
    for lane in 0..2 {
        let v = bcx.extract_lane(VecShape::I64x2, x, lane);
        let r = bcx.binary(BinaryOp::Rotr, v, n);
        out = bcx.insert_lane(VecShape::I64x2, out, lane, r);
    }
    out
}


fn simd_arg_ty<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, args: &[Spanned<Operand<'tcx>>], i: usize) -> Ty<'tcx> {
    fx.monomorphize(args[i].node.ty(fx.mir, fx.tcx))
}

fn simd_const_lane<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, args: &[Spanned<Operand<'tcx>>], i: usize, count: u64) -> Option<u8> {
    let c = args[i].node.constant()?;
    let v = fx.monomorphize(c.const_).try_eval_scalar_int(fx.tcx, fx.typing_env())?;
    let idx = v.to_bits(v.size()) as u64;
    (idx < count).then_some(idx as u8)
}

fn simd_float_cc(n: &str) -> FloatCC {
    match n {
        "simd_eq" => FloatCC::Eq,
        "simd_ne" => FloatCC::Ne,
        "simd_lt" => FloatCC::Lt,
        "simd_le" => FloatCC::Le,
        "simd_gt" => FloatCC::Gt,
        _ => FloatCC::Ge,
    }
}

fn simd_int_cc(n: &str, signed: bool) -> IntCC {
    match (n, signed) {
        ("simd_eq", _) => IntCC::Eq,
        ("simd_ne", _) => IntCC::Ne,
        ("simd_lt", true) => IntCC::Slt,
        ("simd_lt", false) => IntCC::Ult,
        ("simd_le", true) => IntCC::Sle,
        ("simd_le", false) => IntCC::Ule,
        ("simd_gt", true) => IntCC::Sgt,
        ("simd_gt", false) => IntCC::Ugt,
        (_, true) => IntCC::Sge,
        (_, false) => IntCC::Uge,
    }
}

fn simd_binary_op(n: &str, float: bool, signed: bool, allow_int_mul: bool) -> Option<BinaryOp> {
    Some(match (n, float) {
        ("simd_add", true) => BinaryOp::Fadd,
        ("simd_sub", true) => BinaryOp::Fsub,
        ("simd_mul", true) => BinaryOp::Fmul,
        ("simd_div", true) => BinaryOp::Fdiv,
        ("simd_fmin" | "simd_minimum_number_nsz", true) => BinaryOp::Fmin,
        ("simd_fmax" | "simd_maximum_number_nsz", true) => BinaryOp::Fmax,
        ("simd_add", false) => BinaryOp::Iadd,
        ("simd_sub", false) => BinaryOp::Isub,
        ("simd_mul", false) if allow_int_mul => BinaryOp::Imul,
        ("simd_and", false) => BinaryOp::Band,
        ("simd_or", false) => BinaryOp::Bor,
        ("simd_xor", false) => BinaryOp::Bxor,
        ("simd_shl", false) => BinaryOp::Ishl,
        ("simd_shr", false) if signed => BinaryOp::Sshr,
        ("simd_shr", false) => BinaryOp::Ushr,
        _ => return None,
    })
}

fn simd_unary_op(n: &str, float: bool, shape: VecShape, allow_round_ctpop: bool) -> Option<UnaryOp> {
    Some(match (n, float) {
        ("simd_neg", true) => UnaryOp::Fneg,
        ("simd_neg", false) => UnaryOp::Ineg,
        ("simd_fabs", true) => UnaryOp::Fabs,
        ("simd_fsqrt", true) => UnaryOp::Sqrt,
        ("simd_ceil", true) => UnaryOp::Ceil,
        ("simd_floor", true) => UnaryOp::Floor,
        ("simd_round", true) if allow_round_ctpop => UnaryOp::Round,
        ("simd_trunc", true) => UnaryOp::FTrunc,
        ("simd_round_ties_even", true) => UnaryOp::Nearest,
        ("simd_ctpop", false) if allow_round_ctpop && shape == VecShape::I8x16 => UnaryOp::Popcnt,
        _ => return None,
    })
}

fn simd_reduce_int_bop(n: &str, signed: bool) -> BinaryOp {
    match n {
        "simd_reduce_or" => BinaryOp::Bor,
        "simd_reduce_and" => BinaryOp::Band,
        "simd_reduce_xor" => BinaryOp::Bxor,
        "simd_reduce_any" => BinaryOp::Umax,
        "simd_reduce_all" => BinaryOp::Umin,
        "simd_reduce_add_unordered" | "simd_reduce_add_ordered" => BinaryOp::Iadd,
        "simd_reduce_min" => if signed { BinaryOp::Smin } else { BinaryOp::Umin },
        _ => if signed { BinaryOp::Smax } else { BinaryOp::Umax },
    }
}

fn finish_wide_int_reduce<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    n: &str,
    bop: BinaryOp,
    half: VecShape,
    comb: Value,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) {
    let mut r = if matches!(n, "simd_reduce_or" | "simd_reduce_and" | "simd_reduce_xor") {
        let mut acc = fx.bcx.extract_lane(half, comb, 0);
        for lane in 1..half.lanes() {
            let elem = fx.bcx.extract_lane(half, comb, lane as u8);
            acc = fx.bcx.binary(bop, acc, elem);
        }
        acc
    } else {
        fx.bcx.vreduce(bop, half, comb)
    };
    if n == "simd_reduce_add_ordered" {
        let init = codegen_operand(fx, &args[1].node).load_scalar(fx);
        r = fx.bcx.binary(BinaryOp::Iadd, init, r);
    }
    if n == "simd_reduce_any" || n == "simd_reduce_all" {
        let z = fx.bcx.iconst(half.lane_ty(), 0);
        r = fx.bcx.icmp(IntCC::Ne, r, z);
    }
    ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
}

/// Native 256-bit (`v256`) or 512-bit (`v512`) lowering for portable `simd_*`
/// intrinsics on x86-64 when AVX / AVX512F is enabled. Returns `false` to fall
/// back to 128-bit chunks or lane-by-lane emulation.
fn try_vreg_vector_intrinsic<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    n: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
    bits: u32,
) -> bool {
    let reg_ty = if bits == 512 { Type::V512 } else { Type::V256 };
    let ret_ty = ret.layout().ty;
    let op = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| codegen_operand(fx, &args[i].node);
    match n {
        "simd_eq" | "simd_ne" | "simd_lt" | "simd_le" | "simd_gt" | "simd_ge" => {
            let (Some(vt), Some(rt)) = (vreg_ty(fx, simd_arg_ty(fx, args, 0), bits), vreg_ty(fx, ret_ty, bits)) else {
                return false;
            };
            if vreg_ty(fx, simd_arg_ty(fx, args, 1), bits) != Some(vt)
                || rt.count != vt.count
                || rt.shape.lane_bits() != vt.shape.lane_bits()
                || rt.shape.is_float()
            {
                return false;
            }
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (a, b) = (load_vreg(fx, x, reg_ty), load_vreg(fx, y, reg_ty));
            let m = if vt.shape.is_float() {
                fx.bcx.vfcmp(simd_float_cc(n), vt.shape, a, b)
            } else {
                fx.bcx.vicmp(simd_int_cc(n, vt.signed), vt.shape, a, b)
            };
            store_vreg(fx, ret, m);
        }
        "simd_add" | "simd_sub" | "simd_mul" | "simd_div" | "simd_fmin" | "simd_fmax"
        | "simd_minimum_number_nsz" | "simd_maximum_number_nsz" | "simd_and" | "simd_or" | "simd_xor"
        | "simd_shl" | "simd_shr" => {
            let Some(vt) = vreg_ty(fx, simd_arg_ty(fx, args, 0), bits) else { return false };
            if vreg_ty(fx, simd_arg_ty(fx, args, 1), bits) != Some(vt) || vreg_ty(fx, ret_ty, bits) != Some(vt) {
                return false;
            }
            let Some(bop) = simd_binary_op(n, vt.shape.is_float(), vt.signed, true) else { return false };
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (a, b) = (load_vreg(fx, x, reg_ty), load_vreg(fx, y, reg_ty));
            let v = fx.bcx.vbinary(bop, vt.shape, a, b);
            store_vreg(fx, ret, v);
        }
        "simd_fma" | "simd_relaxed_fma" => {
            let Some(vt) = vreg_ty(fx, simd_arg_ty(fx, args, 0), bits) else { return false };
            if !vt.shape.is_float()
                || (1..3).any(|i| vreg_ty(fx, simd_arg_ty(fx, args, i), bits) != Some(vt))
                || vreg_ty(fx, ret_ty, bits) != Some(vt)
            {
                return false;
            }
            let (x, y, z) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let (a, b, c) = (load_vreg(fx, x, reg_ty), load_vreg(fx, y, reg_ty), load_vreg(fx, z, reg_ty));
            let v = if bits == 512 {
                let name = if vt.shape.lane_bits() == 32 { "__forge_x86_vfmaddps_512" } else { "__forge_x86_vfmaddpd_512" };
                fx.lib_call(name, &[Type::V512; 3], &[Type::V512], &[a, b, c])[0]
            } else if has_x86_feature(fx, "fma") {
                x86_fma_256(fx, vt.shape, a, b, c)
            } else if n == "simd_relaxed_fma" {
                let m = fx.bcx.vbinary(BinaryOp::Fmul, vt.shape, a, b);
                fx.bcx.vbinary(BinaryOp::Fadd, vt.shape, m, c)
            } else {
                return false;
            };
            store_vreg(fx, ret, v);
        }
        "simd_neg" | "simd_fabs" | "simd_fsqrt" | "simd_ceil" | "simd_floor" | "simd_trunc" | "simd_round_ties_even" => {
            let Some(vt) = vreg_ty(fx, simd_arg_ty(fx, args, 0), bits) else { return false };
            if vreg_ty(fx, ret_ty, bits) != Some(vt) {
                return false;
            }
            let Some(uop) = simd_unary_op(n, vt.shape.is_float(), vt.shape, false) else { return false };
            let x = op(fx, 0);
            let a = load_vreg(fx, x, reg_ty);
            let v = fx.bcx.vunary(uop, vt.shape, a);
            store_vreg(fx, ret, v);
        }
        "simd_saturating_add" | "simd_saturating_sub" if bits == 256 && v256_avx2_enabled(fx) => {
            let Some(vt) = vreg_ty(fx, simd_arg_ty(fx, args, 0), 256) else { return false };
            if vreg_ty(fx, simd_arg_ty(fx, args, 1), 256) != Some(vt) || vreg_ty(fx, ret_ty, 256) != Some(vt) {
                return false;
            }
            let name = match (n == "simd_saturating_add", vt.signed, vt.shape) {
                (true, true, VecShape::I8x32) => "__forge_x86_vpaddsb_256",
                (true, true, VecShape::I16x16) => "__forge_x86_vpaddsw_256",
                (true, false, VecShape::I8x32) => "__forge_x86_vpaddusb_256",
                (true, false, VecShape::I16x16) => "__forge_x86_vpaddusw_256",
                (false, true, VecShape::I8x32) => "__forge_x86_vpsubsb_256",
                (false, true, VecShape::I16x16) => "__forge_x86_vpsubsw_256",
                (false, false, VecShape::I8x32) => "__forge_x86_vpsubusb_256",
                (false, false, VecShape::I16x16) => "__forge_x86_vpsubusw_256",
                _ => return false,
            };
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (a, b) = (load_v256(fx, x), load_v256(fx, y));
            let r = fx.lib_call(name, &[Type::V256; 2], &[Type::V256], &[a, b])[0];
            store_v256(fx, ret, r);
        }
        "simd_select" => {
            let (Some(mt), Some(vt)) = (vreg_ty(fx, simd_arg_ty(fx, args, 0), bits), vreg_ty(fx, simd_arg_ty(fx, args, 1), bits)) else {
                return false;
            };
            if mt.shape.is_float()
                || mt.count != vt.count
                || mt.shape.lane_bits() != vt.shape.lane_bits()
                || vreg_ty(fx, simd_arg_ty(fx, args, 2), bits) != Some(vt)
                || vreg_ty(fx, ret_ty, bits) != Some(vt)
            {
                return false;
            }
            let (m, x, y) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let (m, a, b) = (load_vreg(fx, m, reg_ty), load_vreg(fx, x, reg_ty), load_vreg(fx, y, reg_ty));
            let v = if bits == 256 && vt.shape.is_float() {
                let name = if vt.shape == VecShape::F32x8 { "__forge_x86_blendvps_256" } else { "__forge_x86_blendvpd_256" };
                // `vblendvp* dst, src1, src2, mask` selects src2 when mask sign bit is 1, src1 when 0.
                fx.lib_call(name, &[Type::V256; 3], &[Type::V256], &[b, a, m])[0]
            } else {
                fx.bcx.vselect(m, a, b)
            };
            store_vreg(fx, ret, v);
        }
        "simd_splat" => {
            let Some(rt) = vreg_ty(fx, ret_ty, bits) else { return false };
            let e = op(fx, 0).load_scalar(fx);
            if fx.bcx.ty(e) != rt.shape.lane_ty() {
                return false;
            }
            let v = fx.bcx.splat(rt.shape, e);
            store_vreg(fx, ret, v);
        }
        "simd_bitmask" => {
            let Some(vt) = vreg_ty(fx, simd_arg_ty(fx, args, 0), bits) else { return false };
            let BackendRepr::Scalar(s) = ret.layout().backend_repr else { return false };
            let rty = fx.scalar_ty(s);
            if !rty.is_int() || u64::from(rty.bits()) < vt.count {
                return false;
            }
            let x = op(fx, 0);
            let a = load_vreg(fx, x, reg_ty);
            let m = fx.bcx.vbitmask(vt.shape, a);
            let m = fx.bcx.int_cast(m, rty, false);
            ret.write_cvalue(fx, CValue::by_val(m, ret.layout()));
        }
        "simd_extract" => {
            let Some(vt) = vreg_ty(fx, simd_arg_ty(fx, args, 0), bits) else { return false };
            let Some(lane) = simd_const_lane(fx, args, 1, vt.count) else { return false };
            let x = op(fx, 0);
            let a = load_vreg(fx, x, reg_ty);
            let v = fx.bcx.extract_lane(vt.shape, a, lane);
            ret.write_cvalue(fx, CValue::by_val(v, ret.layout()));
        }
        "simd_insert" => {
            let Some(vt) = vreg_ty(fx, simd_arg_ty(fx, args, 0), bits) else { return false };
            let Some(lane) = simd_const_lane(fx, args, 1, vt.count) else { return false };
            let (x, e) = (op(fx, 0), op(fx, 2));
            let a = load_vreg(fx, x, reg_ty);
            let e = e.load_scalar(fx);
            if fx.bcx.ty(e) != vt.shape.lane_ty() {
                return false;
            }
            let v = fx.bcx.insert_lane(vt.shape, a, lane, e);
            store_vreg(fx, ret, v);
        }
        "simd_cast" | "simd_as" => {
            let in_ty = simd_arg_ty(fx, args, 0);
            // Same-width integer bitcast or int -> float conversion.
            if let (Some(vt), Some(rt)) = (vreg_ty(fx, in_ty, bits), vreg_ty(fx, ret_ty, bits))
                && vt.count == rt.count
                && vt.shape.lane_bits() == rt.shape.lane_bits()
            {
                let v = match (vt.shape.is_float(), rt.shape.is_float()) {
                    (false, false) => {
                        let x = op(fx, 0);
                        load_vreg(fx, x, reg_ty)
                    }
                    (false, true) if bits == 512 || (vt.signed && rt.shape == VecShape::F32x8) => {
                        let x = op(fx, 0);
                        let a = load_vreg(fx, x, reg_ty);
                        fx.bcx.vunary(if vt.signed { UnaryOp::SToF } else { UnaryOp::UToF }, rt.shape, a)
                    }
                    _ => return false,
                };
                store_vreg(fx, ret, v);
                return true;
            }
            if bits != 256 || !in_ty.is_simd() || !ret_ty.is_simd() {
                return false;
            }
            let (in_count, in_lane) = in_ty.simd_size_and_type(fx.tcx);
            let (out_count, out_lane) = ret_ty.simd_size_and_type(fx.tcx);
            if in_count != out_count {
                return false;
            }
            // Cross-width AVX float conversions (`vcvtdq2pd`, `vcvtps2pd`, `vcvtpd2ps`).
            match (in_count, in_lane.kind(), out_lane.kind()) {
                (4, ty::Int(ty::IntTy::I32), ty::Float(ty::FloatTy::F64)) => {
                    let a = op(fx, 0).load_scalar(fx);
                    let v = fx.lib_call("__forge_x86_cvtdq2pd_256", &[Type::V128], &[Type::V256], &[a])[0];
                    store_v256(fx, ret, v);
                    return true;
                }
                (4, ty::Float(ty::FloatTy::F32), ty::Float(ty::FloatTy::F64)) => {
                    let a = op(fx, 0).load_scalar(fx);
                    let v = fx.lib_call("__forge_x86_cvtps2pd_256", &[Type::V128], &[Type::V256], &[a])[0];
                    store_v256(fx, ret, v);
                    return true;
                }
                (4, ty::Float(ty::FloatTy::F64), ty::Float(ty::FloatTy::F32)) => {
                    let x = op(fx, 0);
                    let a = load_v256(fx, x);
                    let v = fx.lib_call("__forge_x86_cvtpd2ps_256", &[Type::V256], &[Type::V128], &[a])[0];
                    ret.write_cvalue(fx, CValue::by_val(v, ret.layout()));
                    return true;
                }
                _ => {}
            }
            // 4B/8B/16B -> 32B integer sign/zero extension (AVX2 `vpmovsx*`/`vpmovzx*`).
            if v256_avx2_enabled(fx)
                && let Some(rt) = v256_ty(fx, ret_ty)
                && !rt.shape.is_float()
                && matches!(in_lane.kind(), ty::Int(_) | ty::Uint(_))
                && matches!(fx.layout_of(in_ty).size.bytes(), 4 | 8 | 16)
            {
                let in_bits = fx.layout_of(in_lane).size.bits() as u32;
                let pair = match (in_bits, rt.shape.lane_bits()) {
                    (8, 16) => Some("bw"),
                    (8, 32) => Some("bd"),
                    (8, 64) => Some("bq"),
                    (16, 32) => Some("wd"),
                    (16, 64) => Some("wq"),
                    (32, 64) => Some("dq"),
                    _ => None,
                };
                if let Some(pair) = pair {
                    let kind = if is_signed(in_lane) { "sx" } else { "zx" };
                    let x = op(fx, 0);
                    let src128 = if let Some(vt) = vec_ty(fx, in_ty) {
                        load_v(fx, x, vt)
                    } else {
                        let w = mem(fx, x).load(fx, Type::I32, MemFlags::default());
                        fx.bcx.splat(VecShape::I32x4, w)
                    };
                    let helper = format!("__forge_x86_vpmov{kind}{pair}_256");
                    let r = fx.lib_call(&helper, &[Type::V128], &[Type::V256], &[src128])[0];
                    store_v256(fx, ret, r);
                    return true;
                }
            }
            // 32B -> 16B half-width integer truncation (e.g. `i64x4 -> i32x4`).
            if let (Some(vt), Some(rt)) = (v256_ty(fx, in_ty), vec_ty(fx, ret_ty))
                && !vt.shape.is_float()
                && !rt.shape.is_float()
                && rt.bytes == 16
                && rt.shape.lane_bits() * 2 == vt.shape.lane_bits()
            {
                let (lb, sb) = ((rt.shape.lane_bits() / 8) as u8, (vt.shape.lane_bits() / 8) as u8);
                let half_lanes = 8 / lb;
                let idx = std::array::from_fn(|i| {
                    let i = i as u8;
                    let (lane, byte) = (i / lb, i % lb);
                    if i < 8 { lane * sb + byte } else { 16 + (lane - half_lanes) * sb + byte }
                });
                let x = op(fx, 0);
                let a = load_v256(fx, x);
                let (lo, hi) = (fx.bcx.vhalf(false, a), fx.bcx.vhalf(true, a));
                let v = fx.bcx.shuffle(lo, hi, idx);
                store_v(fx, ret, v, rt);
                return true;
            }
            return false;
        }
        "simd_reduce_or" | "simd_reduce_and" | "simd_reduce_xor" | "simd_reduce_any" | "simd_reduce_all"
        | "simd_reduce_add_unordered" | "simd_reduce_add_ordered" | "simd_reduce_min" | "simd_reduce_max" => {
            let Some(vt) = vreg_ty(fx, simd_arg_ty(fx, args, 0), bits) else { return false };
            if vt.shape.is_float() {
                return false;
            }
            let bop = simd_reduce_int_bop(n, vt.signed);
            let x = op(fx, 0);
            let mut v = load_vreg(fx, x, reg_ty);
            let mut shape = vt.shape;
            while let Some(next) = shape.narrower() {
                let (lo, hi) = (fx.bcx.vhalf(false, v), fx.bcx.vhalf(true, v));
                v = fx.bcx.vbinary(bop, next, lo, hi);
                shape = next;
            }
            finish_wide_int_reduce(fx, n, bop, shape, v, args, ret);
        }
        "simd_shuffle" => {
            return if bits == 512 {
                avx512::try_v512_shuffle(fx, args, ret)
            } else {
                try_v256_shuffle(fx, args, ret)
            };
        }
        _ => return false,
    }
    true
}

fn write_packed_lanes<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, ret: CPlace<'tcx>, vals: impl IntoIterator<Item = Value>) {
    let d = dest(fx, ret);
    let mut off = 0i64;
    for v in vals {
        let step = i64::from(fx.bcx.ty(v).bytes());
        d.ptr.offset_i64(fx, off).store(fx, v, MemFlags::default());
        off += step;
    }
    finish_dest(fx, d);
}

fn extract_shuffle_indices<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    n: &str,
    generic_args: crate::intrinsics::GenericArgs<'tcx>,
    args: &[Spanned<Operand<'tcx>>],
    out_count: u64,
) -> Option<Vec<u32>> {
    if n == "simd_shuffle_const_generic" {
        shuffle_const_generic_indices(generic_args).filter(|idx| idx.len() == out_count as usize)
    } else {
        let bytes = const_operand_bytes(fx, &args[2].node, out_count * 4)?;
        (0..out_count as usize)
            .map(|i| read_target_uint(fx.tcx.data_layout.endian, &bytes[i * 4..i * 4 + 4]).ok().map(|v| v as u32))
            .collect()
    }
}

fn emit_masked_lane_mem<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    is_store: bool,
    flags: MemFlags,
    l: &Lanes<'tcx>,
    items: Vec<(Value, Value, i32, Value)>,
    ret: CPlace<'tcx>,
) {
    if is_store {
        for (active, addr, off, v) in items {
            let (blk, next) = (fx.bcx.create_block(), fx.bcx.create_block());
            fx.bcx.brif(active, blk, &[], next, &[]);
            fx.bcx.seal_block(blk);
            fx.bcx.switch_to_block(blk);
            fx.bcx.store(flags, v, addr, off);
            fx.bcx.jump(next, &[]);
            fx.bcx.seal_block(next);
            fx.bcx.switch_to_block(next);
        }
    } else {
        let mut results = Vec::with_capacity(items.len());
        for (active, addr, off, def) in items {
            let (blk, next) = (fx.bcx.create_block(), fx.bcx.create_block());
            let lane_val = fx.bcx.append_block_param(next, l.ty);
            fx.bcx.brif(active, blk, &[], next, &[def]);
            fx.bcx.seal_block(blk);
            fx.bcx.switch_to_block(blk);
            let loaded = fx.bcx.load(l.ty, flags, addr, off);
            fx.bcx.jump(next, &[loaded]);
            fx.bcx.seal_block(next);
            fx.bcx.switch_to_block(next);
            results.push(lane_val);
        }
        let d = dest(fx, ret);
        for (i, v) in results.into_iter().enumerate() {
            write_lane(fx, d.ptr, l, i as u64, v);
        }
        finish_dest(fx, d);
    }
}

fn plan_128_half_shuffle(bidx: &[u8]) -> Option<([u8; 2], [u8; 16])> {
    let mut srcs: smallvec::SmallVec<[u8; 2]> = smallvec::SmallVec::new();
    let mut idx = [0u8; 16];
    for (i, &bi) in bidx.iter().enumerate() {
        let half = bi / 16;
        let pos = match srcs.iter().position(|&h| h == half) {
            Some(p) => p,
            None if srcs.len() < 2 => { srcs.push(half); srcs.len() - 1 }
            None => return None,
        };
        idx[i] = (pos as u8) * 16 + (bi % 16);
    }
    Some(([srcs[0], srcs.get(1).copied().unwrap_or(srcs[0])], idx))
}

/// Lowers 256-bit `simd_shuffle` patterns (and 16B->4B prefix) to native AVX2 VEX ops or `VConcat`/`VHalf`.
fn try_v256_shuffle<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) -> bool {
    let (in_ty, in_ty1, ret_ty) = (simd_arg_ty(fx, args, 0), simd_arg_ty(fx, args, 1), ret.layout().ty);
    if !in_ty.is_simd() || !ret_ty.is_simd() || in_ty != in_ty1 { return false; }
    let ((in_count, in_lane), (out_count, out_lane)) = (in_ty.simd_size_and_type(fx.tcx), ret_ty.simd_size_and_type(fx.tcx));
    if in_lane != out_lane { return false; }
    let (lb, in_bytes, out_bytes) = (fx.layout_of(in_lane).size.bytes(), fx.layout_of(in_ty).size.bytes(), fx.layout_of(ret_ty).size.bytes());
    if in_count * lb != in_bytes || out_count * lb != out_bytes { return false; }

    let Some(indices) = extract_shuffle_indices(fx, "simd_shuffle", Default::default(), args, out_count) else { return false };
    // 16B -> 4B contiguous prefix (`_mm256_cvtepi8_epi64` / `_mm256_cvtepu8_epi64`).
    if in_bytes == 16 && out_bytes == 4 {
        let from_b = if indices[0] == 0 { false } else if u64::from(indices[0]) == in_count { true } else { return false };
        let base = if from_b { in_count } else { 0 };
        if !(0..out_count).all(|i| u64::from(indices[i as usize]) == base + i) { return false; }
        let (x, y) = (codegen_operand(fx, &args[0].node), codegen_operand(fx, &args[1].node));
        let w = mem(fx, if from_b { y } else { x }).load(fx, Type::I32, MemFlags::default());
        let d = dest(fx, ret);
        d.ptr.store(fx, w, MemFlags::default());
        finish_dest(fx, d);
        return true;
    }
    if !matches!((in_bytes, out_bytes), (32, 32) | (32, 16) | (16, 32)) { return false; }
    if out_bytes == 32 && matches!(in_lane.kind(), ty::Float(ty::FloatTy::F32 | ty::FloatTy::F64)) {
        let (x, y) = (codegen_operand(fx, &args[0].node), codegen_operand(fx, &args[1].node));
        if try_avx_float_shuffle_256(fx, x, y, &indices, ret) { return true; }
    }
    let mut bidx = Vec::with_capacity(out_bytes as usize);
    for &k in &indices {
        let k = u64::from(k);
        if k >= 2 * in_count { return false; }
        let base = if k < in_count { k * lb } else { in_bytes + (k - in_count) * lb };
        for b in 0..lb { bidx.push((base + b) as u8); }
    }
    let (a_zero, b_zero, avx2) = (is_const_zero(fx, &args[0].node, in_bytes), is_const_zero(fx, &args[1].node, in_bytes), v256_avx2_enabled(fx));
    let contiguous = |slice: &[u8], start: u8| slice.iter().enumerate().all(|(i, &b)| b == start + i as u8);
    let call_v256 = |fx: &mut FunctionCx<'_, '_, 'tcx>, name: &str, params: &[Type], vals: &[Value]| {
        let r = fx.lib_call(name, params, &[Type::V256], vals)[0];
        store_v256(fx, ret, r);
        true
    };

    // Case 1: 32B -> 16B.
    if in_bytes == 32 && out_bytes == 16 {
        let Some(rt) = shuffle_vec_ty(fx, ret_ty) else { return false };
        let (x, y) = (codegen_operand(fx, &args[0].node), codegen_operand(fx, &args[1].node));
        if let Some(h) = (0..4u8).find(|&h| contiguous(&bidx, h * 16)) {
            let v = load_v256(fx, if h < 2 { x } else { y });
            let r = fx.bcx.vhalf((h & 1) != 0, v);
            store_v(fx, ret, r, rt);
            return true;
        }
        let Some(([h0, h1], idx)) = plan_128_half_shuffle(&bidx) else { return false };
        let get_half = |fx: &mut FunctionCx<'_, '_, 'tcx>, h: u8| {
            let v = load_v256(fx, if h < 2 { x } else { y });
            fx.bcx.vhalf((h & 1) != 0, v)
        };
        let s0 = get_half(fx, h0);
        let s1 = if h1 == h0 { s0 } else { get_half(fx, h1) };
        let r = fx.bcx.shuffle(s0, s1, idx);
        store_v(fx, ret, r, rt);
        return true;
    }

    // Case 2: 16B -> 32B.
    if in_bytes == 16 && out_bytes == 32 {
        let Some(vt) = shuffle_vec_ty(fx, in_ty) else { return false };
        let (x, y) = (codegen_operand(fx, &args[0].node), codegen_operand(fx, &args[1].node));
        let half_src = |s: &[u8]| {
            if contiguous(s, 0) || (a_zero && s.iter().all(|&b| b < 16)) { Some(0) }
            else if contiguous(s, 16) || (b_zero && s.iter().all(|&b| b >= 16)) { Some(1) }
            else { None }
        };
        if let (Some(h0), Some(h1)) = (half_src(&bidx[0..16]), half_src(&bidx[16..32])) {
            let lo = load_v(fx, if h0 == 0 { x } else { y }, vt);
            let hi = if h1 == h0 { lo } else { load_v(fx, if h1 == 0 { x } else { y }, vt) };
            let r = fx.bcx.vconcat(lo, hi);
            store_v256(fx, ret, r);
            return true;
        }
        if avx2 {
            for (ew, helper) in [(1usize, "b"), (2, "w"), (4, "d"), (8, "q")] {
                for (src_off, use_b) in [(0u8, false), (16u8, true)] {
                    if bidx.iter().enumerate().all(|(i, &b)| b == src_off + (i % ew) as u8) {
                        let s = load_v(fx, if use_b { y } else { x }, vt);
                        return call_v256(fx, &format!("__forge_x86_vpbroadcast{helper}_256"), &[Type::V128], &[s]);
                    }
                }
            }
        }
        let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
        let (lo_idx, hi_idx): ([u8; 16], [u8; 16]) = (bidx[0..16].try_into().unwrap(), bidx[16..32].try_into().unwrap());
        let lo = fx.bcx.shuffle(a, b, lo_idx);
        let hi = if hi_idx == lo_idx { lo } else { fx.bcx.shuffle(a, b, hi_idx) };
        let r = fx.bcx.vconcat(lo, hi);
        store_v256(fx, ret, r);
        return true;
    }

    // Case 3: 32B + 32B -> 32B.
    let (x, y) = (codegen_operand(fx, &args[0].node), codegen_operand(fx, &args[1].node));
    if contiguous(&bidx, 0) { let a = load_v256(fx, x); store_v256(fx, ret, a); return true; }
    if contiguous(&bidx, 32) { let b = load_v256(fx, y); store_v256(fx, ret, b); return true; }

    if avx2 {
        let load_pair = |fx: &mut FunctionCx<'_, '_, 'tcx>, o0: u8, o1: u8| match (o0, o1) {
            (0, 32) => (load_v256(fx, x), load_v256(fx, y)),
            (32, 0) => (load_v256(fx, y), load_v256(fx, x)),
            (0, 0) => { let a = load_v256(fx, x); (a, a) }
            _ => { let b = load_v256(fx, y); (b, b) }
        };
        // 1. vinserti128.
        for (lo, hi, base_b, lane) in [(32u8, 16u8, false, 0), (0, 32, false, 1), (0, 48, true, 0), (32, 0, true, 1)] {
            if contiguous(&bidx[0..16], lo) && contiguous(&bidx[16..32], hi) {
                let (base, ins) = if base_b { (load_v256(fx, y), load_v256(fx, x)) } else { (load_v256(fx, x), load_v256(fx, y)) };
                let ins_lo = fx.bcx.vhalf(false, ins);
                return call_v256(fx, &format!("__forge_x86_vinserti128_256_{lane}"), &[Type::V256, Type::V128], &[base, ins_lo]);
            }
        }
        // 2. vperm2i128.
        let lane128 = |s: &[u8]| {
            if (a_zero && s.iter().all(|&b| b < 32)) || (b_zero && s.iter().all(|&b| b >= 32)) { Some(8) }
            else { (0..4u8).find(|&c| contiguous(s, c * 16)) }
        };
        if let (Some(c0), Some(c1)) = (lane128(&bidx[0..16]), lane128(&bidx[16..32])) {
            let (a, b) = (load_v256(fx, x), load_v256(fx, y));
            return call_v256(fx, &format!("__forge_x86_vperm2i128_256_{}", c0 | (c1 << 4)), &[Type::V256; 2], &[a, b]);
        }
        // 3. vpslldq / vpsrldq (one operand const zero).
        for (is_z, z_lo, z_hi, src_off, src_op) in [(a_zero, 0u8, 32u8, 32u8, y), (b_zero, 32u8, 64u8, 0u8, x)] {
            if !is_z { continue; }
            if bidx.iter().all(|&b| (z_lo..z_hi).contains(&b)) {
                let z = vconst256_bytes(fx, [0u8; 32]);
                store_v256(fx, ret, z);
                return true;
            }
            for k in 1..16usize {
                let is_shl = [0usize, 16].iter().all(|&h| (0..k).all(|i| (z_lo..z_hi).contains(&bidx[h + i])) && (k..16).all(|i| bidx[h + i] == src_off + (h + i - k) as u8));
                let is_shr = !is_shl && [0usize, 16].iter().all(|&h| (0..16 - k).all(|i| bidx[h + i] == src_off + (h + i + k) as u8) && (16 - k..16).all(|i| (z_lo..z_hi).contains(&bidx[h + i])));
                if is_shl || is_shr {
                    let s = load_v256(fx, src_op);
                    return call_v256(fx, &format!("__forge_x86_{}_256_{k}", if is_shl { "vpslldq" } else { "vpsrldq" }), &[Type::V256], &[s]);
                }
            }
        }
        // 4. vpalignr.
        for &(hi_off, lo_off) in &[(32u8, 0u8), (0, 32), (0, 0), (32, 32)] {
            for k in 1..16usize {
                if [0usize, 16].iter().all(|&h| (0..16).all(|i| bidx[h + i] == if i < 16 - k { lo_off + (h + i + k) as u8 } else { hi_off + (h + i + k - 16) as u8 })) {
                    let (hi_v, lo_v) = load_pair(fx, hi_off, lo_off);
                    return call_v256(fx, &format!("__forge_x86_vpalignr_256_{k}"), &[Type::V256; 2], &[hi_v, lo_v]);
                }
            }
        }
        // 5. vpunpck{l,h}{bw,wd,dq,qdq}.
        for &(ew, high, sfx) in &[(1usize, false, "lbw"), (2, false, "lwd"), (4, false, "ldq"), (8, false, "lqdq"), (1, true, "hbw"), (2, true, "hwd"), (4, true, "hdq"), (8, true, "hqdq")] {
            let off = if high { 8usize } else { 0 };
            for &(s0_off, s1_off) in &[(0u8, 32u8), (32, 0), (0, 0), (32, 32)] {
                if [0usize, 16].iter().all(|&h| (0..16 / ew).all(|e| {
                    let base = if e % 2 == 0 { s0_off } else { s1_off };
                    (0..ew).all(|b| bidx[h + e * ew + b] == base + (h + off + (e / 2) * ew + b) as u8)
                })) {
                    let (v0, v1) = load_pair(fx, s0_off, s1_off);
                    return call_v256(fx, &format!("__forge_x86_vpunpck{sfx}_256"), &[Type::V256; 2], &[v0, v1]);
                }
            }
        }
        // 6. vpblendd.
        if (0..8usize).all(|d| contiguous(&bidx[d * 4..d * 4 + 4], (d * 4) as u8) || contiguous(&bidx[d * 4..d * 4 + 4], 32 + (d * 4) as u8)) {
            let imm = (0..8usize).fold(0u8, |m, d| m | (u8::from(bidx[d * 4] >= 32) << d));
            let (a, b) = (load_v256(fx, x), load_v256(fx, y));
            return call_v256(fx, &format!("__forge_x86_vpblendd_256_{imm}"), &[Type::V256; 2], &[a, b]);
        }
        // 7. vpblendw.
        if (0..8usize).all(|w| {
            (contiguous(&bidx[w * 2..w * 2 + 2], (w * 2) as u8) && contiguous(&bidx[16 + w * 2..16 + w * 2 + 2], 16 + (w * 2) as u8))
                || (contiguous(&bidx[w * 2..w * 2 + 2], 32 + (w * 2) as u8) && contiguous(&bidx[16 + w * 2..16 + w * 2 + 2], 48 + (w * 2) as u8))
        }) {
            let imm = (0..8usize).fold(0u8, |m, w| m | (u8::from(bidx[w * 2] >= 32) << w));
            let (a, b) = (load_v256(fx, x), load_v256(fx, y));
            return call_v256(fx, &format!("__forge_x86_vpblendw_256_{imm}"), &[Type::V256; 2], &[a, b]);
        }
        // 8-12. Single-source patterns.
        let single_src = if bidx.iter().all(|&b| b < 32) { Some((0u8, x)) } else if bidx.iter().all(|&b| b >= 32) { Some((32u8, y)) } else { None };
        if let Some((src_off, src_op)) = single_src {
            let rel: [u8; 32] = std::array::from_fn(|i| bidx[i] - src_off);
            if (0..4usize).all(|q| rel[q * 8] % 8 == 0 && contiguous(&rel[q * 8..q * 8 + 8], rel[q * 8])) {
                let imm = (0..4usize).fold(0u8, |acc, q| acc | ((rel[q * 8] / 8) << (2 * q)));
                let s = load_v256(fx, src_op);
                return call_v256(fx, &format!("__forge_x86_vpermq_256_{imm}"), &[Type::V256], &[s]);
            }
            if (0..4usize).all(|d| rel[d * 4] < 16 && rel[d * 4] % 4 == 0 && contiguous(&rel[d * 4..d * 4 + 4], rel[d * 4]) && contiguous(&rel[16 + d * 4..16 + d * 4 + 4], rel[d * 4] + 16)) {
                let imm = (0..4usize).fold(0u8, |acc, d| acc | ((rel[d * 4] / 4) << (2 * d)));
                let s = load_v256(fx, src_op);
                return call_v256(fx, &format!("__forge_x86_vpshufd_256_{imm}"), &[Type::V256], &[s]);
            }
            for (is_hi, helper) in [(false, "vpshuflw"), (true, "vpshufhw")] {
                let (keep, shuf): (usize, usize) = if is_hi { (0, 8) } else { (8, 0) };
                if contiguous(&rel[keep..keep + 8], keep as u8)
                    && contiguous(&rel[16 + keep..24 + keep], (16 + keep) as u8)
                    && (0..4usize).all(|w| {
                        let b = rel[shuf + w * 2];
                        (shuf as u8..shuf as u8 + 8).contains(&b) && b % 2 == 0
                            && contiguous(&rel[shuf + w * 2..shuf + w * 2 + 2], b)
                            && contiguous(&rel[16 + shuf + w * 2..16 + shuf + w * 2 + 2], b + 16)
                    })
                {
                    let imm = (0..4usize).fold(0u8, |acc, w| acc | (((rel[shuf + w * 2] - shuf as u8) / 2) << (2 * w)));
                    let s = load_v256(fx, src_op);
                    return call_v256(fx, &format!("__forge_x86_{helper}_256_{imm}"), &[Type::V256], &[s]);
                }
            }
            for (ew, sfx) in [(1usize, "b"), (2, "w"), (4, "d"), (8, "q")] {
                if rel.iter().enumerate().all(|(i, &b)| b == (i % ew) as u8) {
                    let s = load_v256(fx, src_op);
                    let lo = fx.bcx.vhalf(false, s);
                    return call_v256(fx, &format!("__forge_x86_vpbroadcast{sfx}_256"), &[Type::V128], &[lo]);
                }
            }
            if (0..8usize).all(|d| rel[d * 4] % 4 == 0 && contiguous(&rel[d * 4..d * 4 + 4], rel[d * 4])) {
                let mut idx_bytes = [0u8; 32];
                for d in 0..8usize { idx_bytes[d * 4..d * 4 + 4].copy_from_slice(&((rel[d * 4] / 4) as u32).to_le_bytes()); }
                let (s, idx_v) = (load_v256(fx, src_op), vconst256_bytes(fx, idx_bytes));
                return call_v256(fx, "__forge_x86_vpermd_256", &[Type::V256; 2], &[s, idx_v]);
            }
        }
        // 13. In-lane byte shuffle (`vpshufb`).
        if (0..16usize).all(|i| bidx[i] < 16 || (32..48).contains(&bidx[i]))
            && (16..32usize).all(|i| (16..32).contains(&bidx[i]) || bidx[i] >= 48)
        {
            let (mut ma, mut mb, mut uses_a, mut uses_b) = ([0x80u8; 32], [0x80u8; 32], false, false);
            for (i, &bi) in bidx.iter().enumerate() {
                if bi < 32 { if !a_zero { ma[i] = bi & 15; uses_a = true; } }
                else if !b_zero { mb[i] = (bi - 32) & 15; uses_b = true; }
            }
            let r = match (uses_a, uses_b) {
                (false, false) => vconst256_bytes(fx, [0u8; 32]),
                (true, false) => { let (a, m) = (load_v256(fx, x), vconst256_bytes(fx, ma)); fx.lib_call("__forge_x86_vpshufb_256", &[Type::V256; 2], &[Type::V256], &[a, m])[0] }
                (false, true) => { let (b, m) = (load_v256(fx, y), vconst256_bytes(fx, mb)); fx.lib_call("__forge_x86_vpshufb_256", &[Type::V256; 2], &[Type::V256], &[b, m])[0] }
                (true, true) => {
                    let (a, b, m_a, m_b) = (load_v256(fx, x), load_v256(fx, y), vconst256_bytes(fx, ma), vconst256_bytes(fx, mb));
                    let ta = fx.lib_call("__forge_x86_vpshufb_256", &[Type::V256; 2], &[Type::V256], &[a, m_a])[0];
                    let tb = fx.lib_call("__forge_x86_vpshufb_256", &[Type::V256; 2], &[Type::V256], &[b, m_b])[0];
                    fx.bcx.vbinary(BinaryOp::Bor, VecShape::I8x32, ta, tb)
                }
            };
            store_v256(fx, ret, r);
            return true;
        }
    }

    // 14. Fallback: VHalf + 128-bit Shuffle + VConcat.
    let (Some(p0), Some(p1)) = (plan_128_half_shuffle(&bidx[0..16]), plan_128_half_shuffle(&bidx[16..32])) else { return false };
    let (a, b) = (load_v256(fx, x), load_v256(fx, y));
    let mut halves: [Option<Value>; 4] = [None; 4];
    let mut get = |fx: &mut FunctionCx<'_, '_, 'tcx>, h: u8| -> Value {
        *halves[h as usize].get_or_insert_with(|| fx.bcx.vhalf((h & 1) != 0, if h < 2 { a } else { b }))
    };
    let (vp0, vq0) = (get(fx, p0.0[0]), get(fx, p0.0[1]));
    let r_lo = fx.bcx.shuffle(vp0, vq0, p0.1);
    let (vp1, vq1) = (get(fx, p1.0[0]), get(fx, p1.0[1]));
    let r_hi = fx.bcx.shuffle(vp1, vq1, p1.1);
    let r = fx.bcx.vconcat(r_lo, r_hi);
    store_v256(fx, ret, r);
    true
}

/// Lowers AVX 256-bit float shuffles (and `vperm2f128` / `vbroadcastf128`) directly to native YMM instructions.
fn try_avx_float_shuffle_256<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    x: CValue<'tcx>,
    y: CValue<'tcx>,
    indices: &[u32],
    ret: CPlace<'tcx>,
) -> bool {
    if !v256_enabled(fx) || ret.layout().size.bytes() != 32 {
        return false;
    }
    let in_bytes = x.layout().size.bytes();
    let (in_count, in_lane_ty) = x.layout().ty.simd_size_and_type(fx.tcx);
    let (out_count, out_lane_ty) = ret.layout().ty.simd_size_and_type(fx.tcx);
    if in_lane_ty != out_lane_ty || indices.len() != out_count as usize {
        return false;
    }
    // 128-bit broadcast into 256-bit (`_mm256_broadcast_ps` / `_mm256_broadcast_pd`): [0..n, 0..n].
    if in_bytes == 16 && out_count == 2 * in_count {
        let half = in_count as usize;
        if indices[..half].iter().enumerate().all(|(i, &k)| k as usize == i)
            && indices[half..].iter().enumerate().all(|(i, &k)| k as usize == i)
        {
            let v = if let Some(s) = x.try_scalar() {
                fx.bcx.vconcat(s, s)
            } else {
                let p = mem(fx, x).get_addr(fx);
                fx.lib_call("__forge_x86_broadcastf128_256", &[fx.ptr_ty()], &[Type::V256], &[p])[0]
            };
            store_v256(fx, ret, v);
            return true;
        }
        return false;
    }
    if in_bytes != 32 || in_count != out_count {
        return false;
    }
    let n = out_count as usize;
    let half = n / 2;
    // Check 128-bit lane permute (`vperm2f128`): each 128-bit output half is an intact 128-bit input half.
    let intact_half = |slice: &[u32]| -> Option<u8> {
        let first = slice[0] as usize;
        if !first.is_multiple_of(half) || first / half >= 4 {
            return None;
        }
        slice.iter().enumerate().all(|(i, &k)| k as usize == first + i).then_some((first / half) as u8)
    };
    if let (Some(p), Some(q)) = (intact_half(&indices[..half]), intact_half(&indices[half..])) {
        let (a, b) = (load_v256(fx, x), load_v256(fx, y));
        let name = format!("__forge_x86_perm2f128_256_{}", p | (q << 4));
        let v = fx.lib_call(&name, &[Type::V256, Type::V256], &[Type::V256], &[a, b])[0];
        store_v256(fx, ret, v);
        return true;
    }
    let call2 = |fx: &mut FunctionCx<'_, '_, 'tcx>, name: &str| {
        let (a, b) = (load_v256(fx, x), load_v256(fx, y));
        let v = fx.lib_call(name, &[Type::V256; 2], &[Type::V256], &[a, b])[0];
        store_v256(fx, ret, v);
        true
    };
    let call1 = |fx: &mut FunctionCx<'_, '_, 'tcx>, name: &str, use_a: bool| {
        let s = load_v256(fx, if use_a { x } else { y });
        let v = fx.lib_call(name, &[Type::V256], &[Type::V256], &[s])[0];
        store_v256(fx, ret, v);
        true
    };
    let (is_f32, is_f64) = (
        matches!(in_lane_ty.kind(), ty::Float(ty::FloatTy::F32)),
        matches!(in_lane_ty.kind(), ty::Float(ty::FloatTy::F64)),
    );
    if is_f32 && n == 8 {
        let idx: [u32; 8] = indices.try_into().unwrap();
        if idx == [0, 8, 1, 9, 4, 12, 5, 13] { return call2(fx, "__forge_x86_unpcklps_256"); }
        if idx == [2, 10, 3, 11, 6, 14, 7, 15] { return call2(fx, "__forge_x86_unpckhps_256"); }
        let (all_a, all_b) = (idx.iter().all(|&k| k < 8), idx.iter().all(|&k| (8..16).contains(&k)));
        if all_a || all_b {
            let rel = idx.map(|k| k & 7);
            if rel == [0, 0, 2, 2, 4, 4, 6, 6] { return call1(fx, "__forge_x86_movsldup_256", all_a); }
            if rel == [1, 1, 3, 3, 5, 5, 7, 7] { return call1(fx, "__forge_x86_movshdup_256", all_a); }
            if rel[..4].iter().all(|&k| k < 4) && (0..4).all(|k| rel[4 + k] == rel[k] + 4) {
                let imm = rel[0] | (rel[1] << 2) | (rel[2] << 4) | (rel[3] << 6);
                return call1(fx, &format!("__forge_x86_permilps_256_{imm}"), all_a);
            }
        }
        if idx.iter().enumerate().all(|(i, &k)| k as usize == i || k as usize == 8 + i) {
            let imm: u8 = idx.iter().enumerate().fold(0, |m, (i, &k)| m | (u8::from(k >= 8) << i));
            return call2(fx, &format!("__forge_x86_blendps_256_{imm}"));
        }
        if idx[0] < 4 && idx[1] < 4 && (8..12).contains(&idx[2]) && (8..12).contains(&idx[3])
            && (0..4).all(|k| idx[4 + k] == idx[k] + 4)
        {
            let imm = idx[0] | (idx[1] << 2) | ((idx[2] - 8) << 4) | ((idx[3] - 8) << 6);
            return call2(fx, &format!("__forge_x86_shufps_256_{imm}"));
        }
    } else if is_f64 && n == 4 {
        let idx: [u32; 4] = indices.try_into().unwrap();
        if idx == [0, 4, 2, 6] { return call2(fx, "__forge_x86_unpcklpd_256"); }
        if idx == [1, 5, 3, 7] { return call2(fx, "__forge_x86_unpckhpd_256"); }
        let (all_a, all_b) = (idx.iter().all(|&k| k < 4), idx.iter().all(|&k| (4..8).contains(&k)));
        if all_a || all_b {
            let rel = idx.map(|k| k & 3);
            if rel == [0, 0, 2, 2] { return call1(fx, "__forge_x86_movddup_256", all_a); }
            if rel[0] < 2 && rel[1] < 2 && (2..4).contains(&rel[2]) && (2..4).contains(&rel[3]) {
                let imm = rel[0] | (rel[1] << 1) | ((rel[2] - 2) << 2) | ((rel[3] - 2) << 3);
                return call1(fx, &format!("__forge_x86_permilpd_256_{imm}"), all_a);
            }
        }
        if idx.iter().enumerate().all(|(i, &k)| k as usize == i || k as usize == 4 + i) {
            let imm: u8 = idx.iter().enumerate().fold(0, |m, (i, &k)| m | (u8::from(k >= 4) << i));
            return call2(fx, &format!("__forge_x86_blendpd_256_{imm}"));
        }
        if idx[0] < 2 && (4..6).contains(&idx[1]) && (2..4).contains(&idx[2]) && (6..8).contains(&idx[3]) {
            let imm = idx[0] | ((idx[1] - 4) << 1) | ((idx[2] - 2) << 2) | ((idx[3] - 6) << 3);
            return call2(fx, &format!("__forge_x86_shufpd_256_{imm}"));
        }
    }
    false
}

/// Lane-wise operations on vectors of several 16-byte chunks: one `v128` operation
/// per 16-byte chunk instead of scalar code per lane.
fn try_wide_vector_intrinsic<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    n: &str,
    generic_args: crate::intrinsics::GenericArgs<'tcx>,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) -> bool {
    let ret_ty = ret.layout().ty;
    let op = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| codegen_operand(fx, &args[i].node);
    match n {
        "simd_eq" | "simd_ne" | "simd_lt" | "simd_le" | "simd_gt" | "simd_ge" => {
            let (Some((vt, k)), Some((rt, rk))) = (wide_ty(fx, simd_arg_ty(fx, args, 0)), wide_ty(fx, ret_ty)) else {
                return false;
            };
            if rk != k || rt.count != vt.count || rt.shape.lane_bits() != vt.shape.lane_bits() || rt.shape.is_float() {
                return false;
            }
            if vt.shape.is_float() {
                let cc = simd_float_cc(n);
                if is_wasm32(fx) && !wasm_supports_vfcmp(cc, vt.shape) { return false; }
                let (x, y) = (op(fx, 0), op(fx, 1));
                let (a, b) = (load_chunks(fx, x, k), load_chunks(fx, y, k));
                let m: Vec<Value> = (0..k as usize).map(|h| fx.bcx.vfcmp(cc, vt.shape, a[h], b[h])).collect();
                store_chunks(fx, ret, &m);
            } else {
                let cc = simd_int_cc(n, vt.signed);
                if is_wasm32(fx) && !wasm_supports_vicmp(cc, vt.shape) { return false; }
                let (x, y) = (op(fx, 0), op(fx, 1));
                let (a, b) = (load_chunks(fx, x, k), load_chunks(fx, y, k));
                let m: Vec<Value> = (0..k as usize).map(|h| fx.bcx.vicmp(cc, vt.shape, a[h], b[h])).collect();
                store_chunks(fx, ret, &m);
            }
        }
        "simd_add" | "simd_sub" | "simd_mul" | "simd_div" | "simd_fmin" | "simd_fmax"
        | "simd_minimum_number_nsz" | "simd_maximum_number_nsz"
        | "simd_and" | "simd_or" | "simd_xor" | "simd_shl" | "simd_shr" => {
            let Some((vt, k)) = wide_ty(fx, simd_arg_ty(fx, args, 0)) else { return false };
            if wide_ty(fx, simd_arg_ty(fx, args, 1)) != Some((vt, k)) || wide_ty(fx, ret_ty) != Some((vt, k)) {
                return false;
            }
            let Some(bop) = simd_binary_op(n, vt.shape.is_float(), vt.signed, false) else { return false };
            if is_wasm32(fx) && !wasm_supports_vbinary(bop, vt.shape) {
                return false;
            }
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (a, b) = (load_chunks(fx, x, k), load_chunks(fx, y, k));
            let v: Vec<Value> = (0..k as usize).map(|h| fx.bcx.vbinary(bop, vt.shape, a[h], b[h])).collect();
            store_chunks(fx, ret, &v);
        }
        "simd_select" => {
            let (Some((mt, mk)), Some((vt, k))) = (wide_ty(fx, simd_arg_ty(fx, args, 0)), wide_ty(fx, simd_arg_ty(fx, args, 1))) else {
                return false;
            };
            if mk != k || mt.count != vt.count || mt.shape.lane_bits() != vt.shape.lane_bits() || wide_ty(fx, ret_ty) != Some((vt, k)) {
                return false;
            }
            let (m, x, y) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let (mc, a, b) = (load_chunks(fx, m, k), load_chunks(fx, x, k), load_chunks(fx, y, k));
            let v: Vec<Value> = (0..k as usize).map(|h| fx.bcx.vselect(mc[h], a[h], b[h])).collect();
            store_chunks(fx, ret, &v);
        }
        "simd_saturating_add" | "simd_saturating_sub" => {
            let Some((vt, k)) = wide_ty(fx, simd_arg_ty(fx, args, 0)) else { return false };
            let Some(sat) = saturating(fx, n, vt) else { return false };
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (a, b) = (load_chunks(fx, x, k), load_chunks(fx, y, k));
            let v: Vec<Value> = a.into_iter().zip(b).map(|(a, b)| sat(fx, a, b)).collect();
            store_chunks(fx, ret, &v);
        }
        "simd_fma" => {
            let Some((vt, k)) = wide_ty(fx, simd_arg_ty(fx, args, 0)) else { return false };
            if !vt.shape.is_float() {
                return false;
            }
            if v256_allowed() && has_x86_feature(fx, "fma") {
                if !k.is_multiple_of(2) {
                    return false;
                }
                let (x, y, z) = (op(fx, 0), op(fx, 1), op(fx, 2));
                let (px, py, pz) = (mem(fx, x), mem(fx, y), mem(fx, z));
                let d = dest(fx, ret);
                for off in (0..k as i64 * 16).step_by(32) {
                    let a = px.offset_i64(fx, off).load(fx, Type::V256, MemFlags::default());
                    let b = py.offset_i64(fx, off).load(fx, Type::V256, MemFlags::default());
                    let c = pz.offset_i64(fx, off).load(fx, Type::V256, MemFlags::default());
                    let v = x86_fma_256(fx, vt.shape, a, b, c);
                    d.ptr.offset_i64(fx, off).store(fx, v, MemFlags::default());
                }
                finish_dest(fx, d);
                return true;
            }
            if !is_aarch64(fx) {
                return false;
            }
            let (x, y, z) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let (a, b, c) = (load_chunks(fx, x, k), load_chunks(fx, y, k), load_chunks(fx, z, k));
            let v: Vec<Value> = (0..k as usize).map(|h| fused_multiply_add(fx, vt.shape, a[h], b[h], c[h])).collect();
            store_chunks(fx, ret, &v);
        }
        "simd_shuffle" | "simd_shuffle_const_generic" => {
            let chunks = |fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>| {
                shuffle_wide_ty(fx, ty).or_else(|| shuffle_vec_ty(fx, ty).filter(|v| v.bytes == 16).map(|v| (v, 1)))
            };
            let (Some((vt, k)), Some((rt, rk))) = (chunks(fx, simd_arg_ty(fx, args, 0)), chunks(fx, ret_ty)) else {
                return false;
            };
            if (k < 2 && rk < 2) || rt.shape != vt.shape || chunks(fx, simd_arg_ty(fx, args, 1)) != Some((vt, k)) {
                return false;
            }
            let Some(indices) = extract_shuffle_indices(fx, n, generic_args, args, rt.count * rk) else { return false };
            if rk == 2 && v256_enabled(fx) {
                let (x, y) = (op(fx, 0), op(fx, 1));
                if try_avx_float_shuffle_256(fx, x, y, &indices, ret) {
                    return true;
                }
                let Some(plan) = plan_wide_shuffle_chunks(vt.count, k, rt.count, rk, (vt.shape.lane_bits() / 8) as u64, &indices) else {
                    return false;
                };
                emit_wide_shuffle_chunks(fx, x, y, k, &plan, ret);
                return true;
            }
            let Some(plan) = plan_wide_shuffle_chunks(vt.count, k, rt.count, rk, (vt.shape.lane_bits() / 8) as u64, &indices) else {
                return false;
            };
            let (x, y) = (op(fx, 0), op(fx, 1));
            emit_wide_shuffle_chunks(fx, x, y, k, &plan, ret);
        }
        "simd_splat" => {
            let Some((rt, k)) = wide_ty(fx, ret_ty) else { return false };
            let e = op(fx, 0).load_scalar(fx);
            let v = fx.bcx.splat(rt.shape, e);
            store_chunks(fx, ret, &vec![v; k as usize]);
        }
        "simd_bitmask" => {
            let Some((vt, k)) = wide_ty(fx, simd_arg_ty(fx, args, 0)) else { return false };
            let BackendRepr::Scalar(s) = ret.layout().backend_repr else { return false };
            let rty = fx.scalar_ty(s);
            if !rty.is_int() || (rty.bits() as u64) < vt.count * k {
                return false;
            }
            let x = op(fx, 0);
            let v = load_chunks(fx, x, k);
            let mut acc = None;
            for h in 0..k {
                let m = fx.bcx.vbitmask(vt.shape, v[h as usize]);
                let mut m = fx.bcx.int_cast(m, rty, false);
                if h > 0 {
                    let sh = fx.bcx.iconst(rty, (h * vt.count) as i64);
                    m = fx.bcx.ishl(m, sh);
                }
                acc = Some(match acc {
                    None => m,
                    Some(a) => fx.bcx.bor(a, m),
                });
            }
            ret.write_cvalue(fx, CValue::by_val(acc.unwrap(), ret.layout()));
        }
        _ => return false,
    }
    true
}

/// Lowers `name` with vector instructions when the types allow it. Returns
/// false (having emitted nothing) to fall back to lane-by-lane emulation.
fn try_vector_intrinsic<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    n: &str,
    generic_args: crate::intrinsics::GenericArgs<'tcx>,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) -> bool {
    if !wasm_simd_enabled(fx) || args.is_empty() {
        return false;
    }
    if avx512::try_evex_generic(fx, n, args, ret)
        || (v512_enabled(fx) && try_vreg_vector_intrinsic(fx, n, args, ret, 512))
        || (v256_enabled(fx) && try_vreg_vector_intrinsic(fx, n, args, ret, 256))
        || try_wide_vector_intrinsic(fx, n, generic_args, args, ret)
    {
        return true;
    }
    let ret_ty = ret.layout().ty;
    let op = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| codegen_operand(fx, &args[i].node);
    match n {
        "simd_eq" | "simd_ne" | "simd_lt" | "simd_le" | "simd_gt" | "simd_ge" => {
            let (Some(vt), Some(rt)) = (vec_ty(fx, simd_arg_ty(fx, args, 0)), vec_ty(fx, ret_ty)) else { return false };
            if rt.count != vt.count || rt.shape.lane_bits() != vt.shape.lane_bits() || rt.shape.is_float() {
                return false;
            }
            let m = if vt.shape.is_float() {
                let cc = simd_float_cc(n);
                if is_wasm32(fx) && !wasm_supports_vfcmp(cc, vt.shape) { return false; }
                let (x, y) = (op(fx, 0), op(fx, 1));
                let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
                fx.bcx.vfcmp(cc, vt.shape, a, b)
            } else {
                let cc = simd_int_cc(n, vt.signed);
                if is_wasm32(fx) && !wasm_supports_vicmp(cc, vt.shape) { return false; }
                let (x, y) = (op(fx, 0), op(fx, 1));
                let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
                fx.bcx.vicmp(cc, vt.shape, a, b)
            };
            store_v(fx, ret, m, rt);
        }
        "simd_bitmask" => {
            let Some(vt) = vec_ty(fx, simd_arg_ty(fx, args, 0)) else { return false };
            let BackendRepr::Scalar(s) = ret.layout().backend_repr else { return false };
            let rty = fx.scalar_ty(s);
            if vt.bytes != 16 || !rty.is_int() {
                return false;
            }
            let x = op(fx, 0);
            let v = load_v(fx, x, vt);
            let m = fx.bcx.vbitmask(vt.shape, v);
            let m = fx.bcx.int_cast(m, rty, false);
            ret.write_cvalue(fx, CValue::by_val(m, ret.layout()));
        }
        "simd_saturating_add" | "simd_saturating_sub" => {
            let Some(vt) = vec_ty(fx, simd_arg_ty(fx, args, 0)) else { return false };
            let Some(sat) = saturating(fx, n, vt) else { return false };
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
            let v = sat(fx, a, b);
            store_v(fx, ret, v, vt);
        }
        "simd_fma" if is_aarch64(fx) || has_x86_feature(fx, "fma") => {
            let Some(vt) = vec_ty(fx, simd_arg_ty(fx, args, 0)) else { return false };
            if !vt.shape.is_float() {
                return false;
            }
            let (x, y, z) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let (a, b, c) = (load_v(fx, x, vt), load_v(fx, y, vt), load_v(fx, z, vt));
            let v = if is_aarch64(fx) { fused_multiply_add(fx, vt.shape, a, b, c) } else { x86_fma_128(fx, vt.shape, a, b, c) };
            store_v(fx, ret, v, vt);
        }
        "simd_relaxed_fma" => {
            let Some(vt) = vec_ty(fx, simd_arg_ty(fx, args, 0)) else { return false };
            if !vt.shape.is_float() {
                return false;
            }
            let (x, y, z) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let (a, b, c) = (load_v(fx, x, vt), load_v(fx, y, vt), load_v(fx, z, vt));
            let v = if has_x86_feature(fx, "fma") {
                x86_fma_128(fx, vt.shape, a, b, c)
            } else {
                let m = fx.bcx.vbinary(BinaryOp::Fmul, vt.shape, a, b);
                fx.bcx.vbinary(BinaryOp::Fadd, vt.shape, m, c)
            };
            store_v(fx, ret, v, vt);
        }
        "simd_add" | "simd_sub" | "simd_mul" | "simd_div" | "simd_shl" | "simd_shr" | "simd_and" | "simd_or"
        | "simd_xor" | "simd_fmin" | "simd_fmax" | "simd_minimum_number_nsz" | "simd_maximum_number_nsz" => {
            let Some(vt) = vec_ty(fx, simd_arg_ty(fx, args, 0)) else { return false };
            let Some(bop) = simd_binary_op(n, vt.shape.is_float(), vt.signed, true) else { return false };
            if is_wasm32(fx) && !wasm_supports_vbinary(bop, vt.shape) {
                return false;
            }
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
            let v = fx.bcx.vbinary(bop, vt.shape, a, b);
            store_v(fx, ret, v, vt);
        }
        "simd_neg" | "simd_fabs" | "simd_fsqrt" | "simd_ceil" | "simd_floor" | "simd_round" | "simd_trunc"
        | "simd_round_ties_even" | "simd_ctpop" => {
            let Some(vt) = vec_ty(fx, simd_arg_ty(fx, args, 0)) else { return false };
            let Some(uop) = simd_unary_op(n, vt.shape.is_float(), vt.shape, true) else { return false };
            if is_wasm32(fx) && !wasm_supports_vunary(uop, vt.shape) {
                return false;
            }
            let x = op(fx, 0);
            let a = load_v(fx, x, vt);
            let v = fx.bcx.vunary(uop, vt.shape, a);
            store_v(fx, ret, v, vt);
        }
        "simd_cast" | "simd_as" => {
            let (Some(vt), Some(rt)) = (vec_ty(fx, simd_arg_ty(fx, args, 0)), vec_ty(fx, ret_ty)) else { return false };
            if is_aarch64(fx) && vt.shape == VecShape::F32x4 && vt.bytes == 8 && rt.shape == VecShape::F64x2 && rt.bytes == 16 {
                let x = op(fx, 0);
                let a = load_v(fx, x, vt);
                let v = fx.lib_call("__forge_a64_raw_0e617800_Dn_v128v128", &[Type::V128], &[Type::V128], &[a])[0];
                store_v(fx, ret, v, rt);
                return true;
            }
            if rt.count == vt.count
                && !vt.shape.is_float()
                && !rt.shape.is_float()
                && vt.bytes == 16
                && rt.bytes == 8
                && rt.shape.lane_bits() * 2 == vt.shape.lane_bits()
            {
                // Integer truncation to half-width lanes (`xtn`): keep the low
                // half of every lane. `uzp1(a, a)` byte pattern.
                let (lb, sb) = ((rt.shape.lane_bits() / 8) as u8, (vt.shape.lane_bits() / 8) as u8);
                let mut idx = [0u8; 16];
                for i in 0..16u8 {
                    let (lane, byte) = (i / lb, i % lb);
                    idx[i as usize] = (lane * sb + byte) % 16 + if i >= 8 { 16 } else { 0 };
                }
                let x = op(fx, 0);
                let a = load_v(fx, x, vt);
                let v = fx.bcx.shuffle(a, a, idx);
                store_v(fx, ret, v, rt);
                return true;
            }
            if rt.count == vt.count
                && !vt.shape.is_float()
                && !rt.shape.is_float()
                && vt.bytes == 8
                && rt.bytes == 16
                && rt.shape.lane_bits() == 2 * vt.shape.lane_bits()
            {
                // Integer widening to double-width lanes (`uxtl` / `sxtl`):
                // interleave the lanes with zeros, or with themselves and
                // shift the copy out arithmetically.
                if vt.signed && is_wasm32(fx) && !wasm_supports_vbinary(BinaryOp::Sshr, rt.shape) {
                    return false;
                }
                let lb = (vt.shape.lane_bits() / 8) as u8;
                let mut idx = [0u8; 16];
                for i in 0..16u8 {
                    let (lane, byte) = (i / (2 * lb), i % (2 * lb));
                    idx[i as usize] = if byte < lb { lane * lb + byte } else { 16 + lane * lb + byte - lb };
                }
                let x = op(fx, 0);
                let a = load_v(fx, x, vt);
                let v = if vt.signed {
                    let d = fx.bcx.shuffle(a, a, idx);
                    let k = fx.bcx.iconst(rt.shape.lane_ty(), vt.shape.lane_bits() as i64);
                    let k = fx.bcx.splat(rt.shape, k);
                    fx.bcx.vbinary(BinaryOp::Sshr, rt.shape, d, k)
                } else {
                    let z = fx.bcx.vconst(0);
                    fx.bcx.shuffle(a, z, idx)
                };
                store_v(fx, ret, v, rt);
                return true;
            }
            if rt.count != vt.count || rt.shape.lane_bits() != vt.shape.lane_bits() {
                return false;
            }
            let conv = match (vt.shape.is_float(), rt.shape.is_float()) {
                (false, false) | (true, true) => None,
                (false, true) => Some(if vt.signed { UnaryOp::SToF } else { UnaryOp::UToF }),
                (true, false) => {
                    if !matches!(rt.shape, VecShape::I32x4 | VecShape::I64x2) {
                        return false;
                    }
                    // `simd_cast` is UB out of range; the saturating `as` semantics are a refinement.
                    Some(if rt.signed { UnaryOp::FToSSat } else { UnaryOp::FToUSat })
                }
            };
            if let Some(u) = conv
                && is_wasm32(fx)
                && !wasm_supports_vunary(u, rt.shape)
            {
                return false;
            }
            let x = op(fx, 0);
            let a = load_v(fx, x, vt);
            let v = match conv {
                Some(u) => fx.bcx.vunary(u, rt.shape, a),
                None => a,
            };
            store_v(fx, ret, v, rt);
        }
        "simd_extract" => {
            let Some(vt) = vec_ty(fx, simd_arg_ty(fx, args, 0)) else { return false };
            let Some(lane) = simd_const_lane(fx, args, 1, vt.count) else { return false };
            let x = op(fx, 0);
            let a = load_v(fx, x, vt);
            let v = fx.bcx.extract_lane(vt.shape, a, lane);
            ret.write_cvalue(fx, CValue::by_val(v, ret.layout()));
        }
        "simd_insert" => {
            let Some(vt) = vec_ty(fx, simd_arg_ty(fx, args, 0)) else { return false };
            let Some(lane) = simd_const_lane(fx, args, 1, vt.count) else { return false };
            let (x, e) = (op(fx, 0), op(fx, 2));
            let a = load_v(fx, x, vt);
            let e = e.load_scalar(fx);
            let v = fx.bcx.insert_lane(vt.shape, a, lane, e);
            store_v(fx, ret, v, vt);
        }
        "simd_splat" => {
            let Some(rt) = vec_ty(fx, ret_ty) else { return false };
            let e = op(fx, 0).load_scalar(fx);
            let v = fx.bcx.splat(rt.shape, e);
            store_v(fx, ret, v, rt);
        }
        "simd_select" => {
            let (Some(mt), Some(vt)) = (vec_ty(fx, simd_arg_ty(fx, args, 0)), vec_ty(fx, simd_arg_ty(fx, args, 1))) else {
                return false;
            };
            if mt.count != vt.count || mt.shape.lane_bits() != vt.shape.lane_bits() {
                return false;
            }
            let (m, x, y) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let (m, a, b) = (load_v(fx, m, mt), load_v(fx, x, vt), load_v(fx, y, vt));
            let v = fx.bcx.vselect(m, a, b);
            store_v(fx, ret, v, vt);
        }
        "simd_shuffle" | "simd_shuffle_const_generic" => {
            let (Some(vt), Some(rt)) = (shuffle_vec_ty(fx, simd_arg_ty(fx, args, 0)), shuffle_vec_ty(fx, ret_ty)) else {
                return false;
            };
            if rt.shape != vt.shape {
                return false;
            }
            let Some(indices) = extract_shuffle_indices(fx, n, generic_args, args, rt.count) else { return false };
            let lb = (vt.shape.lane_bits() / 8) as u64;
            let mut idx = [0u8; 16];
            for i in 0..rt.count {
                let k = u64::from(indices[i as usize]);
                let base = if k < vt.count { k * lb } else { 16 + (k - vt.count) * lb };
                for b in 0..lb {
                    idx[(i * lb + b) as usize] = (base + b) as u8;
                }
            }
            if rt.bytes == 8 {
                let (lo, hi) = idx.split_at_mut(8);
                hi.copy_from_slice(lo);
            }
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
            let v = fx.bcx.shuffle(a, b, idx);
            store_v(fx, ret, v, rt);
        }
        "simd_reduce_add_unordered" | "simd_reduce_add_ordered" | "simd_reduce_min" | "simd_reduce_max"
        | "simd_reduce_any" | "simd_reduce_all" => {
            let Some(vt) = vec_ty(fx, simd_arg_ty(fx, args, 0)) else { return false };
            let float = vt.shape.is_float();
            let (rop, shape) = match n {
                "simd_reduce_add_unordered" if vt.bytes == 16 => (if float { BinaryOp::Fadd } else { BinaryOp::Iadd }, vt.shape),
                "simd_reduce_add_ordered" if vt.bytes == 16 && !float => (BinaryOp::Iadd, vt.shape),
                "simd_reduce_min" => (if float { BinaryOp::Fmin } else if vt.signed { BinaryOp::Smin } else { BinaryOp::Umin }, vt.shape),
                "simd_reduce_max" => (if float { BinaryOp::Fmax } else if vt.signed { BinaryOp::Smax } else { BinaryOp::Umax }, vt.shape),
                "simd_reduce_any" if !float => (BinaryOp::Umax, vt.shape),
                "simd_reduce_all" if !float => (BinaryOp::Umin, vt.shape),
                _ => return false,
            };
            if is_wasm32(fx) && !wasm_supports_vreduce(rop, shape) {
                return false;
            }
            let x = op(fx, 0);
            let a = load_v(fx, x, vt);
            let mut r = fx.bcx.vreduce(rop, shape, a);
            if n == "simd_reduce_add_ordered" {
                let init = op(fx, 1).load_scalar(fx);
                r = fx.bcx.binary(BinaryOp::Iadd, init, r);
            }
            if n == "simd_reduce_any" || n == "simd_reduce_all" {
                let z = fx.bcx.iconst(shape.lane_ty(), 0);
                r = fx.bcx.icmp(IntCC::Ne, r, z);
            }
            ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        }
        _ => return false,
    }
    true
}

/// Validates SIMD intrinsic monomorphization types before lowering, emitting `E0511` on invalid types/indices.
fn validate_simd_intrinsic<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    name: Symbol,
    generic_args: crate::intrinsics::GenericArgs<'tcx>,
    args: &[Spanned<Operand<'tcx>>],
    ret_ty: Ty<'tcx>,
    span: Span,
) -> bool {
    #[cfg(all(forge_rustc_1_100, not(forge_rustc_1_102)))]
    use rustc_middle::ty::consts::ConstExt;
    use crate::intrinsics::emit_invalid_monomorphization as err;
    macro_rules! fail {
        ($($t:tt)*) => {{ err(fx, span, name, format_args!($($t)*)); return false; }};
    }
    let n = name.as_str();
    let arg_ty = |fx: &FunctionCx<'_, '_, 'tcx>, i: usize| fx.monomorphize(args[i].node.ty(fx.mir, fx.tcx));
    let is_int = |t: Ty<'tcx>| matches!(t.kind(), ty::Int(_) | ty::Uint(_));
    let is_float = |t: Ty<'tcx>| matches!(t.kind(), ty::Float(_));
    let require_simd = |fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>, role: &str| -> Option<(u64, Ty<'tcx>)> {
        if !ty.is_simd() {
            err(fx, span, name, format_args!("expected SIMD {role} type, found non-SIMD `{ty}`"));
            return None;
        }
        let (len, elem) = ty.simd_size_and_type(fx.tcx);
        if !matches!(fx.layout_of(elem).backend_repr, BackendRepr::Scalar(_)) {
            err(fx, span, name, format_args!("unsupported operation on `{ty}` with element `{elem}`"));
            return None;
        }
        Some((len, elem))
    };
    let valid_bitmask = |fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>, len: u64, allow_signed: bool| {
        let bits = len.max(8).next_power_of_two();
        let bytes = len.div_ceil(8);
        let ok = match ty.kind() {
            ty::Int(i) if allow_signed => i.bit_width() == Some(bits),
            ty::Uint(i) => i.bit_width() == Some(bits),
            ty::Array(e, a) => matches!(e.kind(), ty::Uint(ty::UintTy::U8)) && a.try_to_target_usize(fx.tcx) == Some(bytes),
            _ => false,
        };
        (ok, bits, bytes)
    };

    if n == "simd_select_bitmask" {
        let Some((len, _)) = require_simd(fx, arg_ty(fx, 1), "argument") else { return false };
        let mask_ty = arg_ty(fx, 0);
        let (ok, bits, bytes) = valid_bitmask(fx, mask_ty, len, true);
        if !ok {
            fail!("invalid bitmask `{mask_ty}`, expected `u{bits}` or `[u8; {bytes}]`");
        }
        return require_simd(fx, ret_ty, "return").is_some();
    }
    if n == "simd_splat" {
        let Some((_, out_elem)) = require_simd(fx, ret_ty, "return") else { return false };
        let in_ty = arg_ty(fx, 0);
        if in_ty != out_elem {
            fail!("expected element type `{out_elem}` of vector type `{ret_ty}`, found `{in_ty}`");
        }
        return true;
    }
    if args.is_empty() {
        return true;
    }
    let in_ty = arg_ty(fx, 0);
    let Some((in_len, in_elem)) = require_simd(fx, in_ty, "input") else { return false };
    let check_len = |fx: &FunctionCx<'_, '_, 'tcx>, desc: &str, ty: Ty<'tcx>, len: u64| {
        if len != in_len {
            err(fx, span, name, format_args!("expected {desc} with length {in_len} (same as input type `{in_ty}`), found `{ty}` with length {len}"));
            return false;
        }
        true
    };
    let check_mask = |fx: &FunctionCx<'_, '_, 'tcx>, elem: Ty<'tcx>| {
        if !is_int(elem) {
            err(fx, span, name, format_args!("expected mask element type to be an integer, found `{elem}`"));
            return false;
        }
        true
    };

    match n {
        "simd_eq" | "simd_ne" | "simd_lt" | "simd_le" | "simd_gt" | "simd_ge" => {
            let Some((out_len, out_ty)) = require_simd(fx, ret_ty, "return") else { return false };
            if !check_len(fx, "return type", ret_ty, out_len) { return false; }
            if !is_int(out_ty) {
                fail!("expected return type with integer elements, found `{ret_ty}` with non-integer `{out_ty}`");
            }
        }
        "simd_shuffle" | "simd_shuffle_const_generic" => {
            let is_const_generic = n == "simd_shuffle_const_generic";
            let indices: Vec<u128> = if is_const_generic {
                let Some(idx) = shuffle_const_generic_indices(generic_args) else {
                    fx.tcx.dcx().span_err(span, "could not evaluate shuffle_indices at compile time");
                    return false;
                };
                idx.into_iter().map(u128::from).collect()
            } else {
                let idx_ty = arg_ty(fx, 2);
                if !(idx_ty.is_simd() && matches!(idx_ty.simd_size_and_type(fx.tcx).1.kind(), ty::Uint(ty::UintTy::U32))) {
                    fail!("simd_shuffle index must be a SIMD vector of `u32`, got `{idx_ty}`");
                }
                let idx_len = idx_ty.simd_size_and_type(fx.tcx).0;
                let Some((out_len, out_ty)) = require_simd(fx, ret_ty, "return") else { return false };
                if out_len != idx_len {
                    fail!("expected return type of length {idx_len}, found `{ret_ty}` with length {out_len}");
                }
                if in_elem != out_ty {
                    fail!("expected return element type `{in_elem}` (element of input `{in_ty}`), found `{ret_ty}` with element type `{out_ty}`");
                }
                let Some(bytes) = const_operand_bytes(fx, &args[2].node, idx_len * 4) else {
                    fx.tcx.dcx().span_err(span, "could not evaluate shuffle_indices at compile time");
                    return false;
                };
                let Some(v) = (0..idx_len as usize)
                    .map(|i| read_target_uint(fx.tcx.data_layout.endian, &bytes[i * 4..i * 4 + 4]).ok())
                    .collect::<Option<Vec<_>>>()
                else {
                    return false;
                };
                v
            };
            if is_const_generic {
                let idx_len = indices.len() as u64;
                let Some((out_len, out_ty)) = require_simd(fx, ret_ty, "return") else { return false };
                if out_len != idx_len {
                    fail!("expected return type of length {idx_len}, found `{ret_ty}` with length {out_len}");
                }
                if in_elem != out_ty {
                    fail!("expected return element type `{in_elem}` (element of input `{in_ty}`), found `{ret_ty}` with element type `{out_ty}`");
                }
            }
            let total_len = u128::from(in_len) * 2;
            let mut ok = true;
            for (i, idx) in indices.into_iter().enumerate() {
                if idx >= total_len {
                    err(fx, span, name, format_args!("SIMD index #{i} is out of bounds (limit {total_len})"));
                    if !is_const_generic { return false; }
                    ok = false;
                }
            }
            return ok;
        }
        "simd_insert" | "simd_insert_dyn" | "simd_extract" | "simd_extract_dyn" => {
            let is_insert = n.starts_with("simd_insert");
            let other = if is_insert { arg_ty(fx, 2) } else { ret_ty };
            if in_elem != other {
                let kind = if is_insert { "inserted" } else { "return" };
                fail!("expected {kind} type `{in_elem}` (element of input `{in_ty}`), found `{other}`");
            }
            if !n.ends_with("_dyn")
                && let Some(idx) = const_operand_u128(fx, &args[1].node)
                && idx >= u128::from(in_len)
            {
                fail!("SIMD index #1 is out of bounds (limit {in_len})");
            }
        }
        "simd_select" => {
            let Some((v_len, _)) = require_simd(fx, arg_ty(fx, 1), "argument") else { return false };
            if in_len != v_len {
                fail!("mismatched lengths: mask length `{in_len}` != other vector length `{v_len}`");
            }
            if !check_mask(fx, in_elem) || require_simd(fx, ret_ty, "return").is_none() { return false; }
        }
        "simd_bitmask" => {
            if !check_mask(fx, in_elem) { return false; }
            let (ok, bits, bytes) = valid_bitmask(fx, ret_ty, in_len, false);
            if !ok {
                fail!("cannot return `{ret_ty}`, expected `u{bits}` or `[u8; {bytes}]`");
            }
        }
        "simd_cast" | "simd_as" => {
            let Some((out_len, _)) = require_simd(fx, ret_ty, "return") else { return false };
            if !check_len(fx, "return type", ret_ty, out_len) { return false; }
        }
        "simd_masked_load" | "simd_masked_store" => {
            let is_store = n == "simd_masked_store";
            let (ptr_ty, values_ty) = (arg_ty(fx, 1), arg_ty(fx, 2));
            let Some((values_len, values_elem)) = require_simd(fx, values_ty, "third") else { return false };
            if !is_store && require_simd(fx, ret_ty, "return").is_none() { return false; }
            if !check_len(fx, "third argument", values_ty, values_len) || !check_mask(fx, in_elem) { return false; }
            let ptr_ok = matches!(ptr_ty.kind(), ty::RawPtr(p, m) if *p == values_elem && (!is_store || *m == mir::Mutability::Mut));
            if !ptr_ok {
                let exp = if is_store { "*mut" } else { "*_" };
                fail!("expected element type `{values_elem}` of second argument `{ptr_ty}` to be a pointer to the element type `{values_elem}` of the first argument `{values_ty}`, found `{values_elem}` != `{exp} {values_elem}`");
            }
        }
        "simd_gather" | "simd_scatter" => {
            let is_scatter = n == "simd_scatter";
            let (ptrs_ty, mask_ty) = (arg_ty(fx, 1), arg_ty(fx, 2));
            let Some((ptrs_len, ptr_elem)) = require_simd(fx, ptrs_ty, "second") else { return false };
            if !check_len(fx, "second argument", ptrs_ty, ptrs_len) { return false; }
            let ptr_ok = matches!(ptr_elem.kind(), ty::RawPtr(p, m) if *p == in_elem && (!is_scatter || *m == mir::Mutability::Mut));
            if !ptr_ok {
                let exp = if is_scatter { "*mut" } else { "*_" };
                fail!("expected element type `{ptr_elem}` of second argument `{ptrs_ty}` to be a pointer to the element type `{in_elem}` of the first argument `{in_ty}`, found `{ptr_elem}` != `{exp} {in_elem}`");
            }
            let Some((mask_len, mask_elem)) = require_simd(fx, mask_ty, "third") else { return false };
            if !check_len(fx, "third argument", mask_ty, mask_len) || !check_mask(fx, mask_elem) { return false; }
            if !is_scatter && require_simd(fx, ret_ty, "return").is_none() { return false; }
        }
        "simd_saturating_add" | "simd_saturating_sub" => {
            if !is_int(in_elem) {
                fail!("expected element type `{in_elem}` of vector type `{in_ty}` to be a signed or unsigned integer type");
            }
            if require_simd(fx, ret_ty, "return").is_none() { return false; }
        }
        "simd_shl" | "simd_shr" | "simd_funnel_shl" | "simd_funnel_shr" | "simd_and" | "simd_or" | "simd_xor"
        | "simd_bswap" | "simd_bitreverse" | "simd_ctlz" | "simd_cttz" | "simd_ctpop" => {
            if !is_int(in_elem) {
                fail!("unsupported operation on `{in_ty}` with element `{in_elem}`");
            }
            if require_simd(fx, ret_ty, "return").is_none() { return false; }
        }
        "simd_reduce_all" | "simd_reduce_any" => {
            if !ret_ty.is_bool() { fail!("expected return type `bool`, found `{ret_ty}`"); }
            if !is_int(in_elem) { fail!("unsupported {n} from `{in_ty}` with element `{in_elem}` to `{ret_ty}`"); }
        }
        _ if n.starts_with("simd_reduce_") => {
            if ret_ty != in_elem {
                fail!("expected return type `{in_elem}` (element of input `{in_ty}`), found `{ret_ty}`");
            }
            let allow_float = matches!(
                n,
                "simd_reduce_add_ordered" | "simd_reduce_mul_ordered" | "simd_reduce_add_unordered" | "simd_reduce_mul_unordered"
            );
            let check_int_only = matches!(n, "simd_reduce_and" | "simd_reduce_or" | "simd_reduce_xor" | "simd_reduce_min" | "simd_reduce_max");
            if (allow_float && !(is_int(in_elem) || is_float(in_elem))) || (check_int_only && !is_int(in_elem)) {
                fail!("unsupported {n} from `{in_ty}` with element `{in_elem}` to `{ret_ty}`");
            }
        }
        _ => {
            if !ret_ty.is_unit() && require_simd(fx, ret_ty, "return").is_none() { return false; }
        }
    }
    true
}

/// Converts the lanes of `x` from half to `f32` (`extend`) or from `f32` to
/// half with the rounding mode `imm`, in a function with F16C: one
/// instruction for 4 or 8 lanes, held in registers throughout, and one for
/// each 8, 4, 2 or 1 lanes of any other count. Lanes of `ret` above those of
/// `x` (`_mm_cvtps_ph` returns an `i16x8`) are zeroed by the instruction.
fn codegen_f16c_convert<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, extend: bool, imm: u8, x: CValue<'tcx>, ret: CPlace<'tcx>) {
    let count = x.layout().ty.simd_size_and_type(fx.tcx).0;
    let widest = if v256_allowed() { 8 } else { 4 };
    let out_bytes = ret.layout().size.bytes();
    if count == 4 || count == 8 && widest == 8 {
        let a = match (extend, count) {
            // The instruction reads the low half only, which is all that
            // the lowering of this splat materializes.
            (true, 4) => {
                let low = x.load_scalar(fx);
                let low = fx.bitcast_to(low, Type::F64);
                fx.bcx.splat(VecShape::F64x2, low)
            }
            (false, 8) => load_v256(fx, x),
            _ => x.load_scalar(fx),
        };
        let mut r = f16c_op(fx, extend, count, imm, a);
        if out_bytes == 8 {
            r = fx.bcx.extract_lane(VecShape::F64x2, r, 0);
        }
        ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        return;
    }
    let (from, d) = (mem(fx, x), dest(fx, ret));
    let (in_lane, out_lane) = if extend { (2, 4) } else { (4, 2) };
    let mut i = 0;
    while i < count {
        let n = [8, 4, 2, 1].into_iter().find(|&n| n <= widest && n <= count - i).unwrap();
        let p = from.offset_i64(fx, (i * in_lane) as i64);
        let a = f16c_chunk_load(fx, p, n * in_lane);
        // Fewer than 4 lanes: the copies of them above are converted too.
        let r = f16c_op(fx, extend, n.max(4), imm, a);
        let p = d.ptr.offset_i64(fx, (i * out_lane) as i64);
        f16c_chunk_store(fx, p, n * out_lane, r);
        i += n;
    }
    finish_dest(fx, d);
}

/// `vcvtph2ps` or `vcvtps2ph` on `lanes` (4 or 8) lanes held in registers.
fn f16c_op(fx: &mut FunctionCx<'_, '_, '_>, extend: bool, lanes: u64, imm: u8, a: Value) -> Value {
    let bits = lanes * 32;
    let wide = if lanes == 8 { Type::V256 } else { Type::V128 };
    let (name, from, to) = if extend {
        (format!("__forge_x86_vcvtph2ps_{bits}"), Type::V128, wide)
    } else {
        (format!("__forge_x86_vcvtps2ph_{bits}_{imm}"), wide, Type::V128)
    };
    fx.lib_call(&name, &[from], &[to], &[a])[0]
}

/// `bytes` bytes of memory in the low part of a vector register; what is
/// above them repeats them.
fn f16c_chunk_load(fx: &mut FunctionCx<'_, '_, '_>, p: Pointer, bytes: u64) -> Value {
    let flags = MemFlags::default();
    let shape = match bytes {
        32 => return p.load(fx, Type::V256, flags),
        16 => return p.load(fx, Type::V128, flags),
        8 => VecShape::F64x2,
        4 => VecShape::F32x4,
        _ => VecShape::I16x8,
    };
    let v = p.load(fx, shape.lane_ty(), flags);
    fx.bcx.splat(shape, v)
}

/// Stores the low `bytes` bytes of a vector register.
fn f16c_chunk_store(fx: &mut FunctionCx<'_, '_, '_>, p: Pointer, bytes: u64, v: Value) {
    let shape = match bytes {
        16 | 32 => return p.store(fx, v, MemFlags::default()),
        8 => VecShape::F64x2,
        4 => VecShape::F32x4,
        _ => VecShape::I16x8,
    };
    let low = fx.bcx.extract_lane(shape, v, 0);
    p.store(fx, low, MemFlags::default());
}

/// `vcvtps2ph` with a rounding mode that is not a constant here (MIR can
/// keep a const-generic argument in a local): bit 2 selects the mode of
/// `MXCSR`, bits 0 and 1 the mode otherwise, and the rest change no result,
/// so the one that applies is picked from the five results.
fn codegen_f16c_truncate_dynamic<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, round: Value, x: CValue<'tcx>, ret: CPlace<'tcx>) {
    let from = mem(fx, x);
    let x = CValue::by_ref(from, x.layout());
    let round = fx.bcx.int_cast(round, Type::I32, false);
    let mode = fx.bcx.band_imm(round, 7);
    // `select` takes no vectors: choose the address of the result.
    let convert = |fx: &mut FunctionCx<'_, '_, 'tcx>, imm: u8| {
        let t = CPlace::new_stack_slot(fx, ret.layout());
        codegen_f16c_convert(fx, false, imm, x, t);
        t.to_ptr().get_addr(fx)
    };
    let mut r = convert(fx, 4);
    for imm in 0..4 {
        let v = convert(fx, imm);
        let want = fx.bcx.iconst(Type::I32, i64::from(imm));
        let hit = fx.bcx.icmp(IntCC::Eq, mode, want);
        r = fx.bcx.select(hit, v, r);
    }
    ret.write_cvalue(fx, CValue::by_ref(Pointer::new(r), ret.layout()));
}

pub(crate) fn codegen_simd_intrinsic_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    name: Symbol,
    generic_args: crate::intrinsics::GenericArgs<'tcx>,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
    span: Span,
) {
    if !validate_simd_intrinsic(fx, name, generic_args, args, ret.layout().ty, span) {
        return;
    }
    let n = name.as_str();
    if fx.tcx.sess.target.arch == rustc_target::spec::Arch::X86_64 {
        // Half lanes use i16 storage only for bit-preserving shuffles and
        // explicit float conversions. Never feed their bits to integer math.
        let half_lanes = |t: Ty<'tcx>| t.is_simd() && matches!(t.simd_size_and_type(fx.tcx).1.kind(), ty::Float(ty::FloatTy::F16));
        let from = fx.monomorphize(args[0].node.ty(fx.mir, fx.tcx));
        let half_in = half_lanes(from);
        let half_out = half_lanes(ret.layout().ty);
        if half_in || half_out {
            if n == "simd_cast" || n == "simd_as" {
                let other = if half_in { ret.layout().ty } else { from };
                let (_, lane) = other.simd_size_and_type(fx.tcx);
                // Narrowing has no baseline helper: it needs the instruction.
                let f16c = has_x86_feature(fx, "f16c");
                if half_in == half_out
                    || !matches!(lane.kind(), ty::Float(ty::FloatTy::F32))
                    || (half_out && !f16c)
                {
                    fx.tcx.dcx().span_fatal(span, "half SIMD casts currently support x86-64 f16 to f32, and f32 to f16 with F16C");
                }
                let x = codegen_operand(fx, &args[0].node);
                if f16c {
                    // Immediate 0: round to nearest, ties to even.
                    codegen_f16c_convert(fx, half_in, 0, x, ret);
                    return;
                }
                let input = CPlace::new_stack_slot(fx, x.layout());
                input.write_cvalue(fx, x);
                let src = input.to_ptr().get_addr(fx);
                let d = dest(fx, ret);
                let dst = d.ptr.get_addr(fx);
                crate::asm::x86_f16_convert(fx, half_in, from.simd_size_and_type(fx.tcx).0, 0, src, dst);
                finish_dest(fx, d);
                return;
            }
            if n != "simd_shuffle" {
                fx.tcx.dcx().span_fatal(span, format!("{n} on half SIMD lanes is not supported"));
            }
        }
    }
    if try_vector_intrinsic(fx, n, generic_args, args, ret) {
        return;
    }
    let op = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| codegen_operand(fx, &args[i].node);
    match n {
        "simd_eq" | "simd_ne" | "simd_lt" | "simd_le" | "simd_gt" | "simd_ge" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let rl = lanes(fx, ret.layout().ty);
            let signed = is_signed(l.layout.ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let b = read_lane(fx, py, &l, i);
                let c = if l.ty.is_float() {
                    fx.bcx.fcmp(simd_float_cc(n), a, b)
                } else {
                    fx.bcx.icmp(simd_int_cc(n, signed), a, b)
                };
                let m = bool_to_mask(fx, c, rl.ty);
                write_lane(fx, d.ptr, &rl, i, m);
            }
            finish_dest(fx, d);
        }
        "simd_add" | "simd_sub" | "simd_mul" | "simd_div" | "simd_rem" | "simd_shl" | "simd_shr" | "simd_and"
        | "simd_or" | "simd_xor" | "simd_fmin" | "simd_fmax" | "simd_minimum_number_nsz" | "simd_maximum_number_nsz"
        | "simd_saturating_add" | "simd_saturating_sub" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            if matches!(l.layout.ty.kind(), ty::Float(ty::FloatTy::F128)) {
                fx.tcx.dcx().span_fatal(span, format!("{n} on f128 lanes is not supported"));
            }
            let signed = is_signed(l.layout.ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let b = read_lane(fx, py, &l, i);
                let v = if n == "simd_saturating_add" || n == "simd_saturating_sub" {
                    let la = CValue::by_val(a, l.layout);
                    let lb = CValue::by_val(b, l.layout);
                    let bop = if n == "simd_saturating_add" { mir::BinOp::Add } else { mir::BinOp::Sub };
                    crate::num::codegen_saturating_int_binop(fx, bop, la, lb).load_scalar(fx)
                } else if n == "simd_rem" && l.ty.is_float() {
                    if l.ty == Type::F16 {
                        let a = fx.bcx.unary(UnaryOp::FPromote, Type::F32, a);
                        let b = fx.bcx.unary(UnaryOp::FPromote, Type::F32, b);
                        let r = fx.lib_call("fmodf", &[Type::F32, Type::F32], &[Type::F32], &[a, b])[0];
                        fx.bcx.unary(UnaryOp::FDemote, Type::F16, r)
                    } else {
                        let name = if l.ty == Type::F32 { "fmodf" } else { "fmod" };
                        fx.lib_call(name, &[l.ty, l.ty], &[l.ty], &[a, b])[0]
                    }
                } else {
                    let bop = match (n, l.ty.is_float(), signed) {
                        ("simd_div", false, true) => BinaryOp::Sdiv,
                        ("simd_div", false, false) => BinaryOp::Udiv,
                        ("simd_rem", false, true) => BinaryOp::Srem,
                        ("simd_rem", false, false) => BinaryOp::Urem,
                        _ => simd_binary_op(n, l.ty.is_float(), signed, true).unwrap_or_else(|| {
                            let kind = if l.ty.is_float() { "float" } else { "integer" };
                            fx.tcx.dcx().span_fatal(span, format!("{n} on {kind} lanes is not supported"))
                        }),
                    };
                    fx.bcx.binary(bop, a, b)
                };
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_neg" | "simd_fabs" | "simd_fsqrt" | "simd_ceil" | "simd_floor" | "simd_round" | "simd_trunc"
        | "simd_round_ties_even" | "simd_bswap" | "simd_bitreverse" | "simd_ctlz" | "simd_cttz" | "simd_ctpop" => {
            let x = op(fx, 0);
            let l = lanes(fx, x.layout().ty);
            let px = mem(fx, x);
            let d = dest(fx, ret);
            let uop = match n {
                "simd_neg" => if l.ty.is_float() { UnaryOp::Fneg } else { UnaryOp::Ineg },
                "simd_fabs" => UnaryOp::Fabs,
                "simd_fsqrt" => UnaryOp::Sqrt,
                "simd_ceil" => UnaryOp::Ceil,
                "simd_floor" => UnaryOp::Floor,
                "simd_round" => UnaryOp::Round,
                "simd_trunc" => UnaryOp::FTrunc,
                "simd_round_ties_even" => UnaryOp::Nearest,
                "simd_bswap" => UnaryOp::Bswap,
                "simd_bitreverse" => UnaryOp::Bitrev,
                "simd_ctlz" => UnaryOp::Clz,
                "simd_cttz" => UnaryOp::Ctz,
                _ => UnaryOp::Popcnt,
            };
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let v = if uop == UnaryOp::Bswap && l.ty == Type::I8 { a } else { fx.bcx.unary(uop, l.ty, a) };
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_funnel_shl" | "simd_funnel_shr" => {
            let (x, y, z) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let l = lanes(fx, x.layout().ty);
            let bits = l.ty.bits() as i64;
            let mask = fx.bcx.iconst(l.ty, bits - 1);
            let width = fx.bcx.iconst(l.ty, bits);
            let zero = fx.bcx.iconst(l.ty, 0);
            let (px, py, pz) = (mem(fx, x), mem(fx, y), mem(fx, z));
            let d = dest(fx, ret);
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let b = read_lane(fx, py, &l, i);
                let s = read_lane(fx, pz, &l, i);
                let k = fx.bcx.binary(BinaryOp::Band, s, mask);
                let diff = fx.bcx.binary(BinaryOp::Isub, width, k);
                let inv = fx.bcx.binary(BinaryOp::Band, diff, mask);
                let is_zero = fx.bcx.icmp(IntCC::Eq, k, zero);
                let v = if n == "simd_funnel_shl" {
                    let hi = fx.bcx.binary(BinaryOp::Ishl, a, k);
                    let lo = fx.bcx.binary(BinaryOp::Ushr, b, inv);
                    let combined = fx.bcx.binary(BinaryOp::Bor, hi, lo);
                    fx.bcx.select(is_zero, a, combined)
                } else {
                    let hi = fx.bcx.binary(BinaryOp::Ishl, a, inv);
                    let lo = fx.bcx.binary(BinaryOp::Ushr, b, k);
                    let combined = fx.bcx.binary(BinaryOp::Bor, hi, lo);
                    fx.bcx.select(is_zero, b, combined)
                };
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_fma" | "simd_relaxed_fma" => {
            let (x, y, z) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let l = lanes(fx, x.layout().ty);
            let (px, py, pz) = (mem(fx, x), mem(fx, y), mem(fx, z));
            let d = dest(fx, ret);
            let name = if l.ty == Type::F32 { "fmaf" } else { "fma" };
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let b = read_lane(fx, py, &l, i);
                let c = read_lane(fx, pz, &l, i);
                let v = fx.lib_call(name, &[l.ty; 3], &[l.ty], &[a, b, c])[0];
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_fsin" | "simd_fcos" | "simd_fexp" | "simd_fexp2" | "simd_flog" | "simd_flog2" | "simd_flog10" => {
            let x = op(fx, 0);
            let l = lanes(fx, x.layout().ty);
            let base = &n["simd_f".len()..];
            let name = match l.ty {
                Type::F32 => format!("{base}f"),
                Type::F64 => base.to_string(),
                _ => fx.tcx.dcx().span_fatal(span, format!("{n} on {:?} lanes is not supported", l.ty)),
            };
            let px = mem(fx, x);
            let d = dest(fx, ret);
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let v = fx.lib_call(&name, &[l.ty], &[l.ty], &[a])[0];
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_cast" | "simd_as" => {
            let x = op(fx, 0);
            let l = lanes(fx, x.layout().ty);
            let rl = lanes(fx, ret.layout().ty);
            let (fs, ts) = (is_signed(l.layout.ty), is_signed(rl.layout.ty));
            let px = mem(fx, x);
            let d = dest(fx, ret);
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let v = crate::num::int_or_float_cast(fx, a, fs, rl.ty, ts);
                write_lane(fx, d.ptr, &rl, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_extract" | "simd_extract_dyn" => {
            let (v, idx) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, v.layout().ty);
            let pv = mem(fx, v);
            let idx = idx.load_scalar(fx);
            let lane = if let Some(c) = const_int_operand(fx.bcx.func, idx) {
                read_lane(fx, pv, &l, c as u64 & 0xffff_ffff)
            } else {
                let i = fx.bcx.int_cast(idx, fx.ptr_ty(), false);
                let off = fx.bcx.imul_imm(i, l.layout.size.bytes() as i64);
                pv.offset_value(fx, off).load(fx, l.ty, MemFlags::default())
            };
            ret.write_cvalue(fx, CValue::by_val(lane, l.layout));
        }
        "simd_insert" | "simd_insert_dyn" => {
            let (v, idx, val) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let l = lanes(fx, v.layout().ty);
            let d = dest(fx, ret);
            d_copy(fx, &d, v);
            let idx = idx.load_scalar(fx);
            let x = val.load_scalar(fx);
            if let Some(c) = const_int_operand(fx.bcx.func, idx) {
                write_lane(fx, d.ptr, &l, c as u64 & 0xffff_ffff, x);
            } else {
                let i = fx.bcx.int_cast(idx, fx.ptr_ty(), false);
                let off = fx.bcx.imul_imm(i, l.layout.size.bytes() as i64);
                d.ptr.offset_value(fx, off).store(fx, x, MemFlags::default());
            }
            finish_dest(fx, d);
        }
        "simd_splat" => {
            let x = op(fx, 0);
            let rl = lanes(fx, ret.layout().ty);
            let v = x.load_scalar(fx);
            let d = dest(fx, ret);
            for i in 0..rl.count {
                write_lane(fx, d.ptr, &rl, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_select" => {
            let (m, a, b) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let ml = lanes(fx, m.layout().ty);
            let l = lanes(fx, a.layout().ty);
            let (pm, pa, pb) = (mem(fx, m), mem(fx, a), mem(fx, b));
            let d = dest(fx, ret);
            for i in 0..l.count {
                let mv = read_lane(fx, pm, &ml, i);
                let mv = fx.bitcast_to(mv, ml.ty.as_int());
                let z = fx.bcx.iconst(ml.ty.as_int(), 0);
                let c = fx.bcx.icmp(IntCC::Ne, mv, z);
                let av = read_lane(fx, pa, &l, i);
                let bv = read_lane(fx, pb, &l, i);
                let v = fx.bcx.select(c, av, bv);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_select_bitmask" => {
            let (m, a, b) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let l = lanes(fx, a.layout().ty);
            let (pa, pb) = (mem(fx, a), mem(fx, b));
            let d = dest(fx, ret);
            if matches!(m.layout().backend_repr, BackendRepr::Scalar(_)) {
                let mv = m.load_scalar(fx);
                let mt = fx.bcx.ty(mv);
                let one = fx.bcx.iconst(mt, 1);
                for i in 0..l.count {
                    let sh = fx.bcx.iconst(mt, i as i64);
                    let bit = fx.bcx.ushr(mv, sh);
                    let bit = fx.bcx.band(bit, one);
                    let av = read_lane(fx, pa, &l, i);
                    let bv = read_lane(fx, pb, &l, i);
                    let v = fx.bcx.select(bit, av, bv);
                    write_lane(fx, d.ptr, &l, i, v);
                }
            } else {
                let pm = mem(fx, m);
                let one = fx.bcx.iconst(Type::I8, 1);
                let mut byte = fx.bcx.iconst(Type::I8, 0);
                for i in 0..l.count {
                    if i % 8 == 0 {
                        byte = pm.offset_i64(fx, (i / 8) as i64).load(fx, Type::I8, MemFlags::default());
                    }
                    let sh = fx.bcx.iconst(Type::I8, (i % 8) as i64);
                    let bit = fx.bcx.ushr(byte, sh);
                    let bit = fx.bcx.band(bit, one);
                    let av = read_lane(fx, pa, &l, i);
                    let bv = read_lane(fx, pb, &l, i);
                    let v = fx.bcx.select(bit, av, bv);
                    write_lane(fx, d.ptr, &l, i, v);
                }
            }
            finish_dest(fx, d);
        }
        "simd_bitmask" => {
            let x = op(fx, 0);
            let l = lanes(fx, x.layout().ty);
            let px = mem(fx, x);
            let it = l.ty.as_int();
            let sh = fx.bcx.iconst(it, (l.ty.bits() - 1) as i64);
            if let BackendRepr::Scalar(s) = ret.layout().backend_repr {
                let rty = fx.scalar_ty(s);
                let mut acc = fx.bcx.iconst(rty, 0);
                for i in 0..l.count {
                    let a = read_lane(fx, px, &l, i);
                    let a = fx.bitcast_to(a, it);
                    let msb = fx.bcx.ushr(a, sh);
                    let msb = fx.bcx.int_cast(msb, rty, false);
                    let pos = fx.bcx.iconst(rty, i as i64);
                    let msb = fx.bcx.ishl(msb, pos);
                    acc = fx.bcx.bor(acc, msb);
                }
                ret.write_cvalue(fx, CValue::by_val(acc, ret.layout()));
            } else {
                let d = dest(fx, ret);
                let nbytes = ret.layout().size.bytes();
                for byte_idx in 0..nbytes {
                    let mut acc = fx.bcx.iconst(Type::I8, 0);
                    for bit in 0..8u64 {
                        let lane = byte_idx * 8 + bit;
                        if lane >= l.count {
                            break;
                        }
                        let a = read_lane(fx, px, &l, lane);
                        let a = fx.bitcast_to(a, it);
                        let msb = fx.bcx.ushr(a, sh);
                        let msb = fx.bcx.int_cast(msb, Type::I8, false);
                        let msb = if bit == 0 {
                            msb
                        } else {
                            let pos = fx.bcx.iconst(Type::I8, bit as i64);
                            fx.bcx.ishl(msb, pos)
                        };
                        acc = fx.bcx.bor(acc, msb);
                    }
                    d.ptr.offset_i64(fx, byte_idx as i64).store(fx, acc, MemFlags::default());
                }
                finish_dest(fx, d);
            }
        }
        _ if n.starts_with("simd_reduce_") => {
            let x = op(fx, 0);
            let l = lanes(fx, x.layout().ty);
            let signed = is_signed(l.layout.ty);
            let px = mem(fx, x);
            let kind = n.trim_start_matches("simd_reduce_");
            let mut acc = read_lane(fx, px, &l, 0);
            let (start, has_init) = match kind {
                "add_ordered" | "mul_ordered" => (0, true),
                _ => (1, false),
            };
            if has_init {
                acc = op(fx, 1).load_scalar(fx);
            }
            for i in start..l.count {
                let a = read_lane(fx, px, &l, i);
                acc = match kind {
                    "add_ordered" | "add_unordered" => {
                        fx.bcx.binary(if l.ty.is_float() { BinaryOp::Fadd } else { BinaryOp::Iadd }, acc, a)
                    }
                    "mul_ordered" | "mul_unordered" => {
                        fx.bcx.binary(if l.ty.is_float() { BinaryOp::Fmul } else { BinaryOp::Imul }, acc, a)
                    }
                    "and" | "all" => fx.bcx.band(acc, a),
                    "or" | "any" => fx.bcx.bor(acc, a),
                    "xor" => fx.bcx.bxor(acc, a),
                    "max" => fx.bcx.binary(
                        if l.ty.is_float() {
                            BinaryOp::Fmax
                        } else if signed {
                            BinaryOp::Smax
                        } else {
                            BinaryOp::Umax
                        },
                        acc,
                        a,
                    ),
                    "min" => fx.bcx.binary(
                        if l.ty.is_float() {
                            BinaryOp::Fmin
                        } else if signed {
                            BinaryOp::Smin
                        } else {
                            BinaryOp::Umin
                        },
                        acc,
                        a,
                    ),
                    _ => fx.tcx.dcx().span_fatal(span, format!("{n} is not supported")),
                };
            }
            if kind == "all" || kind == "any" {
                let z = fx.bcx.iconst(l.ty, 0);
                let c = fx.bcx.icmp(IntCC::Ne, acc, z);
                ret.write_cvalue(fx, CValue::by_val(c, ret.layout()));
            } else {
                ret.write_cvalue(fx, CValue::by_val(acc, l.layout));
            }
        }
        "simd_shuffle" | "simd_shuffle_const_generic" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let rl = lanes(fx, ret.layout().ty);
            let Some(indices) = extract_shuffle_indices(fx, n, generic_args, args, rl.count) else {
                fx.tcx.dcx().span_err(span, "could not evaluate shuffle_indices at compile time");
                return;
            };
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            for (i, idx) in indices.into_iter().enumerate() {
                let idx = u64::from(idx);
                let v = if idx < l.count { read_lane(fx, px, &l, idx) } else { read_lane(fx, py, &l, idx - l.count) };
                write_lane(fx, d.ptr, &rl, i as u64, v);
            }
            finish_dest(fx, d);
        }
        "simd_masked_load" | "simd_masked_store" => {
            let is_store = n == "simd_masked_store";
            let (mask, ptr, third) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let base_ptr = ptr.load_scalar(fx);
            let ml = lanes(fx, mask.layout().ty);
            let vec_layout = if is_store { third.layout() } else { ret.layout() };
            let l = lanes(fx, vec_layout.ty);
            if has_x86_feature(fx, "avx")
                && matches!(l.ty, Type::F32 | Type::F64)
                && ml.ty.bits() == l.ty.bits()
                && matches!(vec_layout.size.bytes(), 16 | 32)
            {
                let wide = vec_layout.size.bytes() == 32;
                let (sfx, bits, vty) = (if l.ty == Type::F64 { "pd" } else { "ps" }, if wide { 256 } else { 128 }, if wide { Type::V256 } else { Type::V128 });
                let load_vec = |fx: &mut FunctionCx<'_, '_, 'tcx>, v: CValue<'tcx>| if wide { load_v256(fx, v) } else { v.load_scalar(fx) };
                let m = load_vec(fx, mask);
                let kind = if is_store { "maskstore" } else { "maskload" };
                let name = format!("__forge_x86_{kind}_{sfx}_{bits}");
                if is_store {
                    let v = load_vec(fx, third);
                    fx.lib_call(&name, &[fx.ptr_ty(), vty, vty], &[], &[base_ptr, m, v]);
                } else {
                    let loaded = fx.lib_call(&name, &[fx.ptr_ty(), vty], &[vty], &[base_ptr, m])[0];
                    let result = if is_const_zero(fx, &args[2].node, vec_layout.size.bytes()) {
                        loaded
                    } else {
                        let def = load_vec(fx, third);
                        let blend = format!("__forge_x86_blendv{sfx}_{bits}");
                        fx.lib_call(&blend, &[vty; 3], &[vty], &[def, loaded, m])[0]
                    };
                    if wide { store_v256(fx, ret, result); } else { ret.write_cvalue(fx, CValue::by_val(result, ret.layout())); }
                }
                return;
            }
            let (pm, pt) = (mem(fx, mask), mem(fx, third));
            let flags = simd_align_flags(generic_args, 3);
            let elem_size = l.layout.size.bytes();
            let items: Vec<_> = (0..l.count)
                .map(|i| {
                    let raw = read_lane(fx, pm, &ml, i);
                    let mv = fx.bitcast_to(raw, ml.ty.as_int());
                    let z = fx.bcx.iconst(ml.ty.as_int(), 0);
                    (fx.bcx.icmp(IntCC::Ne, mv, z), base_ptr, (i * elem_size) as i32, read_lane(fx, pt, &l, i))
                })
                .collect();
            emit_masked_lane_mem(fx, is_store, flags, &l, items, ret);
        }
        "simd_cast_ptr" | "simd_expose_provenance" | "simd_with_exposed_provenance" => {
            // Thin pointers and `usize` lanes share one representation.
            let x = op(fx, 0);
            let l = lanes(fx, x.layout().ty);
            let rl = lanes(fx, ret.layout().ty);
            let px = mem(fx, x);
            let d = dest(fx, ret);
            for i in 0..l.count {
                let v = read_lane(fx, px, &l, i);
                write_lane(fx, d.ptr, &rl, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_arith_offset" => {
            let (p, off) = (op(fx, 0), op(fx, 1));
            let (count, lane_ty) = p.layout().ty.simd_size_and_type(fx.tcx);
            let pointee = lane_ty.builtin_deref(true).unwrap_or_else(|| fx.tcx.dcx().span_fatal(span, "simd_arith_offset on non-pointer lanes"));
            let size = fx.layout_of(pointee).size.bytes() as i64;
            let l = lanes(fx, p.layout().ty);
            let ol = lanes(fx, off.layout().ty);
            let (pp, po) = (mem(fx, p), mem(fx, off));
            let d = dest(fx, ret);
            for i in 0..count {
                let base = read_lane(fx, pp, &l, i);
                let o = read_lane(fx, po, &ol, i);
                let o = fx.bcx.imul_imm(o, size);
                let v = fx.bcx.iadd(base, o);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_gather" | "simd_scatter" => {
            let is_scatter = n == "simd_scatter";
            let (first, ptrs, mask) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let (l, pl, ml) = (lanes(fx, first.layout().ty), lanes(fx, ptrs.layout().ty), lanes(fx, mask.layout().ty));
            let (pf, pp, pm) = (mem(fx, first), mem(fx, ptrs), mem(fx, mask));
            let items: Vec<_> = (0..l.count)
                .map(|i| {
                    let mv = read_lane(fx, pm, &ml, i);
                    let z = fx.bcx.iconst(ml.ty, 0);
                    (fx.bcx.icmp(IntCC::Ne, mv, z), read_lane(fx, pp, &pl, i), 0, read_lane(fx, pf, &l, i))
                })
                .collect();
            emit_masked_lane_mem(fx, is_scatter, MemFlags::default(), &l, items, ret);
        }
        _ => fx.tcx.dcx().span_fatal(span, format!("SIMD intrinsic `{n}` is not supported by rustc_codegen_forge yet")),
    }
}

fn d_copy<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, d: &Dest<'tcx>, v: CValue<'tcx>) {
    let place = CPlace::for_ptr(d.ptr, v.layout());
    place.write_cvalue(fx, v);
}

/// `llvm.aarch64.*` intrinsics called by `core::arch` (declared with
/// `#[link_name = "llvm..."]`). Common families are emulated lane by lane;
/// anything else is a fatal "unsupported" error.
pub(crate) fn codegen_llvm_intrinsic_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    name: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
    span: Span,
) {
    let op = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| codegen_operand(fx, &args[i].node);
    if name == "llvm.prefetch.p0" {
        let values: Vec<_> = (0..args.len()).map(|i| op(fx, i).load_scalar(fx)).collect();
        // llvm.prefetch is an optional, non-trapping hint (LLVM LangRef).
        // Preserve computed hint operands until instruction selection: stdarch
        // forms them with integer operations on const-generic parameters.
        if fx.tcx.sess.target.arch == rustc_target::spec::Arch::X86_64 {
            fx.lib_call("__forge_x86_prefetch", &[Type::PTR, Type::I32, Type::I32, Type::I32], &[], &values);
        }
        return;
    }
    // `core::arch::wasm32::memory_{size,grow}` (dlmalloc, std's allocator
    // on wasm32-unknown-unknown): imports the wasm backend lowers to the
    // instructions. Memory 0: Forge does not target multi-memory, so the
    // memory index (a const generic, LLVM's `immarg`) must be 0.
    if fx.tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32
        && let Some(lib) = match name {
            "llvm.wasm.memory.size.i32" => Some(crate::WASM_MEMORY_SIZE),
            "llvm.wasm.memory.grow.i32" => Some(crate::WASM_MEMORY_GROW),
            _ => None,
        }
    {
        match args.first().map(|a| const_operand_u128(fx, &a.node)) {
            Some(Some(0)) => {}
            Some(Some(m)) => fx.tcx.dcx().span_fatal(span, format!("`{name}` of memory {m}: rustc_codegen_forge only supports memory 0")),
            _ => fx.tcx.dcx().span_fatal(span, format!("`{name}` needs a constant memory index")),
        }
        let values: Vec<_> = (1..args.len()).map(|i| op(fx, i).load_scalar(fx)).collect();
        let params = vec![Type::I32; values.len()];
        let r = fx.lib_call(lib, &params, &[Type::I32], &values)[0];
        ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        return;
    }
    // `core::arch::wasm32::memory_atomic_{wait32,wait64,notify}` (std's
    // futex on a threaded wasm32): imports the wasm backend lowers to the
    // instructions. They block and wake threads: opaque calls to every
    // pass, never folded and never moved.
    if fx.tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32
        && let Some((lib, params)) = match name {
            "llvm.wasm.memory.atomic.wait32" => Some((crate::WASM_MEMORY_ATOMIC_WAIT32, &[Type::I32, Type::I32, Type::I64][..])),
            "llvm.wasm.memory.atomic.wait64" => Some((crate::WASM_MEMORY_ATOMIC_WAIT64, &[Type::I32, Type::I64, Type::I64][..])),
            "llvm.wasm.memory.atomic.notify" => Some((crate::WASM_MEMORY_ATOMIC_NOTIFY, &[Type::I32, Type::I32][..])),
            _ => None,
        }
    {
        if args.len() != params.len() {
            fx.tcx.dcx().span_fatal(span, format!("`{name}` takes {} arguments", params.len()));
        }
        // The instructions only exist with `atomics` (the stdarch
        // functions enable it): the module that holds one has the feature.
        fx.mcx.module.decls.wasm_features.insert(forge_ir::WasmFeatures::ATOMICS);
        let values: Vec<_> = (0..args.len()).map(|i| op(fx, i).load_scalar(fx)).collect();
        let r = fx.lib_call(lib, params, &[Type::I32], &values)[0];
        ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        return;
    }
    // `llvm.wasm.throw(tag, exception)` (std's `_Unwind_RaiseException` on
    // wasm32): the `throw` instruction of tag 0, `__cpp_exception`, which
    // the wasm backend emits in place of the call. Control leaves for
    // whatever catches, a landing pad of this function included.
    if fx.tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32 && name == "llvm.wasm.throw" {
        if args.len() != 2 {
            fx.tcx.dcx().span_fatal(span, format!("`{name}` takes 2 arguments"));
        }
        if !fx.mcx.module.decls.wasm_features.contains(forge_ir::WasmFeatures::EXCEPTION_HANDLING) {
            fx.tcx.dcx().span_fatal(span, format!("`{name}` needs -Ctarget-feature=+exception-handling on wasm32"));
        }
        let values: Vec<_> = (0..args.len()).map(|i| op(fx, i).load_scalar(fx)).collect();
        let ptr = fx.ptr_ty();
        let id = fx.mcx.lib_func(forge_ir::wasm_intrinsic::THROW, &[Type::I32, ptr], &[]);
        fx.mcx.module.decls.funcs[id.index()].nounwind = false;
        fx.bcx.call(id, &values, &[]);
        crate::base::invoke_after_call(fx, true);
        return;
    }
    if fx.tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32 {
        let whole = |fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>| vec_ty(fx, ty).filter(|vt| vt.bytes == 16);
        let require_feat = |fx: &FunctionCx<'_, '_, 'tcx>, ok: bool, feat: &str| {
            if !ok { fx.tcx.dcx().span_fatal(span, format!("`{name}` requires the `{feat}` target feature")); }
        };
        let load_v128_args = |fx: &mut FunctionCx<'_, '_, 'tcx>, arity: usize| -> Vec<Value> {
            let operands: Option<Vec<VecTy>> = args.iter().map(|a| whole(fx, fx.monomorphize(a.node.ty(fx.mir, fx.tcx)))).collect();
            let Some(operands) = operands.filter(|o| o.len() == arity) else {
                fx.tcx.dcx().span_fatal(span, format!("`{name}` takes {arity} 128-bit vectors"));
            };
            operands.iter().enumerate().map(|(i, &vt)| { let x = op(fx, i); load_v(fx, x, vt) }).collect()
        };
        let write_wasm_ret = |fx: &mut FunctionCx<'_, '_, 'tcx>, lib: &str, arity: usize, ret_i32: bool, values: &[Value]| {
            if ret_i32 {
                let BackendRepr::Scalar(s) = ret.layout().backend_repr else {
                    fx.tcx.dcx().span_fatal(span, format!("`{name}` returns a scalar integer"));
                };
                let rty = fx.scalar_ty(s);
                if !rty.is_int() { fx.tcx.dcx().span_fatal(span, format!("`{name}` returns a scalar integer")); }
                let r = fx.lib_call(lib, &vec![Type::V128; arity], &[Type::I32], values)[0];
                let r = fx.bcx.int_cast(r, rty, false);
                ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
            } else {
                let Some(rt) = whole(fx, ret.layout().ty) else {
                    fx.tcx.dcx().span_fatal(span, format!("`{name}` returns a 128-bit vector"));
                };
                let r = fx.lib_call(lib, &vec![Type::V128; arity], &[Type::V128], values)[0];
                store_v(fx, ret, r, rt);
            }
        };
        match name {
            "llvm.wasm.bitmask.v16i8" | "llvm.wasm.bitmask.v8i16" | "llvm.wasm.bitmask.v4i32" | "llvm.wasm.bitmask.v2i64" => {
                require_feat(fx, wasm_simd_enabled(fx), "simd128");
                let shape = match name {
                    "llvm.wasm.bitmask.v16i8" => VecShape::I8x16, "llvm.wasm.bitmask.v8i16" => VecShape::I16x8,
                    "llvm.wasm.bitmask.v4i32" => VecShape::I32x4, _ => VecShape::I64x2,
                };
                let BackendRepr::Scalar(s) = ret.layout().backend_repr else {
                    fx.tcx.dcx().span_fatal(span, format!("`{name}` takes one 128-bit vector and returns an integer"));
                };
                let rty = fx.scalar_ty(s);
                if !rty.is_int() { fx.tcx.dcx().span_fatal(span, format!("`{name}` takes one 128-bit vector and returns an integer")); }
                let v = load_v128_args(fx, 1)[0];
                let m = fx.bcx.vbitmask(shape, v);
                let m = fx.bcx.int_cast(m, rty, false);
                ret.write_cvalue(fx, CValue::by_val(m, ret.layout()));
                return;
            }
            "llvm.wasm.bitselect.v16i8" | "llvm.wasm.swizzle" | "llvm.wasm.q15mulr.sat.signed" => {
                require_feat(fx, wasm_simd_enabled(fx), "simd128");
                let arity = if name == "llvm.wasm.bitselect.v16i8" { 3 } else { 2 };
                let Some(rt) = whole(fx, ret.layout().ty) else {
                    fx.tcx.dcx().span_fatal(span, format!("`{name}` takes {arity} 128-bit vectors and returns one"));
                };
                let vals = load_v128_args(fx, arity);
                let r = match name {
                    "llvm.wasm.bitselect.v16i8" => fx.bcx.vselect(vals[2], vals[0], vals[1]),
                    "llvm.wasm.swizzle" => fx.bcx.vbinary(BinaryOp::Swizzle, VecShape::I8x16, vals[0], vals[1]),
                    _ => fx.bcx.vbinary(BinaryOp::Sqrdmulh, VecShape::I16x8, vals[0], vals[1]),
                };
                store_v(fx, ret, r, rt);
                return;
            }
            _ => {}
        }
        if let Some(lib) = wasm_simd128_import(name) {
            require_feat(fx, wasm_simd_enabled(fx), "simd128");
            let Some(forge_ir::wasm_intrinsic::WasmIntrinsicKind::Simd128 { arity, ret_i32, .. }) = forge_ir::wasm_intrinsic::lookup(lib).map(|i| i.kind) else {
                crate::place::bug(format_args!("`{lib}` is not a SIMD128 instruction"));
            };
            let vals = load_v128_args(fx, usize::from(arity));
            write_wasm_ret(fx, lib, usize::from(arity), ret_i32, &vals);
            return;
        }
        if let Some(lib) = wasm_relaxed_simd_import(name) {
            require_feat(fx, wasm_relaxed_simd_enabled(fx), "relaxed-simd");
            let Some(forge_ir::wasm_intrinsic::WasmIntrinsicKind::RelaxedSimd { arity, .. }) = forge_ir::wasm_intrinsic::lookup(lib).map(|i| i.kind) else {
                crate::place::bug(format_args!("`{lib}` is not a relaxed SIMD instruction"));
            };
            let vals = load_v128_args(fx, usize::from(arity));
            write_wasm_ret(fx, lib, usize::from(arity), false, &vals);
            return;
        }
    }
    // x86: spin-loop hint and explicit hardware fences.
    match name {
        "llvm.x86.sse2.pause" => return,
        "llvm.x86.sse2.mfence" => {
            fx.lib_call("__forge_x86_mfence", &[], &[], &[]);
            return;
        }
        "llvm.x86.sse2.lfence" => {
            fx.lib_call("__forge_x86_lfence", &[], &[], &[]);
            return;
        }
        "llvm.x86.sse.sfence" => {
            fx.lib_call("__forge_x86_sfence", &[], &[], &[]);
            return;
        }
        // `_addcarry_u{32,64}` / `_subborrow_u{32,64}`: baseline `adc`/`sbb`,
        // called without feature detection (num-bigint). Returns `(carry, sum)`.
        "llvm.x86.addcarry.32" | "llvm.x86.addcarry.64" | "llvm.x86.subborrow.32" | "llvm.x86.subborrow.64" => {
            let kind = if name.contains("addcarry") { forge_ir::OverflowOp::Uadd } else { forge_ir::OverflowOp::Usub };
            let c_in = op(fx, 0).load_scalar(fx);
            let (a, b) = (op(fx, 1).load_scalar(fx), op(fx, 2).load_scalar(fx));
            let ty = fx.bcx.ty(a);
            let c_in = fx.bcx.icmp_imm(IntCC::Ne, c_in, 0);
            let c_in = fx.bcx.int_cast(c_in, ty, false);
            let (partial, first) = fx.bcx.overflow(kind, a, b);
            let (result, second) = fx.bcx.overflow(kind, partial, c_in);
            let carry = fx.bcx.bor(first, second);
            let carry_place = ret.place_field(fx, rustc_abi::FieldIdx::from_usize(0));
            let carry_layout = carry_place.layout();
            carry_place.write_cvalue(fx, CValue::by_val(carry, carry_layout));
            let result_place = ret.place_field(fx, rustc_abi::FieldIdx::from_usize(1));
            let result_layout = result_place.layout();
            result_place.write_cvalue(fx, CValue::by_val(result, result_layout));
            return;
        }
        _ => {}
    }
    if name.starts_with("llvm.x86.") {
        return codegen_x86_intrinsic_call(fx, name, args, ret, span);
    }
    // Round to nearest, ties to even, of whole vectors (`vrndnq_f32`; `rint`
    // and `nearbyint` are the same in the default rounding mode).
    if ["llvm.roundeven.v", "llvm.rint.v", "llvm.nearbyint.v"].iter().any(|p| name.starts_with(p)) {
        let at = fx.monomorphize(args[0].node.ty(fx.mir, fx.tcx));
        if let (Some(vt), Some(rt)) = (vec_ty(fx, at), vec_ty(fx, ret.layout().ty))
            && vt.shape.is_float()
            && vt == rt
        {
            let x = op(fx, 0);
            let a = load_v(fx, x, vt);
            let v = fx.bcx.vunary(UnaryOp::Nearest, rt.shape, a);
            store_v(fx, ret, v, rt);
            return;
        }
    }
    // Saturating float -> integer conversions of whole vectors (`vcvtq_u32_f32`).
    if name.starts_with("llvm.fptoui.sat.v") || name.starts_with("llvm.fptosi.sat.v") {
        let at = fx.monomorphize(args[0].node.ty(fx.mir, fx.tcx));
        if let (Some(vt), Some(rt)) = (vec_ty(fx, at), vec_ty(fx, ret.layout().ty))
            && vt.shape.is_float()
            && matches!(rt.shape, VecShape::I32x4 | VecShape::I64x2)
            && rt.count == vt.count
            && rt.shape.lane_bits() == vt.shape.lane_bits()
        {
            let x = op(fx, 0);
            let a = load_v(fx, x, vt);
            let conv = if name.starts_with("llvm.fptoui") { UnaryOp::FToUSat } else { UnaryOp::FToSSat };
            let v = fx.bcx.vunary(conv, rt.shape, a);
            store_v(fx, ret, v, rt);
            return;
        }
    }
    let Some(rest) = name.strip_prefix("llvm.aarch64.") else {
        fx.tcx.dcx().span_fatal(span, format!("LLVM intrinsic `{name}` is not supported by rustc_codegen_forge"));
    };
    let base = rest.trim_start_matches("neon.").trim_start_matches("crypto.").split('.').next().unwrap_or("");
    if try_native_a64(fx, base, args, ret)
        || try_native_neon(fx, base, args, ret)
        || try_vector_llvm(fx, base, args, ret)
        || try_native_pairwise(fx, base, args, ret)
        || try_native_ldst(fx, base, args, ret)
    {
        return;
    }
    match base {
        "dmb" | "dsb" | "isb" => {
            fx.bcx.fence(forge_ir::AtomicOrdering::SeqCst);
        }
        "hint" | "yield" => {}
        // Structured loads return an aggregate of vectors. Use the actual
        // field layout (including padding), and read only the requested lanes.
        // ldN de-interleaves; ld1xN reads N consecutive vectors.
        "ld2" | "ld3" | "ld4" | "ld1x2" | "ld1x3" | "ld1x4" => {
            let n = base.as_bytes()[base.len() - 1] - b'0';
            let addr = op(fx, 0).load_scalar(fx);
            let src = Pointer::new(addr);
            // Stage the entire result before writing ret, which may alias src.
            let tmp = CPlace::new_stack_slot(fx, ret.layout());
            for field in 0..n {
                let dst = tmp.place_field(fx, rustc_abi::FieldIdx::from_usize(field as usize));
                let l = lanes(fx, dst.layout().ty);
                for i in 0..l.count {
                    let index = if base.starts_with("ld1x") {
                        u64::from(field) * l.count + i
                    } else {
                        i * u64::from(n) + u64::from(field)
                    };
                    let v = read_lane(fx, src, &l, index);
                    write_lane(fx, dst.to_ptr(), &l, i, v);
                }
            }
            let value = tmp.to_cvalue(fx);
            ret.write_cvalue(fx, value);
        }
        // LLVM passes the vectors first and the destination pointer last.
        "st2" | "st3" | "st4" => {
            let n = args.len() - 1;
            let addr = op(fx, n).load_scalar(fx);
            let dst = Pointer::new(addr);
            // Load all operands before writing memory, including when the
            // destination overlaps the memory holding an operand.
            let mut values = Vec::new();
            for field in 0..n {
                let v = op(fx, field);
                let l = lanes(fx, v.layout().ty);
                let src = mem(fx, v);
                for i in 0..l.count {
                    let value = read_lane(fx, src, &l, i);
                    values.push((l.layout.size.bytes(), i * n as u64 + field as u64, value));
                }
            }
            for (size, index, value) in values {
                dst.offset_i64(fx, (index * size) as i64).store(fx, value, MemFlags::default());
            }
        }
        // Stores of 2..4 vectors one after the other (`vst1q_u16_x2`): the
        // last operand is the address, with no alignment beyond a lane's.
        "st1x2" | "st1x3" | "st1x4" => {
            let n = args.len() - 1;
            let addr = op(fx, n).load_scalar(fx);
            let mut offset = 0;
            for i in 0..n {
                let v = op(fx, i);
                let size = v.layout().size.bytes() as i64;
                let src = mem(fx, v).get_addr(fx);
                let dst = fx.bcx.iadd_imm(addr, offset);
                let len = fx.bcx.iconst(fx.ptr_ty(), size);
                fx.bcx.memop(forge_ir::MemOpKind::Copy, dst, src, len);
                offset += size;
            }
        }
        // Pairwise: result = [op(x0,x1), op(x2,x3), .., op(y0,y1), ..]
        "umaxp" | "smaxp" | "uminp" | "sminp" | "addp" | "fmaxp" | "fminp" | "faddp" | "fmaxnmp" | "fminnmp" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            let half = l.count / 2;
            for i in 0..l.count {
                let (src, j) = if i < half { (px, 2 * i) } else { (py, 2 * (i - half)) };
                let a = read_lane(fx, src, &l, j);
                let b = read_lane(fx, src, &l, j + 1);
                let v = lane_binop(fx, base.trim_end_matches('p'), l.ty, a, b, span);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        // NEON FADDP sums adjacent pairs at each level, not a left fold.
        "faddv" => {
            let x = op(fx, 0);
            let l = lanes(fx, x.layout().ty);
            let px = mem(fx, x);
            assert!(l.count.is_power_of_two());
            let mut sums: smallvec::SmallVec<[Value; 8]> = (0..l.count).map(|i| read_lane(fx, px, &l, i)).collect();
            while sums.len() > 1 {
                for i in 0..sums.len() / 2 {
                    sums[i] = fx.bcx.binary(BinaryOp::Fadd, sums[2 * i], sums[2 * i + 1]);
                }
                sums.truncate(sums.len() / 2);
            }
            ret.write_cvalue(fx, CValue::by_val(sums[0], ret.layout()));
        }
        // Across-lane reductions to a scalar (result may be wider, e.g. i32 for u8 lanes).
        "umaxv" | "smaxv" | "uminv" | "sminv" | "uaddv" | "saddv" | "fmaxv" | "fminv" | "fmaxnmv" | "fminnmv"
        | "uaddlv" | "saddlv" => {
            let x = op(fx, 0);
            let l = lanes(fx, x.layout().ty);
            let px = mem(fx, x);
            let rty = match ret.layout().backend_repr {
                BackendRepr::Scalar(s) => fx.scalar_ty(s),
                _ => fx.tcx.dcx().span_fatal(span, format!("unexpected result of `{name}`")),
            };
            let widen = base.ends_with("lv") || (l.ty.is_int() && rty.bits() > l.ty.bits());
            let signed = base.starts_with('s');
            let acc_ty = if widen { rty } else { l.ty };
            let mut acc = read_lane(fx, px, &l, 0);
            if widen {
                acc = fx.bcx.int_cast(acc, acc_ty, signed);
            }
            let kind = base.trim_end_matches('v').trim_end_matches('l');
            for i in 1..l.count {
                let mut a = read_lane(fx, px, &l, i);
                if widen {
                    a = fx.bcx.int_cast(a, acc_ty, signed);
                }
                acc = lane_binop(fx, kind, acc_ty, acc, a, span);
            }
            let acc = if acc_ty == rty { acc } else { fx.bcx.int_cast(acc, rty, signed) };
            ret.write_cvalue(fx, CValue::by_val(acc, ret.layout()));
        }
        // Pairwise widening add: result[i] = ext(x[2i]) + ext(x[2i+1]),
        // for `uadalp`/`sadalp` added to the accumulator's lane.
        "uaddlp" | "saddlp" | "uadalp" | "sadalp" => {
            let acc = base.contains("adalp");
            let x = op(fx, usize::from(acc));
            let l = lanes(fx, x.layout().ty);
            let rl = lanes(fx, ret.layout().ty);
            let px = mem(fx, x);
            let pa = if acc {
                let a = op(fx, 0);
                Some(mem(fx, a))
            } else {
                None
            };
            let d = dest(fx, ret);
            let signed = base.starts_with('s');
            for i in 0..rl.count {
                let a = read_lane(fx, px, &l, 2 * i);
                let b = read_lane(fx, px, &l, 2 * i + 1);
                let a = fx.bcx.int_cast(a, rl.ty, signed);
                let b = fx.bcx.int_cast(b, rl.ty, signed);
                let mut v = fx.bcx.iadd(a, b);
                if let Some(pa) = pa {
                    let s = read_lane(fx, pa, &rl, i);
                    v = fx.bcx.iadd(v, s);
                }
                write_lane(fx, d.ptr, &rl, i, v);
            }
            finish_dest(fx, d);
        }
        // Widening multiply: result[i] = ext(x[i]) * ext(y[i]).
        "umull" | "smull" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let rl = lanes(fx, ret.layout().ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            let signed = base.starts_with('s');
            for i in 0..rl.count {
                let a = read_lane(fx, px, &l, i);
                let b = read_lane(fx, py, &l, i);
                let a = fx.bcx.int_cast(a, rl.ty, signed);
                let b = fx.bcx.int_cast(b, rl.ty, signed);
                let v = fx.bcx.imul(a, b);
                write_lane(fx, d.ptr, &rl, i, v);
            }
            finish_dest(fx, d);
        }
        // Absolute difference: max(x, y) - min(x, y) per lane.
        "uabd" | "sabd" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            let (mx, mn) = if base.starts_with('s') { ("smax", "smin") } else { ("umax", "umin") };
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let b = read_lane(fx, py, &l, i);
                let hi = lane_binop(fx, mx, l.ty, a, b, span);
                let lo = lane_binop(fx, mn, l.ty, a, b, span);
                let v = fx.bcx.isub(hi, lo);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        // Saturating (rounding) doubling multiply returning high half:
        // sat((2*a*b [+ 2^(n-1)]) >> n) per lane (i16/i32 lanes).
        "sqdmulh" | "sqrdmulh" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let n = l.ty.bits();
            let wide = Type::int(n * 2).unwrap_or(Type::I64);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            let min = fx.iconst_bits(l.ty, 1u128 << (n - 1));
            let max = fx.iconst_bits(l.ty, (1u128 << (n - 1)) - 1);
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let b = read_lane(fx, py, &l, i);
                let wa = fx.bcx.int_cast(a, wide, true);
                let wb = fx.bcx.int_cast(b, wide, true);
                let mut p = fx.bcx.imul(wa, wb);
                if base == "sqrdmulh" {
                    p = fx.bcx.iadd_imm(p, 1i64 << (n - 2));
                }
                let sh = fx.bcx.iconst(wide, (n - 1) as i64);
                let hi = fx.bcx.sshr(p, sh);
                let hi = fx.bcx.int_cast(hi, l.ty, true);
                // Only MIN * MIN overflows: saturate to MAX.
                let am = fx.bcx.icmp(IntCC::Eq, a, min);
                let bm = fx.bcx.icmp(IntCC::Eq, b, min);
                let both = fx.bcx.band(am, bm);
                let v = fx.bcx.select(both, max, hi);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        // Table lookup in 1..=4 16-byte tables: `tblN` returns 0 for
        // out-of-range indices; `tbxN` keeps the corresponding lane of the
        // first operand (default).
        "tbl1" | "tbl2" | "tbl3" | "tbl4" | "tbx1" | "tbx2" | "tbx3" | "tbx4" => {
            let ext = base.starts_with("tbx");
            let n = (base.as_bytes()[3] - b'0') as usize;
            let start = usize::from(ext);
            let pdef = if ext {
                let def = op(fx, 0);
                Some(mem(fx, def))
            } else {
                None
            };
            let mut tables = Vec::with_capacity(n);
            for k in 0..n {
                let t = op(fx, start + k);
                tables.push(mem(fx, t).get_addr(fx));
            }
            let idx = op(fx, start + n);
            let il = lanes(fx, idx.layout().ty);
            let pi = mem(fx, idx);
            let d = dest(fx, ret);
            for i in 0..il.count {
                let k = read_lane(fx, pi, &il, i);
                let k64 = fx.bcx.int_cast(k, fx.ptr_ty(), false);
                let mut v = match pdef {
                    Some(pd) => read_lane(fx, pd, &il, i),
                    None => fx.bcx.iconst(Type::I8, 0),
                };
                for (t_idx, &tbase) in tables.iter().enumerate() {
                    let off = fx.bcx.iadd_imm(k64, -((t_idx * 16) as i64));
                    let inb = fx.bcx.icmp_imm(IntCC::Ult, off, 16);
                    let clamped = fx.bcx.band_imm(off, 15);
                    let a = fx.bcx.iadd(tbase, clamped);
                    let loaded = fx.bcx.load(Type::I8, MemFlags::NOTRAP, a, 0);
                    v = fx.bcx.select(inb, loaded, v);
                }
                write_lane(fx, d.ptr, &il, i, v);
            }
            finish_dest(fx, d);
        }
        "xar" => {
            let a = op(fx, 0).load_scalar(fx);
            let b = op(fx, 1).load_scalar(fx);
            let n = op(fx, 2).load_scalar(fx);
            let out = emit_xar_fallback(&mut fx.bcx, a, b, n);
            ret.write_cvalue(fx, CValue::by_val(out, ret.layout()));
        }
        _ => fx.tcx.dcx().span_fatal(span, format!("LLVM intrinsic `{name}` is not supported by rustc_codegen_forge yet")),
    }
}

/// AArch64 extension intrinsics lowered to single-instruction `__forge_a64_*` calls.
fn try_native_a64<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, base: &str, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) -> bool {
    if try_native_dot_mmla(fx, base, args, ret) { return true; }
    const V: Type = Type::V128;
    let base = match base { "eor3s" | "eor3u" => "eor3", "bcaxs" | "bcaxu" => "bcax", b => b };
    let scalar_ty = |fx: &FunctionCx<'_, '_, 'tcx>, layout: rustc_abi::TyAndLayout<'tcx, Ty<'tcx>>| match layout.backend_repr {
        BackendRepr::Scalar(s) => Some(fx.scalar_ty(s)),
        BackendRepr::SimdVector { .. } if layout.size.bytes() == 16 => Some(V),
        _ => None,
    };
    let arg_ty = |fx: &FunctionCx<'_, '_, 'tcx>, i: usize| fx.layout_of(fx.monomorphize(args[i].node.ty(fx.mir, fx.tcx)));
    if matches!(base, "frecpe" | "frsqrte" | "frecps" | "frsqrts") {
        let (ty, suffix, size) = match scalar_ty(fx, ret.layout()) {
            Some(Type::F32) => (Type::F32, "f32", 0u32),
            Some(Type::F64) => (Type::F64, "f64", 1 << 22),
            _ => return false,
        };
        let (word, fields, arity) = match base {
            "frecpe" => (0x5EA1_D800, "Dn", 1), "frsqrte" => (0x7EA1_D800, "Dn", 1),
            "frecps" => (0x5E20_FC00, "Dnm", 2), "frsqrts" => (0x5EA0_FC00, "Dnm", 2),
            _ => unreachable!(),
        };
        if args.len() != arity || (0..arity).any(|i| scalar_ty(fx, arg_ty(fx, i)) != Some(ty)) { return false; }
        let vals: Vec<_> = args.iter().map(|a| codegen_operand(fx, &a.node).load_scalar(fx)).collect();
        let name = format!("__forge_a64_raw_{:08x}_{fields}_{}", word | size, suffix.repeat(arity + 1));
        let r = fx.lib_call(&name, &[ty, ty][..arity], &[ty], &vals)[0];
        ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        return true;
    }
    if base == "xar" {
        if !has_a64_feature(fx, "sha3") || args.len() != 3 || scalar_ty(fx, arg_ty(fx, 0)) != Some(V)
            || scalar_ty(fx, arg_ty(fx, 1)) != Some(V) || !arg_ty(fx, 2).backend_repr.is_scalar()
            || scalar_ty(fx, ret.layout()) != Some(V) { return false; }
        let imm_scalar = codegen_operand(fx, &args[2].node).load_scalar(fx);
        let Some(imm) = const_int_operand(fx.bcx.func, imm_scalar).filter(|n| (0..64).contains(n)) else { return false };
        let (a, b) = (codegen_operand(fx, &args[0].node).load_scalar(fx), codegen_operand(fx, &args[1].node).load_scalar(fx));
        let r = fx.lib_call(&format!("__forge_a64_xar_{imm}"), &[V, V], &[V], &[a, b])[0];
        ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        return true;
    }
    let (params, result): (&[Type], Type) = match base {
        "fjcvtzs" if has_a64_feature(fx, "jsconv") => (&[Type::F64], Type::I32),
        "crc32b" | "crc32h" | "crc32w" | "crc32cb" | "crc32ch" | "crc32cw" => (&[Type::I32, Type::I32], Type::I32),
        "crc32x" | "crc32cx" => (&[Type::I32, Type::I64], Type::I32),
        "sha256h" | "sha256h2" | "sha256su1" | "sha1su0" | "sha512h" | "sha512h2" | "sha512su1" | "eor3" | "bcax" => (&[V, V, V], V),
        "sha256su0" | "sha1su1" | "aese" | "aesd" | "sha512su0" | "rax1" => (&[V, V], V),
        "aesmc" | "aesimc" => (&[V], V),
        "sha1c" | "sha1p" | "sha1m" => (&[V, Type::I32, V], V),
        "sha1h" => (&[Type::I32], Type::I32),
        "pmull64" => (&[Type::I64, Type::I64], V),
        _ => return false,
    };
    if args.len() != params.len() || (0..args.len()).any(|i| scalar_ty(fx, arg_ty(fx, i)) != Some(params[i])) || scalar_ty(fx, ret.layout()) != Some(result) {
        return false;
    }
    let vals: Vec<Value> = args.iter().map(|a| codegen_operand(fx, &a.node).load_scalar(fx)).collect();
    let r = fx.lib_call(&format!("__forge_a64_{base}"), params, &[result], &vals)[0];
    ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
    true
}

/// NEON dot product (`sdot`/`udot`/`usdot`) and 8-bit matrix multiply-accumulate (`smmla`/`ummla`/`usmmla`).
fn try_native_dot_mmla<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, base: &str, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) -> bool {
    if !matches!(base, "sdot" | "udot" | "usdot" | "smmla" | "ummla" | "usmmla") || args.len() != 3 { return false; }
    let arg_ty = |i: usize| fx.monomorphize(args[i].node.ty(fx.mir, fx.tcx));
    let (Some(rt), Some(t0), Some(t1), Some(t2)) = (vec_ty(fx, ret.layout().ty), vec_ty(fx, arg_ty(0)), vec_ty(fx, arg_ty(1)), vec_ty(fx, arg_ty(2))) else { return false };
    let sym = match (base, rt.bytes) {
        ("sdot", 8) => "__forge_a64_sdot_2s", ("sdot", 16) => "__forge_a64_sdot_4s",
        ("udot", 8) => "__forge_a64_udot_2s", ("udot", 16) => "__forge_a64_udot_4s",
        ("usdot", 8) => "__forge_a64_usdot_2s", ("usdot", 16) => "__forge_a64_usdot_4s",
        ("smmla", 16) => "__forge_a64_smmla", ("ummla", 16) => "__forge_a64_ummla", ("usmmla", 16) => "__forge_a64_usmmla",
        _ => return false,
    };
    if t0.bytes != rt.bytes || t1.bytes != rt.bytes || t2.bytes != rt.bytes
        || rt.shape != VecShape::I32x4 || t0.shape != VecShape::I32x4 || t1.shape != VecShape::I8x16 || t2.shape != VecShape::I8x16
    {
        return false;
    }
    let (acc, a, b) = (codegen_operand(fx, &args[0].node), codegen_operand(fx, &args[1].node), codegen_operand(fx, &args[2].node));
    let vals = [load_v(fx, acc, t0), load_v(fx, a, t1), load_v(fx, b, t2)];
    let r = fx.lib_call(sym, &[Type::V128; 3], &[Type::V128], &vals)[0];
    store_v(fx, ret, r, rt);
    true
}

/// NEON `vsli.*` / `vsri.*` (shift left/right and insert by immediate) for vectors and scalar `i64`.
fn try_native_shift_insert<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, base: &str, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) -> bool {
    let left = match base { "vsli" => true, "vsri" => false, _ => return false };
    if args.len() != 3 { return false; }
    let arg_ty = |fx: &FunctionCx<'_, '_, 'tcx>, i: usize| fx.monomorphize(args[i].node.ty(fx.mir, fx.tcx));
    let (at0, at1, rty) = (arg_ty(fx, 0), arg_ty(fx, 1), ret.layout().ty);
    let is_scalar_i64 = |fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>| {
        !ty.is_simd() && matches!(fx.layout_of(ty).backend_repr, BackendRepr::Scalar(s) if fx.scalar_ty(s) == Type::I64)
    };
    let (lane, bytes, scalar_i64, vec_tys) = if is_scalar_i64(fx, rty) && is_scalar_i64(fx, at0) && is_scalar_i64(fx, at1) {
        (64u32, 8u64, true, None)
    } else {
        let (Some(rt), Some(t0), Some(t1)) = (vec_ty(fx, rty), vec_ty(fx, at0), vec_ty(fx, at1)) else { return false };
        let lane = rt.shape.lane_bits();
        if rt.shape.is_float() || t0.shape.is_float() || t1.shape.is_float()
            || t0.shape.lane_bits() != lane || t1.shape.lane_bits() != lane
            || t0.bytes != rt.bytes || t1.bytes != rt.bytes { return false; }
        (lane, rt.bytes, false, Some((rt, t0, t1)))
    };
    let imm_val = codegen_operand(fx, &args[2].node);
    if !imm_val.layout().backend_repr.is_scalar() { return false; }
    let imm_scalar = imm_val.load_scalar(fx);
    let Some(amount) = const_int_operand(fx.bcx.func, imm_scalar) else { return false };
    if !(if left { (0..lane as i64).contains(&amount) } else { (1..=lane as i64).contains(&amount) }) { return false; }
    let word = shift_insert_word(left, lane, bytes, amount as u32);
    if lane == 64 && bytes == 8 {
        let (dst, src) = (codegen_operand(fx, &args[0].node).load_scalar(fx), codegen_operand(fx, &args[1].node).load_scalar(fx));
        let (dst, src) = (fx.bitcast_to(dst, Type::F64), fx.bitcast_to(src, Type::F64));
        let r = fx.lib_call(&format!("__forge_a64_raw_{word:08x}_Dnt_f64f64f64"), &[Type::F64; 2], &[Type::F64], &[src, dst])[0];
        let r = if scalar_i64 { fx.bitcast_to(r, Type::I64) } else { r };
        ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
    } else {
        let (rt, t0, t1) = vec_tys.unwrap();
        let (a, b) = (codegen_operand(fx, &args[0].node), codegen_operand(fx, &args[1].node));
        let (dst, src) = (load_v(fx, a, t0), load_v(fx, b, t1));
        let r = fx.lib_call(&format!("__forge_a64_raw_{word:08x}_Dnt_v128v128v128"), &[Type::V128; 2], &[Type::V128], &[src, dst])[0];
        store_v(fx, ret, r, rt);
    }
    true
}

/// Single-instruction NEON intrinsics emitted via `__forge_a64_raw_*`.
fn try_native_neon<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, base: &str, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) -> bool {
    if try_native_shift_insert(fx, base, args, ret) { return true; }
    let three = |u: u32, op: u32| 0x0E20_0400 | (u << 29) | (op << 11);
    let two = |u: u32, op: u32| 0x0E20_0800 | (u << 29) | (op << 12);
    let long = |u: u32, op: u32| 0x0E20_0000 | (u << 29) | (op << 12);
    let fthree = |u: u32, a: u32, op: u32| 0x0E20_0400 | (u << 29) | (a << 23) | (op << 11);
    let shift = |u: u32, op: u32| 0x0F00_0400 | (u << 29) | (op << 11);
    #[derive(Clone, Copy, PartialEq)]
    enum Kind { Same, Narrow, Long, Float, NarrowShift, Accum, FloatToInt }
    let (word, nargs, kind, max_lane) = match base {
        "shadd" => (three(0, 0b00000), 2, Kind::Same, 32), "uhadd" => (three(1, 0b00000), 2, Kind::Same, 32),
        "srhadd" => (three(0, 0b00010), 2, Kind::Same, 32), "urhadd" => (three(1, 0b00010), 2, Kind::Same, 32),
        "shsub" => (three(0, 0b00100), 2, Kind::Same, 32), "uhsub" => (three(1, 0b00100), 2, Kind::Same, 32),
        "sqadd" => (three(0, 0b00001), 2, Kind::Same, 64), "uqadd" => (three(1, 0b00001), 2, Kind::Same, 64),
        "sqsub" => (three(0, 0b00101), 2, Kind::Same, 64), "uqsub" => (three(1, 0b00101), 2, Kind::Same, 64),
        "sshl" => (three(0, 0b01000), 2, Kind::Same, 64), "ushl" => (three(1, 0b01000), 2, Kind::Same, 64),
        "sqshl" => (three(0, 0b01001), 2, Kind::Same, 64), "uqshl" => (three(1, 0b01001), 2, Kind::Same, 64),
        "srshl" => (three(0, 0b01010), 2, Kind::Same, 64), "urshl" => (three(1, 0b01010), 2, Kind::Same, 64),
        "sqrshl" => (three(0, 0b01011), 2, Kind::Same, 64), "uqrshl" => (three(1, 0b01011), 2, Kind::Same, 64),
        "pmul" => (three(1, 0b10011), 2, Kind::Same, 8),
        "abs" => (two(0, 0b01011), 1, Kind::Same, 64), "sqabs" => (two(0, 0b00111), 1, Kind::Same, 64),
        "sqneg" => (two(1, 0b00111), 1, Kind::Same, 64), "cls" => (two(0, 0b00100), 1, Kind::Same, 32),
        "sqxtn" => (two(0, 0b10100), 1, Kind::Narrow, 32), "uqxtn" => (two(1, 0b10100), 1, Kind::Narrow, 32),
        "sqxtun" => (two(1, 0b10010), 1, Kind::Narrow, 32),
        "smull" => (long(0, 0b1100), 2, Kind::Long, 32), "umull" => (long(1, 0b1100), 2, Kind::Long, 32),
        "sqdmull" => (long(0, 0b1101), 2, Kind::Long, 32), "sabdl" => (long(0, 0b0111), 2, Kind::Long, 32),
        "uabdl" => (long(1, 0b0111), 2, Kind::Long, 32), "pmull" => (long(0, 0b1110), 2, Kind::Long, 8),
        "fmaxnm" => (fthree(0, 0, 0b11000), 2, Kind::Float, 64), "fminnm" => (fthree(0, 1, 0b11000), 2, Kind::Float, 64),
        "fmulx" => (fthree(0, 0, 0b11011), 2, Kind::Float, 64), "fmax" => (fthree(0, 0, 0b11110), 2, Kind::Float, 64),
        "fmin" => (fthree(0, 1, 0b11110), 2, Kind::Float, 64), "frecps" => (fthree(0, 0, 0b11111), 2, Kind::Float, 64),
        "frsqrts" => (fthree(0, 1, 0b11111), 2, Kind::Float, 64), "fabd" => (fthree(1, 1, 0b11010), 2, Kind::Float, 64),
        "frecpe" => (0x0EA1_D800, 1, Kind::Float, 64), "frsqrte" => (0x2EA1_D800, 1, Kind::Float, 64),
        "sqshrun" => (shift(1, 0b10000), 2, Kind::NarrowShift, 32), "sqrshrun" => (shift(1, 0b10001), 2, Kind::NarrowShift, 32),
        "sqshrn" => (shift(0, 0b10010), 2, Kind::NarrowShift, 32), "uqshrn" => (shift(1, 0b10010), 2, Kind::NarrowShift, 32),
        "sqrshrn" => (shift(0, 0b10011), 2, Kind::NarrowShift, 32), "uqrshrn" => (shift(1, 0b10011), 2, Kind::NarrowShift, 32),
        "rshrn" => (shift(0, 0b10001), 2, Kind::NarrowShift, 32),
        "fcvtns" => (0x0E21_A800, 1, Kind::FloatToInt, 64), "fcvtnu" => (0x2E21_A800, 1, Kind::FloatToInt, 64),
        "fcvtms" => (0x0E21_B800, 1, Kind::FloatToInt, 64), "fcvtmu" => (0x2E21_B800, 1, Kind::FloatToInt, 64),
        "fcvtas" => (0x0E21_C800, 1, Kind::FloatToInt, 64), "fcvtau" => (0x2E21_C800, 1, Kind::FloatToInt, 64),
        "fcvtps" => (0x0EA1_A800, 1, Kind::FloatToInt, 64), "fcvtpu" => (0x2EA1_A800, 1, Kind::FloatToInt, 64),
        "sabd" => (three(0, 0b01110), 2, Kind::Same, 32), "uabd" => (three(1, 0b01110), 2, Kind::Same, 32),
        "saba" => (three(0, 0b01111), 3, Kind::Accum, 32), "uaba" => (three(1, 0b01111), 3, Kind::Accum, 32),
        "sqrdmlah" => (0x2E00_8400, 3, Kind::Accum, 32), "sqrdmlsh" => (0x2E00_8C00, 3, Kind::Accum, 32),
        _ => return false,
    };
    if args.len() != nargs { return false; }
    let Some(rt) = vec_ty(fx, ret.layout().ty) else { return false };
    let mut amount = 0;
    let args = if kind == Kind::NarrowShift {
        let v = codegen_operand(fx, &args[1].node);
        if !v.layout().backend_repr.is_scalar() { return false; }
        let v = v.load_scalar(fx);
        let Some(&forge_ir::InstData::Iconst { imm, .. }) = fx.bcx.func.value_inst_data(v) else { return false };
        amount = imm;
        &args[..1]
    } else { args };
    let mut ats = Vec::new();
    for a in args {
        let Some(vt) = vec_ty(fx, fx.monomorphize(a.node.ty(fx.mir, fx.tcx))) else { return false };
        ats.push(vt);
    }
    let (lane, float) = (ats[0].shape.lane_bits(), matches!(kind, Kind::Float | Kind::FloatToInt));
    let ints = rt.shape.is_float() == (kind == Kind::Float)
        && ats.iter().all(|a| a.shape.is_float() == float && a.shape.lane_bits() == lane && a.bytes == ats[0].bytes);
    let ok = ints && rt.count > 1 && ats[0].count > 1 && match kind {
        Kind::Same | Kind::Accum => lane <= max_lane && rt.bytes == ats[0].bytes && rt.shape.lane_bits() == lane && (base.starts_with("sqrdml") <= (lane >= 16)),
        Kind::Narrow => lane <= 2 * max_lane && rt.bytes == 8 && ats[0].bytes == 16 && 2 * rt.shape.lane_bits() == lane,
        Kind::Long => lane <= max_lane && rt.bytes == 16 && ats[0].bytes == 8 && rt.shape.lane_bits() == 2 * lane,
        Kind::Float | Kind::FloatToInt => rt.bytes == ats[0].bytes && rt.shape.lane_bits() == lane,
        Kind::NarrowShift => lane <= 2 * max_lane && rt.bytes == 8 && ats[0].bytes == 16 && 2 * rt.shape.lane_bits() == lane && (1..=(lane / 2) as i64).contains(&amount),
    };
    if !ok { return false; }
    let size = if kind == Kind::Narrow { lane / 2 } else { lane }.trailing_zeros().saturating_sub(3);
    let q = u32::from(matches!(kind, Kind::Same | Kind::Float | Kind::Accum | Kind::FloatToInt) && rt.bytes == 16);
    let word = match kind {
        Kind::Float | Kind::FloatToInt => word | (q << 30) | (u32::from(lane == 64) << 22),
        Kind::NarrowShift => word | ((lane - amount as u32) << 16),
        _ => word | (q << 30) | (size << 22),
    };
    let mut vals: Vec<Value> = args.iter().zip(&ats).map(|(a, &vt)| { let v = codegen_operand(fx, &a.node); load_v(fx, v, vt) }).collect();
    let (fields, types) = match (kind, vals.len()) {
        (Kind::Accum, _) => { vals.rotate_left(1); ("Dnmt", "v128v128v128v128") }
        (_, 2) => ("Dnm", "v128v128v128"),
        _ => ("Dn", "v128v128"),
    };
    let r = fx.lib_call(&format!("__forge_a64_raw_{word:08x}_{fields}_{types}"), &vec![Type::V128; vals.len()], &[Type::V128], &vals)[0];
    store_v(fx, ret, r, rt);
    true
}

/// Vector-instruction lowering of the common `llvm.aarch64.neon.*` families
/// (same contract as [`try_vector_intrinsic`]).
fn try_vector_llvm<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, base: &str, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) -> bool {
    if args.is_empty() {
        return false;
    }
    let arg_ty = |fx: &FunctionCx<'_, '_, 'tcx>, i: usize| fx.monomorphize(args[i].node.ty(fx.mir, fx.tcx));
    let Some(vt) = vec_ty(fx, arg_ty(fx, 0)) else { return false };
    let op = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| codegen_operand(fx, &args[i].node);
    let float = vt.shape.is_float();
    let bop = |kind: &str| -> Option<BinaryOp> {
        Some(match (kind, float) {
            ("umax", false) => BinaryOp::Umax,
            ("smax", false) => BinaryOp::Smax,
            ("umin", false) => BinaryOp::Umin,
            ("smin", false) => BinaryOp::Smin,
            ("add", false) => BinaryOp::Iadd,
            ("fadd", true) => BinaryOp::Fadd,
            ("fmaxnm", true) => BinaryOp::Fmax,
            ("fminnm", true) => BinaryOp::Fmin,
            _ => return None,
        })
    };
    match base {
        // Pairwise: [op(x0,x1), op(x2,x3), .., op(y0,y1), ..] = op(uzp1(x,y), uzp2(x,y)).
        // `fmaxnmp`/`fminnmp` go to `try_native_pairwise`: the instruction
        // quiets a signaling NaN where IR `Fmax`/`Fmin` returns the number.
        "umaxp" | "smaxp" | "uminp" | "sminp" | "addp" | "faddp" if vt.bytes == 16 => {
            let Some(o) = bop(base.trim_end_matches('p')) else { return false };
            let lb = (vt.shape.lane_bits() / 8) as u8;
            let (mut even, mut odd) = ([0u8; 16], [0u8; 16]);
            for i in 0..16u8 {
                let (lane, byte) = (i / lb, i % lb);
                even[i as usize] = 2 * lane * lb + byte;
                odd[i as usize] = (2 * lane + 1) * lb + byte;
            }
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
            let e = fx.bcx.shuffle(a, b, even);
            let o2 = fx.bcx.shuffle(a, b, odd);
            let v = fx.bcx.vbinary(o, vt.shape, e, o2);
            store_v(fx, ret, v, vt);
        }
        // Across-lane min/max (duplicated high half of 8-byte vectors is neutral)
        // and 16-byte add; the result may be a wider integer.
        "umaxv" | "smaxv" | "uminv" | "sminv" | "fmaxnmv" | "fminnmv" | "uaddv" | "saddv" => {
            let kind = match base {
                "uaddv" | "saddv" => "add",
                k => k.trim_end_matches('v'),
            };
            if kind == "add" && vt.bytes != 16 {
                return false;
            }
            let Some(o) = bop(kind) else { return false };
            let BackendRepr::Scalar(s) = ret.layout().backend_repr else { return false };
            let rty = fx.scalar_ty(s);
            let lane = vt.shape.lane_ty();
            if rty.is_float() != float || rty.bits() < lane.bits() {
                return false;
            }
            let x = op(fx, 0);
            let a = load_v(fx, x, vt);
            let mut r = fx.bcx.vreduce(o, vt.shape, a);
            if rty != lane {
                r = fx.bcx.int_cast(r, rty, base.starts_with('s'));
            }
            ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        }
        // Pairwise widening add (`vpaddlq_u8`), onto an accumulator for
        // `uadalp`/`sadalp` (`vpadalq_u16`): in lanes twice as wide, the even
        // narrow lane is the low half and the odd one the high half, so the
        // sum is `(t & low) + (t >> w)` (`ishl` then `sshr` extends the even
        // ones when signed). The aarch64 backend selects that as one
        // `uaddlp`/`saddlp`/`uadalp`/`sadalp`.
        "uaddlp" | "saddlp" | "uadalp" | "sadalp" => {
            let acc = base.ends_with("adalp");
            let src = usize::from(acc);
            let (Some(st), Some(rt)) = (vec_ty(fx, arg_ty(fx, src)), vec_ty(fx, ret.layout().ty)) else { return false };
            if args.len() != src + 1
                || st.shape.is_float()
                || rt.shape.is_float()
                || st.bytes != rt.bytes
                || rt.shape.lane_bits() != 2 * st.shape.lane_bits()
                || (acc && vt != rt)
            {
                return false;
            }
            if st.bytes == 8 {
                // One `uaddlp`/`saddlp` (`uadalp`/`sadalp` on the tied
                // accumulator) on the low 64 bits: no splat of the 8-byte
                // operands, whose scalar registers it reads directly.
                let u = u32::from(base.starts_with('u'));
                let opcode = if acc { 0b00110 } else { 0b00010 };
                let size = st.shape.lane_bits().trailing_zeros() - 3;
                let word = 0x0E20_0800 | (u << 29) | (size << 22) | (opcode << 12);
                let x = op(fx, src);
                let mut vals = vec![load_v(fx, x, st)];
                if acc {
                    let a = op(fx, 0);
                    vals.push(load_v(fx, a, rt));
                }
                let (fields, types) = if acc { ("Dnt", "v128v128v128") } else { ("Dn", "v128v128") };
                let name = format!("__forge_a64_raw_{word:08x}_{fields}_{types}");
                let r = fx.lib_call(&name, &vec![Type::V128; vals.len()], &[Type::V128], &vals)[0];
                store_v(fx, ret, r, rt);
                return true;
            }
            let (shape, w) = (rt.shape, u64::from(st.shape.lane_bits()));
            let lane_mask = |bits: u64| {
                let lb = shape.lane_bits();
                (0..128 / lb).fold(0u128, |a, i| a | u128::from(bits) << (i * lb))
            };
            let x = op(fx, src);
            let t = load_v(fx, x, st);
            let by = fx.bcx.vconst(lane_mask(w));
            let (even, odd) = if base.starts_with('s') {
                let up = fx.bcx.vbinary(BinaryOp::Ishl, shape, t, by);
                (fx.bcx.vbinary(BinaryOp::Sshr, shape, up, by), fx.bcx.vbinary(BinaryOp::Sshr, shape, t, by))
            } else {
                let low = fx.bcx.vconst(lane_mask((1 << w) - 1));
                (fx.bcx.vbinary(BinaryOp::Band, shape, t, low), fx.bcx.vbinary(BinaryOp::Ushr, shape, t, by))
            };
            let mut v = fx.bcx.vbinary(BinaryOp::Iadd, shape, even, odd);
            if acc {
                let a = op(fx, 0);
                let a = load_v(fx, a, rt);
                v = fx.bcx.vbinary(BinaryOp::Iadd, shape, a, v);
            }
            store_v(fx, ret, v, rt);
        }
        "sqdmulh" | "sqrdmulh" if matches!(vt.shape, VecShape::I16x8 | VecShape::I32x4) => {
            let o = if base == "sqdmulh" { BinaryOp::Sqdmulh } else { BinaryOp::Sqrdmulh };
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
            let v = fx.bcx.vbinary(o, vt.shape, a, b);
            store_v(fx, ret, v, vt);
        }
        // Table lookup in 1..=4 16-byte tables: `tblN` zeros out-of-range
        // indices; `tbxN` preserves the first operand's lane. Because
        // `Swizzle` zeros indices >= 16 (unsigned) and `idx - 16*k` (mod 256)
        // falls in 0..16 for at most one `k` in 0..4, OR-ing the per-table
        // lookups is exact for every byte index 0..=255.
        "tbl1" | "tbl2" | "tbl3" | "tbl4" | "tbx1" | "tbx2" | "tbx3" | "tbx4" => {
            let ext = base.starts_with("tbx");
            let n = (base.as_bytes()[3] - b'0') as usize;
            let start = usize::from(ext);
            if args.len() != start + n + 1 {
                return false;
            }
            let Some(it) = vec_ty(fx, arg_ty(fx, start + n)) else { return false };
            let Some(rt) = vec_ty(fx, ret.layout().ty) else { return false };
            if it.shape != VecShape::I8x16 || rt.shape != VecShape::I8x16 || it.bytes != rt.bytes {
                return false;
            }
            if ext && (vt.shape != VecShape::I8x16 || vt.bytes != it.bytes) {
                return false;
            }
            let mut tts = Vec::with_capacity(n);
            for k in 0..n {
                let Some(tt) = vec_ty(fx, arg_ty(fx, start + k)) else { return false };
                if tt.shape != VecShape::I8x16 || tt.bytes != 16 {
                    return false;
                }
                tts.push(tt);
            }
            let def = if ext {
                let d = op(fx, 0);
                Some(load_v(fx, d, vt))
            } else {
                None
            };
            let tables: Vec<Value> = tts.into_iter().enumerate().map(|(k, tt)| {
                let t = op(fx, start + k);
                load_v(fx, t, tt)
            }).collect();
            let idx_op = op(fx, start + n);
            let idx = load_v(fx, idx_op, it);
            let mut acc = fx.bcx.vbinary(BinaryOp::Swizzle, VecShape::I8x16, tables[0], idx);
            for (k, &table) in tables.iter().enumerate().skip(1) {
                let off = fx.bcx.iconst(Type::I8, (16 * k) as i64);
                let off = fx.bcx.splat(VecShape::I8x16, off);
                let shifted = fx.bcx.vbinary(BinaryOp::Isub, VecShape::I8x16, idx, off);
                let part = fx.bcx.vbinary(BinaryOp::Swizzle, VecShape::I8x16, table, shifted);
                acc = fx.bcx.vbinary(BinaryOp::Bor, VecShape::I8x16, acc, part);
            }
            let v = if let Some(def) = def {
                let limit = fx.bcx.iconst(Type::I8, (16 * n) as i64);
                let limit = fx.bcx.splat(VecShape::I8x16, limit);
                let inb = fx.bcx.vicmp(IntCC::Ult, VecShape::I8x16, idx, limit);
                fx.bcx.vselect(inb, acc, def)
            } else {
                acc
            };
            store_v(fx, ret, v, it);
        }
        _ => return false,
    }
    true
}

/// The pairwise NEON operations [`try_vector_llvm`] leaves (those on 8-byte
/// vectors, and `fmaxp`/`fminp`, whose NaN results the lane-wise `fmax`
/// does not give): one `addp`/`smaxp`/.../`fminnmp` through a
/// `__forge_a64_raw_*` call. Returns false (having emitted nothing)
/// otherwise.
fn try_native_pairwise<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, base: &str, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) -> bool {
    // "Three same": 0 Q U 01110 size 1 Rm opcode 1 Rn Rd; for floats bit 23
    // picks min over max and bit 22 is the lane size.
    let (word, float, max_lane) = match base {
        "addp" => (0x0E20_BC00, false, 64),
        "smaxp" => (0x0E20_A400, false, 32),
        "umaxp" => (0x2E20_A400, false, 32),
        "sminp" => (0x0E20_AC00, false, 32),
        "uminp" => (0x2E20_AC00, false, 32),
        "faddp" => (0x2E20_D400, true, 64),
        "fmaxp" => (0x2E20_F400, true, 64),
        "fminp" => (0x2EA0_F400, true, 64),
        "fmaxnmp" => (0x2E20_C400, true, 64),
        "fminnmp" => (0x2EA0_C400, true, 64),
        _ => return false,
    };
    if args.len() != 2 {
        return false;
    }
    let ty = |i: usize| fx.monomorphize(args[i].node.ty(fx.mir, fx.tcx));
    let (Some(vt), Some(vt1), Some(rt)) = (vec_ty(fx, ty(0)), vec_ty(fx, ty(1)), vec_ty(fx, ret.layout().ty)) else {
        return false;
    };
    let lane = vt.shape.lane_bits();
    // No pairwise form takes one lane (`.1d`).
    if vt1 != vt || rt != vt || vt.shape.is_float() != float || lane > max_lane || vt.count < 2 {
        return false;
    }
    let q = u32::from(vt.bytes == 16);
    let size = if float { u32::from(lane == 64) } else { lane.trailing_zeros() - 3 };
    let word = word | (q << 30) | (size << 22);
    let (x, y) = (codegen_operand(fx, &args[0].node), codegen_operand(fx, &args[1].node));
    let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
    let name = format!("__forge_a64_raw_{word:08x}_Dnm_v128v128v128");
    let r = fx.lib_call(&name, &[Type::V128; 2], &[Type::V128], &[a, b])[0];
    store_v(fx, ret, r, rt);
    true
}

/// The structured loads and stores of 2..4 vectors (`vld4q_u8`,
/// `vst3q_f32`, `vld1q_u16_x4`): one `ld2`/`ld3`/`ld4`/`ld1` or
/// `st2`/`st3`/`st4` on consecutive registers, through a
/// `__forge_a64_ldst_<encoding>` call that the aarch64 backend emits as
/// that instruction (with its encoding's register fields zero). Returns
/// false (having emitted nothing) for anything else.
fn try_native_ldst<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, base: &str, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) -> bool {
    // Opcode of "load/store multiple structures": ld4/st4 0000, ld3/st3
    // 0100, ld2/st2 1000; ld1 of 4, 3, 2 registers 0010, 0110, 1010.
    let (load, opcode, n) = match base {
        "ld2" => (true, 0b1000u32, 2usize),
        "ld3" => (true, 0b0100, 3),
        "ld4" => (true, 0b0000, 4),
        "ld1x2" => (true, 0b1010, 2),
        "ld1x3" => (true, 0b0110, 3),
        "ld1x4" => (true, 0b0010, 4),
        "st2" => (false, 0b1000, 2),
        "st3" => (false, 0b0100, 3),
        "st4" => (false, 0b0000, 4),
        _ => return false,
    };
    let ty = |i: usize| fx.monomorphize(args[i].node.ty(fx.mir, fx.tcx));
    let vtys: Vec<Ty<'tcx>> = if load {
        if args.len() != 1 {
            return false;
        }
        let layout = ret.layout();
        if layout.fields.count() != n || layout.ty.is_simd() {
            return false;
        }
        (0..n).map(|k| layout.field(fx, k).ty).collect()
    } else {
        if args.len() != n + 1 {
            return false;
        }
        (0..n).map(ty).collect()
    };
    let Some(vt) = vec_ty(fx, vtys[0]) else { return false };
    if vtys.iter().any(|&t| t != vtys[0]) {
        return false;
    }
    let word = ldst_word(load, opcode, n, vt);
    let addr_arg = if load { 0 } else { n };
    let addr = codegen_operand(fx, &args[addr_arg].node).load_scalar(fx);
    if load {
        emit_ldst_load(fx, word, n, addr, ret, vt);
    } else {
        let vals: Vec<Value> = (0..n).map(|k| {
            let v = codegen_operand(fx, &args[k].node);
            load_v(fx, v, vt)
        }).collect();
        emit_ldst_store(fx, word, vals, addr);
    }
    true
}

/// The "load/store multiple structures" encoding of `n` vectors of `vt`
/// with its register fields zero.
fn ldst_word(load: bool, opcode: u32, n: usize, vt: VecTy) -> u32 {
    let lane = vt.shape.lane_bits();
    let q = vt.bytes == 16;
    // `.1d` (one 64-bit lane) has no de-interleaving form; with one lane
    // there is nothing to de-interleave and `ld1` of the vectors is the same.
    let opcode = if !q && lane == 64 && opcode & 0b0011 == 0 {
        match n {
            2 => 0b1010,
            3 => 0b0110,
            _ => 0b0010,
        }
    } else {
        opcode
    };
    0x0C00_0000 | (u32::from(q) << 30) | (u32::from(load) << 22) | (opcode << 12) | ((lane.trailing_zeros() - 3) << 10)
}

/// Loads `n` vectors with the structured load `word` from `addr` into the
/// fields of `ret`.
fn emit_ldst_load<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, word: u32, n: usize, addr: Value, ret: CPlace<'tcx>, vt: VecTy) {
    let ptr = fx.ptr_ty();
    let rs = fx.lib_call(&format!("__forge_a64_ldst_{word:08x}"), &[ptr], &vec![Type::V128; n], &[addr]);
    // All vectors are in registers before `ret`, which may overlap the
    // source, is written.
    for (k, r) in rs.into_iter().enumerate() {
        let field = ret.place_field(fx, rustc_abi::FieldIdx::from_usize(k));
        store_v(fx, field, r, vt);
    }
}

/// Stores `vals` with the structured store `word` to `addr`.
fn emit_ldst_store(fx: &mut FunctionCx<'_, '_, '_>, word: u32, mut vals: Vec<Value>, addr: Value) {
    let mut params = vec![Type::V128; vals.len()];
    params.push(fx.ptr_ty());
    vals.push(addr);
    fx.lib_call(&format!("__forge_a64_ldst_{word:08x}"), &params, &[], &vals);
}

/// Lowers the stdarch structured loads and stores `vld{2,3,4}{,q}_*` and
/// `vst{2,3,4}{,q}_*` on aarch64 to one `ld2`/`ld3`/`ld4`/`st2`/`st3`/`st4`
/// (`ld1`/`st1` of 2..4 registers for `.1d`). stdarch builds most of them
/// from a wide unaligned read or write plus `simd_shuffle`s of 32 to 64
/// bytes, which would go through the stack lane by lane.
pub(crate) fn codegen_a64_neon_ldst_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    instance: rustc_middle::ty::Instance<'tcx>,
    args: &[Spanned<Operand<'tcx>>],
    ret_place: CPlace<'tcx>,
    exit: crate::abi::CallExit,
) -> bool {
    // The cheap tests first: this runs for every call of an item.
    if !is_aarch64(fx) || !matches!(args.len(), 1 | 2) {
        return false;
    }
    let did = instance.def_id();
    if did.is_local() || fx.tcx.crate_name(did.krate).as_str() != "core" {
        return false;
    }
    let Some(name) = fx.tcx.opt_item_name(did) else { return false };
    let Some((load, n)) = neon_ldst_name(name.as_str()) else { return false };
    let parent = fx.tcx.parent(did);
    let path = fx.tcx.def_path(parent).to_string_no_crate_verbose();
    if path != "::core_arch::arm_shared::neon::generated" && path != "::core_arch::aarch64::neon::generated" {
        return false;
    }
    // ld4/st4 0000, ld3/st3 0100, ld2/st2 1000.
    let opcode = match n {
        2 => 0b1000,
        3 => 0b0100,
        _ => 0b0000,
    };
    let ptr_ty = fx.monomorphize(args[0].node.ty(fx.mir, fx.tcx));
    if !ptr_ty.is_raw_ptr() {
        return false;
    }
    let tuple = if load { ret_place.layout() } else {
        if args.len() != 2 {
            return false;
        }
        fx.layout_of(fx.monomorphize(args[1].node.ty(fx.mir, fx.tcx)))
    };
    if (load && args.len() != 1) || tuple.ty.is_simd() || tuple.fields.count() != n {
        return false;
    }
    let vty = tuple.field(fx, 0).ty;
    let Some(vt) = vec_ty(fx, vty) else { return false };
    if (1..n).any(|k| tuple.field(fx, k).ty != vty) || vt.shape.lane_bits() < 8 {
        return false;
    }
    let word = ldst_word(load, opcode, n, vt);
    let addr = codegen_operand(fx, &args[0].node).load_scalar(fx);
    if load {
        emit_ldst_load(fx, word, n, addr, ret_place, vt);
    } else {
        let t = codegen_operand(fx, &args[1].node);
        let vals: Vec<Value> = (0..n).map(|k| {
            let v = t.value_field(fx, rustc_abi::FieldIdx::from_usize(k));
            load_v(fx, v, vt)
        }).collect();
        emit_ldst_store(fx, word, vals, addr);
    }
    exit.finish(fx);
    true
}

/// `vld4q_u8` is `Some((true, 4))`, `vst2_f32` `Some((false, 2))`: the
/// plain structured loads and stores, not their `_lane`, `_dup` or `_x`
/// forms.
fn neon_ldst_name(name: &str) -> Option<(bool, usize)> {
    let (load, rest) = if let Some(r) = name.strip_prefix("vld") { (true, r) } else { (false, name.strip_prefix("vst")?) };
    let n = match rest.as_bytes().first()? {
        b'2' => 2,
        b'3' => 3,
        b'4' => 4,
        _ => return None,
    };
    let rest = &rest[1..];
    let ty = rest.strip_prefix("q_").or_else(|| rest.strip_prefix('_'))?;
    let bits = ty.strip_prefix(['s', 'u', 'p', 'f'])?;
    matches!(bits, "8" | "16" | "32" | "64").then_some((load, n))
}

fn lane_binop(fx: &mut FunctionCx<'_, '_, '_>, kind: &str, ty: Type, a: Value, b: Value, span: Span) -> Value {
    let op = match (kind, ty.is_float()) {
        ("umax", false) => BinaryOp::Umax,
        ("smax", false) => BinaryOp::Smax,
        ("umin", false) => BinaryOp::Umin,
        ("smin", false) => BinaryOp::Smin,
        ("add" | "uadd" | "sadd", false) => BinaryOp::Iadd,
        ("add" | "fadd", true) => BinaryOp::Fadd,
        ("fmax" | "fmaxnm", true) => BinaryOp::Fmax,
        ("fmin" | "fminnm", true) => BinaryOp::Fmin,
        _ => fx.tcx.dcx().span_fatal(span, format!("unsupported lane operation `{kind}` on {ty}")),
    };
    fx.bcx.binary(op, a, b)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CpuidReg {
    Eax,
    Ebx,
    Ecx,
    Edx,
}

/// Feature group exposed at run time by `codegen_cpuid` and `std_detect`
/// masking. Every group is exposed by default; `FORGE_X86_EXPOSE` (see
/// [`x86_expose`] and `docs/x86-64-cpu-features.md`) narrows them for A/B
/// tests and rollback.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum X86ExposeGroup {
    /// Always exposed (x86-64 baseline + Phase 1).
    Always,
    /// Exposed when AVX (and XSAVE/OSXSAVE) are enabled (on by default).
    /// F16C is here: its `VEX` conversions need the AVX state and nothing
    /// more (rustc's `f16c` implies `avx`), and `std_detect` reports it from
    /// its CPUID bit alone, as `codegen_cpuid` keeps it.
    Avx,
    /// Exposed when AVX2 is enabled (on by default).
    Avx2,
    /// Exposed when FMA is enabled (on by default).
    Fma,
    /// Scalar and 128-bit extensions whose every `core::arch` intrinsic Forge
    /// lowers, and which need no register state beyond SSE: CMPXCHG16B,
    /// MOVBE, RDRAND, RDSEED, ADX, ERMSB and GFNI. On by default;
    /// `FORGE_X86_EXPOSE` without `ext` masks them.
    Ext,
    /// VAES and AVX-VNNI: `VEX.256` extensions (rustc's `vaes` and `avxvnni`
    ExtAvx2,
    /// AVX-512 F/DQ/IFMA/BW/VL (OS-gated by XCR0 in [`build_masked_cpuid`]).
    Avx512,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct X86Expose { avx: bool, avx2: bool, fma: bool, avx512: bool, ext: bool }

impl X86Expose {
    const PHASE1: Self = Self { avx: false, avx2: false, fma: false, avx512: false, ext: false };
    const DEFAULT: Self = Self { avx: true, avx2: true, fma: true, avx512: true, ext: true };

    fn parse(raw: &str) -> Self {
        let mut out = Self::PHASE1;
        for token in raw.split(',').map(str::trim) {
            if token.eq_ignore_ascii_case("avx") { out.avx = true; }
            else if token.eq_ignore_ascii_case("avx2") { out.avx = true; out.avx2 = true; }
            else if token.eq_ignore_ascii_case("fma") { out.avx = true; out.fma = true; }
            else if token.eq_ignore_ascii_case("avx512") { out.avx = true; out.avx2 = true; out.fma = true; out.avx512 = true; }
            else if token.eq_ignore_ascii_case("ext") { out.ext = true; }
        }
        out
    }

    const fn includes(self, group: X86ExposeGroup) -> bool {
        match group {
            X86ExposeGroup::Always => true,
            X86ExposeGroup::Avx => self.avx,
            X86ExposeGroup::Avx2 => self.avx2,
            X86ExposeGroup::Fma => self.fma,
            X86ExposeGroup::Ext => self.ext,
            X86ExposeGroup::ExtAvx2 => self.ext && self.avx2,
            X86ExposeGroup::Avx512 => self.avx512,
        }
    }
}

/// Runtime CPUID exposure policy (`FORGE_X86_EXPOSE`: comma-separated `avx`, `avx2`, `fma`, `avx512`, `ext`, or `none`).
fn x86_expose() -> X86Expose {
    static EXPOSE: std::sync::OnceLock<X86Expose> = std::sync::OnceLock::new();
    *EXPOSE.get_or_init(|| std::env::var("FORGE_X86_EXPOSE").map(|v| X86Expose::parse(&v)).unwrap_or(X86Expose::DEFAULT))
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct X86KeptFeature { leaf: u32, subleaf: u32, reg: CpuidReg, bit: u8, feature: Option<&'static str>, group: X86ExposeGroup }

const fn kept(leaf: u32, subleaf: u32, reg: CpuidReg, bit: u8, feature: Option<&'static str>, group: X86ExposeGroup) -> X86KeptFeature {
    X86KeptFeature { leaf, subleaf, reg, bit, feature, group }
}

/// Single source of truth for x86-64 CPUID keep bitmasks and `std_detect` feature masking.
const X86_KEPT: &[X86KeptFeature] = &[
    // Leaf 1 EDX (x86-64 baseline)
    kept(1, 0, CpuidReg::Edx, 4, Some("tsc"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Edx, 23, Some("mmx"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Edx, 24, Some("fxsr"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Edx, 25, Some("sse"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Edx, 26, Some("sse2"), X86ExposeGroup::Always),
    // Leaf 1 ECX, Leaf 7.0 EBX, Leaf 0x8000_0001 ECX (Phase 1)
    kept(1, 0, CpuidReg::Ecx, 0, Some("sse3"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Ecx, 1, Some("pclmulqdq"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Ecx, 9, Some("ssse3"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Ecx, 19, Some("sse4_1"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Ecx, 20, Some("sse4_2"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Ecx, 23, Some("popcnt"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Ecx, 25, Some("aes"), X86ExposeGroup::Always),
    kept(7, 0, CpuidReg::Ebx, 3, Some("bmi1"), X86ExposeGroup::Always),
    kept(7, 0, CpuidReg::Ebx, 8, Some("bmi2"), X86ExposeGroup::Always),
    kept(7, 0, CpuidReg::Ebx, 29, Some("sha"), X86ExposeGroup::Always),
    kept(0x8000_0001, 0, CpuidReg::Ecx, 5, Some("lzcnt"), X86ExposeGroup::Always),
    // Phase 2: AVX, AVX2, FMA, XSAVE/OSXSAVE, VPCLMULQDQ, F16C
    kept(1, 0, CpuidReg::Ecx, 12, Some("fma"), X86ExposeGroup::Fma),
    kept(1, 0, CpuidReg::Ecx, 26, Some("xsave"), X86ExposeGroup::Avx),
    kept(1, 0, CpuidReg::Ecx, 27, None, X86ExposeGroup::Avx), // osxsave
    kept(1, 0, CpuidReg::Ecx, 28, Some("avx"), X86ExposeGroup::Avx),
    kept(0x0d, 1, CpuidReg::Eax, 0, Some("xsaveopt"), X86ExposeGroup::Avx),
    kept(0x0d, 1, CpuidReg::Eax, 1, Some("xsavec"), X86ExposeGroup::Avx),
    kept(0x0d, 1, CpuidReg::Eax, 3, Some("xsaves"), X86ExposeGroup::Avx),
    kept(7, 0, CpuidReg::Ebx, 5, Some("avx2"), X86ExposeGroup::Avx2),
    kept(7, 0, CpuidReg::Ecx, 10, Some("vpclmulqdq"), X86ExposeGroup::Avx),
    kept(1, 0, CpuidReg::Ecx, 29, Some("f16c"), X86ExposeGroup::Avx),
    // Extensions
    kept(1, 0, CpuidReg::Ecx, 13, Some("cmpxchg16b"), X86ExposeGroup::Ext),
    kept(1, 0, CpuidReg::Ecx, 22, Some("movbe"), X86ExposeGroup::Ext),
    kept(1, 0, CpuidReg::Ecx, 30, Some("rdrand"), X86ExposeGroup::Ext),
    kept(7, 0, CpuidReg::Ebx, 9, Some("ermsb"), X86ExposeGroup::Ext),
    kept(7, 0, CpuidReg::Ebx, 18, Some("rdseed"), X86ExposeGroup::Ext),
    kept(7, 0, CpuidReg::Ebx, 19, Some("adx"), X86ExposeGroup::Ext),
    kept(7, 0, CpuidReg::Ecx, 8, Some("gfni"), X86ExposeGroup::Ext),
    kept(7, 0, CpuidReg::Ecx, 9, Some("vaes"), X86ExposeGroup::ExtAvx2),
    kept(7, 1, CpuidReg::Eax, 4, Some("avxvnni"), X86ExposeGroup::ExtAvx2),
    // AVX-512 F/DQ/IFMA/BW/VL (OS-gated by XCR0 in `build_masked_cpuid`)
    kept(7, 0, CpuidReg::Ebx, 16, Some("avx512f"), X86ExposeGroup::Avx512),
    kept(7, 0, CpuidReg::Ebx, 17, Some("avx512dq"), X86ExposeGroup::Avx512),
    kept(7, 0, CpuidReg::Ebx, 21, Some("avx512ifma"), X86ExposeGroup::Avx512),
    kept(7, 0, CpuidReg::Ebx, 30, Some("avx512bw"), X86ExposeGroup::Avx512),
    kept(7, 0, CpuidReg::Ebx, 31, Some("avx512vl"), X86ExposeGroup::Avx512),
];

const fn x86_cpuid_keep_mask_for(leaf: u32, subleaf: u32, reg: CpuidReg, expose: X86Expose) -> u32 {
    let (mut mask, mut i) = (0u32, 0);
    while i < X86_KEPT.len() {
        let e = X86_KEPT[i];
        if e.leaf == leaf && e.subleaf == subleaf && e.reg as u8 == reg as u8 && expose.includes(e.group) {
            mask |= 1u32 << e.bit;
        }
        i += 1;
    }
    mask
}

/// Lowers `cpuid` inline asm (`__cpuid_count` or `mov r, rbx; cpuid; xchg r, rbx`),
/// masking feature bits to [`X86_KEPT`] and OS-gating AVX-512 on `XCR0 & 0xE6`.
pub(crate) fn codegen_cpuid<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, code: &str, operands: &[mir::InlineAsmOperand<'tcx>]) -> bool {
    use mir::InlineAsmOperand as Op;
    use rustc_target::asm::{InlineAsmReg, InlineAsmRegOrRegClass, X86InlineAsmReg};
    let index = |reg: &InlineAsmRegOrRegClass| match reg {
        InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::ax)) => Some(0),
        InlineAsmRegOrRegClass::RegClass(_) => Some(1),
        InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::cx)) => Some(2),
        InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::dx)) => Some(3),
        InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(r)) if cpuid_saves_rbx_in(code, r.name()) => Some(1),
        _ => None,
    };
    let (mut ins, mut outs): ([Option<&Operand<'tcx>>; 4], [Option<mir::Place<'tcx>>; 4]) = ([None; 4], [None; 4]);
    for op in operands {
        let (reg, input, output) = match op {
            Op::In { reg, value } => (reg, Some(value), None),
            Op::Out { reg, place, .. } => (reg, None, *place),
            Op::InOut { reg, in_value, out_place, .. } => (reg, Some(in_value), *out_place),
            _ => return false,
        };
        let Some(k) = index(reg) else { return false };
        if (input.is_some() && ins[k].is_some()) || (output.is_some() && outs[k].is_some()) { return false; }
        ins[k] = input.or(ins[k]);
        outs[k] = output.or(outs[k]);
    }
    let [Some(leaf), None, Some(sub), None] = ins else { return false };
    let is_u32 = |fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>| fx.layout_of(fx.monomorphize(ty)).size.bytes() == 4;
    if !is_u32(fx, leaf.ty(fx.mir, fx.tcx)) || !is_u32(fx, sub.ty(fx.mir, fx.tcx))
        || outs.iter().flatten().any(|p| !is_u32(fx, p.ty(fx.mir, fx.tcx).ty)) { return false; }
    let (leaf, sub) = (codegen_operand(fx, leaf).load_scalar(fx), codegen_operand(fx, sub).load_scalar(fx));
    let expose = x86_expose();
    let cpuid = fx.mcx.lib_func("__forge_x86_cpuid", &[Type::I32, Type::I32], &[Type::I64, Type::I64]);
    let xgetbv = expose.avx512.then(|| fx.mcx.lib_func("__forge_x86_xgetbv", &[Type::I32], &[Type::I64]));
    for (v, place) in build_masked_cpuid(&mut fx.bcx, cpuid, xgetbv, leaf, sub, expose).into_iter().zip(outs) {
        if let Some(place) = place {
            let p = crate::base::codegen_place(fx, place);
            p.write_cvalue(fx, CValue::by_val(v, p.layout()));
        }
    }
    true
}

fn cpuid_saves_rbx_in(code: &str, reg: &str) -> bool {
    let r64 = match reg {
        "si" => "rsi", "di" => "rdi",
        "r8" | "r9" | "r10" | "r11" | "r12" | "r13" | "r14" | "r15" => reg,
        _ => return false,
    };
    let Some(rest) = code.strip_prefix("mov").and_then(|c| c.strip_prefix(r64)).and_then(|c| c.strip_prefix(",rbxcpuidxchg")) else { return false };
    rest.strip_suffix(",rbx") == Some(r64) || rest.strip_prefix("rbx,") == Some(r64)
}

/// XCR0 bits required for AVX-512: SSE, AVX, opmasks, upper ZMM0..15, ZMM16..31.
const XCR0_AVX512: i64 = 0xE6;

/// Masked `cpuid(leaf, sub)` with conditional OSXSAVE/`xgetbv(0)` gating for AVX-512 bits.
fn build_masked_cpuid(
    b: &mut forge_ir::builder::FunctionBuilder<'_>,
    cpuid: forge_ir::FuncId,
    xgetbv: Option<forge_ir::FuncId>,
    leaf: Value,
    sub: Value,
    expose: X86Expose,
) -> [Value; 4] {
    const REGS: [CpuidReg; 4] = [CpuidReg::Eax, CpuidReg::Ebx, CpuidReg::Ecx, CpuidReg::Edx];
    let call = b.call(cpuid, &[leaf, sub], &[Type::I64, Type::I64]);
    let r: Vec<Value> = b.func.inst_results(call).collect();
    let k32 = b.iconst(Type::I64, 32);
    let (hi0, hi1) = (b.ushr(r[0], k32), b.ushr(r[1], k32));
    let [eax, ebx, ecx, edx] = [r[0], hi0, r[1], hi1].map(|v| b.int_cast(v, Type::I32, false));
    let (is1, is7, isx) = (b.icmp_imm(IntCC::Eq, leaf, 1), b.icmp_imm(IntCC::Eq, leaf, 7), b.icmp_imm(IntCC::Eq, leaf, 0x8000_0001));
    let (is_sub0, is_sub1) = (b.icmp_imm(IntCC::Eq, sub, 0), b.icmp_imm(IntCC::Eq, sub, 1));
    let (is7_sub0, is7_sub1) = (b.band(is7, is_sub0), b.band(is7, is_sub1));
    let without = X86Expose { avx512: false, ..expose };
    let gated: Vec<_> = [(is1, 1, 0), (is7_sub0, 7, 0), (is7_sub1, 7, 1), (isx, 0x8000_0001, 0)].into_iter()
        .filter(|&(_, l, s)| REGS.iter().any(|&reg| x86_cpuid_keep_mask_for(l, s, reg, expose) != x86_cpuid_keep_mask_for(l, s, reg, without)))
        .map(|(is, ..)| is).collect();
    let os_avx512 = match xgetbv {
        Some(xgetbv) if expose.avx512 && !gated.is_empty() => {
            let (gate, read, join) = (b.create_block(), b.create_block(), b.create_block());
            let ok = b.append_block_param(join, Type::I8);
            let need = gated[1..].iter().fold(gated[0], |acc, &is| b.bor(acc, is));
            let no = b.iconst(Type::I8, 0);
            b.brif(need, gate, &[], join, &[no]);
            b.seal_block(gate); b.switch_to_block(gate);
            let (one, zero) = (b.iconst(Type::I32, 1), b.iconst(Type::I32, 0));
            let c1 = b.call(cpuid, &[one, zero], &[Type::I64, Type::I64]);
            let ecx1 = b.func.result(c1, 1);
            let osxsave = b.band_imm(ecx1, 1 << 27);
            let osxsave = b.icmp_imm(IntCC::Ne, osxsave, 0);
            let no = b.iconst(Type::I8, 0);
            b.brif(osxsave, read, &[], join, &[no]);
            b.seal_block(read); b.switch_to_block(read);
            let x = b.call(xgetbv, &[zero], &[Type::I64]);
            let xcr0 = b.func.result(x, 0);
            let state = b.band_imm(xcr0, XCR0_AVX512);
            let saved = b.icmp_imm(IntCC::Eq, state, XCR0_AVX512);
            b.jump(join, &[saved]);
            b.seal_block(join); b.switch_to_block(join);
            Some(ok)
        }
        _ => None,
    };
    let keep = |b: &mut forge_ir::builder::FunctionBuilder<'_>, v: Value, leaf: u32, subleaf: u32, reg: CpuidReg| {
        let (mask, without_mask) = (x86_cpuid_keep_mask_for(leaf, subleaf, reg, expose), x86_cpuid_keep_mask_for(leaf, subleaf, reg, without));
        let with_mask = b.band_imm(v, i64::from(mask));
        match os_avx512 {
            Some(ok) if mask != without_mask => {
                let wo = b.band_imm(v, i64::from(without_mask));
                b.select(ok, with_mask, wo)
            }
            _ => with_mask,
        }
    };
    let (leaf1_ecx, ext1_ecx) = (keep(b, ecx, 1, 0, CpuidReg::Ecx), keep(b, ecx, 0x8000_0001, 0, CpuidReg::Ecx));
    let (leaf7_sub0_ebx, leaf7_sub0_ecx) = (keep(b, ebx, 7, 0, CpuidReg::Ebx), keep(b, ecx, 7, 0, CpuidReg::Ecx));
    let [leaf7_sub1_eax, leaf7_sub1_ebx, leaf7_sub1_ecx, leaf7_sub1_edx] =
        [(eax, CpuidReg::Eax), (ebx, CpuidReg::Ebx), (ecx, CpuidReg::Ecx), (edx, CpuidReg::Edx)].map(|(v, r)| keep(b, v, 7, 1, r));
    let zero = b.iconst(Type::I32, 0);
    let leaf7_sub0_eax = if REGS.iter().any(|&reg| x86_cpuid_keep_mask_for(7, 1, reg, expose) != 0) {
        let one = b.iconst(Type::I32, 1);
        let more = b.icmp_imm(IntCC::Ugt, eax, 1);
        b.select(more, one, eax)
    } else { zero };
    let ecx = b.select(is7, zero, ecx);
    let ecx = b.select(is7_sub1, leaf7_sub1_ecx, ecx);
    let ecx = b.select(is7_sub0, leaf7_sub0_ecx, ecx);
    let ecx = b.select(isx, ext1_ecx, ecx);
    let ecx = b.select(is1, leaf1_ecx, ecx);
    let eax = b.select(is7, zero, eax);
    let eax = b.select(is7_sub1, leaf7_sub1_eax, eax);
    let eax = b.select(is7_sub0, leaf7_sub0_eax, eax);
    let ebx = b.select(is7, zero, ebx);
    let ebx = b.select(is7_sub1, leaf7_sub1_ebx, ebx);
    let ebx = b.select(is7_sub0, leaf7_sub0_ebx, ebx);
    let edx = b.select(is7, zero, edx);
    let edx = b.select(is7_sub1, leaf7_sub1_edx, edx);
    [eax, ebx, ecx, edx]
}

/// Lowers inline `asm!("xgetbv", ...)` directly to `__forge_x86_xgetbv`.
pub(crate) fn codegen_xgetbv<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, operands: &[mir::InlineAsmOperand<'tcx>]) -> bool {
    use mir::InlineAsmOperand as Op;
    use rustc_target::asm::{InlineAsmReg, InlineAsmRegOrRegClass, X86InlineAsmReg};
    let (mut in_ecx, mut out_eax, mut out_edx, mut out_ecx) = (None, None, None, None);
    for op in operands {
        match op {
            Op::In { reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::cx)), value } if in_ecx.is_none() => in_ecx = Some(value),
            Op::InOut { reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::cx)), in_value, out_place, .. } if in_ecx.is_none() && out_ecx.is_none() => {
                in_ecx = Some(in_value); out_ecx = *out_place;
            }
            Op::Out { reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::ax)), place, .. } if out_eax.is_none() => out_eax = Some(*place),
            Op::Out { reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::dx)), place, .. } if out_edx.is_none() => out_edx = Some(*place),
            _ => return false,
        }
    }
    let Some(xcr_op) = in_ecx else { return false };
    let is_u32_or_u64 = |fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>| matches!(fx.layout_of(fx.monomorphize(ty)).size.bytes(), 4 | 8);
    if !is_u32_or_u64(fx, xcr_op.ty(fx.mir, fx.tcx))
        || out_eax.flatten().is_some_and(|p| !is_u32_or_u64(fx, p.ty(fx.mir, fx.tcx).ty))
        || out_edx.flatten().is_some_and(|p| !is_u32_or_u64(fx, p.ty(fx.mir, fx.tcx).ty))
        || out_ecx.is_some_and(|p| !is_u32_or_u64(fx, p.ty(fx.mir, fx.tcx).ty)) { return false; }
    let xcr_val = codegen_operand(fx, xcr_op);
    let xcr_raw = xcr_val.load_scalar(fx);
    let xcr = if fx.bcx.ty(xcr_raw) == Type::I32 { xcr_raw } else { fx.bcx.int_cast(xcr_raw, Type::I32, false) };
    let r = fx.lib_call("__forge_x86_xgetbv", &[Type::I32], &[Type::I64], &[xcr])[0];
    let write_u32 = |fx: &mut FunctionCx<'_, '_, 'tcx>, place: mir::Place<'tcx>, v32: Value| {
        let p = crate::base::codegen_place(fx, place);
        let v = if p.layout().size.bytes() == 8 { fx.bcx.int_cast(v32, Type::I64, false) } else { v32 };
        p.write_cvalue(fx, CValue::by_val(v, p.layout()));
    };
    if let Some(place) = out_eax.flatten() {
        let lo = fx.bcx.int_cast(r, Type::I32, false);
        write_u32(fx, place, lo);
    }
    if let Some(place) = out_edx.flatten() {
        let k32 = fx.bcx.iconst(Type::I64, 32);
        let hi64 = fx.bcx.ushr(r, k32);
        let hi = fx.bcx.int_cast(hi64, Type::I32, false);
        write_u32(fx, place, hi);
    }
    if let Some(place) = out_ecx {
        let p = crate::base::codegen_place(fx, place);
        p.write_cvalue(fx, xcr_val);
    }
    true
}

/// Calls an assembled one-instruction helper `__forge_sys_<name>` so the real
/// instruction (with its side effects) runs. `ops` is Intel syntax; `{p}` and
/// `{q}` are the first and second argument registers of the host ABI. Results
/// come back in `rax`.
fn x86_sys_call(fx: &mut FunctionCx<'_, '_, '_>, name: &str, ops: &str, args: &[Value], returns: &[Type]) -> Option<Value> {
    let sym = format!("__forge_sys_{name}");
    if !fx.mcx.asm.iter().any(|(n, _)| *n == sym) {
        let win64 = crate::is_win64(&fx.tcx.sess.target);
        let (p, start, end) = if win64 {
            ("rcx", "\t.seh_endprologue\n", "")
        } else {
            ("rdi", "\t.cfi_startproc\n", "\t.cfi_endproc\n")
        };
        let q = if win64 { "rdx" } else { "rsi" };
        let ops = ops.replace("{p}", p).replace("{q}", q);
        let w = format!("\t.intel_syntax noprefix\n{start}{ops}\tret\n{end}\t.att_syntax prefix\n");
        let text = if win64 {
            format!("\t.section .text${sym},\"xr\"\n\t.linkonce discard\n\t.globl {sym}\n\t.p2align 4\n\t.seh_proc {sym}\n{sym}:\n{w}\n\t.seh_endproc\n")
        } else if fx.tcx.sess.target.is_like_darwin {
            format!("\t.section __TEXT,__text,regular,pure_instructions\n\t.globl _{sym}\n\t.private_extern _{sym}\n\t.weak_definition _{sym}\n\t.p2align 4\n_{sym}:\n{w}")
        } else {
            format!("\t.section .text.{sym},\"axG\",@progbits,{sym},comdat\n\t.weak {sym}\n\t.hidden {sym}\n\t.type {sym},@function\n\t.p2align 4\n{sym}:\n{w}\t.size {sym}, .-{sym}\n")
        };
        fx.mcx.asm.push((sym.clone(), text));
    }
    let params = vec![Type::PTR; args.len()];
    fx.lib_call(&sym, &params, returns, args).first().copied()
}

fn x86_cpuid_kept_feature_with(name: &str, expose: X86Expose) -> bool {
    X86_KEPT.iter().any(|entry| expose.includes(entry.group) && entry.feature == Some(name))
}

fn x86_cpuid_kept_feature(name: &str) -> bool {
    x86_cpuid_kept_feature_with(name, x86_expose())
}

fn x86_std_detect_kept_mask<'tcx>(tcx: rustc_middle::ty::TyCtxt<'tcx>, detect_mod: rustc_hir::def_id::DefId) -> Option<u128> {
    let feature_did = tcx
        .module_children(detect_mod)
        .iter()
        .find(|child| child.ident.as_str() == "Feature")
        .and_then(|child| child.res.opt_def_id())?;
    let adt = tcx.adt_def(feature_did);
    let mut mask = 0u128;
    for (vid, variant) in adt.variants().iter_enumerated() {
        if x86_cpuid_kept_feature(variant.name.as_str()) {
            let bit = adt.discriminant_for_variant(tcx, vid).val as u32;
            if bit < 128 {
                mask |= 1u128 << bit;
            }
        }
    }
    Some(mask)
}

/// Lowers `core::core_arch::simd::{simd_imin,simd_imax}` directly in AVX2
/// callers so `_mm256_{min,max}_ep{i,u}{8,16,32}` emit native `vpmin*`/`vpmax*`
/// instead of calling a non-AVX2 monomorphized helper.
pub(crate) fn codegen_x86_avx2_helper_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    instance: rustc_middle::ty::Instance<'tcx>,
    args: &[Spanned<Operand<'tcx>>],
    ret_place: CPlace<'tcx>,
    exit: crate::abi::CallExit,
) -> bool {
    // The cheap tests first: this runs for every call of an item, and the
    // target features of the caller are a list of interned names to read.
    if args.len() != 2 {
        return false;
    }
    let did = instance.def_id();
    if did.is_local() || fx.tcx.crate_name(did.krate).as_str() != "core" {
        return false;
    }
    let Some(name) = fx.tcx.opt_item_name(did) else { return false };
    let is_min = match name.as_str() {
        "simd_imin" => true,
        "simd_imax" => false,
        _ => return false,
    };
    if !(v256_avx2_enabled(fx) || v512_enabled(fx)) {
        return false;
    }
    let parent = fx.tcx.parent(did);
    if fx.tcx.def_path(parent).to_string_no_crate_verbose() != "::core_arch::simd" {
        return false;
    }
    let ret_ty = ret_place.layout().ty;
    let v512 = v512_enabled(fx).then(|| vreg_ty(fx, ret_ty, 512)).flatten();
    let Some(vt) = v512.or_else(|| v256_avx2_enabled(fx).then(|| vreg_ty(fx, ret_ty, 256)).flatten()) else {
        return false;
    };
    if vt.shape.is_float()
        || fx.monomorphize(args[0].node.ty(fx.mir, fx.tcx)) != ret_ty
        || fx.monomorphize(args[1].node.ty(fx.mir, fx.tcx)) != ret_ty
    {
        return false;
    }
    let (x, y) = (codegen_operand(fx, &args[0].node), codegen_operand(fx, &args[1].node));
    let reg_ty = if v512.is_some() { Type::V512 } else { Type::V256 };
    let (a, b) = (load_vreg(fx, x, reg_ty), load_vreg(fx, y, reg_ty));
    let r = if v512.is_some() || matches!(vt.shape, VecShape::I8x32 | VecShape::I16x16 | VecShape::I32x8) {
        let op = match (is_min, vt.signed) {
            (true, true) => BinaryOp::Smin,
            (true, false) => BinaryOp::Umin,
            (false, true) => BinaryOp::Smax,
            (false, false) => BinaryOp::Umax,
        };
        fx.bcx.vbinary(op, vt.shape, a, b)
    } else {
        let cc = match (is_min, vt.signed) {
            (true, true) => IntCC::Slt,
            (true, false) => IntCC::Ult,
            (false, true) => IntCC::Sgt,
            (false, false) => IntCC::Ugt,
        };
        let m = fx.bcx.vicmp(cc, vt.shape, a, b);
        fx.bcx.vselect(m, a, b)
    };
    store_vreg(fx, ret_place, r);
    exit.finish(fx);
    true
}

/// Masks `std::is_x86_feature_detected!` against prebuilt `libstd` so runtime dispatch matches `codegen_cpuid`.
pub(crate) fn codegen_x86_std_detect_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    instance: rustc_middle::ty::Instance<'tcx>,
    args: &[Spanned<Operand<'tcx>>],
    ret_place: CPlace<'tcx>,
    exit: crate::abi::CallExit,
) -> bool {
    if fx.tcx.sess.target.arch != rustc_target::spec::Arch::X86_64 {
        return false;
    }
    let did = instance.def_id();
    if did.is_local() || fx.tcx.crate_name(did.krate).as_str() != "std_detect" {
        return false;
    }
    let finish_false = |fx: &mut FunctionCx<'_, '_, 'tcx>| {
        let z = fx.bcx.iconst(Type::I8, 0);
        ret_place.write_cvalue(fx, CValue::by_val(z, ret_place.layout()));
        exit.finish(fx);
    };
    let parent = fx.tcx.parent(did);
    let parent_path = fx.tcx.def_path(parent).to_string_no_crate_verbose();
    if parent_path == "::detect::arch::x86::__is_feature_detected" {
        if !x86_cpuid_kept_feature(fx.tcx.item_name(did).as_str()) {
            finish_false(fx);
            return true;
        }
        return false;
    }
    let Some(name) = fx.tcx.opt_item_name(did) else { return false };
    let detect_mod = match (parent_path.as_str(), name.as_str()) {
        ("::detect::cache", "test") => fx.tcx.parent(parent),
        ("::detect", "check_for") => parent,
        _ => return false,
    };
    if args.len() != 1 {
        return false;
    }
    let mask = *fx.mcx.x86_detect_kept_mask.get_or_insert_with(|| x86_std_detect_kept_mask(fx.tcx, detect_mod));
    let Some(mask) = mask else { return false };
    let raw = codegen_operand(fx, &args[0].node).load_scalar(fx);
    if let Some(k) = const_int_operand(fx.bcx.func, raw) {
        let bit = if fx.bcx.ty(raw) == Type::I8 { u64::from(k as u8) } else { u64::from(k as u32) };
        if bit >= 128 || (mask & (1u128 << bit)) == 0 {
            finish_false(fx);
            return true;
        }
        return false;
    }
    let bit32 = if fx.bcx.ty(raw) == Type::I32 { raw } else { fx.bcx.int_cast(raw, Type::I32, false) };
    let in_lo = fx.bcx.icmp_imm(IntCC::Ult, bit32, 64);
    let in_hi_lo = fx.bcx.icmp_imm(IntCC::Uge, bit32, 64);
    let in_hi_hi = fx.bcx.icmp_imm(IntCC::Ult, bit32, 128);
    let in_hi = fx.bcx.band(in_hi_lo, in_hi_hi);
    let sh_lo = fx.bcx.int_cast(bit32, Type::I64, false);
    let c64 = fx.bcx.iconst(Type::I64, 64);
    let sh_hi = fx.bcx.isub(sh_lo, c64);
    let lo = fx.bcx.iconst(Type::I64, mask as u64 as i64);
    let hi = fx.bcx.iconst(Type::I64, (mask >> 64) as u64 as i64);
    let lo_shifted = fx.bcx.ushr(lo, sh_lo);
    let hi_shifted = fx.bcx.ushr(hi, sh_hi);
    let lo_bit = fx.bcx.band_imm(lo_shifted, 1);
    let hi_bit = fx.bcx.band_imm(hi_shifted, 1);
    let zero64 = fx.bcx.iconst(Type::I64, 0);
    let sel_hi = fx.bcx.select(in_hi, hi_bit, zero64);
    let kept = fx.bcx.select(in_lo, lo_bit, sel_hi);
    let allowed = fx.bcx.icmp_imm(IntCC::Ne, kept, 0);
    let call_block = fx.bcx.create_block();
    let false_block = fx.bcx.create_block();
    fx.bcx.brif(allowed, call_block, &[], false_block, &[]);
    fx.bcx.seal_block(false_block);
    fx.bcx.switch_to_block(false_block);
    finish_false(fx);
    fx.bcx.seal_block(call_block);
    fx.bcx.switch_to_block(call_block);
    false
}

const GF2P8_LOW_BITS: i64 = 0x0101_0101_0101_0101;

fn gf2p8_shr(fx: &mut FunctionCx<'_, '_, '_>, v: Value, n: i64) -> Value {
    let n = fx.bcx.iconst(Type::I64, n);
    fx.bcx.ushr(v, n)
}

fn gf2p8_shl(fx: &mut FunctionCx<'_, '_, '_>, v: Value, n: i64) -> Value {
    let n = fx.bcx.iconst(Type::I64, n);
    fx.bcx.ishl(v, n)
}

/// The multiplicative inverses in GF(2^8) modulo x^8 + x^4 + x^3 + x + 1,
/// with 0 mapped to 0.
fn gf2p8_inverses() -> [u8; 256] {
    let mul = |mut a: u8, mut b: u8| {
        let mut r = 0;
        while b != 0 {
            if b & 1 != 0 {
                r ^= a;
            }
            a = (a << 1) ^ if a & 0x80 != 0 { 0x1b } else { 0 };
            b >>= 1;
        }
        r
    };
    let mut inv = [0u8; 256];
    for a in 1..=255u8 {
        inv[a as usize] = (1..=255u8).find(|&b| mul(a, b) == 1).unwrap();
    }
    inv
}

/// GF(2^8) products of the eight bytes of `a` and `b`.
fn gf2p8_mul(fx: &mut FunctionCx<'_, '_, '_>, mut a: Value, b: Value) -> Value {
    let mut acc = fx.bcx.iconst(Type::I64, 0);
    for i in 0..8 {
        let bits = gf2p8_shr(fx, b, i);
        let bits = fx.bcx.band_imm(bits, GF2P8_LOW_BITS);
        let mask = fx.bcx.imul_imm(bits, 0xff);
        let term = fx.bcx.band(a, mask);
        acc = fx.bcx.bxor(acc, term);
        if i < 7 {
            // a *= x, reducing the bytes that overflow.
            let high = fx.bcx.band_imm(a, 0x8080_8080_8080_8080u64 as i64);
            let low = fx.bcx.band_imm(a, 0x7f7f_7f7f_7f7f_7f7f);
            let low = gf2p8_shl(fx, low, 1);
            let carry = gf2p8_shr(fx, high, 7);
            let reduce = fx.bcx.imul_imm(carry, 0x1b);
            a = fx.bcx.bxor(low, reduce);
        }
    }
    acc
}

/// The affine transform of the eight bytes of `x` by the bit matrix `m`:
/// bit `i` of a result byte is the parity of `x & m.byte[7 - i]`, XOR bit
/// `i` of `imm` (already copied into every byte).
fn gf2p8_affine(fx: &mut FunctionCx<'_, '_, '_>, x: Value, m: Value, imm: Value) -> Value {
    let mut acc = imm;
    for i in 0..8 {
        let row = gf2p8_shr(fx, m, 8 * (7 - i));
        let row = fx.bcx.band_imm(row, 0xff);
        let row = fx.bcx.imul_imm(row, GF2P8_LOW_BITS);
        let mut t = fx.bcx.band(x, row);
        for s in [4, 2, 1] {
            let folded = gf2p8_shr(fx, t, s);
            t = fx.bcx.bxor(t, folded);
        }
        let parity = fx.bcx.band_imm(t, GF2P8_LOW_BITS);
        let bit = gf2p8_shl(fx, parity, i);
        acc = fx.bcx.bxor(acc, bit);
    }
    acc
}

/// GFNI (`vgf2p8mulb`, `vgf2p8affineqb` and `vgf2p8affineinvqb` of every
/// width): each 64-bit lane is computed eight bytes at a time.
/// The GFNI intrinsics [`codegen_x86_gfni`] lowers (all of them).
fn x86_gfni_form(rest: &str) -> bool {
    let Some((op, width)) = rest.split_once('.') else { return false };
    matches!(op, "vgf2p8mulb" | "vgf2p8affineqb" | "vgf2p8affineinvqb") && matches!(width, "128" | "256" | "512")
}

fn codegen_x86_gfni<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    rest: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) -> bool {
    enum GfniOp {
        Mul,
        Affine { inverse: bool },
    }
    if !x86_gfni_form(rest) {
        return false;
    }
    let op = if rest.starts_with("vgf2p8mulb.") {
        GfniOp::Mul
    } else {
        GfniOp::Affine { inverse: rest.starts_with("vgf2p8affineinvqb.") }
    };
    let (x, y) = (codegen_operand(fx, &args[0].node), codegen_operand(fx, &args[1].node));
    let (px, py) = (mem(fx, x), mem(fx, y));
    let imm = match op {
        GfniOp::Mul => None,
        GfniOp::Affine { .. } => {
            let imm = codegen_operand(fx, &args[2].node).load_scalar(fx);
            let imm = fx.bcx.int_cast(imm, Type::I64, false);
            let imm = fx.bcx.band_imm(imm, 0xff);
            Some(fx.bcx.imul_imm(imm, GF2P8_LOW_BITS))
        }
    };
    let inverses = matches!(op, GfniOp::Affine { inverse: true })
        .then(|| ro_table_addr(fx, "__forge_x86_gf2p8_inv", || gf2p8_inverses().to_vec()));
    // The result may share memory with an operand: store after all reads.
    let mut out = Vec::new();
    for offset in (0..ret.layout().size.bytes() as i64).step_by(8) {
        let mut a = px.offset_i64(fx, offset).load(fx, Type::I64, MemFlags::default());
        let b = py.offset_i64(fx, offset).load(fx, Type::I64, MemFlags::default());
        let r = match imm {
            None => gf2p8_mul(fx, a, b),
            Some(imm) => {
                if let Some(table) = inverses {
                    let mut inv = fx.bcx.iconst(Type::I64, 0);
                    for k in 0..8 {
                        let byte = gf2p8_shr(fx, a, 8 * k);
                        let byte = fx.bcx.int_cast(byte, Type::I8, false);
                        let v = aes_sub_byte(fx, table, byte);
                        let v = fx.bcx.int_cast(v, Type::I64, false);
                        let v = gf2p8_shl(fx, v, 8 * k);
                        inv = fx.bcx.bor(inv, v);
                    }
                    a = inv;
                }
                gf2p8_affine(fx, a, b, imm)
            }
        };
        out.push(r);
    }
    write_packed_lanes(fx, ret, out);
    true
}

/// VNNI dot products (`vpdp{b,w}{ss,su,us,uu}d[s]` of 128/256/512 bits).
fn x86_vnni_form(form: &str) -> bool {
    let Some((op, width)) = form.split_once('.') else { return false };
    matches!(width, "128" | "256" | "512")
        && matches!(
            op,
            "busd" | "busds" | "wssd" | "wssds" | "bssd" | "bssds" | "bsud" | "bsuds"
                | "buud" | "buuds" | "wsud" | "wsuds" | "wusd" | "wusds" | "wuud" | "wuuds"
        )
}

fn codegen_x86_vnni<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    form: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) -> bool {
    let Some((op, width)) = form.split_once('.').filter(|_| x86_vnni_form(form)) else {
        return false;
    };
    if op == "busd" && has_x86_feature(fx, "avxvnni") {
        let native = match width {
            "128" => Some(("__forge_x86_vpdpbusd_128", Type::V128)),
            "256" if v256_enabled(fx) => Some(("__forge_x86_vpdpbusd_256", Type::V256)),
            _ => None,
        };
        if let Some((name, vty)) = native {
            let inputs = [0, 1, 2].map(|i| {
                let v = codegen_operand(fx, &args[i].node);
                if vty == Type::V256 {
                    load_v256(fx, v)
                } else if let Some(val) = v.try_scalar() && fx.bcx.ty(val) == vty {
                    val
                } else {
                    mem(fx, v).load(fx, vty, MemFlags::default())
                }
            });
            let r = fx.lib_call(name, &[vty; 3], &[vty], &inputs)[0];
            ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
            return true;
        }
    }
    let f = op.as_bytes();
    let (elem, per) = if f[0] == b'w' { (Type::I16, 2) } else { (Type::I8, 4) };
    let (a_signed, b_signed) = (f[1] == b's', f[2] == b's');
    let saturate = op.ends_with("ds");
    let unsigned = !a_signed && !b_signed;
    let src = codegen_operand(fx, &args[0].node);
    let (x, y) = (codegen_operand(fx, &args[1].node), codegen_operand(fx, &args[2].node));
    let (ps, px, py) = (mem(fx, src), mem(fx, x), mem(fx, y));
    let width = elem.bytes() as i64;
    // The result may share memory with an operand: store after all reads.
    let mut out = Vec::new();
    for lane in 0..ret.layout().size.bytes() as i64 / 4 {
        let acc = ps.offset_i64(fx, 4 * lane).load(fx, Type::I32, MemFlags::default());
        let mut sum = fx.bcx.int_cast(acc, Type::I64, !unsigned);
        for k in 0..per {
            let offset = 4 * lane + width * k;
            let a = px.offset_i64(fx, offset).load(fx, elem, MemFlags::default());
            let b = py.offset_i64(fx, offset).load(fx, elem, MemFlags::default());
            let a = fx.bcx.int_cast(a, Type::I64, a_signed);
            let b = fx.bcx.int_cast(b, Type::I64, b_signed);
            let p = fx.bcx.imul(a, b);
            sum = fx.bcx.iadd(sum, p);
        }
        if saturate {
            let (min, max) = if unsigned { (0, u32::MAX as i64) } else { (i32::MIN as i64, i32::MAX as i64) };
            let (min, max) = (fx.bcx.iconst(Type::I64, min), fx.bcx.iconst(Type::I64, max));
            sum = fx.bcx.binary(BinaryOp::Smax, sum, min);
            sum = fx.bcx.binary(BinaryOp::Smin, sum, max);
        }
        out.push(fx.bcx.int_cast(sum, Type::I32, false));
    }
    write_packed_lanes(fx, ret, out);
    true
}

/// The f32 bits of the binary16 value in the low 16 bits of `h` (an i32):
/// exact, with subnormals normalized and NaN payloads kept.
fn f16_bits_to_f32_bits(fx: &mut FunctionCx<'_, '_, '_>, h: Value) -> Value {
    let i32c = |fx: &mut FunctionCx<'_, '_, '_>, v: i64| fx.bcx.iconst(Type::I32, v);
    let sign = fx.bcx.band_imm(h, 0x8000);
    let sixteen = i32c(fx, 16);
    let sign = fx.bcx.ishl(sign, sixteen);
    let mag = fx.bcx.band_imm(h, 0x7fff);
    let thirteen = i32c(fx, 13);
    let shifted = fx.bcx.ishl(mag, thirteen);
    // Normal: rebias the exponent from 15 to 127.
    let normal = fx.bcx.iadd_imm(shifted, 112 << 23);
    // Infinity or NaN: all-ones exponent, payload moved up, and a signaling
    // NaN quieted as `vcvtph2ps` does.
    let m = fx.bcx.band_imm(h, 0x3ff);
    let payload = fx.bcx.ishl(m, thirteen);
    let inf = i32c(fx, 0x7f80_0000);
    let special = fx.bcx.bor(payload, inf);
    let quiet_bit = i32c(fx, 0x0040_0000);
    let quiet = fx.bcx.bor(special, quiet_bit);
    let is_nan = fx.bcx.icmp_imm(IntCC::Ugt, mag, 0x7c00);
    let special = fx.bcx.select(is_nan, quiet, special);
    // Subnormal (m * 2^-24): with the leading one at bit p, the exponent is
    // p + 103 and the rest of `m` moves up by 23 - p.
    let lz = fx.bcx.unary(UnaryOp::Clz, Type::I32, m);
    let (c31, c23) = (i32c(fx, 31), i32c(fx, 23));
    let p = fx.bcx.isub(c31, lz);
    let exp = fx.bcx.iadd_imm(p, 103);
    let exp = fx.bcx.ishl(exp, c23);
    let up = fx.bcx.isub(c23, p);
    let frac = fx.bcx.ishl(m, up);
    let frac = fx.bcx.band_imm(frac, 0x7f_ffff);
    let sub = fx.bcx.bor(exp, frac);
    let is_special = fx.bcx.icmp_imm(IntCC::Uge, mag, 0x7c00);
    let is_sub = fx.bcx.icmp_imm(IntCC::Ult, mag, 0x400);
    let is_zero = fx.bcx.icmp_imm(IntCC::Eq, mag, 0);
    let zero = i32c(fx, 0);
    let r = fx.bcx.select(is_special, special, normal);
    let r = fx.bcx.select(is_sub, sub, r);
    let r = fx.bcx.select(is_zero, zero, r);
    fx.bcx.bor(r, sign)
}

/// The bf16 bits (low 16 bits of an i32) of the f32 bits `x`, as
/// `vcvtneps2bf16` rounds: to nearest even, with zero and subnormal inputs
/// flushed to a signed zero and NaNs truncated and quieted.
fn f32_bits_to_bf16_bits(fx: &mut FunctionCx<'_, '_, '_>, x: Value) -> Value {
    let sixteen = fx.bcx.iconst(Type::I32, 16);
    let high = fx.bcx.ushr(x, sixteen);
    let lsb = fx.bcx.band_imm(high, 1);
    let bias = fx.bcx.iadd_imm(lsb, 0x7fff);
    let rounded = fx.bcx.iadd(x, bias);
    let rounded = fx.bcx.ushr(rounded, sixteen);
    let quiet_bit = fx.bcx.iconst(Type::I32, 0x40);
    let quiet = fx.bcx.bor(high, quiet_bit);
    let signed_zero = fx.bcx.band_imm(high, 0x8000);
    let mag = fx.bcx.band_imm(x, 0x7fff_ffff);
    let is_nan = fx.bcx.icmp_imm(IntCC::Ugt, mag, 0x7f80_0000);
    let is_inf = fx.bcx.icmp_imm(IntCC::Eq, mag, 0x7f80_0000);
    let is_small = fx.bcx.icmp_imm(IntCC::Ult, mag, 0x0080_0000);
    let r = fx.bcx.select(is_inf, high, rounded);
    let r = fx.bcx.select(is_nan, quiet, r);
    fx.bcx.select(is_small, signed_zero, r)
}

/// The f32 bits `x` with a subnormal value replaced by a zero of the same sign.
fn f32_bits_flush_denormal(fx: &mut FunctionCx<'_, '_, '_>, x: Value) -> Value {
    let exp = fx.bcx.band_imm(x, 0x7f80_0000);
    let is_denormal = fx.bcx.icmp_imm(IntCC::Eq, exp, 0);
    let signed_zero = fx.bcx.band_imm(x, i32::MIN as i64);
    fx.bcx.select(is_denormal, signed_zero, x)
}

/// AVX-NE-CONVERT: `vbcstne{bf16,sh}2ps` and `vcvtne{e,o}{bf16,ph}2ps` read
/// bf16/f16 elements from memory (one broadcast element, or the even or odd
/// elements) and widen them to f32; `vcvtneps2bf16` narrows f32 lanes to
/// bf16 in the low half of the result and zeroes the rest.
fn codegen_x86_avx_ne_convert<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    rest: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) -> bool {
    enum WidenKind {
        Broadcast,
        Even,
        Odd,
    }
    enum AvxNeOp {
        NarrowBf16,
        Widen { half: bool, kind: WidenKind },
    }
    let op = match rest {
        "vcvtneps2bf16128" | "vcvtneps2bf16256" => AvxNeOp::NarrowBf16,
        "vbcstnebf162ps128" | "vbcstnebf162ps256" => AvxNeOp::Widen { half: false, kind: WidenKind::Broadcast },
        "vbcstnesh2ps128" | "vbcstnesh2ps256" => AvxNeOp::Widen { half: true, kind: WidenKind::Broadcast },
        "vcvtneebf162ps128" | "vcvtneebf162ps256" => AvxNeOp::Widen { half: false, kind: WidenKind::Even },
        "vcvtneeph2ps128" | "vcvtneeph2ps256" => AvxNeOp::Widen { half: true, kind: WidenKind::Even },
        "vcvtneobf162ps128" | "vcvtneobf162ps256" => AvxNeOp::Widen { half: false, kind: WidenKind::Odd },
        "vcvtneoph2ps128" | "vcvtneoph2ps256" => AvxNeOp::Widen { half: true, kind: WidenKind::Odd },
        _ => return false,
    };
    let size = ret.layout().size.bytes() as i64;
    let mut out = Vec::new();
    match op {
        AvxNeOp::NarrowBf16 => {
            let x = codegen_operand(fx, &args[0].node);
            let px = mem(fx, x);
            let lanes = x.layout().size.bytes() as i64 / 4;
            for i in 0..lanes {
                let v = px.offset_i64(fx, 4 * i).load(fx, Type::I32, MemFlags::default());
                let h = f32_bits_to_bf16_bits(fx, v);
                out.push(fx.bcx.int_cast(h, Type::I16, false));
            }
            let zero = fx.bcx.iconst(Type::I16, 0);
            out.resize((size / 2) as usize, zero);
        }
        AvxNeOp::Widen { half, kind } => {
            let addr = codegen_operand(fx, &args[0].node).load_scalar(fx);
            let src = Pointer::new(addr);
            let offset = |i: i64| match kind {
                WidenKind::Broadcast => 0,
                WidenKind::Even => 4 * i,
                WidenKind::Odd => 4 * i + 2,
            };
            for i in 0..size / 4 {
                let h = src.offset_i64(fx, offset(i)).load(fx, Type::I16, MemFlags::default());
                let h = fx.bcx.int_cast(h, Type::I32, false);
                out.push(if half {
                    f16_bits_to_f32_bits(fx, h)
                } else {
                    let sixteen = fx.bcx.iconst(Type::I32, 16);
                    fx.bcx.ishl(h, sixteen)
                });
            }
        }
    }
    write_packed_lanes(fx, ret, out);
    true
}

/// AVX512-BF16 intrinsics (`form` is the name after `avx512bf16.`).
fn x86_bf16_form(form: &str) -> bool {
    matches!(
        form,
        "dpbf16ps.128" | "dpbf16ps.256" | "dpbf16ps.512"
            | "cvtne2ps2bf16.128" | "cvtne2ps2bf16.256" | "cvtne2ps2bf16.512"
            | "mask.cvtneps2bf16.128" | "cvtneps2bf16.256" | "cvtneps2bf16.512"
    )
}

fn codegen_x86_avx512_bf16<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    form: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) -> bool {
    enum Bf16Op {
        DotProduct,
        CvtNe2,
        CvtNe { masked: bool },
    }
    if !x86_bf16_form(form) {
        return false;
    }
    if form == "dpbf16ps.512" && avx512::codegen_dpbf16_native(fx, args, ret) {
        return true;
    }
    let op = if form.starts_with("dpbf16ps.") {
        Bf16Op::DotProduct
    } else if form.starts_with("cvtne2ps2bf16.") {
        Bf16Op::CvtNe2
    } else {
        Bf16Op::CvtNe { masked: form.starts_with("mask.") }
    };
    let size = ret.layout().size.bytes() as i64;
    let operands: Vec<_> = args.iter().map(|a| codegen_operand(fx, &a.node)).collect();
    let mut out = Vec::new();
    match op {
        Bf16Op::DotProduct => {
            // Per lane: acc += a[2i+1] * b[2i+1], then acc += a[2i] * b[2i], each a
            // fused multiply-add rounded to nearest even with denormal inputs read
            // as zero and tiny results flushed to zero. The bf16 product is exact
            // in f64, and f64 has more than 2 * 24 + 2 bits, so rounding the f64
            // sum to f32 is the single rounding of the fused operation.
            let (pacc, pa, pb) = (mem(fx, operands[0]), mem(fx, operands[1]), mem(fx, operands[2]));
            let widen = |fx: &mut FunctionCx<'_, '_, '_>, bits: Value| {
                let bits = f32_bits_flush_denormal(fx, bits);
                let f = fx.bitcast_to(bits, Type::F32);
                fx.bcx.unary(UnaryOp::FPromote, Type::F64, f)
            };
            for i in 0..size / 4 {
                let mut acc = pacc.offset_i64(fx, 4 * i).load(fx, Type::I32, MemFlags::default());
                for half in [1, 0] {
                    let off = 4 * i + 2 * half;
                    let mut factors = [pa, pb].map(|p| p.offset_i64(fx, off).load(fx, Type::I16, MemFlags::default()));
                    for f in &mut factors {
                        let w = fx.bcx.int_cast(*f, Type::I32, false);
                        let sixteen = fx.bcx.iconst(Type::I32, 16);
                        let bits = fx.bcx.ishl(w, sixteen);
                        *f = widen(fx, bits);
                    }
                    let product = fx.bcx.binary(BinaryOp::Fmul, factors[0], factors[1]);
                    let wide_acc = widen(fx, acc);
                    // Put `product` first so source NaN precedence matches Intel SDM Table 5-4.
                    let sum = fx.bcx.binary(BinaryOp::Fadd, product, wide_acc);
                    // x86 detects tininess after rounding: below this bound the sum
                    // rounds (with an unbounded exponent) to less than 2^-126.
                    let sum_bits = fx.bitcast_to(sum, Type::I64);
                    let mag = fx.bcx.band_imm(sum_bits, i64::MAX);
                    let tiny = fx.bcx.icmp_imm(IntCC::Ult, mag, (2f64.powi(-126) - 2f64.powi(-151)).to_bits() as i64);
                    let narrow = fx.bcx.unary(UnaryOp::FDemote, Type::F32, sum);
                    let narrow = fx.bitcast_to(narrow, Type::I32);
                    let signed_zero = fx.bcx.band_imm(narrow, i32::MIN as i64);
                    acc = fx.bcx.select(tiny, signed_zero, narrow);
                }
                out.push(acc);
            }
        }
        Bf16Op::CvtNe2 | Bf16Op::CvtNe { .. } => {
            // The f32 sources of the result words, in order.
            let mut sources = Vec::new();
            let first: &[usize] = if matches!(op, Bf16Op::CvtNe2) { &[1, 0] } else { &[0] };
            for &k in first {
                let p = mem(fx, operands[k]);
                for i in 0..operands[k].layout().size.bytes() as i64 / 4 {
                    sources.push(p.offset_i64(fx, 4 * i));
                }
            }
            // `mask.cvtneps2bf16.128(a, src, k)` keeps `src` words where `k` is clear.
            let merge = matches!(op, Bf16Op::CvtNe { masked: true })
                .then(|| (mem(fx, operands[1]), operands[2].load_scalar(fx)));
            for (i, p) in sources.into_iter().enumerate() {
                let x = p.load(fx, Type::I32, MemFlags::default());
                let h = f32_bits_to_bf16_bits(fx, x);
                let mut h = fx.bcx.int_cast(h, Type::I16, false);
                if let Some((src, k)) = merge {
                    let old = src.offset_i64(fx, 2 * i as i64).load(fx, Type::I16, MemFlags::default());
                    let k = fx.bcx.int_cast(k, Type::I32, false);
                    let shift = fx.bcx.iconst(Type::I32, i as i64);
                    let bit = fx.bcx.ushr(k, shift);
                    let bit = fx.bcx.band_imm(bit, 1);
                    let keep = fx.bcx.icmp_imm(IntCC::Eq, bit, 0);
                    h = fx.bcx.select(keep, old, h);
                }
                out.push(h);
            }
            let zero = fx.bcx.iconst(Type::I16, 0);
            out.resize((size / 2) as usize, zero);
        }
    }
    write_packed_lanes(fx, ret, out);
    true
}

/// The AES S-box (or its inverse): the multiplicative inverse in GF(2^8)
/// followed by the affine transform.
fn aes_sbox(inverse: bool) -> [u8; 256] {
    let mut sbox = [0u8; 256];
    sbox[0] = 0x63;
    let (mut p, mut q) = (1u8, 1u8);
    loop {
        // p *= 3 and q /= 3 in GF(2^8); q is then the inverse of p.
        p = p ^ (p << 1) ^ if p & 0x80 != 0 { 0x1b } else { 0 };
        q ^= q << 1;
        q ^= q << 2;
        q ^= q << 4;
        if q & 0x80 != 0 {
            q ^= 0x09;
        }
        sbox[p as usize] = q ^ q.rotate_left(1) ^ q.rotate_left(2) ^ q.rotate_left(3) ^ q.rotate_left(4) ^ 0x63;
        if p == 1 {
            break;
        }
    }
    if !inverse {
        return sbox;
    }
    let mut inv = [0u8; 256];
    for (i, &s) in sbox.iter().enumerate() {
        inv[s as usize] = i as u8;
    }
    inv
}

fn ro_table_addr(fx: &mut FunctionCx<'_, '_, '_>, name: &str, build: impl FnOnce() -> Vec<u8>) -> Value {
    let id = fx.mcx.module.decls.data_by_name(name).unwrap_or_else(|| {
        let id = fx.mcx.module.declare_data(name, forge_ir::Linkage::Local, forge_ir::DataKind::ReadOnly);
        fx.mcx.module.decls.define_data(id, 1, build(), Vec::new());
        id
    });
    fx.symbol_addr(forge_ir::Symbol::Data(id))
}

fn aes_table(fx: &mut FunctionCx<'_, '_, '_>, inverse: bool) -> Value {
    let name = if inverse { "__forge_x86_aes_inv_sbox" } else { "__forge_x86_aes_sbox" };
    ro_table_addr(fx, name, || aes_sbox(inverse).to_vec())
}

fn aes_sub_byte(fx: &mut FunctionCx<'_, '_, '_>, table: Value, b: Value) -> Value {
    let ptr = fx.ptr_ty();
    let idx = fx.bcx.int_cast(b, ptr, false);
    let addr = fx.bcx.iadd(table, idx);
    fx.bcx.load(Type::I8, MemFlags::NOTRAP, addr, 0)
}

/// Substitutes each byte of an `i32` word.
fn aes_sub_word(fx: &mut FunctionCx<'_, '_, '_>, table: Value, w: Value) -> Value {
    let mut out = fx.bcx.iconst(Type::I32, 0);
    for r in 0..4 {
        let sh = fx.bcx.iconst(Type::I32, 8 * r);
        let b = fx.bcx.ushr(w, sh);
        let b = fx.bcx.int_cast(b, Type::I8, false);
        let b = aes_sub_byte(fx, table, b);
        let b = fx.bcx.int_cast(b, Type::I32, false);
        let b = fx.bcx.ishl(b, sh);
        out = fx.bcx.bor(out, b);
    }
    out
}

/// Multiplies each byte of a word by 2 in GF(2^8).
fn aes_xtime(fx: &mut FunctionCx<'_, '_, '_>, w: Value) -> Value {
    let low = fx.bcx.band_imm(w, 0x7f7f_7f7f);
    let one = fx.bcx.iconst(Type::I32, 1);
    let doubled = fx.bcx.ishl(low, one);
    let high = fx.bcx.band_imm(w, 0x8080_8080);
    let seven = fx.bcx.iconst(Type::I32, 7);
    let high = fx.bcx.ushr(high, seven);
    let reduce = fx.bcx.imul_imm(high, 0x1b);
    fx.bcx.bxor(doubled, reduce)
}

fn aes_rotr(fx: &mut FunctionCx<'_, '_, '_>, w: Value, bits: i64) -> Value {
    let n = fx.bcx.iconst(Type::I32, bits);
    fx.bcx.binary(BinaryOp::Rotr, w, n)
}

/// MixColumns of one column: byte i becomes 2*a[i] ^ 3*a[i+1] ^ a[i+2] ^ a[i+3].
fn aes_mix_column(fx: &mut FunctionCx<'_, '_, '_>, w: Value) -> Value {
    let (w1, w2, w3) = (aes_rotr(fx, w, 8), aes_rotr(fx, w, 16), aes_rotr(fx, w, 24));
    let sum = fx.bcx.bxor(w, w1);
    let t = aes_xtime(fx, sum);
    let t = fx.bcx.bxor(t, w1);
    let t = fx.bcx.bxor(t, w2);
    fx.bcx.bxor(t, w3)
}

/// InvMixColumns of one column (coefficients 14, 11, 13, 9): MixColumns after
/// adding 4 * (a[i] ^ a[i+2]) to each byte.
fn aes_inv_mix_column(fx: &mut FunctionCx<'_, '_, '_>, w: Value) -> Value {
    let w2 = aes_rotr(fx, w, 16);
    let d = fx.bcx.bxor(w, w2);
    let d = aes_xtime(fx, d);
    let d = aes_xtime(fx, d);
    let w = fx.bcx.bxor(w, d);
    aes_mix_column(fx, w)
}

fn codegen_x86_aes<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    base: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) {
    let x = codegen_operand(fx, &args[0].node);
    if base == "aeskeygenassist" {
        let imm = codegen_operand(fx, &args[1].node).load_scalar(fx);
        if is_x86_64(fx)
            && let Some(c) = const_int_operand(fx.bcx.func, imm)
            && let Some(vt) = vec_ty(fx, ret.layout().ty)
            && vt.bytes == 16
        {
            let a = load_v(fx, x, vt);
            let name = format!("__forge_x86_aeskeygenassist_{}", c as u8);
            let r = fx.lib_call(&name, &[Type::V128], &[Type::V128], &[a])[0];
            store_v(fx, ret, r, vt);
            return;
        }
        // [SubWord(X1), RotWord(SubWord(X1)) ^ rcon, SubWord(X3), RotWord(SubWord(X3)) ^ rcon]
        // where X1 and X3 are dwords 1 and 3 and RotWord rotates right by 8 bits.
        let px = mem(fx, x);
        let d = dest(fx, ret);
        let rcon = fx.bcx.int_cast(imm, Type::I32, false);
        let table = aes_table(fx, false);
        for (src, dst) in [(4, 0), (12, 8)] {
            let w = px.offset_i64(fx, src).load(fx, Type::I32, MemFlags::default());
            let sub = aes_sub_word(fx, table, w);
            let rot = aes_rotr(fx, sub, 8);
            let rot = fx.bcx.bxor(rot, rcon);
            d.ptr.offset_i64(fx, dst).store(fx, sub, MemFlags::default());
            d.ptr.offset_i64(fx, dst + 4).store(fx, rot, MemFlags::default());
        }
        finish_dest(fx, d);
        return;
    }
    if is_x86_64(fx) {
        let name = format!("__forge_x86_{base}");
        let unary = base == "aesimc";
        let k = (!unary).then(|| codegen_operand(fx, &args[1].node));
        let params: &[Type] = if unary { &[Type::V128] } else { &[Type::V128, Type::V128] };
        let call = |fx: &mut FunctionCx<'_, '_, '_>, a: Value, b: Option<Value>| {
            let args: &[Value] = match b {
                Some(b) => &[a, b],
                None => &[a],
            };
            fx.lib_call(&name, params, &[Type::V128], args)[0]
        };
        if let Some(vt) = vec_ty(fx, ret.layout().ty)
            && vt.bytes == 16
        {
            let a = load_v(fx, x, vt);
            let b = k.map(|k| load_v(fx, k, vt));
            let r = call(fx, a, b);
            store_v(fx, ret, r, vt);
        } else {
            let chunks = ret.layout().size.bytes() / 16;
            let xs = load_chunks(fx, x, chunks);
            let ks = k.map(|k| load_chunks(fx, k, chunks));
            let out: Vec<Value> = xs
                .into_iter()
                .enumerate()
                .map(|(i, a)| call(fx, a, ks.as_ref().map(|ks| ks[i])))
                .collect();
            store_chunks(fx, ret, &out);
        }
        return;
    }
    let px = mem(fx, x);
    let size = ret.layout().size.bytes() as i64;
    let d = dest(fx, ret);
    let inverse = matches!(base, "aesdec" | "aesdeclast" | "aesimc");
    let last = matches!(base, "aesenclast" | "aesdeclast");
    let key = if base == "aesimc" {
        None
    } else {
        let k = codegen_operand(fx, &args[1].node);
        Some(mem(fx, k))
    };
    let table = if base == "aesimc" { None } else { Some(aes_table(fx, inverse)) };
    for block in (0..size).step_by(16) {
        // The result may share memory with an operand: store after all reads.
        let mut words = Vec::with_capacity(4);
        for col in 0..4i64 {
            let w = if let Some(table) = table {
                // (Inv)ShiftRows rotates row r by r columns; it commutes with SubBytes.
                let mut w = fx.bcx.iconst(Type::I32, 0);
                for row in 0..4i64 {
                    let src_col = if inverse { (col + 4 - row) % 4 } else { (col + row) % 4 };
                    let b = px.offset_i64(fx, block + 4 * src_col + row).load(fx, Type::I8, MemFlags::default());
                    let b = aes_sub_byte(fx, table, b);
                    let b = fx.bcx.int_cast(b, Type::I32, false);
                    let sh = fx.bcx.iconst(Type::I32, 8 * row);
                    let b = fx.bcx.ishl(b, sh);
                    w = fx.bcx.bor(w, b);
                }
                w
            } else {
                px.offset_i64(fx, block + 4 * col).load(fx, Type::I32, MemFlags::default())
            };
            let mut w = match (last, inverse) {
                (true, _) => w,
                (false, false) => aes_mix_column(fx, w),
                (false, true) => aes_inv_mix_column(fx, w),
            };
            if let Some(key) = key {
                let k = key.offset_i64(fx, block + 4 * col).load(fx, Type::I32, MemFlags::default());
                w = fx.bcx.bxor(w, k);
            }
            words.push(w);
        }
        for (col, w) in words.into_iter().enumerate() {
            d.ptr.offset_i64(fx, block + 4 * col as i64).store(fx, w, MemFlags::default());
        }
    }
    finish_dest(fx, d);
}

fn sha_rotl(fx: &mut FunctionCx<'_, '_, '_>, v: Value, n: i64) -> Value {
    let n = fx.bcx.iconst(Type::I32, n);
    fx.bcx.binary(BinaryOp::Rotl, v, n)
}

/// `(x ror a) ^ (x ror b) ^ (x ror c)` (or `x >> c` if `shift`), for `i32` or `i64`.
fn sha_sigma(fx: &mut FunctionCx<'_, '_, '_>, ty: Type, x: Value, [a, b, c]: [i64; 3], shift: bool) -> Value {
    let rotr = |fx: &mut FunctionCx<'_, '_, '_>, n: i64| {
        let n = fx.bcx.iconst(ty, n);
        fx.bcx.binary(BinaryOp::Rotr, x, n)
    };
    let (ra, rb) = (rotr(fx, a), rotr(fx, b));
    let rc = if shift { let n = fx.bcx.iconst(ty, c); fx.bcx.ushr(x, n) } else { rotr(fx, c) };
    let r = fx.bcx.bxor(ra, rb);
    fx.bcx.bxor(r, rc)
}

fn sha512_sigma(fx: &mut FunctionCx<'_, '_, '_>, x: Value, rots: [i64; 3], shift: bool) -> Value { sha_sigma(fx, Type::I64, x, rots, shift) }

/// SHA512 (`vsha512msg1`, `vsha512msg2`, `vsha512rnds2`) on the 64-bit words
/// of the operands, as in the SDM pseudo-code.
fn codegen_x86_sha512<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, rest: &str, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) {
    let words = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| {
        let v = codegen_operand(fx, &args[i].node);
        let n = v.layout().size.bytes() as i64 / 8;
        let p = mem(fx, v);
        (0..n).map(|j| p.offset_i64(fx, 8 * j).load(fx, Type::I64, MemFlags::default())).collect::<Vec<_>>()
    };
    let (x, y) = (words(fx, 0), words(fx, 1));
    let out: Vec<Value> = match rest {
        "vsha512msg1" => {
            // w[i] + s0(w[i + 1]), with w[4] the low qword of the second operand.
            let next = [x[1], x[2], x[3], y[0]];
            (0..4)
                .map(|i| {
                    let s = sha512_sigma(fx, next[i], [1, 8, 7], true);
                    fx.bcx.iadd(x[i], s)
                })
                .collect()
        }
        "vsha512msg2" => {
            // w[16 + i] = x[i] + s1(w[14 + i]), with w[14], w[15] from the second operand.
            let mut w = vec![y[2], y[3]];
            for i in 0..4 {
                let s = sha512_sigma(fx, w[i], [19, 61, 6], true);
                w.push(fx.bcx.iadd(x[i], s));
            }
            w.split_off(2)
        }
        _ => {
            let wk = words(fx, 2);
            let ones = fx.bcx.iconst(Type::I64, -1);
            let [mut a, mut b, mut e, mut f] = [y[3], y[2], y[1], y[0]];
            let [mut c, mut d, mut g, mut h] = [x[3], x[2], x[1], x[0]];
            for &k in &wk[..2] {
                // t1 = CH(e, f, g) + SIGMA1(e) + wk + h
                let ef = fx.bcx.band(e, f);
                let not_e = fx.bcx.bxor(e, ones);
                let ge = fx.bcx.band(g, not_e);
                let ch = fx.bcx.bxor(ef, ge);
                let s1 = sha512_sigma(fx, e, [14, 18, 41], false);
                let t1 = fx.bcx.iadd(ch, s1);
                let t1 = fx.bcx.iadd(t1, k);
                let t1 = fx.bcx.iadd(t1, h);
                // t2 = MAJ(a, b, c) + SIGMA0(a)
                let ab = fx.bcx.band(a, b);
                let ac = fx.bcx.band(a, c);
                let bc = fx.bcx.band(b, c);
                let maj = fx.bcx.bxor(ab, ac);
                let maj = fx.bcx.bxor(maj, bc);
                let s0 = sha512_sigma(fx, a, [28, 34, 39], false);
                let t2 = fx.bcx.iadd(maj, s0);
                let new_a = fx.bcx.iadd(t1, t2);
                let new_e = fx.bcx.iadd(t1, d);
                (h, g, f, e, d, c, b, a) = (g, f, e, new_e, c, b, a, new_a);
            }
            vec![f, e, b, a]
        }
    };
    write_packed_lanes(fx, ret, out);
}

/// The SM4 S-box (GB/T 32907-2016).
#[rustfmt::skip]
const SM4_SBOX: [u8; 256] = [
    0xd6, 0x90, 0xe9, 0xfe, 0xcc, 0xe1, 0x3d, 0xb7, 0x16, 0xb6, 0x14, 0xc2, 0x28, 0xfb, 0x2c, 0x05,
    0x2b, 0x67, 0x9a, 0x76, 0x2a, 0xbe, 0x04, 0xc3, 0xaa, 0x44, 0x13, 0x26, 0x49, 0x86, 0x06, 0x99,
    0x9c, 0x42, 0x50, 0xf4, 0x91, 0xef, 0x98, 0x7a, 0x33, 0x54, 0x0b, 0x43, 0xed, 0xcf, 0xac, 0x62,
    0xe4, 0xb3, 0x1c, 0xa9, 0xc9, 0x08, 0xe8, 0x95, 0x80, 0xdf, 0x94, 0xfa, 0x75, 0x8f, 0x3f, 0xa6,
    0x47, 0x07, 0xa7, 0xfc, 0xf3, 0x73, 0x17, 0xba, 0x83, 0x59, 0x3c, 0x19, 0xe6, 0x85, 0x4f, 0xa8,
    0x68, 0x6b, 0x81, 0xb2, 0x71, 0x64, 0xda, 0x8b, 0xf8, 0xeb, 0x0f, 0x4b, 0x70, 0x56, 0x9d, 0x35,
    0x1e, 0x24, 0x0e, 0x5e, 0x63, 0x58, 0xd1, 0xa2, 0x25, 0x22, 0x7c, 0x3b, 0x01, 0x21, 0x78, 0x87,
    0xd4, 0x00, 0x46, 0x57, 0x9f, 0xd3, 0x27, 0x52, 0x4c, 0x36, 0x02, 0xe7, 0xa0, 0xc4, 0xc8, 0x9e,
    0xea, 0xbf, 0x8a, 0xd2, 0x40, 0xc7, 0x38, 0xb5, 0xa3, 0xf7, 0xf2, 0xce, 0xf9, 0x61, 0x15, 0xa1,
    0xe0, 0xae, 0x5d, 0xa4, 0x9b, 0x34, 0x1a, 0x55, 0xad, 0x93, 0x32, 0x30, 0xf5, 0x8c, 0xb1, 0xe3,
    0x1d, 0xf6, 0xe2, 0x2e, 0x82, 0x66, 0xca, 0x60, 0xc0, 0x29, 0x23, 0xab, 0x0d, 0x53, 0x4e, 0x6f,
    0xd5, 0xdb, 0x37, 0x45, 0xde, 0xfd, 0x8e, 0x2f, 0x03, 0xff, 0x6a, 0x72, 0x6d, 0x6c, 0x5b, 0x51,
    0x8d, 0x1b, 0xaf, 0x92, 0xbb, 0xdd, 0xbc, 0x7f, 0x11, 0xd9, 0x5c, 0x41, 0x1f, 0x10, 0x5a, 0xd8,
    0x0a, 0xc1, 0x31, 0x88, 0xa5, 0xcd, 0x7b, 0xbd, 0x2d, 0x74, 0xd0, 0x12, 0xb8, 0xe5, 0xb4, 0xb0,
    0x89, 0x69, 0x97, 0x4a, 0x0c, 0x96, 0x77, 0x7e, 0x65, 0xb9, 0xf1, 0x09, 0xc5, 0x6e, 0xc6, 0x84,
    0x18, 0xf0, 0x7d, 0xec, 0x3a, 0xdc, 0x4d, 0x20, 0x79, 0xee, 0x5f, 0x3e, 0xd7, 0xcb, 0x39, 0x48,
];

/// `x ^ (x rol r0) ^ (x rol r1) ^ ...` on an i32.
fn rol_xor(fx: &mut FunctionCx<'_, '_, '_>, x: Value, rots: &[i64]) -> Value {
    let mut r = x;
    for &n in rots {
        let t = sha_rotl(fx, x, n);
        r = fx.bcx.bxor(r, t);
    }
    r
}

/// SM3 (`vsm3msg1`, `vsm3msg2`, `vsm3rnds2`) and SM4 (`vsm4key4*`,
/// `vsm4rnds4*`, four key-expansion or cipher rounds per 128-bit lane) on the
/// 32-bit words of the operands, as in the SDM pseudo-code.
fn codegen_x86_sm3_sm4<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, rest: &str, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) {
    let words = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| {
        let v = codegen_operand(fx, &args[i].node);
        let n = v.layout().size.bytes() as i64 / 4;
        let p = mem(fx, v);
        (0..n).map(|j| p.offset_i64(fx, 4 * j).load(fx, Type::I32, MemFlags::default())).collect::<Vec<_>>()
    };
    let (x, y) = (words(fx, 0), words(fx, 1));
    let out: Vec<Value> = match rest {
        "vsm3msg1" => {
            // P1(x[i] ^ z[i] ^ (y[i] rol 15)), without the y term for the top word.
            let z = words(fx, 2);
            (0..4)
                .map(|i| {
                    let mut t = fx.bcx.bxor(x[i], z[i]);
                    if i < 3 {
                        let r = sha_rotl(fx, y[i], 15);
                        t = fx.bcx.bxor(t, r);
                    }
                    rol_xor(fx, t, &[15, 23])
                })
                .collect()
        }
        "vsm3msg2" => {
            let z = words(fx, 2);
            let mut w: Vec<Value> = (0..4)
                .map(|i| {
                    let r = sha_rotl(fx, y[i], 7);
                    let t = fx.bcx.bxor(r, z[i]);
                    fx.bcx.bxor(t, x[i])
                })
                .collect();
            let (r6, r15, r30) = (sha_rotl(fx, w[0], 6), sha_rotl(fx, w[0], 15), sha_rotl(fx, w[0], 30));
            let t = fx.bcx.bxor(w[3], r6);
            let t = fx.bcx.bxor(t, r15);
            w[3] = fx.bcx.bxor(t, r30);
            w
        }
        "vsm3rnds2" => {
            let wv = words(fx, 2);
            // The round (imm8 & 0x3e) may not be a constant here: MIR can keep
            // the const generic in a local, so it is used as a value.
            let imm = codegen_operand(fx, &args[3].node).load_scalar(fx);
            let imm = fx.bcx.int_cast(imm, Type::I32, false);
            let round = fx.bcx.band_imm(imm, 0x3e);
            let early = fx.bcx.icmp_imm(IntCC::Ult, round, 16);
            let (k0, k1) = (fx.bcx.iconst(Type::I32, 0x79cc4519), fx.bcx.iconst(Type::I32, 0x7a879d8au32 as i32 as i64));
            let k = fx.bcx.select(early, k0, k1);
            let mut k = fx.bcx.binary(BinaryOp::Rotl, k, round);
            let (mut a, mut b, mut e, mut f) = (y[3], y[2], y[1], y[0]);
            let (mut c, mut d) = (sha_rotl(fx, x[3], 9), sha_rotl(fx, x[2], 9));
            let (mut g, mut h) = (sha_rotl(fx, x[1], 19), sha_rotl(fx, x[0], 19));
            let ones = fx.bcx.iconst(Type::I32, -1);
            for i in 0..2 {
                let a12 = sha_rotl(fx, a, 12);
                let s1 = fx.bcx.iadd(a12, e);
                let s1 = fx.bcx.iadd(s1, k);
                let s1 = sha_rotl(fx, s1, 7);
                let s2 = fx.bcx.bxor(s1, a12);
                // Rounds 0..16 use parity, later ones majority and choose.
                let parity_abc = fx.bcx.bxor(a, b);
                let parity_abc = fx.bcx.bxor(parity_abc, c);
                let parity_efg = fx.bcx.bxor(e, f);
                let parity_efg = fx.bcx.bxor(parity_efg, g);
                let (ab, ac, bc) = (fx.bcx.band(a, b), fx.bcx.band(a, c), fx.bcx.band(b, c));
                let maj = fx.bcx.bor(ab, ac);
                let maj = fx.bcx.bor(maj, bc);
                let ef = fx.bcx.band(e, f);
                let not_e = fx.bcx.bxor(e, ones);
                let ng = fx.bcx.band(not_e, g);
                let ch = fx.bcx.bor(ef, ng);
                let ff = fx.bcx.select(early, parity_abc, maj);
                let gg = fx.bcx.select(early, parity_efg, ch);
                let w_prime = fx.bcx.bxor(wv[i], wv[i + 2]);
                let t1 = fx.bcx.iadd(ff, d);
                let t1 = fx.bcx.iadd(t1, s2);
                let t1 = fx.bcx.iadd(t1, w_prime);
                let t2 = fx.bcx.iadd(gg, h);
                let t2 = fx.bcx.iadd(t2, s1);
                let t2 = fx.bcx.iadd(t2, wv[i]);
                let b9 = sha_rotl(fx, b, 9);
                let f19 = sha_rotl(fx, f, 19);
                let p0 = rol_xor(fx, t2, &[9, 17]);
                (d, c, b, a) = (c, b9, a, t1);
                (h, g, f, e) = (g, f19, e, p0);
                k = sha_rotl(fx, k, 1);
            }
            vec![f, e, b, a]
        }
        _ => {
            // vsm4key4 / vsm4rnds4: per 128-bit lane, C[j] = P[j] ^ L(tau(P[j+1] ^ P[j+2] ^ P[j+3] ^ rk[j])).
            let key = rest.starts_with("vsm4key4");
            let rots: &[i64] = if key { &[13, 23] } else { &[2, 10, 18, 24] };
            let table = ro_table_addr(fx, "__forge_x86_sm4_sbox", || SM4_SBOX.to_vec());
            let mut out = Vec::with_capacity(x.len());
            for lane in (0..x.len()).step_by(4) {
                let mut p = x[lane..lane + 4].to_vec();
                for j in 0..4 {
                    let t = fx.bcx.bxor(p[j + 1], p[j + 2]);
                    let t = fx.bcx.bxor(t, p[j + 3]);
                    let t = fx.bcx.bxor(t, y[lane + j]);
                    let t = aes_sub_word(fx, table, t);
                    let t = rol_xor(fx, t, rots);
                    p.push(fx.bcx.bxor(p[j], t));
                }
                out.extend_from_slice(&p[4..]);
            }
            out
        }
    };
    write_packed_lanes(fx, ret, out);
}

/// SSE4a `extrq`/`extrqi`/`insertq`/`insertqi` on the low qword; the upper
/// qword (undefined after the instruction) keeps the first operand's.
fn codegen_x86_sse4a<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, op: &str, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) {
    let qwords = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| {
        let v = codegen_operand(fx, &args[i].node);
        let p = mem(fx, v);
        [0, 8].map(|off| p.offset_i64(fx, off).load(fx, Type::I64, MemFlags::default()))
    };
    let field = |fx: &mut FunctionCx<'_, '_, 'tcx>, v: Value| {
        let v = fx.bcx.int_cast(v, Type::I64, false);
        fx.bcx.band_imm(v, 63)
    };
    let x = qwords(fx, 0);
    // Length and index fields: from bits 5:0 and 13:8 of a control qword, or
    // from the two immediate operands.
    let (y, len, idx) = match op {
        "extrq" | "insertq" => {
            let y = qwords(fx, 1);
            let ctl = if op == "extrq" { y[0] } else { y[1] };
            let len = fx.bcx.band_imm(ctl, 63);
            let eight = fx.bcx.iconst(Type::I64, 8);
            let idx = fx.bcx.ushr(ctl, eight);
            let idx = fx.bcx.band_imm(idx, 63);
            (y, len, idx)
        }
        "extrqi" | "insertqi" => {
            let first = if op == "extrqi" { 1 } else { 2 };
            let y = if op == "insertqi" { qwords(fx, 1) } else { x };
            let len = codegen_operand(fx, &args[first].node).load_scalar(fx);
            let idx = codegen_operand(fx, &args[first + 1].node).load_scalar(fx);
            (y, field(fx, len), field(fx, idx))
        }
        _ => crate::place::bug(format_args!("unknown SSE4a intrinsic {op}")),
    };
    // A length of 0 means 64: the mask is all ones shifted right by (-len) & 63.
    let ones = fx.bcx.iconst(Type::I64, -1);
    let zero = fx.bcx.iconst(Type::I64, 0);
    let neg = fx.bcx.isub(zero, len);
    let neg = fx.bcx.band_imm(neg, 63);
    let mask = fx.bcx.ushr(ones, neg);
    let low = if op.starts_with("extrq") {
        let v = fx.bcx.ushr(x[0], idx);
        fx.bcx.band(v, mask)
    } else {
        let m = fx.bcx.ishl(mask, idx);
        let keep = fx.bcx.bxor(m, ones);
        let keep = fx.bcx.band(x[0], keep);
        let ins = fx.bcx.ishl(y[0], idx);
        let ins = fx.bcx.band(ins, m);
        fx.bcx.bor(keep, ins)
    };
    write_packed_lanes(fx, ret, [low, x[1]]);
}

/// IFMA `vpmadd52{l,h}uq` (AVX512-IFMA and AVX-IFMA): per qword, multiply the
/// low 52 bits of the second and third operands and add the low (`high` =
/// false) or high 52 bits of the 104-bit product to the first operand. One
/// `EVEX` instruction where the function has AVX512IFMA (and AVX512VL
/// below 512 bits), the exact model below otherwise (AVX-IFMA, or
/// `FORGE_NO_V512=1`).
fn codegen_x86_madd52<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    high: bool,
    width: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) {
    let lanes: i64 = match width {
        "128" => 2,
        "256" => 4,
        "512" => 8,
        _ => crate::place::bug(format_args!("unknown vpmadd52 width {width}")),
    };
    if avx512::codegen_madd52_native(fx, high, 64 * lanes as u32, args, ret) {
        return;
    }
    let ptrs: Vec<Pointer> = (0..3)
        .map(|i| {
            let v = codegen_operand(fx, &args[i].node);
            mem(fx, v)
        })
        .collect();
    let mut out = Vec::with_capacity(lanes as usize);
    for lane in 0..lanes {
        let [z, x, y] = [0, 1, 2].map(|i| ptrs[i].offset_i64(fx, 8 * lane).load(fx, Type::I64, MemFlags::default()));
        let mask = fx.bcx.iconst(Type::I64, (1 << 52) - 1);
        let (x, y) = (fx.bcx.band(x, mask), fx.bcx.band(y, mask));
        let lo = fx.bcx.imul(x, y);
        let part = if high {
            // Bits 103:52 of the product: (hi << 12) | (lo >> 52).
            let hi = fx.bcx.binary(BinaryOp::Umulhi, x, y);
            let (n12, n52) = (fx.bcx.iconst(Type::I64, 12), fx.bcx.iconst(Type::I64, 52));
            let hi = fx.bcx.ishl(hi, n12);
            let lo = fx.bcx.ushr(lo, n52);
            fx.bcx.bor(hi, lo)
        } else {
            fx.bcx.band(lo, mask)
        };
        out.push(fx.bcx.iadd(z, part));
    }
    write_packed_lanes(fx, ret, out);
}

/// AVX-512 `vpternlog{d,q}`: each result bit is bit `(a << 2) | (b << 1) | c`
/// of the immediate, where `a`, `b` and `c` are that bit of the three
/// operands. The lane size doesn't matter, so this works on qwords.
fn codegen_x86_pternlog<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) {
    let ptrs: Vec<Pointer> = (0..3)
        .map(|i| {
            let v = codegen_operand(fx, &args[i].node);
            mem(fx, v)
        })
        .collect();
    let imm = codegen_operand(fx, &args[3].node).load_scalar(fx);
    let known = const_int_operand(fx.bcx.func, imm);
    let imm = fx.bcx.int_cast(imm, Type::I64, false);
    let ones = fx.bcx.iconst(Type::I64, -1);
    let zero = fx.bcx.iconst(Type::I64, 0);
    let mut out = Vec::new();
    for q in 0..ret.layout().size.bytes() as i64 / 8 {
        let [a, b, c] = [0, 1, 2].map(|i| ptrs[i].offset_i64(fx, 8 * q).load(fx, Type::I64, MemFlags::default()));
        let [na, nb, nc] = [a, b, c].map(|v| fx.bcx.bxor(v, ones));
        let mut r = zero;
        for bit in 0..8 {
            if known.is_some_and(|k| k >> bit & 1 == 0) {
                continue;
            }
            let x = if bit & 4 != 0 { a } else { na };
            let y = if bit & 2 != 0 { b } else { nb };
            let z = if bit & 1 != 0 { c } else { nc };
            let xy = fx.bcx.band(x, y);
            let mut term = fx.bcx.band(xy, z);
            if known.is_none() {
                // MIR can keep the const-generic immediate in a local.
                let n = fx.bcx.iconst(Type::I64, bit);
                let set = fx.bcx.ushr(imm, n);
                let set = fx.bcx.band_imm(set, 1);
                let select = fx.bcx.isub(zero, set);
                term = fx.bcx.band(term, select);
            }
            r = fx.bcx.bor(r, term);
        }
        out.push(r);
    }
    write_packed_lanes(fx, ret, out);
}

fn sha_not(fx: &mut FunctionCx<'_, '_, '_>, v: Value) -> Value {
    let ones = fx.bcx.iconst(Type::I32, -1);
    fx.bcx.bxor(v, ones)
}

fn sha256_sigma(fx: &mut FunctionCx<'_, '_, '_>, x: Value, rots: [i64; 3], shift: bool) -> Value { sha_sigma(fx, Type::I32, x, rots, shift) }

/// `(e & f) ^ (!e & g)`.
fn sha_ch(fx: &mut FunctionCx<'_, '_, '_>, e: Value, f: Value, g: Value) -> Value {
    let ef = fx.bcx.band(e, f);
    let ne = sha_not(fx, e);
    let ng = fx.bcx.band(ne, g);
    fx.bcx.bxor(ef, ng)
}

/// `(a & b) ^ (a & c) ^ (b & c)`.
fn sha_maj(fx: &mut FunctionCx<'_, '_, '_>, a: Value, b: Value, c: Value) -> Value {
    let (ab, ac, bc) = (fx.bcx.band(a, b), fx.bcx.band(a, c), fx.bcx.band(b, c));
    let t = fx.bcx.bxor(ab, ac);
    fx.bcx.bxor(t, bc)
}

/// SHA-NI instructions (`sha1*`, `sha256*`). Dword 3 is the highest dword of
/// each operand, as in the SDM pseudo-code. `sha256rnds2` takes the two
/// round words from the low qword of its third operand (XMM0).
fn codegen_x86_sha<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    rest: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) {
    let (x, y) = (codegen_operand(fx, &args[0].node), codegen_operand(fx, &args[1].node));
    let mut sha1rnds4_control = None;
    if is_x86_64(fx)
        && let Some(vt) = vec_ty(fx, ret.layout().ty)
        && vt.bytes == 16
    {
        match rest {
            "sha1nexte" | "sha1msg1" | "sha1msg2" | "sha256msg1" | "sha256msg2" => {
                let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
                let name = format!("__forge_x86_{rest}");
                let r = fx.lib_call(&name, &[Type::V128, Type::V128], &[Type::V128], &[a, b])[0];
                store_v(fx, ret, r, vt);
                return;
            }
            "sha256rnds2" => {
                let z = codegen_operand(fx, &args[2].node);
                let (a, b, c) = (load_v(fx, x, vt), load_v(fx, y, vt), load_v(fx, z, vt));
                let r = fx.lib_call("__forge_x86_sha256rnds2", &[Type::V128, Type::V128, Type::V128], &[Type::V128], &[a, b, c])[0];
                store_v(fx, ret, r, vt);
                return;
            }
            "sha1rnds4" => {
                let control = codegen_operand(fx, &args[2].node).load_scalar(fx);
                if let Some(imm) = const_int_operand(fx.bcx.func, control) {
                    let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
                    let name = format!("__forge_x86_sha1rnds4_{}", imm & 3);
                    let r = fx.lib_call(&name, &[Type::V128, Type::V128], &[Type::V128], &[a, b])[0];
                    store_v(fx, ret, r, vt);
                    return;
                }
                sha1rnds4_control = Some(control);
            }
            _ => unreachable!(),
        }
    }
    let l = lanes(fx, x.layout().ty);
    let (px, py) = (mem(fx, x), mem(fx, y));
    let a: Vec<Value> = (0..4).map(|i| read_lane(fx, px, &l, i)).collect();
    let b: Vec<Value> = (0..4).map(|i| read_lane(fx, py, &l, i)).collect();
    let mut r = [a[0]; 4];
    match rest {
        // r = (a[3] ^ a[1], a[2] ^ a[0], a[1] ^ b[3], a[0] ^ b[2]), high to low.
        "sha1msg1" => {
            r[3] = fx.bcx.bxor(a[3], a[1]);
            r[2] = fx.bcx.bxor(a[2], a[0]);
            r[1] = fx.bcx.bxor(a[1], b[3]);
            r[0] = fx.bcx.bxor(a[0], b[2]);
        }
        // W16..W19: each is (a[i] ^ earlier word) rol 1, the last one using W16.
        "sha1msg2" => {
            for (i, w) in [(3, b[2]), (2, b[1]), (1, b[0])] {
                let t = fx.bcx.bxor(a[i], w);
                r[i] = sha_rotl(fx, t, 1);
            }
            let t = fx.bcx.bxor(a[0], r[3]);
            r[0] = sha_rotl(fx, t, 1);
        }
        // b with its top dword increased by a[3] rol 30.
        "sha1nexte" => {
            let e = sha_rotl(fx, a[3], 30);
            r = [b[0], b[1], b[2], fx.bcx.iadd(b[3], e)];
        }
        // Four SHA-1 rounds on state (A, B, C, D) = a[3..0] with E + W0 in b[3]
        // and W1..W3 in b[2..0]; imm8[1:0] selects the logic function and K.
        "sha1rnds4" => {
            let control = sha1rnds4_control.unwrap_or_else(|| codegen_operand(fx, &args[2].node).load_scalar(fx));
            let imm = const_int_operand(fx.bcx.func, control);
            let sel = fx.bcx.int_cast(control, Type::I32, false);
            let sel = fx.bcx.band_imm(sel, 3);
            let k = [0x5a827999u32, 0x6ed9eba1, 0x8f1bbcdc, 0xca62c1d6].map(|k| fx.bcx.iconst(Type::I32, k as i64));
            let (mut sa, mut sb, mut sc, mut sd) = (a[3], a[2], a[1], a[0]);
            let mut e = None;
            for i in 0..4 {
                let ch = sha_ch(fx, sb, sc, sd);
                let parity = {
                    let t = fx.bcx.bxor(sb, sc);
                    fx.bcx.bxor(t, sd)
                };
                let maj = sha_maj(fx, sb, sc, sd);
                let (f, k) = match imm.map(|i| i & 3) {
                    Some(0) => (ch, k[0]),
                    Some(2) => (maj, k[2]),
                    Some(n) => (parity, k[n as usize]),
                    None => {
                        let (is0, is1, is2) = (
                            fx.bcx.icmp_imm(IntCC::Eq, sel, 0),
                            fx.bcx.icmp_imm(IntCC::Eq, sel, 1),
                            fx.bcx.icmp_imm(IntCC::Eq, sel, 2),
                        );
                        let f = fx.bcx.select(is2, maj, parity);
                        let f = fx.bcx.select(is0, ch, f);
                        let c = fx.bcx.select(is2, k[2], k[3]);
                        let c = fx.bcx.select(is1, k[1], c);
                        (f, fx.bcx.select(is0, k[0], c))
                    }
                };
                let mut t = sha_rotl(fx, sa, 5);
                t = fx.bcx.iadd(t, f);
                t = fx.bcx.iadd(t, b[3 - i]);
                t = fx.bcx.iadd(t, k);
                if let Some(e) = e {
                    t = fx.bcx.iadd(t, e);
                }
                e = Some(sd);
                sd = sc;
                sc = sha_rotl(fx, sb, 30);
                sb = sa;
                sa = t;
            }
            r = [sd, sc, sb, sa];
        }
        // r[i] = a[i] + sigma0(a[i + 1]) with a[4] = b[0].
        "sha256msg1" => {
            for i in 0..4 {
                let next = if i == 3 { b[0] } else { a[i + 1] };
                let s = sha256_sigma(fx, next, [7, 18, 3], true);
                r[i] = fx.bcx.iadd(a[i], s);
            }
        }
        // r[0..2] = a + sigma1(b[2], b[3]); r[2..4] = a + sigma1(r[0], r[1]).
        "sha256msg2" => {
            for (i, w) in [(0, b[2]), (1, b[3])] {
                let s = sha256_sigma(fx, w, [17, 19, 10], true);
                r[i] = fx.bcx.iadd(a[i], s);
            }
            for i in 2..4 {
                let s = sha256_sigma(fx, r[i - 2], [17, 19, 10], true);
                r[i] = fx.bcx.iadd(a[i], s);
            }
        }
        // Two SHA-256 rounds: a = (C, D, G, H), b = (A, B, E, F) from dword 3
        // down; the result is the new (A, B, E, F).
        "sha256rnds2" => {
            let z = codegen_operand(fx, &args[2].node);
            let pz = mem(fx, z);
            let wk: Vec<Value> = (0..2).map(|i| read_lane(fx, pz, &l, i)).collect();
            let (mut sa, mut sb, mut sc, mut sd) = (b[3], b[2], a[3], a[2]);
            let (mut se, mut sf, mut sg, mut sh) = (b[1], b[0], a[1], a[0]);
            for w in wk {
                let ch = sha_ch(fx, se, sf, sg);
                let s1 = sha256_sigma(fx, se, [6, 11, 25], false);
                let maj = sha_maj(fx, sa, sb, sc);
                let s0 = sha256_sigma(fx, sa, [2, 13, 22], false);
                let mut t = fx.bcx.iadd(ch, s1);
                t = fx.bcx.iadd(t, w);
                t = fx.bcx.iadd(t, sh);
                let new_e = fx.bcx.iadd(t, sd);
                let m = fx.bcx.iadd(maj, s0);
                let new_a = fx.bcx.iadd(t, m);
                (sh, sg, sf, se) = (sg, sf, se, new_e);
                (sd, sc, sb, sa) = (sc, sb, sa, new_a);
            }
            r = [sf, se, sb, sa];
        }
        _ => unreachable!(),
    }
    write_packed_lanes(fx, ret, r);
}

/// The low `n` bits of `v` (all of `v` when `n` is at least its width).
/// IR shifts take the amount modulo the width, so the wide case is a select.
fn low_bits(fx: &mut FunctionCx<'_, '_, '_>, v: Value, n: Value) -> Value {
    let ty = fx.bcx.ty(v);
    let one = fx.bcx.iconst(ty, 1);
    let bit = fx.bcx.ishl(one, n);
    let mask = fx.bcx.isub(bit, one);
    let low = fx.bcx.band(v, mask);
    let all = fx.bcx.icmp_imm(IntCC::Uge, n, i64::from(ty.bits()));
    fx.bcx.select(all, v, low)
}

/// Evaluates one AVX 5-bit floating-point comparison predicate (`0..32`) on
/// scalar lanes `a` and `b`, returning a `Type::I8` boolean (`0` or `1`).
/// Predicates 16..32 repeat 0..16 and only differ in which NaNs signal, which
/// Forge does not model.
fn avx_compare_predicate(fx: &mut FunctionCx<'_, '_, '_>, a: Value, b: Value, predicate: u8) -> Value {
    let p = predicate & 15;
    // Ordered compare (false on NaN), optionally negated; `None` = false.
    // 8 (EQ_UQ) and 12 (NEQ_OQ) are "unordered or equal" and its negation.
    let cc = match p {
        0 | 4 => Some(FloatCC::Eq),
        1 | 5 => Some(FloatCC::Lt),
        2 | 6 => Some(FloatCC::Le),
        3 => Some(FloatCC::Uno),
        7 => Some(FloatCC::Ord),
        9 | 13 => Some(FloatCC::Ge),
        10 | 14 => Some(FloatCC::Gt),
        _ => None,
    };
    let negate = matches!(p, 4 | 5 | 6 | 9 | 10 | 12 | 15);
    let hit = match (p, cc) {
        (8 | 12, _) => {
            let uno = fx.bcx.fcmp(FloatCC::Uno, a, b);
            let eq = fx.bcx.fcmp(FloatCC::Eq, a, b);
            fx.bcx.bor(uno, eq)
        }
        (_, Some(cc)) => fx.bcx.fcmp(cc, a, b),
        (_, None) => fx.bcx.iconst(Type::I8, 0),
    };
    if negate {
        let one = fx.bcx.iconst(Type::I8, 1);
        fx.bcx.bxor(hit, one)
    } else {
        hit
    }
}

/// VCMPPS/PD/SS/SD with an AVX predicate (0..32): all-ones lanes where the
/// predicate holds. The scalar forms compare lane 0 and copy the other lanes
/// of the first operand.
fn avx_compare<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, x: CValue<'tcx>, y: CValue<'tcx>, predicate: u8, scalar: bool, ret: CPlace<'tcx>) {
    let l = lanes(fx, x.layout().ty);
    let (px, py) = (mem(fx, x), mem(fx, y));
    let d = dest(fx, ret);
    for i in 0..l.count {
        if scalar && i > 0 {
            let v = read_lane(fx, px, &l, i);
            write_lane(fx, d.ptr, &l, i, v);
            continue;
        }
        let (a, b) = (read_lane(fx, px, &l, i), read_lane(fx, py, &l, i));
        let hit = avx_compare_predicate(fx, a, b, predicate);
        let mask = bool_to_mask(fx, hit, l.ty);
        write_lane(fx, d.ptr, &l, i, mask);
    }
    finish_dest(fx, d);
}

/// Whether an `llvm.x86.<rest>` intrinsic belongs to a CPU feature family
/// exposed at run time by `codegen_cpuid` and `codegen_x86_std_detect_call`.
///
/// Any unhandled intrinsic in an exposed family must fail compilation with
/// `span_fatal` rather than silently lowering to a runtime `abort()`.
fn x86_family_exposed(rest: &str) -> bool {
    x86_family_exposed_with(rest, x86_expose())
}

fn x86_family_exposed_with(rest: &str, expose: X86Expose) -> bool {
    // With AVX-512 exposed, every name of the exposed sub-features (F, VL,
    // BW, DQ, IFMA, VPCLMULQDQ) is reachable. A name of a sub-feature that
    // stays masked (CD, VBMI2, FP16, ...: [`x86_avx512_masked_feature`]) is
    // only reachable from a function that enables that feature, which
    // run-time detection never selects: one Forge does not lower stays an
    // `abort()`, so that a crate with such a function still compiles.
    if expose.avx512
        && x86_avx512_family(rest)
        && x86_avx512_masked_feature(rest).is_none_or(|feature| x86_cpuid_kept_feature_with(feature, expose))
    {
        return true;
    }
    if rest.ends_with(".512") {
        return false;
    }
    // The 128- and 256-bit names of GFNI, VAES and AVX-VNNI: exposed with
    // their feature (a 256-bit `VEX` one also needs the AVX state).
    if let Some(feature) = x86_ext_feature(rest) {
        return x86_cpuid_kept_feature_with(feature, expose) && (expose.avx || !rest.ends_with(".256"));
    }
    if expose.avx && rest.starts_with("avx.") {
        return true;
    }
    if expose.avx2 && rest.starts_with("avx2.") {
        return true;
    }
    if expose.fma && rest.starts_with("fma.") {
        return true;
    }
    // VPCLMULQDQ's `VEX.256` form is exposed with AVX.
    if expose.avx && rest == "pclmulqdq.256" {
        return true;
    }
    // 256-bit variants of other non-AVX families (e.g. VAES) remain hidden
    // behind CPUID masking.
    if rest.ends_with(".256") {
        return false;
    }
    rest.starts_with("sse.")
        || rest.starts_with("sse2.")
        || rest.starts_with("sse3.")
        || rest.starts_with("ssse3.")
        || rest.starts_with("sse41.")
        || rest.starts_with("sse42.")
        || rest == "pclmulqdq"
        || rest.starts_with("pclmulqdq.")
        || rest.starts_with("aesni.")
        || rest.starts_with("sha1")
        || rest.starts_with("sha256")
        || rest.starts_with("bmi.")
        || rest.starts_with("bmi2.")
}

/// The extension of [`X86ExposeGroup::Ext`] or [`X86ExposeGroup::ExtAvx2`]
/// whose functions reach the 128- or 256-bit `llvm.x86.<rest>`: GFNI, VAES
/// (`aesni.*.256`) or AVX-VNNI (the `VEX` forms of `vpdpbusd[s]` and
/// `vpdpwssd[s]`, which `core::arch` declares once for AVX-VNNI and
/// AVX512-VNNI with AVX512VL).
fn x86_ext_feature(rest: &str) -> Option<&'static str> {
    if rest.ends_with(".512") {
        return None;
    }
    if x86_gfni_form(rest) {
        Some("gfni")
    } else if rest.starts_with("aesni.") && rest.ends_with(".256") {
        Some("vaes")
    } else if rest
        .strip_prefix("avx512.vpdp")
        .and_then(|form| form.split_once('.'))
        .is_some_and(|(op, width)| matches!(op, "busd" | "busds" | "wssd" | "wssds") && matches!(width, "128" | "256"))
    {
        Some("avxvnni")
    } else {
        None
    }
}

/// Whether `llvm.x86.<rest>` belongs to the families of the AVX-512,
/// VPCLMULQDQ, VAES and GFNI files of `core::arch` (whose link names are
/// listed in `simd/avx512_link_names.txt`).
fn x86_avx512_family(rest: &str) -> bool {
    rest.starts_with("avx512")
        || rest.ends_with(".512")
        || rest.starts_with("vgf2p8")
        || rest.starts_with("avx2.vpdp")
        || rest == "pclmulqdq.256"
        || (rest.starts_with("aesni.") && rest.ends_with(".256"))
}

/// The `std_detect` name of the CPU feature that `llvm.x86.<rest>`, a name
/// of the AVX-512 families ([`x86_avx512_family`]), needs beyond the
/// AVX-512 group of [`X86_KEPT`]: the feature of the `core::arch` file that
/// declares it. `None` for the names of `avx512f.rs`, `avx512bw.rs`,
/// `avx512dq.rs`, `avx512ifma.rs` and `vpclmulqdq.rs`.
fn x86_avx512_masked_feature(rest: &str) -> Option<&'static str> {
    let has = |prefixes: &[&str]| prefixes.iter().any(|p| rest.starts_with(p));
    Some(if has(&["avx512fp16."]) || (has(&["avx512.sitofp.round.v", "avx512.uitofp.round.v"]) && rest.contains("f16.")) {
        "avx512fp16"
    } else if has(&["avx512bf16."]) {
        "avx512bf16"
    } else if has(&["avx512.conflict."]) {
        "avx512cd"
    } else if has(&["avx512.permvar.qi.", "avx512.vpermi2var.qi.", "avx512.pmultishift.qb."]) {
        "avx512vbmi"
    } else if has(&["avx512.mask.compress.", "avx512.mask.expand."])
        && [".b.", ".w."].iter().any(|lane| rest.contains(lane))
    {
        "avx512vbmi2"
    } else if has(&["avx512.vpshufbitqmb."]) {
        "avx512bitalg"
    } else if has(&["avx512.vp2intersect."]) {
        "avx512vp2intersect"
    } else if has(&["avx512.vpdp"]) {
        "avx512vnni"
    } else if has(&["avx2.vpdpb"]) {
        "avxvnniint8"
    } else if has(&["avx2.vpdpw"]) {
        "avxvnniint16"
    } else if has(&["vgf2p8"]) {
        "gfni"
    } else if has(&["aesni."]) && (rest.ends_with(".256") || rest.ends_with(".512")) {
        "vaes"
    } else {
        return None;
    })
}

/// The AES-NI or VAES operation of `llvm.x86.<rest>` that
/// [`codegen_x86_aes`] lowers (the same in each 128-bit lane), if any.
fn x86_aes_op(rest: &str) -> Option<&str> {
    let op = rest.strip_prefix("aesni.")?;
    let op = op.strip_suffix(".512").or_else(|| op.strip_suffix(".256")).or_else(|| op.strip_suffix(".128")).unwrap_or(op);
    matches!(op, "aesenc" | "aesenclast" | "aesdec" | "aesdeclast" | "aesimc" | "aeskeygenassist").then_some(op)
}


/// Lowers `llvm.x86.*` intrinsics called by `core::arch`.
/// Exposed families fail compilation with `span_fatal` on unhandled intrinsics; hidden families fall back to `abort()`.
fn codegen_x86_intrinsic_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    name: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
    span: Span,
) {
    let op = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| codegen_operand(fx, &args[i].node);
    let write_pair = |fx: &mut FunctionCx<'_, '_, 'tcx>, v0: Value, v1: Value| {
        for (idx, v) in [v0, v1].into_iter().enumerate() {
            let f = ret.place_field(fx, rustc_abi::FieldIdx::from_usize(idx));
            f.write_cvalue(fx, CValue::by_val(v, f.layout()));
        }
    };
    let call_vreg = |fx: &mut FunctionCx<'_, '_, 'tcx>, sym: &str, n: usize, wide: bool| {
        let vty = if wide { Type::V256 } else { Type::V128 };
        let vals: Vec<Value> = (0..n).map(|i| { let v = op(fx, i); load_vreg(fx, v, vty) }).collect();
        let r = fx.lib_call(sym, &vec![vty; n], &[vty], &vals)[0];
        store_vreg(fx, ret, r);
    };
    let rest = name.strip_prefix("llvm.x86.").unwrap();
    if matches!(rest, "sha1msg1" | "sha1msg2" | "sha1nexte" | "sha1rnds4" | "sha256msg1" | "sha256msg2" | "sha256rnds2") {
        return codegen_x86_sha(fx, rest, args, ret);
    }
    if rest.starts_with("vgf2p8") && codegen_x86_gfni(fx, rest, args, ret) { return; }
    if let Some(form) = rest.strip_prefix("avx512.vpdp").or_else(|| rest.strip_prefix("avx2.vpdp")) && codegen_x86_vnni(fx, form, args, ret) { return; }
    if (rest.starts_with("vbcstne") || rest.starts_with("vcvtne")) && codegen_x86_avx_ne_convert(fx, rest, args, ret) { return; }
    if let Some(form) = rest.strip_prefix("avx512bf16.") && codegen_x86_avx512_bf16(fx, form, args, ret) { return; }
    if matches!(rest, "vsha512msg1" | "vsha512msg2" | "vsha512rnds2") { return codegen_x86_sha512(fx, rest, args, ret); }
    if rest.starts_with("vsm3") || rest.starts_with("vsm4") { return codegen_x86_sm3_sm4(fx, rest, args, ret); }
    if let Some(op) = rest.strip_prefix("sse4a.") { return codegen_x86_sse4a(fx, op, args, ret); }
    if let Some(w) = rest.strip_prefix("avx512.vpmadd52l.uq.") { return codegen_x86_madd52(fx, false, w, args, ret); }
    if let Some(w) = rest.strip_prefix("avx512.vpmadd52h.uq.") { return codegen_x86_madd52(fx, true, w, args, ret); }
    if rest == "avx2.gather.d.d.256" && v256_avx2_enabled(fx) {
        let scale = op(fx, 4).load_scalar(fx);
        if let Some(scale @ (1 | 2 | 4 | 8)) = const_int_operand(fx.bcx.func, scale) {
            let base = op(fx, 1).load_scalar(fx);
            let [src, idx, mask] = [0, 2, 3].map(|i| { let v = op(fx, i); load_v256(fx, v) });
            let r = fx.lib_call(&format!("__forge_x86_vpgatherdd_256_{}", scale.trailing_zeros()), &[Type::PTR, Type::V256, Type::V256, Type::V256], &[Type::V256], &[base, src, idx, mask])[0];
            store_v256(fx, ret, r);
            return;
        }
    }
    if avx512::codegen_x86_avx512_f16c(fx, rest, args, ret, span)
        || avx512::codegen_x86_avx512(fx, rest, args, ret)
        || avx512::codegen_x86_avx512_exact(fx, rest, args, ret, span)
    {
        return;
    }
    if rest.starts_with("avx512.pternlog.") { return codegen_x86_pternlog(fx, args, ret); }
    if matches!(rest, "pclmulqdq" | "pclmulqdq.256" | "pclmulqdq.512") {
        let control = op(fx, 2).load_scalar(fx);
        let imm = const_int_operand(fx.bcx.func, control);
        let (x, y) = (op(fx, 0), op(fx, 1));
        if let Some(imm) = imm {
            if rest == "pclmulqdq.512" && avx512::codegen_vpclmulqdq_512(fx, imm as u8, x, y, ret) { return; }
            if rest == "pclmulqdq.256" && v256_allowed() && fn_has_vpclmulqdq(fx) {
                let (a, b) = (load_v256(fx, x), load_v256(fx, y));
                let r = fx.lib_call(&format!("__forge_x86_vpclmulqdq_256_{}", imm & 0x11), &[Type::V256; 2], &[Type::V256], &[a, b])[0];
                store_v256(fx, ret, r);
                return;
            }
        }
        let name = format!("__forge_x86_pclmulqdq_{}", imm.unwrap_or(0) & 0x11);
        let (mut px, mut py) = (mem(fx, x), mem(fx, y));
        if imm.is_none() {
            let c = fx.bcx.int_cast(control, Type::PTR, false);
            let lo = fx.bcx.band_imm(c, 1); let ax = fx.bcx.imul_imm(lo, 8);
            let hi = fx.bcx.band_imm(c, 16); let one = fx.bcx.iconst(Type::PTR, 1); let by = fx.bcx.ushr(hi, one);
            px = px.offset_value(fx, ax);
            py = py.offset_value(fx, by);
        }
        let d = dest(fx, ret);
        for off in (0..ret.layout().size.bytes() as i64).step_by(16) {
            let mut input = |ptr: Pointer| {
                let p = ptr.offset_i64(fx, off);
                if imm.is_some() { p.load(fx, Type::V128, MemFlags::default()) }
                else { let half = p.load(fx, Type::I64, MemFlags::default()); fx.bcx.splat(VecShape::I64x2, half) }
            };
            let (a, b) = (input(px), input(py));
            let r = fx.lib_call(&name, &[Type::V128; 2], &[Type::V128], &[a, b])[0];
            d.ptr.offset_i64(fx, off).store(fx, r, MemFlags::default());
        }
        finish_dest(fx, d);
        return;
    }
    if matches!(rest, "vcvtps2ph.128" | "vcvtps2ph.256") {
        let x = op(fx, 0);
        let count = x.layout().ty.simd_size_and_type(fx.tcx).0;
        let round = op(fx, 1).load_scalar(fx);
        let (f16c, imm) = (has_x86_feature(fx, "f16c"), const_int_operand(fx.bcx.func, round));
        if f16c && imm.is_none() { return codegen_f16c_truncate_dynamic(fx, round, x, ret); }
        let Some(round) = imm.and_then(|r| u8::try_from(r).ok()) else {
            fx.tcx.dcx().span_fatal(span, "F16C rounding mode must be an immediate byte");
        };
        if f16c { return codegen_f16c_convert(fx, false, round, x, ret); }
        let input = CPlace::new_stack_slot(fx, x.layout());
        input.write_cvalue(fx, x);
        let d = dest(fx, ret);
        let (src, dst, z, len) = (input.to_ptr().get_addr(fx), d.ptr.get_addr(fx), fx.bcx.iconst(Type::I8, 0), fx.bcx.iconst(fx.ptr_ty(), ret.layout().size.bytes() as i64));
        fx.bcx.memop(forge_ir::MemOpKind::Set, dst, z, len);
        crate::asm::x86_f16_convert(fx, false, count, round, src, dst);
        finish_dest(fx, d);
        return;
    }
    if matches!(
        rest,
        "sse2.psll.w" | "sse2.psll.d" | "sse2.psll.q" | "sse2.psrl.w" | "sse2.psrl.d" | "sse2.psrl.q" | "sse2.psra.w" | "sse2.psra.d"
            | "avx2.psll.w" | "avx2.psll.d" | "avx2.psll.q" | "avx2.psrl.w" | "avx2.psrl.d" | "avx2.psrl.q" | "avx2.psra.w" | "avx2.psra.d"
    ) {
        let (x, count) = (op(fx, 0), op(fx, 1));
        let ct = vec_ty(fx, count.layout().ty).unwrap();
        let instr = rest.split_once('.').unwrap().1.replace('.', "");
        let b = load_v(fx, count, ct);
        if ret.layout().size.bytes() == 32 {
            if v256_avx2_enabled(fx) {
                let a = load_v256(fx, x);
                let r = fx.lib_call(&format!("__forge_x86_v{instr}_256"), &[Type::V256, Type::V128], &[Type::V256], &[a, b])[0];
                store_v256(fx, ret, r);
            } else {
                let sym = format!("__forge_x86_{instr}");
                let v: Vec<_> = load_chunks(fx, x, 2).into_iter().map(|a| fx.lib_call(&sym, &[Type::V128; 2], &[Type::V128], &[a, b])[0]).collect();
                store_chunks(fx, ret, &v);
            }
            return;
        }
        let vt = vec_ty(fx, x.layout().ty).unwrap();
        let a = load_v(fx, x, vt);
        let r = fx.lib_call(&format!("__forge_x86_{instr}"), &[Type::V128; 2], &[Type::V128], &[a, b])[0];
        store_v(fx, ret, r, vt);
        return;
    }
    if matches!(rest, "sse.cmp.ps" | "sse.cmp.ss" | "sse2.cmp.pd" | "sse2.cmp.sd" | "avx.cmp.ps.256" | "avx.cmp.pd.256") {
        let pred_v = op(fx, 2).load_scalar(fx);
        let pred = const_int_operand(fx.bcx.func, pred_v);
        if rest.starts_with("avx.") || pred.is_some_and(|p| (8..32).contains(&p)) {
            let Some(p) = pred.filter(|p| (0..32).contains(p)) else {
                fx.tcx.dcx().span_fatal(span, "AVX comparison predicate must be an immediate in 0..32");
            };
            if has_x86_feature(fx, "avx") {
                if rest.starts_with("avx.") {
                    let sym = format!("__forge_x86_{}_{p}", if rest.contains(".ps.") { "cmpps_256" } else { "cmppd_256" });
                    return call_vreg(fx, &sym, 2, true);
                }
                let (x, y) = (op(fx, 0), op(fx, 1));
                let vt = vec_ty(fx, x.layout().ty).unwrap();
                let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
                let op_name = match rest { "sse.cmp.ps" => "vcmpps_128", "sse2.cmp.pd" => "vcmppd_128", "sse.cmp.ss" => "vcmpss", _ => "vcmpsd" };
                let r = fx.lib_call(&format!("__forge_x86_{op_name}_{p}"), &[Type::V128; 2], &[Type::V128], &[a, b])[0];
                store_v(fx, ret, r, vt);
                return;
            }
            let (x, y) = (op(fx, 0), op(fx, 1));
            return avx_compare(fx, x, y, p as u8, matches!(rest, "sse.cmp.ss" | "sse2.cmp.sd"), ret);
        }
        let Some(p) = pred.filter(|p| (0..8).contains(p)) else {
            fx.tcx.dcx().span_fatal(span, "legacy SSE comparison predicate must be an immediate in 0..8");
        };
        let (x, y) = (op(fx, 0), op(fx, 1));
        let vt = vec_ty(fx, x.layout().ty).unwrap();
        let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
        let sym = format!("__forge_x86_{}_{p}", rest.split_once('.').unwrap().1.replace('.', ""));
        let r = fx.lib_call(&sym, &[Type::V128; 2], &[Type::V128], &[a, b])[0];
        store_v(fx, ret, r, vt);
        return;
    }
    if let Some(pred) = rest.strip_prefix("sse.").or_else(|| rest.strip_prefix("sse2.")).and_then(|i| i.strip_prefix("comi").or_else(|| i.strip_prefix("ucomi"))) {
        let cc = match pred.split_once('.').map_or(pred, |(p, _)| p) {
            "eq" => FloatCC::Eq, "lt" => FloatCC::Lt, "le" => FloatCC::Le, "gt" => FloatCC::Gt, "ge" => FloatCC::Ge, "neq" => FloatCC::Ne,
            _ => fx.tcx.dcx().span_fatal(span, format!("LLVM intrinsic `{name}` is not supported by rustc_codegen_forge")),
        };
        let (x, y) = (op(fx, 0), op(fx, 1));
        let l = lanes(fx, x.layout().ty);
        let (px, py) = (mem(fx, x), mem(fx, y));
        let (a, b) = (read_lane(fx, px, &l, 0), read_lane(fx, py, &l, 0));
        let c = fx.bcx.fcmp(cc, a, b);
        let r = fx.bcx.int_cast(c, Type::I32, false);
        ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        return;
    }
    // 256-bit AVX forms of lane-wise SSE helpers (native V256 or two 128-bit halves).
    if let Some((helper, arity)) = match rest {
        "avx.min.ps.256" => Some(("minps", 2)), "avx.max.ps.256" => Some(("maxps", 2)),
        "avx.min.pd.256" => Some(("minpd", 2)), "avx.max.pd.256" => Some(("maxpd", 2)),
        "avx.rcp.ps.256" => Some(("rcpps", 1)), "avx.rsqrt.ps.256" => Some(("rsqrtps", 1)),
        "avx.cvt.ps2dq.256" => Some(("cvtps2dq", 1)), "avx.cvtt.ps2dq.256" => Some(("cvttps2dq", 1)),
        "avx.cvt.pd2dq.256" => Some(("cvtpd2dq", 1)), "avx.cvtt.pd2dq.256" => Some(("cvttpd2dq", 1)),
        _ => None,
    } {
        let narrow = helper.ends_with("pd2dq");
        if has_x86_feature(fx, "avx") {
            let sym = format!("__forge_x86_{helper}_256");
            let vals: Vec<_> = (0..arity).map(|i| { let v = op(fx, i); load_v256(fx, v) }).collect();
            let r = fx.lib_call(&sym, &vec![Type::V256; arity], &[if narrow { Type::V128 } else { Type::V256 }], &vals)[0];
            store_vreg(fx, ret, r);
            return;
        }
        let sym = format!("__forge_x86_{helper}");
        let inputs: Vec<Vec<Value>> = (0..arity).map(|i| { let v = op(fx, i); load_chunks(fx, v, 2) }).collect();
        let params = vec![Type::V128; arity];
        let halves: Vec<Value> = (0..2).map(|h| {
            let a: Vec<Value> = inputs.iter().map(|c| c[h]).collect();
            fx.lib_call(&sym, &params, &[Type::V128], &a)[0]
        }).collect();
        if narrow {
            let lows: Vec<_> = halves.into_iter().map(|v| fx.bcx.extract_lane(VecShape::I64x2, v, 0)).collect();
            write_packed_lanes(fx, ret, lows);
        } else {
            store_chunks(fx, ret, &halves);
        }
        return;
    }
    if matches!(
        rest,
        "sse.rcp.ps" | "sse.rcp.ss" | "sse.rsqrt.ps" | "sse.rsqrt.ss" | "sse2.cvtps2dq" | "sse2.cvttps2dq" | "sse2.cvtpd2dq" | "sse2.cvttpd2dq"
            | "sse.min.ps" | "sse.max.ps" | "sse.min.ss" | "sse.max.ss" | "sse2.min.pd" | "sse2.max.pd" | "sse2.min.sd" | "sse2.max.sd"
    ) {
        let arity = if rest.contains(".min.") || rest.contains(".max.") { 2 } else { 1 };
        let (x, rt) = (op(fx, 0), vec_ty(fx, ret.layout().ty).unwrap());
        let vt = vec_ty(fx, x.layout().ty).unwrap();
        let mut vals = vec![load_v(fx, x, vt)];
        if arity == 2 { let y = op(fx, 1); vals.push(load_v(fx, y, vt)); }
        let sym = format!("__forge_x86_{}", rest.split_once('.').unwrap().1.replace('.', ""));
        let r = fx.lib_call(&sym, &vec![Type::V128; arity], &[Type::V128], &vals)[0];
        store_v(fx, ret, r, rt);
        return;
    }
    if matches!(
        rest,
        "sse.cvtss2si" | "sse.cvttss2si" | "sse.cvtss2si64" | "sse.cvttss2si64"
            | "sse2.cvtsd2si" | "sse2.cvttsd2si" | "sse2.cvtsd2si64" | "sse2.cvttsd2si64"
    ) {
        let x = op(fx, 0);
        let vt = vec_ty(fx, x.layout().ty).unwrap();
        let a = load_v(fx, x, vt);
        let instr = rest.split_once('.').unwrap().1;
        let ret_ty = if instr.ends_with("64") { Type::I64 } else { Type::I32 };
        let r = fx.lib_call(&format!("__forge_x86_{instr}"), &[Type::V128], &[ret_ty], &[a])[0];
        ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        return;
    }
    if has_x86_feature(fx, "avx") && let Some(avx_rest) = rest.strip_prefix("avx.") {
        if matches!(avx_rest, "hadd.ps.256" | "hadd.pd.256" | "hsub.ps.256" | "hsub.pd.256" | "addsub.ps.256" | "addsub.pd.256") {
            let (b, e) = avx_rest.strip_suffix(".256").unwrap().split_once('.').unwrap();
            return call_vreg(fx, &format!("__forge_x86_{b}{e}_256"), 2, true);
        }
        if matches!(avx_rest, "blendv.ps.256" | "blendv.pd.256") {
            return call_vreg(fx, if avx_rest.contains(".ps.") { "__forge_x86_blendvps_256" } else { "__forge_x86_blendvpd_256" }, 3, true);
        }
        if matches!(avx_rest, "movmsk.ps.256" | "movmsk.pd.256") {
            let a = { let x = op(fx, 0); load_v256(fx, x) };
            let r = fx.lib_call(if avx_rest.contains(".ps.") { "__forge_x86_movmskps_256" } else { "__forge_x86_movmskpd_256" }, &[Type::V256], &[Type::I32], &[a])[0];
            ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
            return;
        }
        if let Some(tail) = avx_rest.strip_prefix("maskload.").or_else(|| avx_rest.strip_prefix("maskstore."))
            && let Some((elem, wide)) = match tail {
                "ps" => Some(("ps", false)), "pd" => Some(("pd", false)),
                "ps.256" => Some(("ps", true)), "pd.256" => Some(("pd", true)), _ => None,
            }
        {
            let is_load = avx_rest.starts_with("maskload.");
            let sym = format!("__forge_x86_{}_{elem}_{}", if is_load { "maskload" } else { "maskstore" }, if wide { 256 } else { 128 });
            let (ptr, vty) = (op(fx, 0).load_scalar(fx), if wide { Type::V256 } else { Type::V128 });
            let mv = { let m = op(fx, 1); load_vreg(fx, m, vty) };
            if is_load {
                let r = fx.lib_call(&sym, &[fx.ptr_ty(), vty], &[vty], &[ptr, mv])[0];
                store_vreg(fx, ret, r);
            } else {
                let vv = { let v = op(fx, 2); load_vreg(fx, v, vty) };
                fx.lib_call(&sym, &[fx.ptr_ty(), vty, vty], &[], &[ptr, mv, vv]);
            }
            return;
        }
    }
    if has_x86_feature(fx, "fma") && let Some(fma_rest) = rest.strip_prefix("fma.") {
        let (head, wide) = fma_rest.strip_suffix(".256").map_or((fma_rest, false), |h| (h, true));
        if let Some((op_base, elem @ ("ps" | "pd"))) = head.split_once('.')
            && matches!(op_base, "vfmadd" | "vfmsub" | "vfnmadd" | "vfnmsub" | "vfmaddsub" | "vfmsubadd")
        {
            return call_vreg(fx, &format!("__forge_x86_{op_base}_{elem}_{}", if wide { 256 } else { 128 }), 3, wide);
        }
    }
    let (feature, base) = rest.split_once('.').unwrap_or((rest, ""));
    let base = base.trim_end_matches(".128").trim_end_matches(".256");
    if matches!(rest, "avx.vzeroupper" | "avx.vzeroall") { return; }
    if rest == "xgetbv" {
        let xcr = op(fx, 0).load_scalar(fx);
        let r = fx.lib_call("__forge_x86_xgetbv", &[Type::I32], &[Type::I64], &[xcr])[0];
        ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        return;
    }
    if rest == "rdtsc" {
        let r = x86_sys_call(fx, "rdtsc", "\trdtsc\n\tshl rdx, 32\n\tor rax, rdx\n", &[], &[Type::I64]).unwrap();
        ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        return;
    }
    if rest == "rdtscp" {
        let slot = fx.create_stack_slot(4, 4);
        let addr = slot.get_addr(fx);
        let tsc = x86_sys_call(fx, "rdtscp", "\tmov r10, {p}\n\trdtscp\n\tshl rdx, 32\n\tor rax, rdx\n\tmov dword ptr [r10], ecx\n", &[addr], &[Type::I64]).unwrap();
        let aux = slot.load(fx, Type::I32, MemFlags::default());
        return write_pair(fx, tsc, aux);
    }
    if let Some(w) = rest.strip_prefix("rdrand.").or_else(|| rest.strip_prefix("rdseed.")) && matches!(w, "16" | "32" | "64") {
        let insn = &rest[..6];
        let (reg, ty) = match w { "16" => ("ax", Type::I16), "32" => ("eax", Type::I32), _ => ("rax", Type::I64) };
        let slot = fx.create_stack_slot(4, 4);
        let addr = slot.get_addr(fx);
        let ops = format!("\tmov r10, {{p}}\n\t{insn} {reg}\n\tsetc dl\n\tmovzx edx, dl\n\tmov dword ptr [r10], edx\n");
        let v = x86_sys_call(fx, &format!("{insn}{w}"), &ops, &[addr], &[Type::I64]).unwrap();
        let v = if ty == Type::I64 { v } else { fx.bcx.int_cast(v, ty, false) };
        let cf = slot.load(fx, Type::I32, MemFlags::default());
        return write_pair(fx, v, cf);
    }
    if matches!(rest, "fxsave" | "fxsave64" | "fxrstor" | "fxrstor64") {
        let p = op(fx, 0).load_scalar(fx);
        x86_sys_call(fx, rest, &format!("\t{rest} [{{p}}]\n"), &[p], &[]);
        return;
    }
    if matches!(
        rest,
        "xsave" | "xsave64" | "xrstor" | "xrstor64" | "xsaveopt" | "xsaveopt64"
            | "xsavec" | "xsavec64" | "xsaves" | "xsaves64" | "xrstors" | "xrstors64" | "xsetbv"
    ) {
        let (f0, h0, l0) = (op(fx, 0).load_scalar(fx), op(fx, 1).load_scalar(fx), op(fx, 2).load_scalar(fx));
        let (first, hi, lo) = (fx.bcx.int_cast(f0, Type::I64, false), fx.bcx.int_cast(h0, Type::I64, false), fx.bcx.int_cast(l0, Type::I64, false));
        let k32 = fx.bcx.iconst(Type::I64, 32);
        let hi = fx.bcx.ishl(hi, k32);
        let mask = fx.bcx.bor(hi, lo);
        let ops = if rest == "xsetbv" {
            "\tmov rax, {q}\n\tmov rdx, {q}\n\tshr rdx, 32\n\tmov rcx, {p}\n\txsetbv\n".into()
        } else {
            format!("\tmov rax, {{q}}\n\tmov rdx, {{q}}\n\tshr rdx, 32\n\t{rest} [{{p}}]\n")
        };
        x86_sys_call(fx, rest, &ops, &[first, mask], &[]);
        return;
    }
    let packed = match base {
        "pshuf.b" => Some("pshufb"), "pmulhu.w" => Some("pmulhuw"), "pmulh.w" => Some("pmulhw"),
        "psign.b" => Some("psignb"), "psign.w" => Some("psignw"), "psign.d" => Some("psignd"),
        "pmadd.ub.sw" => Some("pmaddubsw"), "pmul.hr.sw" => Some("pmulhrsw"), "packusdw" => Some("packusdw"),
        "pavg.b" => Some("pavgb"), "pavg.w" => Some("pavgw"), "pmadd.wd" => Some("pmaddwd"),
        "psad.bw" => Some("psadbw"), "packsswb" => Some("packsswb"), "packssdw" => Some("packssdw"), "packuswb" => Some("packuswb"),
        _ => None,
    };
    if is_x86_64(fx) && let Some(instr) = packed && matches!(ret.layout().size.bytes(), 16 | 32) {
        if ret.layout().size.bytes() == 16 {
            return call_vreg(fx, &format!("__forge_x86_{instr}"), 2, false);
        }
        if v256_avx2_enabled(fx) {
            return call_vreg(fx, &format!("__forge_x86_v{instr}_256"), 2, true);
        }
        let (x, y) = (op(fx, 0), op(fx, 1));
        let sym = format!("__forge_x86_{instr}");
        let v: Vec<_> = load_chunks(fx, x, 2).into_iter().zip(load_chunks(fx, y, 2)).map(|(a, b)| fx.lib_call(&sym, &[Type::V128; 2], &[Type::V128], &[a, b])[0]).collect();
        store_chunks(fx, ret, &v);
        return;
    }
    match base {
        "packuswb" | "packsswb" | "packusdw" | "packssdw" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (input, output) = (lanes(fx, x.layout().ty), lanes(fx, ret.layout().ty));
            let ((px, py), d) = ((mem(fx, x), mem(fx, y)), dest(fx, ret));
            let bits = output.ty.bits();
            let (min, max) = if base.starts_with("packus") { (0, (1i64 << bits) - 1) } else { (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1) };
            let (min, max) = (fx.bcx.iconst(input.ty, min), fx.bcx.iconst(input.ty, max));
            let per_half = 16 / input.layout.size.bytes();
            for group in 0..input.count / per_half {
                for (side, source) in [(0, px), (per_half, py)] {
                    for i in 0..per_half {
                        let v = read_lane(fx, source, &input, group * per_half + i);
                        let raised = fx.bcx.binary(BinaryOp::Smax, v, min);
                        let clamped = fx.bcx.binary(BinaryOp::Smin, raised, max);
                        let narrow = fx.bcx.int_cast(clamped, output.ty, false);
                        write_lane(fx, d.ptr, &output, 2 * group * per_half + side + i, narrow);
                    }
                }
            }
            finish_dest(fx, d);
        }
        "psllv.d" | "psllv.q" | "psrlv.d" | "psrlv.q" | "psrav.d" => {
            let bytes = ret.layout().size.bytes();
            if (bytes == 32 && v256_avx2_enabled(fx)) || (bytes == 16 && fn_has_avx2(fx)) {
                return call_vreg(fx, &format!("__forge_x86_v{}_{}", base.replace('.', ""), bytes * 8), 2, bytes == 32);
            }
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let ((px, py), d) = ((mem(fx, x), mem(fx, y)), dest(fx, ret));
            let bits = i64::from(l.ty.bits());
            let (top, zero) = (fx.bcx.iconst(l.ty, bits - 1), fx.bcx.iconst(l.ty, 0));
            for i in 0..l.count {
                let (a, n) = (read_lane(fx, px, &l, i), read_lane(fx, py, &l, i));
                let wide = fx.bcx.icmp_imm(IntCC::Uge, n, bits);
                let in_range = fx.bcx.select(wide, top, n);
                let v = match base { "psllv.d" | "psllv.q" => fx.bcx.ishl(a, in_range), "psrav.d" => fx.bcx.sshr(a, in_range), _ => fx.bcx.ushr(a, in_range) };
                let v = if base == "psrav.d" { v } else { fx.bcx.select(wide, zero, v) };
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "pmulhu.w" | "pmulh.w" => {
            let signed = base == "pmulh.w";
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let ((px, py), d, sh) = ((mem(fx, x), mem(fx, y)), dest(fx, ret), fx.bcx.iconst(Type::I32, 16));
            for i in 0..l.count {
                let (ra, rb) = (read_lane(fx, px, &l, i), read_lane(fx, py, &l, i));
                let (a, b) = (fx.bcx.int_cast(ra, Type::I32, signed), fx.bcx.int_cast(rb, Type::I32, signed));
                let p = fx.bcx.imul(a, b); let hi = fx.bcx.ushr(p, sh); let v = fx.bcx.int_cast(hi, l.ty, false);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "pmadd.wd" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (l, rl) = (lanes(fx, x.layout().ty), lanes(fx, ret.layout().ty));
            let ((px, py), d) = ((mem(fx, x), mem(fx, y)), dest(fx, ret));
            for i in 0..rl.count {
                let mut sum = fx.bcx.iconst(Type::I32, 0);
                for j in [2 * i, 2 * i + 1] {
                    let (ra, rb) = (read_lane(fx, px, &l, j), read_lane(fx, py, &l, j));
                    let (a, b) = (fx.bcx.int_cast(ra, Type::I32, true), fx.bcx.int_cast(rb, Type::I32, true));
                    let p = fx.bcx.imul(a, b); sum = fx.bcx.iadd(sum, p);
                }
                write_lane(fx, d.ptr, &rl, i, sum);
            }
            finish_dest(fx, d);
        }
        "psign.b" | "psign.w" | "psign.d" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let ((px, py), d, zero) = ((mem(fx, x), mem(fx, y)), dest(fx, ret), fx.bcx.iconst(l.ty, 0));
            for i in 0..l.count {
                let (a, b) = (read_lane(fx, px, &l, i), read_lane(fx, py, &l, i));
                let (neg, is_neg, is_z) = (fx.bcx.isub(zero, a), fx.bcx.icmp_imm(IntCC::Slt, b, 0), fx.bcx.icmp_imm(IntCC::Eq, b, 0));
                let v = fx.bcx.select(is_neg, neg, a); let v = fx.bcx.select(is_z, zero, v);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "pavg.b" | "pavg.w" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let ((px, py), d, one) = ((mem(fx, x), mem(fx, y)), dest(fx, ret), fx.bcx.iconst(Type::I32, 1));
            for i in 0..l.count {
                let (ra, rb) = (read_lane(fx, px, &l, i), read_lane(fx, py, &l, i));
                let (a, b) = (fx.bcx.int_cast(ra, Type::I32, false), fx.bcx.int_cast(rb, Type::I32, false));
                let s = fx.bcx.iadd(a, b); let s = fx.bcx.iadd_imm(s, 1); let s = fx.bcx.ushr(s, one); let v = fx.bcx.int_cast(s, l.ty, false);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "pmadd.ub.sw" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (l, rl) = (lanes(fx, x.layout().ty), lanes(fx, ret.layout().ty));
            let ((px, py), d) = ((mem(fx, x), mem(fx, y)), dest(fx, ret));
            let (min, max) = (fx.bcx.iconst(Type::I32, -32768), fx.bcx.iconst(Type::I32, 32767));
            for i in 0..rl.count {
                let mut sum = fx.bcx.iconst(Type::I32, 0);
                for j in [2 * i, 2 * i + 1] {
                    let (ra, rb) = (read_lane(fx, px, &l, j), read_lane(fx, py, &l, j));
                    let (a, b) = (fx.bcx.int_cast(ra, Type::I32, false), fx.bcx.int_cast(rb, Type::I32, true));
                    let p = fx.bcx.imul(a, b); sum = fx.bcx.iadd(sum, p);
                }
                let s = fx.bcx.binary(BinaryOp::Smax, sum, min); let s = fx.bcx.binary(BinaryOp::Smin, s, max); let v = fx.bcx.int_cast(s, rl.ty, false);
                write_lane(fx, d.ptr, &rl, i, v);
            }
            finish_dest(fx, d);
        }
        "pmul.hr.sw" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let ((px, py), d) = ((mem(fx, x), mem(fx, y)), dest(fx, ret));
            let (c14, c1) = (fx.bcx.iconst(Type::I32, 14), fx.bcx.iconst(Type::I32, 1));
            for i in 0..l.count {
                let (ra, rb) = (read_lane(fx, px, &l, i), read_lane(fx, py, &l, i));
                let (a, b) = (fx.bcx.int_cast(ra, Type::I32, true), fx.bcx.int_cast(rb, Type::I32, true));
                let p = fx.bcx.imul(a, b); let p = fx.bcx.sshr(p, c14); let p = fx.bcx.iadd_imm(p, 1); let p = fx.bcx.sshr(p, c1);
                let v = fx.bcx.int_cast(p, l.ty, false);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "phadd.w" | "phadd.d" | "phadd.sw" | "phsub.w" | "phsub.d" | "phsub.sw"
            if ret.layout().size.bytes() == 32 && v256_avx2_enabled(fx) =>
        {
            call_vreg(fx, &format!("__forge_x86_v{}_256", base.replace('.', "")), 2, true);
        }
        "permd" | "permps" | "vpermilvar.ps" | "vpermilvar.pd" => {
            let bytes = ret.layout().size.bytes();
            if matches!(base, "permd" | "permps") && bytes == 32 && v256_avx2_enabled(fx) {
                return call_vreg(fx, if base == "permps" { "__forge_x86_vpermps_256" } else { "__forge_x86_vpermd_256" }, 2, true);
            }
            if has_x86_feature(fx, "avx") && matches!(base, "vpermilvar.ps" | "vpermilvar.pd") && (bytes == 16 || (bytes == 32 && v256_enabled(fx))) {
                return call_vreg(fx, &format!("__forge_x86_permilvar_{}_{}", if base.ends_with(".ps") { "ps" } else { "pd" }, bytes * 8), 2, bytes == 32);
            }
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (l, il) = (lanes(fx, x.layout().ty), lanes(fx, y.layout().ty));
            let ((px, py), d, ptr) = ((mem(fx, x), mem(fx, y)), dest(fx, ret), fx.ptr_ty());
            let (size, data) = (l.layout.size.bytes(), px.get_addr(fx));
            let per_half = 16 / size;
            for i in 0..l.count {
                let rk = read_lane(fx, py, &il, i);
                let k = fx.bcx.int_cast(rk, ptr, false);
                let k = match base {
                    "permd" | "permps" => fx.bcx.band_imm(k, 7),
                    "vpermilvar.ps" => fx.bcx.band_imm(k, 3),
                    _ => { let one = fx.bcx.iconst(ptr, 1); let k = fx.bcx.ushr(k, one); fx.bcx.band_imm(k, 1) }
                };
                let k = if base.starts_with("perm") { k } else { fx.bcx.iadd_imm(k, (i / per_half * per_half) as i64) };
                let off = fx.bcx.imul_imm(k, size as i64); let at = fx.bcx.iadd(data, off);
                let v = fx.bcx.load(l.ty, MemFlags::NOTRAP, at, 0);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "ptestz" | "ptestc" | "ptestnzc" | "vtestz.ps" | "vtestc.ps" | "vtestnzc.ps" | "vtestz.pd" | "vtestc.pd" | "vtestnzc.pd" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let size = x.layout().size.bytes();
            let native_sym = if matches!(base, "ptestz" | "ptestc" | "ptestnzc") && size == 32 && v256_enabled(fx) {
                Some((format!("__forge_x86_v{base}_256"), Type::V256))
            } else if base.starts_with("vtest") && has_x86_feature(fx, "avx") && (size == 16 || (size == 32 && v256_enabled(fx))) {
                Some((format!("__forge_x86_{}_{}", base.replace('.', "_"), size * 8), if size == 32 { Type::V256 } else { Type::V128 }))
            } else {
                None
            };
            if let Some((sym, vty)) = native_sym {
                let (a, b) = (load_vreg(fx, x, vty), load_vreg(fx, y, vty));
                let r = fx.lib_call(&sym, &[vty; 2], &[Type::I32], &[a, b])[0];
                ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
                return;
            }
            let (px, py) = (mem(fx, x), mem(fx, y));
            let bits: i64 = if base.ends_with(".ps") { 0x8000_0000_8000_0000_u64 as i64 } else if base.ends_with(".pd") { i64::MIN } else { -1 };
            let (mut and, mut andn, ones) = (fx.bcx.iconst(Type::I64, 0), fx.bcx.iconst(Type::I64, 0), fx.bcx.iconst(Type::I64, -1));
            for off in (0..size).step_by(8) {
                let a = px.offset_i64(fx, off as i64).load(fx, Type::I64, MemFlags::default());
                let rb = py.offset_i64(fx, off as i64).load(fx, Type::I64, MemFlags::default());
                let b = fx.bcx.band_imm(rb, bits);
                let ab = fx.bcx.band(a, b); and = fx.bcx.bor(and, ab);
                let na = fx.bcx.bxor(a, ones); let nb = fx.bcx.band(na, b); andn = fx.bcx.bor(andn, nb);
            }
            let flag = if base.starts_with("vtestz") || base == "ptestz" {
                fx.bcx.icmp_imm(IntCC::Eq, and, 0)
            } else if base.starts_with("vtestc") || base == "ptestc" {
                fx.bcx.icmp_imm(IntCC::Eq, andn, 0)
            } else {
                let (nz, nc) = (fx.bcx.icmp_imm(IntCC::Ne, and, 0), fx.bcx.icmp_imm(IntCC::Ne, andn, 0));
                fx.bcx.band(nz, nc)
            };
            let r = fx.bcx.int_cast(flag, Type::I32, false);
            ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        }
        "phminposuw" => {
            if is_x86_64(fx) && ret.layout().size.bytes() == 16 { return call_vreg(fx, "__forge_x86_phminposuw", 1, false); }
            let x = op(fx, 0);
            let (l, px, d) = (lanes(fx, x.layout().ty), mem(fx, x), dest(fx, ret));
            let (mut min, mut index) = (read_lane(fx, px, &l, 0), fx.bcx.iconst(l.ty, 0));
            for i in 1..l.count {
                let v = read_lane(fx, px, &l, i);
                let lower = fx.bcx.icmp(IntCC::Ult, v, min);
                min = fx.bcx.select(lower, v, min);
                let at = fx.bcx.iconst(l.ty, i as i64);
                index = fx.bcx.select(lower, at, index);
            }
            write_lane(fx, d.ptr, &l, 0, min);
            write_lane(fx, d.ptr, &l, 1, index);
            let zero = fx.bcx.iconst(l.ty, 0);
            for i in 2..l.count { write_lane(fx, d.ptr, &l, i, zero); }
            finish_dest(fx, d);
        }
        "psad.bw" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (l, rl) = (lanes(fx, x.layout().ty), lanes(fx, ret.layout().ty));
            let ((px, py), d) = ((mem(fx, x), mem(fx, y)), dest(fx, ret));
            for i in 0..rl.count {
                let mut sum = fx.bcx.iconst(Type::I64, 0);
                for j in 8 * i..8 * i + 8 {
                    let (a, b) = (read_lane(fx, px, &l, j), read_lane(fx, py, &l, j));
                    let (hi, lo) = (fx.bcx.binary(BinaryOp::Umax, a, b), fx.bcx.binary(BinaryOp::Umin, a, b));
                    let diff = fx.bcx.isub(hi, lo); let w = fx.bcx.int_cast(diff, Type::I64, false);
                    sum = fx.bcx.iadd(sum, w);
                }
                write_lane(fx, d.ptr, &rl, i, sum);
            }
            finish_dest(fx, d);
        }
        "pshuf.b" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let ((px, py), d, ptr) = ((mem(fx, x), mem(fx, y)), dest(fx, ret), fx.ptr_ty());
            let (tbase, kbase, dbase) = (px.get_addr(fx), py.get_addr(fx), d.ptr.get_addr(fx));
            let (head, exit) = (fx.bcx.create_block(), fx.bcx.create_block());
            let i = fx.bcx.append_block_param(head, ptr);
            let start = fx.bcx.iconst(ptr, 0);
            fx.bcx.jump(head, &[start]);
            fx.bcx.switch_to_block(head);
            let ka = fx.bcx.iadd(kbase, i); let k = fx.bcx.load(Type::I8, MemFlags::NOTRAP, ka, 0);
            let k64 = fx.bcx.int_cast(k, Type::PTR, false);
            let (zero, low, grp) = (fx.bcx.icmp_imm(IntCC::Ugt, k64, 127), fx.bcx.band_imm(k64, 15), fx.bcx.band_imm(i, !15));
            let a = fx.bcx.iadd(tbase, grp); let a = fx.bcx.iadd(a, low);
            let lv = fx.bcx.load(Type::I8, MemFlags::NOTRAP, a, 0); let z = fx.bcx.iconst(Type::I8, 0);
            let v = fx.bcx.select(zero, z, lv);
            let da = fx.bcx.iadd(dbase, i); fx.bcx.store(MemFlags::default(), v, da, 0);
            let next = fx.bcx.iadd_imm(i, 1); let more = fx.bcx.icmp_imm(IntCC::Ult, next, l.count as i64);
            fx.bcx.brif(more, head, &[next], exit, &[]);
            fx.bcx.switch_to_block(exit);
            finish_dest(fx, d);
        }
        "mpsadbw" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let control = op(fx, 2).load_scalar(fx);
            let imm = const_int_operand(fx.bcx.func, control);
            if is_x86_64(fx) && let Some(c) = imm && matches!(ret.layout().size.bytes(), 16 | 32) {
                if ret.layout().size.bytes() == 16 {
                    let (a, b) = (x.load_scalar(fx), y.load_scalar(fx));
                    let r = fx.lib_call(&format!("__forge_x86_mpsadbw_{}", (c as u8) & 7), &[Type::V128; 2], &[Type::V128], &[a, b])[0];
                    ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
                } else if v256_avx2_enabled(fx) {
                    let (a, b) = (load_v256(fx, x), load_v256(fx, y));
                    let r = fx.lib_call(&format!("__forge_x86_vmpsadbw_256_{}", (c as u8) & 0x3f), &[Type::V256; 2], &[Type::V256], &[a, b])[0];
                    store_v256(fx, ret, r);
                } else {
                    let v: Vec<_> = load_chunks(fx, x, 2).into_iter().zip(load_chunks(fx, y, 2)).enumerate().map(|(h, (a, b))| {
                        fx.lib_call(&format!("__forge_x86_mpsadbw_{}", ((c as u64) >> (3 * h)) & 7), &[Type::V128; 2], &[Type::V128], &[a, b])[0]
                    }).collect();
                    store_chunks(fx, ret, &v);
                }
                return;
            }
            let ((px, py), d) = ((mem(fx, x), mem(fx, y)), dest(fx, ret));
            for half in 0..ret.layout().size.bytes() as i64 / 16 {
                let (mut pa, mut pb) = (px.offset_i64(fx, 16 * half), py.offset_i64(fx, 16 * half));
                if let Some(imm) = imm {
                    let m = ((imm as u64) >> (3 * half)) & 7;
                    pa = pa.offset_i64(fx, (m & 4) as i64);
                    pb = pb.offset_i64(fx, (m & 3) as i64 * 4);
                } else {
                    let (cp, sh) = (fx.bcx.int_cast(control, Type::PTR, false), fx.bcx.iconst(Type::PTR, 3 * half));
                    let c = fx.bcx.ushr(cp, sh);
                    let (ao, bo0) = (fx.bcx.band_imm(c, 4), fx.bcx.band_imm(c, 3));
                    let bo = fx.bcx.imul_imm(bo0, 4);
                    pa = pa.offset_value(fx, ao); pb = pb.offset_value(fx, bo);
                }
                let a: Vec<Value> = (0..11).map(|i| pa.offset_i64(fx, i).load(fx, Type::I8, MemFlags::default())).collect();
                let b: Vec<Value> = (0..4).map(|i| pb.offset_i64(fx, i).load(fx, Type::I8, MemFlags::default())).collect();
                for j in 0..8usize {
                    let mut sum = fx.bcx.iconst(Type::I16, 0);
                    for k in 0..4usize {
                        let (hi, lo) = (fx.bcx.binary(BinaryOp::Umax, a[j + k], b[k]), fx.bcx.binary(BinaryOp::Umin, a[j + k], b[k]));
                        let diff = fx.bcx.isub(hi, lo); let w = fx.bcx.int_cast(diff, Type::I16, false);
                        sum = fx.bcx.iadd(sum, w);
                    }
                    d.ptr.offset_i64(fx, 16 * half + 2 * j as i64).store(fx, sum, MemFlags::default());
                }
            }
            finish_dest(fx, d);
        }
        "ldu.dq" => {
            let addr = op(fx, 0).load_scalar(fx);
            match ret.layout().size.bytes() {
                16 => { let v = fx.bcx.load(Type::V128, MemFlags::default(), addr, 0); ret.write_cvalue(fx, CValue::by_val(v, ret.layout())); }
                32 if v256_enabled(fx) => { let v = fx.bcx.load(Type::V256, MemFlags::default(), addr, 0); store_v256(fx, ret, v); }
                32 => {
                    let (lo, hi) = (fx.bcx.load(Type::V128, MemFlags::default(), addr, 0), fx.bcx.load(Type::V128, MemFlags::default(), addr, 16));
                    store_chunks(fx, ret, &[lo, hi]);
                }
                bytes => {
                    let d = dest(fx, ret);
                    let (dst, len) = (d.ptr.get_addr(fx), fx.bcx.iconst(fx.ptr_ty(), bytes as i64));
                    fx.bcx.memop(forge_ir::MemOpKind::Copy, dst, addr, len);
                    finish_dest(fx, d);
                }
            }
        }
        "ldmxcsr" | "stmxcsr" | "clflush" if (feature == "sse" && base != "clflush") || (feature == "sse2" && base == "clflush") => {
            let p = op(fx, 0).load_scalar(fx);
            x86_sys_call(fx, base, &format!("\t{base} {} ptr [{{p}}]\n", if base == "clflush" { "byte" } else { "dword" }), &[p], &[]);
        }
        "maskmov.dqu" if feature == "sse2" => {
            let (x, m, dst) = (op(fx, 0), op(fx, 1), op(fx, 2).load_scalar(fx));
            let (abase, mbase, ptr) = (mem(fx, x).get_addr(fx), mem(fx, m).get_addr(fx), fx.ptr_ty());
            let (head, store, next, exit) = (fx.bcx.create_block(), fx.bcx.create_block(), fx.bcx.create_block(), fx.bcx.create_block());
            let i = fx.bcx.append_block_param(head, ptr);
            let start = fx.bcx.iconst(ptr, 0);
            fx.bcx.jump(head, &[start]);
            fx.bcx.switch_to_block(head);
            let ma = fx.bcx.iadd(mbase, i); let k = fx.bcx.load(Type::I8, MemFlags::NOTRAP, ma, 0);
            let k64 = fx.bcx.int_cast(k, ptr, false); let sel = fx.bcx.icmp_imm(IntCC::Ugt, k64, 127);
            fx.bcx.brif(sel, store, &[], next, &[]);
            fx.bcx.switch_to_block(store);
            let aa = fx.bcx.iadd(abase, i); let v = fx.bcx.load(Type::I8, MemFlags::NOTRAP, aa, 0);
            let da = fx.bcx.iadd(dst, i); fx.bcx.store(MemFlags::default(), v, da, 0);
            fx.bcx.jump(next, &[]);
            fx.bcx.switch_to_block(next);
            let n = fx.bcx.iadd_imm(i, 1); let more = fx.bcx.icmp_imm(IntCC::Ult, n, 16);
            fx.bcx.brif(more, head, &[n], exit, &[]);
            fx.bcx.switch_to_block(exit);
        }
        "bextr.32" | "bextr.64" | "bextri.u32" | "bextri.u64" | "bzhi.32" | "bzhi.64" | "pdep.32" | "pdep.64" | "pext.32" | "pext.64" => {
            let (x, y) = (op(fx, 0).load_scalar(fx), op(fx, 1).load_scalar(fx));
            let ty = fx.bcx.ty(x);
            let (bmi_feat, stem) = if base.starts_with("bextr") { ("bmi1", "bextr") } else if base.starts_with("bzhi") { ("bmi2", "bzhi") } else if base.starts_with("pdep") { ("bmi2", "pdep") } else { ("bmi2", "pext") };
            if has_x86_feature(fx, bmi_feat) && matches!(ty, Type::I32 | Type::I64) {
                let y = if fx.bcx.ty(y) == ty { y } else { fx.bcx.int_cast(y, ty, false) };
                let r = fx.lib_call(&format!("__forge_x86_{stem}_{}", ty.bits()), &[ty, ty], &[ty], &[x, y])[0];
                ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
                return;
            }
            let r = match stem {
                "bextr" => {
                    let (start, eight, zero) = (fx.bcx.band_imm(y, 0xFF), fx.bcx.iconst(ty, 8), fx.bcx.iconst(ty, 0));
                    let len0 = fx.bcx.ushr(y, eight); let len = fx.bcx.band_imm(len0, 0xFF);
                    let (sh, past) = (fx.bcx.ushr(x, start), fx.bcx.icmp_imm(IntCC::Uge, start, i64::from(ty.bits())));
                    let shifted = fx.bcx.select(past, zero, sh);
                    low_bits(fx, shifted, len)
                }
                "bzhi" => { let n = fx.bcx.band_imm(y, 0xFF); low_bits(fx, x, n) }
                _ => {
                    let deposit = stem == "pdep";
                    let (head, exit) = (fx.bcx.create_block(), fx.bcx.create_block());
                    let (i, acc, k, r) = (fx.bcx.append_block_param(head, ty), fx.bcx.append_block_param(head, ty), fx.bcx.append_block_param(head, ty), fx.bcx.append_block_param(exit, ty));
                    let zero = fx.bcx.iconst(ty, 0);
                    fx.bcx.jump(head, &[zero, zero, zero]);
                    fx.bcx.switch_to_block(head);
                    let m = fx.bcx.ushr(y, i); let selected = fx.bcx.band_imm(m, 1);
                    let (from, to) = if deposit { (k, i) } else { (i, k) };
                    let b0 = fx.bcx.ushr(x, from); let b1 = fx.bcx.band(b0, selected); let bit = fx.bcx.ishl(b1, to);
                    let (acc, k, next) = (fx.bcx.bor(acc, bit), fx.bcx.iadd(k, selected), fx.bcx.iadd_imm(i, 1));
                    let more = fx.bcx.icmp_imm(IntCC::Ult, next, i64::from(ty.bits()));
                    fx.bcx.brif(more, head, &[next, acc, k], exit, &[acc]);
                    fx.bcx.switch_to_block(exit);
                    r
                }
            };
            ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        }
        "round.ps" | "round.pd" | "round.ss" | "round.sd" => {
            let scalar = matches!(base, "round.ss" | "round.sd");
            let (x, src, imm) = if scalar { (op(fx, 0), op(fx, 1), op(fx, 2)) } else { (op(fx, 0), op(fx, 0), op(fx, 1)) };
            let imm = imm.load_scalar(fx);
            let imm_const = const_int_operand(fx.bcx.func, imm);
            if is_x86_64(fx) && let Some(c) = imm_const && (ret.layout().size.bytes() == 16 || (!scalar && ret.layout().size.bytes() == 32)) {
                let suffix = &base["round.".len()..];
                let name = format!("__forge_x86_round{suffix}_{}", c as u8);
                if scalar {
                    let (a, b) = (x.load_scalar(fx), src.load_scalar(fx));
                    let r = fx.lib_call(&name, &[Type::V128; 2], &[Type::V128], &[a, b])[0];
                    ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
                } else if ret.layout().size.bytes() == 16 {
                    let a = x.load_scalar(fx);
                    let r = fx.lib_call(&name, &[Type::V128], &[Type::V128], &[a])[0];
                    ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
                } else if has_x86_feature(fx, "avx") {
                    let a = load_v256(fx, x);
                    let r = fx.lib_call(&format!("__forge_x86_round{suffix}_256_{}", c as u8), &[Type::V256], &[Type::V256], &[a])[0];
                    store_v256(fx, ret, r);
                } else {
                    let v: Vec<_> = load_chunks(fx, x, 2).into_iter().map(|a| fx.lib_call(&name, &[Type::V128], &[Type::V128], &[a])[0]).collect();
                    store_chunks(fx, ret, &v);
                }
                return;
            }
            let imm = fx.bcx.int_cast(imm, Type::I32, false);
            let mode = match imm_const {
                Some(i) => Err(if i & 4 != 0 { 0 } else { (i & 3) as usize }),
                None => {
                    let (low, bit, z) = (fx.bcx.band_imm(imm, 3), fx.bcx.band_imm(imm, 4), fx.bcx.iconst(Type::I32, 0));
                    let mxcsr = fx.bcx.icmp_imm(IntCC::Ne, bit, 0);
                    Ok(fx.bcx.select(mxcsr, z, low))
                }
            };
            let modes = [UnaryOp::Nearest, UnaryOp::Floor, UnaryOp::Ceil, UnaryOp::FTrunc];
            let (l, px, ps, d) = (lanes(fx, x.layout().ty), mem(fx, x), mem(fx, src), dest(fx, ret));
            for i in 0..l.count {
                let r = if scalar && i > 0 {
                    read_lane(fx, px, &l, i)
                } else {
                    let v = read_lane(fx, ps, &l, i);
                    match mode {
                        Err(k) => fx.bcx.unary(modes[k], l.ty, v),
                        Ok(mode) => modes.iter().enumerate().skip(1).fold(fx.bcx.unary(modes[0], l.ty, v), |r, (k, &u)| {
                            let rounded = fx.bcx.unary(u, l.ty, v);
                            let hit = fx.bcx.icmp_imm(IntCC::Eq, mode, k as i64);
                            fx.bcx.select(hit, rounded, r)
                        }),
                    }
                };
                write_lane(fx, d.ptr, &l, i, r);
            }
            finish_dest(fx, d);
        }
        "cvtsd2ss" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let ((l, yl), (px, py), d) = ((lanes(fx, x.layout().ty), lanes(fx, y.layout().ty)), (mem(fx, x), mem(fx, y)), dest(fx, ret));
            let low0 = read_lane(fx, py, &yl, 0); let low = fx.bcx.unary(UnaryOp::FDemote, Type::F32, low0);
            write_lane(fx, d.ptr, &l, 0, low);
            for i in 1..l.count { let v = read_lane(fx, px, &l, i); write_lane(fx, d.ptr, &l, i, v); }
            finish_dest(fx, d);
        }
        "insertps" => {
            let (x, y, imm) = (op(fx, 0), op(fx, 1), op(fx, 2).load_scalar(fx));
            if is_x86_64(fx) && let Some(c) = const_int_operand(fx.bcx.func, imm) && ret.layout().size.bytes() == 16 {
                let (a, b) = (x.load_scalar(fx), y.load_scalar(fx));
                let r = fx.lib_call(&format!("__forge_x86_insertps_{}", c as u8), &[Type::V128; 2], &[Type::V128], &[a, b])[0];
                ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
                return;
            }
            let (imm, l, px, py, d) = (fx.bcx.int_cast(imm, Type::I32, false), lanes(fx, x.layout().ty), mem(fx, x), mem(fx, y), dest(fx, ret));
            let (c6, c4) = (fx.bcx.iconst(Type::I32, 6), fx.bcx.iconst(Type::I32, 4));
            let f0 = fx.bcx.ushr(imm, c6); let from = fx.bcx.band_imm(f0, 3);
            let t0 = fx.bcx.ushr(imm, c4); let to = fx.bcx.band_imm(t0, 3);
            let picked = (1..l.count).fold(read_lane(fx, py, &l, 0), |acc, k| {
                let v = read_lane(fx, py, &l, k); let hit = fx.bcx.icmp_imm(IntCC::Eq, from, k as i64);
                fx.bcx.select(hit, v, acc)
            });
            let zero = fx.bcx.f32const(0.0);
            for i in 0..l.count {
                let vx = read_lane(fx, px, &l, i); let here = fx.bcx.icmp_imm(IntCC::Eq, to, i as i64);
                let v = fx.bcx.select(here, picked, vx); let clr = imm_bit(fx, imm, i as i64); let v = fx.bcx.select(clr, zero, v);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "dpps" | "dppd" | "dp.ps" => {
            let (x, y, imm) = (op(fx, 0), op(fx, 1), op(fx, 2).load_scalar(fx));
            if is_x86_64(fx) && let Some(c) = const_int_operand(fx.bcx.func, imm) && (ret.layout().size.bytes() == 16 || (base != "dppd" && ret.layout().size.bytes() == 32)) {
                let helper = if base == "dppd" { "dppd" } else { "dpps" };
                let name = format!("__forge_x86_{helper}_{}", c as u8);
                if ret.layout().size.bytes() == 16 {
                    let (a, b) = (x.load_scalar(fx), y.load_scalar(fx));
                    let r = fx.lib_call(&name, &[Type::V128; 2], &[Type::V128], &[a, b])[0];
                    ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
                } else if has_x86_feature(fx, "avx") {
                    let (a, b) = (load_v256(fx, x), load_v256(fx, y));
                    let r = fx.lib_call(&format!("__forge_x86_dpps_256_{}", c as u8), &[Type::V256; 2], &[Type::V256], &[a, b])[0];
                    store_v256(fx, ret, r);
                } else {
                    let v: Vec<_> = load_chunks(fx, x, 2).into_iter().zip(load_chunks(fx, y, 2)).map(|(a, b)| fx.lib_call(&name, &[Type::V128; 2], &[Type::V128], &[a, b])[0]).collect();
                    store_chunks(fx, ret, &v);
                }
                return;
            }
            let (imm, l, px, py, d) = (fx.bcx.int_cast(imm, Type::I32, false), lanes(fx, x.layout().ty), mem(fx, x), mem(fx, y), dest(fx, ret));
            let (group, zero) = if l.ty == Type::F64 { (2, fx.bcx.f64const(0.0)) } else { (4, fx.bcx.f32const(0.0)) };
            for start in (0..l.count).step_by(group as usize) {
                let mut products: Vec<Value> = (0..group).map(|k| {
                    let (a, b) = (read_lane(fx, px, &l, start + k), read_lane(fx, py, &l, start + k));
                    let p = fx.bcx.binary(BinaryOp::Fmul, a, b); let used = imm_bit(fx, imm, 4 + k as i64);
                    fx.bcx.select(used, p, zero)
                }).collect();
                while products.len() > 1 {
                    products = products.chunks(2).map(|p| fx.bcx.binary(BinaryOp::Fadd, p[0], p[1])).collect();
                }
                for k in 0..group {
                    let w = imm_bit(fx, imm, k as i64); let v = fx.bcx.select(w, products[0], zero);
                    write_lane(fx, d.ptr, &l, start + k, v);
                }
            }
            finish_dest(fx, d);
        }
        _ if x86_aes_op(rest).is_some() => codegen_x86_aes(fx, x86_aes_op(rest).unwrap_or_default(), args, ret),
        "gather.d.d" | "gather.d.q" | "gather.q.d" | "gather.q.q" | "gather.d.ps" | "gather.d.pd" | "gather.q.ps" | "gather.q.pd" => {
            let (src, offsets, mask) = (op(fx, 0), op(fx, 2), op(fx, 3));
            let (base_ptr, ptr_ty, raw_scale) = (op(fx, 1).load_scalar(fx), fx.ptr_ty(), op(fx, 4).load_scalar(fx));
            let scale = fx.bcx.int_cast(raw_scale, ptr_ty, false);
            let (rl, il) = (lanes(fx, ret.layout().ty), lanes(fx, offsets.layout().ty));
            let (n, esz) = (rl.count.min(il.count), rl.layout.size.bytes());
            let et = if esz == 4 { Type::I32 } else { Type::I64 };
            let (ps, po, pm) = (mem(fx, src), mem(fx, offsets), mem(fx, mask));
            let gathered: Vec<_> = (0..n).map(|i| {
                let roff = po.offset_i64(fx, (i * il.layout.size.bytes()) as i64).load(fx, il.ty, MemFlags::default());
                let off = fx.bcx.int_cast(roff, ptr_ty, true); let soff = fx.bcx.imul(off, scale); let addr = fx.bcx.iadd(base_ptr, soff);
                let rm = pm.offset_i64(fx, (i * esz) as i64).load(fx, et, MemFlags::default());
                let take = fx.bcx.icmp_imm(IntCC::Slt, rm, 0);
                (addr, take, ps.offset_i64(fx, (i * esz) as i64).load(fx, et, MemFlags::default()))
            }).collect();
            let (d, zero) = (dest(fx, ret), fx.bcx.iconst(et, 0));
            for i in n..rl.count { d.ptr.offset_i64(fx, (i * esz) as i64).store(fx, zero, MemFlags::default()); }
            for (i, (addr, take, s)) in gathered.into_iter().enumerate() {
                let at = (i as u64 * esz) as i64;
                d.ptr.offset_i64(fx, at).store(fx, s, MemFlags::default());
                let (lb, nb) = (fx.bcx.create_block(), fx.bcx.create_block());
                fx.bcx.brif(take, lb, &[], nb, &[]);
                fx.bcx.seal_block(lb); fx.bcx.switch_to_block(lb);
                let v = fx.bcx.load(et, MemFlags::default(), addr, 0);
                d.ptr.offset_i64(fx, at).store(fx, v, MemFlags::default());
                fx.bcx.jump(nb, &[]); fx.bcx.seal_block(nb); fx.bcx.switch_to_block(nb);
            }
            finish_dest(fx, d);
        }
        _ if feature == "sse42" && base.starts_with("pcmp") => codegen_x86_pcmpstr(fx, base.trim_end_matches("128"), args, ret, span),
        "crc32.32.8" | "crc32.32.16" | "crc32.32.32" | "crc32.64.64" => {
            let (crc, v) = (op(fx, 0).load_scalar(fx), op(fx, 1).load_scalar(fx));
            if is_x86_64(fx) {
                let (sym, acc_ty, src_ty) = match base {
                    "crc32.32.8" => ("__forge_x86_crc32_8", Type::I32, Type::I8),
                    "crc32.32.16" => ("__forge_x86_crc32_16", Type::I32, Type::I16),
                    "crc32.32.32" => ("__forge_x86_crc32_32", Type::I32, Type::I32),
                    _ => ("__forge_x86_crc32_64", Type::I64, Type::I64),
                };
                let crc = if fx.bcx.ty(crc) == acc_ty { crc } else { fx.bcx.int_cast(crc, acc_ty, false) };
                let v = if fx.bcx.ty(v) == src_ty { v } else { fx.bcx.int_cast(v, src_ty, false) };
                let r = fx.lib_call(sym, &[acc_ty, src_ty], &[acc_ty], &[crc, v])[0];
                ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
            } else {
                let bits = fx.bcx.ty(v).bits();
                let wide = if bits == 64 { Type::I64 } else { Type::I32 };
                let v = fx.bcx.int_cast(v, wide, false);
                let mut crc = fx.bcx.int_cast(crc, wide, false);
                if wide == Type::I64 { crc = fx.bcx.band_imm(crc, 0xFFFF_FFFF); }
                let (mut c, one, poly, zero) = (fx.bcx.bxor(crc, v), fx.bcx.iconst(wide, 1), fx.bcx.iconst(wide, 0x82F6_3B78), fx.bcx.iconst(wide, 0));
                for _ in 0..bits {
                    let low = fx.bcx.band(c, one); let set = fx.bcx.icmp_imm(IntCC::Ne, low, 0);
                    let sh = fx.bcx.ushr(c, one); let mask = fx.bcx.select(set, poly, zero);
                    c = fx.bcx.bxor(sh, mask);
                }
                if wide == Type::I64 { c = fx.bcx.band_imm(c, 0xFFFF_FFFF); }
                ret.write_cvalue(fx, CValue::by_val(c, ret.layout()));
            }
        }
        _ if x86_family_exposed(rest)
            || (x86_avx512_family(rest) && x86_avx512_masked_feature(rest).is_none() && fx.tcx.sess.internal_target_features.contains(&rustc_span::Symbol::intern("avx512f"))) =>
        {
            let global_avx512 = x86_avx512_family(rest) && x86_avx512_masked_feature(rest).is_none() && fx.tcx.sess.internal_target_features.contains(&rustc_span::Symbol::intern("avx512f"));
            let hint = if x86_ext_feature(rest).is_some() {
                " (to build anyway, set FORGE_X86_EXPOSE=avx,avx2,fma,avx512: GFNI, VAES and AVX-VNNI are then masked at run time and this call is an unreachable abort())"
            } else if global_avx512 {
                " (without --no-llvm-fallback, forge compiles this crate with LLVM; or disable AVX-512 with -Ctarget-feature=-avx512f)"
            } else if x86_avx512_family(rest) {
                " (to build anyway, set FORGE_X86_EXPOSE=avx,avx2,fma,ext: AVX-512 is then masked at run time and this call is an unreachable abort())"
            } else {
                ""
            };
            fx.tcx.dcx().span_fatal(span, format!("LLVM intrinsic `{name}` is not supported by rustc_codegen_forge{hint}"));
        }
        _ => {
            for i in 0..args.len() { op(fx, i); }
            let abort = fx.mcx.lib_func("abort", &[], &[]);
            fx.bcx.call(abort, &[], &[]);
        }
    }
}

/// Whether bit `bit` of the i32 immediate `imm` is set.
fn imm_bit(fx: &mut FunctionCx<'_, '_, '_>, imm: Value, bit: i64) -> Value {
    let masked = fx.bcx.band_imm(imm, 1 << bit);
    fx.bcx.icmp_imm(IntCC::Ne, masked, 0)
}

/// `pcmp{i,e}str{i,m,a,c,o,s,z}` (`base` without the `128`): IntRes2 of the
/// SDM's packed string compare as a bit mask over the elements of `b`, built
/// from one vector compare per element of `a`, then the selected result.
fn codegen_x86_pcmpstr<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    base: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
    span: Span,
) {
    let spec = base.strip_prefix("pcmp").unwrap_or("");
    let explicit = spec.starts_with('e');
    let kind = spec.chars().last().unwrap_or('i');
    let arg = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| codegen_operand(fx, &args[i].node);
    let (ia, ib, iimm) = if explicit { (0, 2, 4) } else { (0, 1, 2) };
    let imm = arg(fx, iimm).load_scalar(fx);
    let Some(imm) = const_int_operand(fx.bcx.func, imm).map(|v| v as u8) else {
        fx.tcx.dcx().span_fatal(span, "SSE4.2 string compare control must be an immediate byte");
    };
    let (a, b) = (arg(fx, ia).load_scalar(fx), arg(fx, ib).load_scalar(fx));
    let (words, signed, mode, polarity) = (imm & 1 != 0, imm & 2 != 0, (imm >> 2) & 3, (imm >> 4) & 3);
    let n: i64 = if words { 8 } else { 16 };
    let full: i64 = (1 << n) - 1;
    let (shape, lane_ty) = if words { (VecShape::I16x8, Type::I16) } else { (VecShape::I8x16, Type::I8) };
    let c32 = |fx: &mut FunctionCx<'_, '_, 'tcx>, v: i64| fx.bcx.iconst(Type::I32, v);

    // Number of valid elements: up to the first zero, or |length| saturated.
    let mut lengths = [c32(fx, 0); 2];
    for (k, (v, len_arg)) in [(a, ia + 1), (b, ib + 1)].into_iter().enumerate() {
        lengths[k] = if explicit {
            let len = arg(fx, len_arg).load_scalar(fx);
            let negative = fx.bcx.icmp_imm(IntCC::Slt, len, 0);
            let negated = fx.bcx.unary(UnaryOp::Ineg, Type::I32, len);
            let abs = fx.bcx.select(negative, negated, len);
            let limit = c32(fx, n);
            fx.bcx.binary(BinaryOp::Umin, abs, limit)
        } else {
            let zero = fx.bcx.vconst(0);
            let is_zero = fx.bcx.vicmp(IntCC::Eq, shape, v, zero);
            let m = fx.bcx.vbitmask(shape, is_zero);
            let end = c32(fx, 1 << n);
            let m = fx.bcx.bor(m, end);
            fx.bcx.unary(UnaryOp::Ctz, Type::I32, m)
        };
    }
    let [la, lb] = lengths;
    let one = c32(fx, 1);
    let valid = |fx: &mut FunctionCx<'_, '_, 'tcx>, len: Value| {
        let bit = fx.bcx.ishl(one, len);
        fx.bcx.isub(bit, one)
    };
    let (av, bv) = (valid(fx, la), valid(fx, lb));
    let (full_c, all_ones) = (c32(fx, full), c32(fx, -1));
    // All ones if element `i` of `a` is valid, else zero.
    let a_valid = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: i64| {
        let k = c32(fx, i);
        let s = fx.bcx.ushr(av, k);
        let bit = fx.bcx.band_imm(s, 1);
        fx.bcx.unary(UnaryOp::Ineg, Type::I32, bit)
    };
    let splat_a = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: i64| {
        let lane = fx.bcx.extract_lane(shape, a, i as u8);
        fx.bcx.splat(shape, lane)
    };
    let cmp = |fx: &mut FunctionCx<'_, '_, 'tcx>, cc: IntCC, x: Value, y: Value| {
        let m = fx.bcx.vicmp(cc, shape, x, y);
        fx.bcx.vbitmask(shape, m)
    };
    let (ge, le) = if signed { (IntCC::Sge, IntCC::Sle) } else { (IntCC::Uge, IntCC::Ule) };

    let mut r1 = c32(fx, 0);
    match mode {
        // Equal any: some valid element of `a` equals the valid element of `b`.
        0 => {
            for i in 0..n {
                let s = splat_a(fx, i);
                let m = cmp(fx, IntCC::Eq, s, b);
                let m = fx.bcx.band(m, bv);
                let ok = a_valid(fx, i);
                let m = fx.bcx.band(m, ok);
                r1 = fx.bcx.bor(r1, m);
            }
        }
        // Ranges: a[i] <= b[j] <= a[i + 1] for a pair of valid elements.
        1 => {
            for i in (0..n).step_by(2) {
                let (lo, hi) = (splat_a(fx, i), splat_a(fx, i + 1));
                let (g, l) = (cmp(fx, ge, b, lo), cmp(fx, le, b, hi));
                let m = fx.bcx.band(g, l);
                let m = fx.bcx.band(m, bv);
                let (v0, v1) = (a_valid(fx, i), a_valid(fx, i + 1));
                let ok = fx.bcx.band(v0, v1);
                let m = fx.bcx.band(m, ok);
                r1 = fx.bcx.bor(r1, m);
            }
        }
        // Equal each: equal where both are valid, true where both are invalid.
        2 => {
            let e = cmp(fx, IntCC::Eq, a, b);
            let both = fx.bcx.band(av, bv);
            let e = fx.bcx.band(e, both);
            let (na, nb) = (fx.bcx.bxor(av, full_c), fx.bcx.bxor(bv, full_c));
            let neither = fx.bcx.band(na, nb);
            r1 = fx.bcx.bor(e, neither);
        }
        // Equal ordered: `a` (up to its length) occurs in `b` at offset j. An
        // invalid element of `a` matches anything; a valid one needs a valid `b`.
        _ => {
            r1 = full_c;
            for i in 0..n {
                let s = splat_a(fx, i);
                let m = cmp(fx, IntCC::Eq, s, b);
                let m = fx.bcx.band(m, bv);
                let ok = a_valid(fx, i);
                let m = fx.bcx.band(m, ok);
                let not_ok = fx.bcx.bxor(ok, all_ones);
                let free = fx.bcx.band(not_ok, full_c);
                let m = fx.bcx.bor(m, free);
                let k = c32(fx, i);
                let m = fx.bcx.ushr(m, k);
                // Offsets j with j + i >= n are not compared.
                let beyond = c32(fx, full & !((1 << (n - i)) - 1));
                let m = fx.bcx.bor(m, beyond);
                r1 = fx.bcx.band(r1, m);
            }
        }
    }
    let r2 = match polarity {
        1 => fx.bcx.bxor(r1, full_c),
        3 => fx.bcx.bxor(r1, bv),
        _ => r1,
    };

    let flag = |fx: &mut FunctionCx<'_, '_, 'tcx>, v: Value| {
        let v = fx.bcx.int_cast(v, Type::I32, false);
        ret.write_cvalue(fx, CValue::by_val(v, ret.layout()));
    };
    let nonzero = fx.bcx.icmp_imm(IntCC::Ne, r2, 0);
    match kind {
        // Index of the first (or last) set bit, or the element count.
        'i' => {
            let first = fx.bcx.unary(UnaryOp::Ctz, Type::I32, r2);
            let pick = if imm & 0x40 != 0 {
                let lz = fx.bcx.unary(UnaryOp::Clz, Type::I32, r2);
                let top = c32(fx, 31);
                fx.bcx.isub(top, lz)
            } else {
                first
            };
            let count = c32(fx, n);
            let idx = fx.bcx.select(nonzero, pick, count);
            ret.write_cvalue(fx, CValue::by_val(idx, ret.layout()));
        }
        // The bits of IntRes2, or each expanded to a whole element.
        'm' => {
            let d = dest(fx, ret);
            let zero = fx.bcx.vconst(0);
            d.ptr.store(fx, zero, MemFlags::default());
            if imm & 0x40 == 0 {
                let bits = fx.bcx.int_cast(r2, Type::I16, false);
                d.ptr.store(fx, bits, MemFlags::default());
            } else {
                let size = lane_ty.bits() as i64 / 8;
                for k in 0..n {
                    let kc = c32(fx, k);
                    let s = fx.bcx.ushr(r2, kc);
                    let bit = fx.bcx.band_imm(s, 1);
                    let m = fx.bcx.unary(UnaryOp::Ineg, Type::I32, bit);
                    let m = fx.bcx.int_cast(m, lane_ty, false);
                    d.ptr.offset_i64(fx, k * size).store(fx, m, MemFlags::default());
                }
            }
            finish_dest(fx, d);
        }
        // CF: IntRes2 is not zero.
        'c' => flag(fx, nonzero),
        // OF: IntRes2[0].
        'o' => {
            let bit = fx.bcx.band_imm(r2, 1);
            flag(fx, bit);
        }
        // SF: `a` is shorter than the element count.
        's' => {
            let cn = c32(fx, n);
            let short = fx.bcx.icmp(IntCC::Ult, la, cn);
            flag(fx, short);
        }
        // ZF: `b` is shorter than the element count.
        'z' => {
            let cn = c32(fx, n);
            let short = fx.bcx.icmp(IntCC::Ult, lb, cn);
            flag(fx, short);
        }
        // "Above": CF and ZF both clear.
        _ => {
            let cn = c32(fx, n);
            let long = fx.bcx.icmp(IntCC::Uge, lb, cn);
            let zero = fx.bcx.icmp_imm(IntCC::Eq, r2, 0);
            let above = fx.bcx.band(long, zero);
            flag(fx, above);
        }
    }
}


enum WideChunkPlan {
    Two([usize; 2], [u8; 16]),
    Four { lo: ([usize; 2], [u8; 16]), hi: ([usize; 2], [u8; 16]), merge: [u8; 16] },
}

fn plan_wide_shuffle_chunks(
    in_count: u64,
    in_chunks: u64,
    out_count: u64,
    out_chunks: u64,
    lane_bytes: u64,
    indices: &[u32],
) -> Option<Vec<WideChunkPlan>> {
    let mut plan = Vec::with_capacity(out_chunks as usize);
    for h in 0..out_chunks {
        let mut srcs: smallvec::SmallVec<[usize; 4]> = smallvec::SmallVec::new();
        let mut entries = [(0usize, 0u8); 16];
        for i in 0..out_count {
            let lane = (h * out_count + i) as usize;
            let kk = u64::from(indices[lane]);
            if kk >= 2 * in_count * in_chunks {
                return None;
            }
            let (c, o) = ((kk * lane_bytes / 16) as usize, kk * lane_bytes % 16);
            let sidx = match srcs.iter().position(|&x| x == c) {
                Some(p) => p,
                None if srcs.len() < 4 => {
                    srcs.push(c);
                    srcs.len() - 1
                }
                None => return None,
            };
            for b in 0..lane_bytes {
                entries[(i * lane_bytes + b) as usize] = (sidx, (o + b) as u8);
            }
        }
        if srcs.len() <= 2 {
            let mut idx = [0u8; 16];
            for (b, &(sidx, off)) in entries.iter().enumerate() {
                idx[b] = (sidx * 16) as u8 + off;
            }
            let first = srcs[0];
            plan.push(WideChunkPlan::Two([first, srcs.get(1).copied().unwrap_or(first)], idx));
        } else {
            let mut lo_idx = [0u8; 16];
            let mut hi_idx = [0u8; 16];
            let mut merge = [0u8; 16];
            for (b, &(sidx, off)) in entries.iter().enumerate() {
                if sidx < 2 {
                    lo_idx[b] = (sidx * 16) as u8 + off;
                    merge[b] = b as u8;
                } else {
                    hi_idx[b] = ((sidx - 2) * 16) as u8 + off;
                    merge[b] = 16 + b as u8;
                }
            }
            plan.push(WideChunkPlan::Four {
                lo: ([srcs[0], srcs[1]], lo_idx),
                hi: ([srcs[2], srcs.get(3).copied().unwrap_or(srcs[2])], hi_idx),
                merge,
            });
        }
    }
    Some(plan)
}

fn emit_wide_shuffle_chunks<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    x: CValue<'tcx>,
    y: CValue<'tcx>,
    in_chunks: u64,
    plan: &[WideChunkPlan],
    ret: CPlace<'tcx>,
) {
    let (a, b) = (load_chunks(fx, x, in_chunks), load_chunks(fx, y, in_chunks));
    let all: Vec<Value> = a.into_iter().chain(b).collect();
    let v: Vec<Value> = plan
        .iter()
        .map(|chunk| match *chunk {
            WideChunkPlan::Two([p, q], idx) => fx.bcx.shuffle(all[p], all[q], idx),
            WideChunkPlan::Four { lo: ([p0, q0], i0), hi: ([p1, q1], i1), merge } => {
                let t0 = fx.bcx.shuffle(all[p0], all[q0], i0);
                let t1 = fx.bcx.shuffle(all[p1], all[q1], i1);
                fx.bcx.shuffle(t0, t1, merge)
            }
        })
        .collect();
    store_chunks(fx, ret, &v);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum X86Tier { Native, Exact, Fatal }

    fn x86_avx512_tier(rest: &str) -> Option<X86Tier> {
        if !x86_avx512_family(rest) { return None; }
        let width = |p: &str| rest.strip_prefix(p).is_some_and(|w| matches!(w, "128" | "256" | "512"));
        let native = rest == "avx512.mask.compress.store.d.512"
            || width("avx512.vpmadd52l.uq.") || width("avx512.vpmadd52h.uq.")
            || matches!(rest, "avx512.vpdpbusd.128" | "avx512.vpdpbusd.256" | "avx2.vpdpbusd.128" | "avx2.vpdpbusd.256"
                | "pclmulqdq.256" | "pclmulqdq.512" | "avx512bf16.dpbf16ps.512")
            || rest.strip_prefix("avx512.").is_some_and(avx512::is_tier1);
        let exact = rest.strip_prefix("avx512.vpdp").or_else(|| rest.strip_prefix("avx2.vpdp")).is_some_and(x86_vnni_form)
            || rest.strip_prefix("avx512bf16.").is_some_and(x86_bf16_form)
            || x86_gfni_form(rest) || x86_aes_op(rest).is_some()
            || avx512::is_f16c(rest) || avx512::is_exact(rest);
        Some(if native { X86Tier::Native } else if exact { X86Tier::Exact } else { X86Tier::Fatal })
    }

    const REGS: [CpuidReg; 4] = [CpuidReg::Eax, CpuidReg::Ebx, CpuidReg::Ecx, CpuidReg::Edx];

    fn mask_cpuid(leaf: u32, sub: u32, [eax, ebx, ecx, edx]: [u32; 4], expose: X86Expose) -> [u32; 4] {
        let keep = |l, s, r| x86_cpuid_keep_mask_for(l, s, r, expose);
        match (leaf, sub) {
            (1, _) => [eax, ebx, ecx & keep(1, 0, CpuidReg::Ecx), edx],
            (7, 0) => [
                if REGS.iter().any(|&r| keep(7, 1, r) != 0) { eax.min(1) } else { 0 },
                ebx & keep(7, 0, CpuidReg::Ebx),
                ecx & keep(7, 0, CpuidReg::Ecx),
                0,
            ],
            (7, 1) => REGS.map(|r| [eax, ebx, ecx, edx][r as usize] & keep(7, 1, r)),
            (7, _) => [0; 4],
            (0x8000_0001, _) => [eax, ebx, ecx & keep(0x8000_0001, 0, CpuidReg::Ecx), edx],
            _ => [eax, ebx, ecx, edx],
        }
    }

    #[test]
    fn wasm_simd128_and_relaxed_simd_imports_are_registered() {
        use forge_ir::wasm_intrinsic::{WASM_INTRINSICS, WasmIntrinsicKind as K, lookup};

        let simd128 = [
            ("llvm.wasm.anytrue.v16i8", 0x53, 1, true), ("llvm.wasm.alltrue.v16i8", 0x63, 1, true),
            ("llvm.wasm.avgr.unsigned.v16i8", 0x7B, 2, false),
            ("llvm.wasm.extadd.pairwise.signed.v8i16", 0x7C, 1, false),
            ("llvm.wasm.extadd.pairwise.unsigned.v8i16", 0x7D, 1, false),
            ("llvm.wasm.extadd.pairwise.signed.v4i32", 0x7E, 1, false),
            ("llvm.wasm.extadd.pairwise.unsigned.v4i32", 0x7F, 1, false),
            ("llvm.wasm.alltrue.v8i16", 0x83, 1, true), ("llvm.wasm.avgr.unsigned.v8i16", 0x9B, 2, false),
            ("llvm.wasm.alltrue.v4i32", 0xA3, 1, true), ("llvm.wasm.dot", 0xBA, 2, false),
            ("llvm.wasm.alltrue.v2i64", 0xC3, 1, true),
            ("llvm.minimum.v4f32", 0xE8, 2, false), ("llvm.maximum.v4f32", 0xE9, 2, false),
            ("llvm.minimum.v2f64", 0xF4, 2, false), ("llvm.maximum.v2f64", 0xF5, 2, false),
        ];
        for (llvm, opcode, arity, ret_i32) in simd128 {
            let intr = lookup(wasm_simd128_import(llvm).unwrap()).unwrap();
            assert_eq!(intr.kind, K::Simd128 { opcode, arity, ret_i32 }, "{llvm}");
            assert!(intr.pure, "{llvm}");
        }
        assert_eq!(WASM_INTRINSICS.iter().filter(|i| matches!(i.kind, K::Simd128 { .. })).count(), simd128.len());
        for bad in [
            "llvm.wasm.bitmask.v16i8", "llvm.minnum.v4f32", "llvm.maxnum.v2f64", "llvm.wasm.bitselect.v16i8",
            "llvm.wasm.swizzle", "llvm.wasm.q15mulr.sat.signed", "llvm.wasm.relaxed.swizzle",
            "llvm.wasm.memory.size.i32", "llvm.wasm.",
        ] {
            assert_eq!(wasm_simd128_import(bad), None, "{bad}");
        }

        let relaxed = [
            ("llvm.wasm.relaxed.swizzle", 0x100, 2), ("llvm.wasm.relaxed.trunc.signed", 0x101, 1),
            ("llvm.wasm.relaxed.trunc.unsigned", 0x102, 1), ("llvm.wasm.relaxed.trunc.signed.zero", 0x103, 1),
            ("llvm.wasm.relaxed.trunc.unsigned.zero", 0x104, 1), ("llvm.wasm.relaxed.madd.v4f32", 0x105, 3),
            ("llvm.wasm.relaxed.nmadd.v4f32", 0x106, 3), ("llvm.wasm.relaxed.madd.v2f64", 0x107, 3),
            ("llvm.wasm.relaxed.nmadd.v2f64", 0x108, 3), ("llvm.wasm.relaxed.laneselect.v16i8", 0x109, 3),
            ("llvm.wasm.relaxed.laneselect.v8i16", 0x10A, 3), ("llvm.wasm.relaxed.laneselect.v4i32", 0x10B, 3),
            ("llvm.wasm.relaxed.laneselect.v2i64", 0x10C, 3), ("llvm.wasm.relaxed.min.v4f32", 0x10D, 2),
            ("llvm.wasm.relaxed.max.v4f32", 0x10E, 2), ("llvm.wasm.relaxed.min.v2f64", 0x10F, 2),
            ("llvm.wasm.relaxed.max.v2f64", 0x110, 2), ("llvm.wasm.relaxed.q15mulr.signed", 0x111, 2),
            ("llvm.wasm.relaxed.dot.i8x16.i7x16.signed", 0x112, 2),
            ("llvm.wasm.relaxed.dot.i8x16.i7x16.add.signed", 0x113, 3),
        ];
        for (llvm, opcode, arity) in relaxed {
            let intr = lookup(wasm_relaxed_simd_import(llvm).unwrap()).unwrap();
            assert_eq!(intr.kind, K::RelaxedSimd { opcode, arity }, "{llvm}");
            assert!(intr.pure, "{llvm}");
        }
        assert_eq!(WASM_INTRINSICS.iter().filter(|i| matches!(i.kind, K::RelaxedSimd { .. })).count(), relaxed.len());
        for bad in [
            "llvm.wasm.relaxed.madd", "llvm.wasm.relaxed.madd.v8f32", "llvm.wasm.relaxed.laneselect.v4f32",
            "llvm.wasm.relaxed.", "llvm.wasm.swizzle", "llvm.wasm.memory.size.i32", "relaxed.swizzle",
        ] {
            assert_eq!(wasm_relaxed_simd_import(bad), None, "{bad}");
        }
    }

    #[test]
    fn neon_words_xar_fallback_and_const_int_operand() {
        use forge_interp::{Interpreter, Val};
        use forge_ir::builder::{FunctionBuilder, SsaState};
        use forge_ir::{Function, Linkage, Module, Signature};

        assert_eq!(saturating_word(true, true, 8), 0x4E20_0C00);
        assert_eq!(saturating_word(true, false, 8), 0x6E20_0C00);
        assert_eq!(saturating_word(false, true, 16), 0x4E60_2C00);
        assert_eq!(saturating_word(false, false, 64), 0x6EE0_2C00);
        assert_eq!(fused_word(VecShape::F32x4), 0x4E20_CC00);
        assert_eq!(fused_word(VecShape::F64x2), 0x4E60_CC00);
        for (left, bits, bytes, imm, want) in [
            (true, 8, 8, 0, 0x2F08_5400), (true, 8, 8, 3, 0x2F0B_5400), (true, 8, 8, 7, 0x2F0F_5400),
            (true, 8, 16, 0, 0x6F08_5400), (true, 8, 16, 5, 0x6F0D_5400),
            (true, 16, 8, 0, 0x2F10_5400), (true, 16, 8, 15, 0x2F1F_5400), (true, 16, 16, 1, 0x6F11_5400),
            (true, 32, 8, 0, 0x2F20_5400), (true, 32, 8, 31, 0x2F3F_5400), (true, 32, 16, 12, 0x6F2C_5400),
            (true, 64, 16, 0, 0x6F40_5400), (true, 64, 16, 63, 0x6F7F_5400),
            (true, 64, 8, 0, 0x7F40_5400), (true, 64, 8, 1, 0x7F41_5400), (true, 64, 8, 63, 0x7F7F_5400),
            (false, 8, 8, 1, 0x2F0F_4400), (false, 8, 8, 8, 0x2F08_4400), (false, 8, 16, 3, 0x6F0D_4400),
            (false, 16, 8, 1, 0x2F1F_4400), (false, 16, 8, 16, 0x2F10_4400), (false, 16, 16, 7, 0x6F19_4400),
            (false, 32, 8, 1, 0x2F3F_4400), (false, 32, 8, 32, 0x2F20_4400), (false, 32, 16, 13, 0x6F33_4400),
            (false, 64, 16, 1, 0x6F7F_4400), (false, 64, 16, 64, 0x6F40_4400),
            (false, 64, 8, 1, 0x7F7F_4400), (false, 64, 8, 64, 0x7F40_4400),
        ] {
            assert_eq!(shift_insert_word(left, bits, bytes, imm), want);
        }

        // XAR fallback IR semantics.
        let sig = Signature::new(&[Type::V128, Type::V128, Type::I64], &[Type::V128]);
        let mut m = Module::new();
        let id = m.decls.declare_func("xar_fb", sig.clone(), Linkage::Export);
        let mut f = Function::new("xar_fb".to_owned(), sig);
        let mut ssa = SsaState::default();
        let mut bcx = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = bcx.create_block();
        let (a, b, n) = (bcx.append_block_param(entry, Type::V128), bcx.append_block_param(entry, Type::V128), bcx.append_block_param(entry, Type::I64));
        bcx.switch_to_block(entry);
        bcx.seal_block(entry);
        let out = emit_xar_fallback(&mut bcx, a, b, n);
        bcx.ret(&[out]);
        m.define_func(id, f);
        forge_ir::verify::verify_module(&m).unwrap();
        let mut interp = Interpreter::new(&m);
        let (a_lo, a_hi, b_lo, b_hi) = (0x0123_4567_89ab_cdefu64, 0xfedc_ba98_7654_3210u64, 0x5555_5555_5555_5555u64, 0xaaaa_aaaa_aaaa_aaaau64);
        let (va, vb) = (Val::new(Type::V128, u128::from(a_lo) | (u128::from(a_hi) << 64)), Val::new(Type::V128, u128::from(b_lo) | (u128::from(b_hi) << 64)));
        for imm in [0u32, 1, 7, 32, 63] {
            let got = interp.call("xar_fb", &[va, vb, Val::i64(i64::from(imm))]).unwrap()[0].bits;
            assert_eq!(got, u128::from((a_lo ^ b_lo).rotate_right(imm)) | (u128::from((a_hi ^ b_hi).rotate_right(imm)) << 64), "imm={imm}");
        }

        // const_int_operand unwraps trunc/uext/sext chains.
        let mut f = Function::new("const_cast".to_owned(), Signature::new(&[Type::I32], &[]));
        let mut ssa = SsaState::default();
        let mut bcx = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = bcx.create_block();
        let param = bcx.append_block_param(entry, Type::I32);
        bcx.switch_to_block(entry);
        bcx.seal_block(entry);
        let c_pos = bcx.iconst(Type::I32, 0x15);
        let trunc_pos = bcx.int_cast(c_pos, Type::I8, false);
        let uext_pos = bcx.int_cast(trunc_pos, Type::I32, false);
        let c_hi = bcx.iconst(Type::I32, 0x185);
        let trunc_hi = bcx.int_cast(c_hi, Type::I8, false);
        let uext_hi = bcx.int_cast(trunc_hi, Type::I32, false);
        let sext_hi = bcx.int_cast(trunc_hi, Type::I32, true);
        let sext_trunc = bcx.int_cast(sext_hi, Type::I8, false);
        let sext_64 = bcx.int_cast(trunc_hi, Type::I64, true);
        let param_trunc = bcx.int_cast(param, Type::I8, false);
        for (v, want) in [
            (c_pos, Some(0x15)), (trunc_pos, Some(0x15)), (uext_pos, Some(0x15)),
            (trunc_hi, Some(0x85)), (uext_hi, Some(0x85)), (sext_hi, Some(0xFFFF_FF85u32 as i64)),
            (sext_trunc, Some(0x85)), (sext_64, Some(-123)), (param, None), (param_trunc, None),
        ] {
            assert_eq!(const_int_operand(bcx.func, v), want);
        }
    }

    #[test]
    fn wasm_simd_predicates_and_backend_compile() {
        for (op, shape, ok) in [
            (BinaryOp::Iadd, VecShape::I32x4, true), (BinaryOp::Imul, VecShape::I64x2, true),
            (BinaryOp::Imul, VecShape::I8x16, false), (BinaryOp::Ishl, VecShape::I32x4, false),
            (BinaryOp::Sshr, VecShape::I64x2, false), (BinaryOp::Ushr, VecShape::I32x4, false),
            (BinaryOp::Smin, VecShape::I32x4, true), (BinaryOp::Umin, VecShape::I64x2, false),
            (BinaryOp::Swizzle, VecShape::I8x16, true), (BinaryOp::Swizzle, VecShape::I32x4, false),
            (BinaryOp::Sqrdmulh, VecShape::I16x8, true), (BinaryOp::Sqrdmulh, VecShape::I32x4, false),
            (BinaryOp::Fmin, VecShape::F64x2, true),
        ] {
            assert_eq!(wasm_supports_vbinary(op, shape), ok);
        }
        for (op, shape, ok) in [
            (UnaryOp::Bnot, VecShape::I64x2, true), (UnaryOp::Ineg, VecShape::I64x2, true),
            (UnaryOp::Ineg, VecShape::F32x4, false), (UnaryOp::Popcnt, VecShape::I8x16, true),
            (UnaryOp::Popcnt, VecShape::I32x4, false), (UnaryOp::Round, VecShape::F32x4, false),
            (UnaryOp::Nearest, VecShape::F64x2, true), (UnaryOp::SToF, VecShape::F32x4, true),
            (UnaryOp::UToF, VecShape::F64x2, false), (UnaryOp::FToUSat, VecShape::I32x4, true),
            (UnaryOp::FToSSat, VecShape::I64x2, false),
        ] {
            assert_eq!(wasm_supports_vunary(op, shape), ok);
        }
        assert!(wasm_supports_vicmp(IntCC::Ult, VecShape::I32x4) && wasm_supports_vicmp(IntCC::Slt, VecShape::I64x2));
        assert!(!wasm_supports_vicmp(IntCC::Ult, VecShape::I64x2) && !wasm_supports_vicmp(IntCC::Eq, VecShape::F32x4));
        assert!(wasm_supports_vfcmp(FloatCC::Lt, VecShape::F64x2) && !wasm_supports_vfcmp(FloatCC::Eq, VecShape::I32x4));
        assert!(wasm_supports_vreduce(BinaryOp::Iadd, VecShape::I32x4) && wasm_supports_vreduce(BinaryOp::Fadd, VecShape::F64x2));
        assert!(!wasm_supports_vreduce(BinaryOp::Smin, VecShape::I32x4) && !wasm_supports_vreduce(BinaryOp::Fmax, VecShape::F32x4));

        #[cfg(feature = "backend")]
        {
            use forge_ir::builder::{FunctionBuilder, SsaState};
            use forge_ir::{Function, Linkage, Module, Signature};

            let define_fn = |m: &mut Module, name: &str, ret_ty: Type, ptr_32: bool, body: &dyn Fn(&mut FunctionBuilder<'_>, Value, Value) -> Value| {
                let sig = Signature::new(&[Type::V128; 2], &[ret_ty]);
                let id = m.declare_func(name, sig.clone(), Linkage::Export);
                let mut f = Function::new_with_ptr(name, sig, ptr_32);
                let mut ssa = SsaState::default();
                let mut bcx = FunctionBuilder::new(&mut f, &mut ssa);
                let entry = bcx.create_block();
                let [a, b] = [(); 2].map(|_| bcx.append_block_param(entry, Type::V128));
                bcx.switch_to_block(entry);
                bcx.seal_block(entry);
                let v = body(&mut bcx, a, b);
                bcx.ret(&[v]);
                bcx.finalize();
                m.define_func(id, f);
            };
            let add_sat_funcs = |m: &mut Module, ptr_32: bool| {
                for shape in [VecShape::I8x16, VecShape::I16x8, VecShape::I32x4] {
                    for (add, signed) in [(false, false), (false, true), (true, false), (true, true)] {
                        define_fn(m, &format!("sat_{}_{add}_{signed}", shape.name()), Type::V128, ptr_32, &|b, a, c| saturating_ops(b, shape, add, signed, a, c));
                    }
                }
            };

            let mut x86 = Module::new();
            add_sat_funcs(&mut x86, false);
            for opt_level in [forge::OptLevel::O0, forge::OptLevel::O3] {
                let opts = forge::CompileOptions { triple: "x86_64-apple-darwin".into(), opt_level, verify: true, ..Default::default() };
                assert!(!forge::compile_module(x86.clone(), &opts).unwrap().is_empty());
            }

            let wasm_opts = forge::CompileOptions { triple: "wasm32-unknown-unknown".into(), opt_level: forge::OptLevel::O0, verify: true, ..Default::default() };
            let mut wm = Module::new();
            wm.decls.ptr_32 = true;
            wm.decls.wasm_features.insert(forge_ir::WasmFeatures::SIMD128);
            add_sat_funcs(&mut wm, true);
            define_fn(&mut wm, "supported_ops", Type::I32, true, &|b, a, c| {
                let mul = b.vbinary(BinaryOp::Imul, VecShape::I32x4, a, c);
                let fmin = b.vbinary(BinaryOp::Fmin, VecShape::F32x4, a, c);
                let stof = b.vunary(UnaryOp::SToF, VecShape::F32x4, mul);
                let fv = b.vbinary(BinaryOp::Fadd, VecShape::F32x4, stof, fmin);
                let ic = b.vicmp(IntCC::Slt, VecShape::I64x2, a, c);
                let iv = b.vunary(UnaryOp::FToSSat, VecShape::I32x4, fv);
                let fc = b.vfcmp(FloatCC::Lt, VecShape::F64x2, a, c);
                let sel = b.vselect(ic, iv, fc);
                b.vreduce(BinaryOp::Iadd, VecShape::I32x4, sel)
            });
            assert!(!forge::compile_module(wm, &wasm_opts).unwrap().is_empty());

            let bad_cases: &[(Type, &dyn Fn(&mut FunctionBuilder<'_>, Value, Value) -> Value)] = &[
                (Type::I32, &|b, x, _| b.vreduce(BinaryOp::Smin, VecShape::I32x4, x)),
                (Type::V128, &|b, x, y| b.vbinary(BinaryOp::Ishl, VecShape::I32x4, x, y)),
                (Type::V128, &|b, x, y| b.vbinary(BinaryOp::Imul, VecShape::I8x16, x, y)),
                (Type::V128, &|b, x, _| b.vunary(UnaryOp::Round, VecShape::F32x4, x)),
                (Type::V128, &|b, x, _| b.vunary(UnaryOp::SToF, VecShape::F64x2, x)),
                (Type::V128, &|b, x, _| b.vunary(UnaryOp::FToSSat, VecShape::I64x2, x)),
                (Type::V128, &|b, x, y| b.vicmp(IntCC::Ult, VecShape::I64x2, x, y)),
            ];
            for &(ret_ty, build) in bad_cases {
                let mut m = Module::new();
                m.decls.ptr_32 = true;
                m.decls.wasm_features.insert(forge_ir::WasmFeatures::SIMD128);
                define_fn(&mut m, "bad", ret_ty, true, build);
                assert!(forge::compile_module(m, &wasm_opts).unwrap_err().to_string().contains("unsupported"));
            }
        }
    }

    #[test]
    fn x86_cpuid_masks_std_detect_and_expose_groups() {
        use std::collections::HashSet;

        // cpuid_saves_rbx_in
        for (s, r, ok) in [
            ("movr8,rbxcpuidxchgr8,rbx", "r8", true), ("movrsi,rbxcpuidxchgrbx,rsi", "si", true),
            ("movrdi,rbxcpuidxchgrdi,rbx", "di", true), ("movr8,rbxcpuidxchgr8,rbx", "r9", false),
            ("movr8,rbxcpuidxchgr9,rbx", "r8", false), ("movr8,rbxcpuidmovrbx,r8", "r8", false),
            ("cpuid", "r8", false), ("movr8,rbxcpuidxchgr8,rbxnop", "r8", false),
            ("moveax,rbxcpuidxchgeax,rbx", "ax", false),
        ] {
            assert_eq!(cpuid_saves_rbx_in(s, r), ok, "{s} / {r}");
        }

        let all = [u32::MAX; 4];
        let (def, phase1) = (X86Expose::DEFAULT, X86Expose::PHASE1);
        let no_avx512 = X86Expose::parse("avx,avx2,fma,ext");
        let no_ext = X86Expose::parse("avx,avx2,fma,avx512");
        let avx_fma = X86Expose::parse("avx,avx2,fma");
        let (avx_only, avx2_opt, fma_opt) = (X86Expose::parse("avx"), X86Expose::parse("avx2"), X86Expose::parse("fma"));
        let (ext_only, ext_avx2) = (X86Expose::parse("ext"), X86Expose::parse("avx2,ext"));

        assert_eq!(X86Expose::parse(""), phase1);
        assert_eq!(X86Expose::parse("none"), phase1);
        assert_eq!(X86Expose::parse("unknown,bogus"), phase1);
        assert_eq!(X86Expose::parse(" AVX , avx2 , Fma "), avx_fma);
        assert_eq!(def, X86Expose::parse("avx512,ext"));
        assert_eq!(def, X86Expose::parse("avx,avx2,fma,avx512,ext"));
        assert_eq!(no_ext, X86Expose { ext: false, ..def });
        assert_eq!(ext_only, X86Expose { ext: true, ..phase1 });
        assert_eq!(mask_cpuid(0, 0, all, def), all);
        assert_eq!(mask_cpuid(0x8000_0002, 0, all, def), all);

        let ext_l1 = (1 << 13) | (1 << 22) | (1 << 30);
        let avx_l1 = (1 << 26) | (1 << 27) | (1 << 28) | (1 << 29);
        let exp_l1 = (1 << 0) | (1 << 1) | (1 << 9) | (1 << 12) | (1 << 19) | (1 << 20) | (1 << 23) | (1 << 25) | avx_l1 | ext_l1;
        assert_eq!(mask_cpuid(1, 0, all, def), [u32::MAX, u32::MAX, exp_l1, u32::MAX]);
        assert_eq!(mask_cpuid(1, 0, all, no_avx512), [u32::MAX, u32::MAX, exp_l1, u32::MAX]);
        assert_eq!(mask_cpuid(1, 0, all, no_ext)[2], exp_l1 & !ext_l1);
        for bit in [3u32, 5, 6, 7, 8, 10, 11, 14, 15, 17, 18, 21, 24, 31] {
            assert_eq!(exp_l1 & (1 << bit), 0);
        }
        let (base_l7b, ext_l7b, avx512_l7b, ext_l7c) = ((1 << 3) | (1 << 5) | (1 << 8) | (1 << 29), (1 << 9) | (1 << 18) | (1 << 19), (1 << 16) | (1 << 17) | (1 << 21) | (1 << 30) | (1 << 31), (1 << 8) | (1 << 9));
        assert_eq!(mask_cpuid(7, 0, all, def), [1, base_l7b | ext_l7b | avx512_l7b, ext_l7c | (1 << 10), 0]);
        assert_eq!(mask_cpuid(7, 0, all, no_avx512), [1, base_l7b | ext_l7b, ext_l7c | (1 << 10), 0]);
        assert_eq!(mask_cpuid(7, 0, all, no_ext), [0, base_l7b | avx512_l7b, 1 << 10, 0]);
        assert_eq!(mask_cpuid(7, 0, [0, u32::MAX, u32::MAX, u32::MAX], def)[0], 0);
        assert_eq!(mask_cpuid(7, 1, all, def), [1 << 4, 0, 0, 0]);
        assert_eq!(mask_cpuid(7, 1, all, no_ext), [0; 4]);
        assert_eq!(mask_cpuid(7, 2, all, def), [0; 4]);
        assert_eq!(mask_cpuid(0x8000_0001, 0, all, def), [u32::MAX, u32::MAX, 1 << 5, u32::MAX]);
        assert_eq!(mask_cpuid(1, 0, all, avx_fma)[2] ^ mask_cpuid(1, 0, all, phase1)[2], (1 << 12) | avx_l1);
        assert_eq!(mask_cpuid(7, 0, all, avx_fma)[1] ^ mask_cpuid(7, 0, all, phase1)[1], 1 << 5);
        assert_eq!(mask_cpuid(7, 0, all, avx_only)[2], 1 << 10);
        assert_eq!(mask_cpuid(7, 0, all, ext_only)[2], 1 << 8);
        assert_eq!(mask_cpuid(7, 1, all, ext_only), [0; 4]);
        assert_eq!(mask_cpuid(7, 0, all, ext_avx2)[2], (1 << 8) | (1 << 9) | (1 << 10));
        assert_eq!(mask_cpuid(7, 1, all, ext_avx2), [1 << 4, 0, 0, 0]);
        assert!(avx2_opt.avx && avx2_opt.avx2 && !avx2_opt.fma && fma_opt.avx && fma_opt.fma && !fma_opt.avx2);

        // X86_KEPT uniqueness and parity with mask_cpuid & std_detect across expose configs.
        let exposes = [
            ("default", def), ("phase1", phase1), ("none", X86Expose::parse("none")),
            ("no_avx512", no_avx512), ("no_ext", no_ext), ("avx_fma", avx_fma), ("avx", avx_only),
            ("avx2", avx2_opt), ("fma", fma_opt), ("ext", ext_only), ("avx,ext", X86Expose::parse("avx,ext")),
            ("avx2,ext", ext_avx2), ("avx512", X86Expose::parse("avx512")), ("avx512,ext", X86Expose::parse("avx512,ext")),
        ];
        let (mut seen_bits, mut seen_names) = (HashSet::new(), HashSet::new());
        for entry in X86_KEPT {
            assert!(entry.bit < 32 && seen_bits.insert((entry.leaf, entry.subleaf, entry.reg as u8, entry.bit)));
            if let Some(name) = entry.feature { assert!(seen_names.insert(name)); }
            let is_masked_reg = matches!((entry.leaf, entry.subleaf, entry.reg),
                (1, 0, CpuidReg::Ecx) | (7, 0, CpuidReg::Ebx) | (7, 0, CpuidReg::Ecx) | (7, 1, _) | (0x8000_0001, 0, CpuidReg::Ecx));
            for &(raw, exp) in &exposes {
                let kept = exp.includes(entry.group);
                if let Some(name) = entry.feature { assert_eq!(x86_cpuid_kept_feature_with(name, exp), kept, "{name}/{raw}"); }
                if is_masked_reg { assert_eq!(mask_cpuid(entry.leaf, entry.subleaf, all, exp)[entry.reg as usize] & (1 << entry.bit) != 0, kept, "{entry:?}/{raw}"); }
            }
            assert!(def.includes(entry.group) && phase1.includes(entry.group) == (entry.group == X86ExposeGroup::Always));
        }

        for enabled in [
            "avx", "avx2", "fma", "xsave", "xsaveopt", "xsavec", "xsaves", "vpclmulqdq", "f16c",
            "cmpxchg16b", "movbe", "rdrand", "rdseed", "adx", "ermsb", "gfni", "vaes", "avxvnni",
            "avx512f", "avx512bw", "avx512dq", "avx512vl", "avx512ifma",
        ] {
            assert!(x86_cpuid_kept_feature_with(enabled, def), "{enabled}");
        }
        for masked in [
            "sse4a", "tbm", "xop", "rtm", "clflushopt", "movdiri", "movdir64b", "movrs", "kl", "widekl",
            "sha512", "sm3", "sm4", "avxifma", "avxneconvert", "avxvnniint8", "avxvnniint16", "avx512cd",
            "avx512er", "avx512pf", "avx512vbmi", "avx512vbmi2", "avx512vnni", "avx512bitalg",
            "avx512vpopcntdq", "avx512bf16", "avx512fp16", "avx512vp2intersect", "amx_tile", "amx_int8",
            "amx_bf16", "amx_fp16", "amx_complex", "amx_avx512", "amx_fp8", "amx_movrs", "apxf", "avx10_1", "avx10_2",
        ] {
            assert!(!x86_cpuid_kept_feature_with(masked, def), "{masked}");
        }
        for name in [
            "sse.add.ps", "sse2.pause", "sse3.hadd.ps", "ssse3.pshuf.b.128", "sse41.pblendvb", "sse42.pcmpistri128",
            "sse42.crc32.32.8", "pclmulqdq", "pclmulqdq.128", "aesni.aesenc", "sha1rnds4", "sha1msg1", "sha256msg1",
            "sha256rnds2", "bmi.bextr.32", "bmi2.pdep.64", "avx.hadd.ps.256", "avx2.pshuf.b", "fma.vfmadd.ps",
            "fma.vfmadd.ps.256", "pclmulqdq.256", "avx512.mask.add.ps.512", "avx512.pshuf.b.512", "avx512.pternlog.d.128",
            "avx512.vpmadd52l.uq.512", "avx512.cvttsd2usi64", "pclmulqdq.512", "vgf2p8affineqb.512", "aesni.aesenc.512",
            "vgf2p8affineinvqb.128", "vgf2p8affineinvqb.256", "vgf2p8affineqb.128", "vgf2p8affineqb.256",
            "vgf2p8mulb.128", "vgf2p8mulb.256", "aesni.aesdec.256", "aesni.aesdeclast.256", "aesni.aesenc.256",
            "aesni.aesenclast.256", "avx512.vpdpbusd.128", "avx512.vpdpbusd.256", "avx512.vpdpbusds.128",
            "avx512.vpdpbusds.256", "avx512.vpdpwssd.128", "avx512.vpdpwssd.256", "avx512.vpdpwssds.128", "avx512.vpdpwssds.256",
        ] {
            assert!(x86_family_exposed_with(name, def), "{name}");
        }
        for name in [
            "avx512.conflict.d.512", "avx512.permvar.qi.512", "avx512.mask.compress.b.512", "avx512.vpshufbitqmb.512",
            "avx512.vp2intersect.d.512", "avx512.vpdpbusd.512", "avx512fp16.vcvtsh2si64", "avx512.sitofp.round.v8f16.v8i64",
            "avx512fp16.add.ph.512", "sha512msg1", "vsha512msg1", "sm3msg1", "vsm3msg1", "vsm4key4", "vaesdec",
            "sse4a.extrq", "clflushopt", "xbegin", "tbm.bextri.u32",
        ] {
            assert!(!x86_family_exposed_with(name, def), "{name}");
        }
        assert!(!x86_family_exposed_with("avx512.mask.add.ps.512", no_avx512) && x86_family_exposed_with("pclmulqdq.256", no_avx512));
        assert!(x86_family_exposed_with("vgf2p8mulb.128", ext_only) && !x86_family_exposed_with("vgf2p8mulb.256", ext_only));
        assert!(!x86_family_exposed_with("aesni.aesenc.256", ext_only) && !x86_family_exposed_with("avx512.vpdpbusd.128", ext_only));
        assert!(x86_family_exposed_with("avx.hadd.ps.256", avx_only) && !x86_family_exposed_with("avx2.pshuf.b", avx_only));
        assert!(x86_family_exposed_with("avx2.pshuf.b", avx2_opt) && !x86_family_exposed_with("fma.vfmadd.ps", avx2_opt));
        assert!(!x86_family_exposed_with("vgf2p8affineqb.128", no_ext) && !x86_family_exposed_with("avx512.vpdpbusd.256", no_ext));
    }

    #[cfg(unix)]
    #[test]
    fn x86_cpuid_aes_sha_crc32_end_to_end() {
        use crate::test_support::{ScratchDir, forge_rustc, plugin, rosetta_target, run_ok, workspace_root};
        let Some(plugin) = plugin() else { return };
        let target = if cfg!(target_arch = "x86_64") {
            None
        } else if rosetta_target() {
            Some("x86_64-apple-darwin")
        } else {
            return;
        };
        let src = workspace_root().join("tests/rust/x86_cpuid_crypto.rs");
        let dir = ScratchDir::new("x86-cpuid-crypto");
        #[cfg_attr(not(any(target_arch = "x86_64", all(target_os = "macos", target_arch = "aarch64"))), allow(unused_mut))]
        let mut run_args = vec!["--assert-forge-mask"];
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("aes") { run_args.push("--require-aes"); }
            if std::is_x86_feature_detected!("sha") { run_args.push("--require-sha"); }
            if std::is_x86_feature_detected!("sse4.2") { run_args.push("--run-crc32c"); }
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        run_args.extend(["--require-aes", "--run-crc32c"]);
        for opt in ["0", "2"] {
            let bin = dir.join(&format!("x86_cpuid_crypto_O{opt}"));
            let mut cmd = forge_rustc(&plugin);
            cmd.args(["--edition=2021", &format!("-Copt-level={opt}")]);
            if let Some(t) = target { cmd.args(["--target", t]); }
            run_ok(cmd.arg(&src).arg("-o").arg(&bin), &format!("rustc -O{opt}"));
            let mut run = std::process::Command::new(&bin);
            run.args(&run_args);
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            run.env("ROSETTA_ADVERTISE_AVX", "1");
            run_ok(&mut run, &format!("run -O{opt}"));
        }
    }

    const AVX512_LINK_NAMES: &str = include_str!("simd/avx512_link_names.txt");

    fn avx512_link_names() -> Vec<&'static str> {
        AVX512_LINK_NAMES.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).collect()
    }

    #[test]
    fn every_avx512_link_name_is_classified() {
        let names = avx512_link_names();
        assert_eq!(names.len(), 761);
        assert!(names.windows(2).all(|w| w[0] < w[1]));
        let (def, rollback) = (X86Expose::DEFAULT, X86Expose::parse("avx,avx2,fma"));
        let (mut counts, mut masked, mut fatal, mut ext) = ([0usize; 3], 0, 0, 0);
        for name in &names {
            let tier = x86_avx512_tier(name).unwrap_or_else(|| panic!("unclassified: {name}"));
            counts[tier as usize] += 1;
            match x86_avx512_masked_feature(name) {
                None => {
                    assert!(x86_family_exposed_with(name, def), "{name}");
                    fatal += usize::from(tier == X86Tier::Fatal);
                }
                Some(f) if x86_cpuid_kept_feature_with(f, def) => {
                    ext += 1;
                    assert!(matches!(f, "gfni" | "vaes") && x86_family_exposed_with(name, def) && tier != X86Tier::Fatal, "{name}");
                }
                Some(f) => {
                    masked += 1;
                    let exposed = x86_family_exposed_with(name, def);
                    assert!(!(exposed && tier == X86Tier::Fatal), "{name} ({f})");
                    ext += usize::from(exposed && x86_ext_feature(name) == Some("avxvnni"));
                }
            }
            if name.ends_with(".512") || name.starts_with("avx512") {
                assert!(!x86_family_exposed_with(name, rollback), "{name}");
            }
        }
        assert_eq!((counts, masked, ext, fatal), ([187, 285, 289], 257, 25, 86));
        for (name, tier) in [
            ("avx512.vpmadd52l.uq.512", X86Tier::Native), ("avx512bf16.dpbf16ps.512", X86Tier::Native),
            ("avx512bf16.dpbf16ps.256", X86Tier::Exact), ("avx512.vpmadd52h.uq.128", X86Tier::Native),
            ("pclmulqdq.512", X86Tier::Native), ("avx512.max.ps.512", X86Tier::Native),
            ("avx512.min.pd.512", X86Tier::Native), ("avx512.vpermilvar.pd.512", X86Tier::Native),
            ("avx512.rcp14.ps.128", X86Tier::Native), ("avx512.rsqrt14.pd.512", X86Tier::Native),
            ("avx512.mask.rndscale.ps.512", X86Tier::Native), ("avx512.mask.rndscale.pd.128", X86Tier::Native),
            ("avx512.permvar.qi.512", X86Tier::Native), ("avx512.vpermi2var.qi.256", X86Tier::Native),
            ("avx512.pmultishift.qb.128", X86Tier::Native), ("avx512.mask.compress.store.d.512", X86Tier::Native),
            ("avx512.vpdpbusd.128", X86Tier::Native), ("avx512.vpdpbusd.256", X86Tier::Native), ("avx2.vpdpbusd.256", X86Tier::Native),
            ("avx512.mask.cvtps2dq.512", X86Tier::Exact), ("avx512.mask.cvttpd2uqq.256", X86Tier::Exact),
            ("avx512.mask.cvtpd2ps", X86Tier::Exact), ("avx512.mask.cvtuqq2ps.128", X86Tier::Exact),
            ("avx512.uitofp.round.v8f32.v8i64", X86Tier::Exact), ("avx512.gather.qpi.512", X86Tier::Exact),
            ("avx512.gather3siv2.df", X86Tier::Exact), ("avx512.scatter.dps.512", X86Tier::Exact),
            ("avx512.scatterdiv8.si", X86Tier::Exact), ("avx512.mask.vcvtph2ps.512", X86Tier::Exact),
            ("avx512.mask.vcvtps2ph.256", X86Tier::Exact), ("avx512.mask.rndscale.ss", X86Tier::Exact),
            ("avx512.mask.rndscale.sd", X86Tier::Exact), ("avx512.mask.expand.load.ps.256", X86Tier::Exact),
            ("avx512.mask.pmovs.db.mem.512", X86Tier::Exact), ("avx512.fpclass.ps.512", X86Tier::Exact),
            ("avx512.mask.fpclass.sd", X86Tier::Exact), ("avx512.mask.cmp.ss", X86Tier::Exact),
            ("avx512.vcomi.sd", X86Tier::Exact), ("avx512.mask.cvtss2sd.round", X86Tier::Exact),
            ("avx512.mask.cvtsd2ss.round", X86Tier::Exact), ("avx512.vcvtss2si32", X86Tier::Exact),
            ("avx512.cvttsd2usi64", X86Tier::Exact), ("avx512.cvtsi2sd64", X86Tier::Exact),
            ("avx512.mask.max.ss.round", X86Tier::Exact), ("avx512.dbpsadbw.512", X86Tier::Exact),
            ("avx512.vpdpbusd.512", X86Tier::Exact), ("vgf2p8affineqb.512", X86Tier::Exact), ("aesni.aesenc.512", X86Tier::Exact),
            ("avx512.conflict.d.512", X86Tier::Fatal), ("avx512.sitofp.round.v8f16.v8i64", X86Tier::Fatal),
            ("avx512.add.ps.512", X86Tier::Fatal), ("avx512.mask.getexp.ps.512", X86Tier::Fatal),
            ("avx512.rcp14.ss", X86Tier::Fatal), ("avx512fp16.mask.rndscale.ph.512", X86Tier::Fatal),
        ] {
            assert_eq!(x86_avx512_tier(name), Some(tier), "{name}");
        }
        for name in ["sse2.pause", "avx2.pshuf.b", "pclmulqdq", "vcvtps2ph.128", "aesni.aesenc"] {
            assert_eq!(x86_avx512_tier(name), None, "{name}");
        }
    }

    #[test]
    fn avx512_link_names_match_the_sysroot() {
        let rustc = |arg: &str| {
            let out = std::process::Command::new("rustc").arg(arg).output().ok()?;
            out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
        };
        let Some(version) = rustc("-V") else { return };
        let version = version.trim_start_matches("rustc ");
        if !AVX512_LINK_NAMES.lines().take_while(|l| l.starts_with('#')).any(|l| l.contains(version)) { return; }
        let Some(sysroot) = rustc("--print=sysroot") else { return };
        let src = std::path::Path::new(&sysroot).join("lib/rustlib/src/rust/library/stdarch/crates/core_arch/src");
        let mut found = std::collections::BTreeSet::new();
        for dir in ["x86", "x86_64"] {
            let Ok(entries) = std::fs::read_dir(src.join(dir)) else { return };
            for entry in entries.flatten() {
                let file = entry.file_name().to_string_lossy().into_owned();
                if !(file.starts_with("avx512") || (dir == "x86" && matches!(file.as_str(), "vpclmulqdq.rs" | "vaes.rs" | "gfni.rs"))) { continue; }
                let want = match file.trim_end_matches(".rs") {
                    "avx512f" | "avx512bw" | "avx512dq" | "avx512ifma" | "vpclmulqdq" => None,
                    stem => Some(stem),
                };
                for part in std::fs::read_to_string(entry.path()).unwrap().split("link_name = \"llvm.x86.").skip(1) {
                    let name = part.split('"').next().unwrap().to_owned();
                    let got = x86_avx512_masked_feature(&name);
                    assert!(got == want || (want == Some("avx512vnni") && matches!(got, Some("avxvnniint8" | "avxvnniint16"))), "{name}: {want:?} vs {got:?}");
                    found.insert(name);
                }
            }
        }
        assert_eq!(found, avx512_link_names().into_iter().map(str::to_owned).collect());
    }

    #[test]
    fn x86_cpuid_osxsave_xcr0_gate_and_rollback() {
        use std::cell::Cell;
        use forge_interp::{Interpreter, Val};
        use forge_ir::builder::{FunctionBuilder, SsaState};
        use forge_ir::{Function, Linkage, Module, Signature};

        const CPUID: &str = "__forge_x86_cpuid";
        const XGETBV: &str = "__forge_x86_xgetbv";
        const LEAVES: [(u32, u32); 7] = [(0, 0), (1, 0), (7, 0), (7, 1), (7, 2), (0x8000_0001, 0), (0xd, 1)];
        const AVX512F: u32 = 1 << 16;
        const F16C: u32 = 1 << 29;

        let build_mod = |expose: X86Expose| -> Module {
            let mut m = Module::new();
            let cpuid = m.declare_func(CPUID, Signature::new(&[Type::I32, Type::I32], &[Type::I64, Type::I64]), Linkage::Import);
            let xgetbv = m.declare_func(XGETBV, Signature::new(&[Type::I32], &[Type::I64]), Linkage::Import);
            let sig = Signature::new(&[Type::I32, Type::I32], &[Type::I32; 4]);
            let id = m.declare_func("masked", sig.clone(), Linkage::Export);
            let mut f = Function::new("masked", sig);
            let mut ssa = SsaState::default();
            let mut b = FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let (leaf, sub) = (b.append_block_param(entry, Type::I32), b.append_block_param(entry, Type::I32));
            b.switch_to_block(entry);
            b.seal_block(entry);
            let regs = build_masked_cpuid(&mut b, cpuid, expose.avx512.then_some(xgetbv), leaf, sub, expose);
            b.ret(&regs);
            b.seal_all_blocks();
            b.finalize();
            m.define_func(id, f);
            forge_ir::verify::verify_module(&m).unwrap();
            m
        };
        let run = |m: &Module, leaf: u32, sub: u32, osxsave: bool, xcr0: u64| -> ([u32; 4], usize) {
            let xgetbvs = Cell::new(0);
            let mut interp = Interpreter::new(m);
            interp.register_host(CPUID, |_, args| {
                let mut ecx = u32::MAX;
                if args[0].as_u64() as u32 == 1 && !osxsave { ecx &= !(1 << 27); }
                let all = u64::from(u32::MAX);
                Ok(vec![Val::i64((all | all << 32) as i64), Val::i64((u64::from(ecx) | all << 32) as i64)])
            });
            interp.register_host(XGETBV, |_, args| {
                assert_eq!(args[0].as_u64() as u32, 0);
                xgetbvs.set(xgetbvs.get() + 1);
                Ok(vec![Val::i64(xcr0 as i64)])
            });
            let out = interp.call("masked", &[Val::i32(leaf as i32), Val::i32(sub as i32)]).unwrap();
            ([0, 1, 2, 3].map(|i| out[i].as_u64() as u32), xgetbvs.get())
        };
        let expected = |leaf: u32, sub: u32, osxsave: bool, expose: X86Expose| {
            let ecx = if leaf == 1 && !osxsave { !(1 << 27) } else { u32::MAX };
            mask_cpuid(leaf, sub, [u32::MAX, u32::MAX, ecx, u32::MAX], expose)
        };

        let def = X86Expose::DEFAULT;
        let without = X86Expose { avx512: false, ..def };
        let m = build_mod(def);
        for (osxsave, xcr0, os_saves) in [(false, 0xE7, false), (true, 0xE7, true), (true, 0xFF, true), (true, 0x07, false), (true, 0xE3, false), (true, 0x66, false)] {
            for (leaf, sub) in LEAVES {
                let (regs, xgetbvs) = run(&m, leaf, sub, osxsave, xcr0);
                assert_eq!(xgetbvs, usize::from(leaf == 7 && sub == 0 && osxsave));
                assert_eq!(regs, expected(leaf, sub, osxsave, if os_saves { def } else { without }));
            }
            assert_eq!(run(&m, 7, 0, osxsave, xcr0).0[1] & AVX512F != 0, os_saves);
            assert_ne!(run(&m, 1, 0, osxsave, xcr0).0[2] & F16C, 0);
        }
        let ir = m.to_string();
        let blocks: Vec<&str> = ir.split("\nblock").collect();
        assert_eq!(blocks.iter().filter(|b| b.contains(&format!("call @{XGETBV}("))).count(), 1);
        assert!(!blocks[1].contains(&format!("call @{XGETBV}(")));

        for expose in [X86Expose::PHASE1, X86Expose::parse("avx,avx2,fma,ext"), X86Expose::parse("avx,avx2,fma"), X86Expose::parse("ext"), X86Expose::parse("none")] {
            let m = build_mod(expose);
            let ir = m.to_string();
            assert!(!ir.contains(&format!("call @{XGETBV}(")) && ir.matches("\nblock").count() == 1);
            for (leaf, sub) in LEAVES {
                for osxsave in [false, true] {
                    assert_eq!(run(&m, leaf, sub, osxsave, 0xFF), (expected(leaf, sub, osxsave, expose), 0));
                }
            }
            assert_eq!(run(&m, 7, 0, true, 0xFF).0[1] & AVX512F, 0);
            assert_eq!(run(&m, 1, 0, true, 0xFF).0[2] & F16C != 0, expose.avx);
        }

        for expose in [
            def, X86Expose::parse("none"), X86Expose::parse("avx"), X86Expose::parse("avx,avx2,fma"),
            X86Expose::parse("avx,avx2,fma,ext"), X86Expose::parse("avx,avx2,fma,avx512"), X86Expose::parse("ext"), X86Expose::parse("avx2,ext"),
        ] {
            let m = build_mod(expose);
            for xcr0 in [0x07u64, 0xE7] {
                let os_avx512 = xcr0 & 0xE6 == 0xE6;
                for entry in X86_KEPT {
                    let Some(name) = entry.feature else { continue };
                    if entry.leaf == 0xd || (entry.leaf, entry.reg) == (1, CpuidReg::Edx) { continue; }
                    let raw = run(&m, entry.leaf, entry.subleaf, true, xcr0).0[entry.reg as usize] & (1 << entry.bit) != 0;
                    assert_eq!(raw, x86_cpuid_kept_feature_with(name, expose) && (entry.group != X86ExposeGroup::Avx512 || os_avx512), "{name}");
                }
            }
        }
        let (l1, l7_0, l7_1) = (run(&m, 1, 0, true, 0x07).0, run(&m, 7, 0, true, 0x07).0, run(&m, 7, 1, true, 0x07).0);
        assert_eq!(l1[2] & ((1 << 29) | (1 << 13) | (1 << 22) | (1 << 30)), (1 << 29) | (1 << 13) | (1 << 22) | (1 << 30));
        assert_eq!(l7_0[1] & ((1 << 19) | (1 << 18) | (1 << 9)), (1 << 19) | (1 << 18) | (1 << 9));
        assert_eq!((l7_0[2] & ((1 << 8) | (1 << 9)), l7_0[0], l7_1[0], l7_0[1] & AVX512F), ((1 << 8) | (1 << 9), 1, 1 << 4, 0));
    }

    #[test]
    fn wide_shuffle_plans_up_to_four_source_chunks() {
        let eval = |plan: &WideChunkPlan, chunks: &[[u8; 16]]| -> [u8; 16] {
            let shuf = |a: [u8; 16], b: [u8; 16], idx: [u8; 16]| core::array::from_fn(|k| {
                let i = idx[k];
                if i < 16 { a[i as usize] } else { b[(i - 16) as usize] }
            });
            match *plan {
                WideChunkPlan::Two([p, q], idx) => shuf(chunks[p], chunks[q], idx),
                WideChunkPlan::Four { lo: ([p0, q0], i0), hi: ([p1, q1], i1), merge } => shuf(shuf(chunks[p0], chunks[q0], i0), shuf(chunks[p1], chunks[q1], i1), merge),
            }
        };
        let chunks: Vec<[u8; 16]> = (0..8).map(|c| core::array::from_fn(|i| (c * 16 + i) as u8)).collect();
        for lane_off in 0..4u32 {
            let indices: Vec<u32> = (0..16u32).map(|i| i * 4 + lane_off).collect();
            let plan = plan_wide_shuffle_chunks(16, 4, 16, 1, 1, &indices).unwrap();
            assert!(plan.len() == 1 && matches!(plan[0], WideChunkPlan::Four { .. }));
            assert_eq!(eval(&plan[0], &chunks), core::array::from_fn::<_, 16, _>(|i| (i as u32 * 4 + lane_off) as u8));
        }
        let indices3: Vec<u32> = (0..16u32).map(|i| match i % 3 { 0 => i, 1 => 32 + i, _ => 80 + i }).collect();
        let plan3 = plan_wide_shuffle_chunks(16, 4, 16, 1, 1, &indices3).unwrap();
        assert_eq!(eval(&plan3[0], &chunks), core::array::from_fn::<_, 16, _>(|i| indices3[i] as u8));
        assert!(plan_wide_shuffle_chunks(16, 4, 16, 1, 1, &[0, 16, 32, 48, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).is_none());
        assert!(plan_wide_shuffle_chunks(16, 4, 16, 1, 1, &[128; 16]).is_none());
    }
}

