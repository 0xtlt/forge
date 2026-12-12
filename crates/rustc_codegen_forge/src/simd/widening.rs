//! Widen, compute and narrow chains of the generic `simd_*` intrinsics as
//! one packed x86 instruction.
//!
//! In rustc 1.99 and 1.100, `core::arch` computes the high half of 16-bit
//! products and the rounded unsigned average in lanes twice as wide, where
//! later releases call `llvm.x86.*.pmulhu.w` and friends:
//!
//! ```text
//! _mm*_mulhi_ep{i,u}16  simd_cast(simd_shr(simd_mul(simd_cast(a), simd_cast(b)), splat(16)))
//! _mm*_avg_ep{u8,u16}   simd_cast(simd_shr(simd_add(simd_add(simd_cast(a), simd_cast(b)), splat(1)), splat(1)))
//! ```
//!
//! The wide vectors of the 256-bit forms take 64 bytes, which a function
//! without AVX-512 lowers lane by lane: `_mm256_mulhi_epu16` was 16 `imul`s
//! (#1249). A chain like these in straight-line code becomes `pmulhw`,
//! `pmulhuw`, `pavgb` or `pavgw` instead, with the VEX or EVEX form its
//! width and the function's target features allow: each widening cast
//! keeps its narrow operand in SSA variables, the steps on the wide vectors
//! emit nothing, and the narrowing cast emits the instruction. The match is
//! on the intrinsics, not on `core::arch` names, so other code built from
//! the same intrinsics gets the instruction too.

use forge_ir::builder::Variable;
use forge_ir::x86_intrinsic::lookup_x86_intrinsic;
use rustc_data_structures::fx::FxHashMap;
use rustc_index::IndexVec;
use rustc_middle::mir::visit::{NonMutatingUseContext, PlaceContext, Visitor};
use rustc_middle::mir::{BasicBlock, Local, Location, Place, TerminatorKind};
use smallvec::SmallVec;

use super::*;

/// The packed form of a chain.
#[derive(Clone)]
struct Parts {
    /// `v128`, `v256` or `v512`.
    ty: Type,
    /// One variable per register of a narrow operand.
    a: SmallVec<[Variable; 4]>,
    b: SmallVec<[Variable; 4]>,
}

/// What a call of a chain lowers to.
#[derive(Clone)]
enum Step {
    /// `wide = simd_cast(narrow)`: `narrow` goes into these variables.
    Keep(Type, SmallVec<[Variable; 4]>),
    /// An operation on wide vectors only the chain reads: nothing.
    Skip,
    /// The narrowing cast: `instruction` on each register of the operands.
    Emit(String, Parts),
}

/// The chains of the function being lowered, by the MIR block whose call
/// each step replaces.
pub(crate) struct Chains {
    steps: FxHashMap<BasicBlock, Step>,
}

/// The operation a chain computes.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Op {
    /// The high half of the 16x16-bit products.
    MulHigh { signed: bool },
    /// `(a + b + 1) >> 1`, unsigned.
    Average,
}

/// The chains of the body being lowered, if it has any (x86-64 only).
pub(crate) fn find_chains(fx: &mut FunctionCx<'_, '_, '_>) -> Option<Box<Chains>> {
    if !is_x86_64(fx) || !vector_simd_enabled() {
        return None;
    }
    let mir = fx.mir;
    // The cheap test first: a call that returns a vector.
    let roots: SmallVec<[BasicBlock; 4]> = mir
        .basic_blocks
        .iter_enumerated()
        .filter(|(_, data)| {
            !data.is_cleanup
                && matches!(&data.terminator().kind, TerminatorKind::Call { destination, target: Some(_), .. }
                    if destination.projection.is_empty() && mir.local_decls[destination.local].ty.is_simd())
        })
        .map(|(bb, _)| bb)
        .collect();
    if roots.iter().all(|&bb| !is_call_of(fx, bb, &["simd_cast", "simd_as"])) {
        return None;
    }
    let mut uses = Uses {
        defs: IndexVec::from_elem(0, &mir.local_decls),
        reads: IndexVec::from_elem(0, &mir.local_decls),
        touched: IndexVec::from_elem(false, &mir.local_decls),
    };
    uses.visit_body(mir);
    let mut steps = FxHashMap::default();
    for root in roots {
        let Some(chain) = match_chain(fx, &uses, root) else { continue };
        let mut blocks = chain.blocks.iter().chain([&chain.widen_a, &chain.widen_b, &root]);
        if blocks.any(|bb| steps.contains_key(bb)) {
            continue;
        }
        let Some((ty, count, instruction)) = packed_form(fx, chain.op, chain.narrow_bytes, chain.narrow_lane_bits) else {
            continue;
        };
        let a: SmallVec<[Variable; 4]> = (0..count).map(|_| fx.bcx.declare_var(ty)).collect();
        let b: SmallVec<[Variable; 4]> = (0..count).map(|_| fx.bcx.declare_var(ty)).collect();
        steps.insert(chain.widen_a, Step::Keep(ty, a.clone()));
        steps.insert(chain.widen_b, Step::Keep(ty, b.clone()));
        for &bb in &chain.blocks {
            steps.insert(bb, Step::Skip);
        }
        steps.insert(root, Step::Emit(instruction, Parts { ty, a, b }));
    }
    (!steps.is_empty()).then(|| Box::new(Chains { steps }))
}

/// Lowers the call that ends `bb` if it is a step of a chain; false (having
/// emitted nothing) otherwise.
pub(crate) fn codegen_chain_step<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, bb: BasicBlock) -> bool {
    let Some(step) = fx.widening.as_ref().and_then(|c| c.steps.get(&bb)).cloned() else { return false };
    let TerminatorKind::Call { args, destination, target: Some(target), .. } = &fx.mir.basic_blocks[bb].terminator().kind
    else {
        return false;
    };
    match step {
        Step::Keep(ty, vars) => {
            let x = codegen_operand(fx, &args[0].node);
            let values = load_parts(fx, x, ty, vars.len());
            for (var, value) in vars.into_iter().zip(values) {
                fx.bcx.def_var(var, value);
            }
        }
        Step::Skip => {}
        Step::Emit(instruction, parts) => {
            let results: SmallVec<[Value; 4]> = parts
                .a
                .iter()
                .zip(&parts.b)
                .map(|(&a, &b)| {
                    let (a, b) = (fx.bcx.use_var(a), fx.bcx.use_var(b));
                    fx.lib_call(&instruction, &[parts.ty, parts.ty], &[parts.ty], &[a, b])[0]
                })
                .collect();
            let ret = crate::base::codegen_place(fx, *destination);
            store_parts(fx, ret, &results);
        }
    }
    let target = fx.get_block(*target);
    fx.bcx.jump(target, &[]);
    true
}

/// The registers of a vector of `count` parts of type `ty`.
fn load_parts<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, v: CValue<'tcx>, ty: Type, count: usize) -> SmallVec<[Value; 4]> {
    if count == 1
        && let Some(val) = v.try_scalar()
        && fx.bcx.ty(val) == ty
    {
        return SmallVec::from_elem(val, 1);
    }
    let p = mem(fx, v);
    let bytes = ty.bytes() as i64;
    (0..count as i64).map(|i| p.offset_i64(fx, i * bytes).load(fx, ty, MemFlags::default())).collect()
}

fn store_parts<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, ret: CPlace<'tcx>, parts: &[Value]) {
    if let [v] = parts {
        ret.write_cvalue(fx, CValue::by_val(*v, ret.layout()));
        return;
    }
    let d = dest(fx, ret);
    for (i, &v) in parts.iter().enumerate() {
        let bytes = fx.bcx.ty(v).bytes() as i64;
        d.ptr.offset_i64(fx, i as i64 * bytes).store(fx, v, MemFlags::default());
    }
    finish_dest(fx, d);
}

/// The instruction of `op` on `bytes`-byte vectors of `lane_bits`-bit
/// lanes, as `(register type, registers, pseudo-op)`: the widest form the
/// function enables, down to SSE2's.
fn packed_form(fx: &FunctionCx<'_, '_, '_>, op: Op, bytes: u64, lane_bits: u32) -> Option<(Type, usize, String)> {
    let base = match (op, lane_bits) {
        (Op::MulHigh { signed: true }, 16) => "pmulhw",
        (Op::MulHigh { signed: false }, 16) => "pmulhuw",
        (Op::Average, 8) => "pavgb",
        (Op::Average, 16) => "pavgw",
        _ => return None,
    };
    let (ty, name) = if bytes % 64 == 0 && v512_enabled(fx) && has_x86_feature(fx, "avx512bw") {
        (Type::V512, format!("__forge_x86_v{base}_512"))
    } else if bytes % 32 == 0 && v256_avx2_enabled(fx) {
        (Type::V256, format!("__forge_x86_v{base}_256"))
    } else {
        (Type::V128, format!("__forge_x86_{base}"))
    };
    let count = bytes / u64::from(ty.bytes());
    (bytes % 16 == 0 && (1..=8).contains(&count) && lookup_x86_intrinsic(&name).is_some()).then_some((ty, count as usize, name))
}

/// How often each local is assigned whole and otherwise used (not
/// counting `StorageLive`, `StorageDead` and debug info), and whether it is
/// borrowed or changed in part.
struct Uses {
    defs: IndexVec<Local, u32>,
    reads: IndexVec<Local, u32>,
    touched: IndexVec<Local, bool>,
}

impl<'tcx> Visitor<'tcx> for Uses {
    fn visit_local(&mut self, local: Local, context: PlaceContext, _: Location) {
        if context.is_place_assignment() {
            self.defs[local] += 1;
        } else if context.is_use() {
            self.reads[local] += 1;
            self.touched[local] |= matches!(
                context,
                PlaceContext::MutatingUse(_)
                    | PlaceContext::NonMutatingUse(
                        NonMutatingUseContext::SharedBorrow | NonMutatingUseContext::FakeBorrow | NonMutatingUseContext::RawBorrow
                    )
            );
        }
    }
}

/// A chain that ends with the narrowing cast of a MIR block.
struct Chain {
    op: Op,
    narrow_bytes: u64,
    narrow_lane_bits: u32,
    /// The blocks of the widening casts.
    widen_a: BasicBlock,
    widen_b: BasicBlock,
    /// The blocks of the operations on the wide vectors.
    blocks: SmallVec<[BasicBlock; 4]>,
}

/// The local an operand reads, whole.
fn local_of(op: &Operand<'_>) -> Option<Local> {
    match op {
        Operand::Copy(p) | Operand::Move(p) => p.as_local(),
        _ => None,
    }
}

/// The intrinsic the call that ends `bb` calls, its operands and the local
/// it assigns.
fn intrinsic_call<'tcx>(
    fx: &FunctionCx<'_, '_, 'tcx>,
    bb: BasicBlock,
) -> Option<(Symbol, &'tcx [Spanned<Operand<'tcx>>], Local)> {
    let mir: &'tcx mir::Body<'tcx> = fx.mir;
    let TerminatorKind::Call { func, args, destination, target: Some(_), .. } = &mir.basic_blocks[bb].terminator().kind else {
        return None;
    };
    let local = Place::as_local(destination)?;
    let (def_id, _) = func.const_fn_def()?;
    Some((fx.tcx.intrinsic(def_id)?.name, &args[..], local))
}

fn is_call_of(fx: &FunctionCx<'_, '_, '_>, bb: BasicBlock, names: &[&str]) -> bool {
    intrinsic_call(fx, bb).is_some_and(|(name, ..)| names.contains(&name.as_str()))
}

/// `(lanes, lane bits, signed)` of a vector of integers.
fn int_lanes<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>) -> Option<(u64, u32, bool)> {
    if !ty.is_simd() {
        return None;
    }
    let (count, lane) = ty.simd_size_and_type(fx.tcx);
    let signed = match lane.kind() {
        ty::Int(_) => true,
        ty::Uint(_) => false,
        _ => return None,
    };
    Some((count, fx.layout_of(lane).size.bits() as u32, signed))
}

/// The blocks that run on every path into `root`, nearest first: each has
/// one predecessor, the next one (the last may have more). From the last
/// time one of them runs to `root`, no other block runs.
fn straight_line(fx: &FunctionCx<'_, '_, '_>, root: BasicBlock) -> SmallVec<[BasicBlock; 16]> {
    let preds = fx.mir.basic_blocks.predecessors();
    let mut blocks: SmallVec<[BasicBlock; 16]> = SmallVec::new();
    let mut cur = root;
    while blocks.len() < 32 {
        let [p] = preds[cur].as_slice() else { break };
        if *p == root || blocks.contains(p) || fx.mir.basic_blocks[*p].is_cleanup {
            break;
        }
        blocks.push(*p);
        cur = *p;
    }
    blocks
}

fn match_chain<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, uses: &Uses, root: BasicBlock) -> Option<Chain> {
    let (name, args, out) = intrinsic_call(fx, root)?;
    if !matches!(name.as_str(), "simd_cast" | "simd_as") {
        return None;
    }
    let [r] = args else { return None };
    let r = local_of(&r.node)?;
    let local_ty = |fx: &FunctionCx<'_, '_, 'tcx>, l: Local| fx.monomorphize(fx.mir.local_decls[l].ty);
    let wide = local_ty(fx, r);
    let (count, wide_bits, _) = int_lanes(fx, wide)?;
    let (out_count, narrow_bits, _) = int_lanes(fx, local_ty(fx, out))?;
    if out_count != count || narrow_bits * 2 != wide_bits {
        return None;
    }
    let walk = straight_line(fx, root);
    // The block of the single assignment of `local`, a wide vector only the
    // chain reads, and its distance from `root`, which must exceed `after`:
    // the assignment comes before the step that reads it.
    let step = |fx: &FunctionCx<'_, '_, 'tcx>, local: Local, after: usize| -> Option<(usize, BasicBlock)> {
        if uses.defs[local] != 1 || uses.reads[local] != 1 || local_ty(fx, local) != wide {
            return None;
        }
        let (i, &bb) = walk.iter().enumerate().find(|&(_, &bb)| intrinsic_call(fx, bb).is_some_and(|(.., l)| l == local))?;
        (i + 1 > after).then_some((i + 1, bb))
    };
    let call = |fx: &FunctionCx<'_, '_, 'tcx>, bb: BasicBlock, want: &str| -> Option<&'tcx [Spanned<Operand<'tcx>>]> {
        let (name, args, _) = intrinsic_call(fx, bb)?;
        (name.as_str() == want).then_some(args)
    };

    // r = simd_shr(m, splat(k))
    let (r_at, r_bb) = step(fx, r, 0)?;
    let [m, k] = call(fx, r_bb, "simd_shr")? else { return None };
    let m = local_of(&m.node)?;
    let k = splat(fx, &k.node, count, wide_bits, &walk, uses, r_at)?;
    let (m_at, m_bb) = step(fx, m, r_at)?;
    let mut blocks: SmallVec<[BasicBlock; 4]> = SmallVec::from_slice(&[r_bb, m_bb]);
    let (op, a, b, operands_at) = if k == 16 && narrow_bits == 16 {
        // m = simd_mul(a, b)
        let [a, b] = call(fx, m_bb, "simd_mul")? else { return None };
        (Op::MulHigh { signed: false }, local_of(&a.node)?, local_of(&b.node)?, m_at)
    } else if k == 1 {
        // m = simd_add(s, splat(1)), s = simd_add(a, b)
        let [x, y] = call(fx, m_bb, "simd_add")? else { return None };
        let s = if splat(fx, &y.node, count, wide_bits, &walk, uses, m_at) == Some(1) {
            x
        } else if splat(fx, &x.node, count, wide_bits, &walk, uses, m_at) == Some(1) {
            y
        } else {
            return None;
        };
        let s = local_of(&s.node)?;
        let (s_at, s_bb) = step(fx, s, m_at)?;
        let [a, b] = call(fx, s_bb, "simd_add")? else { return None };
        blocks.push(s_bb);
        (Op::Average, local_of(&a.node)?, local_of(&b.node)?, s_at)
    } else {
        return None;
    };

    // a = simd_cast(x), b = simd_cast(y), from the same narrow type
    let mut narrow = None;
    let mut widen = [mir::START_BLOCK; 2];
    for (slot, local) in widen.iter_mut().zip([a, b]) {
        let (_, bb) = step(fx, local, operands_at)?;
        let (name, args, _) = intrinsic_call(fx, bb)?;
        let [x] = args else { return None };
        if !matches!(name.as_str(), "simd_cast" | "simd_as") {
            return None;
        }
        let ty = fx.monomorphize(x.node.ty(fx.mir, fx.tcx));
        if narrow.is_some_and(|n| n != ty) {
            return None;
        }
        narrow = Some(ty);
        *slot = bb;
    }
    let narrow = narrow?;
    let (narrow_count, bits, signed) = int_lanes(fx, narrow)?;
    if narrow_count != count || bits != narrow_bits {
        return None;
    }
    let op = match op {
        Op::MulHigh { .. } => Op::MulHigh { signed },
        // A signed average rounds toward positive infinity on sums that
        // `pavg` reads as unsigned.
        Op::Average if signed => return None,
        Op::Average => Op::Average,
    };
    Some(Chain {
        op,
        narrow_bytes: fx.layout_of(narrow).size.bytes(),
        narrow_lane_bits: narrow_bits,
        widen_a: widen[0],
        widen_b: widen[1],
        blocks,
    })
}

/// The value of every lane of `op`, a vector of `count` `bits`-bit lanes:
/// a constant, or the result of a call of `core::arch`'s own
/// `Simd::splat(constant)` assigned once and never changed, farther than
/// `after` from the root in `walk`.
fn splat<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    op: &Operand<'tcx>,
    count: u64,
    bits: u32,
    walk: &[BasicBlock],
    uses: &Uses,
    after: usize,
) -> Option<u128> {
    let lane = (bits / 8) as usize;
    if op.constant().is_some() {
        let bytes = const_operand_bytes(fx, op, count * lane as u64)?;
        let first = &bytes[..lane];
        if !bytes.chunks(lane).all(|c| c == first) {
            return None;
        }
        let mut v = [0u8; 16];
        v[..lane].copy_from_slice(first);
        return Some(u128::from_le_bytes(v));
    }
    let local = local_of(op)?;
    if uses.defs[local] != 1 || uses.touched[local] {
        return None;
    }
    let mir: &'tcx mir::Body<'tcx> = fx.mir;
    let (i, args) = walk.iter().enumerate().find_map(|(i, &bb)| match &mir.basic_blocks[bb].terminator().kind {
        TerminatorKind::Call { func, args, destination, target: Some(_), .. } if destination.as_local() == Some(local) => {
            Some((i, (func, args)))
        }
        _ => None,
    })?;
    if i < after {
        return None;
    }
    let (func, args) = args;
    let (did, _) = func.const_fn_def()?;
    let tcx = fx.tcx;
    if did.is_local()
        || tcx.crate_name(did.krate).as_str() != "core"
        || tcx.opt_item_name(did)?.as_str() != "splat"
        || tcx.def_path(tcx.parent(tcx.parent(did))).to_string_no_crate_verbose() != "::core_arch::simd"
    {
        return None;
    }
    let [value] = &args[..] else { return None };
    const_operand_u128(fx, &value.node)
}
