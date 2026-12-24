//! Loop vectorizer (`loop_vectorize`).
//!
//! Vectorizes innermost top-tested chain loops and bottom-tested single-block loops
//! (`slice::Iter::fold` shapes) with power-of-two induction steps and invariant bounds
//! (`ult`, `slt`, `ne`), supporting unit-stride, grouped tuple, stride-2, strided record
//! (`StridedGroup`), and AArch64 3-stream byte split/merge accesses, plus integer, widening,
//! boolean zero/nonzero, ordered FP (`fadd`/`fsub`), and accumulator-first FP min/max reductions.
//!
//! The original loop becomes the scalar epilogue. Entry edges route through a guard computing
//! trip count `T`, vector iterations `K`, side-exit guards, hoisted invariant loads (`InvLoad`),
//! and runtime overlap checks before entering the vector loop(s) and middle reduction block.

use forge_ir::analysis::{Cfg, DomTree};
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, loc};
use crate::util::*;

mod conditional;
mod narrow;
mod ramp;

/// Largest loop body (header + body instructions) considered.
const MAX_BODY: usize = 96;
/// Most runtime overlap checks per loop.
const MAX_CHECKS: usize = 16;
/// Interleave by 2 when at most this many vector instructions per part.
const MAX_VEC_FOR_UF2: usize = 24;
/// Most parts a vector iteration is interleaved by.
const MAX_UF: usize = 8;
/// Parts of a loop that only reduces, where the vector registers allow.
const WIDE_UF: usize = 4;
/// Minimum trips for the ZMM qword-reduction tier (shorter scans use YMM).
const ZMM_QRED_MIN_TRIPS: u128 = 128;
/// Live vector register budget for [`WIDE_UF`] (x86-64 without AVX-512).
const WIDE_UF_REGS: usize = 16;
/// Live vector register budget for [`MAX_UF`] (AArch64's 32 vector regs).
const MAX_UF_REGS: usize = 32;
/// Most blocks in a loop chain (header, body blocks and latch).
const MAX_CHAIN: usize = 16;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // wasm32 without `simd128`: no v128 at all.
    if f.ptr_32 && !cx.decls.wasm_simd() {
        return false;
    }
    let mut changed = false;
    // Canonicalize `c ? a + x : a` -> `a + (c ? x : 0)` at O3 before vectorizing.
    let is_select = |i: Inst| matches!(f.inst(i), InstData::Select { .. });
    if cx.level == crate::OptLevel::O3
        && f.layout_insts().any(|(_, i)| is_select(i))
        && chain_loops(f, &analyses(f).cfg).iter().any(|chain| chain.iter().any(|&x| f.block_insts(x).iter().any(|&i| is_select(i))))
    {
        changed |= crate::run_pass("instcombine", f, cx);
        changed |= crate::run_pass("dce", f, cx);
    }
    if cx.decls.x86_64 {
        changed |= ramp::run(f, has_avx2(f, cx));
    }
    let (vectorized, counted) = vectorize_loops(f, target_of(f, cx));
    // Fold and fully unroll known-trip-count vector loops at O3 so temporaries SROA away.
    if counted && cx.level == crate::OptLevel::O3 {
        crate::run_pass("instcombine", f, cx);
        crate::run_pass("unroll", f, cx);
    }
    changed | vectorized
}

/// Whether [`run`] vectorizes the loop with header `h`.
pub(crate) fn takes(f: &Function, cx: &PassCtx, h: Block) -> bool {
    let ana = analyses(f);
    let target = target_of(f, cx);
    chain_loops(f, &ana.cfg).into_iter().chain(self_loops(f)).any(|chain| chain[0] == h && plan(f, &ana.cfg, &chain, target).is_some())
}

/// Retries a promoted bottom-tested reduction by threading live-outs through its writeback edge.
pub(crate) fn retry_promoted(f: &mut Function, cx: &PassCtx, h: Block) {
    let body = f.block_insts(h);
    if body.len() > MAX_BODY
        || f.blocks[h.index()].cold
        || !is_self_loop(f, h)
        || !body.iter().any(|&i| matches!(f.inst(i), InstData::Load { ty, .. } if ty.is_int()))
        || body.iter().any(|&i| f.inst(i).writes_memory())
        || f.block_params(h).iter().any(|&p| !f.value_type(p).is_int())
    {
        return;
    }
    // Keep cleanup and exit args speculative in case carry_store already threaded the sum.
    let mut trial = f.clone();
    crate::run_pass("dce", &mut trial, cx);
    let ana = analyses_dom(&trial);
    let mut blocks = BitSet::new(trial.blocks.len());
    blocks.insert(h.index());
    if !crate::unroll::carry_loop_exit_values(&mut trial, &ana.cfg, ana.dt(), &[h], &blocks) {
        return;
    }
    let target = target_of(&trial, cx);
    let Some(mut plan) = plan(&trial, &ana.cfg, &[h], target) else { return };
    if is_vector_tail(&trial, &ana.cfg, h, plan.iv) || !plan.params.iter().any(|k| matches!(k, ParamKind::Red { .. })) {
        return;
    }
    transform_plan(&mut trial, &mut plan, target);
    *f = trial;
    pipe_fast_mark_cfg_dirty();
}

fn target_of(f: &Function, cx: &PassCtx) -> Target {
    target_of_with(f, cx, no_v512())
}

fn target_of_with(f: &Function, cx: &PassCtx, disable_v512: bool) -> Target {
    let o3 = cx.level == crate::OptLevel::O3;
    let avx2 = has_avx2(f, cx);
    let x86_64 = cx.decls.x86_64 || avx2;
    // AVX512VL enables 128/256-bit qword min/max; FORGE_NO_V512 disables EVEX lowering.
    let qword_minmax = x86_64
        && !f.ptr_32
        && !disable_v512
        && cx.decls.func_by_name(&f.name).is_some_and(|id| {
            cx.decls.func(id).target_features().iter().any(|t| t == "avx512vl")
        });
    Target {
        x86_64,
        aarch64: cx.decls.aarch64 && !f.ptr_32 && !x86_64,
        conditional_stores: o3 && cx.decls.aarch64 && !f.ptr_32 && !x86_64,
        avx2,
        qword_minmax,
        widen_loads: (x86_64 || cx.decls.wasm_simd()) && o3,
        wide_uf: !f.ptr_32 && o3,
        quick_uf2: x86_64,
        stream_stores: x86_64 && o3,
        max_uf: !f.ptr_32 && !x86_64 && o3,
        psadbw_widen: x86_64,
        dot_sad: cx.decls.aarch64 && cx.decls.dot_product && !f.ptr_32 && !x86_64 && o3,
    }
}

/// Whether `f`'s declaration enables AVX2 (directly, via `avxvnni`/`vaes`, or via any AVX-512 feature).
fn has_avx2(f: &Function, cx: &PassCtx) -> bool {
    !f.ptr_32
        && cx.decls.func_by_name(&f.name).is_some_and(|id| {
            cx.decls
                .func(id)
                .target_features()
                .iter()
                .any(|t| matches!(t.as_str(), "avx2" | "avxvnni" | "vaes") || t.starts_with("avx512"))
        })
}

/// Match `rustc_codegen_forge::env_flag` for the `FORGE_NO_V512` rollback switch.
fn no_v512() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("FORGE_NO_V512").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// What the target makes worthwhile.
#[derive(Copy, Clone, Default)]
struct Target {
    /// Targeting AArch64 (wide popcount byte counts and complete three-stream byte split/merge).
    aarch64: bool,
    /// Pack floating-point predicates before individually guarded stores.
    conditional_stores: bool,
    /// Targeting x86-64 (SSE2..SSE4.2 baseline, optionally AVX2).
    x86_64: bool,
    /// Function enables AVX2 (native 256-bit `v256` integer/FP ops and per-lane variable shifts).
    avx2: bool,
    /// The function has packed qword min/max at both 128 and 256 bits.
    qword_minmax: bool,
    /// Pairs of unsigned 32-bit loads widen to 64-bit lanes (see the module docs).
    widen_loads: bool,
    /// Loops that only reduce are interleaved by [`WIDE_UF`].
    wide_uf: bool,
    /// Single-cycle reductions ([`quick_reduction`]) cap interleave at 2 parts.
    quick_uf2: bool,
    /// Schedule small floating point transforms one vector at a time.
    stream_stores: bool,
    /// Allow [`MAX_UF`] interleaving for load-only reductions on 32-reg targets (AArch64).
    max_uf: bool,
    /// Widen unsigned byte sums to 64-bit lanes for x86-64 `psadbw`.
    psadbw_widen: bool,
    /// Emit a mid-sized 32-bit-lane version for AArch64 DotProd byte SAD ([`bounded_byte_sad`]).
    dot_sad: bool,
}

/// True for single-cycle x86-64 vector reductions that saturate loads with 2 accumulators.
fn quick_reduction(pk: &ParamKind) -> bool {
    match *pk {
        ParamKind::Red { op, .. } => matches!(op, BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor),
        ParamKind::ZeroRed { .. } | ParamKind::Ind { .. } | ParamKind::Same => true,
        ParamKind::OrderedFpRed { .. } => false,
    }
}

/// True if `h` is the scalar tail of a vector loop receiving its stepped `iv` from a SIMD loop.
pub(crate) fn is_vector_tail(f: &Function, cfg: &Cfg, h: Block, iv: usize) -> bool {
    cfg.preds(h).iter().any(|&mid| {
        let &[v] = cfg.preds(mid) else { return false };
        if v == mid || !cfg.preds(v).contains(&v) {
            return false;
        }
        let dest = match f.terminator(mid).map(|t| *f.inst(t)) {
            Some(InstData::Jump { dest }) => dest,
            Some(InstData::Brif { then_dest, else_dest, .. }) if (then_dest.block == h) != (else_dest.block == h) => {
                if then_dest.block == h { then_dest } else { else_dest }
            }
            _ => return false,
        };
        let from_v = |x: Value| match f.value_def(x) {
            ValueDef::Param(b, _) => b == v,
            ValueDef::Result(i, _) => f.block_insts(v).contains(&i),
            ValueDef::Alias(_) => false,
        };
        let from_guard = |x: Value| {
            let mut vph = None;
            for &p in cfg.preds(v) {
                if p != v {
                    if vph.is_some() {
                        return false;
                    }
                    vph = Some(p);
                }
            }
            let Some(vph) = vph else { return false };
            let ValueDef::Result(i, _) = f.value_def(x) else { return false };
            // The guard may be a chain of blocks that all leave to `h`.
            let mut at = vph;
            for _ in 0..MAX_CHAIN {
                let &[g] = cfg.preds(at) else { return false };
                if !cfg.preds(h).contains(&g) {
                    return false;
                }
                if f.block_insts(g).contains(&i) {
                    return true;
                }
                at = g;
            }
            false
        };
        f.list(dest.args).get(iv).is_some_and(|&x| {
            let x = f.resolve(x);
            from_v(x) || from_guard(x)
        })
            && f.block_insts(v).iter().any(|&i| match *f.inst(i) {
                InstData::Load { ty, .. } => ty.is_vector(),
                InstData::Store { value, .. } => f.value_type(value).is_vector(),
                InstData::VBinary { .. } => true,
                _ => false,
            })
    })
}

pub fn loop_vectorize(f: &mut Function) -> bool {
    vectorize_loops(f, Target::default()).0
}

/// Vectorizes eligible loops; returns `(any_changed, any_constant_trips)`.
fn vectorize_loops(f: &mut Function, target: Target) -> (bool, bool) {
    let mut cfg = Cfg::compute(f);
    let mut changed = target.conditional_stores && conditional::run(f, &cfg);
    if changed {
        cfg = Cfg::compute(f);
    }
    let mut cands = chain_loops(f, &cfg);
    cands.extend(self_loops(f));
    let mut counted = false;
    for chain in cands {
        if let Some(mut plan) = plan(f, &cfg, &chain, target) {
            counted |= transform_plan(f, &mut plan, target);
            changed = true;
            cfg = Cfg::compute(f);
        }
    }
    (changed, counted)
}

fn transform_plan(f: &mut Function, plan: &mut Plan, target: Target) -> bool {
    if let Some(carried) = plan.exit.as_mut().and_then(|exit| exit.carried.take()) {
        crate::unroll::carry_exit_values(f, &[plan.h], &carried.values, &carried.dt);
        // Reject if any direct outside use remains (vector exit would bypass its def).
        if crate::unroll::loop_values_used_outside(f, &[plan.h], &carried.blocks) {
            return false;
        }
    }
    let constant = constant_trips(f, plan);
    transform(f, plan, target.wide_uf);
    constant
}

fn plan(f: &Function, cfg: &Cfg, chain: &[Block], target: Target) -> Option<Plan> {
    // A cold loop is not worth a guard and a second copy.
    if chain.iter().any(|b| f.blocks[b.index()].cold) {
        return None;
    }
    analyze(f, cfg, chain, Target { widen_loads: target.widen_loads && chain.len() == 2, ..target })
}

/// True if `plan`'s loop has a single entry and constant induction start and bound.
fn constant_trips(f: &Function, plan: &Plan) -> bool {
    let [(t, e)] = plan.entries[..] else { return false };
    let start = f.list(edge(f, t, e as usize).args).get(plan.iv).copied();
    start.is_some_and(|v| iconst_of(f, f.resolve(v)).is_some()) && iconst_of(f, f.resolve(plan.bound)).is_some()
}

/// Two-block natural loops `(H, B)` where `H` branches to `B` and `B` jumps back to `H` with `H` as its sole pred.
pub(crate) fn two_block_loops(f: &Function) -> Vec<(Block, Block)> {
    let mut npreds = vec![0u32; f.blocks.len()];
    let mut cands = Vec::new();
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| npreds[bc.block.index()] += 1);
            if let InstData::Jump { dest } = *f.inst(t)
                && dest.block != b
            {
                cands.push((dest.block, b));
            }
        }
    }
    cands.retain(|&(h, b)| {
        npreds[b.index()] == 1
            && match f.terminator(h).map(|t| *f.inst(t)) {
                Some(InstData::Brif { then_dest, else_dest, .. }) => {
                    (then_dest.block == b) != (else_dest.block == b) && then_dest.block != h && else_dest.block != h
                }
                _ => false,
            }
    });
    cands
}

/// The edges of terminator `t` that go to `to`.
fn edges_to(f: &Function, t: Inst, to: Block) -> usize {
    (0..num_edges(f, t)).filter(|&e| edge(f, t, e).block == to).count()
}

/// Innermost loops `[H, B1, .., Bk]`: `Bk` jumps to `H`, each `Bi` has one predecessor, the rest branch once to the next block.
pub(crate) fn chain_loops(f: &Function, cfg: &Cfg) -> Vec<Vec<Block>> {
    let mut npreds = vec![0u32; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| npreds[bc.block.index()] += 1);
        }
    }
    let mut out = Vec::new();
    'latches: for &latch in &f.layout {
        let Some(t) = f.terminator(latch) else { continue };
        let InstData::Jump { dest } = *f.inst(t) else { continue };
        let h = dest.block;
        if h == latch {
            continue;
        }
        let mut chain = vec![latch];
        loop {
            let cur = *chain.last().unwrap();
            if chain.len() >= MAX_CHAIN || npreds[cur.index()] != 1 {
                continue 'latches;
            }
            let &[p] = cfg.preds(cur) else { continue 'latches };
            if p == h {
                break;
            }
            if chain.contains(&p) {
                continue 'latches;
            }
            chain.push(p);
        }
        chain.push(h);
        chain.reverse();
        let ok = chain[..chain.len() - 1].iter().enumerate().all(|(k, &b)| {
            let Some(t) = f.terminator(b) else { return false };
            let shape = match f.inst(t) {
                InstData::Brif { .. } => true,
                InstData::Switch { .. } | InstData::Jump { .. } => k > 0,
                _ => false,
            };
            let mut leaves = true;
            f.for_each_dest(t, |bc| leaves &= bc.block == chain[k + 1] || !chain.contains(&bc.block));
            shape && leaves && edges_to(f, t, chain[k + 1]) == 1
        });
        if ok {
            out.push(chain);
        }
    }
    out
}

/// Bottom-tested single-block self-loops `[B]`.
fn self_loops(f: &Function) -> impl Iterator<Item = Vec<Block>> + '_ {
    f.layout.iter().copied().filter(|&b| is_self_loop(f, b)).map(|b| vec![b])
}

fn is_self_loop(f: &Function, b: Block) -> bool {
    f.terminator(b).is_some_and(|t| matches!(f.inst(t), InstData::Brif { .. }) && edges_to(f, t, b) == 1)
}

/// What must hold on the hot path at a side exit, for every vector iteration.
#[derive(Clone, PartialEq, Eq, Debug)]
enum SideGuard {
    /// The loop-invariant `v` is nonzero (`want`) or zero.
    Truth { v: Value, want: bool },
    /// The loop-invariant selector `v` is one of `cases`, or none of them when `default`.
    Cases { v: Value, cases: SmallVec<[u64; 4]>, default: bool },
    /// `x cc l` (`l` loop invariant, or 0 when `None`), with `x` growing by `stride` (a power of two) per iteration.
    Range { x: Value, stride: i64, l: Option<Value>, cc: IntCC },
    /// `lo <=u hi` checked at re-entry guards (`entered_twice`) to keep pruned [`SideGuard::Range`] valid across wraps.
    TailUle { lo: Value, hi: Value },
}

/// Loop-invariant load hoisted into the guard for vector iterations.
/// Sound iff: (1) no vector store touches its bytes (proven or runtime-checked via
/// [`Plan::inv_checks`] with non-wrapping range checks `K * bytes <= ptr_max` and `start <= end`),
/// (2) the first iteration executes it before any store ([`first_turn_loads`]), and
/// (3) the guard runs it only after earlier stage tests pass.
struct InvLoad {
    inst: Inst,
    /// The stage of the guard that makes the load (see [`Plan::guards`]).
    stage: u32,
}

/// Bytes `[addr + lo, addr + hi)` that hold [`InvLoad`]s.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
struct InvRange {
    addr: Value,
    lo: i64,
    hi: i64,
}

/// Max byte span of an [`InvRange`] for merging adjacent overlap checks.
const MAX_INV_RANGE: i64 = 64;

/// Loads reached on iteration 0 before any store, trap, or opaque op, mapped to their chain block index.
fn first_turn_loads(f: &Function, chain: &[Block]) -> FxHashMap<Inst, u32> {
    let mut loads = FxHashMap::default();
    for (k, &b) in chain.iter().enumerate() {
        let insts = f.block_insts(b);
        for &i in &insts[..insts.len() - 1] {
            match *f.inst(i) {
                InstData::Load { flags, .. } if flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE) => {
                    loads.insert(i, k as u32);
                }
                ref d if d.is_pure() => {}
                _ => return loads,
            }
        }
    }
    loads
}

/// `v` is computed only by pure instructions of `cond` (the loop blocks after the header), so the guard may compute it early.
fn speculatable(f: &Function, cond: &FxHashMap<Inst, ()>, v: Value, seen: &mut FxHashMap<Value, ()>) -> bool {
    let v = f.resolve(v);
    if seen.insert(v, ()).is_some() {
        return true;
    }
    let ValueDef::Result(i, _) = f.value_def(v) else { return true };
    if !cond.contains_key(&i) {
        return true;
    }
    if !f.inst(i).is_pure() {
        return false;
    }
    let mut ok = true;
    f.for_each_arg(i, |a| ok &= speculatable(f, cond, a, seen));
    ok
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum ZeroRedKind {
    /// `p' = band(p, icmp eq val, 0)`: `fin = band(p0, all_zero)`
    AllZeroAnd,
    /// `p' = select(icmp eq val, 0, p, 0)` (or `select(icmp ne val, 0, 0, p)`): `fin = select(all_zero, p0, 0)`
    AllZeroSelect,
    /// `p' = bor(p, icmp ne val, 0)`: `fin = bor(p0, any_nz)`
    AnyNonZeroOr,
    /// `p' = select(icmp ne val, 0, 1, p)` (or `select(icmp eq val, 0, p, 1)`): `fin = select(any_nz, 1, p0)`
    AnyNonZeroSelect,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum ParamKind {
    /// `p' = p + step`.
    Ind { step: i64 },
    /// `r' = op(r, x)` (`isub` and `fmin`/`fmax` require accumulator on LHS to preserve NaN tie-breaking).
    Red { op: BinaryOp, upd: Value, x: Value },
    /// Boolean all-zero / any-nonzero reduction over a vector lane value `val`.
    ZeroRed { kind: ZeroRedKind, upd: Value, val: Value },
    /// Ordered FP `fadd`/`fsub` reduction accumulated in strict left-to-right IEEE-754 order.
    OrderedFpRed { op: BinaryOp, upd: Value, x: Value, acc_lhs: bool },
    /// Not changed by the loop.
    Same,
}

/// Matches narrow `abs_diff` (`trunc(abs(ext(a) - ext(b)))`); compares narrow operands before subtracting.
fn narrow_absdiff(f: &Function, arg: Value, dst: Type) -> Option<(IntCC, Value, Value)> {
    if !matches!(dst, Type::I8 | Type::I16) || f.value_type(arg).bits() <= dst.bits() {
        return None;
    }
    let def = |v| f.value_inst_data(f.resolve(v)).copied();
    let zero = |v| iconst_of(f, f.resolve(v)).is_some_and(|(_, k)| k == 0);
    let InstData::Select { cond, args: [a, b] } = def(arg)? else { return None };
    let InstData::Icmp { mut cc, args: [mut d, k] } = def(cond)? else { return None };
    if !zero(k) {
        if !zero(d) { return None; }
        d = k;
        cc = cc.swap();
    }
    let (neg, pos) = match cc {
        IntCC::Slt | IntCC::Sle => (a, b),
        IntCC::Sgt | IntCC::Sge => (b, a),
        _ => return None,
    };
    let d = f.resolve(d);
    if f.resolve(pos) != d { return None; }
    let narg = match def(neg)? {
        InstData::Unary { op: UnaryOp::Ineg, arg, .. } => arg,
        InstData::Binary { op: BinaryOp::Isub, args: [z, arg] } if zero(z) => arg,
        _ => return None,
    };
    if f.resolve(narg) != d { return None; }
    let InstData::Binary { op: BinaryOp::Isub, args: [wa, wb] } = def(d)? else { return None };
    let ext = |v| match def(v)? {
        InstData::Unary { op: op @ (UnaryOp::Uext | UnaryOp::Sext), arg, .. }
            if f.value_type(arg) == dst => Some((op, arg)),
        _ => None,
    };
    let (ea, x) = ext(wa)?;
    let (eb, y) = ext(wb)?;
    (ea == eb).then_some((if ea == UnaryOp::Uext { IntCC::Ult } else { IntCC::Slt }, x, y))
}

/// Matches lowered unsigned saturating subtraction `lhs.saturating_sub(rhs)` (`overflow.usub` or `icmp`+`select`).
fn match_usub_sat(f: &Function, cond: Value, a: Value, b: Value) -> Option<(Value, Value)> {
    let cond = f.resolve(cond);
    let (a, b) = (f.resolve(a), f.resolve(b));
    let ty = f.value_type(a);
    if !ty.is_int() || VecShape::from_lane(ty).is_none() || f.value_type(b) != ty {
        return None;
    }
    // Form 1: `(val, of) = overflow.usub lhs, rhs; select of, 0, val`
    if let ValueDef::Result(ov, 1) = f.value_def(cond)
        && let InstData::Overflow { op: OverflowOp::Usub, args: [lhs, rhs] } = *f.inst(ov)
        && iconst_of(f, a).is_some_and(|(_, k)| k == 0)
        && b == f.resolve(f.result(ov, 0))
    {
        return Some((f.resolve(lhs), f.resolve(rhs)));
    }
    // Form 2: `icmp` selecting between `lhs - rhs` and `0` (or `lhs` when `rhs == 1`).
    let InstData::Icmp { cc, args: [cx, cy] } = *f.value_inst_data(cond)? else { return None };
    let (cx, cy) = (f.resolve(cx), f.resolve(cy));
    if f.value_type(cx) != ty {
        return None;
    }
    for (sub_arm, zero_arm, eff_cc) in [(a, b, cc), (b, a, cc.inverse())] {
        let Some(&InstData::Binary { op: BinaryOp::Isub, args: [lhs, rhs] }) = f.value_inst_data(sub_arm) else {
            continue;
        };
        let (lhs, rhs) = (f.resolve(lhs), f.resolve(rhs));
        let zero_is_const0 = iconst_of(f, zero_arm).is_some_and(|(_, k)| k == 0);
        if zero_is_const0
            && ((cx == lhs && cy == rhs && matches!(eff_cc, IntCC::Uge | IntCC::Ugt))
                || (cx == rhs && cy == lhs && matches!(eff_cc, IntCC::Ule | IntCC::Ult)))
        {
            return Some((lhs, rhs));
        }
        if (zero_is_const0 || zero_arm == lhs)
            && iconst_of(f, rhs).is_some_and(|(_, k)| k == 1)
            && ((cx == lhs && iconst_of(f, cy).is_some_and(|(_, k)| k == 0) && matches!(eff_cc, IntCC::Ne | IntCC::Ugt))
                || (cy == lhs && iconst_of(f, cx).is_some_and(|(_, k)| k == 0) && matches!(eff_cc, IntCC::Ne | IntCC::Ult)))
        {
            return Some((lhs, rhs));
        }
    }
    None
}

/// Matches boolean all-zero / any-nonzero reduction updates (`band`/`bor`/`select` against `0`/`1`).
fn match_zero_red(f: &Function, p: Value, upd: Value) -> Option<(ZeroRedKind, Value)> {
    let is_zero_cmp = |v: Value| -> Option<(Value, bool)> {
        let &InstData::Icmp { cc, args: [x, y] } = f.value_inst_data(f.resolve(v))? else { return None };
        if !matches!(cc, IntCC::Eq | IntCC::Ne) {
            return None;
        }
        let (x, y) = (f.resolve(x), f.resolve(y));
        let val = if iconst_of(f, y).is_some_and(|(_, k)| k == 0) {
            x
        } else if iconst_of(f, x).is_some_and(|(_, k)| k == 0) {
            y
        } else {
            return None;
        };
        let vt = f.value_type(val);
        (vt.is_int() && VecShape::from_lane(vt).is_some()).then_some((val, cc == IntCC::Eq))
    };
    let pt = f.value_type(p);
    match *f.value_inst_data(upd)? {
        InstData::Binary { op: BinaryOp::Band, args: [x, y] } if pt == Type::I8 => {
            let (x, y) = (f.resolve(x), f.resolve(y));
            let cmp = if x == p { y } else if y == p { x } else { return None };
            let (val, is_eq) = is_zero_cmp(cmp)?;
            is_eq.then_some((ZeroRedKind::AllZeroAnd, val))
        }
        InstData::Binary { op: BinaryOp::Bor, args: [x, y] } if pt == Type::I8 => {
            let (x, y) = (f.resolve(x), f.resolve(y));
            let cmp = if x == p { y } else if y == p { x } else { return None };
            let (val, is_eq) = is_zero_cmp(cmp)?;
            (!is_eq).then_some((ZeroRedKind::AnyNonZeroOr, val))
        }
        InstData::Select { cond, args: [t_arm, f_arm] } => {
            let (cond, t_arm, f_arm) = (f.resolve(cond), f.resolve(t_arm), f.resolve(f_arm));
            if let Some((val, is_eq)) = is_zero_cmp(cond) {
                let (on_zero, on_nz) = if is_eq { (t_arm, f_arm) } else { (f_arm, t_arm) };
                if on_zero == p {
                    if iconst_of(f, on_nz).is_some_and(|(_, k)| k == 0) {
                        return Some((ZeroRedKind::AllZeroSelect, val));
                    }
                    if iconst_of(f, on_nz).is_some_and(|(_, k)| k == 1) {
                        return Some((ZeroRedKind::AnyNonZeroSelect, val));
                    }
                }
            } else if f_arm == p {
                let vt = f.value_type(cond);
                if vt.is_int() && VecShape::from_lane(vt).is_some() {
                    if iconst_of(f, t_arm).is_some_and(|(_, k)| k == 0) {
                        return Some((ZeroRedKind::AllZeroSelect, cond));
                    }
                    if iconst_of(f, t_arm).is_some_and(|(_, k)| k == 1) {
                        return Some((ZeroRedKind::AnyNonZeroSelect, cond));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Kind {
    /// Scalar computed for lane 0; lane `k` = lane 0 + k * stride. `hoist`:
    /// depends only on loop-invariant values (computable before the loop).
    Uni { stride: i64, hoist: bool },
    /// Lane-wise vector value.
    Vec,
    /// Two contiguous i32 loads packed into the low half of a vector.
    PackedDwords,
    /// Lane mask (all-0s / all-1s per lane of the given bit width: 8, 16, 32, or 64).
    /// Scalar IR type is `i8` with value 0 or 1.
    Mask(u32),
}

type TupleVals = SmallVec<[Value; 4]>;

#[derive(Clone, Debug)]
enum GroupExpr {
    /// Loop-invariant scalar tuple `[v_0, ..., v_{G-1}]`, packed once in `vph`.
    Inv(TupleVals),
    /// Contiguous `G`-element load starting at `inst0`, with `MemFlags`
    /// intersected across all lanes of the group.
    Load { inst0: Inst, flags: MemFlags },
    /// Lane-wise binary op on two grouped expressions.
    Binary { op: BinaryOp, shape: VecShape, lhs: usize, rhs: usize },
    /// Lane-wise unary op (or bitcast/nonnull passthrough).
    Unary { op: UnaryOp, shape: VecShape, arg: usize },
    /// Lane-wise integer compare feeding a select.
    Icmp { cc: IntCC, shape: VecShape, lhs: usize, rhs: usize },
    /// Lane-wise float compare feeding a select.
    Fcmp { cc: FloatCC, shape: VecShape, lhs: usize, rhs: usize },
    /// Lane-wise select on a grouped compare mask.
    Select { cond: usize, a: usize, b: usize },
}

struct GroupStore {
    inst0: Inst,
    flags: MemFlags,
    val: usize,
}

struct GroupPlan {
    exprs: Vec<GroupExpr>,
    stores: Vec<GroupStore>,
}

/// Paired adjacent stride-2 load group (`base[2*i]`, `base[2*i+1]`): contiguous `2*VF` load + deinterleave.
#[derive(Clone, Debug)]
struct Stride2Pair {
    /// Canonical even-element load (`base[2 * i]`).
    even: Inst,
    /// Intersected `MemFlags` across all loads in the pair.
    flags: MemFlags,
}

/// Paired adjacent stride-2 store group (`base[2*i]`, `base[2*i+1]`): interleave + contiguous `2*VF` store.
#[derive(Clone, Debug)]
struct Stride2StorePair {
    /// Even-element store (`base[2 * i]`).
    even: Inst,
    /// Odd-element store (`base[2 * i + 1]`).
    odd: Inst,
    /// Later of `even` and `odd` in `body`, where the interleaved store emits.
    emit_at: Inst,
    /// Intersected `MemFlags` across both stores in the pair.
    flags: MemFlags,
}

/// Record loads of `factor` (3 or 4) 32/64-bit fields per iteration, deinterleaved per field.
/// If the last field is unread (`reads_past_end`), leaves >=1 iteration to the scalar tail.
#[derive(Clone, Debug)]
struct StridedGroup {
    /// A load of the lowest field read, which counts as field 0.
    base: Inst,
    /// Elements per record: 3 or 4.
    factor: u32,
    /// Bit `k` is set when field `k` is read. Field 0 always is.
    used: u8,
    /// Intersected `MemFlags` across all loads of the group.
    flags: MemFlags,
}

impl StridedGroup {
    fn uses(&self, field: u32) -> bool {
        self.used >> field & 1 != 0
    }

    /// Whether the last field is not read, so that the vector loads may end
    /// after the last field that is.
    fn reads_past_end(&self) -> bool {
        !self.uses(self.factor - 1)
    }

    /// Where field `field` of two records of 64-bit elements is: the vector
    /// and the lane, for each record.
    fn pair(&self, field: u32) -> [(u32, u8); 2] {
        [field, field + self.factor].map(|e| (e / 2, (e % 2) as u8))
    }

    /// The vectors of `lanes` (2 or 4) records that hold a field read, as a
    /// bit set.
    fn vectors(&self, lanes: u32) -> u8 {
        if lanes == 4 {
            return (1 << self.factor) - 1;
        }
        (0..self.factor).filter(|&k| self.uses(k)).flat_map(|k| self.pair(k)).fold(0, |set, (q, _)| set | 1 << q)
    }

    /// Shuffles [`Emitter::deinterleave`] emits for `lanes` (2 or 4) records.
    fn shuffles(&self, lanes: u32, x86_64: bool) -> u32 {
        let fields = self.used.count_ones();
        let any = |set: u8| u32::from(self.used & set != 0);
        match (self.factor, lanes) {
            (_, 2) => fields,
            (3, _) if x86_64 => fields + 1 + any(0b110),
            (3, _) => 3 * fields,
            _ => fields + 2 * any(0b0011) + 2 * any(0b1100),
        }
    }
}

/// The [`StridedGroup`]s of a loop.
#[derive(Clone, Debug, Default)]
struct StridedLoads {
    groups: Vec<StridedGroup>,
    /// The group and the field of each load.
    map: FxHashMap<Inst, (usize, u32)>,
}

impl StridedLoads {
    /// Groups the loads in `an.strided_loads` the plan uses, whose lanes must
    /// all be `w` bits wide.
    fn collect(f: &Function, an: &Analyzer, w: u32, header_entry: Option<(Block, &[Value])>) -> Option<StridedLoads> {
        let mut out = StridedLoads::default();
        let mut left = an.strided_loads.clone();
        left.retain(|&(i, _)| an.kinds.contains_key(&f.first_result(i)));
        while let Some(&(i0, factor)) = left.first() {
            let InstData::Load { ty, addr: a0, offset: o0, .. } = *f.inst(i0) else { unreachable!() };
            if ty.bits() != w {
                return None;
            }
            let b = u64::from(ty.bytes());
            // The loads a whole number of elements away. They all advance by
            // the same stride, so the distance holds in every iteration.
            let mut near: SmallVec<[(i64, Inst); 8]> = SmallVec::new();
            near.push((0, i0));
            for &(i, g) in &left[1..] {
                let InstData::Load { ty: t, addr, offset, .. } = *f.inst(i) else { unreachable!() };
                if g == factor
                    && t.bits() == w
                    && let Some(d) = const_addr_diff(f, a0, o0, addr, offset, header_entry)
                    && d.unsigned_abs().is_multiple_of(b)
                {
                    near.push((d, i));
                }
            }
            // One record from the lowest of them. What lies beyond (`v[i + 1]`
            // next to `v[i]`) is left for another group.
            near.sort_by_key(|&(d, _)| d);
            let (min, base) = near[0];
            let InstData::Load { flags, .. } = *f.inst(base) else { unreachable!() };
            let mut group = StridedGroup { base, factor, used: 0, flags };
            for &(d, i) in &near {
                let field = d.abs_diff(min) / b;
                if field >= u64::from(factor) {
                    break;
                }
                let InstData::Load { flags, .. } = *f.inst(i) else { unreachable!() };
                group.flags = group.flags.common(flags);
                group.used |= 1 << field;
                out.map.insert(i, (out.groups.len(), field as u32));
            }
            left.retain(|(i, _)| !out.map.contains_key(i));
            if group.used.count_ones() < factor {
                // Nothing is known about writes to the fields in between.
                group.flags = group.flags.without(MemFlags::READONLY).without(MemFlags::SCOPED);
            }
            out.groups.push(group);
        }
        Some(out)
    }

    /// Whether the vector loop must leave an iteration to the scalar loop.
    fn needs_tail(&self) -> bool {
        self.groups.iter().any(StridedGroup::reads_past_end)
    }
}

/// One unit-stride planar byte stream paired with one physical lane of the
/// contiguous three-byte stream (offset `k` in `base[3 * i + k]`).
#[derive(Copy, Clone, Debug)]
struct TripleSide {
    addr: Value,
    offset: i32,
}

/// Complete, statically disjoint 3-stream byte split (`split`) or merge (`!split`), 16 iterations/vector.
#[derive(Clone, Debug)]
struct TriplePlan {
    split: bool,
    /// Address and field offset of physical byte 0 of the contiguous stream.
    triple_addr: Value,
    triple_offset: i32,
    /// The planar stream paired with physical triple byte `k` (0, 1, 2).
    planar: [TripleSide; 3],
    /// Common flags of all six accesses (notrap, nonvolatile, non-atomic).
    flags: MemFlags,
}

struct Plan {
    h: Block,
    /// Outside edges entering the header.
    entries: Vec<(Inst, u32)>,
    params: Vec<ParamKind>,
    /// Index of the exit induction param, the bound, and the stay condition
    /// `p cc n` (`Ult`, `Slt` or `Ne`).
    iv: usize,
    bound: Value,
    cc: IntCC,
    kinds: FxHashMap<Value, Kind>,
    /// Loop instructions in emission order, terminators excluded.
    body: Vec<Inst>,
    in_loop: FxHashMap<Inst, ()>,
    /// Pairs of accesses `(store, other)` needing a runtime disjointness check.
    checks: Vec<(Inst, Inst)>,
    /// Loads the guard makes for the vector iterations, in program order.
    inv: Vec<InvLoad>,
    /// Stores and the bytes of [`Plan::inv`] they must be checked against.
    inv_checks: Vec<(Inst, InvRange)>,
    /// Target vector register width in bits: 128, 256, or the qword-scan-only 512.
    vec_bits: u32,
    /// Maximum lane width in bits among vectorized values (`8`, `16`, `32`, or `64`).
    w: u32,
    /// Elements per scalar iteration (1 = unit stride; power of two > 1 = grouped contiguous stride `group * w/8`).
    group: u32,
    uf: u32,
    /// Emit the whole body for each part, with loads first.
    part_major: bool,
    /// Reversed loads (see `Analyzer::rev`).
    rev: Vec<Inst>,
    /// Paired adjacent stride-2 loads (`2 * i` and `2 * i + 1`).
    stride2_pairs: Vec<Stride2Pair>,
    /// Maps each stride-2 load instruction to `(pair_idx, is_odd)`.
    stride2_map: FxHashMap<Inst, (usize, bool)>,
    /// Paired adjacent stride-2 stores (`2 * i` and `2 * i + 1`).
    stride2_store_pairs: Vec<Stride2StorePair>,
    /// Maps each stride-2 store instruction to `(pair_idx, is_odd)`.
    stride2_store_map: FxHashMap<Inst, (usize, bool)>,
    /// Loads of records of 3 or 4 elements.
    strided: StridedLoads,
    /// Complete three-stream byte split/merge, when this is one.
    triple: Option<TriplePlan>,
    /// Side exits paired with guard stage (stage loads precede stage tests; stage 0 follows trip count).
    guards: Vec<(SideGuard, u32)>,
    /// If both parts can feed one full-width store, their shared computation.
    narrow: Option<narrow::Pairs>,
    /// Present iff `group > 1`.
    grouped: Option<GroupPlan>,
    /// The exit of a bottom-tested loop and its edge's arguments.
    exit: Option<BottomExit>,
    /// By header param: the sum is wider than what it adds (see [`Widen`]).
    widen: Vec<Option<Widen>>,
    /// Emit 3-step `u8 -> u64` unsigned widening sums for SSE2/AVX2 `psadbw`.
    psadbw_widen: bool,
    /// Targeting x86-64 (SSE2..AVX2; no native 64-bit arithmetic right shift).
    x86_64: bool,
    /// Targeting AArch64 (gates multi-group pointer-IV promotion).
    aarch64: bool,
    /// See [`Target::dot_sad`].
    dot_sad: bool,
}

/// A distinct `(base, shift)` address stream for multi-group pointer promotion.
struct MultiGroup {
    base: Value,
    shift: u32,
    entries: SmallVec<[(Inst, Value); 4]>,
}

/// The pointer loop params and ends promoted for a multi-group vector loop.
struct MultiPromo {
    ptr_next: SmallVec<[Value; 4]>,
    ptr_init: SmallVec<[Value; 4]>,
    control: usize,
    ptr_end: Value,
}

/// A reduction with input lanes narrower than its accumulator.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Widen {
    Extend { src: Value, signed: bool },
    /// Conditional count of a narrow `Kind::Mask(mask_w)` into a wider accumulator.
    ExtendMask { mask: Value, mask_w: u32, invert: bool },
    /// Conditional sum `select(mask, ext(src), 0)` (or inverted) with `mask_w == src.bits() < sum.bits()`.
    ExtendMasked { mask: Value, src: Value, signed: bool, invert: bool },
    /// Sum of an affine sequence at positions selected by byte flags.
    Masked { flags: Value, base: Value, stride: i64 },
    /// AArch64 32x32->64 widening product reduction from resolved `i32` loads `a`/`b`.
    Product { a: Value, b: Value, signed: bool },
    /// Square sign-extended i16 samples, then sum the nonnegative squares.
    WordSquare { src: Value },
    /// Wrapping qword sum of unsigned byte absolute differences.
    ByteSad { a: Value, b: Value },
}

impl Widen {
    fn biased_byte_sum(self, f: &Function, psadbw_widen: bool, sum: Type) -> bool {
        psadbw_widen && sum == Type::I64
            && matches!(self, Self::Extend { src, signed: true } if f.value_type(src) == Type::I8)
    }
}

/// Match Rust's unsigned byte `abs_diff` accumulated into a wrapping `i64`:
/// `uext.i64(trunc.i8(abs(uext(a) - uext(b))))`.
fn widening_byte_sad(f: &Function, x: Value) -> Option<(Value, Value)> {
    let def = |v| f.value_inst_data(f.resolve(v));
    let &InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg } = def(x)? else { return None };
    let &InstData::Unary { op: UnaryOp::Trunc, ty: Type::I8, arg } = def(arg)? else { return None };
    let (IntCC::Ult, a, b) = narrow_absdiff(f, arg, Type::I8)? else { return None };
    Some((f.resolve(a), f.resolve(b)))
}

/// If `x` converts an `i8` boolean to a `0`/`1` count (`uext`/`sext` of `i8`,
/// or `select(cond, 1, 0)` / `select(cond, 0, 1)`), returns `(cond, invert)`.
fn mask_count_arg(f: &Function, x: Value) -> Option<(Value, bool)> {
    match *f.value_inst_data(f.resolve(x))? {
        InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. } if f.value_type(arg) == Type::I8 => {
            Some((f.resolve(arg), false))
        }
        InstData::Select { cond, args: [a, b] } => {
            let (a, b) = (f.resolve(a), f.resolve(b));
            if iconst_of(f, a).is_some_and(|(_, k)| k == 1) && iconst_of(f, b).is_some_and(|(_, k)| k == 0) {
                Some((f.resolve(cond), false))
            } else if iconst_of(f, a).is_some_and(|(_, k)| k == 0) && iconst_of(f, b).is_some_and(|(_, k)| k == 1) {
                Some((f.resolve(cond), true))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// If `x` is `select(cond, ext(src), 0)` (or inverted) where `ext` widens `src`
/// to `sum`, returns `(cond, src, signed, invert)`.
fn widening_masked_src(f: &Function, x: Value, sum: Type) -> Option<(Value, Value, bool, bool)> {
    let &InstData::Select { cond, args: [a, b] } = f.value_inst_data(f.resolve(x))? else { return None };
    let cond = f.resolve(cond);
    for (arm, zero_arm, invert) in [(a, b, false), (b, a, true)] {
        if !iconst_of(f, f.resolve(zero_arm)).is_some_and(|(_, k)| k == 0) {
            continue;
        }
        let Some(&InstData::Unary { op: ext @ (UnaryOp::Uext | UnaryOp::Sext), arg, .. }) =
            f.value_inst_data(f.resolve(arm))
        else {
            continue;
        };
        let src = f.resolve(arg);
        let from = f.value_type(src);
        let narrower = matches!(from, Type::I8 | Type::I16 | Type::I32)
            && matches!(sum, Type::I16 | Type::I32 | Type::I64)
            && from.bits() < sum.bits();
        if narrower {
            return Some((cond, src, ext == UnaryOp::Sext, invert));
        }
    }
    None
}

/// The value a sum extends, if the reduction `r op x` is a sum that is wider
/// than what it adds.
fn widening(f: &Function, op: BinaryOp, x: Value, sum: Type) -> Option<(Value, bool)> {
    if !matches!(op, BinaryOp::Iadd | BinaryOp::Isub) {
        return None;
    }
    let &InstData::Unary { op: ext @ (UnaryOp::Uext | UnaryOp::Sext), arg, .. } = f.value_inst_data(f.resolve(x))? else { return None };
    let src = f.resolve(arg);
    let from = f.value_type(src);
    // Compares are handled as `Kind::Mask` (via `Widen::ExtendMask` or same-width `raw_mask_sub`).
    let narrower = matches!(from, Type::I8 | Type::I16 | Type::I32) && matches!(sum, Type::I16 | Type::I32 | Type::I64) && from.bits() < sum.bits();
    let mask = matches!(f.value_inst_data(src), Some(InstData::Icmp { .. } | InstData::Fcmp { .. }));
    (narrower && !mask).then_some((src, ext == UnaryOp::Sext))
}

/// Matches `r + sext(x)*sext(x)` for `i16` `x` (square is exact and nonnegative in `i32`, <= 2^30).
fn widening_word_square(
    f: &Function,
    op: BinaryOp,
    x: Value,
    sum: Type,
    uses: &FxHashMap<Value, u32>,
    in_loop: &FxHashMap<Inst, ()>,
) -> Option<Value> {
    if op != BinaryOp::Iadd || sum != Type::I64 {
        return None;
    }
    let node = |v: Value, n: u32| {
        let v = f.resolve(v);
        let i = f.value_inst(v)?;
        (in_loop.contains_key(&i) && uses.get(&v) == Some(&n)).then_some(i)
    };
    let x = f.resolve(x);
    let (mul, ty) = match *f.inst(node(x, 1)?) {
        InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, ty: Type::I64, arg }
            if f.value_type(arg) == Type::I32 =>
        {
            (node(arg, 1)?, Type::I32)
        }
        _ => (node(x, 1)?, Type::I64),
    };
    let InstData::Binary { op: BinaryOp::Imul, args: [a, b] } = *f.inst(mul) else { return None };
    if f.resolve(a) != f.resolve(b) {
        return None;
    }
    let InstData::Unary { op: UnaryOp::Sext, ty: to, arg } = *f.inst(node(a, 2)?) else { return None };
    (ty == to && f.value_type(arg) == Type::I16).then(|| f.resolve(arg))
}

/// Matches AArch64 `r + imul(ext(a), ext(b))` for same-signedness `i32 -> i64` extended loads.
fn widening_product(
    f: &Function,
    op: BinaryOp,
    x: Value,
    sum: Type,
    uses: &FxHashMap<Value, u32>,
    in_loop: &FxHashMap<Inst, ()>,
) -> Option<(Value, Value, bool)> {
    if op != BinaryOp::Iadd || sum != Type::I64 {
        return None;
    }
    let x = f.resolve(x);
    if f.value_type(x) != Type::I64 || uses.get(&x).copied().unwrap_or(0) != 1 {
        return None;
    }
    let ValueDef::Result(pi, 0) = f.value_def(x) else { return None };
    if !in_loop.contains_key(&pi) {
        return None;
    }
    let &InstData::Binary { op: BinaryOp::Imul, args: [ea, eb] } = f.value_inst_data(x)? else { return None };
    let ext = |v: Value| -> Option<(Value, Value, bool)> {
        let v = f.resolve(v);
        let ValueDef::Result(ei, 0) = f.value_def(v) else { return None };
        if !in_loop.contains_key(&ei) || f.value_type(v) != Type::I64 {
            return None;
        }
        let InstData::Unary { op: eop @ (UnaryOp::Uext | UnaryOp::Sext), ty: Type::I64, arg } = *f.inst(ei) else { return None };
        let src = f.resolve(arg);
        if f.value_type(src) != Type::I32 {
            return None;
        }
        let ValueDef::Result(li, 0) = f.value_def(src) else { return None };
        if !in_loop.contains_key(&li) {
            return None;
        }
        let InstData::Load { ty: Type::I32, flags, .. } = *f.inst(li) else { return None };
        if flags.contains(MemFlags::VOLATILE) {
            return None;
        }
        Some((v, src, eop == UnaryOp::Sext))
    };
    let ra = f.resolve(ea);
    let rb = f.resolve(eb);
    let (va, a, signed) = ext(ra)?;
    if ra == rb {
        if uses.get(&va).copied().unwrap_or(0) != 2 {
            return None;
        }
        return Some((a, a, signed));
    }
    if uses.get(&va).copied().unwrap_or(0) != 1 {
        return None;
    }
    let (vb, b, signed_b) = ext(rb)?;
    if uses.get(&vb).copied().unwrap_or(0) != 1 || signed != signed_b {
        return None;
    }
    Some((a, b, signed))
}

struct BottomExit {
    block: Block,
    args: SmallVec<[ExitArg; 4]>,
    /// Defer changes to the scalar edge until the whole plan succeeds.
    carried: Option<Box<CarriedReductions>>,
}

struct CarriedReductions {
    blocks: BitSet,
    dt: DomTree,
    values: Vec<(Block, Value)>,
}

/// An argument of the exit edge of a bottom-tested loop.
#[derive(Copy, Clone, Debug)]
enum ExitArg {
    /// A value from outside the loop.
    Inv(Value),
    /// What the header param of this index is in the next iteration.
    Next(usize),
}

impl Plan {
    /// Scalar iterations per single vector part.
    fn vf(&self) -> u32 {
        (self.vec_bits / self.w) / self.group
    }

    /// Bytes per full vector (`16` for `v128`, `32` for `v256`).
    fn vec_bytes(&self) -> u32 {
        self.vec_bits / 8
    }

    /// Vector type holding `self.vf()` lanes of scalar type `ty`.
    fn vec_ty_for(&self, ty: Type) -> Type {
        match self.vf() * ty.bits() {
            512 => Type::V512,
            256 => Type::V256,
            _ => Type::V128,
        }
    }

    /// Vector shape holding `self.vf()` lanes of scalar type `ty` (at least 128 bits).
    fn shape_for(&self, ty: Type) -> VecShape {
        let bits = (self.vf() * ty.bits()).max(128);
        VecShape::with_lane(ty, bits).expect("valid vector shape")
    }

    /// Bytes advanced per scalar iteration for memory access `i`.
    fn access_bytes_per_iter(&self, f: &Function, i: Inst) -> u32 {
        let ty = match *f.inst(i) {
            InstData::Load { ty, .. } => ty,
            InstData::Store { value, .. } => f.value_type(value),
            _ => unreachable!(),
        };
        if self.stride2_map.contains_key(&i) || self.stride2_store_map.contains_key(&i) {
            ty.bytes() * 2
        } else if let Some(&(g, _)) = self.strided.map.get(&i) {
            ty.bytes() * self.strided.groups[g].factor
        } else {
            ty.bytes() * self.group
        }
    }
}

/// Exact constant trip count of a single-entry loop with constant start and bound, if known.
fn constant_trip_count(f: &Function, entries: &[(Inst, u32)], iv: usize, step: i64, bound: Value, cc: IntCC) -> Option<u64> {
    let [(t, e)] = entries[..] else { return None };
    let start = f.list(edge(f, t, e as usize).args).get(iv).copied()?;
    let (ty, p0) = iconst_of(f, f.resolve(start))?;
    let (_, n) = iconst_of(f, f.resolve(bound))?;
    let diff = match cc {
        IntCC::Ult => n.saturating_sub(p0),
        IntCC::Slt => {
            let (sp, sn) = (sext(ty, p0), sext(ty, n));
            if sn > sp { (sn - sp) as u128 } else { 0 }
        }
        IntCC::Ne => mask(ty, n.wrapping_sub(p0)),
        _ => return None,
    };
    let step = step as u128;
    let trips = if cc == IntCC::Ne { diff / step } else { diff.div_ceil(step) };
    u64::try_from(trips).ok()
}

/// Upper-bounds unsigned remainder loop `bound & mask .. bound` to `!mask` trips.
fn masked_tail_max_trips(f: &Function, entries: &[(Inst, u32)], iv: usize, bound: Value) -> Option<u128> {
    let [(t, e)] = entries else { return None };
    let start = f.resolve(*f.list(edge(f, *t, *e as usize).args).get(iv)?);
    let bound = f.resolve(bound);
    let ty = f.value_type(bound);
    if !ty.is_int() || f.value_type(start) != ty {
        return None;
    }
    let InstData::Binary { op: BinaryOp::Band, args: [a, b] } = *f.value_inst_data(start)? else { return None };
    let k = if f.resolve(a) == bound { b } else if f.resolve(b) == bound { a } else { return None };
    let (kt, bits) = iconst_of(f, f.resolve(k))?;
    (kt == ty).then(|| mask(ty, !bits))
}

struct Analyzer<'a> {
    f: &'a Function,
    h: Block,
    in_loop: FxHashMap<Inst, ()>,
    params: &'a [ParamKind],
    kinds: FxHashMap<Value, Kind>,
    /// Maximum lane width in bits seen among vectorized values.
    max_w: Option<u32>,
    nvec: usize,
    target: Target,
    /// `i32` loads whose only in-loop uses are `uext.i64` (eligible for `PackedDwords`).
    uext_only_i32: FxHashMap<Value, ()>,
    /// Loads walking down (stride `-W/8`): vector-loaded below lane 0's
    /// address and lane-reversed.
    rev: Vec<Inst>,
    /// Stride-2 forward loads (`stride == 2 * lt.bytes()`), paired up in `analyze`.
    stride2_loads: Vec<Inst>,
    /// Forward loads of records of 3 or 4 elements, with the number of
    /// elements: grouped by [`StridedLoads::collect`].
    strided_loads: Vec<(Inst, u32)>,
    /// Scalars used as vector operands: each is a splat (or a constant) in a register.
    splats: SmallVec<[Value; 4]>,
    /// Loads that may become [`InvLoad`]s, by the index of their block in the
    /// chain (see [`first_turn_loads`]).
    first_turn: FxHashMap<Inst, u32>,
}

impl Analyzer<'_> {
    /// No classified load is shuffled out of interleaved elements.
    fn no_interleaved_loads(&self) -> bool {
        self.stride2_loads.is_empty() && self.strided_loads.is_empty()
    }

    fn record_width(&mut self, ty: Type) -> Option<()> {
        if !(ty.is_int() || ty.is_float()) || ty.bits() < 8 || ty.bits() > 64 {
            return None;
        }
        self.max_w = Some(self.max_w.map_or(ty.bits(), |w| w.max(ty.bits())));
        Some(())
    }

    fn shape(ty: Type) -> Option<VecShape> {
        VecShape::from_lane(ty)
    }

    /// Whether `src` is a direct, nonvolatile, unit-stride load of `lane`
    /// in the loop.
    fn unit_stride_load(&mut self, src: Value, lane: Type) -> Option<()> {
        let f = self.f;
        let ValueDef::Result(li, 0) = f.value_def(src) else { return None };
        if !self.in_loop.contains_key(&li) {
            return None;
        }
        let InstData::Load { ty, flags, addr, .. } = *f.inst(li) else { return None };
        if ty != lane || flags.contains(MemFlags::VOLATILE) {
            return None;
        }
        match self.cls(addr, 0)? {
            Kind::Uni { stride, .. } if stride == i64::from(lane.bytes()) => Some(()),
            _ => None,
        }
    }

    /// Classifies `v` (memoized). `None` = cannot vectorize.
    fn cls(&mut self, v: Value, depth: u32) -> Option<Kind> {
        let f = self.f;
        let v = f.resolve(v);
        if let Some(&k) = self.kinds.get(&v) {
            return Some(k);
        }
        if depth > 64 {
            return None;
        }
        let k = match f.values[v.index()].def {
            ValueDef::Param(b, i) if b == self.h => match self.params[i as usize] {
                ParamKind::Ind { step } => Kind::Uni { stride: step, hoist: false },
                ParamKind::Same => Kind::Uni { stride: 0, hoist: true },
                ParamKind::Red { .. } | ParamKind::ZeroRed { .. } | ParamKind::OrderedFpRed { .. } => return None,
            },
            ValueDef::Param(..) => Kind::Uni { stride: 0, hoist: true },
            ValueDef::Result(i, _) if !self.in_loop.contains_key(&i) => Kind::Uni { stride: 0, hoist: true },
            ValueDef::Result(i, r) => {
                if r != 0 {
                    return None;
                }
                self.cls_inst(i, v, depth)?
            }
            ValueDef::Alias(_) => unreachable!(),
        };
        if matches!(k, Kind::Vec | Kind::PackedDwords) {
            self.nvec += 1;
        }
        self.kinds.insert(v, k);
        Some(k)
    }

    /// The vector form of operand `v` can be produced (vector value, compare
    /// mask converted to `i8` 0/1, or a scalar to splat).
    fn vec_operand(&mut self, v: Value, depth: u32) -> Option<()> {
        match self.cls(v, depth + 1)? {
            Kind::Vec | Kind::Mask(_) => Some(()),
            Kind::PackedDwords => None,
            Kind::Uni { stride, .. } => {
                let ty = self.f.value_type(v);
                self.record_width(ty)?;
                if stride != 0 && !ty.is_int() {
                    return None;
                }
                let v = self.f.resolve(v);
                if !self.splats.contains(&v) {
                    self.splats.push(v);
                }
                Some(())
            }
        }
    }

    fn cls_inst(&mut self, i: Inst, v: Value, depth: u32) -> Option<Kind> {
        let f = self.f;
        let ty = f.value_type(v);
        let uni = |s: Option<i64>, h: bool| s.map(|stride| Kind::Uni { stride, hoist: h });
        match *f.inst(i) {
            InstData::Iconst { .. } | InstData::Fconst { .. } => Some(Kind::Uni { stride: 0, hoist: true }),
            InstData::Binary { op, args: [a, b] } => {
                let ka = self.cls(a, depth + 1)?;
                let kb = self.cls(b, depth + 1)?;
                if let (Kind::Uni { stride: sa, hoist: ha }, Kind::Uni { stride: sb, hoist: hb }) = (ka, kb) {
                    let both0 = sa == 0 && sb == 0;
                    let s = if both0 {
                        Some(0)
                    } else if !ty.is_int() {
                        None
                    } else {
                        let c = |x: Value| iconst_of(f, x).map(|(_, k)| sext(f.value_type(x), k) as i64);
                        match op {
                            BinaryOp::Iadd => sa.checked_add(sb),
                            BinaryOp::Isub => sa.checked_sub(sb),
                            BinaryOp::Imul => match (c(a), c(b)) {
                                (_, Some(k)) => sa.checked_mul(k),
                                (Some(k), _) => sb.checked_mul(k),
                                _ => None,
                            },
                            BinaryOp::Ishl if sb == 0 => match c(b) {
                                Some(k) if (0..32).contains(&(k % ty.bits() as i64)) => {
                                    sa.checked_mul(1i64 << (k % ty.bits() as i64))
                                }
                                _ => None,
                            },
                            _ => None,
                        }
                    };
                    if let Some(k) = uni(s, ha && hb) {
                        return Some(k);
                    }
                }
                // Boolean combinators on same-width `Kind::Mask` stay masks without 0/1 conversion.
                if ty == Type::I8 && matches!(op, BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor) {
                    if let (Kind::Mask(wa), Kind::Mask(wb)) = (ka, kb)
                        && wa == wb
                    {
                        self.record_width(Type::int(wa)?)?;
                        return Some(Kind::Mask(wa));
                    }
                    if op == BinaryOp::Bxor {
                        let m = match (ka, kb) {
                            (Kind::Mask(w), _) if iconst_of(f, b).is_some_and(|(_, k)| k == 1) => Some(w),
                            (_, Kind::Mask(w)) if iconst_of(f, a).is_some_and(|(_, k)| k == 1) => Some(w),
                            _ => None,
                        };
                        if let Some(w) = m {
                            self.record_width(Type::int(w)?)?;
                            return Some(Kind::Mask(w));
                        }
                    }
                }
                // Lane-wise vector op.
                let shape = Self::shape(ty)?;
                // Expand constant rotates in the regular loop emitter only.
                // Grouped plans cannot emit a VBinary rotate.
                if self.target.aarch64 && ty == Type::I32 && matches!(op, BinaryOp::Rotl | BinaryOp::Rotr) {
                    iconst_of(f, b)?;
                    self.record_width(ty)?;
                    self.vec_operand(a, depth)?;
                    return Some(Kind::Vec);
                }
                if !(self.target.widen_loads && op == BinaryOp::Imul && ty == Type::I64 && unsigned_dword(f, a) && unsigned_dword(f, b)) {
                    vbinary_ok(op, shape, self.target)?;
                }
                // x86-64: reject non-native shifts (per-lane variable shifts require AVX2 i32 or i64 ishl/ushr).
                if self.target.x86_64
                    && matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr)
                    && iconst_of(f, b).is_none()
                {
                    let uniform = matches!(kb, Kind::Uni { stride: 0, .. });
                    let ok = if self.target.avx2 {
                        matches!(
                            (ty, op),
                            (Type::I32, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr)
                                | (Type::I64, BinaryOp::Ishl | BinaryOp::Ushr)
                        ) || (uniform && ty == Type::I16)
                    } else {
                        uniform
                            && matches!(
                                (ty, op),
                                (Type::I16 | Type::I32, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr)
                                    | (Type::I64, BinaryOp::Ishl | BinaryOp::Ushr)
                            )
                    };
                    if !ok {
                        return None;
                    }
                }
                self.record_width(ty)?;
                self.vec_operand(a, depth)?;
                self.vec_operand(b, depth)?;
                Some(Kind::Vec)
            }
            InstData::Unary { op, ty: rt, arg } => {
                if self.target.aarch64 && op == UnaryOp::Trunc
                    && let Some((_, x, y)) = narrow_absdiff(f, arg, rt)
                {
                    self.record_width(rt)?;
                    self.vec_operand(x, depth)?;
                    self.vec_operand(y, depth)?;
                    // Account for the IR expansion. The backend can select an
                    // ABD when it fuses the four vector ops.
                    self.nvec += 3;
                    return Some(Kind::Vec);
                }
                let ka = self.cls(arg, depth + 1)?;
                if op == UnaryOp::Uext && rt == Type::I64 && self.target.widen_loads && self.max_w == Some(64)
                    && matches!(ka, Kind::PackedDwords | Kind::Mask(_))
                {
                    return Some(Kind::Vec);
                }
                if let Kind::Uni { stride, hoist } = ka {
                    let s = match op {
                        _ if stride == 0 => Some(0),
                        UnaryOp::Ineg | UnaryOp::Bnot => stride.checked_neg(),
                        UnaryOp::NonNull => Some(stride),
                        _ => None,
                    };
                    if let Some(k) = uni(s, hoist) {
                        return Some(k);
                    }
                }
                let from = f.value_type(arg);
                match op {
                    UnaryOp::NonNull => {}
                    // Expanded in emit_body, never a wide VUnary in SLP or grouped plans.
                    UnaryOp::Popcnt if self.target.aarch64 && from == rt && matches!(rt, Type::I16 | Type::I32 | Type::I64) => {}
                    // NEON CLZ is native at 8/16/32 bits only (keep out of SLP/grouped gate).
                    UnaryOp::Clz if self.target.aarch64 && from == rt && matches!(rt, Type::I8 | Type::I16 | Type::I32) => {}
                    UnaryOp::Bswap if self.target.aarch64 && from == rt && matches!(rt, Type::I16 | Type::I32) => {}
                    // Expanded in emit_body (RBIT.16B + byte reverse for i16/i32); i64 stays scalar.
                    UnaryOp::Bitrev if self.target.aarch64 && from == rt && matches!(rt, Type::I8 | Type::I16 | Type::I32) => {}
                    UnaryOp::Bitcast if from.bits() == rt.bits() && (from.is_int() || from.is_float()) && (rt.is_int() || rt.is_float()) && rt.bits() <= 64 => {}
                    UnaryOp::Uext | UnaryOp::Sext if from.is_int() && rt.is_int() && from.bits() < rt.bits() && rt.bits() <= 64 => {
                        self.record_width(from)?;
                    }
                    UnaryOp::Trunc if from.is_int() && rt.is_int() && rt.bits() < from.bits() && from.bits() <= 64 => {
                        self.record_width(from)?;
                    }
                    UnaryOp::SToF | UnaryOp::UToF if from.is_int() && rt.is_float() && from.bits() <= rt.bits() && rt.bits() <= 64 => {
                        self.record_width(from)?;
                    }
                    UnaryOp::FToSSat | UnaryOp::FToUSat if from.is_float() && rt.is_int() && rt.bits() <= from.bits() && from.bits() <= 64 => {
                        self.record_width(from)?;
                    }
                    _ => {
                        vunary_shape(op, from, rt)?;
                    }
                }
                self.record_width(rt)?;
                self.vec_operand(arg, depth)?;
                Some(Kind::Vec)
            }
            InstData::Icmp { args: [a, b], .. } | InstData::Fcmp { args: [a, b], .. } => {
                let ka = self.cls(a, depth + 1)?;
                let kb = self.cls(b, depth + 1)?;
                if let (Kind::Uni { stride: 0, hoist: ha }, Kind::Uni { stride: 0, hoist: hb }) = (ka, kb) {
                    return Some(Kind::Uni { stride: 0, hoist: ha && hb });
                }
                let ot = f.value_type(a);
                Self::shape(ot)?;
                self.record_width(ot)?;
                self.vec_operand(a, depth)?;
                self.vec_operand(b, depth)?;
                Some(Kind::Mask(ot.bits()))
            }
            InstData::Select { cond, args: [a, b] } => {
                if let Some((lhs, rhs)) = match_usub_sat(f, cond, a, b) {
                    let kl = self.cls(lhs, depth + 1)?;
                    let kr = self.cls(rhs, depth + 1)?;
                    if let (Kind::Uni { stride: 0, hoist: hl }, Kind::Uni { stride: 0, hoist: hr }) = (kl, kr) {
                        return Some(Kind::Uni { stride: 0, hoist: hl && hr });
                    }
                    let shape = Self::shape(ty)?;
                    vbinary_ok(BinaryOp::Umax, shape, self.target)?;
                    self.record_width(ty)?;
                    self.vec_operand(lhs, depth)?;
                    self.vec_operand(rhs, depth)?;
                    return Some(Kind::Vec);
                }
                let kc = self.cls(cond, depth + 1)?;
                let ka = self.cls(a, depth + 1)?;
                let kb = self.cls(b, depth + 1)?;
                match (kc, ka, kb) {
                    (Kind::Uni { stride: 0, hoist: h0 }, Kind::Uni { stride: 0, hoist: h1 }, Kind::Uni { stride: 0, hoist: h2 }) => {
                        Some(Kind::Uni { stride: 0, hoist: h0 && h1 && h2 })
                    }
                    (Kind::Mask(w), ..) => {
                        // Boolean `&&` / `||` / `!` selects on same-width masks stay `Kind::Mask(w)`.
                        if ty == Type::I8 {
                            let ca = iconst_of(f, a).map(|(_, k)| k);
                            let cb = iconst_of(f, b).map(|(_, k)| k);
                            let keep_mask = (ka == Kind::Mask(w) && matches!(cb, Some(0 | 1)))
                                || (kb == Kind::Mask(w) && matches!(ca, Some(0 | 1)))
                                || matches!((ca, cb), (Some(1), Some(0)) | (Some(0), Some(1)));
                            if keep_mask {
                                self.record_width(Type::int(w)?)?;
                                return Some(Kind::Mask(w));
                            }
                        }
                        Self::shape(ty)?;
                        self.record_width(ty)?;
                        self.vec_operand(a, depth)?;
                        self.vec_operand(b, depth)?;
                        Some(Kind::Vec)
                    }
                    (Kind::Vec, ..) if f.value_type(cond).is_int() && Self::shape(f.value_type(cond)).is_some() => {
                        Self::shape(ty)?;
                        self.record_width(ty)?;
                        self.record_width(f.value_type(cond))?;
                        self.vec_operand(a, depth)?;
                        self.vec_operand(b, depth)?;
                        Some(Kind::Vec)
                    }
                    _ => None,
                }
            }
            InstData::Load { ty: lt, flags, addr, offset } => {
                if flags.contains(MemFlags::VOLATILE) {
                    return None;
                }
                Self::shape(lt)?;
                let addr = self.cls(addr, depth + 1)?;
                if addr == (Kind::Uni { stride: 0, hoist: true }) && self.first_turn.contains_key(&i) {
                    return Some(addr);
                }
                if self.target.widen_loads
                    && self.max_w == Some(64)
                    && lt == Type::I32
                    && self.uext_only_i32.contains_key(&v)
                {
                    return (matches!(addr, Kind::Uni { stride: 4, .. }) && offset.checked_add(8).is_some())
                        .then_some(Kind::PackedDwords);
                }
                match addr {
                    Kind::Uni { stride, .. } if stride == lt.bytes() as i64 => {}
                    // NEON can reverse narrow lanes with a byte-table shuffle. Keep
                    // the existing target/width policy for the other backends.
                    Kind::Uni { stride, .. }
                        if stride == -(lt.bytes() as i64)
                            && (lt.bits() >= 32 || (self.target.aarch64 && matches!(lt, Type::I8 | Type::I16))) =>
                    {
                        self.rev.push(i);
                    }
                    Kind::Uni { stride, .. } if stride == 2 * lt.bytes() as i64 => self.stride2_loads.push(i),
                    Kind::Uni { stride, .. }
                        if matches!(lt.bits(), 32 | 64) && [3, 4].iter().any(|g| stride == g * lt.bytes() as i64) =>
                    {
                        self.strided_loads.push((i, stride as u32 / lt.bytes()));
                    }
                    _ => return None,
                }
                self.record_width(lt)?;
                Some(Kind::Vec)
            }
            _ => None,
        }
    }
}

fn unsigned_dword(f: &Function, v: Value) -> bool {
    iconst_of(f, v).is_some_and(|(_, value)| value <= u128::from(u32::MAX))
        || matches!(f.value_inst_data(f.resolve(v)), Some(InstData::Unary { op: UnaryOp::Uext, arg, .. }) if f.value_type(*arg) == Type::I32)
}

fn vector_intcc(f: &Function, cc: IntCC, args: [Value; 2]) -> IntCC {
    // Both dwords have a clear sign bit after widening to i64.
    if f.ptr_32 && f.value_type(args[0]) == Type::I64 && args.iter().all(|&v| unsigned_dword(f, v)) {
        match cc {
            IntCC::Ult => IntCC::Slt,
            IntCC::Ule => IntCC::Sle,
            IntCC::Ugt => IntCC::Sgt,
            IntCC::Uge => IntCC::Sge,
            _ => cc,
        }
    } else {
        cc
    }
}

fn vbinary_ok(op: BinaryOp, shape: VecShape, target: Target) -> Option<()> {
    use BinaryOp::*;
    let ok = if shape.is_float() {
        matches!(op, Fadd | Fsub | Fmul | Fdiv | Fmin | Fmax | Fcopysign)
    } else {
        match op {
            // No 64-bit lane multiply on NEON.
            Imul => shape != VecShape::I64x2,
            // x86-64 lowers 64-bit lane min/max scalarized through the stack;
            // AArch64 NEON lowers them in registers with cmgt/cmhi + bsl.
            Smin | Smax | Umin | Umax => !(target.x86_64 && shape.lane_bits() == 64),
            Iadd | Isub | Band | Bor | Bxor | Ishl | Ushr | Sshr => true,
            _ => false,
        }
    };
    ok.then_some(())
}

/// True if `forge-wasm` lowers `d` to SIMD128 (vectorizers emit only these on `ptr_32`).
pub fn wasm_simd_ok(d: &InstData) -> bool {
    use VecShape::*;
    match *d {
        InstData::VBinary { op, shape, .. } => {
            use BinaryOp::*;
            match op {
                Band | Bor | Bxor => true,
                Swizzle => shape == I8x16,
                Iadd | Isub => !shape.is_float(),
                Imul => matches!(shape, I16x8 | I32x4 | I64x2),
                Smin | Smax | Umin | Umax => matches!(shape, I8x16 | I16x8 | I32x4),
                Sqrdmulh => shape == I16x8,
                Fadd | Fsub | Fmul | Fdiv | Fmin | Fmax => shape.is_float(),
                _ => false,
            }
        }
        InstData::VUnary { op, shape, .. } => {
            use UnaryOp::*;
            match op {
                Bnot => true,
                Ineg => !shape.is_float(),
                Popcnt => shape == I8x16,
                Fabs | Fneg | Sqrt | Ceil | Floor | FTrunc | Nearest => shape.is_float(),
                SToF | UToF => shape == F32x4,
                FToSSat | FToUSat => shape == I32x4,
                _ => false,
            }
        }
        InstData::VIcmp { cc, shape, .. } => {
            !shape.is_float() && (shape != I64x2 || matches!(cc, IntCC::Eq | IntCC::Ne | IntCC::Slt | IntCC::Sgt | IntCC::Sle | IntCC::Sge))
        }
        InstData::VFcmp { cc, shape, .. } => {
            shape.is_float() && matches!(cc, FloatCC::Eq | FloatCC::Ne | FloatCC::Lt | FloatCC::Gt | FloatCC::Le | FloatCC::Ge)
        }
        InstData::VReduce { op, shape, .. } => match op {
            BinaryOp::Iadd => !shape.is_float(),
            BinaryOp::Fadd => shape.is_float(),
            _ => false,
        },
        _ => true,
    }
}

/// The vector op `emit_vec_inst` makes of the scalar body instruction `d`
/// (operands left invalid): for [`wasm_simd_ok`].
fn vector_form(f: &Function, d: &InstData, ty: Type) -> Option<InstData> {
    let z = Value::INVALID;
    let shape_of = |t: Type| VecShape::from_lane(t);
    Some(match *d {
        InstData::Binary { op, .. } => InstData::VBinary { op, shape: shape_of(ty)?, args: [z, z] },
        InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Bitcast | UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc, .. } => return None,
        InstData::Unary { op: op @ (UnaryOp::FToSSat | UnaryOp::FToUSat), arg, .. } => {
            let from_int = Type::int(f.value_type(arg).bits())?;
            InstData::VUnary { op, shape: shape_of(from_int)?, arg: z }
        }
        InstData::Unary { op, ty: rt, .. } => InstData::VUnary { op, shape: shape_of(rt)?, arg: z },
        InstData::Icmp { cc, args } => InstData::VIcmp { cc: vector_intcc(f, cc, args), shape: shape_of(f.value_type(args[0]))?, args: [z, z] },
        InstData::Fcmp { cc, args: [a, _] } => InstData::VFcmp { cc, shape: shape_of(f.value_type(a))?, args: [z, z] },
        InstData::Select { cond, args: [a, b] } if match_usub_sat(f, cond, a, b).is_some() => {
            InstData::VBinary { op: BinaryOp::Umax, shape: shape_of(ty)?, args: [z, z] }
        }
        _ => return None,
    })
}

/// On wasm32, every vector op the plan would emit lowers to SIMD128.
fn wasm_plan_ok(f: &Function, plan: &Plan) -> bool {
    if plan.widen.iter().any(|w| matches!(w, Some(Widen::Product { .. } | Widen::WordSquare { .. }))) {
        return false;
    }
    if let Some(gp) = &plan.grouped {
        let z = Value::INVALID;
        return gp.exprs.iter().all(|e| match *e {
            GroupExpr::Inv(_) | GroupExpr::Load { .. } | GroupExpr::Select { .. } => true,
            GroupExpr::Binary { op, shape, .. } => wasm_simd_ok(&InstData::VBinary { op, shape, args: [z, z] }),
            GroupExpr::Unary { op: UnaryOp::NonNull | UnaryOp::Bitcast, .. } => true,
            GroupExpr::Unary { op, shape, .. } => wasm_simd_ok(&InstData::VUnary { op, shape, arg: z }),
            GroupExpr::Icmp { cc, shape, .. } => wasm_simd_ok(&InstData::VIcmp { cc, shape, args: [z, z] }),
            GroupExpr::Fcmp { cc, shape, .. } => wasm_simd_ok(&InstData::VFcmp { cc, shape, args: [z, z] }),
        });
    }
    let body_ok = plan.kinds.iter().all(|(&v, k)| {
        if !matches!(k, Kind::Vec | Kind::Mask(_)) {
            return true;
        }
        let ValueDef::Result(i, _) = f.value_def(v) else { return true };
        if let InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. } = *f.inst(i)
            && matches!(plan.kinds.get(&f.resolve(arg)), Some(Kind::Mask(_) | Kind::PackedDwords))
        {
            return true;
        }
        if let InstData::Select { cond, args: [a, b] } = *f.inst(i)
            && match_usub_sat(f, cond, a, b).is_none()
            && plan.kinds.get(&f.resolve(cond)) == Some(&Kind::Vec)
        {
            let Some(shape) = VecShape::from_lane(f.value_type(cond)) else { return false };
            if !wasm_simd_ok(&InstData::VIcmp { cc: IntCC::Ne, shape, args: [Value::INVALID; 2] }) {
                return false;
            }
        }
        vector_form(f, f.inst(i), f.value_type(v)).is_none_or(|d| wasm_simd_ok(&d))
    });
    body_ok
        && plan.params.iter().all(|pk| match *pk {
            ParamKind::Red { op, upd, .. } => {
                let Some(shape) = VecShape::from_lane(f.value_type(upd)) else { return false };
                let comb = if op == BinaryOp::Isub { BinaryOp::Iadd } else { op };
                let z = Value::INVALID;
                wasm_simd_ok(&InstData::VBinary { op, shape, args: [z, z] })
                    && wasm_simd_ok(&InstData::VBinary { op: comb, shape, args: [z, z] })
                    && wasm_simd_ok(&InstData::VReduce { op: comb, shape, arg: z })
            }
            ParamKind::ZeroRed { .. } => false,
            ParamKind::OrderedFpRed { .. } => true,
            _ => true,
        })
}

/// Whether every 256-bit vector op in a candidate plan lowers natively on AVX2
/// without splitting into scalarized lane-by-lane loops.
fn avx2_v256_ok(
    f: &Function,
    kinds: &FxHashMap<Value, Kind>,
    params: &[ParamKind],
    widen: &[Option<Widen>],
    max_w: u32,
    qword_minmax: bool,
) -> bool {
    // Keep PackedDwords (u32 -> u64) and Masked byte-sum reductions at v128
    // (Masked assumes 16 lanes so the lane-index sum 0..15 = 120 fits in u8).
    if kinds.values().any(|&k| k == Kind::PackedDwords) {
        return false;
    }
    if widen.iter().any(|w| matches!(w, Some(Widen::Masked { .. } | Widen::Product { .. } | Widen::WordSquare { .. }))) {
        return false;
    }
    let body_ok = kinds.iter().all(|(&v, k)| {
        if !matches!(k, Kind::Vec | Kind::Mask(_)) {
            return true;
        }
        let ValueDef::Result(i, _) = f.value_def(v) else { return true };
        let ty = f.value_type(v);
        match *f.inst(i) {
            InstData::Binary { op, args: [_, b] } => {
                // Only ops executing at 256-bit (`ty.bits() == max_w`) need 256-bit AVX2 support;
                // narrower lanes execute in v128 where baseline x86-64/AVX2 handles them.
                if ty.bits() < max_w {
                    return true;
                }
                if ty.is_float() {
                    matches!(op, BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul | BinaryOp::Fdiv | BinaryOp::Fmin | BinaryOp::Fmax | BinaryOp::Fcopysign)
                } else {
                    match op {
                        BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor => true,
                        BinaryOp::Imul => ty.bits() <= 32,
                        BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => ty.bits() <= 32,
                        BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr => {
                            if iconst_of(f, b).is_some() {
                                match ty {
                                    Type::I8 => matches!(op, BinaryOp::Ishl | BinaryOp::Ushr),
                                    Type::I16 | Type::I32 => true,
                                    Type::I64 => op != BinaryOp::Sshr,
                                    _ => false,
                                }
                            } else {
                                matches!(
                                    (ty, op),
                                    (Type::I32, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr)
                                        | (Type::I64, BinaryOp::Ishl | BinaryOp::Ushr)
                                )
                            }
                        }
                        _ => false,
                    }
                }
            }
            InstData::Unary { op, ty: rt, arg } => {
                let from = f.value_type(arg);
                match op {
                    UnaryOp::NonNull | UnaryOp::Bitcast | UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc => true,
                    UnaryOp::Bnot | UnaryOp::Ineg => true,
                    UnaryOp::Fneg | UnaryOp::Fabs | UnaryOp::Sqrt | UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::FTrunc | UnaryOp::Nearest => true,
                    UnaryOp::SToF | UnaryOp::UToF => rt == Type::F32,
                    UnaryOp::FToSSat | UnaryOp::FToUSat | UnaryOp::Round | UnaryOp::Popcnt => from.bits() < max_w && rt.bits() < max_w,
                    _ => false,
                }
            }
            InstData::Select { cond, args: [a, b] } if match_usub_sat(f, cond, a, b).is_some() => {
                ty.bits() < max_w || ty.bits() <= 32
            }
            InstData::Icmp { .. } | InstData::Fcmp { .. } | InstData::Select { .. } | InstData::Load { .. } => true,
            _ => true,
        }
    });
    if !body_ok {
        return false;
    }
    params.iter().all(|pk| match *pk {
        ParamKind::Red { op, upd, .. } => {
            let t = f.value_type(upd);
            match op {
                BinaryOp::Iadd | BinaryOp::Isub => true,
                BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => t.bits() <= 32 || qword_minmax,
                BinaryOp::Fmin | BinaryOp::Fmax => matches!(t, Type::F32 | Type::F64),
                _ => false,
            }
        }
        ParamKind::ZeroRed { val, .. } => f.value_type(val).bits() <= 32,
        ParamKind::OrderedFpRed { .. } => true,
        _ => true,
    })
}

/// Whether a grouped plan's ops all lower natively on AVX2 `v256`.
fn avx2_v256_grouped_ok(exprs: &[GroupExpr], w: u32) -> bool {
    exprs.iter().all(|e| match *e {
        GroupExpr::Inv(_) | GroupExpr::Load { .. } | GroupExpr::Select { .. } | GroupExpr::Icmp { .. } | GroupExpr::Fcmp { .. } => true,
        GroupExpr::Binary { op, shape, .. } => {
            if shape.is_float() {
                matches!(op, BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul | BinaryOp::Fdiv | BinaryOp::Fmin | BinaryOp::Fmax | BinaryOp::Fcopysign)
            } else {
                match op {
                    BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor => true,
                    BinaryOp::Imul | BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => w <= 32,
                    _ => false,
                }
            }
        }
        GroupExpr::Unary { op, .. } => match op {
            UnaryOp::NonNull | UnaryOp::Bitcast | UnaryOp::Bnot | UnaryOp::Ineg => true,
            UnaryOp::Fneg | UnaryOp::Fabs | UnaryOp::Sqrt | UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::FTrunc | UnaryOp::Nearest => true,
            UnaryOp::SToF | UnaryOp::UToF => w == 32,
            _ => false,
        },
    })
}

/// Result shape of a lane-wise unary op from `from` to `to` lanes.
pub(crate) fn vunary_shape(op: UnaryOp, from: Type, to: Type) -> Option<VecShape> {
    use UnaryOp::*;
    let shape = VecShape::from_lane(to)?;
    let ok = match op {
        Ineg | Bnot => from == to && to.is_int(),
        Popcnt => from == to && to == Type::I8,
        Fneg | Fabs | Sqrt | Floor | Ceil | FTrunc | Nearest | Round => from == to && to.is_float(),
        SToF | UToF => from.is_int() && to.is_float() && from.bits() == to.bits(),
        FToSSat | FToUSat => from.is_float() && to.is_int() && from.bits() == to.bits(),
        _ => false,
    };
    ok.then_some(shape)
}

/// Where an address comes from, for the elision of an overlap check.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) enum Root {
    /// Not reached yet (optimistic).
    Top,
    /// Nothing it is computed from is a `noalias` param.
    Plain,
    /// This `noalias` param on every path, plus plain offsets.
    Param(u32),
    Mixed,
}

impl Root {
    pub(crate) fn proven(self) -> bool {
        matches!(self, Root::Plain | Root::Param(_))
    }

    fn join(self, o: Root) -> Root {
        match (self, o) {
            (Root::Top, r) | (r, Root::Top) => r,
            (a, b) if a == b => a,
            _ => Root::Mixed,
        }
    }
}

/// Fixpoint `noalias` [`Root`] per value (unlike bounded `AliasInfo`, safe across loop-param chains); `None` on budget overflow.
pub(crate) fn noalias_roots(f: &Function, cfg: &Cfg) -> Option<Vec<Root>> {
    const MAX_ROUNDS: usize = 64;
    let entry = f.entry_block()?;
    let rpo = forge_ir::analysis::reverse_postorder(f, cfg);
    let mut root = vec![Root::Top; f.values.len()];
    for (k, &p) in f.block_params(entry).iter().enumerate() {
        root[p.index()] = if f.noalias_args.contains(&(k as u32)) { Root::Param(k as u32) } else { Root::Plain };
    }
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        for &b in &rpo {
            for &i in f.block_insts(b) {
                if f.num_results(i) == 0 {
                    continue;
                }
                let get = |v: Value| root[f.resolve(v).index()];
                let r = match *f.inst(i) {
                    // What memory holds is covered by the capture of params.
                    InstData::Load { .. } | InstData::AtomicLoad { .. } | InstData::Icmp { .. } | InstData::Fcmp { .. } => Root::Plain,
                    InstData::Unary { op: UnaryOp::NonNull, arg, .. } => get(arg),
                    InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => match (get(x), get(y)) {
                        (Root::Top, _) | (_, Root::Top) => Root::Top,
                        (Root::Plain, r) | (r, Root::Plain) => r,
                        _ => Root::Mixed,
                    },
                    InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => match (get(x), get(y)) {
                        (Root::Top, _) | (_, Root::Top) => Root::Top,
                        (r, Root::Plain) => r,
                        // Two addresses in one param's object are a plain
                        // distance apart.
                        (Root::Param(a), Root::Param(b)) if a == b => Root::Plain,
                        // Any other pointer difference: added to one
                        // pointer it may give one into the other object.
                        _ => Root::Mixed,
                    },
                    InstData::Select { args: [x, y], .. } => get(x).join(get(y)),
                    _ => {
                        let mut r = Root::Plain;
                        f.for_each_arg(i, |v| {
                            r = match (r, get(v)) {
                                (Root::Mixed, _) | (_, Root::Mixed | Root::Param(_)) => Root::Mixed,
                                (Root::Top, _) | (_, Root::Top) => Root::Top,
                                _ => Root::Plain,
                            }
                        });
                        r
                    }
                };
                for v in f.inst_results(i) {
                    changed |= root[v.index()] != r;
                    root[v.index()] = r;
                }
            }
            let Some(t) = f.terminator(b) else { continue };
            for e in 0..num_edges(f, t) {
                let bc = edge(f, t, e);
                let args = f.list(bc.args);
                for (k, &p) in f.block_params(bc.block).iter().enumerate() {
                    let a = args.get(k).map_or(Root::Mixed, |&a| root[f.resolve(a).index()]);
                    let r = root[p.index()].join(a);
                    changed |= root[p.index()] != r;
                    root[p.index()] = r;
                }
            }
        }
        if !changed {
            return Some(root);
        }
    }
    None
}

/// Evaluates `v` at loop entry if it reduces to a compile-time integer constant
/// when header parameters are substituted with `entry_args`.
fn const_at_entry(f: &Function, v: Value, h: Block, entry_args: &[Value], depth: u32) -> Option<u128> {
    if depth > 16 {
        return None;
    }
    let v = f.resolve(v);
    let ty = f.value_type(v);
    if !ty.is_int() || ty.bits() > 64 {
        return None;
    }
    if let Some((_, k)) = iconst_of(f, v) {
        return Some(mask(ty, k));
    }
    match f.value_def(v) {
        ValueDef::Param(b, k) if b == h => const_at_entry(f, *entry_args.get(k as usize)?, h, entry_args, depth + 1),
        ValueDef::Result(i, 0) => match *f.inst(i) {
            InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } => {
                let a = const_at_entry(f, a, h, entry_args, depth + 1)?;
                let b = const_at_entry(f, b, h, entry_args, depth + 1)?;
                Some(mask(ty, a.wrapping_add(b)))
            }
            InstData::Binary { op: BinaryOp::Isub, args: [a, b] } => {
                let a = const_at_entry(f, a, h, entry_args, depth + 1)?;
                let b = const_at_entry(f, b, h, entry_args, depth + 1)?;
                Some(mask(ty, a.wrapping_sub(b)))
            }
            InstData::Binary { op: BinaryOp::Imul, args: [a, b] } => {
                let a = const_at_entry(f, a, h, entry_args, depth + 1)?;
                let b = const_at_entry(f, b, h, entry_args, depth + 1)?;
                Some(mask(ty, a.wrapping_mul(b)))
            }
            InstData::Binary { op: BinaryOp::Ishl, args: [a, b] } => {
                let a = const_at_entry(f, a, h, entry_args, depth + 1)?;
                let b = const_at_entry(f, b, h, entry_args, depth + 1)?;
                Some(mask(ty, a.wrapping_shl((b as u32) & (ty.bits() - 1))))
            }
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => const_at_entry(f, arg, h, entry_args, depth + 1),
            _ => None,
        },
        _ => None,
    }
}

/// Prunes `SideGuard::Range` entries implied by an earlier or same-stage guard.
fn prune_dominated_guards(f: &Function, guards: &mut Vec<(SideGuard, u32)>, h: Block, entry_args: Option<&[Value]>) {
    let mut keep = vec![true; guards.len()];
    let mut tail_checks: SmallVec<[(SideGuard, u32); 4]> = SmallVec::new();
    for i in 0..guards.len() {
        let (SideGuard::Range { x: xi, stride: si, l: li, cc: cci }, stage) = guards[i] else {
            continue;
        };
        let ti = f.value_type(xi);
        let lg = si.trailing_zeros();
        for j in 0..guards.len() {
            if i == j || !keep[j] || guards[j].1 > stage {
                continue;
            }
            let SideGuard::Range { x: xj, stride: sj, l: lj, cc: ccj } = guards[j].0 else {
                continue;
            };
            if si != sj || li != lj || cci != ccj || f.value_type(xj) != ti {
                continue;
            }
            if xi == xj {
                keep[i] = false;
                break;
            }
            if matches!(cci, IntCC::Ult | IntCC::Ule)
                && let Some(eargs) = entry_args
                && let (Some(ci), Some(cj)) = (const_at_entry(f, xi, h, eargs, 0), const_at_entry(f, xj, h, eargs, 0))
                && ci <= cj
            {
                // Same power-of-two stride bucket preserves `xi <=u xj` across wrap; else check at tail re-entry.
                if (ci >> lg) != (cj >> lg) {
                    tail_checks.push((SideGuard::TailUle { lo: xi, hi: xj }, stage));
                }
                keep[i] = false;
                break;
            }
        }
    }
    let mut idx = 0;
    guards.retain(|_| {
        let k = keep[idx];
        idx += 1;
        k
    });
    guards.extend(tail_checks);
}

/// A [`SideGuard::Range`] if the guard can bound `x` over the vector iterations.
fn range(f: &Function, x: Value, stride: i64, l: Option<Value>, cc: IntCC) -> Option<SideGuard> {
    let bits = f.value_type(x).bits();
    let ok = stride > 0 && (stride as u64).is_power_of_two() && (stride as u64) < 1u64 << (bits - 1).min(62);
    (ok && cc != IntCC::Eq).then(|| SideGuard::Range { x: f.resolve(x), stride, l: l.map(|l| f.resolve(l)), cc })
}

/// The guard keeping the side exit `t` (whose hot edge goes to `next`) off the vector iterations, if one can be computed before the loop.
fn side_guard(f: &Function, an: &mut Analyzer, t: Inst, next: Block) -> Option<SideGuard> {
    let invariant = |k: Kind| matches!(k, Kind::Uni { stride: 0, .. });
    match *f.inst(t) {
        InstData::Switch { arg, table } => {
            if !invariant(an.cls(arg, 0)?) {
                return None;
            }
            let sw = &f.switches[table.index()];
            let all: SmallVec<[u64; 4]> = sw.cases.iter().map(|&(k, _)| k).collect();
            if sw.default.block == next {
                return Some(SideGuard::Cases { v: f.resolve(arg), cases: all, default: true });
            }
            let at = sw.cases.iter().position(|(_, bc)| bc.block == next)?;
            // Of equal case values the first wins.
            if all[..at].contains(&all[at]) {
                return None;
            }
            Some(SideGuard::Cases { v: f.resolve(arg), cases: SmallVec::from_slice(&[all[at]]), default: false })
        }
        InstData::Brif { cond, then_dest, .. } => {
            let want = then_dest.block == next;
            let cond = f.resolve(cond);
            if let Some(&InstData::Icmp { cc, args: [a, b] }) = f.value_inst_data(cond) {
                let cc = if want { cc } else { cc.inverse() };
                let (ka, kb) = (an.cls(a, 0)?, an.cls(b, 0)?);
                return match (ka, kb) {
                    _ if invariant(ka) && invariant(kb) => Some(SideGuard::Truth { v: cond, want }),
                    (Kind::Uni { stride, .. }, _) if invariant(kb) => range(f, a, stride, Some(b), cc),
                    (_, Kind::Uni { stride, .. }) if invariant(ka) => range(f, b, stride, Some(a), cc.swap()),
                    _ => None,
                };
            }
            // A branch on the value itself: on a strided one (a pointer iterator's `Option`), `x != 0`.
            match an.cls(cond, 0)? {
                k if invariant(k) => Some(SideGuard::Truth { v: cond, want }),
                Kind::Uni { stride, .. } => range(f, cond, stride, None, if want { IntCC::Ne } else { IntCC::Eq }),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Symbolic atom for [`const_addr_diff`].
#[derive(Copy, Clone, PartialEq, Eq)]
enum AddrAtom {
    Slot(StackSlot),
    Sym(Symbol),
    Tls(DataId),
    Val(Value),
}

/// Signed constant byte diff `(addr_a + off_a) - (addr_s + off_s)` mod ptr width.
/// With `header_entry`, evaluates at iter 0 (invariant across iters only when both strides match).
pub(crate) fn const_addr_diff(
    f: &Function,
    addr_s: Value,
    off_s: i32,
    addr_a: Value,
    off_a: i32,
    header_entry: Option<(Block, &[Value])>,
) -> Option<i64> {
    let pt = f.ptr_ty();
    let ptr_32 = f.ptr_32;
    let norm = |x: i64| if ptr_32 { i64::from(x as i32) } else { x };

    let mut terms: SmallVec<[(AddrAtom, i64); 8]> = SmallVec::new();
    let mut diff = norm(i64::from(off_a).wrapping_sub(i64::from(off_s)));

    let add_atom = |terms: &mut SmallVec<[(AddrAtom, i64); 8]>, atom: AddrAtom, coeff: i64| {
        let coeff = norm(coeff);
        if coeff == 0 {
            return;
        }
        if let Some(pos) = terms.iter().position(|&(a, _)| a == atom) {
            let next = norm(terms[pos].1.wrapping_add(coeff));
            if next == 0 {
                terms.swap_remove(pos);
            } else {
                terms[pos].1 = next;
            }
        } else {
            terms.push((atom, coeff));
        }
    };

    // Peel `nonnull`, constant `iadd`/`isub`, and stack/symbol/tls roots so
    // shared subexpressions cancel before deeper linear expansion.
    let add_peeled = |terms: &mut SmallVec<[(AddrAtom, i64); 8]>, diff: &mut i64, v: Value, coeff: i64| {
        let coeff = norm(coeff);
        if coeff == 0 {
            return;
        }
        let mut cur = f.resolve(v);
        let mut off = 0i64;
        for _ in 0..32 {
            if f.value_type(cur) != pt {
                break;
            }
            match f.value_inst_data(cur) {
                Some(&InstData::Iconst { .. }) => {
                    if let Some(k) = iconst_sext(f, cur) {
                        off = off.wrapping_add(k);
                        *diff = norm(diff.wrapping_add(off.wrapping_mul(coeff)));
                        return;
                    }
                    break;
                }
                Some(&InstData::StackAddr { slot, offset }) => {
                    off = off.wrapping_add(i64::from(offset));
                    *diff = norm(diff.wrapping_add(off.wrapping_mul(coeff)));
                    add_atom(terms, AddrAtom::Slot(slot), coeff);
                    return;
                }
                Some(&InstData::SymbolAddr { sym, offset }) => {
                    off = off.wrapping_add(i64::from(offset));
                    *diff = norm(diff.wrapping_add(off.wrapping_mul(coeff)));
                    add_atom(terms, AddrAtom::Sym(sym), coeff);
                    return;
                }
                Some(&InstData::TlsAddr { data }) => {
                    *diff = norm(diff.wrapping_add(off.wrapping_mul(coeff)));
                    add_atom(terms, AddrAtom::Tls(data), coeff);
                    return;
                }
                Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => cur = f.resolve(arg),
                Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                    let (x, y) = (f.resolve(x), f.resolve(y));
                    if let Some(k) = iconst_sext(f, y) {
                        off = off.wrapping_add(k);
                        cur = x;
                    } else if let Some(k) = iconst_sext(f, x) {
                        off = off.wrapping_add(k);
                        cur = y;
                    } else {
                        break;
                    }
                }
                Some(&InstData::Binary { op: BinaryOp::Isub, args: [x, y] }) => {
                    let (x, y) = (f.resolve(x), f.resolve(y));
                    if let Some(k) = iconst_sext(f, y) {
                        off = off.wrapping_sub(k);
                        cur = x;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        *diff = norm(diff.wrapping_add(off.wrapping_mul(coeff)));
        add_atom(terms, AddrAtom::Val(cur), coeff);
    };

    add_peeled(&mut terms, &mut diff, addr_a, 1);
    add_peeled(&mut terms, &mut diff, addr_s, -1);

    // Expand linear arithmetic level-by-level so identical subtrees cancel
    // immediately without being expanded.
    const MAX_ROUNDS: usize = 8;
    const MAX_TERMS: usize = 16;
    let mut expanded_header = false;
    for _ in 0..MAX_ROUNDS {
        if terms.is_empty() {
            return Some(diff);
        }
        if terms.len() > MAX_TERMS {
            return None;
        }
        let mut next: SmallVec<[(AddrAtom, i64); 8]> = SmallVec::new();
        let mut progress = false;
        for &(atom, coeff) in &terms {
            let AddrAtom::Val(v) = atom else {
                add_atom(&mut next, atom, coeff);
                continue;
            };
            if f.value_type(v) == pt {
                match f.value_inst_data(v) {
                    Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                        add_peeled(&mut next, &mut diff, x, coeff);
                        add_peeled(&mut next, &mut diff, y, coeff);
                        progress = true;
                        continue;
                    }
                    Some(&InstData::Binary { op: BinaryOp::Isub, args: [x, y] }) => {
                        add_peeled(&mut next, &mut diff, x, coeff);
                        add_peeled(&mut next, &mut diff, y, coeff.wrapping_neg());
                        progress = true;
                        continue;
                    }
                    Some(&InstData::Binary { op: BinaryOp::Imul, args: [x, y] }) => {
                        let (x, y) = (f.resolve(x), f.resolve(y));
                        if let Some(k) = iconst_sext(f, y) {
                            add_peeled(&mut next, &mut diff, x, coeff.wrapping_mul(k));
                            progress = true;
                            continue;
                        }
                        if let Some(k) = iconst_sext(f, x) {
                            add_peeled(&mut next, &mut diff, y, coeff.wrapping_mul(k));
                            progress = true;
                            continue;
                        }
                    }
                    Some(&InstData::Binary { op: BinaryOp::Ishl, args: [x, y] }) => {
                        let (x, y) = (f.resolve(x), f.resolve(y));
                        if let Some((_, k)) = iconst_of(f, y) {
                            let amt = (k as u32) & (pt.bits() - 1);
                            add_peeled(&mut next, &mut diff, x, coeff.wrapping_mul(1i64.wrapping_shl(amt)));
                            progress = true;
                            continue;
                        }
                    }
                    Some(&InstData::Unary { op: UnaryOp::Ineg, arg, .. }) => {
                        add_peeled(&mut next, &mut diff, arg, coeff.wrapping_neg());
                        progress = true;
                        continue;
                    }
                    _ => {}
                }
            }
            add_atom(&mut next, atom, coeff);
        }
        if !progress {
            if !expanded_header
                && let Some((h, entry_args)) = header_entry
            {
                // Fall back to iteration-0 values of header params (handles
                // separate pointer inductions derived from the same base).
                expanded_header = true;
                let mut subst: SmallVec<[(AddrAtom, i64); 8]> = SmallVec::new();
                for &(atom, coeff) in &next {
                    if let AddrAtom::Val(v) = atom
                        && let ValueDef::Param(pb, idx) = f.value_def(v)
                        && pb == h
                        && let Some(&init) = entry_args.get(idx as usize)
                    {
                        add_peeled(&mut subst, &mut diff, init, coeff);
                        progress = true;
                    } else {
                        add_atom(&mut subst, atom, coeff);
                    }
                }
                next = subst;
            }
            if !progress {
                break;
            }
        }
        terms = next;
    }

    terms.is_empty().then_some(diff)
}

/// Matches AArch64 statically disjoint 3-stream `i8` `notrap` split/merge loops.
#[allow(clippy::too_many_arguments)]
fn match_triple(
    f: &Function,
    cfg: &Cfg,
    h: Block,
    params: &[ParamKind],
    iv: usize,
    body: &[Inst],
    uses: &FxHashMap<Value, u32>,
    an: &mut Analyzer,
) -> Option<TriplePlan> {
    if f.ptr_32 || !matches!(params.get(iv), Some(&ParamKind::Ind { step: 1 })) {
        return None;
    }
    // Only the canonical induction may change; no carried reductions.
    if params.iter().enumerate().any(|(k, p)| k != iv && !matches!(p, ParamKind::Same)) {
        return None;
    }

    #[derive(Clone)]
    struct Access {
        inst: Inst,
        load: bool,
        addr: Value,
        offset: i32,
        flags: MemFlags,
        value: Value,
    }
    let mut accesses: SmallVec<[Access; 8]> = SmallVec::new();
    for &i in body {
        match *f.inst(i) {
            InstData::Load { ty, flags, addr, offset } => {
                if ty != Type::I8 || !flags.contains(MemFlags::NOTRAP) || flags.contains(MemFlags::VOLATILE) {
                    return None;
                }
                accesses.push(Access {
                    inst: i,
                    load: true,
                    addr: f.resolve(addr),
                    offset,
                    flags,
                    value: f.first_result(i),
                });
            }
            InstData::Store { flags, value, addr, offset } => {
                if f.value_type(value) != Type::I8 || !flags.contains(MemFlags::NOTRAP) || flags.contains(MemFlags::VOLATILE) {
                    return None;
                }
                accesses.push(Access {
                    inst: i,
                    load: false,
                    addr: f.resolve(addr),
                    offset,
                    flags,
                    value: f.resolve(value),
                });
            }
            ref d if d.reads_memory() || d.writes_memory() => return None,
            ref d if !d.is_pure() => return None,
            _ => {}
        }
    }
    if accesses.len() != 6 {
        return None;
    }
    let flags = accesses[0].flags;
    if accesses.iter().any(|a| a.flags != flags) {
        return None;
    }
    let load_i: SmallVec<[usize; 3]> = (0..accesses.len()).filter(|&i| accesses[i].load).collect();
    let store_i: SmallVec<[usize; 3]> = (0..accesses.len()).filter(|&i| !accesses[i].load).collect();
    if load_i.len() != 3 || store_i.len() != 3 {
        return None;
    }
    // Every loaded byte has exactly one use: its matching store.
    for &li in &load_i {
        let r = f.resolve(f.first_result(accesses[li].inst));
        if uses.get(&r).copied().unwrap_or(0) != 1 {
            return None;
        }
    }
    let stride = |an: &mut Analyzer, a: &Access| -> Option<i64> {
        match an.cls(a.addr, 0)? {
            Kind::Uni { stride, .. } => Some(stride),
            _ => None,
        }
    };
    let load_stride = stride(an, &accesses[load_i[0]])?;
    let store_stride = stride(an, &accesses[store_i[0]])?;
    for &i in &load_i {
        if stride(an, &accesses[i])? != load_stride {
            return None;
        }
    }
    for &i in &store_i {
        if stride(an, &accesses[i])? != store_stride {
            return None;
        }
    }
    let split = match (load_stride, store_stride) {
        (3, 1) => true,
        (1, 3) => false,
        _ => return None,
    };
    let tri_i: &[usize] = if split { &load_i } else { &store_i };
    let plan_i: &[usize] = if split { &store_i } else { &load_i };
    // No memory in the header (it also executes on the exit test).
    if f.block_insts(h).iter().any(|&i| f.inst(i).reads_memory() || f.inst(i).writes_memory()) {
        return None;
    }
    let mut physical = [tri_i[0], tri_i[1], tri_i[2]];
    physical.sort_by_key(|&i| accesses[i].offset);
    let base = &accesses[physical[0]];
    base.offset.checked_add(32)?;
    let mut planar = [TripleSide { addr: Value::INVALID, offset: 0 }; 3];
    for (p, &i) in physical.iter().enumerate() {
        let t = &accesses[i];
        if t.addr != base.addr || t.offset != base.offset + p as i32 {
            return None;
        }
        let &j = plan_i.iter().find(|&&j| accesses[j].value == t.value)?;
        let a = &accesses[j];
        planar[p] = TripleSide { addr: a.addr, offset: a.offset };
    }

    // Static disjointness of every store from every other access it could
    // reorder against. No runtime versioning: uncertain alias stays scalar.
    let tloc = loc(f, base.addr, i64::from(base.offset), u64::MAX);
    let ploc = |p: TripleSide| loc(f, p.addr, i64::from(p.offset), u64::MAX);
    let mut alias: Option<(AliasInfo, Option<Vec<Root>>)> = None;
    let disjoint = |sl: &crate::alias::Loc, al: &crate::alias::Loc, alias: &mut Option<(AliasInfo, Option<Vec<Root>>)>| -> bool {
        let (info, roots) = alias.get_or_insert_with(|| (AliasInfo::compute(f), noalias_roots(f, cfg)));
        let trusted = [sl.base, al.base].iter().all(|b| match *b {
            Base::Val(v) => roots.as_ref().is_some_and(|r| r[v.index()].proven()),
            _ => true,
        });
        trusted && !info.may_alias(sl, al)
    };
    let plocs: [crate::alias::Loc; 3] = std::array::from_fn(|p| ploc(planar[p]));
    if split {
        for (p, &pl) in plocs.iter().enumerate() {
            if !disjoint(&pl, &tloc, &mut alias) {
                return None;
            }
            for &ql in &plocs[..p] {
                if !disjoint(&pl, &ql, &mut alias) {
                    return None;
                }
            }
        }
    } else {
        for &pl in &plocs {
            if !disjoint(&pl, &tloc, &mut alias) {
                return None;
            }
        }
    }
    Some(TriplePlan {
        split,
        triple_addr: base.addr,
        triple_offset: base.offset,
        planar,
        flags,
    })
}

fn analyze(f: &Function, cfg: &Cfg, chain: &[Block], target: Target) -> Option<Plan> {
    let Target { x86_64, avx2, widen_loads, wide_uf, quick_uf2, stream_stores, max_uf, psadbw_widen, .. } = target;
    let (&h, &b) = (chain.first()?, chain.last()?);
    if chain.len() > MAX_CHAIN {
        return None;
    }
    // One block: bottom-tested, its `brif` is the latch and the exit.
    let bottom = chain.len() == 1;
    for (k, &x) in chain.iter().enumerate().skip(1) {
        if x == h || !f.blocks[x.index()].params.is_empty() || cfg.preds(x) != [chain[k - 1]] {
            return None;
        }
    }
    let nb: usize = chain.iter().map(|&x| f.block_insts(x).len()).sum();
    if nb > MAX_BODY {
        return None;
    }
    // Exit: H's brif, one edge to the next block (to H itself when bottom-tested).
    let ht = f.terminator(h)?;
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { return None };
    let next = if bottom { h } else { chain[1] };
    let stay_then = match (then_dest.block == next, else_dest.block == next) {
        (true, false) => true,
        (false, true) => false,
        _ => return None,
    };
    let (stay, leave) = if stay_then { (then_dest, else_dest) } else { (else_dest, then_dest) };
    let exit = leave.block;
    if chain.contains(&exit) {
        return None;
    }
    // Latch: the last block jumps to H.
    let latch = if bottom {
        stay
    } else {
        let InstData::Jump { dest } = *f.inst(f.terminator(b)?) else { return None };
        if dest.block != h || !stay.args.is_empty() {
            return None;
        }
        dest
    };
    // Side exits: one edge to the next block, the others leave the chain.
    let mut sides: SmallVec<[(Inst, Block); 8]> = SmallVec::new();
    let mut side_at: SmallVec<[u32; 8]> = SmallVec::new();
    for k in 1..chain.len() - 1 {
        let t = f.terminator(chain[k])?;
        let branch = matches!(f.inst(t), InstData::Brif { .. } | InstData::Switch { .. } | InstData::Jump { .. });
        if !branch || edges_to(f, t, chain[k + 1]) != 1 {
            return None;
        }
        let mut leaves = true;
        f.for_each_dest(t, |bc| leaves &= bc.block == chain[k + 1] || !chain.contains(&bc.block));
        if !leaves {
            return None;
        }
        if !matches!(f.inst(t), InstData::Jump { .. }) {
            sides.push((t, chain[k + 1]));
            side_at.push(k as u32);
        }
    }
    // Entry edges.
    let mut entries: Vec<(Inst, u32)> = Vec::new();
    for &p in cfg.preds(h) {
        if p == b {
            continue;
        }
        let t = f.terminator(p)?;
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == h {
                entries.push((t, e as u32));
            }
        }
    }
    if entries.is_empty() {
        return None;
    }
    let mut in_loop: FxHashMap<Inst, ()> = FxHashMap::default();
    // Instructions after the header: they run only once its test passes.
    let mut after_h: FxHashMap<Inst, ()> = FxHashMap::default();
    let mut body: Vec<Inst> = Vec::with_capacity(nb);
    for &blk in chain {
        let insts = f.block_insts(blk);
        for &i in &insts[..insts.len() - 1] {
            in_loop.insert(i, ());
            if blk != h || bottom {
                after_h.insert(i, ());
            }
            body.push(i);
        }
    }
    let defined_in_loop = |v: Value| match f.value_def(v) {
        ValueDef::Param(pb, _) => chain.contains(&pb),
        ValueDef::Result(i, _) => in_loop.contains_key(&i),
        ValueDef::Alias(_) => unreachable!(),
    };

    // Use counts inside the loop (exit edge args excluded).
    let mut uses: FxHashMap<Value, u32> = FxHashMap::default();
    for &i in &body {
        f.for_each_arg(i, |v| *uses.entry(f.resolve(v)).or_default() += 1);
    }
    for &v in f.list(latch.args) {
        *uses.entry(f.resolve(v)).or_default() += 1;
    }
    for t in std::iter::once(ht).chain(sides.iter().map(|&(t, _)| t)) {
        // Branch conditions count; exit args don't.
        if let InstData::Brif { cond: c, .. } | InstData::Switch { arg: c, .. } = *f.inst(t) {
            *uses.entry(f.resolve(c)).or_default() += 1;
        }
    }

    // Header params.
    let hparams = f.block_params(h);
    // `nonnull p` is `p`: rustc's slice iterators test and step it.
    let widen_loads = widen_loads && !body.iter().any(|&i| f.inst(i).writes_memory());
    let thru = |v: Value| {
        if widen_loads {
            return strip_nonnull(f, v);
        }
        match f.value_inst_data(f.resolve(v)) {
            Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => f.resolve(arg),
            _ => f.resolve(v),
        }
    };
    let largs: SmallVec<[Value; 8]> = f.list(latch.args).iter().map(|&v| f.resolve(v)).collect();
    let mut params: Vec<ParamKind> = Vec::with_capacity(hparams.len());
    for (k, &p) in hparams.iter().enumerate() {
        let a = largs[k];
        let ty = f.value_type(p);
        if a == p {
            params.push(ParamKind::Same);
            continue;
        }
        if matches!(ty, Type::F32 | Type::F64) {
            let &InstData::Binary { op, args: [x, y] } = f.value_inst_data(a)? else { return None };
            let (x, y) = (f.resolve(x), f.resolve(y));
            if matches!(op, BinaryOp::Fmin | BinaryOp::Fmax) {
                // Only accumulator-first min/max: `fmin/fmax` quiet the first
                // of two NaNs, so lane packing and the horizontal fold must
                // keep the same operand order as the scalar recurrence.
                if x == p && y != p {
                    let upd = a;
                    if !defined_in_loop(upd) || uses.get(&p).copied().unwrap_or(0) != 1 || uses.get(&upd).copied().unwrap_or(0) != 1 {
                        return None;
                    }
                    params.push(ParamKind::Red { op, upd, x: y });
                    continue;
                }
                return None;
            }
            let (other, acc_lhs) = match op {
                BinaryOp::Fadd if x == p && y != p => (y, true),
                BinaryOp::Fadd if y == p && x != p => (x, false),
                BinaryOp::Fsub if x == p && y != p => (y, true),
                _ => return None,
            };
            let upd = a;
            if !defined_in_loop(upd) || uses.get(&p).copied().unwrap_or(0) != 1 || uses.get(&upd).copied().unwrap_or(0) != 1 {
                return None;
            }
            params.push(ParamKind::OrderedFpRed { op, upd, x: other, acc_lhs });
            continue;
        }
        if !ty.is_int() || ty.bits() > 64 {
            return None;
        }
        if let Some((kind, val)) = match_zero_red(f, p, a) {
            let upd = a;
            if !defined_in_loop(upd) || uses.get(&p).copied().unwrap_or(0) != 1 || uses.get(&upd).copied().unwrap_or(0) != 1 {
                return None;
            }
            params.push(ParamKind::ZeroRed { kind, upd, val });
            continue;
        }
        let &InstData::Binary { op, args: [x, y] } = f.value_inst_data(a)? else { return None };
        let (x, y) = (f.resolve(x), f.resolve(y));
        if op == BinaryOp::Iadd {
            let other = if thru(x) == p {
                Some(y)
            } else if thru(y) == p {
                Some(x)
            } else {
                None
            };
            if let Some(o) = other
                && let Some((_, s)) = iconst_of(f, o)
            {
                params.push(ParamKind::Ind { step: sext(ty, s) as i64 });
                continue;
            }
        }
        // `hit |= cond` / `ok &= cond` on a 0/1 value that starts as 0 or 1:
        // equivalent to unsigned maximum / minimum of 0/1 lanes.
        // On AArch64, 64-bit compares process only 2 lanes per vector and pay
        // narrowing overhead into 8-bit lanes, so skip 64-bit Icmp there.
        let op = match op {
            BinaryOp::Bor | BinaryOp::Band
                if ty == Type::I8
                    && (x == p) != (y == p)
                    && matches!(
                        f.value_inst_data(if x == p { y } else { x }),
                        Some(&InstData::Icmp { args: [cmp_a, _], .. })
                            if target.x86_64 || f.value_type(cmp_a) != Type::I64
                    )
                    && entries.iter().all(|&(t, e)| {
                        f.list(edge(f, t, e as usize).args).get(k).is_some_and(|&v| iconst_of(f, f.resolve(v)).is_some_and(|(_, c)| c <= 1))
                    }) =>
            {
                if op == BinaryOp::Bor { BinaryOp::Umax } else { BinaryOp::Umin }
            }
            _ => op,
        };
        let other = match op {
            BinaryOp::Iadd | BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax if x == p => y,
            BinaryOp::Iadd | BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax if y == p => x,
            BinaryOp::Isub if x == p && y != p => y,
            _ => return None,
        };
        // With no packed qword min/max, x86-64 lowers these lane by lane.
        if target.x86_64
            && !target.qword_minmax
            && ty == Type::I64
            && matches!(op, BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax)
        {
            return None;
        }
        // `r` feeds only its update, the update only the latch.
        let upd = a;
        if !defined_in_loop(upd) || uses.get(&p).copied().unwrap_or(0) != 1 || uses.get(&upd).copied().unwrap_or(0) != 1 {
            return None;
        }
        params.push(ParamKind::Red { op, upd, x: other });
    }

    // Exit condition: `p cc n` with p an induction param (its next value when bottom-tested).
    let cond = f.resolve(cond);
    let &InstData::Icmp { cc, args: [ca, cb] } = f.value_inst_data(cond)? else { return None };
    let (ca, cb) = (f.resolve(ca), f.resolve(cb));
    let tested: &[Value] = if bottom { &largs } else { hparams };
    let pidx = |v: Value| tested.iter().position(|&p| p == v);
    let (iv, bound, mut cc) = match (pidx(thru(ca)), pidx(thru(cb))) {
        (Some(i), _) if matches!(params[i], ParamKind::Ind { .. }) => (i, cb, cc),
        (_, Some(i)) if matches!(params[i], ParamKind::Ind { .. }) => (i, ca, cc.swap()),
        _ => return None,
    };
    if !stay_then {
        cc = cc.inverse();
    }
    let ParamKind::Ind { step } = params[iv] else { unreachable!() };
    if !matches!(cc, IntCC::Ult | IntCC::Slt | IntCC::Ne) || step <= 0 || !(step as u64).is_power_of_two() || step > 64 {
        return None;
    }
    // The exit edge of a bottom-tested loop gets the values of the last iteration.
    let mut exit = if bottom {
        let arg = |&v: &Value| {
            let v = f.resolve(v);
            if defined_in_loop(v) { largs.iter().position(|&a| a == v).map(ExitArg::Next) } else { Some(ExitArg::Inv(v)) }
        };
        let args = f.list(leave.args).iter().map(arg).collect::<Option<_>>()?;
        Some(BottomExit { block: exit, args, carried: None })
    } else {
        None
    };

    let target = Target { widen_loads, ..target };
    // Precompute which `i32` loads in the loop are only used by `uext.i64` (for `PackedDwords`).
    let mut uext_only_i32: FxHashMap<Value, ()> = FxHashMap::default();
    if widen_loads {
        for &i in &body {
            if let InstData::Load { ty: Type::I32, .. } = *f.inst(i) {
                uext_only_i32.insert(f.first_result(i), ());
            }
        }
        if !uext_only_i32.is_empty() {
            for &i in &body {
                let is_uext64 = matches!(*f.inst(i), InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, .. });
                if !is_uext64 {
                    f.for_each_arg(i, |a| {
                        uext_only_i32.remove(&f.resolve(a));
                    });
                }
            }
            for &v in &largs {
                uext_only_i32.remove(&v);
            }
        }
    }
    let mut an = Analyzer {
        f,
        h,
        in_loop,
        params: &params,
        kinds: FxHashMap::default(),
        max_w: None,
        nvec: 0,
        target,
        uext_only_i32,
        rev: Vec::new(),
        stride2_loads: Vec::new(),
        strided_loads: Vec::new(),
        splats: SmallVec::new(),
        first_turn: first_turn_loads(f, chain),
    };
    // The bound must be loop invariant.
    match an.cls(bound, 0)? {
        Kind::Uni { stride: 0, hoist: true } => {}
        _ => return None,
    }
    // AArch64 complete three-stream byte split/merge. Narrow, statically
    // disjoint, and top-tested so the exact scalar tail stays in the loop.
    if target.aarch64
        && !bottom
        && sides.is_empty()
        && let Some(triple) = match_triple(f, cfg, h, &params, iv, &body, &uses, &mut an)
    {
        let params_len = params.len();
        let kinds = std::mem::take(&mut an.kinds);
        let in_loop = std::mem::take(&mut an.in_loop);
        drop(an);
        return Some(Plan {
            h,
            entries,
            params,
            iv,
            bound,
            cc,
            kinds,
            body,
            in_loop,
            checks: Vec::new(),
            inv: Vec::new(),
            inv_checks: Vec::new(),
            vec_bits: 128,
            w: 8,
            group: 1,
            uf: 1,
            part_major: false,
            rev: Vec::new(),
            stride2_pairs: Vec::new(),
            stride2_map: FxHashMap::default(),
            stride2_store_pairs: Vec::new(),
            stride2_store_map: FxHashMap::default(),
            strided: StridedLoads::default(),
            triple: Some(triple),
            guards: Vec::new(),
            narrow: None,
            grouped: None,
            exit: None,
            widen: vec![None; params_len],
            psadbw_widen: false,
            x86_64: false,
            aarch64: target.aarch64,
            dot_sad: false,
        });
    }
    // Roots: stores (try grouped `G*B` first, then stride-2 interleaved), then reductions.
    let mut accesses: Vec<(Inst, bool)> = Vec::new();
    let mut stride2_stores: Vec<Inst> = Vec::new();
    let mut nstores = 0;
    let mut non_unit_store = false;
    let mut grouped_only_store = false;
    let max_group_bits = if avx2 { 256 } else { 128 };
    for &i in &body {
        match *f.inst(i) {
            InstData::Store { flags, value, addr, .. } => {
                if flags.contains(MemFlags::VOLATILE) {
                    return None;
                }
                let ty = f.value_type(value);
                Analyzer::shape(ty)?;
                let b = ty.bytes() as i64;
                match an.cls(addr, 0)? {
                    Kind::Uni { stride, .. } if stride == b => {}
                    Kind::Uni { stride, .. } if stride == 2 * b => {
                        non_unit_store = true;
                        stride2_stores.push(i);
                    }
                    Kind::Uni { stride, .. }
                        if stride > 2 * b
                            && stride % b == 0
                            && ((stride / b) as u64).is_power_of_two()
                            && (stride / b) <= (max_group_bits / ty.bits()) as i64 =>
                    {
                        non_unit_store = true;
                        grouped_only_store = true;
                    }
                    _ => return None,
                }
                accesses.push((i, true));
                nstores += 1;
            }
            InstData::Load { flags, .. } => {
                if flags.contains(MemFlags::VOLATILE) {
                    return None;
                }
                accesses.push((i, false));
            }
            ref d if d.reads_memory() || d.writes_memory() => return None,
            _ => {}
        }
    }
    if non_unit_store {
        if !bottom
            && let Some(plan) = analyze_grouped(
                f,
                cfg,
                h,
                entries.clone(),
                params.clone(),
                iv,
                bound,
                cc,
                body.clone(),
                an.in_loop.clone(),
                after_h.clone(),
                sides.clone(),
                target,
            )
        {
            return Some(plan);
        }
        if grouped_only_store {
            return None;
        }
    }
    for &i in &body {
        if let InstData::Store { value, .. } = *f.inst(i) {
            an.record_width(f.value_type(value))?;
            an.vec_operand(value, 0)?;
        }
    }
    let mut nred = 0;
    let mut n_ordered_fp_red = 0;
    let mut widen: Vec<Option<Widen>> = vec![None; params.len()];
    for (k, pk) in params.iter().enumerate() {
        match *pk {
            ParamKind::Red { op, x, upd } => {
                let sum = f.value_type(upd);
                // 32-bit loads feeding 64-bit lanes are `PackedDwords` where those are made.
                let packs = an.target.widen_loads;
                let packed = |src, signed: bool| packs && sum == Type::I64 && f.value_type(src) == Type::I32 && !signed;
                let mut handled = false;
                // Try the byte-domain pattern before classifying the i32
                // abs-diff's scalar expression as an ordinary vector tree.
                if x86_64
                    && nstores == 0
                    && op == BinaryOp::Iadd
                    && sum == Type::I64
                    && an.max_w.is_none_or(|mw| mw == 8)
                    && an.no_interleaved_loads()
                    && let Some((a, b)) = widening_byte_sad(f, x)
                    && an.unit_stride_load(a, Type::I8).is_some()
                    && an.unit_stride_load(b, Type::I8).is_some()
                {
                    an.record_width(Type::I8)?;
                    an.vec_operand(a, 0)?;
                    an.vec_operand(b, 0)?;
                    widen[k] = Some(Widen::ByteSad { a, b });
                    handled = true;
                }
                if !handled && matches!(op, BinaryOp::Iadd | BinaryOp::Isub)
                    && let Some((cand, invert)) = mask_count_arg(f, x)
                    && let Some(Kind::Mask(mw)) = an.cls(cand, 0)
                {
                    if !f.ptr_32
                        && mw < sum.bits()
                        && matches!(sum, Type::I16 | Type::I32 | Type::I64)
                        && an.max_w.is_none_or(|w| w == mw)
                        && an.no_interleaved_loads()
                        && stride2_stores.is_empty()
                    {
                        widen[k] = Some(Widen::ExtendMask { mask: cand, mask_w: mw, invert });
                        handled = true;
                    } else if mw == sum.bits() && uses.get(&f.resolve(x)).copied().unwrap_or(0) == 1 {
                        // Same-width mask count (`raw_mask_sub`) consumes the raw mask directly.
                        an.record_width(sum)?;
                        handled = true;
                    }
                }
                if !handled
                    && matches!(op, BinaryOp::Iadd | BinaryOp::Isub)
                    && !f.ptr_32
                    && an.no_interleaved_loads()
                    && stride2_stores.is_empty()
                    && let Some((cond, src, signed, invert)) = widening_masked_src(f, x, sum)
                    && let Some(Kind::Mask(mw)) = an.cls(cond, 0)
                    && mw == f.value_type(src).bits()
                    && an.max_w.is_none_or(|w| w == mw)
                    && an.cls(src, 0).is_some_and(|k| matches!(k, Kind::Vec | Kind::Uni { .. }))
                {
                    an.record_width(f.value_type(src))?;
                    an.vec_operand(src, 0)?;
                    widen[k] = Some(Widen::ExtendMasked { mask: cond, src, signed, invert });
                    handled = true;
                }
                if !handled {
                    let mut product = None;
                    if target.aarch64
                        && nstores == 0
                        && an.max_w.is_none_or(|mw| mw == 32)
                        && an.no_interleaved_loads()
                        && stride2_stores.is_empty()
                        && an.rev.is_empty()
                        && let Some((a, b, signed)) = widening_product(f, op, x, sum, &uses, &an.in_loop)
                        && an.unit_stride_load(a, Type::I32).is_some()
                        && an.unit_stride_load(b, Type::I32).is_some()
                    {
                        product = Some((a, b, signed));
                    }
                    if let Some((a, b, signed)) = product {
                        an.record_width(Type::I32)?;
                        an.vec_operand(a, 0)?;
                        an.vec_operand(b, 0)?;
                        widen[k] = Some(Widen::Product { a, b, signed });
                    } else if target.aarch64
                        && nstores == 0
                        && an.max_w.is_none_or(|mw| mw == 16)
                        && an.no_interleaved_loads()
                        && stride2_stores.is_empty()
                        && an.rev.is_empty()
                        && let Some(src) = widening_word_square(f, op, x, sum, &uses, &an.in_loop)
                        && an.unit_stride_load(src, Type::I16).is_some()
                    {
                        an.record_width(Type::I16)?;
                        an.vec_operand(src, 0)?;
                        widen[k] = Some(Widen::WordSquare { src });
                    } else if let Some((src, signed)) = widening(f, op, x, sum).filter(|&(v, s)| {
                        !f.ptr_32
                            && !packed(v, s)
                            && !matches!(an.kinds.get(&v), Some(Kind::Mask(_)))
                            && an.max_w.is_none_or(|mw| mw == f.value_type(v).bits())
                            && an.no_interleaved_loads()
                            && stride2_stores.is_empty()
                    }) {
                        an.record_width(f.value_type(src))?;
                        an.vec_operand(src, 0)?;
                        widen[k] = Some(Widen::Extend { src, signed });
                    } else if wide_uf && nstores == 0
                        && an.max_w.is_none_or(|mw| mw == 8)
                        && an.no_interleaved_loads()
                        && matches!(op, BinaryOp::Iadd | BinaryOp::Isub)
                        && matches!(sum, Type::I32 | Type::I64)
                        && let Some(&InstData::Select { cond: flags, args: [base, zero] }) = f.value_inst_data(x)
                        && matches!(iconst_of(f, f.resolve(zero)), Some((_, 0)))
                        && matches!(f.value_inst_data(f.resolve(flags)), Some(InstData::Load { ty: Type::I8, flags, .. }) if flags.contains(MemFlags::BOOL))
                        && let Kind::Uni { stride, .. } = an.cls(base, 0)?
                    {
                        an.record_width(Type::I8)?;
                        an.vec_operand(flags, 0)?;
                        widen[k] = Some(Widen::Masked { flags, base, stride });
                    } else {
                        an.record_width(sum)?;
                        an.vec_operand(x, 0)?;
                    }
                }
                nred += 1;
            }
            ParamKind::ZeroRed { val, .. } => {
                an.record_width(f.value_type(val))?;
                an.vec_operand(val, 0)?;
                nred += 1;
            }
            ParamKind::OrderedFpRed { x, upd, .. } => {
                an.record_width(f.value_type(upd))?;
                an.vec_operand(x, 0)?;
                n_ordered_fp_red += 1;
            }
            _ => {}
        }
    }
    if nstores == 0 && nred == 0 && n_ordered_fp_red == 0 {
        return None;
    }
    // An ordered-FP-only loop with no vector computation (e.g. a bare `sum += a[i]`)
    // gains nothing over scalar unrolling once lane extraction is paid.
    if nstores == 0 && nred == 0 && n_ordered_fp_red > 0 {
        let has_vec_compute = an.kinds.iter().any(|(&v, k)| {
            matches!(k, Kind::Vec | Kind::Mask(_))
                && match f.value_inst_data(v) {
                    Some(
                        InstData::Binary { .. }
                            | InstData::Select { .. }
                            | InstData::Icmp { .. }
                            | InstData::Fcmp { .. },
                    ) => true,
                    Some(InstData::Unary { op, .. }) => !matches!(op, UnaryOp::NonNull | UnaryOp::Bitcast),
                    _ => false,
                }
        });
        if !has_vec_compute {
            return None;
        }
    }
    // Demote widening sums whose `src_w < max_w` to a fixpoint (demotion can raise `max_w`).
    loop {
        let cur_max_w = an.max_w?;
        let mut changed = false;
        for (k, pk) in params.iter().enumerate() {
            let mismatch = match widen[k] {
                Some(Widen::Extend { src, .. } | Widen::ExtendMasked { src, .. }) => {
                    f.value_type(src).bits() != cur_max_w || !an.no_interleaved_loads() || !stride2_stores.is_empty()
                }
                Some(Widen::ExtendMask { mask_w, .. }) => {
                    mask_w != cur_max_w || !an.no_interleaved_loads() || !stride2_stores.is_empty()
                }
                Some(Widen::Masked { .. } | Widen::ByteSad { .. }) => {
                    cur_max_w != 8 || !an.no_interleaved_loads() || !stride2_stores.is_empty()
                }
                Some(Widen::Product { .. } | Widen::WordSquare { .. }) => {
                    let width = if matches!(widen[k], Some(Widen::Product { .. })) { 32 } else { 16 };
                    cur_max_w != width || !an.no_interleaved_loads() || !stride2_stores.is_empty() || !an.rev.is_empty()
                }
                None => false,
            };
            if mismatch {
                widen[k] = None;
                changed = true;
                if let ParamKind::Red { x, upd, .. } = *pk {
                    an.record_width(f.value_type(upd))?;
                    an.vec_operand(x, 0)?;
                }
            }
        }
        if !changed {
            break;
        }
    }
    // Vector registers a widening sum needs on the way to its lanes: two
    // values, and a mask for each doubling of the lane width.
    let mut nwiden = 0;
    for (k, pk) in params.iter().enumerate() {
        let ParamKind::Red { upd, .. } = *pk else { continue };
        let sum = f.value_type(upd);
        match widen[k] {
            Some(Widen::Extend { src, signed } | Widen::ExtendMasked { src, signed, .. }) => {
                let steps = if widen[k].is_some_and(|w| w.biased_byte_sum(f, psadbw_widen, sum)) {
                    1 // The sign-bit mask stays live across iterations.
                } else if psadbw_widen && !signed && f.value_type(src) == Type::I8 && matches!(sum, Type::I32 | Type::I64) {
                    0
                } else {
                    let base = (sum.bits() / f.value_type(src).bits()).trailing_zeros() as usize;
                    if x86_64 && signed && sum == Type::I64 { base.max(3) } else { base }
                };
                nwiden = nwiden.max(2 + steps);
            }
            Some(Widen::ExtendMask { mask_w, .. }) => {
                let steps = if psadbw_widen && mask_w == 8 && matches!(sum, Type::I32 | Type::I64) {
                    0
                } else {
                    (sum.bits() / mask_w).trailing_zeros() as usize
                };
                nwiden = nwiden.max(2 + steps);
            }
            Some(Widen::Product { .. } | Widen::WordSquare { .. }) => nwiden = nwiden.max(4),
            Some(Widen::ByteSad { .. }) => nwiden = nwiden.max(2),
            _ => {}
        }
    }
    let w = an.max_w?;
    if w < 8 {
        return None;
    }
    let mut guards: Vec<(SideGuard, u32)> = Vec::with_capacity(sides.len());
    for (&(t, next), &at) in sides.iter().zip(&side_at) {
        guards.push((side_guard(f, &mut an, t, next)?, at));
    }
    // The loads the guard makes. Every value the plan uses is classified now.
    let mut inv: Vec<InvLoad> = Vec::new();
    for &i in &body {
        if let Some(&at) = an.first_turn.get(&i)
            && matches!(an.kinds.get(&f.first_result(i)), Some(Kind::Uni { .. }))
        {
            inv.push(InvLoad { inst: i, stage: at });
        }
    }
    // A stage for each block after the header with such loads, which start it.
    let mut starts: SmallVec<[u32; 4]> = inv.iter().map(|l| l.stage).filter(|&at| at != 0).collect();
    starts.dedup();
    let stage = |at: u32| starts.iter().filter(|&&s| s <= at).count() as u32;
    inv.iter_mut().for_each(|l| l.stage = stage(l.stage));
    guards.iter_mut().for_each(|g| g.1 = stage(g.1));
    let mut seen = FxHashMap::default();
    for l in &inv {
        let InstData::Load { addr, .. } = *f.inst(l.inst) else { unreachable!() };
        if !speculatable(f, &after_h, addr, &mut seen) {
            return None;
        }
        // Its value is at hand wherever the guard needs it from here on.
        after_h.remove(&l.inst);
    }
    let guard_values = guards.iter().flat_map(|(g, _)| match *g {
        SideGuard::Truth { v, .. } | SideGuard::Cases { v, .. } => [v, v],
        SideGuard::Range { x, l, .. } => [x, l.unwrap_or(x)],
        SideGuard::TailUle { lo, hi } => [lo, hi],
    });
    if !guard_values.into_iter().all(|v| speculatable(f, &after_h, v, &mut seen)) {
        return None;
    }
    let entry_args: Option<SmallVec<[Value; 8]>> = match entries[..] {
        [(t, e)] => Some(f.list(edge(f, t, e as usize).args).iter().map(|&v| f.resolve(v)).collect()),
        _ => None,
    };
    prune_dominated_guards(f, &mut guards, h, entry_args.as_deref());
    // Pair adjacent stride-2 loads (`2*i`, `2*i+1`); unpaired loads are rejected to avoid OOB reads.
    let mut stride2_pairs: Vec<Stride2Pair> = Vec::new();
    let mut stride2_map: FxHashMap<Inst, (usize, bool)> = FxHashMap::default();
    let s2_active: SmallVec<[Inst; 8]> = an
        .stride2_loads
        .iter()
        .copied()
        .filter(|&i| an.kinds.contains_key(&f.first_result(i)))
        .collect();
    if !s2_active.is_empty() {
        let mut s2_used = vec![false; s2_active.len()];
        for idx0 in 0..s2_active.len() {
            if s2_used[idx0] {
                continue;
            }
            let i0 = s2_active[idx0];
            let InstData::Load { ty: lt0, flags: f0, addr: a0, offset: o0 } = *f.inst(i0) else { unreachable!() };
            let a0 = f.resolve(a0);
            let b = lt0.bytes() as i64;
            let mut group: SmallVec<[(i64, usize); 4]> = SmallVec::new();
            group.push((0, idx0));
            for idx1 in idx0 + 1..s2_active.len() {
                if s2_used[idx1] {
                    continue;
                }
                let i1 = s2_active[idx1];
                let InstData::Load { ty: lt1, addr: a1, offset: o1, .. } = *f.inst(i1) else { unreachable!() };
                if lt1 != lt0 {
                    continue;
                }
                if let Some(d) = const_addr_diff(f, a0, o0, f.resolve(a1), o1, entry_args.as_deref().map(|e| (h, e)))
                    && (d == 0 || d == b || d == -b)
                {
                    group.push((d, idx1));
                }
            }
            let min_d = group.iter().map(|&(d, _)| d).min().unwrap();
            let max_d = group.iter().map(|&(d, _)| d).max().unwrap();
            if max_d - min_d != b {
                return None;
            }
            let pair_idx = stride2_pairs.len();
            let mut even_inst = None;
            let mut common_flags = f0;
            for &(d, gidx) in &group {
                let li = s2_active[gidx];
                let InstData::Load { flags: fl, .. } = *f.inst(li) else { unreachable!() };
                common_flags = common_flags.common(fl);
                s2_used[gidx] = true;
                let is_odd = d != min_d;
                if !is_odd && even_inst.is_none() {
                    even_inst = Some(li);
                }
                stride2_map.insert(li, (pair_idx, is_odd));
            }
            stride2_pairs.push(Stride2Pair { even: even_inst?, flags: common_flags });
        }
    }
    let strided = StridedLoads::collect(f, &an, w, entry_args.as_deref().map(|e| (h, e)))?;
    // Whether 256-bit vectors are worth joining the halves of every field.
    let mut wide_records = true;
    if !strided.groups.is_empty() {
        // Operations on `lanes` iterations, scalar and vector: the shuffles
        // must cost less than the lanes save. x86-64 has fewer ports for
        // shuffles than for the loads and the arithmetic they replace.
        let lanes = 128 / w;
        let shuffle = if target.x86_64 { 2 } else { 1 };
        let (mut scalar, mut vector, mut joins) = (0, 0, 0);
        for g in &strided.groups {
            let fields = g.used.count_ones();
            scalar += lanes * fields;
            vector += g.vectors(lanes).count_ones() + shuffle * g.shuffles(lanes, target.x86_64);
            joins += shuffle * fields;
        }
        let lanewise = |i: Inst| match *f.inst(i) {
            InstData::Store { .. } => true,
            InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Bitcast, .. } => false,
            _ => {
                f.num_results(i) == 1
                    && !strided.map.contains_key(&i)
                    && matches!(an.kinds.get(&f.first_result(i)), Some(Kind::Vec | Kind::Mask(_)))
            }
        };
        let ops = (body.iter().filter(|&&i| lanewise(i)).count() + nred) as u32;
        // An ordered sum adds lane by lane, after extracting each.
        let ordered = lanes * n_ordered_fp_red as u32;
        scalar += lanes * ops + ordered;
        vector += ops + 2 * ordered;
        if vector >= scalar {
            return None;
        }
        // Twice the lanes take twice the loads and shuffles, and a
        // [`InstData::VConcat`] per field: only the operations get cheaper.
        wide_records = joins < ops;
    }
    // Pair adjacent stride-2 stores (`2*i`, `2*i+1`) with unique partners to prevent gap/duplicate writes.
    let mut pos_of: FxHashMap<Inst, usize> = FxHashMap::default();
    if !stride2_stores.is_empty() {
        for (pos, &i) in body.iter().enumerate() {
            pos_of.insert(i, pos);
        }
    }
    let mut stride2_store_pairs: Vec<Stride2StorePair> = Vec::new();
    let mut stride2_store_map: FxHashMap<Inst, (usize, bool)> = FxHashMap::default();
    if !stride2_stores.is_empty() {
        let mut s2s_used = vec![false; stride2_stores.len()];
        for idx0 in 0..stride2_stores.len() {
            if s2s_used[idx0] {
                continue;
            }
            let i0 = stride2_stores[idx0];
            let InstData::Store { value: v0, addr: a0, offset: o0, .. } = *f.inst(i0) else { unreachable!() };
            let st0 = f.value_type(v0);
            let a0 = f.resolve(a0);
            let b = st0.bytes() as i64;
            let mut group: SmallVec<[(i64, usize); 4]> = SmallVec::new();
            group.push((0, idx0));
            for idx1 in idx0 + 1..stride2_stores.len() {
                if s2s_used[idx1] {
                    continue;
                }
                let i1 = stride2_stores[idx1];
                let InstData::Store { value: v1, addr: a1, offset: o1, .. } = *f.inst(i1) else { unreachable!() };
                if f.value_type(v1) != st0 {
                    continue;
                }
                if let Some(d) = const_addr_diff(f, a0, o0, f.resolve(a1), o1, entry_args.as_deref().map(|e| (h, e)))
                    && (d == 0 || d == b || d == -b)
                {
                    group.push((d, idx1));
                }
            }
            if group.len() != 2 {
                return None;
            }
            let min_d = group[0].0.min(group[1].0);
            let max_d = group[0].0.max(group[1].0);
            if max_d - min_d != b {
                return None;
            }
            let (even_idx, odd_idx) = if group[0].0 == min_d { (group[0].1, group[1].1) } else { (group[1].1, group[0].1) };
            s2s_used[even_idx] = true;
            s2s_used[odd_idx] = true;
            let even = stride2_stores[even_idx];
            let odd = stride2_stores[odd_idx];
            let InstData::Store { flags: fe, .. } = *f.inst(even) else { unreachable!() };
            let InstData::Store { flags: fo, .. } = *f.inst(odd) else { unreachable!() };
            let emit_at = if pos_of[&even] > pos_of[&odd] { even } else { odd };
            let pair_idx = stride2_store_pairs.len();
            stride2_store_map.insert(even, (pair_idx, false));
            stride2_store_map.insert(odd, (pair_idx, true));
            stride2_store_pairs.push(Stride2StorePair { even, odd, emit_at, flags: fe.common(fo) });
        }
    }
    // Keep only classified loads in `accesses` (canonical entry per stride-2 pair or strided group).
    let kinds = an.kinds;
    let in_loop = an.in_loop;
    let rev = an.rev;
    accesses.retain(|&(i, st)| {
        if st {
            if let Some(&(pidx, _)) = stride2_store_map.get(&i) {
                stride2_store_pairs[pidx].even == i
            } else {
                true
            }
        } else if let Some(&(pidx, _)) = stride2_map.get(&i) {
            stride2_pairs[pidx].even == i
        } else if let Some(&(g, _)) = strided.map.get(&i) {
            strided.groups[g].base == i
        } else {
            // (An [`InvLoad`] is a scalar, checked on its own below.)
            kinds.get(&f.first_result(i)).is_some_and(|k| !matches!(k, Kind::Uni { .. }))
        }
    });
    // Select 256-bit AVX2 when enabled, ops lower natively, and constant trip count fits.
    let const_t = constant_trip_count(f, &entries, iv, step, bound, cc);
    let vec_bits = if avx2
        && wide_records
        && const_t.is_none_or(|t| t >= (256 / w) as u64)
        && avx2_v256_ok(f, &kinds, &params, &widen, w, target.qword_minmax)
    {
        256
    } else {
        128
    };
    let vf = vec_bits / w;
    // Skip AVX2 for short masked-tail loops (e.g. 0..3 remainder) that never enter the vector loop.
    if avx2 && !bottom && cc == IntCC::Ult && step == 1
        && masked_tail_max_trips(f, &entries, iv, bound).is_some_and(|t| t < u128::from(vf))
    {
        return None;
    }
    let vec_bytes = vec_bits / 8;
    // Keep the smaller body when Wasm has several widened accumulators.
    let many_wasm_accumulators = f.ptr_32 && nred >= 3 && kinds.values().any(|&kind| kind == Kind::PackedDwords);
    // Live vector register estimate across `parts` interleaved parts.
    let live = |parts: usize| parts * (nred + an.nvec) + n_ordered_fp_red + nwiden + an.splats.len();
    let quick = quick_uf2 && params.iter().all(quick_reduction);
    let wide = wide_uf
        && !quick
        && nstores == 0
        && (nred > 0 || n_ordered_fp_red > 0)
        && rev.is_empty()
        && stride2_pairs.is_empty()
        && strided.groups.is_empty()
        && !kinds.values().any(|&kind| kind == Kind::PackedDwords);
    let uniform_access_width = accesses.iter().all(|&(i, st)| {
        let ty = if st {
            let InstData::Store { value, .. } = *f.inst(i) else { unreachable!() };
            f.value_type(value)
        } else {
            let InstData::Load { ty, .. } = *f.inst(i) else { unreachable!() };
            ty
        };
        ty.bits() == w && !stride2_map.contains_key(&i) && !stride2_store_map.contains_key(&i)
    });
    // Small 2-input transform: emit per-part load->op->store (4x v256 or 8x v128, i8 offsets).
    let pm_uf = if vec_bits == 256 { MAX_UF / 2 } else { MAX_UF };
    let mut part_major = stream_stores
        && nred == 0
        && n_ordered_fp_red == 0
        && rev.is_empty()
        && stride2_pairs.is_empty()
        && stride2_store_pairs.is_empty()
        && strided.groups.is_empty()
        && uniform_access_width
        && matches!(accesses.as_slice(), [(_, false), (_, false), (_, true)])
        && an.nvec <= 4
        && iconst_of(f, bound).is_none()
        && accesses.iter().all(|&(i, _)| match *f.inst(i) {
            InstData::Load { offset, .. } | InstData::Store { offset, .. } => {
                offset >= i8::MIN as i32 && offset <= i8::MAX as i32 - vec_bytes as i32 * (pm_uf as i32 - 1)
            }
            _ => false,
        })
        && kinds.iter().all(|(&v, k)| match k {
            Kind::Uni { .. } => true,
            Kind::Vec => matches!(
                f.value_inst_data(v),
                Some(InstData::Load { ty: Type::F32 | Type::F64, .. }
                    | InstData::Binary { op: BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul, .. })
            ),
            _ => false,
        });
    // Eight parts are paired before accumulation. Keep four independent
    // accumulators for wide popcounts so every CNT chain can end in UADALP
    // or UDOT directly into its accumulator.
    let count_sum = |pk: &ParamKind| {
        matches!(*pk, ParamKind::Red { op: BinaryOp::Iadd, x, .. }
            if kinds.get(&x) == Some(&Kind::Vec)
                && matches!(f.value_inst_data(x), Some(InstData::Unary { op: UnaryOp::Popcnt, ty: Type::I16 | Type::I32 | Type::I64, .. })))
    };
    let mut uf = if part_major {
        pm_uf as u32
    } else if wide && max_uf && n_ordered_fp_red == 0 && live(MAX_UF) <= MAX_UF_REGS && !params.iter().any(count_sum) {
        MAX_UF as u32
    } else if wide && live(WIDE_UF) <= WIDE_UF_REGS {
        if n_ordered_fp_red > 0 && vec_bits == 256 { 2 } else { WIDE_UF as u32 }
    } else if vec_bits == 256 {
        // Keep YMM register pressure below 16 registers and avoid skipping
        // short/medium loops when a single 256-bit vector already carries >= 16 lanes.
        if nstores == 1
            && accesses.len() <= 2
            && nred == 0
            && n_ordered_fp_red == 0
            && vf <= 8
            && an.nvec <= 10
            && an.splats.len() <= 4
            && stride2_pairs.is_empty()
            && stride2_store_pairs.is_empty()
            && strided.groups.is_empty()
            && rev.is_empty()
        {
            4
        } else if vf <= 8
            && an.nvec <= 12
            && live(2) <= 14
            && stride2_pairs.is_empty()
            && stride2_store_pairs.is_empty()
            && strided.groups.is_empty()
        {
            2
        } else {
            1
        }
    } else if an.nvec <= MAX_VEC_FOR_UF2 && !many_wasm_accumulators {
        2
    } else {
        1
    };
    if vec_bits == 256
        && let Some(t) = const_t
    {
        while uf > 1 && (vf as u64) * (uf as u64) > t {
            uf /= 2;
        }
    }
    // Check that per-part byte offsets cannot wrap i32 for any access.
    let access_info = |i: Inst, st: bool| -> (Type, Value, i32, i64, u32) {
        let (ty, addr, offset) = match *f.inst(i) {
            InstData::Load { ty, addr, offset, .. } => (ty, f.resolve(addr), offset),
            InstData::Store { value, addr, offset, .. } => (f.value_type(value), f.resolve(addr), offset),
            _ => unreachable!(),
        };
        let b = ty.bytes();
        let (signed_stride, bpi) =
            if (!st && stride2_map.contains_key(&i)) || (st && stride2_store_map.contains_key(&i)) {
                (2 * b as i64, 2 * b)
            } else if let Some(&(g, _)) = strided.map.get(&i) {
                let record = strided.groups[g].factor * b;
                (record as i64, record)
            } else if !st && rev.contains(&i) {
                (-(b as i64), b)
            } else {
                (b as i64, b)
            };
        (ty, addr, offset, signed_stride, bpi)
    };
    for &(i, st) in &accesses {
        let (ty, _, offset, _, bpi) = access_info(i, st);
        let step_bytes = (vf * bpi) as i32;
        let last = step_bytes.checked_mul(uf as i32 - 1)?;
        let fits = if !st && rev.contains(&i) {
            offset.checked_sub(last.checked_add(step_bytes - ty.bytes() as i32)?)
        } else if (!st && stride2_map.contains_key(&i))
            || (st && stride2_store_map.contains_key(&i))
            || strided.map.contains_key(&i)
        {
            // Interleaved accesses span up to `step_bytes` bytes (sub-ops inside each part).
            offset.checked_add(last.checked_add(step_bytes)?)
        } else {
            offset.checked_add(last)
        };
        fits?;
    }
    // Runtime checks: each store against every other access.
    let mut checks: Vec<(Inst, Inst)> = Vec::new();
    let accesses: SmallVec<[_; 8]> = accesses
        .into_iter()
        .map(|(i, store)| {
            let (ty, addr, offset, signed_stride, bpi) = access_info(i, store);
            (i, store, ty.bytes(), signed_stride, bpi, (addr, offset), loc(f, addr, offset as i64, u64::MAX))
        })
        .collect();
    // At `diff == 0` for a stride-2 store pair, reject store-after-store or read-after-store hazards.
    let same_addr_ok = |s: Inst, a: Inst, ast: bool| -> bool {
        let Some(&(spidx, _)) = stride2_store_map.get(&s) else {
            return true;
        };
        if ast {
            return false;
        }
        let sp = &stride2_store_pairs[spidx];
        let Some(&(apidx, _)) = stride2_map.get(&a) else {
            return false;
        };
        for (&li, &(lpidx, l_is_odd)) in &stride2_map {
            if lpidx == apidx {
                let s_lane = if l_is_odd { sp.odd } else { sp.even };
                if pos_of[&li] >= pos_of[&s_lane] {
                    return false;
                }
            }
        }
        true
    };
    let mut alias: Option<(AliasInfo, Option<Vec<Root>>)> = None;
    // Whether two accesses are known to be in different objects.
    let mut disjoint = |sl: &crate::alias::Loc, al: &crate::alias::Loc| -> bool {
        let distinct = match (sl.base, al.base) {
            (Base::Slot(x), Base::Slot(y)) => x != y,
            (Base::Sym(x), Base::Sym(y)) => x != y,
            (Base::Slot(_), Base::Sym(_)) | (Base::Sym(_), Base::Slot(_)) => true,
            _ => false,
        };
        let mut apart = || {
            let (alias, roots) = alias.get_or_insert_with(|| (AliasInfo::compute(f), noalias_roots(f, cfg)));
            // The ranges cover all iterations. Only object-level
            // disjointness suffices, even if single lanes are apart.
            [sl.base, al.base].iter().all(|b| match *b {
                Base::Val(v) => roots.as_ref().is_some_and(|r| r[v.index()].proven()),
                _ => true,
            }) && !alias.may_alias(sl, al)
        };
        distinct || (!f.noalias_args.is_empty() && apart())
    };
    for (si, &(s, st, sb, s_stride, s_bpi, sa, sl)) in accesses.iter().enumerate() {
        if !st {
            continue;
        }
        for (ai, &(a, ast, ab, a_stride, _, aa, al)) in accesses.iter().enumerate() {
            if ai == si || (ast && ai < si) {
                continue;
            }
            if sa == aa && s_stride == a_stride && sb == ab {
                if !same_addr_ok(s, a, ast) {
                    return None;
                }
                continue;
            }
            if disjoint(&sl, &al) {
                continue;
            }
            if let Some(diff) = const_addr_diff(f, sa.0, sa.1, aa.0, aa.1, entry_args.as_deref().map(|a| (h, a))) {
                if s_stride == a_stride && sb == ab {
                    // Soundness invariant: both accesses have identical signed
                    // per-iteration byte stride and identical element width, so
                    // `diff` stays constant across every iteration.
                    if diff == 0 {
                        // Same address in every iteration: no cross-lane overlap.
                        if !same_addr_ok(s, a, ast) {
                            return None;
                        }
                        continue;
                    }
                    let min_step = (vf as u64) * (s_bpi as u64);
                    if part_major && diff.unsigned_abs() < min_step * uf as u64 {
                        // A shorter vector loop may still fit between the ranges.
                        part_major = false;
                        uf = 2.min(uf);
                    }
                    if diff.unsigned_abs() < min_step * uf as u64 {
                        // `[s0, s0 + len)` and `[s0 + diff, s0 + diff + len)` with
                        // `len >= min_step * uf` always overlap: a runtime check
                        // would fail on every entry and leave a dead vector loop.
                        return None;
                    }
                } else if s_stride > 0 && a_stride > 0 && diff == 0 {
                    // Different strides starting at the exact same address always overlap for K > 0.
                    return None;
                }
            }
            checks.push((s, a));
            if checks.len() > MAX_CHECKS {
                return None;
            }
        }
    }
    // Each store against the bytes of the loads the guard makes.
    let mut inv_checks: Vec<(Inst, InvRange)> = Vec::new();
    for &(s, st, _, _, s_bpi, sa, sl) in &accesses {
        if !st {
            continue;
        }
        let first = inv_checks.len();
        for l in &inv {
            let InstData::Load { ty, addr, offset, .. } = *f.inst(l.inst) else { unreachable!() };
            let (addr, lo, size) = (f.resolve(addr), i64::from(offset), i64::from(ty.bytes()));
            if disjoint(&sl, &loc(f, addr, lo, size as u64)) {
                continue;
            }
            if let Some(diff) = const_addr_diff(f, sa.0, sa.1, addr, offset, entry_args.as_deref().map(|a| (h, a))) {
                // The store starts `diff` bytes below the load, and only goes up.
                if diff <= -size {
                    continue;
                }
                if diff < i64::from(vf * s_bpi * uf) {
                    // Any vector iteration writes there.
                    return None;
                }
            }
            let hi = lo + size;
            let near = inv_checks[first..]
                .iter_mut()
                .map(|(_, r)| r)
                .find(|r| r.addr == addr && r.hi.max(hi) - r.lo.min(lo) <= MAX_INV_RANGE);
            match near {
                Some(r) => (r.lo, r.hi) = (r.lo.min(lo), r.hi.max(hi)),
                None => inv_checks.push((s, InvRange { addr, lo, hi })),
            }
        }
    }
    if checks.len() + inv_checks.len() > MAX_CHECKS {
        return None;
    }
    // The guard computes the checked ranges' addresses.
    for &(s, a) in &checks {
        for i in [s, a] {
            let (InstData::Load { addr, .. } | InstData::Store { addr, .. }) = *f.inst(i) else { unreachable!() };
            if !speculatable(f, &after_h, addr, &mut seen) {
                return None;
            }
        }
    }
    for &(s, _) in &inv_checks {
        let InstData::Store { addr, .. } = *f.inst(s) else { unreachable!() };
        if !speculatable(f, &after_h, addr, &mut seen) {
            return None;
        }
    }
    // The block after the vector loop is a second way out of a bottom-tested
    // loop: nothing outside may use the loop's values but through the exit edge.
    if let Some(exit) = &mut exit {
        let mut blocks = BitSet::new(f.blocks.len());
        blocks.insert(h.index());
        if crate::unroll::loop_values_used_outside(f, &[h], &blocks) {
            // Only the final reduction updates are available on both paths.
            // Check every use before adding any parameters, including uses
            // beyond the immediate exit (which it must dominate).
            if nred == 0 || cfg.preds(exit.block) != [h] {
                return None;
            }
            let dt = DomTree::compute(f, cfg);
            let values = crate::unroll::exit_values(f, cfg, &dt, &[h], &blocks)?;
            for &(block, v) in &values {
                if block != exit.block || !f.value_type(v).is_int() {
                    return None;
                }
                let k = params.iter().position(|p| matches!(*p, ParamKind::Red { upd, .. } if upd == v))?;
                exit.args.push(ExitArg::Next(k));
            }
            exit.carried = Some(Box::new(CarriedReductions { blocks, dt, values }));
        }
    }
    if part_major {
        // Both loads precede the only store. Their addresses are uniform
        // expressions emitted on demand by uni, independent of vector ops.
        body.retain(|&i| matches!(f.inst(i), InstData::Store { .. })
            || (f.num_results(i) == 1 && kinds.get(&f.first_result(i)) == Some(&Kind::Vec)));
        body.sort_by_key(|&i| !matches!(f.inst(i), InstData::Load { .. }));
    }
    let mut plan = Plan {
        h,
        entries,
        params,
        iv,
        bound,
        cc,
        kinds,
        body,
        in_loop,
        checks,
        inv,
        inv_checks,
        vec_bits,
        w,
        group: 1,
        uf,
        part_major,
        rev,
        stride2_pairs,
        stride2_map,
        stride2_store_pairs,
        stride2_store_map,
        strided,
        triple: None,
        guards,
        narrow: None,
        grouped: None,
        exit,
        widen,
        psadbw_widen,
        x86_64,
        aarch64: target.aarch64,
        dot_sad: target.dot_sad,
    };
    if target.aarch64 && vf == 2 && uf == 2 && nstores == 1 && nred == 0 && n_ordered_fp_red == 0 {
        plan.narrow = narrow::plan(f, &plan, &uses);
    }
    // wasm32: only what the SIMD128 lowering supports.
    if f.ptr_32 && !wasm_plan_ok(f, &plan) {
        return None;
    }
    Some(plan)
}

/// Analyzes grouped `G`-element contiguous tuple loops (stride `G * B`), packing invariant scalars in `vph`.
#[allow(clippy::too_many_arguments)]
fn analyze_grouped(
    f: &Function,
    cfg: &Cfg,
    h: Block,
    entries: Vec<(Inst, u32)>,
    params: Vec<ParamKind>,
    iv: usize,
    bound: Value,
    cc: IntCC,
    body: Vec<Inst>,
    in_loop: FxHashMap<Inst, ()>,
    after_h: FxHashMap<Inst, ()>,
    sides: SmallVec<[(Inst, Block); 8]>,
    target: Target,
) -> Option<Plan> {
    if params.iter().any(|p| matches!(p, ParamKind::Red { .. } | ParamKind::ZeroRed { .. } | ParamKind::OrderedFpRed { .. })) {
        return None;
    }
    let store_count = body
        .iter()
        .filter(|&&i| matches!(*f.inst(i), InstData::Store { .. }))
        .count();
    if store_count < 2 {
        return None;
    }
    let mut an = Analyzer {
        f,
        h,
        in_loop,
        params: &params,
        kinds: FxHashMap::default(),
        max_w: None,
        nvec: 0,
        target: Target { widen_loads: false, ..target },
        uext_only_i32: FxHashMap::default(),
        rev: Vec::new(),
        stride2_loads: Vec::new(),
        strided_loads: Vec::new(),
        splats: SmallVec::new(),
        first_turn: FxHashMap::default(),
    };
    // Re-classify bound (guaranteed invariant by caller).
    match an.cls(bound, 0)? {
        Kind::Uni { stride: 0, hoist: true } => {}
        _ => return None,
    }
    type RawStore = (Inst, Type, Value, i32, Value);
    let mut pos_of: FxHashMap<Inst, usize> = FxHashMap::default();
    let mut raw_stores: SmallVec<[RawStore; 8]> = SmallVec::new();
    let mut group_g: Option<u32> = None;
    let mut elem_w: Option<u32> = None;
    let max_vec_bits = if target.avx2 { 256 } else { 128 };
    for (pos, &i) in body.iter().enumerate() {
        pos_of.insert(i, pos);
        if let InstData::Store { value, addr, offset, .. } = *f.inst(i) {
            let ty = f.value_type(value);
            Analyzer::shape(ty)?;
            let b = ty.bytes() as i64;
            let Kind::Uni { stride, .. } = an.cls(addr, 0)? else { return None };
            if stride <= b || stride % b != 0 {
                return None;
            }
            let g = (stride / b) as u32;
            if !g.is_power_of_two() || g < 2 || g > max_vec_bits / ty.bits() {
                return None;
            }
            match elem_w {
                None => elem_w = Some(ty.bits()),
                Some(w) if w == ty.bits() => {}
                _ => return None,
            }
            match group_g {
                None => group_g = Some(g),
                Some(prev) if prev == g => {}
                _ => return None,
            }
            raw_stores.push((i, ty, f.resolve(addr), offset, f.resolve(value)));
        }
    }
    let w = elem_w?;
    let g = group_g?;
    let b = (w / 8) as i64;
    let stride = (g as i64) * b;
    let g_usize = g as usize;
    if raw_stores.is_empty() || !raw_stores.len().is_multiple_of(g_usize) {
        return None;
    }

    // Partition stores into contiguous groups of `g` elements at offsets `0, B, ..., (g-1)*B`.
    let mut used = vec![false; raw_stores.len()];
    let mut store_groups: Vec<(SmallVec<[Inst; 4]>, Type, TupleVals)> = Vec::new();
    for s0 in 0..raw_stores.len() {
        if used[s0] {
            continue;
        }
        let (_, ty0, a0, o0, _) = raw_stores[s0];
        let mut members: SmallVec<[(i64, usize); 4]> = SmallVec::new();
        members.push((0, s0));
        for s1 in s0 + 1..raw_stores.len() {
            if used[s1] || raw_stores[s1].1 != ty0 {
                continue;
            }
            if let Some(d) = const_addr_diff(f, a0, o0, raw_stores[s1].2, raw_stores[s1].3, None)
                && d % b == 0
                && d.abs() < stride
            {
                members.push((d, s1));
            }
        }
        if members.len() != g_usize {
            return None;
        }
        members.sort_by_key(|&(d, _)| d);
        let base_d = members[0].0;
        for (lane, &(d, _)) in members.iter().enumerate() {
            if d - base_d != (lane as i64) * b {
                return None;
            }
        }
        let mut insts: SmallVec<[Inst; 4]> = SmallVec::new();
        let mut vals: TupleVals = SmallVec::new();
        for &(_, idx) in &members {
            used[idx] = true;
            insts.push(raw_stores[idx].0);
            vals.push(raw_stores[idx].4);
        }
        store_groups.push((insts, ty0, vals));
    }

    // Lockstep isomorphic expression matching across each store group.
    struct Matcher<'a, 'b> {
        f: &'a Function,
        an: &'b mut Analyzer<'a>,
        w: u32,
        g: usize,
        b: i64,
        stride: i64,
        exprs: Vec<GroupExpr>,
        memo: FxHashMap<TupleVals, usize>,
        /// Compare tuples matched as `select` masks are kept separate from
        /// `memo` so a lane mask (`0xFF`) is never reused as a stored value
        /// (or a loaded `0x01` value reused as a `VSelect` mask).
        cond_memo: FxHashMap<TupleVals, usize>,
        load_groups: Vec<SmallVec<[Inst; 4]>>,
    }

    impl<'a, 'b> Matcher<'a, 'b> {
        fn match_val(&mut self, raw: &TupleVals, depth: u32) -> Option<usize> {
            if depth > 32 || raw.len() != self.g {
                return None;
            }
            let vals: TupleVals = raw.iter().map(|&v| self.f.resolve(v)).collect();
            if let Some(&id) = self.memo.get(&vals) {
                return Some(id);
            }
            let ty = self.f.value_type(vals[0]);
            if ty.bits() != self.w || !vals.iter().all(|&v| self.f.value_type(v) == ty) {
                return None;
            }
            let shape = Analyzer::shape(ty)?;
            // Case 1: every lane is a loop-invariant scalar (hoisted & packed in vph).
            let mut all_inv = true;
            for &v in &vals {
                match self.an.cls(v, 0) {
                    Some(Kind::Uni { stride: 0, hoist: true }) => {}
                    _ => {
                        all_inv = false;
                        break;
                    }
                }
            }
            if all_inv {
                let id = self.exprs.len();
                self.exprs.push(GroupExpr::Inv(vals.clone()));
                self.memo.insert(vals, id);
                return Some(id);
            }
            // Case 2: all lanes are single-result instructions defined in the loop.
            let mut insts: SmallVec<[Inst; 4]> = SmallVec::new();
            for &v in &vals {
                let ValueDef::Result(i, 0) = self.f.value_def(v) else { return None };
                if !self.an.in_loop.contains_key(&i) {
                    return None;
                }
                insts.push(i);
            }
            let expr = match *self.f.inst(insts[0]) {
                InstData::Load { ty: lt, flags, addr: a0, offset: o0 } => {
                    if lt != ty || flags.contains(MemFlags::VOLATILE) {
                        return None;
                    }
                    let Kind::Uni { stride: s0, .. } = self.an.cls(a0, 0)? else { return None };
                    if s0 != self.stride {
                        return None;
                    }
                    let a0 = self.f.resolve(a0);
                    let mut common_flags = flags;
                    for (lane, &li) in insts.iter().enumerate().skip(1) {
                        let InstData::Load { ty: lt1, flags: f1, addr: a1, offset: o1 } = *self.f.inst(li) else {
                            return None;
                        };
                        if lt1 != ty || f1.contains(MemFlags::VOLATILE) {
                            return None;
                        }
                        let Kind::Uni { stride: s1, .. } = self.an.cls(a1, 0)? else { return None };
                        if s1 != self.stride {
                            return None;
                        }
                        if const_addr_diff(self.f, a0, o0, self.f.resolve(a1), o1, None) != Some((lane as i64) * self.b) {
                            return None;
                        }
                        common_flags = common_flags.common(f1);
                    }
                    if !self.load_groups.iter().any(|lg| lg[0] == insts[0]) {
                        self.load_groups.push(insts.clone());
                    }
                    GroupExpr::Load { inst0: insts[0], flags: common_flags }
                }
                InstData::Binary { op, .. } => {
                    vbinary_ok(op, shape, self.an.target)?;
                    let mut lhs_v = TupleVals::new();
                    let mut rhs_v = TupleVals::new();
                    for &bi in &insts {
                        let InstData::Binary { op: op1, args: [x, y] } = *self.f.inst(bi) else { return None };
                        if op1 != op {
                            return None;
                        }
                        lhs_v.push(x);
                        rhs_v.push(y);
                    }
                    let lhs = self.match_val(&lhs_v, depth + 1)?;
                    let rhs = self.match_val(&rhs_v, depth + 1)?;
                    GroupExpr::Binary { op, shape, lhs, rhs }
                }
                InstData::Unary { op, ty: rt, arg: a0 } => {
                    let from = self.f.value_type(a0);
                    if from.bits() != self.w {
                        return None;
                    }
                    match op {
                        UnaryOp::NonNull => {}
                        UnaryOp::Bitcast if from.bits() == rt.bits() => {}
                        _ => {
                            vunary_shape(op, from, rt)?;
                        }
                    }
                    let mut args = TupleVals::new();
                    for &ui in &insts {
                        let InstData::Unary { op: op1, ty: rt1, arg: a1 } = *self.f.inst(ui) else { return None };
                        if op1 != op || rt1 != rt || self.f.value_type(a1) != from {
                            return None;
                        }
                        args.push(a1);
                    }
                    let arg = self.match_val(&args, depth + 1)?;
                    GroupExpr::Unary { op, shape, arg }
                }
                InstData::Select { .. } => {
                    let mut c_v = TupleVals::new();
                    let mut a_v = TupleVals::new();
                    let mut b_v = TupleVals::new();
                    for &si in &insts {
                        let InstData::Select { cond, args: [x, y] } = *self.f.inst(si) else { return None };
                        c_v.push(cond);
                        a_v.push(x);
                        b_v.push(y);
                    }
                    let cond = self.match_cond(&c_v, depth + 1)?;
                    let a = self.match_val(&a_v, depth + 1)?;
                    let b = self.match_val(&b_v, depth + 1)?;
                    GroupExpr::Select { cond, a, b }
                }
                _ => return None,
            };
            let id = self.exprs.len();
            self.exprs.push(expr);
            self.memo.insert(vals, id);
            Some(id)
        }

        fn match_cond(&mut self, raw: &TupleVals, depth: u32) -> Option<usize> {
            if depth > 32 || raw.len() != self.g {
                return None;
            }
            let vals: TupleVals = raw.iter().map(|&v| self.f.resolve(v)).collect();
            if let Some(&id) = self.cond_memo.get(&vals) {
                return Some(id);
            }
            let mut insts: SmallVec<[Inst; 4]> = SmallVec::new();
            for &v in &vals {
                let ValueDef::Result(i, 0) = self.f.value_def(v) else { return None };
                if !self.an.in_loop.contains_key(&i) {
                    return None;
                }
                insts.push(i);
            }
            let expr = match *self.f.inst(insts[0]) {
                InstData::Icmp { cc, args: [x0, _] } => {
                    let ot = self.f.value_type(x0);
                    if ot.bits() != self.w {
                        return None;
                    }
                    let shape = Analyzer::shape(ot)?;
                    let mut lhs_v = TupleVals::new();
                    let mut rhs_v = TupleVals::new();
                    for &ci in &insts {
                        let InstData::Icmp { cc: cc1, args: [x, y] } = *self.f.inst(ci) else { return None };
                        if cc1 != cc || self.f.value_type(x) != ot {
                            return None;
                        }
                        lhs_v.push(x);
                        rhs_v.push(y);
                    }
                    let lhs = self.match_val(&lhs_v, depth + 1)?;
                    let rhs = self.match_val(&rhs_v, depth + 1)?;
                    GroupExpr::Icmp { cc, shape, lhs, rhs }
                }
                InstData::Fcmp { cc, args: [x0, _] } => {
                    let ot = self.f.value_type(x0);
                    if ot.bits() != self.w {
                        return None;
                    }
                    let shape = Analyzer::shape(ot)?;
                    let mut lhs_v = TupleVals::new();
                    let mut rhs_v = TupleVals::new();
                    for &ci in &insts {
                        let InstData::Fcmp { cc: cc1, args: [x, y] } = *self.f.inst(ci) else { return None };
                        if cc1 != cc || self.f.value_type(x) != ot {
                            return None;
                        }
                        lhs_v.push(x);
                        rhs_v.push(y);
                    }
                    let lhs = self.match_val(&lhs_v, depth + 1)?;
                    let rhs = self.match_val(&rhs_v, depth + 1)?;
                    GroupExpr::Fcmp { cc, shape, lhs, rhs }
                }
                _ => return None,
            };
            let id = self.exprs.len();
            self.exprs.push(expr);
            self.cond_memo.insert(vals, id);
            Some(id)
        }
    }

    let mut matcher = Matcher {
        f,
        an: &mut an,
        w,
        g: g_usize,
        b,
        stride,
        exprs: Vec::new(),
        memo: FxHashMap::default(),
        cond_memo: FxHashMap::default(),
        load_groups: Vec::new(),
    };
    let mut gstores: Vec<GroupStore> = Vec::with_capacity(store_groups.len());
    for (sinsts, _, vals) in &store_groups {
        let val = matcher.match_val(vals, 0)?;
        let &InstData::Store { flags, .. } = f.inst(sinsts[0]) else { unreachable!() };
        let flags = sinsts[1..].iter().fold(flags, |common, &i| {
            let &InstData::Store { flags, .. } = f.inst(i) else { unreachable!() };
            common.common(flags)
        });
        gstores.push(GroupStore { inst0: sinsts[0], flags, val });
    }
    let exprs = matcher.exprs;
    let load_groups = matcher.load_groups;

    // Side guards (same as unit-stride).
    let mut guards: Vec<(SideGuard, u32)> = Vec::with_capacity(sides.len());
    for &(t, next) in &sides {
        guards.push((side_guard(f, &mut an, t, next)?, 0));
    }
    let mut seen = FxHashMap::default();
    let guard_values = guards.iter().flat_map(|(g, _)| match *g {
        SideGuard::Truth { v, .. } | SideGuard::Cases { v, .. } => [v, v],
        SideGuard::Range { x, l, .. } => [x, l.unwrap_or(x)],
        SideGuard::TailUle { lo, hi } => [lo, hi],
    });
    if !guard_values.into_iter().all(|v| speculatable(f, &after_h, v, &mut seen)) {
        return None;
    }

    let ParamKind::Ind { step } = params[iv] else { unreachable!() };
    let const_t = constant_trip_count(f, &entries, iv, step, bound, cc);
    let vec_bits = if target.avx2
        && avx2_v256_grouped_ok(&exprs, w)
        && const_t.is_none_or(|t| t >= ((256 / w) / g) as u64)
    {
        256
    } else if g <= 128 / w {
        128
    } else {
        return None;
    };
    let exprs: Vec<GroupExpr> = if vec_bits == 256 {
        exprs
            .into_iter()
            .map(|e| match e {
                GroupExpr::Binary { op, shape, lhs, rhs } => GroupExpr::Binary { op, shape: shape.wider().unwrap(), lhs, rhs },
                GroupExpr::Unary { op, shape, arg } => GroupExpr::Unary { op, shape: shape.wider().unwrap(), arg },
                GroupExpr::Icmp { cc, shape, lhs, rhs } => GroupExpr::Icmp { cc, shape: shape.wider().unwrap(), lhs, rhs },
                GroupExpr::Fcmp { cc, shape, lhs, rhs } => GroupExpr::Fcmp { cc, shape: shape.wider().unwrap(), lhs, rhs },
                other => other,
            })
            .collect()
    } else {
        exprs
    };
    let vec_bytes = vec_bits / 8;
    let mut uf = if vec_bits == 256 {
        if exprs.len() <= 12 { 2 } else { 1 }
    } else if exprs.len() <= MAX_VEC_FOR_UF2 {
        2
    } else {
        1
    };
    if vec_bits == 256
        && let Some(t) = const_t
    {
        let vf = (vec_bits / w) / g;
        while uf > 1 && (vf as u64) * (uf as u64) > t {
            uf /= 2;
        }
    }
    // The second vector part of a grouped access is at `offset + vec_bytes`.
    let last = vec_bytes as i32 * (uf as i32 - 1);
    let group_insts = store_groups.iter().map(|(s, _, _)| s[0]).chain(load_groups.iter().map(|l| l[0]));
    for i in group_insts {
        let offset = match *f.inst(i) {
            InstData::Load { offset, .. } | InstData::Store { offset, .. } => offset,
            _ => unreachable!(),
        };
        offset.checked_add(last)?;
    }
    let min_len = vec_bytes as u64 * uf as u64;
    let entry_args: Option<SmallVec<[Value; 8]>> = match entries[..] {
        [(t, e)] => Some(f.list(edge(f, t, e as usize).args).iter().map(|&v| f.resolve(v)).collect()),
        _ => None,
    };
    prune_dominated_guards(f, &mut guards, h, entry_args.as_deref());

    // Runtime & static overlap checks across grouped accesses.
    type GroupAccess = (Inst, bool, SmallVec<[Inst; 4]>, (Value, i32), crate::alias::Loc);
    let mut group_accesses: SmallVec<[GroupAccess; 8]> = SmallVec::new();
    for (sinsts, _, _) in &store_groups {
        let InstData::Store { addr, offset, .. } = *f.inst(sinsts[0]) else { unreachable!() };
        let addr = f.resolve(addr);
        group_accesses.push((sinsts[0], true, sinsts.clone(), (addr, offset), loc(f, addr, offset as i64, u64::MAX)));
    }
    for linsts in &load_groups {
        let InstData::Load { addr, offset, .. } = *f.inst(linsts[0]) else { unreachable!() };
        let addr = f.resolve(addr);
        group_accesses.push((linsts[0], false, linsts.clone(), (addr, offset), loc(f, addr, offset as i64, u64::MAX)));
    }

    let mut checks: Vec<(Inst, Inst)> = Vec::new();
    let mut alias: Option<(AliasInfo, Option<Vec<Root>>)> = None;
    for (si, (s, st, sinsts, sa, sl)) in group_accesses.iter().enumerate() {
        if !*st {
            continue;
        }
        for (ai, (a, ast, ainsts, aa, al)) in group_accesses.iter().enumerate() {
            if ai == si || (*ast && ai < si) {
                continue;
            }
            if let Some(diff) = const_addr_diff(f, sa.0, sa.1, aa.0, aa.1, entry_args.as_deref().map(|e| (h, e))) {
                if diff == 0 {
                    // Two store groups writing the same address, or a load reading
                    // a lane AFTER the store wrote it: reject.
                    if *ast {
                        return None;
                    }
                    for lane in 0..g_usize {
                        if pos_of[&ainsts[lane]] >= pos_of[&sinsts[lane]] {
                            return None;
                        }
                    }
                    continue;
                }
                if diff.unsigned_abs() < min_len {
                    return None;
                }
            }
            let distinct = match (sl.base, al.base) {
                (Base::Slot(x), Base::Slot(y)) => x != y,
                (Base::Sym(x), Base::Sym(y)) => x != y,
                (Base::Slot(_), Base::Sym(_)) | (Base::Sym(_), Base::Slot(_)) => true,
                _ => false,
            };
            let mut apart = || {
                let (alias, roots) = alias.get_or_insert_with(|| (AliasInfo::compute(f), noalias_roots(f, cfg)));
                [sl.base, al.base].iter().all(|b| match *b {
                    Base::Val(v) => roots.as_ref().is_some_and(|r| r[v.index()].proven()),
                    _ => true,
                }) && !alias.may_alias(sl, al)
            };
            if distinct || (!f.noalias_args.is_empty() && apart()) {
                continue;
            }
            checks.push((*s, *a));
            if checks.len() > MAX_CHECKS {
                return None;
            }
        }
    }
    for &(s, a) in &checks {
        for i in [s, a] {
            let (InstData::Load { addr, .. } | InstData::Store { addr, .. }) = *f.inst(i) else { unreachable!() };
            if !speculatable(f, &after_h, addr, &mut seen) {
                return None;
            }
        }
    }

    let kinds = an.kinds;
    let in_loop = an.in_loop;
    let widen = vec![None; params.len()];
    let plan = Plan {
        h,
        entries,
        params,
        iv,
        bound,
        cc,
        kinds,
        body,
        in_loop,
        checks,
        inv: Vec::new(),
        inv_checks: Vec::new(),
        vec_bits,
        w,
        group: g,
        uf,
        part_major: false,
        rev: Vec::new(),
        stride2_pairs: Vec::new(),
        stride2_map: FxHashMap::default(),
        stride2_store_pairs: Vec::new(),
        stride2_store_map: FxHashMap::default(),
        strided: StridedLoads::default(),
        triple: None,
        guards,
        narrow: None,
        grouped: Some(GroupPlan { exprs, stores: gstores }),
        exit: None,
        widen,
        psadbw_widen: false,
        x86_64: false,
        aarch64: target.aarch64,
        dot_sad: false,
    };
    if f.ptr_32 && !wasm_plan_ok(f, &plan) {
        return None;
    }
    Some(plan)
}

// ---------------------------------------------------------------- transform

struct Emitter<'p> {
    plan: &'p Plan,
    /// Parts of this vector loop (the plan's, or 1 in the loop after a wide one).
    uf: u32,
    /// Header params' values in the guard block.
    gparams: Vec<Value>,
    /// Vector loop params for inductions (by header param index).
    vparams: Vec<Value>,
    g_insts: Vec<Inst>,
    vph_insts: Vec<Inst>,
    vb_insts: Vec<Inst>,
    /// Scalar clones: in the guard block, in the vector loop.
    uni_g: FxHashMap<Value, Value>,
    uni_v: FxHashMap<Value, Value>,
    /// The guard's values of the plan's [`InvLoad`]s.
    inv: FxHashMap<Value, Value>,
    /// Hoisted scalars and splats (vector preheader).
    uni_h: FxHashMap<Value, Value>,
    splat_h: FxHashMap<Value, Value>,
    /// Per-part vector values.
    vecs: FxHashMap<Value, [Value; MAX_UF]>,
    /// Cached `(even, odd)` per-part vectors for each [`Stride2Pair`].
    stride2_vecs: FxHashMap<usize, ([Value; MAX_UF], [Value; MAX_UF])>,
    /// Cached per-part vectors of the fields of each [`StridedGroup`].
    strided_vecs: FxHashMap<usize, [[Value; MAX_UF]; 4]>,
    /// Cached `Kind::Mask` -> `i8` 0/1 vector conversions, by `(mask_val, part)`.
    mask_as_bool: FxHashMap<(Value, u32), Value>,
    /// 128-bit constants of the vector preheader, by their bits.
    vconsts: FxHashMap<u128, Value>,
    /// 256-bit constants of the vector preheader, by `(lo, hi)`.
    vconsts256: FxHashMap<(u128, u128), Value>,
    /// Lane-step constants `[0, s, 2s, ..] + part offset`, by (stride bits, ty, part).
    steps: FxHashMap<(i64, Type, u32), Value>,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Ctx {
    Guard,
    Hoist,
    Body,
}

fn push(f: &mut Function, out: &mut Vec<Inst>, d: InstData, ty: Type) -> Value {
    let (i, v) = make1(f, d, ty);
    out.push(i);
    v
}

fn konst(f: &mut Function, out: &mut Vec<Inst>, ty: Type, bits: u128) -> Value {
    let (i, v) = make_const(f, ty, bits).expect("scalar constant");
    out.push(i);
    v
}

/// The bytes of a two-input [`InstData::Shuffle`] that moves whole lanes:
/// lanes `0..N` are the first input's, `N..2 * N` the second's.
fn lane_shuffle<const N: usize>(lanes: [u8; N]) -> [u8; 16] {
    let wb = 16 / N;
    std::array::from_fn(|b| lanes[b / wb] * wb as u8 + (b % wb) as u8)
}

impl Emitter<'_> {
    fn out(&mut self, cx: Ctx) -> &mut Vec<Inst> {
        match cx {
            Ctx::Guard => &mut self.g_insts,
            Ctx::Hoist => &mut self.vph_insts,
            Ctx::Body => &mut self.vb_insts,
        }
    }

    /// Scalar value of `v` (lane 0 in the vector loop) in context `cx`.
    fn uni(&mut self, f: &mut Function, v: Value, cx: Ctx) -> Value {
        let v = f.resolve(v);
        let kind = self.plan.kinds.get(&v).copied();
        let h = self.plan.h;
        match f.values[v.index()].def {
            ValueDef::Param(b, i) if b == h => {
                let i = i as usize;
                return match (cx, self.plan.params[i]) {
                    (Ctx::Guard, _) | (_, ParamKind::Same) => self.gparams[i],
                    (Ctx::Body, ParamKind::Ind { .. }) => self.vparams[i],
                    _ => unreachable!("induction param needed outside the vector loop"),
                };
            }
            ValueDef::Result(i, _) if self.plan.in_loop.contains_key(&i) => {
                // In-loop instruction: clone below.
            }
            _ => return v,
        }
        if let Some(&r) = self.inv.get(&v) {
            return r;
        }
        // Hoistable values go to the vector preheader when needed in the body.
        let hoist = matches!(kind, Some(Kind::Uni { hoist: true, .. }));
        let cx = if cx == Ctx::Body && hoist { Ctx::Hoist } else { cx };
        let memo = match cx {
            Ctx::Guard => &self.uni_g,
            Ctx::Hoist => &self.uni_h,
            Ctx::Body => &self.uni_v,
        };
        if let Some(&r) = memo.get(&v) {
            return r;
        }
        let ValueDef::Result(i, r) = f.value_def(v) else { unreachable!() };
        let d = *f.inst(i);
        debug_assert!(!matches!(d, InstData::Load { .. }), "{v} is not a load of the guard");
        let args = f.inst_args(i);
        let mapped: SmallVec<[Value; 4]> = args.iter().map(|&a| self.uni(f, a, cx)).collect();
        // All results: the flag of an overflow check is its second result.
        let olds: SmallVec<[Value; 2]> = f.inst_results(i).collect();
        let tys: SmallVec<[Type; 2]> = olds.iter().map(|&o| f.value_type(o)).collect();
        let ni = f.make_inst(d, &tys);
        let mut k = 0;
        f.map_args(ni, |_| {
            k += 1;
            mapped[k - 1]
        });
        self.out(cx).push(ni);
        for (n, &o) in olds.iter().enumerate() {
            let nv = f.result(ni, n);
            match cx {
                Ctx::Guard => self.uni_g.insert(o, nv),
                Ctx::Hoist => self.uni_h.insert(o, nv),
                Ctx::Body => self.uni_v.insert(o, nv),
            };
        }
        f.result(ni, r as usize)
    }

    /// Makes the plan's [`InvLoad`]s of `stage` at the end of the guard so far.
    fn inv_loads(&mut self, f: &mut Function, stage: u32) {
        let plan = self.plan;
        for l in plan.inv.iter().filter(|l| l.stage == stage) {
            let InstData::Load { ty, flags, addr, offset } = *f.inst(l.inst) else { unreachable!() };
            let old = f.first_result(l.inst);
            let addr = self.uni(f, addr, Ctx::Guard);
            let v = push(f, &mut self.g_insts, InstData::Load { ty, flags, addr, offset }, ty);
            self.inv.insert(old, v);
        }
    }

    /// Vector value of `v` for part `u` (in the vector loop).
    fn vec(&mut self, f: &mut Function, v: Value, u: u32) -> Value {
        let v = f.resolve(v);
        if let Some(p) = self.vecs.get(&v) {
            let raw = p[u as usize];
            if let Some(&Kind::Mask(mw)) = self.plan.kinds.get(&v) {
                if let Some(&b) = self.mask_as_bool.get(&(v, u)) {
                    return b;
                }
                let cmp_ty = Type::int(mw).unwrap();
                let b = self.emit_mask_as_bool(f, raw, cmp_ty, Type::I8);
                self.mask_as_bool.insert((v, u), b);
                return b;
            }
            return raw;
        }
        let ty = f.value_type(v);
        let shape = self.plan.shape_for(ty);
        let vty = shape.vec_type();
        let (stride, hoist) = match self.plan.kinds.get(&v) {
            Some(&Kind::Uni { stride, hoist }) => (stride, hoist),
            None => (0, true),
            Some(k) => unreachable!("vector value {v} not emitted ({k:?})"),
        };
        if stride == 0 && hoist {
            if let Some(&s) = self.splat_h.get(&v) {
                return s;
            }
            let s = if let Some((_, bits)) = const_of(f, v) {
                self.vsplat_const(f, shape, bits)
            } else {
                let x = self.uni(f, v, Ctx::Hoist);
                push(f, &mut self.vph_insts, InstData::Splat { shape, arg: x }, vty)
            };
            self.splat_h.insert(v, s);
            return s;
        }
        // Lane k of part u = lane0 + (u * VF + k) * stride.
        let x = self.uni(f, v, Ctx::Body);
        let s = push(f, &mut self.vb_insts, InstData::Splat { shape, arg: x }, vty);
        if stride == 0 {
            return s;
        }
        let vf = self.plan.vf();
        let key = (stride, ty, u);
        let st = match self.steps.get(&key) {
            Some(&c) => c,
            None => {
                let half = shape.half();
                let half_lanes = half.lanes();
                let mut lo = 0u128;
                let mut hi = 0u128;
                for k in 0..vf {
                    let lane = (stride as i128).wrapping_mul((u * vf + k) as i128) as u128;
                    if k < half_lanes {
                        lo = crate::fold::set_lane(half, lo, k, lane);
                    } else {
                        hi = crate::fold::set_lane(half, hi, k - half_lanes, lane);
                    }
                }
                let c = self.vconst_of(f, vty, lo, hi);
                self.steps.insert(key, c);
                c
            }
        };
        push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Iadd, shape, args: [s, st] }, vty)
    }

    /// A 128-bit constant of the vector preheader.
    fn vconst(&mut self, f: &mut Function, bits: u128) -> Value {
        if let Some(&c) = self.vconsts.get(&bits) {
            return c;
        }
        let (i, c) = make_vconst(f, bits);
        self.vph_insts.push(i);
        self.vconsts.insert(bits, c);
        c
    }

    /// A 128-bit or 256-bit constant of the vector preheader.
    fn vconst_of(&mut self, f: &mut Function, vty: Type, lo: u128, hi: u128) -> Value {
        if vty == Type::V128 {
            return self.vconst(f, lo);
        }
        if let Some(&c) = self.vconsts256.get(&(lo, hi)) {
            return c;
        }
        let vlo = self.vconst(f, lo);
        let vhi = self.vconst(f, hi);
        let c = push(f, &mut self.vph_insts, InstData::VConcat { args: [vlo, vhi] }, Type::V256);
        self.vconsts256.insert((lo, hi), c);
        c
    }

    /// Constant vector of `shape` with every lane set to `lane_bits`.
    fn vsplat_const(&mut self, f: &mut Function, shape: VecShape, lane_bits: u128) -> Value {
        let lo = crate::fold::vsplat(shape.half(), lane_bits);
        self.vconst_of(f, shape.vec_type(), lo, lo)
    }

    /// Loads `count` contiguous elements of type `ty` (`count * ty.bits()` in
    /// `{16, 32, 64, 128, 256, 512}`) without reading past the accessed range.
    fn emit_load_lanes(&mut self, f: &mut Function, ty: Type, flags: MemFlags, addr: Value, offset: i32, count: u32) -> Value {
        match count * ty.bits() {
            512 => push(f, &mut self.vb_insts, InstData::Load { ty: Type::V512, flags, addr, offset }, Type::V512),
            256 => push(f, &mut self.vb_insts, InstData::Load { ty: Type::V256, flags, addr, offset }, Type::V256),
            128 => push(f, &mut self.vb_insts, InstData::Load { ty: Type::V128, flags, addr, offset }, Type::V128),
            64 => {
                let x = push(f, &mut self.vb_insts, InstData::Load { ty: Type::I64, flags, addr, offset }, Type::I64);
                let z = self.vconst(f, 0);
                push(f, &mut self.vb_insts, InstData::InsertLane { shape: VecShape::I64x2, lane: 0, args: [z, x] }, Type::V128)
            }
            32 => {
                let x = push(f, &mut self.vb_insts, InstData::Load { ty: Type::I32, flags, addr, offset }, Type::I32);
                let z = self.vconst(f, 0);
                push(f, &mut self.vb_insts, InstData::InsertLane { shape: VecShape::I32x4, lane: 0, args: [z, x] }, Type::V128)
            }
            16 => {
                let x = push(f, &mut self.vb_insts, InstData::Load { ty: Type::I16, flags, addr, offset }, Type::I16);
                let z = self.vconst(f, 0);
                push(f, &mut self.vb_insts, InstData::InsertLane { shape: VecShape::I16x8, lane: 0, args: [z, x] }, Type::V128)
            }
            bits => unreachable!("unexpected load lane width {bits}"),
        }
    }

    /// Stores `bits` bits (`{16, 32, 64, 128, 256}`) of `v` without writing
    /// past the accessed range.
    fn emit_store_lanes(&mut self, f: &mut Function, flags: MemFlags, v: Value, addr: Value, offset: i32, bits: u32) {
        let val = match bits {
            256 | 128 => v,
            64 => push(f, &mut self.vb_insts, InstData::ExtractLane { shape: VecShape::I64x2, lane: 0, arg: v }, Type::I64),
            32 => push(f, &mut self.vb_insts, InstData::ExtractLane { shape: VecShape::I32x4, lane: 0, arg: v }, Type::I32),
            16 => push(f, &mut self.vb_insts, InstData::ExtractLane { shape: VecShape::I16x8, lane: 0, arg: v }, Type::I16),
            bits => unreachable!("unexpected store lane width {bits}"),
        };
        let si = f.make_inst(InstData::Store { flags, value: val, addr, offset }, &[]);
        self.vb_insts.push(si);
    }

    /// Widens `lanes` of width `from_b` bytes inside `v128` into a `V128` of
    /// lanes of type `to` (`lanes.len() * to.bytes() <= 16`).
    fn emit_widen_128_chunk(
        &mut self,
        f: &mut Function,
        v128: Value,
        lanes: std::ops::Range<u32>,
        from_b: u32,
        to: Type,
        signed: bool,
    ) -> Value {
        let to_b = to.bytes();
        let zero = self.vconst(f, 0);
        if !signed {
            let mut idx = [16u8; 16];
            for (k, lane) in lanes.enumerate() {
                for b in 0..from_b {
                    idx[(k as u32 * to_b + b) as usize] = (lane * from_b + b) as u8;
                }
            }
            return push(f, &mut self.vb_insts, InstData::Shuffle { args: [v128, zero], idx }, Type::V128);
        }
        let to_shape = VecShape::from_lane(to).unwrap();
        if to.bits() <= 32 && !f.ptr_32 {
            // Place each narrow lane at the MSB bytes of its destination lane, then arithmetic shift right.
            let mut idx = [16u8; 16];
            let hi_off = to_b - from_b;
            for (k, lane) in lanes.enumerate() {
                for b in 0..from_b {
                    idx[(k as u32 * to_b + hi_off + b) as usize] = (lane * from_b + b) as u8;
                }
            }
            let shifted = push(f, &mut self.vb_insts, InstData::Shuffle { args: [v128, zero], idx }, Type::V128);
            let amt = self.vconst(f, crate::fold::vsplat(to_shape, (to.bits() - from_b * 8) as u128));
            push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Sshr, shape: to_shape, args: [shifted, amt] }, Type::V128)
        } else {
            // Sign-extend without 64-bit arithmetic right shift or wasm32 shifts:
            // `(zext(x) ^ sign_bit) - sign_bit`.
            let uext = self.emit_widen_128_chunk(f, v128, lanes, from_b, to, false);
            let sign_bit = self.vconst(f, crate::fold::vsplat(to_shape, 1u128 << (from_b * 8 - 1)));
            let flipped = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Bxor, shape: to_shape, args: [uext, sign_bit] }, Type::V128);
            push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Isub, shape: to_shape, args: [flipped, sign_bit] }, Type::V128)
        }
    }

    /// Widens `self.plan.vf()` integer lanes from `from` to `to` (`from.bits() < to.bits()`).
    fn emit_widen_int(&mut self, f: &mut Function, v: Value, from: Type, to: Type, signed: bool) -> Value {
        let vf = self.plan.vf();
        let from_b = from.bytes();
        if vf * to.bits() <= 128 {
            self.emit_widen_128_chunk(f, v, 0..vf, from_b, to, signed)
        } else {
            let half = vf / 2;
            let lo = self.emit_widen_128_chunk(f, v, 0..half, from_b, to, signed);
            let hi = self.emit_widen_128_chunk(f, v, half..vf, from_b, to, signed);
            push(f, &mut self.vb_insts, InstData::VConcat { args: [lo, hi] }, Type::V256)
        }
    }

    /// Narrows `self.plan.vf()` integer lanes from `from` to `to` (`to.bits() < from.bits()`).
    fn emit_trunc_int(&mut self, f: &mut Function, v: Value, from: Type, to: Type) -> Value {
        let vf = self.plan.vf();
        let from_b = from.bytes();
        let to_b = to.bytes();
        if vf * from.bits() <= 128 {
            let zero = self.vconst(f, 0);
            let mut idx = [16u8; 16];
            for k in 0..vf {
                for b in 0..to_b {
                    idx[(k * to_b + b) as usize] = (k * from_b + b) as u8;
                }
            }
            push(f, &mut self.vb_insts, InstData::Shuffle { args: [v, zero], idx }, Type::V128)
        } else {
            let lo = push(f, &mut self.vb_insts, InstData::VHalf { hi: false, arg: v }, Type::V128);
            let hi = push(f, &mut self.vb_insts, InstData::VHalf { hi: true, arg: v }, Type::V128);
            let half = vf / 2;
            let mut idx = [0u8; 16];
            for k in 0..half {
                for b in 0..to_b {
                    idx[(k * to_b + b) as usize] = (k * from_b + b) as u8;
                    idx[((half + k) * to_b + b) as usize] = (16 + k * from_b + b) as u8;
                }
            }
            push(f, &mut self.vb_insts, InstData::Shuffle { args: [lo, hi], idx }, Type::V128)
        }
    }

    /// Resizes `self.plan.vf()` integer lanes from `from` to `to`.
    fn emit_resize_int(&mut self, f: &mut Function, v: Value, from: Type, to: Type, signed: bool) -> Value {
        match from.bits().cmp(&to.bits()) {
            std::cmp::Ordering::Equal => v,
            std::cmp::Ordering::Less => self.emit_widen_int(f, v, from, to, signed),
            std::cmp::Ordering::Greater => self.emit_trunc_int(f, v, from, to),
        }
    }

    /// Converts a `Kind::Mask` (0 or -1 lanes at width `cmp_ty.bits()`) to 0/1 lanes of `dst_ty`.
    fn emit_mask_as_bool(&mut self, f: &mut Function, m: Value, cmp_ty: Type, dst_ty: Type) -> Value {
        let cmp_int = Type::int(cmp_ty.bits()).unwrap();
        let cmp_shape = self.plan.shape_for(cmp_int);
        let ones = self.vsplat_const(f, cmp_shape, 1);
        let b01 = push(
            f,
            &mut self.vb_insts,
            InstData::VBinary { op: BinaryOp::Band, shape: cmp_shape, args: [m, ones] },
            cmp_shape.vec_type(),
        );
        self.emit_resize_int(f, b01, cmp_int, dst_ty, false)
    }

    /// Produces an all-0s/all-1s lane mask matching `dst_ty`'s lane width for `Select { cond, .. }`.
    fn emit_mask_for_select(&mut self, f: &mut Function, cond: Value, dst_ty: Type, u: u32) -> Value {
        let cond = f.resolve(cond);
        let dst_int = Type::int(dst_ty.bits()).unwrap();
        if let Some(&Kind::Mask(mw)) = self.plan.kinds.get(&cond) {
            let m = self.vecs[&cond][u as usize];
            let cmp_int = Type::int(mw).unwrap();
            self.emit_resize_int(f, m, cmp_int, dst_int, true)
        } else {
            let vc = self.vec(f, cond, u);
            let ct = f.value_type(cond);
            let cshape = self.plan.shape_for(ct);
            let zero = self.vsplat_const(f, cshape, 0);
            let m = push(
                f,
                &mut self.vb_insts,
                InstData::VIcmp { cc: IntCC::Ne, shape: cshape, args: [vc, zero] },
                cshape.vec_type(),
            );
            self.emit_resize_int(f, m, ct, dst_int, true)
        }
    }

    /// Emits and caches the shared deinterleaved `(even, odd)` vectors for `Stride2Pair` `pair_idx`.
    fn emit_stride2_pair(&mut self, f: &mut Function, pair_idx: usize, range: std::ops::Range<u32>) -> ([Value; MAX_UF], [Value; MAX_UF]) {
        if let Some(&cached) = self.stride2_vecs.get(&pair_idx) {
            return cached;
        }
        let pair = &self.plan.stride2_pairs[pair_idx];
        let InstData::Load { ty: lt, addr, offset, .. } = *f.inst(pair.even) else { unreachable!() };
        let flags = pair.flags.widened();
        let a = self.uni(f, addr, Ctx::Body);
        let vf = self.plan.vf();
        let lb = lt.bytes();
        let load_bits = 2 * vf * lt.bits();
        let load_bytes = (load_bits / 8) as i32;
        let mut evens = [Value::INVALID; MAX_UF];
        let mut odds = [Value::INVALID; MAX_UF];
        for u in range {
            let base_off = offset + load_bytes * u as i32;
            let (ev, od) = if load_bits <= 128 {
                let raw = self.emit_load_lanes(f, lt, flags, a, base_off, 2 * vf);
                let zero = self.vconst(f, 0);
                let mut idx_e = [16u8; 16];
                let mut idx_o = [16u8; 16];
                for k in 0..vf {
                    for b in 0..lb {
                        idx_e[(k * lb + b) as usize] = (2 * k * lb + b) as u8;
                        idx_o[(k * lb + b) as usize] = ((2 * k + 1) * lb + b) as u8;
                    }
                }
                let ev = push(f, &mut self.vb_insts, InstData::Shuffle { args: [raw, zero], idx: idx_e }, Type::V128);
                let od = push(f, &mut self.vb_insts, InstData::Shuffle { args: [raw, zero], idx: idx_o }, Type::V128);
                (ev, od)
            } else if load_bits == 256 {
                let raw0 = push(f, &mut self.vb_insts, InstData::Load { ty: Type::V128, flags, addr: a, offset: base_off }, Type::V128);
                let raw1 = push(f, &mut self.vb_insts, InstData::Load { ty: Type::V128, flags, addr: a, offset: base_off + 16 }, Type::V128);
                let half = vf / 2;
                let mut idx_e = [0u8; 16];
                let mut idx_o = [0u8; 16];
                for k in 0..half {
                    for b in 0..lb {
                        idx_e[(k * lb + b) as usize] = (2 * k * lb + b) as u8;
                        idx_e[((half + k) * lb + b) as usize] = (16 + 2 * k * lb + b) as u8;
                        idx_o[(k * lb + b) as usize] = ((2 * k + 1) * lb + b) as u8;
                        idx_o[((half + k) * lb + b) as usize] = (16 + (2 * k + 1) * lb + b) as u8;
                    }
                }
                let ev = push(f, &mut self.vb_insts, InstData::Shuffle { args: [raw0, raw1], idx: idx_e }, Type::V128);
                let od = push(f, &mut self.vb_insts, InstData::Shuffle { args: [raw0, raw1], idx: idx_o }, Type::V128);
                (ev, od)
            } else {
                // 512 bits loaded as two v256 loads (4 x 128-bit chunks -> two v256 deinterleaved results).
                let v0 = push(f, &mut self.vb_insts, InstData::Load { ty: Type::V256, flags, addr: a, offset: base_off }, Type::V256);
                let v1 = push(f, &mut self.vb_insts, InstData::Load { ty: Type::V256, flags, addr: a, offset: base_off + 32 }, Type::V256);
                let q0 = push(f, &mut self.vb_insts, InstData::VHalf { hi: false, arg: v0 }, Type::V128);
                let q1 = push(f, &mut self.vb_insts, InstData::VHalf { hi: true, arg: v0 }, Type::V128);
                let q2 = push(f, &mut self.vb_insts, InstData::VHalf { hi: false, arg: v1 }, Type::V128);
                let q3 = push(f, &mut self.vb_insts, InstData::VHalf { hi: true, arg: v1 }, Type::V128);
                let quarter = vf / 4;
                let mut idx_e = [0u8; 16];
                let mut idx_o = [0u8; 16];
                for k in 0..quarter {
                    for b in 0..lb {
                        idx_e[(k * lb + b) as usize] = (2 * k * lb + b) as u8;
                        idx_e[((quarter + k) * lb + b) as usize] = (16 + 2 * k * lb + b) as u8;
                        idx_o[(k * lb + b) as usize] = ((2 * k + 1) * lb + b) as u8;
                        idx_o[((quarter + k) * lb + b) as usize] = (16 + (2 * k + 1) * lb + b) as u8;
                    }
                }
                let ev_lo = push(f, &mut self.vb_insts, InstData::Shuffle { args: [q0, q1], idx: idx_e }, Type::V128);
                let ev_hi = push(f, &mut self.vb_insts, InstData::Shuffle { args: [q2, q3], idx: idx_e }, Type::V128);
                let ev = push(f, &mut self.vb_insts, InstData::VConcat { args: [ev_lo, ev_hi] }, Type::V256);
                let od_lo = push(f, &mut self.vb_insts, InstData::Shuffle { args: [q0, q1], idx: idx_o }, Type::V128);
                let od_hi = push(f, &mut self.vb_insts, InstData::Shuffle { args: [q2, q3], idx: idx_o }, Type::V128);
                let od = push(f, &mut self.vb_insts, InstData::VConcat { args: [od_lo, od_hi] }, Type::V256);
                (ev, od)
            };
            evens[u as usize] = ev;
            odds[u as usize] = od;
        }
        self.stride2_vecs.insert(pair_idx, (evens, odds));
        (evens, odds)
    }

    /// Emits and caches the vectors of the fields read by [`StridedGroup`] `g`.
    fn emit_strided_group(&mut self, f: &mut Function, g: usize, range: std::ops::Range<u32>) -> [[Value; MAX_UF]; 4] {
        if let Some(&cached) = self.strided_vecs.get(&g) {
            return cached;
        }
        let group = &self.plan.strided.groups[g];
        let InstData::Load { addr, offset, .. } = *f.inst(group.base) else { unreachable!() };
        let a = self.uni(f, addr, Ctx::Body);
        let wide = self.plan.vec_bits == 256;
        let part_bytes = (group.factor * self.plan.vec_bytes()) as i32;
        let mut fields = [[Value::INVALID; MAX_UF]; 4];
        for u in range {
            let offset = offset + part_bytes * u as i32;
            let lo = self.deinterleave(f, group, a, offset);
            let hi = if wide { self.deinterleave(f, group, a, offset + part_bytes / 2) } else { lo };
            for k in (0..4).filter(|&k| group.uses(k as u32)) {
                fields[k][u as usize] = if wide {
                    push(f, &mut self.vb_insts, InstData::VConcat { args: [lo[k], hi[k]] }, Type::V256)
                } else {
                    lo[k]
                };
            }
        }
        self.strided_vecs.insert(g, fields);
        fields
    }

    /// The fields `group` reads, of the `128 / W` records at `a + offset`.
    fn deinterleave(&mut self, f: &mut Function, group: &StridedGroup, a: Value, offset: i32) -> [Value; 4] {
        let lanes = 128 / self.plan.w;
        let used = |k: usize| group.uses(k as u32);
        let vectors = group.vectors(lanes);
        let mut q = [Value::INVALID; 4];
        for (n, q) in q.iter_mut().enumerate().filter(|(n, _)| vectors >> n & 1 != 0) {
            let load = InstData::Load { ty: Type::V128, flags: group.flags.widened(), addr: a, offset: offset + 16 * n as i32 };
            *q = push(f, &mut self.vb_insts, load, Type::V128);
        }
        let mut sh = |args: [Value; 2], idx: [u8; 16]| push(f, &mut self.vb_insts, InstData::Shuffle { args, idx }, Type::V128);
        let mut out = [Value::INVALID; 4];
        if lanes == 2 {
            for k in (0..4).filter(|&k| used(k)) {
                let [(q0, l0), (q1, l1)] = group.pair(k as u32);
                out[k] = sh([q[q0 as usize], q[q1 as usize]], lane_shuffle([l0, 2 + l1]));
            }
        } else if group.factor == 3 && self.plan.x86_64 {
            // [x0 y0 z0 x1] [y1 z1 x2 y2] [z2 x3 y3 z3]: every step takes two
            // lanes of each input, as one `shufps` does.
            let xy = sh([q[1], q[2]], lane_shuffle([2, 3, 5, 6])); // [x2 y2 x3 y3]
            out[0] = sh([q[0], xy], lane_shuffle([0, 3, 4, 6]));
            if used(1) || used(2) {
                let yz = sh([q[0], q[1]], lane_shuffle([1, 2, 4, 5])); // [y0 z0 y1 z1]
                if used(1) {
                    out[1] = sh([yz, xy], lane_shuffle([0, 2, 5, 7]));
                }
                if used(2) {
                    out[2] = sh([yz, q[2]], lane_shuffle([1, 3, 4, 7]));
                }
            }
        } else if group.factor == 3 {
            // The same three vectors: put two lanes of a field into the one
            // that holds the others, one at a time (an AArch64 `ins` each),
            // then order them.
            const STEPS: [([usize; 3], [[u8; 4]; 3]); 3] = [
                ([0, 1, 2], [[0, 1, 6, 3], [0, 5, 2, 3], [0, 3, 2, 1]]),
                ([1, 0, 2], [[0, 5, 2, 3], [0, 1, 6, 3], [1, 0, 3, 2]]),
                ([2, 1, 0], [[0, 5, 2, 3], [0, 1, 6, 3], [2, 1, 0, 3]]),
            ];
            for k in (0..3).filter(|&k| used(k)) {
                let ([a, b, c], steps) = STEPS[k];
                let [s0, s1, s2] = steps.map(lane_shuffle);
                let t = sh([q[a], q[b]], s0);
                let t = sh([t, q[c]], s1);
                out[k] = sh([t, t], s2);
            }
        } else {
            // A 4x4 transpose, two fields at a time.
            for (first, zip) in [(0, [0, 4, 1, 5]), (2, [2, 6, 3, 7])] {
                if !used(first) && !used(first + 1) {
                    continue;
                }
                let t0 = sh([q[0], q[1]], lane_shuffle(zip));
                let t1 = sh([q[2], q[3]], lane_shuffle(zip));
                for (k, lanes) in [(first, [0, 1, 4, 5]), (first + 1, [2, 3, 6, 7])] {
                    if used(k) {
                        out[k] = sh([t0, t1], lane_shuffle(lanes));
                    }
                }
            }
        }
        out
    }

    /// Interleaves the even and odd lane vectors of `Stride2StorePair` `pair_idx`
    /// and emits contiguous `2 * VF`-element stores for each part in `range`.
    fn emit_stride2_store_pair(&mut self, f: &mut Function, pair_idx: usize, range: std::ops::Range<u32>) {
        let pair = &self.plan.stride2_store_pairs[pair_idx];
        let InstData::Store { value: val_e, addr, offset, .. } = *f.inst(pair.even) else { unreachable!() };
        let InstData::Store { value: val_o, .. } = *f.inst(pair.odd) else { unreachable!() };
        let ty = f.value_type(val_e);
        let flags = pair.flags.widened();
        let a = self.uni(f, addr, Ctx::Body);
        let vf = self.plan.vf();
        let lb = ty.bytes();
        let store_bits = 2 * vf * ty.bits();
        let store_bytes = (store_bits / 8) as i32;
        for u in range {
            let base_off = offset + store_bytes * u as i32;
            let ve = self.vec(f, val_e, u);
            let vo = self.vec(f, val_o, u);
            if store_bits <= 128 {
                // Fill the full 16-byte zip1 pattern so backends lower to a single
                // zip1/punpckl* even when `emit_store_lanes` writes only 32 or 64 bits.
                let pairs = 8 / lb;
                let mut idx = [0u8; 16];
                for k in 0..pairs {
                    for b in 0..lb {
                        idx[(2 * k * lb + b) as usize] = (k * lb + b) as u8;
                        idx[((2 * k + 1) * lb + b) as usize] = (16 + k * lb + b) as u8;
                    }
                }
                let interleaved = push(f, &mut self.vb_insts, InstData::Shuffle { args: [ve, vo], idx }, Type::V128);
                self.emit_store_lanes(f, flags, interleaved, a, base_off, store_bits);
            } else if store_bits == 256 {
                let half = vf / 2;
                let mut idx_lo = [0u8; 16];
                let mut idx_hi = [0u8; 16];
                for k in 0..half {
                    for b in 0..lb {
                        idx_lo[(2 * k * lb + b) as usize] = (k * lb + b) as u8;
                        idx_lo[((2 * k + 1) * lb + b) as usize] = (16 + k * lb + b) as u8;
                        idx_hi[(2 * k * lb + b) as usize] = ((half + k) * lb + b) as u8;
                        idx_hi[((2 * k + 1) * lb + b) as usize] = (16 + (half + k) * lb + b) as u8;
                    }
                }
                let lo = push(f, &mut self.vb_insts, InstData::Shuffle { args: [ve, vo], idx: idx_lo }, Type::V128);
                let hi = push(f, &mut self.vb_insts, InstData::Shuffle { args: [ve, vo], idx: idx_hi }, Type::V128);
                let s0 = f.make_inst(InstData::Store { flags, value: lo, addr: a, offset: base_off }, &[]);
                let s1 = f.make_inst(InstData::Store { flags, value: hi, addr: a, offset: base_off + 16 }, &[]);
                self.vb_insts.push(s0);
                self.vb_insts.push(s1);
            } else {
                // 512 bits stored as two v256 stores (two v256 inputs -> 4 x 128-bit zip halves).
                let ev_lo = push(f, &mut self.vb_insts, InstData::VHalf { hi: false, arg: ve }, Type::V128);
                let ev_hi = push(f, &mut self.vb_insts, InstData::VHalf { hi: true, arg: ve }, Type::V128);
                let od_lo = push(f, &mut self.vb_insts, InstData::VHalf { hi: false, arg: vo }, Type::V128);
                let od_hi = push(f, &mut self.vb_insts, InstData::VHalf { hi: true, arg: vo }, Type::V128);
                let quarter = vf / 4;
                let mut idx_lo = [0u8; 16];
                let mut idx_hi = [0u8; 16];
                for k in 0..quarter {
                    for b in 0..lb {
                        idx_lo[(2 * k * lb + b) as usize] = (k * lb + b) as u8;
                        idx_lo[((2 * k + 1) * lb + b) as usize] = (16 + k * lb + b) as u8;
                        idx_hi[(2 * k * lb + b) as usize] = ((quarter + k) * lb + b) as u8;
                        idx_hi[((2 * k + 1) * lb + b) as usize] = (16 + (quarter + k) * lb + b) as u8;
                    }
                }
                let q0 = push(f, &mut self.vb_insts, InstData::Shuffle { args: [ev_lo, od_lo], idx: idx_lo }, Type::V128);
                let q1 = push(f, &mut self.vb_insts, InstData::Shuffle { args: [ev_lo, od_lo], idx: idx_hi }, Type::V128);
                let q2 = push(f, &mut self.vb_insts, InstData::Shuffle { args: [ev_hi, od_hi], idx: idx_lo }, Type::V128);
                let q3 = push(f, &mut self.vb_insts, InstData::Shuffle { args: [ev_hi, od_hi], idx: idx_hi }, Type::V128);
                let w0 = push(f, &mut self.vb_insts, InstData::VConcat { args: [q0, q1] }, Type::V256);
                let w1 = push(f, &mut self.vb_insts, InstData::VConcat { args: [q2, q3] }, Type::V256);
                let s0 = f.make_inst(InstData::Store { flags, value: w0, addr: a, offset: base_off }, &[]);
                let s1 = f.make_inst(InstData::Store { flags, value: w1, addr: a, offset: base_off + 32 }, &[]);
                self.vb_insts.push(s0);
                self.vb_insts.push(s1);
            }
        }
    }

    /// Emits AArch64 32x32->64 widening product reduction (`umlal`/`smlal`), sharing extension when `a == b`.
    fn emit_product_chain(
        &mut self,
        f: &mut Function,
        a: Value,
        b: Value,
        signed: bool,
        u: u32,
        mut acc: Value,
    ) -> Value {
        let shape = VecShape::I64x2;
        let vty = shape.vec_type();
        let zero = self.vconst(f, 0);
        let same = f.resolve(a) == f.resolve(b);
        let extend = |em: &mut Self, f: &mut Function, src: Value, idx: [u8; 16]| -> Value {
            let va = em.vec(f, src, u);
            let widened = push(f, &mut em.vb_insts, InstData::Shuffle { args: [va, zero], idx }, vty);
            if signed {
                let by = em.vsplat_const(f, shape, 32);
                push(f, &mut em.vb_insts, InstData::VBinary { op: BinaryOp::Sshr, shape, args: [widened, by] }, vty)
            } else {
                widened
            }
        };
        let (lo_idx, hi_idx) = if signed {
            let lo = [16, 16, 16, 16, 0, 1, 2, 3, 16, 16, 16, 16, 4, 5, 6, 7];
            let hi = [16, 16, 16, 16, 8, 9, 10, 11, 16, 16, 16, 16, 12, 13, 14, 15];
            (lo, hi)
        } else {
            (VecShape::WIDEN_LOW_U32, VecShape::WIDEN_HIGH_U32)
        };
        for idx in [lo_idx, hi_idx] {
            let (x, y) = if same {
                let e = extend(self, f, a, idx);
                (e, e)
            } else {
                (extend(self, f, a, idx), extend(self, f, b, idx))
            };
            let prod = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Imul, shape, args: [x, y] }, vty);
            acc = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Iadd, shape, args: [acc, prod] }, vty);
        }
        acc
    }

    /// Signed `i16` squares widen before adding (adjacent squares can sum to 2^31); lowers to `SMULL`+`UADALP`.
    fn emit_word_square(&mut self, f: &mut Function, src: Value, u: u32, mut acc: Value) -> Value {
        let src = self.vec(f, src, u);
        let zero = self.vconst(f, 0);
        let words = VecShape::I32x4;
        let shift = self.vsplat_const(f, words, 16);
        for base in [0u8, 8] {
            let idx = std::array::from_fn(|b| {
                let b = b as u8;
                if b % 4 < 2 { 16 } else { base + (b / 4) * 2 + b % 4 - 2 }
            });
            let wide = push(f, &mut self.vb_insts, InstData::Shuffle { args: [src, zero], idx }, Type::V128);
            let signed = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Sshr, shape: words, args: [wide, shift] }, Type::V128);
            let prod = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Imul, shape: words, args: [signed, signed] }, Type::V128);
            let sum = self.widen_pairs(f, prod, Type::I32, Type::I64, false);
            acc = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Iadd, shape: VecShape::I64x2, args: [acc, sum] }, Type::V128);
        }
        acc
    }

    /// Pairwise widening sums (`2k` + `2k+1`) until lane type reaches `to` (exact, never wraps).
    fn widen_pairs(&mut self, f: &mut Function, mut v: Value, from: Type, to: Type, signed: bool) -> Value {
        let mut w = from.bits();
        let vbits = self.plan.vec_bits;
        while w < to.bits() {
            let shape = VecShape::with_lane(Type::int(2 * w).expect("lane type"), vbits).expect("lane type");
            let vty = shape.vec_type();
            let by = self.vsplat_const(f, shape, w as u128);
            if signed && w == 32 && self.plan.x86_64 {
                // No x86 `psraq`: flip bit 31, unsigned widen-add, and subtract 2 * 2^31 bias.
                let sign = self.vsplat_const(f, shape, 0x8000_0000_8000_0000);
                let low = self.vsplat_const(f, shape, 0xffff_ffff);
                let bias = self.vsplat_const(f, shape, 0x1_0000_0000);
                let out = &mut self.vb_insts;
                let mut op = |f: &mut Function, op, a, b| push(f, out, InstData::VBinary { op, shape, args: [a, b] }, vty);
                let flipped = op(f, BinaryOp::Bxor, v, sign);
                let even = op(f, BinaryOp::Band, flipped, low);
                let odd = op(f, BinaryOp::Ushr, flipped, by);
                let sum = op(f, BinaryOp::Iadd, even, odd);
                v = op(f, BinaryOp::Isub, sum, bias);
            } else {
                let low = (!signed).then(|| self.vsplat_const(f, shape, (1u128 << w) - 1));
                let out = &mut self.vb_insts;
                let mut op = |f: &mut Function, op, a, b| push(f, out, InstData::VBinary { op, shape, args: [a, b] }, vty);
                let (even, odd) = match low {
                    Some(low) => (op(f, BinaryOp::Band, v, low), op(f, BinaryOp::Ushr, v, by)),
                    None => {
                        let up = op(f, BinaryOp::Ishl, v, by);
                        (op(f, BinaryOp::Sshr, up, by), op(f, BinaryOp::Sshr, v, by))
                    }
                };
                v = op(f, BinaryOp::Iadd, even, odd);
            }
            w *= 2;
        }
        v
    }

    /// Sums `b[k]*(base + k*stride)` as `base*sum(b) + stride*sum(b?k:0)`; both fit `u8` for 16 lanes (<=120).
    fn masked_sum(&mut self, f: &mut Function, flags: Value, base: Value, stride: i64, part: u32) -> Value {
        let shape = VecShape::I8x16;
        let ty = f.value_type(base);
        let flags = self.vec(f, flags, part);
        let base = self.uni(f, base, Ctx::Body);
        let zero = self.vconst(f, 0);
        let lanes = (0..shape.lanes()).fold(0, |v, k| crate::fold::set_lane(shape, v, k, k.into()));
        let lanes = self.vconst(f, lanes);
        let out = &mut self.vb_insts;
        let mask = push(f, out, InstData::VBinary { op: BinaryOp::Isub, shape, args: [zero, flags] }, Type::V128);
        let offsets = push(f, out, InstData::VBinary { op: BinaryOp::Band, shape, args: [mask, lanes] }, Type::V128);
        let mut total = |f: &mut Function, arg| {
            let arg = push(f, out, InstData::VReduce { op: BinaryOp::Iadd, shape, arg }, Type::I8);
            push(f, out, InstData::Unary { op: UnaryOp::Uext, ty, arg }, ty)
        };
        let count = total(f, flags);
        let sum = total(f, offsets);
        let bias = konst(f, out, ty, u128::from(part * shape.lanes()).wrapping_mul(stride as u128));
        let step = konst(f, out, ty, stride as u128);
        let mut bin = |f: &mut Function, op, a, b| push(f, out, InstData::Binary { op, args: [a, b] }, ty);
        let start = bin(f, BinaryOp::Iadd, base, bias);
        let product = bin(f, BinaryOp::Imul, start, count);
        let delta = bin(f, BinaryOp::Imul, sum, step);
        let value = bin(f, BinaryOp::Iadd, product, delta);
        let shape = VecShape::from_lane(ty).unwrap();
        push(f, out, InstData::InsertLane { shape, lane: 0, args: [zero, value] }, Type::V128)
    }

    /// Gathers 16 bytes from three `v128` sources with `pick(lane) =
    /// (source, byte)`. The second shuffle fills the third source's slots.
    fn emit_three_source(
        &mut self,
        f: &mut Function,
        inputs: [Value; 3],
        pick: impl Fn(usize) -> (usize, usize),
    ) -> Value {
        let mut idx01 = [0u8; 16];
        let mut idx2 = std::array::from_fn(|i| i as u8);
        for lane in 0..16 {
            let (src, byte) = pick(lane);
            match src {
                0 => idx01[lane] = byte as u8,
                1 => idx01[lane] = (16 + byte) as u8,
                _ => idx2[lane] = (16 + byte) as u8,
            }
        }
        let ab = push(f, &mut self.vb_insts, InstData::Shuffle { args: [inputs[0], inputs[1]], idx: idx01 }, Type::V128);
        push(f, &mut self.vb_insts, InstData::Shuffle { args: [ab, inputs[2]], idx: idx2 }, Type::V128)
    }

    /// Emits the vector body of a complete three-stream byte split/merge.
    fn emit_triple_body(&mut self, f: &mut Function, tp: &TriplePlan) {
        let flags = tp.flags.widened();
        let uf = self.uf;
        debug_assert_eq!(uf, 1);
        let triple_addr = self.uni(f, tp.triple_addr, Ctx::Body);
        let planar_addr: [Value; 3] = std::array::from_fn(|p| self.uni(f, tp.planar[p].addr, Ctx::Body));
        for u in 0..uf {
            let triple_off = tp.triple_offset.checked_add(48 * u as i32).expect("triple offset overflow");
            let triple_off_16 = triple_off.checked_add(16).expect("triple offset overflow");
            let triple_off_32 = triple_off.checked_add(32).expect("triple offset overflow");
            if tp.split {
                let raw = [
                    push(f, &mut self.vb_insts, InstData::Load { ty: Type::V128, flags, addr: triple_addr, offset: triple_off }, Type::V128),
                    push(f, &mut self.vb_insts, InstData::Load { ty: Type::V128, flags, addr: triple_addr, offset: triple_off_16 }, Type::V128),
                    push(f, &mut self.vb_insts, InstData::Load { ty: Type::V128, flags, addr: triple_addr, offset: triple_off_32 }, Type::V128),
                ];
                for k in 0..3 {
                    let v = self.emit_three_source(f, raw, |lane| {
                        let g = 3 * lane + k;
                        (g / 16, g % 16)
                    });
                    let planar_off = tp.planar[k].offset.checked_add(16 * u as i32).expect("planar offset overflow");
                    let si = f.make_inst(
                        InstData::Store { flags, value: v, addr: planar_addr[k], offset: planar_off },
                        &[],
                    );
                    self.vb_insts.push(si);
                }
            } else {
                let inp: [Value; 3] = std::array::from_fn(|p| {
                    let planar_off = tp.planar[p].offset.checked_add(16 * u as i32).expect("planar offset overflow");
                    push(
                        f,
                        &mut self.vb_insts,
                        InstData::Load { ty: Type::V128, flags, addr: planar_addr[p], offset: planar_off },
                        Type::V128,
                    )
                });
                let triple_offs = [triple_off, triple_off_16, triple_off_32];
                for (c, &offset) in triple_offs.iter().enumerate() {
                    let v = self.emit_three_source(f, inp, |j| {
                        let g = 16 * c + j;
                        (g % 3, g / 3)
                    });
                    let si = f.make_inst(
                        InstData::Store { flags, value: v, addr: triple_addr, offset },
                        &[],
                    );
                    self.vb_insts.push(si);
                }
            }
        }
    }

    fn emit_body(&mut self, f: &mut Function, range: std::ops::Range<u32>) {
        for &i in &self.plan.body {
            match *f.inst(i) {
                InstData::Store { flags, value, addr, offset } => {
                    if let Some(&(pair_idx, _)) = self.plan.stride2_store_map.get(&i) {
                        if self.plan.stride2_store_pairs[pair_idx].emit_at == i {
                            self.emit_stride2_store_pair(f, pair_idx, range.clone());
                        }
                    } else {
                        let a = self.uni(f, addr, Ctx::Body);
                        let flags = flags.widened();
                        let ty = f.value_type(value);
                        let vf = self.plan.vf();
                        let step_bytes = (vf * ty.bytes()) as i32;
                        for u in range.clone() {
                            let v = self.vec(f, value, u);
                            self.emit_store_lanes(f, flags, v, a, offset + step_bytes * u as i32, vf * ty.bits());
                        }
                    }
                }
                _ => {
                    if f.num_results(i) == 1 {
                        let r = f.first_result(i);
                        if matches!(self.plan.kinds.get(&r), Some(Kind::Vec | Kind::Mask(_) | Kind::PackedDwords)) {
                            self.emit_vec_inst(f, i, range.clone());
                        }
                    }
                }
            }
        }
    }

    /// Emits the vector form of a body instruction classified `Vec`/`Mask`.
    fn emit_vec_inst(&mut self, f: &mut Function, i: Inst, range: std::ops::Range<u32>) {
        let r = f.first_result(i);
        let ty = f.value_type(r);
        let uf = self.uf;
        if let Some(&(pair_idx, is_odd)) = self.plan.stride2_map.get(&i) {
            let (evens, odds) = self.emit_stride2_pair(f, pair_idx, range);
            self.vecs.insert(r, if is_odd { odds } else { evens });
            return;
        }
        if let Some(&(g, field)) = self.plan.strided.map.get(&i) {
            let fields = self.emit_strided_group(f, g, range);
            self.vecs.insert(r, fields[field as usize]);
            return;
        }
        let mut parts = if range.start == 0 { [Value::INVALID; MAX_UF] } else { self.vecs[&r] };
        let d = *f.inst(i);
        let vf = self.plan.vf();
        for u in range {
            let nv = match d {
                InstData::Load { ty: lt, flags, addr, offset } => {
                    let a = self.uni(f, addr, Ctx::Body);
                    let flags = flags.widened();
                    if self.plan.kinds[&r] == Kind::PackedDwords {
                        if f.ptr_32 && uf == 2 {
                            if u == 0 {
                                push(f, &mut self.vb_insts, InstData::Load { ty: Type::V128, flags, addr: a, offset }, Type::V128)
                            } else {
                                parts[0]
                            }
                        } else {
                            let offset = offset + 8 * u as i32;
                            let chunk = push(f, &mut self.vb_insts, InstData::Load { ty: Type::I64, flags, addr: a, offset }, Type::I64);
                            push(f, &mut self.vb_insts, InstData::Splat { shape: VecShape::I64x2, arg: chunk }, Type::V128)
                        }
                    } else if self.plan.rev.contains(&i) {
                        // Lanes u*VF .. u*VF+VF-1 sit below lane 0, highest first.
                        let wb = lt.bytes() as i32;
                        let step_bytes = vf as i32 * wb;
                        let offset = offset - step_bytes * u as i32 - (step_bytes - wb);
                        if step_bytes == 32 {
                            let v = push(f, &mut self.vb_insts, InstData::Load { ty: Type::V256, flags, addr: a, offset }, Type::V256);
                            let lo = push(f, &mut self.vb_insts, InstData::VHalf { hi: false, arg: v }, Type::V128);
                            let hi = push(f, &mut self.vb_insts, InstData::VHalf { hi: true, arg: v }, Type::V128);
                            let mut idx = [0u8; 16];
                            let n = 16 / wb as usize;
                            for (k, b) in idx.iter_mut().enumerate() {
                                let (lane, byte) = (k / wb as usize, k % wb as usize);
                                *b = ((n - 1 - lane) * wb as usize + byte) as u8;
                            }
                            let rev_lo = push(f, &mut self.vb_insts, InstData::Shuffle { args: [hi, hi], idx }, Type::V128);
                            let rev_hi = push(f, &mut self.vb_insts, InstData::Shuffle { args: [lo, lo], idx }, Type::V128);
                            push(f, &mut self.vb_insts, InstData::VConcat { args: [rev_lo, rev_hi] }, Type::V256)
                        } else {
                            let v = self.emit_load_lanes(f, lt, flags, a, offset, vf);
                            let zero = self.vconst(f, 0);
                            let mut idx = [16u8; 16];
                            let n = vf as usize;
                            for lane in 0..n {
                                for byte in 0..wb as usize {
                                    idx[lane * wb as usize + byte] = ((n - 1 - lane) * wb as usize + byte) as u8;
                                }
                            }
                            push(f, &mut self.vb_insts, InstData::Shuffle { args: [v, zero], idx }, Type::V128)
                        }
                    } else {
                        let step_bytes = (vf * lt.bytes()) as i32;
                        self.emit_load_lanes(f, lt, flags, a, offset + step_bytes * u as i32, vf)
                    }
                }
                InstData::Binary { op: op @ (BinaryOp::Rotl | BinaryOp::Rotr), args: [a, b] } => {
                    let x = self.vec(f, a, u);
                    let (_, count) = iconst_of(f, b).expect("constant rotate amount");
                    // `count` holds the masked i32 bits, so `% 32` is the
                    // rotation amount modulo the lane width.
                    let k = count % 32;
                    if k == 0 {
                        x
                    } else if k == 16 {
                        // Swap the halfwords in each i32 lane; AArch64 lowers this to REV32.8H.
                        let idx = std::array::from_fn(|i| i as u8 ^ 2);
                        push(f, &mut self.vb_insts, InstData::Shuffle { args: [x, x], idx }, Type::V128)
                    } else {
                        // Canonicalize to a left rotate. The two fields are disjoint.
                        let left = if op == BinaryOp::Rotl { k } else { 32 - k };
                        let shape = self.plan.shape_for(ty);
                        let vty = shape.vec_type();
                        let l = self.vsplat_const(f, shape, left);
                        let r = self.vsplat_const(f, shape, 32 - left);
                        let mut bin = |op, a, b| push(f, &mut self.vb_insts, InstData::VBinary { op, shape, args: [a, b] }, vty);
                        let hi = bin(BinaryOp::Ishl, x, l);
                        let lo = bin(BinaryOp::Ushr, x, r);
                        bin(BinaryOp::Bor, hi, lo)
                    }
                }
                InstData::Binary { op, args: [a, b] } => {
                    if let Some(&Kind::Mask(mw)) = self.plan.kinds.get(&r) {
                        let shape = self.plan.shape_for(Type::int(mw).unwrap());
                        let vty = shape.vec_type();
                        let (ra, rb) = (f.resolve(a), f.resolve(b));
                        match (self.plan.kinds.get(&ra), self.plan.kinds.get(&rb)) {
                            (Some(&Kind::Mask(_)), Some(&Kind::Mask(_))) => {
                                let (va, vb) = (self.vecs[&ra][u as usize], self.vecs[&rb][u as usize]);
                                push(f, &mut self.vb_insts, InstData::VBinary { op, shape, args: [va, vb] }, vty)
                            }
                            (Some(&Kind::Mask(_)), _) => {
                                let va = self.vecs[&ra][u as usize];
                                push(f, &mut self.vb_insts, InstData::VUnary { op: UnaryOp::Bnot, shape, arg: va }, vty)
                            }
                            (_, Some(&Kind::Mask(_))) => {
                                let vb = self.vecs[&rb][u as usize];
                                push(f, &mut self.vb_insts, InstData::VUnary { op: UnaryOp::Bnot, shape, arg: vb }, vty)
                            }
                            _ => unreachable!("mask binary without mask operand"),
                        }
                    } else {
                        let shape = self.plan.shape_for(ty);
                        let (va, vb) = (self.vec(f, a, u), self.vec(f, b, u));
                        push(f, &mut self.vb_insts, InstData::VBinary { op, shape, args: [va, vb] }, shape.vec_type())
                    }
                }
                InstData::Unary { op, ty: rt, arg } => {
                    let rarg = f.resolve(arg);
                    let from = f.value_type(rarg);
                    match op {
                        UnaryOp::NonNull | UnaryOp::Bitcast => self.vec(f, arg, u),
                        UnaryOp::Uext if self.plan.kinds.get(&rarg) == Some(&Kind::PackedDwords) => {
                            let va = self.vecs[&rarg][u as usize];
                            let z = self.vconst(f, 0);
                            let idx = if f.ptr_32 && u == 1 { VecShape::WIDEN_HIGH_U32 } else { VecShape::WIDEN_LOW_U32 };
                            push(f, &mut self.vb_insts, InstData::Shuffle { args: [va, z], idx }, Type::V128)
                        }
                        UnaryOp::Uext | UnaryOp::Sext if let Some(&Kind::Mask(mw)) = self.plan.kinds.get(&rarg) => {
                            let raw = self.vecs[&rarg][u as usize];
                            self.emit_mask_as_bool(f, raw, Type::int(mw).unwrap(), rt)
                        }
                        UnaryOp::Uext => {
                            let va = self.vec(f, arg, u);
                            self.emit_widen_int(f, va, from, rt, false)
                        }
                        UnaryOp::Sext => {
                            let va = self.vec(f, arg, u);
                            self.emit_widen_int(f, va, from, rt, true)
                        }
                        UnaryOp::Trunc if self.plan.aarch64
                            && let Some((cc, x, y)) = narrow_absdiff(f, arg, rt) =>
                        {
                            let shape = self.plan.shape_for(rt);
                            let vty = shape.vec_type();
                            let (x, y) = (self.vec(f, x, u), self.vec(f, y, u));
                            let m = push(f, &mut self.vb_insts, InstData::VIcmp { cc, shape, args: [x, y] }, vty);
                            let sub = |f: &mut Function, out: &mut Vec<Inst>, args| {
                                push(f, out, InstData::VBinary { op: BinaryOp::Isub, shape, args }, vty)
                            };
                            let lo = sub(f, &mut self.vb_insts, [y, x]);
                            let hi = sub(f, &mut self.vb_insts, [x, y]);
                            push(f, &mut self.vb_insts, InstData::VSelect { args: [m, lo, hi] }, vty)
                        }
                        UnaryOp::Trunc => {
                            let va = self.vec(f, arg, u);
                            self.emit_trunc_int(f, va, from, rt)
                        }
                        UnaryOp::Bswap => {
                            // Flip only the byte offset within each lane. AArch64
                            // recognizes this single-source shuffle as REV16/32.
                            let v = self.vec(f, arg, u);
                            let idx = std::array::from_fn(|i| i as u8 ^ (rt.bytes() as u8 - 1));
                            push(f, &mut self.vb_insts, InstData::Shuffle { args: [v, v], idx }, Type::V128)
                        }
                        UnaryOp::Bitrev => {
                            // Reverse lane bytes (for i16/i32) then RBIT.16B.
                            let v = self.vec(f, arg, u);
                            let v = if rt == Type::I8 {
                                v
                            } else {
                                let idx = std::array::from_fn(|i| i as u8 ^ (rt.bytes() as u8 - 1));
                                push(f, &mut self.vb_insts, InstData::Shuffle { args: [v, v], idx }, Type::V128)
                            };
                            push(f, &mut self.vb_insts, InstData::VUnary { op: UnaryOp::Bitrev, shape: VecShape::I8x16, arg: v }, Type::V128)
                        }
                        UnaryOp::Popcnt if rt != Type::I8 => {
                            // CNT counts bytes. Each UADDLP doubles the lane width and
                            // sums only bytes of the same original lane (at most 64 bits set).
                            let arg = self.vec(f, arg, u);
                            let counts = InstData::VUnary { op, shape: VecShape::I8x16, arg };
                            let bytes = push(f, &mut self.vb_insts, counts, Type::V128);
                            self.widen_pairs(f, bytes, Type::I8, rt, false)
                        }
                        UnaryOp::SToF | UnaryOp::UToF => {
                            let mut va = self.vec(f, arg, u);
                            let mut conv_op = op;
                            if from.bits() < rt.bits() {
                                let wide_int = Type::int(rt.bits()).unwrap();
                                va = self.emit_widen_int(f, va, from, wide_int, op == UnaryOp::SToF);
                                // Zero-extended i8/i16 fits in 0..=65535 <= i32::MAX, so signed cvtdq2ps is exact.
                                if op == UnaryOp::UToF && rt == Type::F32 {
                                    conv_op = UnaryOp::SToF;
                                }
                            }
                            let shape = self.plan.shape_for(rt);
                            push(f, &mut self.vb_insts, InstData::VUnary { op: conv_op, shape, arg: va }, shape.vec_type())
                        }
                        UnaryOp::FToSSat | UnaryOp::FToUSat => {
                            let va = self.vec(f, arg, u);
                            let wide_int = Type::int(from.bits()).unwrap();
                            let wshape = self.plan.shape_for(wide_int);
                            let wvty = wshape.vec_type();
                            let mut wide = push(f, &mut self.vb_insts, InstData::VUnary { op, shape: wshape, arg: va }, wvty);
                            if rt.bits() < from.bits() {
                                if op == UnaryOp::FToSSat {
                                    let lo_val = -(1i128 << (rt.bits() - 1)) as u128;
                                    let hi_val = ((1i128 << (rt.bits() - 1)) - 1) as u128;
                                    let lo = self.vsplat_const(f, wshape, mask(wide_int, lo_val));
                                    let hi = self.vsplat_const(f, wshape, hi_val);
                                    wide = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Smax, shape: wshape, args: [wide, lo] }, wvty);
                                    wide = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Smin, shape: wshape, args: [wide, hi] }, wvty);
                                } else {
                                    let hi_val = (1u128 << rt.bits()) - 1;
                                    let hi = self.vsplat_const(f, wshape, hi_val);
                                    wide = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Umin, shape: wshape, args: [wide, hi] }, wvty);
                                }
                                self.emit_trunc_int(f, wide, wide_int, rt)
                            } else {
                                wide
                            }
                        }
                        _ => {
                            let va = self.vec(f, arg, u);
                            let shape = self.plan.shape_for(rt);
                            push(f, &mut self.vb_insts, InstData::VUnary { op, shape, arg: va }, shape.vec_type())
                        }
                    }
                }
                InstData::Icmp { cc, args: [a, b] } => {
                    let shape = self.plan.shape_for(f.value_type(a));
                    let cc = vector_intcc(f, cc, [a, b]);
                    let (va, vb) = (self.vec(f, a, u), self.vec(f, b, u));
                    push(f, &mut self.vb_insts, InstData::VIcmp { cc, shape, args: [va, vb] }, shape.vec_type())
                }
                InstData::Fcmp { cc, args: [a, b] } => {
                    let shape = self.plan.shape_for(f.value_type(a));
                    let (va, vb) = (self.vec(f, a, u), self.vec(f, b, u));
                    push(f, &mut self.vb_insts, InstData::VFcmp { cc, shape, args: [va, vb] }, shape.vec_type())
                }
                InstData::Select { cond, args: [a, b] } => {
                    if let Some(&Kind::Mask(mw)) = self.plan.kinds.get(&r) {
                        let shape = self.plan.shape_for(Type::int(mw).unwrap());
                        let vty = shape.vec_type();
                        let (rc, ra, rb) = (f.resolve(cond), f.resolve(a), f.resolve(b));
                        let mc = self.vecs[&rc][u as usize];
                        let ca = iconst_of(f, ra).map(|(_, k)| k);
                        let cb = iconst_of(f, rb).map(|(_, k)| k);
                        match (ca, cb) {
                            (Some(1), Some(0)) => mc,
                            (Some(0), Some(1)) => {
                                push(f, &mut self.vb_insts, InstData::VUnary { op: UnaryOp::Bnot, shape, arg: mc }, vty)
                            }
                            (_, Some(0)) => {
                                let ma = self.vecs[&ra][u as usize];
                                push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Band, shape, args: [mc, ma] }, vty)
                            }
                            (Some(1), _) => {
                                let mb = self.vecs[&rb][u as usize];
                                push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Bor, shape, args: [mc, mb] }, vty)
                            }
                            (Some(0), _) => {
                                let mb = self.vecs[&rb][u as usize];
                                let nc = push(f, &mut self.vb_insts, InstData::VUnary { op: UnaryOp::Bnot, shape, arg: mc }, vty);
                                push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Band, shape, args: [nc, mb] }, vty)
                            }
                            (_, Some(1)) => {
                                let ma = self.vecs[&ra][u as usize];
                                let nc = push(f, &mut self.vb_insts, InstData::VUnary { op: UnaryOp::Bnot, shape, arg: mc }, vty);
                                push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Bor, shape, args: [nc, ma] }, vty)
                            }
                            _ => unreachable!("unexpected mask select"),
                        }
                    } else if let Some((lhs, rhs)) = match_usub_sat(f, cond, a, b) {
                        let shape = self.plan.shape_for(ty);
                        let vty = shape.vec_type();
                        let (vl, vr) = (self.vec(f, lhs, u), self.vec(f, rhs, u));
                        let mx = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Umax, shape, args: [vl, vr] }, vty);
                        push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Isub, shape, args: [mx, vr] }, vty)
                    } else {
                        let m = self.emit_mask_for_select(f, cond, ty, u);
                        let (va, vb) = (self.vec(f, a, u), self.vec(f, b, u));
                        let vty = self.plan.vec_ty_for(ty);
                        push(f, &mut self.vb_insts, InstData::VSelect { args: [m, va, vb] }, vty)
                    }
                }
                _ => unreachable!("not vectorizable: {d:?}"),
            };
            parts[u as usize] = nv;
        }
        self.vecs.insert(r, parts);
    }
}

/// An `i8` that is nonzero only if the side guard `g` holds for the `kv` (> 0) vector iterations; garbage when `kv == 0`.
/// Returns `None` when `g` is statically known to hold at this guard site.
fn side_guard_value(f: &mut Function, em: &mut Emitter, g: &SideGuard, kv: Value, ivt: Type, entered_twice: bool) -> Option<Value> {
    let icmp = |f: &mut Function, em: &mut Emitter, cc: IntCC, a: Value, b: Value| {
        push(f, &mut em.g_insts, InstData::Icmp { cc, args: [a, b] }, Type::I8)
    };
    let band = |f: &mut Function, em: &mut Emitter, a: Value, b: Value| {
        push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Band, args: [a, b] }, Type::I8)
    };
    match *g {
        SideGuard::Truth { v, want } => {
            let c = em.uni(f, v, Ctx::Guard);
            let t = f.value_type(c);
            let z = konst(f, &mut em.g_insts, t, 0);
            Some(icmp(f, em, if want { IntCC::Ne } else { IntCC::Eq }, c, z))
        }
        SideGuard::Cases { v, ref cases, default } => {
            let c = em.uni(f, v, Ctx::Guard);
            let t = f.value_type(c);
            let mut acc: Option<Value> = None;
            for &k in cases {
                // The selector, zero-extended, never equals a wider case value.
                if t.bits() < 64 && k >> t.bits() != 0 {
                    continue;
                }
                let kc = konst(f, &mut em.g_insts, t, k as u128);
                let e = icmp(f, em, if default { IntCC::Ne } else { IntCC::Eq }, c, kc);
                let op = if default { BinaryOp::Band } else { BinaryOp::Bor };
                acc = Some(match acc {
                    None => e,
                    Some(a) => push(f, &mut em.g_insts, InstData::Binary { op, args: [a, e] }, Type::I8),
                });
            }
            Some(acc.unwrap_or_else(|| konst(f, &mut em.g_insts, Type::I8, default as u128)))
        }
        SideGuard::TailUle { lo, hi } => {
            if !entered_twice {
                return None;
            }
            let a = em.uni(f, lo, Ctx::Guard);
            let b = em.uni(f, hi, Ctx::Guard);
            Some(icmp(f, em, IntCC::Ule, a, b))
        }
        SideGuard::Range { x, stride, l, cc } => {
            // x takes x0 + k * stride for k < K: x0 must pass, and (K - 1) * stride must fit in the room x0 has.
            let x0 = em.uni(f, x, Ctx::Guard);
            let t = f.value_type(x0);
            let l0 = match l {
                Some(l) => em.uni(f, l, Ctx::Guard),
                None => konst(f, &mut em.g_insts, t, 0),
            };
            let lg = stride.trailing_zeros();
            let one = konst(f, &mut em.g_insts, ivt, 1);
            let km1 = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Isub, args: [kv, one] }, ivt);
            let lim = mask(t, u128::MAX) >> lg;
            let mut fits = None;
            if lim < mask(ivt, u128::MAX) {
                let lc = konst(f, &mut em.g_insts, ivt, lim);
                fits = Some(icmp(f, em, IntCC::Ule, km1, lc));
            }
            let kt = if t == ivt {
                km1
            } else if t.bits() > ivt.bits() {
                push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Uext, ty: t, arg: km1 }, t)
            } else {
                push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Trunc, ty: t, arg: km1 }, t)
            };
            let span = if lg == 0 {
                kt
            } else {
                let sh = konst(f, &mut em.g_insts, t, lg as u128);
                push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Ishl, args: [kt, sh] }, t)
            };
            // Below `l` all the way up (`first` holds at x0, the span fits under l), or above it without wrapping.
            let part = |f: &mut Function, em: &mut Emitter, first: IntCC| {
                let (room, within) = match first {
                    IntCC::Ult | IntCC::Slt | IntCC::Ule | IntCC::Sle => {
                        let within = if matches!(first, IntCC::Ule | IntCC::Sle) { IntCC::Ule } else { IntCC::Ult };
                        (push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Isub, args: [l0, x0] }, t), within)
                    }
                    _ => {
                        let top = if first.is_signed() { mask(t, u128::MAX) >> 1 } else { mask(t, u128::MAX) };
                        let top = konst(f, &mut em.g_insts, t, top);
                        (push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Isub, args: [top, x0] }, t), IntCC::Ule)
                    }
                };
                let c1 = icmp(f, em, first, x0, l0);
                let c2 = icmp(f, em, within, span, room);
                band(f, em, c1, c2)
            };
            let ok = if cc == IntCC::Ne {
                let below = part(f, em, IntCC::Ult);
                let above = part(f, em, IntCC::Ugt);
                push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Bor, args: [below, above] }, Type::I8)
            } else {
                part(f, em, cc)
            };
            Some(match fits {
                Some(fits) => band(f, em, ok, fits),
                None => ok,
            })
        }
    }
}

/// Max trips whose total byte SAD fits u32 (65536 * 255).
const SAD_MAX_TRIPS: u128 = 65_536;
/// Min trips for bounded SAD (>= one `WIDE_UF` iteration).
const SAD_MIN_TRIPS: u128 = 128;
const _: () = assert!(SAD_MIN_TRIPS >= 16 * WIDE_UF as u128);

#[derive(Copy, Clone)]
struct BoundedReduction {
    accumulator: usize,
    min_trips: u128,
    max_trips: u128,
    /// The guard of the ordinary vector loop, for inputs outside the bounded
    /// range. Absent on the single-vector remainder, reached past that test.
    ordinary: Option<Block>,
}

/// Matches a single wrapping `u64` SAD over two unit-stride `notrap` byte streams (no stores).
fn bounded_byte_sad(f: &Function, plan: &Plan) -> Option<usize> {
    if !plan.dot_sad || plan.vec_bits != 128 || plan.w != 8 || plan.group != 1
        || plan.grouped.is_some() || plan.triple.is_some() || !plan.rev.is_empty()
        || !plan.strided.groups.is_empty() || !plan.stride2_pairs.is_empty()
        || !plan.inv.is_empty() || !plan.guards.is_empty()
        || f.value_type(f.block_params(plan.h)[plan.iv]) != Type::I64
        || !matches!(plan.params[plan.iv], ParamKind::Ind { step: 1 })
    {
        return None;
    }
    let mut reduction = None;
    for (k, pk) in plan.params.iter().enumerate() {
        match *pk {
            ParamKind::Ind { .. } if k == plan.iv => {}
            ParamKind::Same => {}
            ParamKind::Red { op: BinaryOp::Iadd, x, upd }
                if reduction.is_none() && f.value_type(upd) == Type::I64 =>
            {
                reduction = Some((k, x));
            }
            _ => return None,
        }
    }
    let (k, widened) = reduction?;
    let Some(Widen::Extend { src, signed: false }) = plan.widen[k] else { return None };
    let InstData::Unary { op: UnaryOp::Trunc, ty: Type::I8, arg } = *f.value_inst_data(f.resolve(src))? else { return None };
    let (IntCC::Ult, a, b) = narrow_absdiff(f, arg, Type::I8)? else { return None };
    let [a, b] = [f.resolve(a), f.resolve(b)];
    if a == b { return None; }
    let loads = [f.value_inst(a)?, f.value_inst(b)?];
    for inst in loads {
        let InstData::Load { ty: Type::I8, flags, addr, offset } = *f.inst(inst) else { return None };
        // Four parts can use offsets up to +48 even if the original plan
        // only had two. Check this independently of its offset proof.
        if !flags.contains(MemFlags::NOTRAP) || flags.contains(MemFlags::VOLATILE)
            || offset.checked_add(48).is_none()
            || !matches!(plan.kinds.get(&f.resolve(addr)), Some(Kind::Uni { stride: 1, .. }))
            || !plan.in_loop.contains_key(&inst)
        {
            return None;
        }
    }
    for &i in &plan.body {
        let d = f.inst(i);
        if (d.reads_memory() || d.writes_memory()) && !loads.contains(&i) { return None; }
    }

    // Count incoming uses in the exact abs-diff DAG, including the u64
    // extension's use by the recurrence. Constants are freely shareable.
    // Compare with *all* layout uses, so an extra live use also rejects it.
    let mut expected = FxHashMap::<Value, u32>::default();
    let mut todo = vec![f.resolve(widened)];
    while let Some(v) = todo.pop() {
        let i = f.value_inst(v)?;
        if matches!(*f.inst(i), InstData::Iconst { .. }) { continue; }
        if !plan.in_loop.contains_key(&i) { return None; }
        let count = expected.entry(v).or_default();
        *count += 1;
        if *count == 1 && !loads.contains(&i) {
            f.for_each_arg(i, |x| todo.push(f.resolve(x)));
        }
    }
    for (_, i) in f.layout_insts() {
        let mut extra = false;
        f.for_each_arg(i, |v| {
            if let Some(n) = expected.get_mut(&f.resolve(v)) {
                extra |= *n == 0;
                *n = n.saturating_sub(1);
            }
        });
        if extra { return None; }
    }
    expected.values().all(|&n| n == 0).then_some(k)
}

// A plain u16 sum fits u32 for this many samples, even when every value is
// 65535. This bounds the sum of all accumulator lanes, not just each lane.
const WORD_SUM_MAX_TRIPS: u128 = 65_536;
const WORD_SUM_MIN_TRIPS: u128 = 128;
const _: () = assert!(WORD_SUM_MIN_TRIPS >= 16 * WIDE_UF as u128);

/// Versions a single read-only AVX2 `u16` sum into `u32` accumulators when trips fit `WORD_SUM_MAX_TRIPS`.
fn bounded_word_sum(f: &Function, plan: &Plan) -> Option<usize> {
    if !plan.x86_64 || plan.vec_bits != 256 || plan.w != 16 || plan.group != 1
        || plan.grouped.is_some() || plan.triple.is_some() || !plan.rev.is_empty()
        || !plan.strided.groups.is_empty() || !plan.stride2_pairs.is_empty()
        || !plan.inv.is_empty() || !plan.guards.is_empty()
        || f.value_type(f.block_params(plan.h)[plan.iv]) != Type::I64
        || !matches!(plan.params[plan.iv], ParamKind::Ind { step: 1 | 2 })
    {
        return None;
    }
    let mut reduction = None;
    for (k, pk) in plan.params.iter().enumerate() {
        match *pk {
            ParamKind::Ind { .. } if k == plan.iv => {}
            ParamKind::Same => {}
            ParamKind::Red { op: BinaryOp::Iadd, upd, .. }
                if reduction.is_none() && f.value_type(upd) == Type::I64 =>
            {
                reduction = Some(k);
            }
            _ => return None,
        }
    }
    let k = reduction?;
    let Some(Widen::Extend { src, signed: false }) = plan.widen[k] else { return None };
    let load = f.value_inst(src)?;
    let InstData::Load { ty: Type::I16, flags, offset, .. } = *f.inst(load) else { return None };
    if flags.contains(MemFlags::VOLATILE)
        || offset.checked_add(32 * (WIDE_UF as i32 - 1)).is_none()
        || !plan.in_loop.contains_key(&load)
        || plan.body.iter().any(|&i| i != load && (f.inst(i).reads_memory() || f.inst(i).writes_memory()))
    {
        return None;
    }
    Some(k)
}

fn transform(f: &mut Function, plan: &mut Plan, allow_versioning: bool) {
    let bounded = bounded_byte_sad(f, plan)
        .map(|accumulator| BoundedReduction { accumulator, min_trips: SAD_MIN_TRIPS, max_trips: SAD_MAX_TRIPS, ordinary: None })
        .or_else(|| allow_versioning.then(|| bounded_word_sum(f, plan)).flatten().map(|accumulator| BoundedReduction {
            accumulator, min_trips: WORD_SUM_MIN_TRIPS, max_trips: WORD_SUM_MAX_TRIPS, ordinary: None,
        }));
    // The two versions are independently emitted from the same scalar plan.
    // Preserve the original edge arguments even when the ordinary vector
    // guard takes them directly instead of introducing block parameters.
    let entries: Vec<_> = bounded.map(|_| plan.entries.iter().map(|&(t, e)| (edge(f, t, e as usize), t, e)).collect()).unwrap_or_default();
    let normal = if plan.uf as usize >= WIDE_UF {
        // A wide iteration takes `uf` vectors: the loop after it takes one
        // at a time, so that fewer than `uf` do not run as scalars.
        let tail = vector_loop(f, plan, 1, None, None, true);
        vector_loop(f, plan, plan.uf, Some(tail), None, false)
    } else {
        vector_loop(f, plan, plan.uf, None, None, false)
    };
    if let Some(bounded) = bounded {
        for (bc, t, e) in entries {
            *edge_mut(f, t, e as usize) = bc;
        }
        let tail = vector_loop(f, plan, 1, None, Some(bounded), true);
        vector_loop(f, plan, WIDE_UF as u32, Some(tail), Some(BoundedReduction { ordinary: Some(normal), ..bounded }), false);
    }
}

/// Emits a `uf`-part vector loop and guard routing remainder/fallback to `rest` (or the scalar loop).
fn vector_loop(
    f: &mut Function,
    plan: &Plan,
    uf: u32,
    rest: Option<Block>,
    bounded: Option<BoundedReduction>,
    entered_twice: bool,
) -> Block {
    let h = plan.h;
    let hparams: Vec<Value> = f.block_params(h).to_vec();
    let ptys: Vec<Type> = hparams.iter().map(|&p| f.value_type(p)).collect();
    let vf = plan.vf();
    let vw = vf * uf;
    let lane_ty_of = |f: &Function, v: Value| f.value_type(v);
    // With an incoming wider tier, both its guard and its middle block
    // enter this guard and supply the current scalar induction/reduction.
    let narrow_acc = |k| bounded.is_some_and(|s| s.accumulator == k);
    let rest = rest.unwrap_or(h);

    // Guard block on the entry edges. With one entry edge it uses the
    // edge's arguments directly (constant starts fold); otherwise it gets
    // the header's params.
    let g = f.create_block();
    let gparams: Vec<Value> = if let ([(t, e)], false) = (&plan.entries[..], entered_twice) {
        let (t, e) = (*t, *e);
        let args: Vec<Value> = f.list(edge(f, t, e as usize).args).iter().map(|&v| f.resolve(v)).collect();
        let bc = edge_mut(f, t, e as usize);
        bc.block = g;
        bc.args = ValueList::EMPTY;
        args
    } else {
        let gp: Vec<Value> = ptys.iter().map(|&t| f.append_block_param(g, t)).collect();
        for &(t, e) in &plan.entries {
            edge_mut(f, t, e as usize).block = g;
        }
        gp
    };
    let vph = f.create_block();
    let vb = f.create_block();
    let mid = f.create_block();
    // Vector loop params: inductions (scalar), reductions (`nacc` vectors each).
    let mut vparams = vec![Value::INVALID; hparams.len()];
    let mut vacc: Vec<[Value; MAX_UF]> = vec![[Value::INVALID; MAX_UF]; hparams.len()];
    // `MAX_UF` combines pairs `(u, u + MAX_UF/2)` into half as many accumulators (widening sums keep 1/part).
    let nacc = |k: usize| -> u32 {
        match plan.params[k] {
            ParamKind::OrderedFpRed { .. } => 1,
            ParamKind::Red { .. } if plan.widen[k].is_none() && uf as usize == MAX_UF => uf / 2,
            ParamKind::ZeroRed { .. } if uf as usize == MAX_UF => uf / 2,
            _ => uf,
        }
    };
    let red_shape = |f: &Function, k: usize| -> VecShape {
        if narrow_acc(k) { return VecShape::with_lane(Type::I32, plan.vec_bits).unwrap(); }
        match plan.params[k] {
            ParamKind::Red { upd, .. } => {
                let t = lane_ty_of(f, upd);
                if plan.widen[k].is_some() {
                    VecShape::with_lane(t, plan.vec_bits).unwrap()
                } else {
                    plan.shape_for(t)
                }
            }
            ParamKind::ZeroRed { val, .. } => plan.shape_for(f.value_type(val)),
            _ => unreachable!(),
        }
    };
    for (k, pk) in plan.params.iter().enumerate() {
        match pk {
            ParamKind::Ind { .. } => vparams[k] = f.append_block_param(vb, ptys[k]),
            ParamKind::Red { .. } | ParamKind::ZeroRed { .. } => {
                let vty = red_shape(f, k).vec_type();
                for u in 0..nacc(k) {
                    vacc[k][u as usize] = f.append_block_param(vb, vty);
                }
            }
            ParamKind::OrderedFpRed { .. } => {
                vacc[k][0] = f.append_block_param(vb, ptys[k]);
            }
            ParamKind::Same => {}
        }
    }
    let mut em = Emitter {
        plan,
        uf,
        gparams,
        vparams,
        g_insts: Vec::new(),
        vph_insts: Vec::new(),
        vb_insts: Vec::new(),
        uni_g: FxHashMap::default(),
        uni_v: FxHashMap::default(),
        inv: FxHashMap::default(),
        uni_h: FxHashMap::default(),
        splat_h: FxHashMap::default(),
        vecs: FxHashMap::default(),
        stride2_vecs: FxHashMap::default(),
        strided_vecs: FxHashMap::default(),
        mask_as_bool: FxHashMap::default(),
        vconsts: FxHashMap::default(),
        vconsts256: FxHashMap::default(),
        steps: FxHashMap::default(),
    };

    // ---- guard: trip count, vector iterations, overlap checks.
    let ivt = ptys[plan.iv];
    let ParamKind::Ind { step } = plan.params[plan.iv] else { unreachable!() };
    let p0 = em.gparams[plan.iv];
    // The header, and so its loads, run whenever the loop is entered.
    em.inv_loads(f, 0);
    let n = em.uni(f, plan.bound, Ctx::Guard);
    let gi = &mut em.g_insts;
    let d = match plan.cc {
        IntCC::Ult | IntCC::Slt => {
            let op = if plan.cc == IntCC::Ult { BinaryOp::Umax } else { BinaryOp::Smax };
            let m = push(f, gi, InstData::Binary { op, args: [n, p0] }, ivt);
            push(f, gi, InstData::Binary { op: BinaryOp::Isub, args: [m, p0] }, ivt)
        }
        _ => push(f, gi, InstData::Binary { op: BinaryOp::Isub, args: [n, p0] }, ivt),
    };
    let lg = step.trailing_zeros() as u128;
    let trips = if step == 1 {
        d
    } else {
        let sh = konst(f, gi, ivt, lg);
        let q = push(f, gi, InstData::Binary { op: BinaryOp::Ushr, args: [d, sh] }, ivt);
        if plan.cc == IntCC::Ne {
            q
        } else {
            let mk = konst(f, gi, ivt, step as u128 - 1);
            let rem = push(f, gi, InstData::Binary { op: BinaryOp::Band, args: [d, mk] }, ivt);
            let z = konst(f, gi, ivt, 0);
            let nz = push(f, gi, InstData::Icmp { cc: IntCC::Ne, args: [rem, z] }, Type::I8);
            let nz = if ivt == Type::I8 { nz } else { push(f, gi, InstData::Unary { op: UnaryOp::Uext, ty: ivt, arg: nz }, ivt) };
            push(f, gi, InstData::Binary { op: BinaryOp::Iadd, args: [q, nz] }, ivt)
        }
    };
    // Iterations the vector loop may take. When the last one has to stay
    // scalar it is `max(T, 1) - 1`, which is 0 for `T == 0`.
    let needs_tail = plan.strided.needs_tail();
    let most = if needs_tail {
        let one = konst(f, gi, ivt, 1);
        let m = push(f, gi, InstData::Binary { op: BinaryOp::Umax, args: [trips, one] }, ivt);
        push(f, gi, InstData::Binary { op: BinaryOp::Isub, args: [m, one] }, ivt)
    } else {
        trips
    };
    // The blocks of the guard, the last one being filled.
    let mut gblocks: SmallVec<[Block; 4]> = SmallVec::from_slice(&[g]);
    // A bounded loop tests its range before anything else: that is all short
    // inputs pay before they fall through to the ordinary guard. Wrapping
    // subtraction plus an unsigned compare checks both endpoints.
    let ordinary = bounded.and_then(|b| b.ordinary);
    if let Some(ordinary) = ordinary {
        let bounded = bounded.unwrap();
        let min = konst(f, gi, ivt, bounded.min_trips);
        let adjusted = push(f, gi, InstData::Binary { op: BinaryOp::Isub, args: [trips, min] }, ivt);
        let limit = konst(f, gi, ivt, bounded.max_trips - bounded.min_trips);
        let cond = push(f, gi, InstData::Icmp { cc: IntCC::Ugt, args: [adjusted, limit] }, Type::I8);
        let next = f.create_block();
        let args = if f.block_params(ordinary).is_empty() { &[][..] } else { &em.gparams[..] };
        let then_dest = f.block_call(ordinary, args);
        let else_dest = f.block_call(next, &[]);
        gi.push(f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]));
        f.blocks[g.index()].insts = std::mem::take(gi);
        gblocks.push(next);
    }
    let negvw = konst(f, gi, ivt, mask(ivt, (vw as u128).wrapping_neg()));
    let kv = push(f, gi, InstData::Binary { op: BinaryOp::Band, args: [most, negvw] }, ivt);
    // What the guard has yet to branch on: at first, that there is an
    // iteration, which the bounded range implies.
    let mut guard = None;
    if ordinary.is_none() {
        // A ZMM tier is only worthwhile for long scans. A failed threshold
        // takes the usual YMM tiers, with the untouched scalar start/seed.
        let (cc, low) = if plan.vec_bits == 512 { (IntCC::Uge, ZMM_QRED_MIN_TRIPS) } else { (IntCC::Ne, 0) };
        let low = konst(f, gi, ivt, low);
        guard = Some(push(f, gi, InstData::Icmp { cc, args: [kv, low] }, Type::I8));
    }
    let and = |f: &mut Function, em: &mut Emitter, guard: &mut Option<Value>, ok: Value| {
        *guard = Some(match *guard {
            Some(g) => push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Band, args: [g, ok] }, Type::I8),
            None => ok,
        });
    };
    // End value of every induction after K iterations: p0 + K*step.
    let mut ind_end = vec![Value::INVALID; hparams.len()];
    for (k, pk) in plan.params.iter().enumerate() {
        if let ParamKind::Ind { step } = *pk {
            let t = ptys[k];
            let kk = if t == ivt {
                kv
            } else if t.bits() > ivt.bits() {
                push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Uext, ty: t, arg: kv }, t)
            } else {
                push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Trunc, ty: t, arg: kv }, t)
            };
            let sc = konst(f, &mut em.g_insts, t, mask(t, step as i128 as u128));
            let adv = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Imul, args: [kk, sc] }, t);
            ind_end[k] = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Iadd, args: [em.gparams[k], adv] }, t);
        }
    }
    // The scalar iteration after the vector loop must reach its loads too: no
    // side exit may be taken there either.
    let guarded = if needs_tail && !plan.guards.is_empty() {
        let one = konst(f, &mut em.g_insts, ivt, 1);
        push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Iadd, args: [kv, one] }, ivt)
    } else {
        kv
    };
    let stages = plan.inv.iter().map(|l| l.stage).max().unwrap_or(0);
    for stage in 0..=stages {
        if stage != 0 {
            // The first iteration makes these loads if it passes every test so far.
            if let Some(cond) = guard.take() {
                let next = f.create_block();
                let then_dest = f.block_call(next, &[]);
                let else_dest = f.block_call(rest, &em.gparams.clone());
                em.g_insts.push(f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]));
                f.blocks[gblocks[gblocks.len() - 1].index()].insts = std::mem::take(&mut em.g_insts);
                gblocks.push(next);
            }
            em.inv_loads(f, stage);
        }
        for (g, _) in plan.guards.iter().filter(|g| g.1 == stage) {
            if let Some(ok) = side_guard_value(f, &mut em, g, guarded, ivt, entered_twice) {
                and(f, &mut em, &mut guard, ok);
            }
        }
    }
    if !plan.checks.is_empty() || !plan.inv_checks.is_empty() {
        // Byte length of each accessed range: K * access_bytes_per_iter (as a
        // pointer-sized integer: i64, or i32 on wasm32).
        let pt = f.ptr_ty();
        let max_bpi = plan
            .checks
            .iter()
            .flat_map(|&(s, a)| [s, a])
            .chain(plan.inv_checks.iter().map(|&(s, _)| s))
            .map(|i| plan.access_bytes_per_iter(f, i))
            .max()
            .unwrap_or(1);
        let k64 = if ivt.bits() <= pt.bits() {
            // `K * bpi` must not wrap the pointer type. In 64 bits it cannot if
            // the loop runs `K` iterations, all within objects; but it may run
            // fewer where a store changes a load the guard made ([`InvLoad`]).
            let lim = mask(pt, u128::MAX) / max_bpi as u128;
            if (f.ptr_32 || !plan.inv_checks.is_empty()) && lim < mask(ivt, u128::MAX) {
                let lim = konst(f, &mut em.g_insts, ivt, lim);
                let fits = push(f, &mut em.g_insts, InstData::Icmp { cc: IntCC::Ule, args: [kv, lim] }, Type::I8);
                and(f, &mut em, &mut guard, fits);
            }
            if ivt == pt { kv } else { push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Uext, ty: pt, arg: kv }, pt) }
        } else {
            // A 64-bit count on a 32-bit target: the byte length must fit
            // the pointer type, or the overlap tests below would wrap.
            let lim = konst(f, &mut em.g_insts, ivt, (u32::MAX / max_bpi) as u128);
            let fits = push(f, &mut em.g_insts, InstData::Icmp { cc: IntCC::Ule, args: [kv, lim] }, Type::I8);
            and(f, &mut em, &mut guard, fits);
            push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Trunc, ty: pt, arg: kv }, pt)
        };
        let mut lens: FxHashMap<u32, Value> = FxHashMap::default();
        let mut len_for = |f: &mut Function, em: &mut Emitter, bpi: u32| -> Value {
            if let Some(&v) = lens.get(&bpi) {
                return v;
            }
            let v = if bpi == 1 {
                k64
            } else if !bpi.is_power_of_two() {
                let c = konst(f, &mut em.g_insts, pt, bpi as u128);
                push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Imul, args: [k64, c] }, pt)
            } else {
                let esz = konst(f, &mut em.g_insts, pt, bpi.trailing_zeros() as u128);
                push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Ishl, args: [k64, esz] }, pt)
            };
            lens.insert(bpi, v);
            v
        };
        let mut starts: FxHashMap<Inst, (Value, Value)> = FxHashMap::default();
        let mut range = |f: &mut Function, em: &mut Emitter, i: Inst| -> (Value, Value) {
            if let Some(&r) = starts.get(&i) {
                return r;
            }
            let (ty, addr, offset) = match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => (ty, addr, offset),
                InstData::Store { value, addr, offset, .. } => (f.value_type(value), addr, offset),
                _ => unreachable!(),
            };
            let bpi = plan.access_bytes_per_iter(f, i);
            let len = len_for(f, em, bpi);
            let a = em.uni(f, addr, Ctx::Guard);
            let lo = if offset != 0 {
                let o = konst(f, &mut em.g_insts, pt, offset as i64 as u64 as u128);
                push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Iadd, args: [a, o] }, pt)
            } else {
                a
            };
            let (lo, hi) = if plan.rev.contains(&i) {
                // Lane 0 is the top element: [lo + elem_bytes - len, lo + elem_bytes).
                let wb = konst(f, &mut em.g_insts, pt, ty.bytes() as u128);
                let top = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Iadd, args: [lo, wb] }, pt);
                let bot = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Isub, args: [top, len] }, pt);
                (bot, top)
            } else {
                (lo, push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Iadd, args: [lo, len] }, pt))
            };
            starts.insert(i, (lo, hi));
            (lo, hi)
        };
        let ule = |f: &mut Function, em: &mut Emitter, a: Value, b: Value| {
            push(f, &mut em.g_insts, InstData::Icmp { cc: IntCC::Ule, args: [a, b] }, Type::I8)
        };
        let mut apart = |f: &mut Function, em: &mut Emitter, (s0, s1): (Value, Value), (a0, a1): (Value, Value)| {
            let c1 = ule(f, em, s1, a0);
            let c2 = ule(f, em, a1, s0);
            let ok = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Bor, args: [c1, c2] }, Type::I8);
            and(f, em, &mut guard, ok);
        };
        for &(s, a) in &plan.checks {
            let (s, a) = (range(f, &mut em, s), range(f, &mut em, a));
            apart(f, &mut em, s, a);
        }
        // Once these checks hold, the loop does run `K` iterations (see
        // [`InvLoad`]), so the ranges of `plan.checks` lie within objects.
        let mut ordered: SmallVec<[(Value, Value); 8]> = SmallVec::new();
        let mut inv_ends: SmallVec<[(InvRange, (Value, Value)); 4]> = SmallVec::new();
        for &(s, r) in &plan.inv_checks {
            let s = range(f, &mut em, s);
            let ends = match inv_ends.iter().find(|e| e.0 == r) {
                Some(&(_, ends)) => ends,
                None => {
                    let a = em.uni(f, r.addr, Ctx::Guard);
                    let mut end = |off: i64| match off {
                        0 => a,
                        _ => {
                            let o = konst(f, &mut em.g_insts, pt, mask(pt, off as i128 as u128));
                            push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Iadd, args: [a, o] }, pt)
                        }
                    };
                    let ends = (end(r.lo), end(r.hi));
                    inv_ends.push((r, ends));
                    ends
                }
            };
            apart(f, &mut em, s, ends);
            for r in [s, ends] {
                if !ordered.contains(&r) {
                    ordered.push(r);
                }
            }
        }
        // A range that wraps would pass for one that ends before the other starts.
        for (start, end) in ordered {
            let ok = ule(f, &mut em, start, end);
            and(f, &mut em, &mut guard, ok);
        }
    }

    // ---- vector loop body, in program order.
    if let Some(tp) = &plan.triple {
        em.emit_triple_body(f, tp);
    } else if let Some(gp) = &plan.grouped {
        let mut gvecs: Vec<[Value; MAX_UF]> = Vec::with_capacity(gp.exprs.len());
        let g = plan.group as usize;
        let wb = (plan.w / 8) as usize;
        let vec_bits = plan.vec_bits;
        let vec_bytes = plan.vec_bytes() as i32;
        let vty = if vec_bits == 256 { Type::V256 } else { Type::V128 };
        let lanes128 = (128 / plan.w) as usize;
        for expr in &gp.exprs {
            let parts = match expr {
                GroupExpr::Inv(vals) => {
                    let ty = f.value_type(vals[0]);
                    let shape128 = VecShape::from_lane(ty).unwrap();
                    let shape = VecShape::with_lane(ty, vec_bits).unwrap();
                    let v = if vals.iter().all(|&x| x == vals[0]) {
                        if let Some((_, bits)) = const_of(f, vals[0]) {
                            em.vsplat_const(f, shape, bits)
                        } else {
                            let x = em.uni(f, vals[0], Ctx::Hoist);
                            push(f, &mut em.vph_insts, InstData::Splat { shape, arg: x }, vty)
                        }
                    } else if vals.iter().all(|&x| const_of(f, x).is_some()) {
                        let mut lo = 0u128;
                        let mut hi = 0u128;
                        for l in 0..lanes128 {
                            let (_, c) = const_of(f, vals[l % g]).unwrap();
                            lo = crate::fold::set_lane(shape128, lo, l as u32, c);
                        }
                        if vec_bits == 256 {
                            for l in 0..lanes128 {
                                let (_, c) = const_of(f, vals[(lanes128 + l) % g]).unwrap();
                                hi = crate::fold::set_lane(shape128, hi, l as u32, c);
                            }
                        }
                        em.vconst_of(f, vty, lo, hi)
                    } else {
                        let pack128 = |f: &mut Function, em: &mut Emitter, slice: &[Value]| -> Value {
                            let x0 = em.uni(f, slice[0], Ctx::Hoist);
                            let mut v = push(f, &mut em.vph_insts, InstData::Splat { shape: shape128, arg: x0 }, Type::V128);
                            for (lane, &val) in slice.iter().enumerate().skip(1) {
                                let xg = em.uni(f, val, Ctx::Hoist);
                                v = push(
                                    f,
                                    &mut em.vph_insts,
                                    InstData::InsertLane { shape: shape128, lane: lane as u8, args: [v, xg] },
                                    Type::V128,
                                );
                            }
                            if slice.len() < lanes128 {
                                let mut idx = [0u8; 16];
                                for (byte_i, slot) in idx.iter_mut().enumerate() {
                                    let lane = byte_i / wb;
                                    let byte = byte_i % wb;
                                    *slot = ((lane % slice.len()) * wb + byte) as u8;
                                }
                                v = push(f, &mut em.vph_insts, InstData::Shuffle { args: [v, v], idx }, Type::V128);
                            }
                            v
                        };
                        if vec_bits == 128 {
                            pack128(f, &mut em, vals)
                        } else if g <= lanes128 {
                            let half = pack128(f, &mut em, vals);
                            push(f, &mut em.vph_insts, InstData::VConcat { args: [half, half] }, Type::V256)
                        } else {
                            let lo = pack128(f, &mut em, &vals[..lanes128]);
                            let hi = pack128(f, &mut em, &vals[lanes128..]);
                            push(f, &mut em.vph_insts, InstData::VConcat { args: [lo, hi] }, Type::V256)
                        }
                    };
                    [v; MAX_UF]
                }
                GroupExpr::Load { inst0, flags } => {
                    let InstData::Load { addr, offset, .. } = *f.inst(*inst0) else { unreachable!() };
                    let a = em.uni(f, addr, Ctx::Body);
                    let flags = flags.widened();
                    let mut p = [Value::INVALID; MAX_UF];
                    for u in 0..uf {
                        p[u as usize] = push(
                            f,
                            &mut em.vb_insts,
                            InstData::Load { ty: vty, flags, addr: a, offset: offset + vec_bytes * u as i32 },
                            vty,
                        );
                    }
                    p
                }
                GroupExpr::Binary { op, shape, lhs, rhs } => {
                    let mut p = [Value::INVALID; MAX_UF];
                    for u in 0..uf {
                        let (va, vb) = (gvecs[*lhs][u as usize], gvecs[*rhs][u as usize]);
                        p[u as usize] = push(
                            f,
                            &mut em.vb_insts,
                            InstData::VBinary { op: *op, shape: *shape, args: [va, vb] },
                            vty,
                        );
                    }
                    p
                }
                GroupExpr::Unary { op, shape, arg } => {
                    let mut p = [Value::INVALID; MAX_UF];
                    for u in 0..uf {
                        let va = gvecs[*arg][u as usize];
                        p[u as usize] = match op {
                            UnaryOp::NonNull | UnaryOp::Bitcast => va,
                            _ => push(f, &mut em.vb_insts, InstData::VUnary { op: *op, shape: *shape, arg: va }, vty),
                        };
                    }
                    p
                }
                GroupExpr::Icmp { cc, shape, lhs, rhs } => {
                    let mut p = [Value::INVALID; MAX_UF];
                    for u in 0..uf {
                        let (va, vb) = (gvecs[*lhs][u as usize], gvecs[*rhs][u as usize]);
                        p[u as usize] = push(
                            f,
                            &mut em.vb_insts,
                            InstData::VIcmp { cc: *cc, shape: *shape, args: [va, vb] },
                            vty,
                        );
                    }
                    p
                }
                GroupExpr::Fcmp { cc, shape, lhs, rhs } => {
                    let mut p = [Value::INVALID; MAX_UF];
                    for u in 0..uf {
                        let (va, vb) = (gvecs[*lhs][u as usize], gvecs[*rhs][u as usize]);
                        p[u as usize] = push(
                            f,
                            &mut em.vb_insts,
                            InstData::VFcmp { cc: *cc, shape: *shape, args: [va, vb] },
                            vty,
                        );
                    }
                    p
                }
                GroupExpr::Select { cond, a, b } => {
                    let mut p = [Value::INVALID; MAX_UF];
                    for u in 0..uf {
                        let (m, va, vb) = (gvecs[*cond][u as usize], gvecs[*a][u as usize], gvecs[*b][u as usize]);
                        p[u as usize] = push(f, &mut em.vb_insts, InstData::VSelect { args: [m, va, vb] }, vty);
                    }
                    p
                }
            };
            gvecs.push(parts);
        }
        for gs in &gp.stores {
            let InstData::Store { addr, offset, .. } = *f.inst(gs.inst0) else { unreachable!() };
            let a = em.uni(f, addr, Ctx::Body);
            let flags = gs.flags.widened();
            for u in 0..uf {
                let v = gvecs[gs.val][u as usize];
                let si = f.make_inst(InstData::Store { flags, value: v, addr: a, offset: offset + vec_bytes * u as i32 }, &[]);
                em.vb_insts.push(si);
            }
        }
    } else if plan.part_major {
        for u in 0..uf {
            em.emit_body(f, u..u + 1);
        }
    } else if let Some(pairs) = &plan.narrow {
        pairs.emit(f, &mut em);
    } else {
        em.emit_body(f, 0..uf);
    }
    // Reductions.
    let mut vacc_next: Vec<[Value; MAX_UF]> = vec![[Value::INVALID; MAX_UF]; hparams.len()];
    let mut acc_init: Vec<[Value; MAX_UF]> = vec![[Value::INVALID; MAX_UF]; hparams.len()];
    for (k, pk) in plan.params.iter().enumerate() {
        match *pk {
            ParamKind::Red { op, x, upd } => {
                let t = lane_ty_of(f, upd);
                let shape = red_shape(f, k);
                let vty = shape.vec_type();
                if let Some(Widen::Product { a, b, signed }) = plan.widen[k] {
                    for u in 0..uf {
                        vacc_next[k][u as usize] = em.emit_product_chain(f, a, b, signed, u, vacc[k][u as usize]);
                    }
                    let init = em.vconst_of(f, vty, 0, 0);
                    acc_init[k] = [init; MAX_UF];
                    continue;
                }
                if let Some(Widen::WordSquare { src }) = plan.widen[k] {
                    for u in 0..uf {
                        vacc_next[k][u as usize] = em.emit_word_square(f, src, u, vacc[k][u as usize]);
                    }
                    let init = em.vconst_of(f, vty, 0, 0);
                    acc_init[k] = [init; MAX_UF];
                    continue;
                }
                // NEON `ExtendMask` accumulates signed 0/-1 directly and flips sign in `mid`; x86 normalizes to 0/1 for `psadbw`.
                let neg_acc = matches!(plan.widen[k], Some(Widen::ExtendMask { .. }))
                    && !plan.psadbw_widen
                    && plan.vec_bits == 128;
                let (update_op, input, raw_mask_sub, raw_mask_inv) = if neg_acc {
                    (BinaryOp::Iadd, x, false, false)
                } else if plan.widen[k].is_none()
                    && matches!(op, BinaryOp::Iadd | BinaryOp::Isub)
                    && let Some((arg, inv)) = mask_count_arg(f, x)
                    && let Some(&Kind::Mask(mw)) = plan.kinds.get(&arg)
                    && mw == t.bits()
                {
                    // A true vector comparison lane is -1, not 1.
                    (if op == BinaryOp::Iadd { BinaryOp::Isub } else { BinaryOp::Iadd }, arg, true, inv)
                } else {
                    (op, x, false, false)
                };
                // Initial accumulators: zero for sums (r0 added at the end),
                // splat(r0) for min/max.
                let init = match op {
                    BinaryOp::Iadd | BinaryOp::Isub => em.vconst_of(f, vty, 0, 0),
                    _ => push(f, &mut em.vph_insts, InstData::Splat { shape, arg: em.gparams[k] }, vty),
                };
                let active_bits = vf * t.bits();
                let partial_mask = (plan.widen[k].is_none() && active_bits < 128).then(|| {
                    let mask_bits = (1u128 << active_bits) - 1;
                    em.vconst(f, mask_bits)
                });
                let biased = plan.widen[k].is_some_and(|w| w.biased_byte_sum(f, plan.psadbw_widen, t));
                let mut vxs = [Value::INVALID; MAX_UF];
                for u in 0..uf {
                    let mut vx = match plan.widen[k] {
                        Some(Widen::Masked { flags, base, stride }) => em.masked_sum(f, flags, base, stride, u),
                        Some(Widen::Extend { src, signed }) => {
                            let mut narrow = em.vec(f, src, u);
                            let from = f.value_type(src);
                            let narrow_bits = vf * from.bits();
                            if narrow_bits < plan.vec_bits {
                                if narrow_bits < 128 {
                                    let pm = em.vconst(f, (1u128 << narrow_bits) - 1);
                                    let nshape = em.plan.shape_for(from);
                                    narrow = push(
                                        f,
                                        &mut em.vb_insts,
                                        InstData::VBinary { op: BinaryOp::Band, shape: nshape, args: [narrow, pm] },
                                        Type::V128,
                                    );
                                }
                                if plan.vec_bits == 256 {
                                    let z = em.vconst(f, 0);
                                    narrow = push(f, &mut em.vb_insts, InstData::VConcat { args: [narrow, z] }, Type::V256);
                                }
                            }
                            let to = if narrow_acc(k) {
                                Type::I32
                            } else if em.plan.psadbw_widen && !signed && from == Type::I8 && t == Type::I32 {
                                Type::I64
                            } else {
                                t
                            };
                            if biased {
                                // The widening plan fills the vector with bytes. Flipping the
                                // sign bit adds 128 to each signed value, making PSADBW against
                                // zero legal. Correct the bias once in the middle block.
                                debug_assert_eq!(narrow_bits, plan.vec_bits);
                                let shape = plan.shape_for(Type::I8);
                                let mask = em.vsplat_const(f, shape, 128);
                                narrow = push(
                                    f,
                                    &mut em.vb_insts,
                                    InstData::VBinary { op: BinaryOp::Bxor, shape, args: [narrow, mask] },
                                    vty,
                                );
                            }
                            em.widen_pairs(f, narrow, from, to, signed && !biased)
                        }
                        Some(Widen::ExtendMask { mask, mask_w, invert }) => {
                            let from = Type::int(mask_w).unwrap();
                            let mshape = em.plan.shape_for(from);
                            let mvty = mshape.vec_type();
                            let mut m = em.vecs[&f.resolve(mask)][u as usize];
                            if invert {
                                m = push(f, &mut em.vb_insts, InstData::VUnary { op: UnaryOp::Bnot, shape: mshape, arg: m }, mvty);
                            }
                            if neg_acc {
                                em.widen_pairs(f, m, from, t, true)
                            } else {
                                let ones = em.vsplat_const(f, mshape, 1);
                                let b01 = push(
                                    f,
                                    &mut em.vb_insts,
                                    InstData::VBinary { op: BinaryOp::Band, shape: mshape, args: [m, ones] },
                                    mvty,
                                );
                                let to = if em.plan.psadbw_widen && from == Type::I8 && t == Type::I32 {
                                    Type::I64
                                } else {
                                    t
                                };
                                em.widen_pairs(f, b01, from, to, false)
                            }
                        }
                        Some(Widen::ByteSad { a, b }) => {
                            // Express the byte abs-diff without target-specific IR.
                            // The x86 selector folds this cone and the three widening
                            // stages into (v)psadbw, with a qword result per eight bytes.
                            let (a, b) = (em.vec(f, a, u), em.vec(f, b, u));
                            let bs = em.plan.shape_for(Type::I8);
                            let bin = |f: &mut Function, out: &mut Vec<Inst>, op, args| {
                                push(f, out, InstData::VBinary { op, shape: bs, args }, bs.vec_type())
                            };
                            let hi = bin(f, &mut em.vb_insts, BinaryOp::Umax, [a, b]);
                            let lo = bin(f, &mut em.vb_insts, BinaryOp::Umin, [a, b]);
                            let dif = bin(f, &mut em.vb_insts, BinaryOp::Isub, [hi, lo]);
                            em.widen_pairs(f, dif, Type::I8, Type::I64, false)
                        }
                        Some(Widen::Product { .. } | Widen::WordSquare { .. }) => unreachable!("widening product handled above"),
                        Some(Widen::ExtendMasked { mask, src, signed, invert }) => {
                            let from = f.value_type(src);
                            let mshape = em.plan.shape_for(from);
                            let mvty = mshape.vec_type();
                            let mut m = em.vecs[&f.resolve(mask)][u as usize];
                            if invert {
                                m = push(f, &mut em.vb_insts, InstData::VUnary { op: UnaryOp::Bnot, shape: mshape, arg: m }, mvty);
                            }
                            let vs = em.vec(f, src, u);
                            let masked = push(
                                f,
                                &mut em.vb_insts,
                                InstData::VBinary { op: BinaryOp::Band, shape: mshape, args: [vs, m] },
                                mvty,
                            );
                            let to = if em.plan.psadbw_widen && !signed && from == Type::I8 && t == Type::I32 {
                                Type::I64
                            } else {
                                t
                            };
                            em.widen_pairs(f, masked, from, to, signed)
                        }
                        None => {
                            if raw_mask_sub {
                                let mut m = em.vecs[&f.resolve(input)][u as usize];
                                if raw_mask_inv {
                                    m = push(f, &mut em.vb_insts, InstData::VUnary { op: UnaryOp::Bnot, shape, arg: m }, vty);
                                }
                                m
                            } else {
                                em.vec(f, input, u)
                            }
                        }
                    };
                    if let Some(pm) = partial_mask {
                        vx = match op {
                            BinaryOp::Iadd | BinaryOp::Isub => {
                                push(f, &mut em.vb_insts, InstData::VBinary { op: BinaryOp::Band, shape, args: [vx, pm] }, Type::V128)
                            }
                            _ => push(f, &mut em.vb_insts, InstData::VSelect { args: [pm, vx, init] }, Type::V128),
                        };
                    }
                    vxs[u as usize] = vx;
                }
                // `r - a - b` is `r - (a + b)`; the other operations pair with themselves.
                let pair_op = if update_op == BinaryOp::Isub { BinaryOp::Iadd } else { update_op };
                let na = nacc(k);
                for u in 0..na {
                    let mut vx = vxs[u as usize];
                    if na < uf {
                        let hi = vxs[(u + na) as usize];
                        vx = push(f, &mut em.vb_insts, InstData::VBinary { op: pair_op, shape, args: [vx, hi] }, vty);
                    }
                    vacc_next[k][u as usize] =
                        push(f, &mut em.vb_insts, InstData::VBinary { op: update_op, shape, args: [vacc[k][u as usize], vx] }, vty);
                }
                acc_init[k] = [init; MAX_UF];
            }
            ParamKind::ZeroRed { val, .. } => {
                let vt = f.value_type(val);
                let shape = red_shape(f, k);
                let vty = shape.vec_type();
                let active_bits = vf * vt.bits();
                let partial_mask = (active_bits < 128).then(|| em.vconst(f, (1u128 << active_bits) - 1));
                let vvs: SmallVec<[Value; MAX_UF]> = (0..uf)
                    .map(|u| {
                        let vv = em.vec(f, val, u);
                        match partial_mask {
                            Some(pm) => push(f, &mut em.vb_insts, InstData::VBinary { op: BinaryOp::Band, shape, args: [vv, pm] }, Type::V128),
                            None => vv,
                        }
                    })
                    .collect();
                let na = nacc(k);
                for u in 0..na {
                    let mut vv = vvs[u as usize];
                    if na < uf {
                        let hi = vvs[(u + na) as usize];
                        vv = push(f, &mut em.vb_insts, InstData::VBinary { op: BinaryOp::Bor, shape, args: [vv, hi] }, vty);
                    }
                    vacc_next[k][u as usize] =
                        push(f, &mut em.vb_insts, InstData::VBinary { op: BinaryOp::Bor, shape, args: [vacc[k][u as usize], vv] }, vty);
                }
                let z = em.vconst_of(f, vty, 0, 0);
                acc_init[k] = [z; MAX_UF];
            }
            ParamKind::OrderedFpRed { op, x, upd, acc_lhs } => {
                let t = lane_ty_of(f, upd);
                let shape = plan.shape_for(t);
                let mut acc = vacc[k][0];
                for u in 0..uf {
                    let vx = em.vec(f, x, u);
                    for lane in 0..vf {
                        let elem = push(
                            f,
                            &mut em.vb_insts,
                            InstData::ExtractLane { shape, lane: lane as u8, arg: vx },
                            t,
                        );
                        let args = if acc_lhs { [acc, elem] } else { [elem, acc] };
                        acc = push(f, &mut em.vb_insts, InstData::Binary { op, args }, t);
                    }
                }
                vacc_next[k][0] = acc;
                acc_init[k][0] = em.gparams[k];
            }
            _ => {}
        }
    }
    // Multi-group pointer-IV promotion (AArch64 only): classify and rewrite
    // before the latch, since extra pointer block params must exist before the
    // loop/init edge arguments are formed.
    let mut multi_promo: Option<MultiPromo> = None;
    let multi_eligible = plan.aarch64
        && plan.group == 1
        && plan.triple.is_none()
        && plan.stride2_pairs.is_empty()
        && plan.stride2_store_pairs.is_empty()
        && plan.params.iter().filter(|pk| matches!(pk, ParamKind::Ind { .. })).count() == 1
        && step == 1
        && ivt == f.ptr_ty();
    if multi_eligible {
        let iv_param = em.vparams[plan.iv];
        let in_vb = |f: &Function, insts: &[Inst], v: Value| -> bool {
            let v = f.resolve(v);
            match f.value_def(v) {
                ValueDef::Param(b, _) => b == vb,
                ValueDef::Result(di, _) => insts.contains(&di),
                ValueDef::Alias(_) => false,
            }
        };
        let mut scale_insts: SmallVec<[(Inst, Value, u32); 4]> = SmallVec::new();
        let mut ok = true;
        for &inst in &em.vb_insts {
            let mut uses_iv = false;
            f.for_each_arg(inst, |a| {
                if f.resolve(a) == iv_param {
                    uses_iv = true;
                }
            });
            if !uses_iv {
                continue;
            }
            match *f.inst(inst) {
                InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } if f.value_type(f.first_result(inst)) == ivt => {
                    let (ra, rb) = (f.resolve(a), f.resolve(b));
                    let other = if ra == iv_param && rb != iv_param {
                        rb
                    } else if rb == iv_param && ra != iv_param {
                        ra
                    } else {
                        ok = false;
                        break;
                    };
                    if in_vb(f, &em.vb_insts, other) {
                        ok = false;
                        break;
                    }
                }
                InstData::Binary { op: BinaryOp::Ishl, args: [a, b] }
                    if f.resolve(a) == iv_param
                        && f.value_type(f.first_result(inst)) == ivt
                        && let Some((_, s)) = iconst_of(f, b)
                        && (1..=3).contains(&s) =>
                {
                    scale_insts.push((inst, f.first_result(inst), s as u32));
                }
                InstData::Binary { op: BinaryOp::Imul, args: [a, b] } if f.value_type(f.first_result(inst)) == ivt => {
                    let (ra, rb) = (f.resolve(a), f.resolve(b));
                    let k = if ra == iv_param {
                        iconst_of(f, rb)
                    } else if rb == iv_param {
                        iconst_of(f, ra)
                    } else {
                        None
                    };
                    if let Some((_, c)) = k
                        && c.is_power_of_two()
                        && (1..=3).contains(&c.trailing_zeros())
                    {
                        scale_insts.push((inst, f.first_result(inst), c.trailing_zeros()));
                    } else {
                        ok = false;
                        break;
                    }
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        let mut all_addr: SmallVec<[(Inst, Value, Value, u32); 8]> = SmallVec::new();
        let mut all_addr_insts: SmallVec<[Inst; 8]> = SmallVec::new();
        if ok {
            for &inst in &em.vb_insts {
                let is_scale_def = scale_insts.iter().any(|&(si, _, _)| si == inst);
                let mut matched_scale: Option<(Value, u32)> = None;
                let mut multi = false;
                f.for_each_arg(inst, |a| {
                    let a = f.resolve(a);
                    for &(_, sv, sh) in &scale_insts {
                        if f.resolve(sv) == a {
                            if matched_scale.is_some() {
                                multi = true;
                            }
                            matched_scale = Some((f.resolve(sv), sh));
                        }
                    }
                });
                if multi {
                    ok = false;
                    break;
                }
                if let Some((sv, sh)) = matched_scale {
                    match *f.inst(inst) {
                        InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }
                            if f.value_type(f.first_result(inst)) == ivt =>
                        {
                            let (ra, rb) = (f.resolve(a), f.resolve(b));
                            let other = if ra == sv && rb != sv {
                                rb
                            } else if rb == sv && ra != sv {
                                ra
                            } else {
                                ok = false;
                                break;
                            };
                            if in_vb(f, &em.vb_insts, other) {
                                ok = false;
                                break;
                            }
                            all_addr.push((inst, f.first_result(inst), other, sh));
                            all_addr_insts.push(inst);
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                } else if is_scale_def {
                    continue;
                } else {
                    let mut uses_iv = false;
                    f.for_each_arg(inst, |a| {
                        if f.resolve(a) == iv_param {
                            uses_iv = true;
                        }
                    });
                    if uses_iv {
                        match *f.inst(inst) {
                            InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }
                                if f.value_type(f.first_result(inst)) == ivt =>
                            {
                                let (ra, rb) = (f.resolve(a), f.resolve(b));
                                let other = if ra == iv_param && rb != iv_param {
                                    rb
                                } else if rb == iv_param && ra != iv_param {
                                    ra
                                } else {
                                    ok = false;
                                    break;
                                };
                                if in_vb(f, &em.vb_insts, other) {
                                    ok = false;
                                    break;
                                }
                                all_addr.push((inst, f.first_result(inst), other, 0));
                                all_addr_insts.push(inst);
                            }
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
            }
        }
        if ok {
            let mut used: FxHashMap<Value, ()> = FxHashMap::default();
            for &inst in &em.vb_insts {
                if scale_insts.iter().any(|&(si, _, _)| si == inst) || all_addr_insts.contains(&inst) {
                    continue;
                }
                for a in f.inst_args(inst) {
                    used.insert(f.resolve(a), ());
                }
            }
            let mut groups: SmallVec<[MultiGroup; 4]> = SmallVec::new();
            for &(inst, av, base, shift) in &all_addr {
                if !used.contains_key(&av) {
                    continue;
                }
                if let Some(g) = groups.iter_mut().find(|g| g.base == base && g.shift == shift) {
                    g.entries.push((inst, av));
                } else if groups.len() == 4 {
                    ok = false;
                    break;
                } else {
                    let mut entries: SmallVec<[(Inst, Value); 4]> = SmallVec::new();
                    entries.push((inst, av));
                    groups.push(MultiGroup { base, shift, entries });
                }
            }
            if ok && groups.len() > 1 {
                let max_shift = groups.iter().map(|g| g.shift).max().unwrap_or(0);
                let p0_zero = iconst_of(f, p0).is_some_and(|(_, c)| c == 0);
                let no_wrap = if max_shift == 0 {
                    true
                } else {
                    let bound_ok = match plan.cc {
                        IntCC::Ult => true,
                        IntCC::Ne => p0_zero,
                        _ => false,
                    };
                    bound_ok && crate::instcombine::umax_upto(f, n, 0, 4) <= mask(ivt, u128::MAX) / (1u128 << max_shift)
                };
                if no_wrap {
                    let mut control = 0usize;
                    for g in 1..groups.len() {
                        if groups[g].shift > groups[control].shift {
                            control = g;
                        }
                    }
                    let mut ptr_params: SmallVec<[Value; 4]> = SmallVec::new();
                    ptr_params.push(iv_param);
                    for _ in 1..groups.len() {
                        ptr_params.push(f.append_block_param(vb, ivt));
                    }
                    let mut shift_vals: SmallVec<[(u32, Value); 4]> = SmallVec::new();
                    let mut vph_shift = |f: &mut Function, em: &mut Emitter, sh: u32| -> Value {
                        if let Some(&(_, v)) = shift_vals.iter().find(|&&(s, _)| s == sh) {
                            return v;
                        }
                        let v = konst(f, &mut em.vph_insts, ivt, sh as u128);
                        shift_vals.push((sh, v));
                        v
                    };
                    let mut ptr_init: SmallVec<[Value; 4]> = SmallVec::new();
                    for grp in &groups {
                        let init = if p0_zero {
                            grp.base
                        } else if grp.shift == 0 {
                            push(f, &mut em.vph_insts, InstData::Binary { op: BinaryOp::Iadd, args: [grp.base, p0] }, ivt)
                        } else {
                            let sh = vph_shift(f, &mut em, grp.shift);
                            let off0 = push(f, &mut em.vph_insts, InstData::Binary { op: BinaryOp::Ishl, args: [p0, sh] }, ivt);
                            push(f, &mut em.vph_insts, InstData::Binary { op: BinaryOp::Iadd, args: [grp.base, off0] }, ivt)
                        };
                        ptr_init.push(init);
                    }
                    let ctrl = &groups[control];
                    let ptr_end = if ctrl.shift == 0 {
                        push(f, &mut em.vph_insts, InstData::Binary { op: BinaryOp::Iadd, args: [ctrl.base, ind_end[plan.iv]] }, ivt)
                    } else {
                        let sh = vph_shift(f, &mut em, ctrl.shift);
                        let off_end = push(f, &mut em.vph_insts, InstData::Binary { op: BinaryOp::Ishl, args: [ind_end[plan.iv], sh] }, ivt);
                        push(f, &mut em.vph_insts, InstData::Binary { op: BinaryOp::Iadd, args: [ctrl.base, off_end] }, ivt)
                    };
                    for (g, grp) in groups.iter().enumerate() {
                        for &(_, av) in &grp.entries {
                            f.replace_uses(av, ptr_params[g]);
                        }
                    }
                    let dead: SmallVec<[Inst; 8]> =
                        scale_insts.iter().map(|&(si, _, _)| si).chain(all_addr_insts.iter().copied()).collect();
                    em.vb_insts.retain(|i| !dead.contains(i));
                    for &inst in &em.vb_insts {
                        let args = f.inst_args(inst);
                        let mapped: SmallVec<[Value; 4]> = args.iter().map(|&v| f.resolve(v)).collect();
                        if mapped.iter().zip(args.iter()).any(|(a, b)| a != b) {
                            let mut k = 0;
                            f.map_args(inst, |_| {
                                let r = mapped[k];
                                k += 1;
                                r
                            });
                        }
                    }
                    let mut last_pos: SmallVec<[Option<usize>; 4]> = (0..groups.len()).map(|_| None).collect();
                    for (pos, &inst) in em.vb_insts.iter().enumerate() {
                        for a in f.inst_args(inst) {
                            let a = f.resolve(a);
                            for (g, &p) in ptr_params.iter().enumerate() {
                                if a == p {
                                    last_pos[g] = Some(pos);
                                }
                            }
                        }
                    }
                    let old_len = em.vb_insts.len();
                    let mut adds: Vec<SmallVec<[(Inst, Inst); 2]>> = (0..=old_len).map(|_| SmallVec::new()).collect();
                    let mut ptr_next: SmallVec<[Value; 4]> = SmallVec::new();
                    for (g, grp) in groups.iter().enumerate() {
                        let pos = last_pos[g].expect("live pointer group has a use");
                        let (ci, inc) = make_const(f, ivt, mask(ivt, (vw as u128) << grp.shift)).expect("scalar constant");
                        let ai = f.make_inst(InstData::Binary { op: BinaryOp::Iadd, args: [ptr_params[g], inc] }, &[ivt]);
                        ptr_next.push(f.first_result(ai));
                        adds[pos + 1].push((ci, ai));
                    }
                    let old = std::mem::take(&mut em.vb_insts);
                    let mut new_vb = Vec::with_capacity(old.len() + 2 * groups.len());
                    for (idx, inst) in old.into_iter().enumerate() {
                        new_vb.push(inst);
                        for &(ci, ai) in &adds[idx + 1] {
                            new_vb.push(ci);
                            new_vb.push(ai);
                        }
                    }
                    em.vb_insts = new_vb;
                    multi_promo = Some(MultiPromo { ptr_next, ptr_init, control, ptr_end });
                }
            }
        }
    }

    // Vector loop latch.
    let mut next_iv = vec![Value::INVALID; hparams.len()];
    for (k, pk) in plan.params.iter().enumerate() {
        if let ParamKind::Ind { step } = *pk {
            if multi_promo.is_some() && k == plan.iv {
                continue;
            }
            let t = ptys[k];
            let inc = konst(f, &mut em.vb_insts, t, mask(t, (step as i128 * vw as i128) as u128));
            next_iv[k] = push(f, &mut em.vb_insts, InstData::Binary { op: BinaryOp::Iadd, args: [em.vparams[k], inc] }, t);
        }
    }
    if multi_promo.is_some() {
        next_iv[plan.iv] = ind_end[plan.iv];
    }
    let cont = if let Some(m) = &multi_promo {
        push(f, &mut em.vb_insts, InstData::Icmp { cc: IntCC::Ne, args: [m.ptr_next[m.control], m.ptr_end] }, Type::I8)
    } else {
        push(f, &mut em.vb_insts, InstData::Icmp { cc: IntCC::Ne, args: [next_iv[plan.iv], ind_end[plan.iv]] }, Type::I8)
    };
    let mut loop_args: Vec<Value> = Vec::new();
    let mut init_args: Vec<Value> = Vec::new();
    let mut iv_loop_pos: Option<usize> = None;
    for (k, pk) in plan.params.iter().enumerate() {
        match pk {
            ParamKind::Ind { .. } => {
                if k == plan.iv {
                    if let Some(m) = &multi_promo {
                        loop_args.push(m.ptr_next[0]);
                        init_args.push(m.ptr_init[0]);
                    } else {
                        iv_loop_pos = Some(init_args.len());
                        loop_args.push(next_iv[k]);
                        init_args.push(em.gparams[k]);
                    }
                } else {
                    loop_args.push(next_iv[k]);
                    init_args.push(em.gparams[k]);
                }
            }
            ParamKind::Red { .. } | ParamKind::ZeroRed { .. } | ParamKind::OrderedFpRed { .. } => {
                for u in 0..nacc(k) as usize {
                    loop_args.push(vacc_next[k][u]);
                    init_args.push(acc_init[k][u]);
                }
            }
            ParamKind::Same => {}
        }
    }
    if let Some(m) = &multi_promo {
        for g in 1..m.ptr_next.len() {
            loop_args.push(m.ptr_next[g]);
            init_args.push(m.ptr_init[g]);
        }
    }
    let then_dest = f.block_call(vb, &loop_args);
    let else_dest = f.block_call(mid, &[]);
    let bi = f.make_inst(InstData::Brif { cond: cont, then_dest, else_dest }, &[]);
    em.vb_insts.push(bi);

    // Promote single-base `[base + iv*esz]` to direct pointer IV when `K*esz` cannot wrap.
    if multi_promo.is_none()
        && plan.params.iter().filter(|pk| matches!(pk, ParamKind::Ind { .. })).count() == 1
        && step == 1
        && ivt == f.ptr_ty()
        && let Some(iv_pos) = iv_loop_pos
        && let Some(iv_next_inst) = f.value_inst(next_iv[plan.iv])
        && let Some(cont_inst) = f.value_inst(cont)
    {
        let iv_param = em.vparams[plan.iv];
        let iv_next = next_iv[plan.iv];
        let in_vb = |v: Value| -> bool {
            let v = f.resolve(v);
            match f.value_def(v) {
                ValueDef::Param(b, _) => b == vb,
                ValueDef::Result(di, _) => em.vb_insts.contains(&di),
                ValueDef::Alias(_) => false,
            }
        };
        let mut scale_shifts: SmallVec<[(Inst, Value, u32); 4]> = SmallVec::new();
        let mut addr_insts: SmallVec<[(Inst, Value, Value, u32); 4]> = SmallVec::new();
        let mut ok = true;
        for &inst in &em.vb_insts {
            if inst == iv_next_inst || inst == cont_inst || inst == bi {
                continue;
            }
            let mut uses_iv = false;
            let mut uses_next = false;
            f.for_each_arg(inst, |a| {
                let a = f.resolve(a);
                if a == iv_param { uses_iv = true; }
                if a == iv_next { uses_next = true; }
            });
            if uses_next {
                ok = false;
                break;
            }
            if !uses_iv {
                continue;
            }
            match *f.inst(inst) {
                InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } if f.value_type(f.first_result(inst)) == ivt => {
                    let (ra, rb) = (f.resolve(a), f.resolve(b));
                    let other = if ra == iv_param && rb != iv_param {
                        rb
                    } else if rb == iv_param && ra != iv_param {
                        ra
                    } else {
                        ok = false;
                        break;
                    };
                    if in_vb(other) {
                        ok = false;
                        break;
                    }
                    addr_insts.push((inst, f.first_result(inst), other, 0));
                }
                InstData::Binary { op: BinaryOp::Ishl, args: [a, b] }
                    if f.resolve(a) == iv_param
                        && f.value_type(f.first_result(inst)) == ivt
                        && let Some((_, s)) = iconst_of(f, b)
                        && (1..=3).contains(&s) =>
                {
                    scale_shifts.push((inst, f.first_result(inst), s as u32));
                }
                InstData::Binary { op: BinaryOp::Imul, args: [a, b] }
                    if f.value_type(f.first_result(inst)) == ivt =>
                {
                    let (ra, rb) = (f.resolve(a), f.resolve(b));
                    let k = if ra == iv_param { iconst_of(f, rb) } else if rb == iv_param { iconst_of(f, ra) } else { None };
                    if let Some((_, c)) = k && c.is_power_of_two() && (1..=3).contains(&c.trailing_zeros()) {
                        scale_shifts.push((inst, f.first_result(inst), c.trailing_zeros()));
                    } else {
                        ok = false;
                        break;
                    }
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && !scale_shifts.is_empty() {
            for &inst in &em.vb_insts {
                if inst == iv_next_inst || inst == cont_inst || inst == bi {
                    continue;
                }
                let mut matched_scale: Option<(Value, u32)> = None;
                let mut multi = false;
                f.for_each_arg(inst, |a| {
                    let a = f.resolve(a);
                    if let Some(&(_, sv, sh)) = scale_shifts.iter().find(|&&(_, sv, _)| sv == a) {
                        if matched_scale.is_some() { multi = true; }
                        matched_scale = Some((sv, sh));
                    }
                });
                if multi {
                    ok = false;
                    break;
                }
                let Some((sv, sh)) = matched_scale else { continue };
                match *f.inst(inst) {
                    InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } if f.value_type(f.first_result(inst)) == ivt => {
                        let (ra, rb) = (f.resolve(a), f.resolve(b));
                        let other = if ra == sv { rb } else { ra };
                        if in_vb(other) {
                            ok = false;
                            break;
                        }
                        addr_insts.push((inst, f.first_result(inst), other, sh));
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
        }
        if ok
            && let Some(&(_, _, base, shift)) = addr_insts.first()
            && addr_insts.iter().all(|&(_, _, b, sh)| b == base && sh == shift)
        {
            let esz = 1u128 << shift;
            let ptr_max = mask(ivt, u128::MAX);
            let no_wrap = if shift == 0 {
                true
            } else {
                let bound_ok = match plan.cc {
                    IntCC::Ult => true,
                    IntCC::Ne => iconst_of(f, p0).is_some_and(|(_, c)| c == 0),
                    _ => false,
                };
                bound_ok && crate::instcombine::umax_upto(f, n, 0, 4) <= ptr_max / esz
            };
            if no_wrap {
                let p0_zero = iconst_of(f, p0).is_some_and(|(_, c)| c == 0);
                let (ptr_init, ptr_end) = if shift == 0 {
                    let init = if p0_zero {
                        base
                    } else {
                        push(f, &mut em.vph_insts, InstData::Binary { op: BinaryOp::Iadd, args: [base, p0] }, ivt)
                    };
                    let end = push(f, &mut em.vph_insts, InstData::Binary { op: BinaryOp::Iadd, args: [base, ind_end[plan.iv]] }, ivt);
                    (init, end)
                } else {
                    let sh = konst(f, &mut em.vph_insts, ivt, shift as u128);
                    let init = if p0_zero {
                        base
                    } else {
                        let off0 = push(f, &mut em.vph_insts, InstData::Binary { op: BinaryOp::Ishl, args: [p0, sh] }, ivt);
                        push(f, &mut em.vph_insts, InstData::Binary { op: BinaryOp::Iadd, args: [base, off0] }, ivt)
                    };
                    let off_end = push(f, &mut em.vph_insts, InstData::Binary { op: BinaryOp::Ishl, args: [ind_end[plan.iv], sh] }, ivt);
                    let end = push(f, &mut em.vph_insts, InstData::Binary { op: BinaryOp::Iadd, args: [base, off_end] }, ivt);
                    (init, end)
                };
                init_args[iv_pos] = ptr_init;
                let addr_vals: SmallVec<[Value; 4]> = addr_insts.iter().map(|&(_, av, _, _)| av).collect();
                let dead_insts: SmallVec<[Inst; 8]> = addr_insts
                    .iter()
                    .map(|&(ai, _, _, _)| ai)
                    .chain(scale_shifts.iter().map(|&(si, _, _)| si))
                    .collect();
                for &inst in &em.vb_insts {
                    if dead_insts.contains(&inst) {
                        continue;
                    }
                    f.map_args(inst, |v| if addr_vals.contains(&v) { iv_param } else { v });
                }
                em.vb_insts.retain(|i| !dead_insts.contains(i));
                let pos_next = em.vb_insts.iter().position(|&i| i == iv_next_inst).unwrap();
                let (inc_i, new_inc) = make_const(f, ivt, mask(ivt, (vw as u128) << shift)).expect("scalar constant");
                em.vb_insts.insert(pos_next, inc_i);
                *f.inst_mut(iv_next_inst) = InstData::Binary { op: BinaryOp::Iadd, args: [iv_param, new_inc] };
                *f.inst_mut(cont_inst) = InstData::Icmp { cc: IntCC::Ne, args: [iv_next, ptr_end] };
                next_iv[plan.iv] = ind_end[plan.iv];
            }
        }
    }

    // ---- middle block: reduce, re-enter the scalar loop.
    let mut mid_insts: Vec<Inst> = Vec::new();
    // The parts' accumulators as one: `(a0 op a1) op (a2 op a3)`.
    let join = |f: &mut Function, out: &mut Vec<Inst>, op: BinaryOp, shape: VecShape, parts: &[Value; MAX_UF], n: u32| {
        let vty = shape.vec_type();
        let mut vs: SmallVec<[Value; MAX_UF]> = parts[..n as usize].iter().copied().collect();
        while vs.len() > 1 {
            vs = vs.chunks(2).map(|c| match *c {
                [a, b] => push(f, out, InstData::VBinary { op, shape, args: [a, b] }, vty),
                _ => c[0],
            }).collect();
        }
        vs[0]
    };
    let mut final_args: Vec<Value> = Vec::new();
    for (k, pk) in plan.params.iter().enumerate() {
        match *pk {
            ParamKind::Ind { .. } => final_args.push(next_iv[k]),
            ParamKind::Same => final_args.push(em.gparams[k]),
            ParamKind::Red { op, upd, .. } => {
                let t = lane_ty_of(f, upd);
                let shape = red_shape(f, k);
                let comb = if op == BinaryOp::Isub { BinaryOp::Iadd } else { op };
                let v = join(f, &mut mid_insts, comb, shape, &vacc_next[k], nacc(k));
                let r = if narrow_acc(k) {
                    let r = push(f, &mut mid_insts, InstData::VReduce { op: comb, shape, arg: v }, Type::I32);
                    push(f, &mut mid_insts, InstData::Unary { op: UnaryOp::Uext, ty: t, arg: r }, t)
                } else {
                    push(f, &mut mid_insts, InstData::VReduce { op: comb, shape, arg: v }, t)
                };
                let r = if plan.widen[k].is_some_and(|w| w.biased_byte_sum(f, plan.psadbw_widen, t)) {
                    let count = if ivt == t {
                        kv
                    } else {
                        let op = if ivt.bits() > t.bits() { UnaryOp::Trunc } else { UnaryOp::Uext };
                        push(f, &mut mid_insts, InstData::Unary { op, ty: t, arg: kv }, t)
                    };
                    let shift = konst(f, &mut mid_insts, t, 7);
                    let bias = push(f, &mut mid_insts, InstData::Binary { op: BinaryOp::Ishl, args: [count, shift] }, t);
                    // For subtraction the vector has accumulated the negated sum.
                    let correction = if op == BinaryOp::Isub { BinaryOp::Iadd } else { BinaryOp::Isub };
                    push(f, &mut mid_insts, InstData::Binary { op: correction, args: [r, bias] }, t)
                } else {
                    r
                };
                let neg_acc = matches!(plan.widen[k], Some(Widen::ExtendMask { .. }))
                    && !plan.psadbw_widen
                    && plan.vec_bits == 128;
                let fin = match op {
                    BinaryOp::Iadd if neg_acc => {
                        push(f, &mut mid_insts, InstData::Binary { op: BinaryOp::Isub, args: [em.gparams[k], r] }, t)
                    }
                    BinaryOp::Iadd | BinaryOp::Isub => {
                        push(f, &mut mid_insts, InstData::Binary { op: BinaryOp::Iadd, args: [em.gparams[k], r] }, t)
                    }
                    _ => r,
                };
                final_args.push(fin);
            }
            ParamKind::ZeroRed { kind, val, .. } => {
                let vt = f.value_type(val);
                let shape = red_shape(f, k);
                let pt = ptys[k];
                let v = join(f, &mut mid_insts, BinaryOp::Bor, shape, &vacc_next[k], nacc(k));
                let rmax = push(f, &mut mid_insts, InstData::VReduce { op: BinaryOp::Umax, shape, arg: v }, vt);
                let z = konst(f, &mut mid_insts, vt, 0);
                let fin = match kind {
                    ZeroRedKind::AllZeroAnd => {
                        let az = push(f, &mut mid_insts, InstData::Icmp { cc: IntCC::Eq, args: [rmax, z] }, Type::I8);
                        push(f, &mut mid_insts, InstData::Binary { op: BinaryOp::Band, args: [em.gparams[k], az] }, pt)
                    }
                    ZeroRedKind::AllZeroSelect => {
                        let az = push(f, &mut mid_insts, InstData::Icmp { cc: IntCC::Eq, args: [rmax, z] }, Type::I8);
                        let pz = konst(f, &mut mid_insts, pt, 0);
                        push(f, &mut mid_insts, InstData::Select { cond: az, args: [em.gparams[k], pz] }, pt)
                    }
                    ZeroRedKind::AnyNonZeroOr => {
                        let nz = push(f, &mut mid_insts, InstData::Icmp { cc: IntCC::Ne, args: [rmax, z] }, Type::I8);
                        push(f, &mut mid_insts, InstData::Binary { op: BinaryOp::Bor, args: [em.gparams[k], nz] }, pt)
                    }
                    ZeroRedKind::AnyNonZeroSelect => {
                        let nz = push(f, &mut mid_insts, InstData::Icmp { cc: IntCC::Ne, args: [rmax, z] }, Type::I8);
                        let p1 = konst(f, &mut mid_insts, pt, 1);
                        push(f, &mut mid_insts, InstData::Select { cond: nz, args: [p1, em.gparams[k]] }, pt)
                    }
                };
                final_args.push(fin);
            }
            ParamKind::OrderedFpRed { .. } => final_args.push(vacc_next[k][0]),
        }
    }
    let dest = f.block_call(rest, &final_args);
    let j = match &plan.exit {
        None => f.make_inst(InstData::Jump { dest }, &[]),
        // The test of the last vector iteration, on the value its induction reached.
        Some(BottomExit { block, args, .. }) => {
            let stay = push(f, &mut mid_insts, InstData::Icmp { cc: plan.cc, args: [next_iv[plan.iv], n] }, Type::I8);
            let args: SmallVec<[Value; 4]> = args.iter().map(|a| match *a {
                ExitArg::Inv(v) => v,
                ExitArg::Next(k) => final_args[k],
            }).collect();
            let leave = f.block_call(*block, &args);
            f.make_inst(InstData::Brif { cond: stay, then_dest: dest, else_dest: leave }, &[])
        }
    };
    mid_insts.push(j);
    // Vector preheader.
    let dest = f.block_call(vb, &init_args);
    let j = f.make_inst(InstData::Jump { dest }, &[]);
    em.vph_insts.push(j);
    // Guard terminator.
    let then_dest = f.block_call(vph, &[]);
    let t = match guard {
        Some(cond) => {
            let else_dest = f.block_call(rest, &em.gparams.clone());
            InstData::Brif { cond, then_dest, else_dest }
        }
        None => InstData::Jump { dest: then_dest },
    };
    em.g_insts.push(f.make_inst(t, &[]));

    f.blocks[gblocks[gblocks.len() - 1].index()].insts = std::mem::take(&mut em.g_insts);
    f.blocks[vph.index()].insts = std::mem::take(&mut em.vph_insts);
    f.blocks[vb.index()].insts = std::mem::take(&mut em.vb_insts);
    f.blocks[mid.index()].insts = mid_insts;
    if bounded.is_some() {
        // All but the test that picks a version: every path makes it.
        let picks = usize::from(ordinary.is_some());
        for &b in gblocks[picks..].iter().chain(&[vph, vb, mid]) {
            f.blocks[b.index()].aside = true;
        }
    }
    let pos = f.layout.iter().position(|&x| x == rest).unwrap();
    f.layout.splice(pos..pos, gblocks.into_iter().chain([vph, vb, mid]));
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptLevel::{O2, O3};
    use crate::test_util::{body, check_buf_kernel, check_shared_buf_kernel, fill_bytes, opt, opt_target, parse};
    use forge_interp::{Interpreter, LogEntry, Trap, Val};
    use forge_ir::verify::verify_module;

    const FOLD_LENS: [i64; 14] = [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 32, 33, 65];
    const S32_LOW_IDX: [u8; 16] = [16, 16, 16, 16, 0, 1, 2, 3, 16, 16, 16, 16, 4, 5, 6, 7];
    const S32_HIGH_IDX: [u8; 16] = [16, 16, 16, 16, 8, 9, 10, 11, 16, 16, 16, 16, 12, 13, 14, 15];

    const LOOP: &str = r#"
func @kernel(i64, i64, i64) export {
block0(dst: i64, src: i64, n: i64):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  shift = iconst.i64 2
  offset = ishl i, shift
  from = iadd src, offset
  to = iadd dst, offset
  x = load.i32 aligned from
  seven = iconst.i32 7
  y = iadd x, seven
  store aligned y, to
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
"#;

    /// Builds a standard top-tested `i: 0..n` counted loop kernel `@kernel`.
    #[allow(clippy::too_many_arguments)]
    fn counted_loop(
        sig: &str,
        ret: &str,
        attrs: &str,
        args: &str,
        pre: &str,
        extra_init: &str,
        extra_hdr: &str,
        body_ir: &str,
        extra_next: &str,
        exit: &str,
    ) -> String {
        let ret_s = if ret.is_empty() { String::new() } else { format!(" -> {ret}") };
        format!(
            "func @kernel({sig}){ret_s} export {{\n{attrs}block0({args}):\n  zero = iconst.i64 0\n{pre}  jump block1(zero{extra_init})\nblock1(i: i64{extra_hdr}):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n{body_ir}  one = iconst.i64 1\n  next = iadd i, one\n  jump block1(next{extra_next})\nblock3:\n  {exit}\n}}\n"
        )
    }

    fn vec_opt(
        src: &str,
        level: crate::OptLevel,
        aarch64: bool,
        x86_64: bool,
        dot: bool,
    ) -> (Module, Module, bool) {
        let orig = parse(src);
        let mut opt_m = orig.clone();
        opt_m.decls.aarch64 = aarch64;
        opt_m.decls.x86_64 = x86_64;
        opt_m.decls.dot_product = dot;
        let cx = PassCtx { decls: &opt_m.decls, level, attrs: None };
        let k = opt_m.decls.func_by_name("kernel").unwrap();
        let changed = crate::run_pass("loop_vectorize", opt_m.bodies[k.index()].as_mut().unwrap(), &cx);
        verify_module(&opt_m).unwrap_or_else(|e| panic!("{e}\n{}", opt_m.body(k).unwrap()));
        (orig, opt_m, changed)
    }

    fn vec_o2(src: &str) -> (Module, Module, bool) {
        vec_opt(src, O2, false, false, false)
    }

    fn count_insts(f: &Function, pred: impl Fn(&InstData) -> bool) -> usize {
        f.layout_insts().filter(|&(_, i)| pred(f.inst(i))).count()
    }

    fn vector_ops(m: &Module) -> Vec<InstData> {
        let f = body(m, "kernel");
        f.layout_insts()
            .map(|(_, i)| *f.inst(i))
            .filter(|d| matches!(d, InstData::VBinary { .. } | InstData::VSelect { .. }))
            .collect()
    }

    fn kernel_loads(m: &Module, elem: Type) -> (usize, usize) {
        let f = body(m, "kernel");
        (
            count_insts(f, |d| matches!(*d, InstData::Load { ty: Type::V128, .. })),
            count_insts(f, |d| matches!(*d, InstData::Load { ty, .. } if ty == elem)),
        )
    }

    fn run_buf(
        m: &Module,
        func: &str,
        bufs: &[&[u8]],
        limit: u64,
        make_args: impl Fn(&[u64]) -> Vec<Val>,
    ) -> (Result<Vec<Val>, Trap>, Vec<LogEntry>, Vec<Vec<u8>>, u64) {
        let mut it = Interpreter::new(m);
        it.step_limit = limit;
        let ptrs: Vec<u64> = bufs
            .iter()
            .map(|&init| {
                let p = it.mem.malloc(init.len().max(1) as u64).unwrap();
                if !init.is_empty() {
                    it.mem.slice_mut(p, init.len() as u64).unwrap().copy_from_slice(init);
                }
                p
            })
            .collect();
        let res = it.call(m.decls.func_by_name(func).unwrap(), &make_args(&ptrs));
        let finals = ptrs
            .iter()
            .zip(bufs)
            .map(|(&p, init)| {
                if init.is_empty() { Vec::new() } else { it.mem.slice(p, init.len() as u64).unwrap().to_vec() }
            })
            .collect();
        (res, it.log, finals, it.steps)
    }

    fn steps_buf(m: &Module, func: &str, bufs: &[&[u8]], make_args: impl Fn(&[u64]) -> Vec<Val>) -> u64 {
        run_buf(m, func, bufs, 200_000, make_args).3
    }

    fn fold_values(n: usize) -> Vec<u64> {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        (0..n)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                match i % 13 {
                    3 => u64::MAX,
                    5 => 0x8000_0000_8000_8080,
                    8 => 0,
                    11 => 0x7fff_ffff_7fff_7f7f,
                    _ => x,
                }
            })
            .collect()
    }

    fn fold_bytes(ty: Type, vals: &[u64]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes().into_iter().take(ty.bytes() as usize)).collect()
    }

    fn fold_step(ty: Type, op: &str, acc: u64, x: u64) -> u64 {
        let (m, s) = (mask(ty, u128::MAX) as u64, |v: u64| sext(ty, v as u128) as i64);
        let (acc, x) = (acc & m, x & m);
        match op {
            "iadd" => acc.wrapping_add(x) & m,
            "isub" => acc.wrapping_sub(x) & m,
            "umax" => acc.max(x),
            "umin" => acc.min(x),
            "smax" => if s(acc) >= s(x) { acc } else { x },
            "smin" => if s(acc) <= s(x) { acc } else { x },
            _ => unreachable!(),
        }
    }

    fn fold_kernel(ty: Type, op: &str, init: u64) -> String {
        let sh = ty.bytes().trailing_zeros();
        format!(
            r#"
func @kernel(i64, i64) -> {ty} export {{
block0(p: i64, n: i64):
  sh = iconst.i64 {sh}
  len = ishl n, sh
  end = iadd p, len
  init = iconst.{ty} {init}
  empty = icmp eq p, end
  brif empty, block3(init), block1
block1:
  zero = iconst.i64 0
  jump block2(zero, init)
block2(i: i64, acc: {ty}):
  off = ishl i, sh
  at = iadd p, off
  x = load.{ty} notrap at
  next = {op} acc, x
  one = iconst.i64 1
  i2 = iadd i, one
  done = icmp eq n, i2
  brif done, block3(next), block2(i2, next)
block3(r: {ty}):
  return r
}}
"#
        )
    }

    fn check_fold(src: &str, ty: Type, vector_trips: i64, expect: impl Fn(&[u64], i64) -> Vec<u64>) {
        let (orig, opt_m, ch) = vec_o2(src);
        assert!(ch, "{src}");
        let vals = fold_values(80);
        let buf = fold_bytes(ty, &vals);
        for skip in [0usize, 1, 3] {
            for n in FOLD_LENS {
                let off = (skip * ty.bytes() as usize) as u64;
                check_buf_kernel(&orig, &opt_m, "kernel", &[&buf], |p| vec![Val::ptr(p[0] + off), Val::i64(n)]);
                let (res, _, _, s0) =
                    run_buf(&orig, "kernel", &[&buf], 200_000, |p| vec![Val::ptr(p[0] + off), Val::i64(n)]);
                let got: Vec<u64> = res.unwrap().iter().map(|v| v.as_u64()).collect();
                assert_eq!(got, expect(&vals[skip..], n), "skip={skip} n={n}");
                let s1 = steps_buf(&opt_m, "kernel", &[&buf], |p| vec![Val::ptr(p[0] + off), Val::i64(n)]);
                assert_eq!(s1 < s0, n >= vector_trips, "skip={skip} n={n}");
            }
        }
    }

    fn widen_kernel(from: Type, to: Type, ext: &str, op: &str, init: u64, counted: bool) -> String {
        let sh = from.bytes().trailing_zeros();
        let body_ir = format!(
            "  off = ishl i, sh\n  at = iadd p, off\n  x = load.{from} notrap at\n  w = {ext}.{to} x\n  next = {op} acc, w\n  one = iconst.i64 1\n  i2 = iadd i, one\n"
        );
        if counted {
            format!(
                "func @kernel(i64, i64) -> {to} export {{\nblock0(p: i64, n: i64):\n  sh = iconst.i64 {sh}\n  zero = iconst.i64 0\n  init = iconst.{to} {init}\n  jump block1(zero, init)\nblock1(i: i64, acc: {to}):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n{body_ir}  jump block1(i2, next)\nblock3:\n  return acc\n}}\n"
            )
        } else {
            format!(
                "func @kernel(i64, i64) -> {to} export {{\nblock0(p: i64, n: i64):\n  sh = iconst.i64 {sh}\n  zero = iconst.i64 0\n  init = iconst.{to} {init}\n  empty = icmp eq n, zero\n  brif empty, block3(init), block2(zero, init)\nblock2(i: i64, acc: {to}):\n{body_ir}  done = icmp eq n, i2\n  brif done, block3(next), block2(i2, next)\nblock3(r: {to}):\n  return r\n}}\n"
            )
        }
    }

    fn widen_sum(from: Type, to: Type, ext: &str, op: &str, init: u64, vals: &[u64], n: usize) -> u64 {
        let m = mask(to, u128::MAX) as u64;
        vals[..n].iter().fold(init, |acc, &x| {
            let x = if ext == "sext" { sext(from, x as u128) as u64 } else { x & mask(from, u128::MAX) as u64 };
            (if op == "isub" { acc.wrapping_sub(x) } else { acc.wrapping_add(x) }) & m
        })
    }

    fn widen_pairs() -> impl Iterator<Item = (Type, Type, &'static str)> {
        let tys = [Type::I8, Type::I16, Type::I32, Type::I64];
        tys.into_iter().flat_map(move |from| {
            tys.into_iter()
                .filter(move |to| to.bits() > from.bits())
                .flat_map(move |to| ["uext", "sext"].map(|ext| (from, to, ext)))
        })
    }

    fn check_widen(orig: &Module, opt_m: &Module, (from, to, ext): (Type, Type, &str), op: &str, init: u64) {
        let vals = fold_values(140);
        let buf = fold_bytes(from, &vals);
        for skip in [0usize, 1, 5] {
            for n in [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 130] {
                let off = (skip * from.bytes() as usize) as u64;
                check_buf_kernel(orig, opt_m, "kernel", &[&buf], |p| vec![Val::ptr(p[0] + off), Val::i64(n as i64)]);
                let got = run_buf(orig, "kernel", &[&buf], 200_000, |p| vec![Val::ptr(p[0] + off), Val::i64(n as i64)])
                    .0
                    .unwrap()[0]
                    .as_u64();
                assert_eq!(got, widen_sum(from, to, ext, op, init, &vals[skip..], n), "{from} {ext} {to} {op} skip={skip} n={n}");
            }
        }
    }

    fn wasm32_kernel(op: &str, red: &str) -> String {
        format!(
            r#"
ptr32
wasm_simd
func @kernel(i32, i32, i32) -> i32 export {{
block0(src: i32, dst: i32, n: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, acc: i32):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  two = iconst.i32 2
  offset = ishl i, two
  from = iadd src, offset
  to = iadd dst, offset
  x = load.i32 aligned notrap from
  k = iconst.i32 3
  y = {op} x, k
  store aligned notrap y, to
  acc2 = {red} acc, x
  one = iconst.i32 1
  next = iadd i, one
  jump block1(next, acc2)
block3:
  return acc
}}
"#
        )
    }

    // ---- 1. Aliasing, noalias, volatile, cold, and i32 offset overflow gates ----

    #[test]
    fn noalias_overlap_volatile_cold_and_offset_overflow_gates() {
        let check = |src: &str, checks: usize, disps: &[u64]| {
            let (orig, opt_m, ch) = vec_o2(src);
            assert!(ch);
            let f = body(&opt_m, "kernel");
            assert_eq!(count_insts(f, |d| matches!(d, InstData::Icmp { cc: IntCC::Ule, .. })), checks, "{f}");
            assert!(
                count_insts(f, |d| {
                    matches!(*d, InstData::Load { ty: Type::V128, flags, .. }
                        if !flags.contains(MemFlags::ALIGNED) && !flags.contains(MemFlags::BOOL))
                }) > 0
            );
            let buf = fill_bytes(1, 192);
            for &disp in disps {
                for n in [0i64, 1, 7, 8, 9, 16] {
                    check_shared_buf_kernel(&orig, &opt_m, "kernel", &buf, |p| {
                        vec![Val::ptr(p + disp), Val::ptr(p), Val::i64(n)]
                    });
                }
            }
        };
        let restricted = LOOP.replace("block0(dst:", "  noalias_args 0 1\nblock0(dst:");
        check(&restricted, 0, &[64]);
        check(&restricted.replace("load.i32 aligned", "load.i32 bool aligned"), 0, &[64]);
        check(LOOP, 2, &[0, 4, 64]);
        let same_root = LOOP
            .replace("block0(dst:", "  noalias_args 0\nblock0(dst:")
            .replace("from = iadd src, offset", "from = iadd dst, offset")
            .replace("store aligned y, to", "store aligned y, to+32");
        check(&same_root, 2, &[0, 64]);

        // Static overlap (+4 < 16*uf), volatile load (even unused), cold loop, and near-i32::MAX/MIN offsets stay scalar.
        assert!(!vec_o2(&same_root.replace("store aligned y, to+32", "store aligned y, to+4")).2);
        assert!(!vec_o2(&LOOP.replace("  x = load", "  obs = load.i32 volatile from\n  x = load")).2);
        assert!(!vec_o2(&LOOP.replace("block2:", "block2: cold")).2);
        assert!(!vec_o2(&LOOP.replace("store aligned y, to", "store notrap y, to+2147483647")).2);
        let rev_ovf = LOOP
            .replace("from = iadd src, offset", "from = isub src, offset")
            .replace("load.i32 aligned from", "load.i32 notrap from-2147483643");
        assert!(!vec_o2(&rev_ovf).2 && vec_o2(&rev_ovf.replace("from-2147483643", "from")).2);
        let grp_ovf = counted_loop(
            "i64, i64, i64, i32, i32",
            "",
            "",
            "dst: i64, src: i64, n: i64, a: i32, b: i32",
            "",
            "",
            "",
            "  three = iconst.i64 3\n  off = ishl i, three\n  pd = iadd dst, off\n  ps = iadd src, off\n  s0 = load.i32 ps\n  s1 = load.i32 ps+4\n  r0 = iadd s0, a\n  r1 = iadd s1, b\n  four = iconst.i64 4\n  pd2 = iadd pd, four\n  store r0, pd+2147483647\n  store r1, pd2+2147483647\n",
            "",
            "return",
        );
        assert!(!vec_o2(&grp_ovf).2 && vec_o2(&grp_ovf.replace("+2147483647", "")).2);
    }

    #[test]
    fn noalias_roots_loop_params_reload_and_ptr_diff() {
        let carried = |params: &str, entry: &str, latch: &str, setup: &str| {
            format!(
                r#"
data @cell local data align 8 zero 8
func @kernel(i64, i64, i64) export {{
  noalias_args 0 1
block0(dst: i64, src: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
{setup}  jump block1(zero, {entry})
block1(round: i64, {params}):
  outer = iconst.i64 16
  again = icmp ult round, outer
  brif again, block2(zero), block5
block2(i: i64):
  go = icmp ult i, n
  brif go, block3, block4
block3:
  shift = iconst.i64 2
  offset = ishl i, shift
  from = iadd src, offset
  to = iadd p0, offset
  x = load.i32 from
  seven = iconst.i32 7
  y = iadd x, seven
  store y, to+4
  next = iadd i, one
  jump block2(next)
block4:
  following = iadd round, one
  {latch}
block5:
  return
}}
"#
            )
        };
        let check = |src: &str, checks: usize| {
            let (orig, opt_m, ch) = vec_o2(src);
            assert!(
                ch && count_insts(body(&opt_m, "kernel"), |d| matches!(d, InstData::Icmp { cc: IntCC::Ule, .. }))
                    == checks
            );
            let buf = fill_bytes(2, 512);
            for n in [0i64, 7, 8, 17, 32] {
                check_shared_buf_kernel(&orig, &opt_m, "kernel", &buf, |p| {
                    vec![Val::ptr(p + 256), Val::ptr(p), Val::i64(n)]
                });
            }
        };
        let params = (0..12).map(|k| format!("p{k}: i64")).collect::<Vec<_>>().join(", ");
        let shifted = (1..12).chain([11]).map(|k| format!("p{k}")).collect::<Vec<_>>().join(", ");
        let latch = format!("jump block1(following, {shifted})");
        check(&carried(&params, &format!("{}src", "dst, ".repeat(11)), &latch, ""), 2);
        check(&carried(&params, &format!("{}dst", "dst, ".repeat(11)), &latch, ""), 0);
        check(
            &carried(
                "p0: i64",
                "reloaded",
                "jump block1(following, dst)",
                "  slot = symbol_addr @cell\n  store src, slot\n  reloaded = load.i64 slot\n",
            ),
            2,
        );
        check(&carried("p0: i64", "dst", "jump block1(following, src)", ""), 2);
        check(
            &carried(
                "p0: i64",
                "dst",
                "gap = isub src, dst\n  across = iadd dst, gap\n  jump block1(following, across)",
                "",
            ),
            2,
        );
    }

    #[test]
    fn static_self_overlap_and_header_entry_pointer_ivs() {
        let self_i64 = |pre: &str, body_ir: &str| {
            counted_loop("i64, i64", "", "", "base: i64, n: i64", &format!("  three = iconst.i64 3\n{pre}"), "", "", body_ir, "", "return")
        };
        // Forward (+8 via shifted idx / imm / iadd) and backward (-8) self-overlap stay scalar.
        let bce_shift = r#"
decl @panic_bounds(i64, i64) import
func @kernel(i64, i64, i64) export {
block0(base: i64, r: i64, len: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  p = nonnull.i64 base
  jump block1(zero)
block1(i: i64):
  go = icmp ugt r, i
  brif go, block2, block4
block2:
  ip1 = iadd one, i
  ok = icmp ugt len, ip1
  brif ok, block3, block5
block3:
  off1 = ishl ip1, three
  pa = iadd p, off1
  x = load.i64 notrap pa
  off0 = ishl i, three
  ps = iadd p, off0
  store notrap x, ps
  jump block1(ip1)
block4:
  return
block5: cold
  call @panic_bounds(ip1, len)
  trap 1
}
"#;
        for bad in [
            bce_shift.to_string(),
            self_i64("", "  off = ishl i, three\n  ps = iadd base, off\n  x = load.i64 notrap ps+8\n  store notrap x, ps\n"),
            self_i64("  eight = iconst.i64 8\n", "  off = ishl i, three\n  ps = iadd base, off\n  pa = iadd ps, eight\n  x = load.i64 notrap pa\n  store notrap x, ps\n"),
            self_i64("  c1 = iconst.i64 1\n", "  off0 = ishl i, three\n  pa = iadd base, off0\n  x = load.i64 notrap pa\n  ip1 = iadd i, c1\n  off1 = ishl ip1, three\n  ps = iadd base, off1\n  store notrap x, ps\n"),
        ] {
            assert!(!vec_o2(&bad).2, "{bad}");
        }

        // Distinct slices shifted copy vectorizes; diff==0 same-element skips guard; diff==+32 keeps guard.
        let dist = counted_loop(
            "i64, i64, i64",
            "",
            "",
            "a: i64, b: i64, n: i64",
            "  three = iconst.i64 3\n  c1 = iconst.i64 1\n",
            "",
            "",
            "  ip1 = iadd i, c1\n  off1 = ishl ip1, three\n  pb = iadd b, off1\n  x = load.i64 notrap pb\n  off0 = ishl i, three\n  pa = iadd a, off0\n  store notrap x, pa\n",
            "",
            "return",
        );
        assert!(vec_o2(&dist).2);
        let diff0 = self_i64(
            "  c1 = iconst.i64 1\n  eight = iconst.i64 8\n  base_p = iadd base, eight\n",
            "  off0 = ishl i, three\n  pa = iadd base, off0\n  x = load.i64 notrap pa\n  y = iadd x, c1\n  im1 = isub i, c1\n  off1 = ishl im1, three\n  ps = iadd base_p, off1\n  store notrap y, ps\n",
        );
        let (_, opt0, ch0) = vec_o2(&diff0);
        assert!(ch0 && count_insts(body(&opt0, "kernel"), |d| matches!(d, InstData::Icmp { cc: IntCC::Ule, .. })) == 0);
        let shift32 = self_i64(
            "  four = iconst.i64 4\n",
            "  ip4 = iadd i, four\n  off4 = ishl ip4, three\n  pa = iadd base, off4\n  x = load.i64 notrap pa\n  off0 = ishl i, three\n  ps = iadd base, off0\n  store notrap x, ps\n",
        );
        let (_, opt32, ch32) = vec_o2(&shift32);
        assert!(ch32 && count_insts(body(&opt32, "kernel"), |d| matches!(d, InstData::Icmp { cc: IntCC::Ule, .. })) > 0);

        // Header-entry pointer IVs: diff 0 skips guard, +8/-8 scalar, +32 & reversed keep guard.
        let make = |q_init: &str, q_step: i64, load_addr: &str, pre: &str| {
            counted_loop(
                "i64, i64",
                "",
                "",
                "base: i64, n: i64",
                pre,
                &format!(", base, {q_init}"),
                ", p: i64, q: i64",
                &format!(
                    "  three = iconst.i64 3\n  off = ishl i, three\n  {load_addr}\n  x = load.i64 pa\n  c1 = iconst.i64 1\n  y = iadd x, c1\n  store y, p\n  eight = iconst.i64 8\n  qs = iconst.i64 {q_step}\n  pn = iadd p, eight\n  qn = iadd q, qs\n"
                ),
                ", pn, qn",
                "return",
            )
        };
        let buf = fill_bytes(3, 1024);
        let run_case = |src: &str, disps: &[u64]| -> (bool, usize) {
            let (orig, opt_m, ch) = vec_o2(src);
            for &d in disps {
                for &n in &[0i64, 1, 4, 8, 9, 16, 33] {
                    check_shared_buf_kernel(&orig, &opt_m, "kernel", &buf, |p| vec![Val::ptr(p + d), Val::i64(n)]);
                }
            }
            (ch, count_insts(body(&opt_m, "kernel"), |d| matches!(d, InstData::Icmp { cc: IntCC::Ule, .. })))
        };
        assert_eq!(run_case(&make("base", 16, "pa = isub q, off", ""), &[0, 8, 64]), (true, 0));
        assert!(!run_case(&make("b8", 16, "pa = isub q, off", "  c8 = iconst.i64 8\n  b8 = iadd base, c8\n"), &[0, 64]).0);
        assert!(!run_case(&make("bm8", 16, "pa = isub q, off", "  c8 = iconst.i64 8\n  bm8 = isub base, c8\n"), &[64]).0);
        let (c32, u32) =
            run_case(&make("b32", 16, "pa = isub q, off", "  c32 = iconst.i64 32\n  b32 = iadd base, c32\n"), &[0, 64]);
        assert!(c32 && u32 >= 2);
        let (cr, ur) = run_case(&make("base", -8, "pa = iadd q, zero", ""), &[256]);
        assert!(!cr || ur >= 2);
    }

    // ---- 2. wasm32 SIMD128 gating & PackedDwords widening loads ----

    #[test]
    fn wasm32_simd128_gating_and_packed_unsigned_widening() {
        for (op, red, want) in [
            ("iadd", "iadd", true),
            ("bxor", "isub", true),
            ("ushr", "iadd", false),
            ("ishl", "iadd", false),
            ("sshr", "iadd", false),
            ("iadd", "smax", false),
            ("iadd", "umin", false),
        ] {
            let (_, opt_m, ch) = vec_opt(&wasm32_kernel(op, red), O3, false, false, false);
            assert_eq!(ch, want, "{op} {red}");
            let f = body(&opt_m, "kernel");
            assert!(f.layout_insts().all(|(_, i)| wasm_simd_ok(f.inst(i))));
        }

        let with = wasm32_kernel("iadd", "iadd");
        let v128_cnt = |src: &str| {
            let m = opt(src, O3);
            let f = body(&m, "kernel");
            f.layout_insts()
                .filter(|&(_, i)| f.num_results(i) == 1 && f.value_type(f.first_result(i)) == Type::V128)
                .count()
        };
        assert!(v128_cnt(&with) > 0 && v128_cnt(&with.replace("wasm_simd\n", "")) == 0);

        let widen = with
            .replace("-> i32 export", "-> i64 export")
            .replace("acc: i32", "acc: i64")
            .replace("  acc2 = iadd acc, x\n", "  w = uext.i64 x\n  acc2 = iadd acc, w\n")
            .replace("  jump block1(zero, zero)", "  z = iconst.i64 0\n  jump block1(zero, z)");
        let (_, opt_w, _) = vec_opt(&widen, O3, false, false, false);
        let fw = body(&opt_w, "kernel");
        assert!(fw.layout_insts().all(|(_, i)| wasm_simd_ok(fw.inst(i))));

        let src = r#"
func @kernel(PTR, PTR) -> i64 export {
block0(p: PTR, end: PTR):
  zero = iconst.i64 0
  jump block1(p, zero, zero, zero)
block1(cur: PTR, sum: i64, squares: i64, count: i64):
  ptr = nonnull.PTR cur
  more = icmp ne ptr, end
  brif more, block2, block3
block2:
  x = load.i32 cur
  wide = uext.i64 x
  sq = imul wide, wide
  cut = iconst.i64 2147483648
  large = icmp uge wide, cut
  bit = uext.i64 large
  s1 = iadd sum, wide
  s2 = iadd squares, sq
  s3 = iadd count, bit
  four = iconst.PTR 4
  next = iadd ptr, four
  jump block1(next, s1, s2, s3)
block3:
  t = bxor sum, squares
  r = bxor t, count
  return r
}
"#;
        let samples: Vec<u8> = [0u32, u32::MAX, 0x8000_0000, 0x7fff_ffff, 0x42, 0x8000_0000, 1, u32::MAX, 2]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        for (triple, prefix, pty, want) in [
            ("x86_64-unknown-linux-gnu", "", "i64", true),
            ("wasm32-unknown-unknown", "ptr32\n", "i32", false),
            ("wasm32-unknown-unknown", "ptr32\nwasm_simd\n", "i32", true),
        ] {
            let full = format!("{prefix}{}", src.replace("PTR", pty));
            let orig = parse(&full);
            let opt_m = opt_target(&full, O3, triple);
            let has_imul = count_insts(body(&opt_m, "kernel"), |d| {
                matches!(*d, InstData::VBinary { op: BinaryOp::Imul, shape: VecShape::I64x2, .. })
            }) > 0;
            assert_eq!(has_imul, want);
            if pty == "i64" {
                for n in 0..=9u64 {
                    check_buf_kernel(&orig, &opt_m, "kernel", &[&samples], |p| {
                        vec![Val::ptr(p[0]), Val::ptr(p[0] + n * 4)]
                    });
                }
            }
        }
    }

    // ---- 3. Side-exit versioning, bounds checks, and enumerated pointer iterator ----

    #[test]
    fn bounds_checked_side_exits_and_enumerated_iterator() {
        let guarded = |ty: &str, sh: u32, compute: &str, noalias: bool, side: &str| {
            let na = if noalias { "  noalias_args 0 2 4\n" } else { "" };
            let (sj, sb) = if side.is_empty() { ("block2", String::new()) } else { ("block8", format!("block8:\n{side}")) };
            format!(
                r#"
decl @panic_bounds(i64, i64) import
decl @panic_none() import
func @kernel(i64, i64, i64, i64, i64, i64, i64) export {{
{na}block0(buf: i64, nbuf: i64, a: i64, na: i64, b: i64, nb: i64, sel: i64):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ugt nbuf, i
  brif go, block4, block5
block2:
  sh = iconst.i64 {sh}
  off = ishl i, sh
  pa = iadd a, off
  x = load.{ty} notrap pa
  okb = icmp ugt nb, i
  brif okb, block3, block6
block3:
  pb = iadd b, off
  y = load.{ty} notrap pb
  pd = iadd buf, off
{compute}  store notrap r, pd
  jump block1(next)
block4:
  one = iconst.i64 1
  next = iadd i, one
  oka = icmp ugt na, i
  brif oka, {sj}, block7
block5:
  return
block6: cold
  call @panic_bounds(i, nb)
  trap 1
block7: cold
  call @panic_bounds(i, na)
  trap 1
block9: cold
  call @panic_none()
  trap 2
{sb}}}
"#
            )
        };
        let lerp = |ty: &str, alpha: bool| {
            if ty == "i32" {
                return "  r = iadd x, y\n".into();
            }
            let sc = if alpha {
                format!("  al = load.{ty} notrap pd\n  m = fmul al, diff\n")
            } else if ty == "f64" {
                "  d = fconst.f64 0x3fd8000000000000\n  m = fmul d, diff\n".into()
            } else {
                "  d = fconst.f32 0x3ec00000\n  m = fmul d, diff\n".into()
            };
            format!("  diff = fsub y, x\n{sc}  r = fadd x, m\n")
        };
        let mk_mem = |ty: &str| -> Vec<u8> {
            (0..3)
                .flat_map(|part| {
                    let mut seg: Vec<u8> = (0..32)
                        .flat_map(|j| {
                            let v = match part { 0 => 0.5 * (j % 3) as f64, 1 => j as f64 * 0.25 + 1.0, _ => 3.0 - 1.5 * j as f64 };
                            match ty {
                                "f64" => v.to_le_bytes().to_vec(),
                                "f32" => (v as f32).to_le_bytes().to_vec(),
                                _ => (v as i32).to_le_bytes().to_vec(),
                            }
                        })
                        .collect();
                    seg.resize(256, 0);
                    seg
                })
                .collect()
        };
        let grid = |src: &str, ty: &str, sels: &[i64], disps: &[u64]| {
            let (orig, opt_m, ch) = vec_o2(src);
            assert!(ch);
            let mem = mk_mem(ty);
            let (mut panics, mut faster) = (0, 0);
            for &disp in disps {
                for nbuf in [0i64, 1, 4, 8, 9, 16, 17, 32] {
                    for &(na, nb) in &[(nbuf, nbuf), (nbuf, nbuf.saturating_sub(1)), (nbuf.saturating_sub(1), nbuf), (0, 32)] {
                        for &sel in sels {
                            let args = |p: u64| {
                                vec![Val::ptr(p), Val::i64(nbuf), Val::ptr(p + 256), Val::i64(na), Val::ptr(p + disp), Val::i64(nb), Val::i64(sel)]
                            };
                            check_shared_buf_kernel(&orig, &opt_m, "kernel", &mem, args);
                            let (r0, _, _, s0) = run_buf(&orig, "kernel", &[&mem], 100_000, |p| args(p[0]));
                            let s1 = steps_buf(&opt_m, "kernel", &[&mem], |p| args(p[0]));
                            panics += usize::from(r0.is_err());
                            faster += usize::from(s1 * 2 < s0);
                        }
                    }
                }
            }
            assert!(panics > 0 && faster > 0, "{panics} panics {faster} faster");
        };

        for (ty, sh, alpha) in [("f64", 3, false), ("f64", 3, true), ("f32", 2, false), ("i32", 2, false)] {
            grid(&guarded(ty, sh, &lerp(ty, alpha), true, ""), ty, &[0], &[512]);
        }
        grid(&guarded("f64", 3, &lerp("f64", false), false, ""), "f64", &[0], &[0, 8, 16, 512]);
        for (side, sels) in [
            ("  switch sel, block9 [1: block2, 0: block9]\n", &[0i64, 1, 2][..]),
            ("  switch sel, block2 [3: block9, 7: block9]\n", &[0, 3, 7]),
            ("  small = iconst.i64 5\n  lt = icmp ult sel, small\n  brif lt, block9, block2\n", &[0, 5, 6]),
            ("  k1 = iadd i, one\n  n1 = iadd nbuf, one\n  in = icmp ult k1, n1\n  brif in, block2, block9\n", &[0]),
            ("  s = icmp slt i, sel\n  brif s, block2, block9\n", &[0, 5, 40, -1, i64::MIN]),
            ("  hundred = iconst.i64 100\n  kk = iadd i, hundred\n  lo = icmp uge kk, sel\n  brif lo, block2, block9\n", &[0, 100, 105, 200]),
            ("  five = iconst.i64 5\n  kk = iadd i, sel\n  hi = icmp ugt kk, five\n  brif hi, block2, block9\n", &[6, -4, -9, -30]),
            ("  five = iconst.i64 5\n  kk = iadd i, sel\n  hi = icmp sgt kk, five\n  brif hi, block2, block9\n", &[6, i64::MAX - 3, i64::MAX - 9]),
        ] {
            grid(&guarded("f64", 3, &lerp("f64", false), true, side), "f64", sels, &[512]);
        }

        // Unversionable side exits (data-dependent, udiv, eq) stay scalar.
        let base_g = guarded("f64", 3, &lerp("f64", false), true, "");
        assert!(!vec_o2(&base_g.replace("  brif okb, block3, block6\n", "  brif okb, block10, block6\nblock10:\n  neg = fconst.f64 0x0\n  bad = fcmp lt x, neg\n  brif bad, block9, block3\n")).2);
        assert!(!vec_o2(&guarded("f64", 3, &lerp("f64", false), true, "  q = udiv nbuf, sel\n  in = icmp ult i, q\n  brif in, block2, block9\n")).2);
        assert!(!vec_o2(&guarded("f64", 3, &lerp("f64", false), true, "  same = icmp eq i, sel\n  brif same, block2, block9\n")).2);

        // Failing bounds check preserves exact prefix [2.0, 3.0, 1.0], Trap::User(1), and panic log.
        let (orig, opt_m, ch) = vec_o2(&guarded("f64", 3, &lerp("f64", true), true, ""));
        assert!(ch);
        let b0: Vec<u8> = [0.0f64, 0.5, 1.0].into_iter().flat_map(f64::to_le_bytes).collect();
        let b1: Vec<u8> = [2.0f64; 3].into_iter().flat_map(f64::to_le_bytes).collect();
        let b2: Vec<u8> = [4.0f64; 2].into_iter().flat_map(f64::to_le_bytes).collect();
        let p_args = |p: &[u64]| vec![Val::ptr(p[0]), Val::i64(3), Val::ptr(p[1]), Val::i64(3), Val::ptr(p[2]), Val::i64(2), Val::i64(0)];
        check_buf_kernel(&orig, &opt_m, "kernel", &[&b0, &b1, &b2], p_args);
        let (res, log, finals, _) = run_buf(&opt_m, "kernel", &[&b0, &b1, &b2], 10_000, p_args);
        assert_eq!((res, log.len()), (Err(Trap::User(1)), 1));
        let got_f64: Vec<f64> = finals[0].chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got_f64, [2.0, 3.0, 1.0]);

        // Enumerated pointer iterator + late pipeline Option merge threading at O2 & O3.
        let enum_src = r#"
decl @panic_bounds(i64, i64) import
func @kernel(i64, i64, i64, i64, i64, i64) export {
  noalias_args 0 2 4
block0(buf: i64, nbuf: i64, a: i64, na: i64, b: i64, nb: i64):
  p0 = nonnull.i64 buf
  two = iconst.i64 2
  len = ishl nbuf, two
  end = iadd p0, len
  zero = iconst.i64 0
  jump block1(p0, zero)
block1(p: i64, i: i64):
  q = nonnull.i64 p
  done = icmp eq end, q
  brif done, block5, block2
block2:
  four = iconst.i64 4
  p2 = iadd four, q
  one = iconst.i64 1
  i2 = iadd one, i
  jump block3
block3:
  brif q, block4, block5
block4:
  oka = icmp ugt na, i
  brif oka, block6, block8
block5:
  return
block6:
  off = ishl i, two
  pa = iadd a, off
  x = load.f32 notrap pa
  al = load.f32 notrap q
  okb = icmp ugt nb, i
  brif okb, block7, block9
block7:
  pb = iadd b, off
  y = load.f32 notrap pb
  diff = fsub y, x
  m = fmul al, diff
  r = fadd x, m
  store notrap r, q
  jump block1(p2, i2)
block8: cold
  call @panic_bounds(i, na)
  trap 1
block9: cold
  call @panic_bounds(i, nb)
  trap 1
}
"#;
        let (oe, opte, che) = vec_o2(enum_src);
        assert!(che && vector_ops(&opte).iter().any(|d| matches!(*d, InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F32x4, .. })));
        let fmem = mk_mem("f32");
        for &(nbuf, na, nb) in &[(0i64, 0, 0), (8, 8, 8), (17, 17, 17), (17, 17, 12)] {
            check_shared_buf_kernel(&oe, &opte, "kernel", &fmem, |p| {
                vec![Val::ptr(p), Val::i64(nbuf), Val::ptr(p + 256), Val::i64(na), Val::ptr(p + 512), Val::i64(nb)]
            });
        }
        let merged = enum_src
            .replace("brif done, block5, block2", "brif done, block10, block2")
            .replace(
                "  jump block3\nblock3:\n  brif q, block4, block5\n",
                "  some = iconst.i8 1\n  jump block3(some, p2, i2)\nblock10:\n  none = iconst.i8 0\n  jump block3(none, p, i)\nblock3(option: i8, next_p: i64, next_i: i64):\n  switch option, block11 [0: block5, 1: block4]\nblock11:\n  trap 0\n",
            )
            .replace("jump block1(p2, i2)", "jump block1(next_p, next_i)");
        for level in [O2, O3] {
            let mut m = parse(&merged);
            let cx = PassCtx { decls: &m.decls, level, attrs: None };
            let k = m.decls.func_by_name("kernel").unwrap();
            crate::run_passes(crate::pipeline_late(level), m.bodies[k.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            assert!(vector_ops(&m).iter().any(|d| matches!(*d, InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F32x4, .. })));
        }
    }

    // ---- 4. Saturating sub & boolean all-zero / bor / band reductions ----

    #[test]
    fn saturating_sub_and_boolean_reductions() {
        let u8_src = counted_loop(
            "i64, i64, i8",
            "i8",
            "",
            "ptr: i64, n: i64, init_az: i8",
            "",
            ", init_az",
            ", az: i8",
            "  p = iadd ptr, i\n  s = load.i8 p\n  one8 = iconst.i8 1\n  z8 = iconst.i8 0\n  val, of = usub_overflow s, one8\n  v = select of, z8, val\n  store v, p\n  isz = icmp eq v, z8\n  naz = band az, isz\n",
            ", naz",
            "return az",
        );
        let (o8, p8, c8) = vec_o2(&u8_src);
        assert!(c8 && !vec_o2(&u8_src.replace("  store v, p\n", "  store az, p\n")).2);
        let t8 = forge_ir::print::function_to_string(body(&p8, "kernel"), Some(&p8.decls));
        assert!(t8.contains("vumax.i8x16") && t8.contains("visub.i8x16") && t8.contains("vreduce_umax.i8x16"));
        for &n in &[0usize, 1, 15, 16, 17, 33, 65] {
            for (fill, sp, az) in [(0u8, 0u8, 1i8), (1, 1, 1), (1, 255, 1), (255, 0, 1), (1, 1, 0)] {
                let mut buf = vec![fill; n.max(1)];
                if n > 0 { buf[n / 2] = sp; }
                check_buf_kernel(&o8, &p8, "kernel", &[&buf], |p| vec![Val::ptr(p[0]), Val::i64(n as i64), Val::i8(az)]);
            }
        }

        let u16_src = counted_loop(
            "i64, i64, i16",
            "i8",
            "",
            "ptr: i64, n: i64, sub: i16",
            "  one8 = iconst.i8 1\n",
            ", one8",
            ", az: i8",
            "  sh = iconst.i64 1\n  off = ishl i, sh\n  p = iadd ptr, off\n  s = load.i16 p\n  z16 = iconst.i16 0\n  ge = icmp uge s, sub\n  diff = isub s, sub\n  v = select ge, diff, z16\n  store v, p\n  isz = icmp eq v, z16\n  z8 = iconst.i8 0\n  naz = select isz, az, z8\n",
            ", naz",
            "return az",
        );
        let (o16, p16, c16) = vec_o2(&u16_src);
        assert!(c16 && forge_ir::print::function_to_string(body(&p16, "kernel"), Some(&p16.decls)).contains("vumax.i16x8"));
        for &n in &[0usize, 1, 8, 9, 17, 33] {
            for (fill, sub) in [(0u16, 1u16), (5, 5), (6, 5), (65535, 1)] {
                let buf: Vec<u8> = vec![fill; n.max(1)].into_iter().flat_map(u16::to_le_bytes).collect();
                check_buf_kernel(&o16, &p16, "kernel", &[&buf], |p| {
                    vec![Val::ptr(p[0]), Val::i64(n as i64), Val::new(Type::I16, sub as u128)]
                });
            }
        }

        let u64_sat = counted_loop(
            "ptr, ptr, ptr, i64",
            "",
            "  noalias_args 0 1 2\n",
            "pa: ptr, pb: ptr, pc: ptr, n: i64",
            "",
            "",
            "",
            "  sh = iconst.i64 3\n  off = ishl i, sh\n  aa = iadd pa, off\n  ab = iadd pb, off\n  ac = iadd pc, off\n  x = load.i64 notrap aa\n  y = load.i64 notrap ab\n  d, of = usub_overflow x, y\n  z64 = iconst.i64 0\n  r = select of, z64, d\n  store notrap r, ac\n",
            "",
            "return",
        );
        assert!(!vec_opt(&u64_sat, O3, false, true, false).2 && vec_opt(&u64_sat, O3, false, false, false).2);

        let bool_red = |ty: Type, sh: u32, op: &str, cc: &str, rhs: u8, init: u8| {
            let addr = if sh == 0 {
                "  at = iadd p, i\n".into()
            } else {
                format!("  sh = iconst.i64 {sh}\n  off = ishl i, sh\n  at = iadd p, off\n")
            };
            counted_loop(
                "ptr, i64",
                "i8",
                "",
                "p: ptr, n: i64",
                &format!("  init = iconst.i8 {init}\n"),
                ", init",
                ", acc: i8",
                &format!("{addr}  x = load.{ty} notrap at\n  k = iconst.{ty} {rhs}\n  cond = icmp {cc} x, k\n  next_acc = {op} acc, cond\n"),
                ", next_acc",
                "return acc",
            )
        };
        for (op, cc, rhs, exp_red, init) in [
            ("bor", "eq", 0u8, BinaryOp::Umax, 0u8),
            ("bor", "eq", 0, BinaryOp::Umax, 1),
            ("band", "ult", 128, BinaryOp::Umin, 1),
            ("band", "ult", 128, BinaryOp::Umin, 0),
        ] {
            let src = bool_red(Type::I8, 0, op, cc, rhs, init);
            let orig = parse(&src);
            for triple in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
                let om = opt_target(&src, O3, triple);
                assert!(count_insts(body(&om, "kernel"), |d| matches!(*d, InstData::VReduce { op: r, shape: VecShape::I8x16, .. } if r == exp_red)) > 0);
                for n in [0usize, 1, 15, 16, 17, 35, 67] {
                    for pat in [0u8, 200, 1] {
                        let mut buf = vec![pat; n.max(1)];
                        if n > 0 && pat == 1 { buf[n - 1] = 200; }
                        check_buf_kernel(&orig, &om, "kernel", &[&buf], |p| vec![Val::ptr(p[0]), Val::u64(n as u64)]);
                    }
                }
            }
            let wasm = format!("ptr32\nwasm_simd\n{}", src.replace("ptr", "i32").replace("i64", "i32"));
            assert_eq!(count_insts(body(&vec_opt(&wasm, O3, false, false, false).1, "kernel"), |d| matches!(d, InstData::VReduce { .. })), 0);
        }
        assert!(!loop_vectorize(parse(&bool_red(Type::I8, 0, "bor", "eq", 0, 2)).bodies[0].as_mut().unwrap()));

        let multi = r#"
func @kernel(ptr, i64, i8) -> i8 export {
block0(p: ptr, n: i64, flag: i8):
  z = iconst.i64 0
  init0 = iconst.i8 0
  init1 = iconst.i8 1
  brif flag, block1(z, init1), block1(z, init0)
block1(i: i64, acc: i8):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  at = iadd p, off
  x = load.i32 notrap at
  k = iconst.i32 42
  cond = icmp eq x, k
  next_acc = bor acc, cond
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, next_acc)
block3:
  return acc
}
"#;
        for x86 in [true, false] {
            let (om, pm, ch) = vec_opt(multi, O3, false, x86, false);
            assert!(ch);
            for flag in [0i8, 1] {
                for n in [0usize, 1, 4, 5, 16, 19] {
                    let mut vals = vec![7u32; n.max(1)];
                    if n > 0 { vals[n - 1] = 42; }
                    let bytes: Vec<u8> = vals.into_iter().flat_map(u32::to_le_bytes).collect();
                    check_buf_kernel(&om, &pm, "kernel", &[&bytes], |p| vec![Val::ptr(p[0]), Val::u64(n as u64), Val::i8(flag)]);
                }
            }
        }
        for (ty, sh) in [(Type::I8, 0), (Type::I16, 1), (Type::I32, 2), (Type::I64, 3)] {
            for (op, init) in [("bor", 0), ("band", 1)] {
                let s = bool_red(ty, sh, op, "ult", 7, init);
                assert!(vec_opt(&s, O3, false, true, false).2);
                assert_eq!(vec_opt(&s, O3, false, false, false).2, ty != Type::I64);
            }
        }
    }

    // ---- 5. Grouped tuple vectorization & mask/ZeroRed isolation regressions ----

    #[test]
    fn grouped_tuples_memflags_and_mask_isolation() {
        let grp = |sig: &str, args: &str, sh: u32, body_ir: &str| {
            counted_loop(sig, "", "", args, "", "", "", &format!("  sh = iconst.i64 {sh}\n  off = ishl i, sh\n  pd = iadd dst, off\n  ps = iadd src, off\n{body_ir}"), "", "return")
        };
        let cases: [(&str, String, Vec<Val>, &[u64], &[i64]); 5] = [
            (
                "f32x2",
                grp("i64, i64, i64, f32, f32", "dst: i64, src: i64, n: i64, gl: f32, gr: f32", 3,
                    "  d0 = load.f32 pd\n  s0 = load.f32 ps\n  m0 = fmul s0, gl\n  r0 = fadd d0, m0\n  store r0, pd\n  d1 = load.f32 pd+4\n  s1 = load.f32 ps+4\n  m1 = fmul s1, gr\n  r1 = fadd d1, m1\n  store r1, pd+4\n"),
                vec![Val::f32(0.25), Val::f32(0.75)], &[0, 8, 256], &[0, 1, 3, 4, 8, 9, 17],
            ),
            (
                "i8x4",
                grp("i64, i64, i64, i8, i8, i8, i8", "dst: i64, src: i64, n: i64, c0: i8, c1: i8, c2: i8, c3: i8", 2,
                    "  s0 = load.i8 ps\n  s1 = load.i8 ps+1\n  s2 = load.i8 ps+2\n  s3 = load.i8 ps+3\n  r0 = iadd s0, c0\n  r1 = iadd s1, c1\n  r2 = iadd s2, c2\n  r3 = iadd s3, c3\n  store r0, pd\n  store r1, pd+1\n  store r2, pd+2\n  store r3, pd+3\n"),
                vec![Val::i8(1), Val::i8(3), Val::i8(7), Val::i8(15)], &[0, 4, 128], &[0, 1, 4, 8, 9, 17],
            ),
            (
                "i16x2",
                grp("i64, i64, i64, i16, i16", "dst: i64, src: i64, n: i64, k0: i16, k1: i16", 2,
                    "  s0 = load.i16 notrap ps\n  s1 = load.i16 ps+2\n  r0 = imul s0, k0\n  r1 = imul s1, k1\n  store notrap r0, pd\n  store r1, pd+2\n"),
                vec![Val::i16(3), Val::i16(5)], &[0, 4, 128], &[0, 1, 4, 8, 9, 17],
            ),
            (
                "i32x2",
                grp("i64, i64, i64, i32, i32", "dst: i64, src: i64, n: i64, lo: i32, hi: i32", 3,
                    "  s0 = load.i32 ps\n  s1 = load.i32 ps+4\n  c0 = icmp slt s0, lo\n  c1 = icmp slt s1, hi\n  r0 = select c0, lo, s0\n  r1 = select c1, hi, s1\n  store r0, pd\n  store r1, pd+4\n"),
                vec![Val::i32(10), Val::i32(25)], &[0, 8, 256], &[0, 1, 4, 5, 8, 16],
            ),
            (
                "f64x2",
                grp("i64, i64, i64, f64, f64", "dst: i64, src: i64, n: i64, a: f64, b: f64", 4,
                    "  d0 = load.f64 pd\n  s0 = load.f64 ps\n  m0 = fmul s0, a\n  r0 = fadd d0, m0\n  store r0, pd\n  d1 = load.f64 pd+8\n  s1 = load.f64 ps+8\n  m1 = fmul s1, b\n  r1 = fadd d1, m1\n  store r1, pd+8\n"),
                vec![Val::f64(0.25), Val::f64(0.75)], &[0, 16, 256], &[0, 1, 2, 4, 5, 9],
            ),
        ];
        for (name, src, extra, disps, lens) in cases {
            let (orig, opt_m, ch) = vec_o2(&src);
            let f = body(&opt_m, "kernel");
            assert!(ch && count_insts(f, |d| matches!(d, InstData::Load { ty: Type::V128, .. })) > 0, "{name}");
            if name == "i16x2" {
                assert!(f.layout_insts().all(|(_, i)| match *f.inst(i) {
                    InstData::Load { ty: Type::V128, flags, .. } => !flags.contains(MemFlags::NOTRAP),
                    InstData::Store { flags, value, .. } if f.value_type(value) == Type::V128 => !flags.contains(MemFlags::NOTRAP),
                    _ => true,
                }));
            }
            let buf: Vec<u8> = if name.starts_with("f32") {
                (0..256u32).flat_map(|i| (i as f32).to_le_bytes()).collect()
            } else if name.starts_with("f64") {
                (0..128u32).flat_map(|i| (i as f64).to_le_bytes()).collect()
            } else {
                fill_bytes(15, 1024)
            };
            for &soff in disps {
                for &n in lens {
                    check_shared_buf_kernel(&orig, &opt_m, "kernel", &buf, |p| {
                        let mut a = vec![Val::ptr(p), Val::ptr(p + soff), Val::i64(n)];
                        a.extend(extra.iter().copied());
                        a
                    });
                }
            }
        }

        // B1a: select cond stored as byte normalizes via vband (stride-2) and stays scalar on G=4.
        let b1a_body = |lanes: usize| -> String {
            (0..lanes).map(|l| {
                let o = if l == 0 { String::new() } else { format!("+{l}") };
                format!("  a{l} = load.i8 pa{o}\n  c{l} = icmp ult a{l}, k\n  r{l} = select c{l}, a{l}, k\n  store r{l}, pd{o}\n  store c{l}, pc{o}\n")
            }).collect()
        };
        let mk_b1a = |lanes: usize, sh: u32| {
            counted_loop(
                "i64, i64, i64, i64, i8", "", "", "dst: i64, cmp_out: i64, src: i64, n: i64, k: i8", "", "", "",
                &format!("  sh = iconst.i64 {sh}\n  off = ishl i, sh\n  pa = iadd src, off\n  pd = iadd dst, off\n  pc = iadd cmp_out, off\n{}", b1a_body(lanes)),
                "", "return",
            )
        };
        let (oa, pa, ca) = vec_o2(&mk_b1a(2, 1));
        assert!(ca && count_insts(body(&pa, "kernel"), |d| matches!(d, InstData::VBinary { op: BinaryOp::Band, .. })) > 0);
        let sb = fill_bytes(16, 64);
        for n in [0i64, 1, 8, 16, 17, 32] {
            check_buf_kernel(&oa, &pa, "kernel", &[&[0u8; 64], &[0u8; 64], &sb], |p| {
                vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::ptr(p[2]), Val::i64(n), Val::i8(20)]
            });
        }
        assert!(!vec_o2(&mk_b1a(4, 2)).2);

        // B1b: loaded 0/1 byte reused by select emits VIcmp Ne.
        let b1b = counted_loop(
            "i64, i64, i64, i64, i64, i8", "", "", "cond_in: i64, echo_out: i64, src: i64, dst: i64, n: i64, k: i8", "", "", "",
            "  sh = iconst.i64 1\n  off = ishl i, sh\n  pc = iadd cond_in, off\n  pe = iadd echo_out, off\n  pa = iadd src, off\n  pd = iadd dst, off\n  c0 = load.i8 pc\n  store c0, pe\n  a0 = load.i8 pa\n  r0 = select c0, a0, k\n  store r0, pd\n  c1 = load.i8 pc+1\n  store c1, pe+1\n  a1 = load.i8 pa+1\n  r1 = select c1, a1, k\n  store r1, pd+1\n",
            "", "return",
        );
        let (ob, pb, cb) = vec_o2(&b1b);
        assert!(cb && count_insts(body(&pb, "kernel"), |d| matches!(d, InstData::VIcmp { cc: IntCC::Ne, .. })) > 0);
        let conds: Vec<u8> = (0..64u8).map(|j| j & 1).collect();
        for n in [0i64, 1, 8, 16, 17, 32] {
            check_buf_kernel(&ob, &pb, "kernel", &[&conds, &[0u8; 64], &[0xaa; 64], &[0u8; 64]], |p| {
                vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::ptr(p[2]), Val::ptr(p[3]), Val::i64(n), Val::i8(85)]
            });
        }

        // B2: grouped loop with ZeroRed does not panic (stride-2 refines; G=4 stays scalar).
        let mk_b2 = |lanes: usize, sh: u32| {
            let ls: String = (0..lanes).map(|l| {
                let (o, k) = (if l == 0 { String::new() } else { format!("+{}", l * 4) }, if l % 2 == 0 { "k0" } else { "k1" });
                format!("  s{l} = load.i32 ps{o}\n  r{l} = iadd s{l}, {k}\n  store r{l}, pd{o}\n")
            }).collect();
            counted_loop(
                "i64, i64, i64, i32, i32", "i8", "", "dst: i64, src: i64, n: i64, k0: i32, k1: i32",
                "  z8 = iconst.i8 0\n", ", z8", ", any: i8",
                &format!("  sh = iconst.i64 {sh}\n  off = ishl i, sh\n  pd = iadd dst, off\n  ps = iadd src, off\n{ls}  z32 = iconst.i32 0\n  nz = icmp ne s0, z32\n  any1 = bor any, nz\n"),
                ", any1", "return any",
            )
        };
        let (o2b, p2b, c2b) = vec_o2(&mk_b2(2, 3));
        assert!(c2b);
        for fill in [0u8, 5] {
            for n in [0i64, 1, 4, 8, 9, 16] {
                check_buf_kernel(&o2b, &p2b, "kernel", &[&[0u8; 256], &[fill; 256]], |p| {
                    vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::i64(n), Val::i32(3), Val::i32(7)]
                });
            }
        }
        assert!(!vec_o2(&mk_b2(4, 4)).2);
    }

    // ---- 6. AArch64 lane-level ops: reversed narrow loads, bswap, clz, popcnt, rotates, bitrev ----

    #[test]
    fn aarch64_reversed_narrow_loads_bswap_clz_and_popcnt() {
        let row: Vec<u8> = (0..320).map(|i| (i % 256) as u8).collect();
        for (ty, sh, w) in [("i8", 0, 1usize), ("i16", 1, 2)] {
            let src = counted_loop(
                "i64, i64, i64", "", "", "dst: i64, src: i64, n: i64", "", "", "",
                &format!("  sh = iconst.i64 {sh}\n  off = ishl i, sh\n  from = isub src, off\n  to = iadd dst, off\n  x = load.{ty} notrap from\n  store notrap x, to\n"),
                "", "return",
            );
            let want_idx: [u8; 16] = std::array::from_fn(|b| (16 - w + b % w - (b / w) * w) as u8);
            for lvl in [O2, O3] {
                let (orig, opt_m, ch) = vec_opt(&src, lvl, true, false, false);
                let f = body(&opt_m, "kernel");
                assert!(ch && count_insts(f, |d| matches!(*d, InstData::Shuffle { idx, .. } if idx == want_idx)) > 0);
                assert!(count_insts(f, |d| matches!(d, InstData::Icmp { cc: IntCC::Ule, .. })) > 0);
                for disp in [0u64, 64, 127, 147] {
                    for n in [0i64, 1, 8, 9, 16, 17, 33, 64] {
                        check_shared_buf_kernel(&orig, &opt_m, "kernel", &row, |p| {
                            vec![Val::ptr(p + disp), Val::ptr(p + 128 - w as u64), Val::i64(n)]
                        });
                    }
                }
                assert!(!vec_opt(&src.replace("notrap from", "notrap from-2147483643"), lvl, true, false, false).2);
                assert!(!vec_opt(&src, lvl, false, true, false).2);
            }
        }

        let vals = fold_values(80);
        for (op, tys, ok_tys) in [
            ("bswap", &[Type::I16, Type::I32, Type::I64][..], &[Type::I16, Type::I32][..]),
            ("clz", &[Type::I8, Type::I16, Type::I32, Type::I64], &[Type::I8, Type::I16, Type::I32]),
        ] {
            for &ty in tys {
                let sh = ty.bytes().trailing_zeros();
                let src = counted_loop(
                    "i64, i64", "", "", "base: i64, n: i64", "", "", "",
                    &format!("  sh = iconst.i64 {sh}\n  off = ishl i, sh\n  p = iadd base, off\n  x = load.{ty} notrap p\n  y = {op}.{ty} x\n  store notrap y, p\n"),
                    "", "return",
                );
                for lvl in [O2, O3] {
                    assert!(!vec_opt(&src, lvl, false, true, false).2);
                    let (orig, opt_m, ch) = vec_opt(&src, lvl, true, false, false);
                    assert_eq!(ch, ok_tys.contains(&ty), "{op} {ty} {lvl:?}");
                    if ch {
                        let buf = fold_bytes(ty, &vals);
                        for skip in [0u64, 1, 7] {
                            for n in [0i64, 1, 7, 8, 9, 16, 17, 33] {
                                check_buf_kernel(&orig, &opt_m, "kernel", &[&buf], |p| vec![Val::ptr(p[0] + skip), Val::i64(n)]);
                            }
                        }
                    }
                }
            }
        }
        assert!(!vec_o2(&wasm32_kernel("iadd", "iadd").replace("y = iadd x, k", "y = bswap.i32 x")).2);
        assert!(!vec_o2(&wasm32_kernel("iadd", "iadd").replace("y = iadd x, k", "y = popcnt.i32 x")).2);

        for ty in [Type::I8, Type::I16, Type::I32, Type::I64] {
            let sum_src = fold_kernel(ty, "iadd", 0).replace("next = iadd acc, x", &format!("bits = popcnt.{ty} x\n  next = iadd acc, bits"));
            let (_, pm, ch) = vec_opt(&sum_src, O3, true, false, false);
            assert!(ch && kernel_loads(&pm, ty) == (if ty == Type::I8 { 9 } else { 5 }, 1));
            if ty != Type::I8 {
                let mix_src = fold_kernel(ty, "iadd", 37)
                    .replace("next = iadd acc, x", &format!("bits = popcnt.{ty} x\n  mixed = bxor bits, x\n  next = iadd acc, mixed"));
                for lvl in [O2, O3] {
                    assert!(!vec_opt(&mix_src, lvl, false, true, false).2);
                    let (orig, opt_m, ch) = vec_opt(&mix_src, lvl, true, false, false);
                    assert!(ch && count_insts(body(&opt_m, "kernel"), |d| matches!(d, InstData::VUnary { op: UnaryOp::Popcnt, shape: VecShape::I8x16, .. })) > 0);
                    let buf = fold_bytes(ty, &vals);
                    for skip in [0u64, 1, 3] {
                        for n in [0i64, 1, 7, 8, 16, 17, 33] {
                            check_buf_kernel(&orig, &opt_m, "kernel", &[&buf], |p| vec![Val::ptr(p[0] + skip * ty.bytes() as u64), Val::i64(n)]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn aarch64_constant_i32_rotates_and_bitrev() {
        let vals = fold_values(80);
        let assert_rot_ops = |ops: &[InstData], nonzero: bool| {
            let cnt = |want| ops.iter().filter(|d| matches!(**d, InstData::VBinary { op, shape: VecShape::I32x4, .. } if op == want)).count();
            let ishl = cnt(BinaryOp::Ishl);
            assert_eq!(ishl > 0, nonzero);
            assert_eq!((ishl, ishl), (cnt(BinaryOp::Ushr), cnt(BinaryOp::Bor)));
            assert!(!ops.iter().any(|d| matches!(*d, InstData::VBinary { op: BinaryOp::Sshr | BinaryOp::Rotl | BinaryOp::Rotr, .. })));
        };
        let rot_src = |ty: Type, op: &str, amt: &str| {
            fold_kernel(ty, "iadd", 37).replace(
                "next = iadd acc, x",
                &format!("k = iconst.{ty} {amt}\n  rotated = {op} x, k\n  mixed = bxor rotated, x\n  next = iadd acc, mixed"),
            )
        };
        let b32 = fold_bytes(Type::I32, &vals);
        for op in ["rotl", "rotr"] {
            for ty in [Type::I8, Type::I16, Type::I64] { assert!(!vec_opt(&rot_src(ty, op, "7"), O3, true, false, false).2); }
            assert!(!vec_opt(&rot_src(Type::I32, op, "7"), O3, false, true, false).2);
            assert!(!vec_opt(&rot_src(Type::I32, op, "7").replace(&format!("{op} x, k"), &format!("{op} x, x")), O3, true, false, false).2);
            for count in [0, 1, 7, 16, 31, 32, 33, 48, -1, -16, i32::MIN, i32::MAX] {
                let (orig, opt_m, ch) = vec_opt(&rot_src(Type::I32, op, &count.to_string()), O2, true, false, false);
                let half = count & 31 == 16;
                assert!(ch);
                assert_rot_ops(&vector_ops(&opt_m), count & 31 != 0 && !half);
                let idx: [u8; 16] = std::array::from_fn(|i| i as u8 ^ 2);
                assert_eq!(count_insts(body(&opt_m, "kernel"), |d| matches!(*d, InstData::Shuffle { args: [a, b], idx: m } if a == b && m == idx)) > 0, half);
                for n in [0i64, 1, 7, 8, 9, 17, 33] { check_buf_kernel(&orig, &opt_m, "kernel", &[&b32], |p| vec![Val::ptr(p[0]), Val::i64(n)]); }
            }
        }

        // Aliased + multi-consumer rotate and bitrev, plus stride-2 fallback for both.
        let run_aliased = |src: &str, ty: Type, is_rot: bool| {
            let mut m = parse(src);
            m.decls.aarch64 = true;
            let kid = m.decls.func_by_name("kernel").unwrap();
            {
                let f = m.bodies[kid.index()].as_mut().unwrap();
                let alias2 = |f: &mut Function, v| {
                    let a1 = f.make_value(ty, ValueDef::Alias(v));
                    f.make_value(ty, ValueDef::Alias(a1))
                };
                let ui = if is_rot {
                    let (i, a, b, op) = f.layout_insts().find_map(|(_, i)| match *f.inst(i) {
                        InstData::Binary { op: op @ (BinaryOp::Rotl | BinaryOp::Rotr), args: [a, b] } => Some((i, a, b, op)),
                        _ => None,
                    }).unwrap();
                    let (aa, ba) = (alias2(f, a), alias2(f, b));
                    *f.inst_mut(i) = InstData::Binary { op, args: [aa, ba] };
                    i
                } else {
                    let (i, arg) = f.layout_insts().find_map(|(_, i)| match *f.inst(i) {
                        InstData::Unary { op: UnaryOp::Bitrev, arg, .. } => Some((i, arg)),
                        _ => None,
                    }).unwrap();
                    let aa = alias2(f, arg);
                    *f.inst_mut(i) = InstData::Unary { op: UnaryOp::Bitrev, ty, arg: aa };
                    i
                };
                let r = f.first_result(ui);
                let ra = alias2(f, r);
                let uses: Vec<_> = f.layout_insts().filter_map(|(_, i)| {
                    matches!(*f.inst(i), InstData::Binary { args, .. } if i != ui && args.contains(&r)).then_some(i)
                }).collect();
                assert_eq!(uses.len(), 2);
                for i in uses { f.map_args(i, |v| if v == r { ra } else { v }); }
            }
            let base = m.clone();
            let cx = PassCtx { decls: &m.decls, level: O2, attrs: None };
            let f = m.bodies[kid.index()].as_mut().unwrap();
            assert!(takes(f, &cx, self_loops(f).next().unwrap()[0]));
            crate::util::resolve_aliases(f);
            assert!(crate::run_pass("loop_vectorize", f, &cx));
            verify_module(&m).unwrap();
            let buf = fold_bytes(ty, &vals);
            for n in [0i64, 1, 7, 8, 9, 17, 33] { check_buf_kernel(&base, &m, "kernel", &[&buf], |p| vec![Val::ptr(p[0]), Val::i64(n)]); }
            m
        };
        for op in ["rotl", "rotr"] {
            let s = fold_kernel(Type::I32, "iadd", 37)
                .replace("next = iadd acc, x", &format!("k = iconst.i32 7\n  rotated = {op} x, k\n  other = bxor x, rotated\n  mixed = iadd rotated, other\n  next = iadd acc, mixed"));
            assert_rot_ops(&vector_ops(&run_aliased(&s, Type::I32, true)), true);
        }
        for (r0, r1) in [("rotl", "rotl"), ("rotl", "rotr")] {
            let s = counted_loop(
                "i64, i64, i64", "", "", "dst: i64, src: i64, n: i64", "", "", "",
                &format!("  three = iconst.i64 3\n  off = ishl i, three\n  pd = iadd dst, off\n  ps = iadd src, off\n  s0 = load.i32 ps\n  s1 = load.i32 ps+4\n  k = iconst.i32 7\n  r0 = {r0} s0, k\n  r1 = {r1} s1, k\n  store r0, pd\n  store r1, pd+4\n"),
                "", "return",
            );
            let (orig, opt_m, ch) = vec_opt(&s, O2, true, false, false);
            assert!(ch);
            assert_rot_ops(&vector_ops(&opt_m), true);
            for n in [0i64, 1, 4, 5, 9, 16] { check_buf_kernel(&orig, &opt_m, "kernel", &[&[0u8; 256], &b32], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::i64(n)]); }
        }

        // Bitrev: admitted widths (i8/i16/i32), mixed reduction, aliases, stride-2 fallback, G=4 declined, i8->uext.i32 sum+store, target/width/volatile declines.
        for ty in [Type::I8, Type::I16, Type::I32] {
            let (w, sh) = (ty.bytes() as usize, ty.bytes().trailing_zeros());
            let expected: [u8; 16] = std::array::from_fn(|i| (i as u8) ^ (w as u8 - 1));
            let in_place = format!(
                "func @kernel(i64, i64) export {{\nblock0(base: i64, n: i64):\n  sh = iconst.i64 {sh}\n  len = ishl n, sh\n  end = iadd base, len\n  jump block1(base)\nblock1(p: i64):\n  go = icmp ne p, end\n  brif go, block2, block3\nblock2:\n  x = load.{ty} notrap p\n  y = bitrev.{ty} x\n  store notrap y, p\n  step = iconst.i64 {w}\n  next = iadd p, step\n  jump block1(next)\nblock3:\n  return\n}}\n"
            );
            let (orig, opt_m, ch) = vec_opt(&in_place, O3, true, false, false);
            let f = body(&opt_m, "kernel");
            assert!(ch && !vec_opt(&in_place, O3, false, true, false).2);
            assert!(count_insts(f, |d| matches!(d, InstData::VUnary { op: UnaryOp::Bitrev, shape: VecShape::I8x16, .. })) > 0);
            let shufs: Vec<[u8; 16]> = f.layout_insts().filter_map(|(_, i)| match *f.inst(i) { InstData::Shuffle { idx, .. } => Some(idx), _ => None }).collect();
            assert!(if ty == Type::I8 { shufs.is_empty() } else { !shufs.is_empty() && shufs.iter().all(|&i| i == expected) });
            let buf = fill_bytes(44, 1100);
            for skip in [0u64, 1, 7] {
                for n in [0i64, 1, 7, 8, 16, 17, 33, 257] { check_buf_kernel(&orig, &opt_m, "kernel", &[&buf], |p| vec![Val::ptr(p[0] + skip), Val::i64(n)]); }
            }
            let aliased = fold_kernel(ty, "iadd", 37)
                .replace("next = iadd acc, x", &format!("bits = bitrev.{ty} x\n  other = bxor x, bits\n  mixed = iadd bits, other\n  next = iadd acc, mixed"));
            run_aliased(&aliased, ty, false);

            let s2 = counted_loop(
                "i64, i64, i64", "", "", "dst: i64, src: i64, n: i64", "", "", "",
                &format!("  sh = iconst.i64 {}\n  off = ishl i, sh\n  pd = iadd dst, off\n  ps = iadd src, off\n  s0 = load.{ty} ps\n  s1 = load.{ty} ps+{w}\n  r0 = bitrev.{ty} s0\n  r1 = bitrev.{ty} s1\n  store r0, pd\n  store r1, pd+{w}\n", (2 * w).trailing_zeros()),
                "", "return",
            );
            let (os2, ps2, cs2) = vec_opt(&s2, O3, true, false, false);
            assert!(cs2 && count_insts(body(&ps2, "kernel"), |d| matches!(d, InstData::VUnary { op: UnaryOp::Bitrev, shape: VecShape::I8x16, .. })) > 0);
            for n in [0i64, 1, 4, 8, 9, 16] { check_buf_kernel(&os2, &ps2, "kernel", &[&[0x5a; 256], &buf[..256]], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::i64(n)]); }
        }
        let g4_br = counted_loop(
            "i64, i64, i64", "", "", "dst: i64, src: i64, n: i64", "", "", "",
            "  four = iconst.i64 4\n  off = ishl i, four\n  pd = iadd dst, off\n  ps = iadd src, off\n  s0 = load.i32 ps\n  s1 = load.i32 ps+4\n  s2 = load.i32 ps+8\n  s3 = load.i32 ps+12\n  r0 = bitrev.i32 s0\n  r1 = bitrev.i32 s1\n  r2 = bitrev.i32 s2\n  r3 = bitrev.i32 s3\n  store r0, pd\n  store r1, pd+4\n  store r2, pd+8\n  store r3, pd+12\n",
            "", "return",
        );
        assert!(!vec_opt(&g4_br, O3, true, false, false).2);
        let br_sum = r#"
func @kernel(i64, i64, i64) -> i32 export {
  noalias_args 0 1
block0(dst: i64, src: i64, n: i64):
  zero = iconst.i64 0
  init = iconst.i32 0
  empty = icmp eq n, zero
  brif empty, block3(init), block2(zero, init)
block2(i: i64, acc: i32):
  at = iadd src, i
  x = load.i8 notrap at
  b = bitrev.i8 x
  w = uext.i32 b
  next = iadd acc, w
  to = iadd dst, i
  store notrap b, to
  one = iconst.i64 1
  i2 = iadd i, one
  done = icmp eq n, i2
  brif done, block3(next), block2(i2, next)
block3(r: i32):
  return r
}
"#;
        let (ob, pb, cb) = vec_opt(br_sum, O3, true, false, false);
        assert!(cb && count_insts(body(&pb, "kernel"), |d| matches!(d, InstData::VBinary { op: BinaryOp::Ushr, shape: VecShape::I32x4, .. })) > 0);
        let b8 = fold_bytes(Type::I8, &vals);
        for n in [0i64, 1, 15, 16, 17, 33, 65] { check_buf_kernel(&ob, &pb, "kernel", &[&[0x33; 128], &b8], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::i64(n)]); }
        let br32 = fold_kernel(Type::I32, "iadd", 7).replace("next = iadd acc, x", "y = bitrev.i32 x\n  next = iadd acc, y");
        assert!(!vec_opt(&br32, O3, false, true, false).2 && !vec_opt(&br32, O3, false, false, false).2);
        assert!(!vec_opt(&br32.replace("load.i32 notrap at", "load.i32 volatile at"), O3, true, false, false).2);
        assert!(!vec_opt(&br32.replacen(" export {", " export target_features \"avx2\" {", 1), O3, false, true, false).2);
        assert!(!vec_o2(&wasm32_kernel("iadd", "iadd").replace("y = iadd x, k", "y = bitrev.i32 x")).2);
        assert!(!vec_opt(&fold_kernel(Type::I64, "iadd", 7).replace("next = iadd acc, x", "y = bitrev.i64 x\n  next = iadd acc, y"), O3, true, false, false).2);
        let br128 = counted_loop("i64, i64", "", "", "base: i64, n: i64", "", "", "", "  four = iconst.i64 4\n  off = ishl i, four\n  p = iadd base, off\n  x = load.i128 notrap p\n  y = bitrev.i128 x\n  store notrap y, p\n", "", "return");
        assert!(!vec_opt(&br128, O3, true, false, false).2);
        for ty in [Type::I8, Type::I16, Type::I32, Type::I64, Type::I128] { assert_eq!(vunary_shape(UnaryOp::Bitrev, ty, ty), None); }
    }

    // ---- 7. Bottom-tested folds, options, exit args, direct uses, and stores ----

    #[test]
    fn bottom_tested_folds_options_exits_and_stores() {
        for ty in [Type::I8, Type::I16, Type::I32, Type::I64] {
            let (shape, trips) = (VecShape::from_lane(ty).unwrap(), 2 * 128 / ty.bits() as i64);
            for (op, bop, init) in [
                ("iadd", BinaryOp::Iadd, 0u64),
                ("iadd", BinaryOp::Iadd, 0x1234_5678_9abc_def1),
                ("umax", BinaryOp::Umax, 0),
                ("umin", BinaryOp::Umin, u64::MAX),
                ("smax", BinaryOp::Smax, 1 << (ty.bits() - 1)),
                ("smin", BinaryOp::Smin, (1 << (ty.bits() - 1)) - 1),
            ] {
                let init = init & mask(ty, u128::MAX) as u64;
                let src = fold_kernel(ty, op, init);
                let (_, om, ch) = vec_o2(&src);
                assert!(ch && vector_ops(&om).iter().any(|d| matches!(*d, InstData::VBinary { op: o, shape: s, .. } if o == bop && s == shape)));
                check_fold(&src, ty, trips, |v, n| vec![v[..n as usize].iter().fold(init, |a, &x| fold_step(ty, op, a, x))]);
            }
        }

        let sum = |v: &[u64], n: i64| vec![v[..n as usize].iter().fold(7, |a, &x| fold_step(Type::I32, "iadd", a, x))];
        let base = fold_kernel(Type::I32, "iadd", 7);
        let swapped = base
            .replace("done = icmp eq n, i2", "done = icmp ne n, i2")
            .replace("brif done, block3(next), block2(i2, next)", "brif done, block2(i2, next), block3(next)");
        check_fold(&swapped, Type::I32, 8, sum);
        for cc in ["ult", "slt"] {
            let bnd = swapped.replace("done = icmp ne n, i2", &format!("done = icmp {cc} i2, n"));
            check_fold(&bnd, Type::I32, 8, sum);
            check_fold(&bnd.replace("brif empty, block3(init), block1", "jump block1"), Type::I32, 8, |v, n| sum(v, n.max(1)));
        }
        let ptr_iv = base
            .replace("  jump block2(zero, init)", "  jump block2(p, init)")
            .replace("  off = ishl i, sh\n  at = iadd p, off\n", "")
            .replace("block2(i: i64, acc: i32):", "block2(at: i64, acc: i32):")
            .replace("  one = iconst.i64 1\n  i2 = iadd i, one\n  done = icmp eq n, i2", "  four = iconst.i64 4\n  i2 = iadd at, four\n  done = icmp eq i2, end");
        check_fold(&ptr_iv, Type::I32, 8, sum);

        for ty in [Type::I8, Type::I32, Type::I64] {
            let (sh, sz) = (ty.bytes().trailing_zeros(), ty.bytes());
            for op in ["umax", "smin"] {
                let opt_src = format!(
                    r#"
func @kernel(i64, i64) -> i8, {ty} export {{
block0(p: i64, n: i64):
  sh = iconst.i64 {sh}
  len = ishl n, sh
  end = iadd p, len
  none = iconst.i8 0
  nothing = iconst.{ty} 0
  empty = icmp eq p, end
  brif empty, block4(none, nothing), block1
block1:
  first = load.{ty} notrap p
  some = iconst.i8 1
  size = iconst.i64 {sz}
  second = iadd p, size
  q = nonnull.i64 second
  single = icmp eq end, q
  brif single, block4(some, first), block2
block2:
  zero = iconst.i64 0
  bytes = isub end, q
  rest = ushr bytes, sh
  jump block3(zero, first)
block3(i: i64, acc: {ty}):
  off = ishl i, sh
  at = iadd q, off
  x = load.{ty} notrap at
  next = {op} acc, x
  one = iconst.i64 1
  i2 = iadd i, one
  done = icmp eq rest, i2
  brif done, block4(some, next), block3(i2, next)
block4(tag: i8, r: {ty}):
  return tag, r
}}
"#
                );
                check_fold(&opt_src, ty, 2 * 128 / ty.bits() as i64 + 1, |v, n| {
                    if n == 0 { vec![0, 0] } else { vec![1, v[1..n as usize].iter().fold(v[0] & mask(ty, u128::MAX) as u64, |a, &x| fold_step(ty, op, a, x))] }
                });
            }
        }

        let exit_args = fold_kernel(Type::I64, "iadd", 5)
            .replace("jump block2(zero, init)", "jump block2(zero, init, end)")
            .replace("block2(i: i64, acc: i64):", "block2(i: i64, acc: i64, keep: i64):")
            .replace("brif done, block3(next), block2(i2, next)", "brif done, block3(next, i2, keep, len), block2(i2, next, keep)")
            .replace("brif empty, block3(init), block1", "brif empty, block3(init, n, p, len), block1")
            .replace("block3(r: i64):\n  return r", "block3(r: i64, count: i64, e: i64, l: i64):\n  d = isub e, p\n  t = bxor r, count\n  u = bxor t, d\n  w = iadd u, l\n  return w");
        check_fold(&exit_args, Type::I64, 4, |v, n| {
            let s = v[..n as usize].iter().fold(5u64, |a, &x| a.wrapping_add(x));
            let u = n as u64;
            vec![(s ^ u ^ (8 * u)).wrapping_add(8 * u)]
        });

        for ty in [Type::I8, Type::I16, Type::I32] {
            let direct_widen = format!(
                r#"
func @kernel(i64, i64) -> i64, i64 export {{
block0(p: i64, n: i64):
  zero = iconst.i64 0
  init = iconst.{ty} 0
  empty = icmp eq n, zero
  brif empty, block4(zero, zero), block1(zero, init, init)
block1(i: i64, sum: {ty}, diff: {ty}):
  shift = iconst.i64 {}
  off = ishl i, shift
  at = iadd p, off
  x = load.{ty} at
  add = iadd sum, x
  sub = isub diff, x
  one = iconst.i64 1
  next = iadd i, one
  go = icmp ult next, n
  brif go, block1(next, add, sub), block2(next)
block2(count: i64):
  wide_diff = sext.i64 sub
  jump block3
block3:
  wide_sum = uext.i64 add
  result = iadd wide_sum, count
  jump block4(result, wide_diff)
block4(a: i64, b: i64):
  return a, b
}}
"#,
                ty.bytes().trailing_zeros()
            );
            check_fold(&direct_widen, ty, 2 * 128 / ty.bits() as i64, |v, n| {
                let s = v[..n as usize].iter().fold(0, |a, &x| fold_step(ty, "iadd", a, x));
                vec![s + n as u64, sext(ty, s.wrapping_neg() as u128) as u64]
            });
        }

        let dir = fold_kernel(Type::I32, "iadd", 0)
            .replace("brif done, block3(next), block2(i2, next)", "brif done, block4, block2(i2, next)\nblock4:\n  jump block3(next)");
        check_fold(&dir.replace("jump block3(next)", "twice = iadd next, next\n  jump block3(twice)"), Type::I32, 8, |v, n| {
            vec![(v[..n as usize].iter().fold(0, |a, &x| fold_step(Type::I32, "iadd", a, x)) * 2) & u32::MAX as u64]
        });
        for (from, to) in [
            ("jump block3(next)", "jump block3(acc)"),
            ("jump block3(next)", "jump block3(x)"),
            ("jump block3(next)", "idx = trunc.i32 i2\n  jump block3(idx)"),
            ("jump block3(next)", "both = iadd next, acc\n  jump block3(both)"),
            ("jump block3(next)", "brif empty, block4, block3(next)"),
            ("load.i32 notrap at", "load.i32 volatile at"),
            ("load.i32 notrap at", "atomic_load.i32 relaxed at"),
            ("iadd acc, x", "rotl acc, x"),
            ("done = icmp eq n, i2", "et = icmp eq n, i2\n  stop = icmp eq x, init\n  done = bor stop, et"),
        ] {
            let (orig, opt_m, ch) = vec_o2(&dir.replace(from, to));
            assert!(!ch && body(&orig, "kernel").to_string() == body(&opt_m, "kernel").to_string());
        }
        let b0 = fold_kernel(Type::I32, "iadd", 0);
        for (from, to) in [
            ("brif done, block3(next), block2(i2, next)", "brif done, block3(acc), block2(i2, next)"),
            ("brif done, block3(next), block2(i2, next)", "brif done, block3(x), block2(i2, next)"),
            ("done = icmp eq n, i2", "done = icmp eq n, i"),
            ("done = icmp eq n, i2", "done = icmp eq at, i2"),
            ("one = iconst.i64 1", "one = iconst.i64 3"),
            ("brif done, block3(next), block2(i2, next)", "brif done, block2(i2, next), block2(i2, next)"),
            ("block2(i: i64, acc: i32):", "block2(i: i64, acc: i32): cold"),
        ] {
            assert!(!vec_o2(&b0.replace(from, to)).2);
        }
        assert!(!vec_o2(&b0.replace("i32", "f32").replace("iconst.f32 0", "fconst.f32 0x0").replace("iadd acc, x", "fadd acc, x")).2);

        let bst = r#"
func @kernel(i64, i64, i32) export {
block0(p: i64, n: i64, k: i32):
  zero = iconst.i64 0
  empty = icmp eq n, zero
  brif empty, block2, block1(zero)
block1(i: i64):
  two = iconst.i64 2
  off = ishl i, two
  at = iadd p, off
  x = load.i32 notrap at
  y = iadd x, k
  store notrap y, at
  one = iconst.i64 1
  i2 = iadd i, one
  done = icmp eq n, i2
  brif done, block2, block1(i2)
block2:
  return
}
"#;
        let (os, ps, cs) = vec_o2(bst);
        assert!(cs);
        let b32 = fold_bytes(Type::I32, &fold_values(80));
        for n in FOLD_LENS { check_buf_kernel(&os, &ps, "kernel", &[&b32], |p| vec![Val::ptr(p[0]), Val::i64(n), Val::i32(0x0102_0304)]); }
    }

    // ---- 8. O3 pipeline, interleaving, streaming, register caps, unroll, and single-base ptr IV ----

    #[test]
    fn o3_pipeline_interleaving_streaming_unroll_and_ptr_iv() {
        let zip = r#"
func @zip(i64, i64, i64) -> i64 export {
block0(src: i64, dst: i64, n: i64):
  three = iconst.i64 3
  len = ishl n, three
  end = iadd src, len
  zero = iconst.i64 0
  jump block1(src, dst, zero)
block1(p: i64, q: i64, i: i64):
  done = icmp eq p, end
  brif done, block3, block2
block2:
  x = load.i64 notrap p
  y = imul i, three
  z = iadd x, y
  store notrap z, q
  step = iconst.i64 8
  p2 = iadd p, step
  q2 = iadd q, step
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(p2, q2, i2)
block3:
  return i
}
"#;
        let (oz, pz) = (parse(zip), opt(zip, O3));
        assert!(count_insts(body(&pz, "zip"), |d| matches!(d, InstData::Load { ty: Type::V128, .. })) >= 1);
        assert_eq!(count_insts(body(&pz, "zip"), |d| matches!(d, InstData::Load { ty: Type::I64, .. })), 1);
        let zbuf = fill_bytes(5, 2048);
        for disp in [0u64, 8, 24, 1024] {
            for n in [0i64, 1, 7, 8, 17, 64, 65] {
                check_shared_buf_kernel(&oz, &pz, "zip", &zbuf, |p| vec![Val::ptr(p), Val::ptr(p + disp), Val::i64(n)]);
            }
        }
        let fsum = "func @sum(i64, i64) -> f64 export {\nblock0(p0: i64, end: i64):\n  zero = fconst.f64 0x0\n  jump block1(p0, zero)\nblock1(p: i64, acc: f64):\n  more = icmp ne p, end\n  brif more, block2, block3\nblock2:\n  x = load.f64 p\n  sum = fadd acc, x\n  step = iconst.i64 8\n  next = iadd p, step\n  jump block1(next, sum)\nblock3:\n  return acc\n}\n";
        assert_eq!(count_insts(body(&opt(fsum, O3), "sum"), |d| matches!(d, InstData::Load { ty: Type::F64, .. })), 5);

        let vals400 = fold_values(400);
        for ty in [Type::I8, Type::I16, Type::I32, Type::I64] {
            let buf = fold_bytes(ty, &vals400);
            for op in ["iadd", "isub", "umin", "umax", "smin", "smax"] {
                let src = fold_kernel(ty, op, 0x5a);
                let (o, p) = (parse(&src), opt(&src, O3));
                if ty != Type::I64 && op != "isub" { assert_eq!(kernel_loads(&p, ty), (9, 1), "{ty} {op}"); }
                for n in [0i64, 1, 16, 17, 64, 129, 300] { check_buf_kernel(&o, &p, "kernel", &[&buf], |pt| vec![Val::ptr(pt[0]), Val::i64(n)]); }
            }
        }
        let mut sparse = vec![0u64; 400];
        (sparse[130], sparse[200], sparse[351]) = (0x80, 0x8000_0000_0000_0000, 1);
        for ty in [Type::I8, Type::I16, Type::I32, Type::I64] {
            let (sh, sbuf) = (ty.bytes().trailing_zeros(), fold_bytes(ty, &sparse));
            for (op, cmp, init) in [("bor", "ne", 0u8), ("band", "eq", 1u8)] {
                let zsrc = counted_loop(
                    "i64, i64", "i8", "", "p: i64, n: i64",
                    &format!("  init = iconst.i8 {init}\n"), ", init", ", acc: i8",
                    &format!("  sh = iconst.i64 {sh}\n  off = ishl i, sh\n  at = iadd p, off\n  x = load.{ty} notrap at\n  z = iconst.{ty} 0\n  cond = icmp {cmp} x, z\n  na = {op} acc, cond\n"),
                    ", na", "return acc",
                );
                let (o, p) = (parse(&zsrc), opt(&zsrc, O3));
                assert_eq!(kernel_loads(&p, ty), (9, 1), "{ty} {op}");
                for n in [0i64, 1, 16, 130, 131, 200, 201, 351, 352, 400] { check_buf_kernel(&o, &p, "kernel", &[&sbuf], |pt| vec![Val::ptr(pt[0]), Val::i64(n)]); }
            }
        }
        for (op, x86_v) in [("iadd", 2), ("umax", 5)] {
            let src = fold_kernel(Type::I32, op, 0);
            assert_eq!(kernel_loads(&opt_target(&src, O3, "x86_64-unknown-linux-gnu"), Type::I32), (x86_v, 1));
            assert_eq!(kernel_loads(&opt(&src, O3), Type::I32), (9, 1));
        }

        // Register cap: 1 or 3 sums take 9 loads, 4 sums cap to 2; store loop takes 2; O2 takes 2.
        for (k, want) in [(1usize, 9), (3, 9), (4, 2)] {
            let params: String = (0..k).map(|j| format!(", a{j}: i32")).collect();
            let adds: String = (0..k).map(|j| format!("  s{j} = iadd a{j}, x\n")).collect();
            let (zs, nx): (String, String) = ((0..k).map(|_| ", z32").collect(), (0..k).map(|j| format!(", s{j}")).collect());
            let fold: String = (1..k).map(|j| format!("  r{j} = bxor r{}, a{j}\n", j - 1)).collect();
            let src = counted_loop(
                "i64, i64", "i32", "", "p: i64, n: i64", "  z32 = iconst.i32 0\n", &zs, &params,
                &format!("  two = iconst.i64 2\n  off = ishl i, two\n  at = iadd p, off\n  x = load.i32 notrap at\n{adds}"),
                &nx, &format!("r0 = bxor a0, z32\n{fold}  return r{}", k - 1),
            );
            assert_eq!(kernel_loads(&opt(&src, O3), Type::I32), (want, 1));
        }
        assert_eq!(kernel_loads(&opt(LOOP, O3), Type::I32).0, 2);
        assert_eq!(kernel_loads(&vec_o2(&fold_kernel(Type::I32, "iadd", 0)).1, Type::I32), (2, 1));

        // x86 streaming small float transforms ("LLMAS"*MAX_UF), fixed 64-byte gap fallback, AVX2 4x unroll.
        for (lane, sh, ty) in [("f32", 2, Type::F32), ("f64", 3, Type::F64)] {
            let src = LOOP
                .replace("shift = iconst.i64 2", &format!("shift = iconst.i64 {sh}"))
                .replace("x = load.i32 aligned from\n  seven = iconst.i32 7\n  y = iadd x, seven", &format!("x = load.{lane} from\n  p = fmul x, x\n  old = load.{lane} to\n  y = fadd old, p"));
            let (orig, opt_m) = (parse(&src), opt_target(&src, O3, "x86_64-unknown-linux-gnu"));
            let f = body(&opt_m, "kernel");
            let sched = |&b: &Block| -> String {
                f.block_insts(b).iter().filter_map(|&i| match *f.inst(i) {
                    InstData::Load { ty: Type::V128, .. } => Some('L'),
                    InstData::VBinary { op: BinaryOp::Fmul, .. } => Some('M'),
                    InstData::VBinary { op: BinaryOp::Fadd, .. } => Some('A'),
                    InstData::Store { value, .. } if f.value_type(value) == Type::V128 => Some('S'),
                    _ => None,
                }).collect()
            };
            assert!(f.layout.iter().any(|b| sched(b) == "LLMAS".repeat(MAX_UF)) && kernel_loads(&opt_m, ty) == (2 * (MAX_UF + 1), 2));
            let (_, narrow, ch) = vec_opt(&src.replace("to = iadd dst, offset", "gap = iconst.i64 64\n  to = iadd from, gap"), O3, false, true, false);
            assert!(ch && kernel_loads(&narrow, ty) == (4, 2));
            let fbuf: Vec<u8> = (0..256).flat_map(|i| if ty == Type::F32 { (i as f32 * 0.25).to_le_bytes().to_vec() } else { (i as f64 * 0.25).to_le_bytes().to_vec() }).collect();
            for disp in [0u64, ty.bytes() as u64, 64, 384] {
                for n in [0i64, 1, 7, 16, 17, 33] { check_shared_buf_kernel(&orig, &opt_m, "kernel", &fbuf, |p| vec![Val::ptr(p + disp), Val::ptr(p), Val::i64(n)]); }
            }
        }
        let clamp = counted_loop(
            "i64, i64", "", "", "p: i64, n: i64",
            "  lo = fconst.f32 0xbf800000\n  hi = fconst.f32 0x3f800000\n", "", "",
            "  sh = iconst.i64 2\n  off = ishl i, sh\n  addr = iadd p, off\n  x = load.f32 notrap addr\n  a = fmax x, lo\n  b = fmin a, hi\n  store notrap b, addr\n",
            "", "return",
        ).replacen(" export {", " export target_features \"avx2\" {", 1);
        let (_, opt_c, ch_c) = vec_opt(&clamp, O3, false, true, false);
        let fc = body(&opt_c, "kernel");
        assert!(ch_c && fc.layout.iter().map(|&b| fc.block_insts(b).iter().filter(|&&i| matches!(*fc.inst(i), InstData::Store { value, .. } if fc.value_type(value) == Type::V256)).count()).max() == Some(4));

        // AVX2 masked tail shorter than one vector declined (-4 -> false, -64 -> true); known trip count unrolls whole; bounded single-base ptr IV.
        let f64b: Vec<u8> = (0..80).flat_map(|i| (f64::from(i) * 0.25 - 5.0).to_le_bytes()).collect();
        for (m, want) in [(-4i64, false), (-64, true)] {
            let s = format!(
                "func @kernel(i64, i64) -> f64 export target_features \"avx2\" {{\nblock0(p: i64, n: i64):\n  m = iconst.i64 {m}\n  tail = band n, m\n  z = fconst.f64 0x0\n  jump block1(tail, z)\nblock1(i: i64, acc: f64):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n  sh = iconst.i64 3\n  off = ishl i, sh\n  ptr = iadd p, off\n  x = load.f64 notrap ptr\n  prod = fmul x, x\n  next = fadd acc, prod\n  one = iconst.i64 1\n  i2 = iadd i, one\n  jump block1(i2, next)\nblock3:\n  return acc\n}}\n"
            );
            let (o, p, ch) = vec_opt(&s, O3, false, true, false);
            assert_eq!(ch, want);
            for n in [0i64, 1, 3, 4, 8, 63, 64, 70] { check_buf_kernel(&o, &p, "kernel", &[&f64b], |pt| vec![Val::ptr(pt[0]), Val::i64(n)]); }
        }
        let known = LOOP
            .replace("func @kernel(i64, i64, i64)", "func @kernel(i64, i64)")
            .replace("block0(dst: i64, src: i64, n: i64):", "  noalias_args 0 1\nblock0(dst: i64, src: i64):\n  n = iconst.i64 32")
            .replace("aligned", "notrap");
        let (ok, pk) = (parse(&known), opt(&known, O3));
        assert!(crate::util::analyses_loops(body(&pk, "kernel")).li().loops.is_empty() && kernel_loads(&pk, Type::I32).0 > 0);
        check_buf_kernel(&ok, &pk, "kernel", &[&[0u8; 128], &fill_bytes(6, 128)], |p| vec![Val::ptr(p[0]), Val::ptr(p[1])]);

        let sum_ir = |name: &str, mask_line: &str| {
            counted_loop(
                "i64, i64", "i32", "", "base: i64, n_raw: i64",
                &format!("{mask_line}  z32 = iconst.i32 0\n"), ", z32", ", acc: i32",
                "  two = iconst.i64 2\n  off = ishl i, two\n  p = iadd base, off\n  x = load.i32 notrap p\n  acc2 = iadd acc, x\n",
                ", acc2", "return acc",
            ).replacen("@kernel", name, 1)
        };
        let ptr_test = format!(
            "{}{}",
            sum_ir("@sum_bounded", "  mask = iconst.i64 255\n  n = band n_raw, mask\n"),
            sum_ir("@sum_unbounded", "").replace("n_raw: i64", "n: i64"),
        );
        let (op_m, pp_m) = (parse(&ptr_test), opt(&ptr_test, O3));
        let vsh = |f: &Function| {
            f.layout.iter().filter(|&&b| f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. })))
                .map(|&b| f.block_insts(b).iter().filter(|&&i| matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Ishl, .. })).count())
                .sum::<usize>()
        };
        assert!(vsh(body(&pp_m, "sum_bounded")) == 0 && vsh(body(&pp_m, "sum_unbounded")) > 0);
        let b32 = fold_bytes(Type::I32, &fold_values(80));
        for n in [0i64, 1, 7, 8, 16, 33, 64] {
            check_buf_kernel(&op_m, &pp_m, "sum_bounded", &[&b32], |p| vec![Val::ptr(p[0]), Val::i64(n)]);
            check_buf_kernel(&op_m, &pp_m, "sum_unbounded", &[&b32], |p| vec![Val::ptr(p[0]), Val::i64(n)]);
        }
    }

    // ---- 9. Widening sums, masked affine sums, x86 SAD / signed bias / qword minmax & FORGE_NO_V512 ----

    #[test]
    fn widening_sums_masked_affine_and_x86_specializations() {
        for pair @ (from, to, ext) in widen_pairs() {
            for (op, init) in [("iadd", 0u64), ("iadd", u64::MAX - 300), ("isub", 77)] {
                let init = init & mask(to, u128::MAX) as u64;
                for counted in [false, true] {
                    let src = widen_kernel(from, to, ext, op, init, counted);
                    let (orig, opt_m, ch) = vec_o2(&src);
                    assert!(ch);
                    check_widen(&orig, &opt_m, pair, op, init);
                }
            }
            let init = 0xffff_ffff_ffff_ff00 & mask(to, u128::MAX) as u64;
            let src = widen_kernel(from, to, ext, "iadd", init, false);
            let (orig, opt3) = (parse(&src), opt(&src, O3));
            assert_eq!(kernel_loads(&opt3, from), (9, 1));
            check_widen(&orig, &opt3, pair, "iadd", init);
        }

        let twice = widen_kernel(Type::I8, Type::I64, "uext", "iadd", 3, true).replace("  w = uext.i64 x\n", "  m = sext.i32 x\n  w = uext.i64 m\n");
        let (ot, pt, _) = vec_o2(&twice);
        let b8 = fold_bytes(Type::I8, &fold_values(140));
        for n in [0i64, 1, 15, 16, 17, 65, 130] { check_buf_kernel(&ot, &pt, "kernel", &[&b8], |p| vec![Val::ptr(p[0]), Val::i64(n)]); }
        let cmp_cnt = widen_kernel(Type::I32, Type::I64, "uext", "iadd", 0, true).replace("  w = uext.i64 x\n", "  k = iconst.i32 100\n  c = icmp slt x, k\n  w = uext.i64 c\n");
        let (oc, pc, chc) = vec_o2(&cmp_cnt);
        assert!(chc && !vector_ops(&pc).iter().any(|d| matches!(d, InstData::VBinary { op: BinaryOp::Ushr | BinaryOp::Sshr, shape: VecShape::I16x8 | VecShape::I32x4, .. })));
        let b32 = fold_bytes(Type::I32, &fold_values(80));
        for n in [0i64, 1, 7, 8, 17, 40] { check_buf_kernel(&oc, &pc, "kernel", &[&b32], |p| vec![Val::ptr(p[0]), Val::i64(n)]); }

        // Masked affine sums (`Widen::Masked`) require `bool` flag (plain/volatile stay safe).
        let flags_buf: Vec<u8> = (0..100).map(|i| u8::from(i < 32 || i % 3 == 1)).collect();
        for (ty, op, stride) in [("i64", "iadd", 1i64), ("i32", "isub", -3), ("i64", "iadd", i64::MAX)] {
            let src = counted_loop(
                "i64, i64", ty, "", "p: i64, n: i64",
                &format!("  z = iconst.{ty} 0\n  start = iconst.{ty} -9\n  step = iconst.{ty} {stride}\n"),
                ", start, z, z", &format!(", pos: {ty}, count: {ty}, sum: {ty}"),
                &format!("  address = iadd p, i\n  bit = load.i8 bool address\n  inc = uext.{ty} bit\n  c = iadd count, inc\n  term = select bit, pos, z\n  s = {op} sum, term\n  npos = iadd pos, step\n"),
                ", npos, c, s", "result = bxor sum, count\n  return result",
            );
            for x86 in [true, false] {
                let (o, p, ch) = vec_opt(&src, O3, false, x86, false);
                assert!(ch && count_insts(body(&p, "kernel"), |d| matches!(d, InstData::VReduce { shape: VecShape::I8x16, .. })) > 0);
                for n in [0i64, 1, 15, 16, 17, 33, 100] { check_buf_kernel(&o, &p, "kernel", &[&flags_buf], |pt| vec![Val::ptr(pt[0]), Val::i64(n)]); }
                let (op_m, pp_m, _) = vec_opt(&src.replace("load.i8 bool", "load.i8"), O3, false, x86, false);
                assert_eq!(count_insts(body(&pp_m, "kernel"), |d| matches!(d, InstData::VReduce { shape: VecShape::I8x16, .. })), 0);
                for n in [0i64, 1, 16, 33, 100] { check_buf_kernel(&op_m, &pp_m, "kernel", &[&flags_buf], |pt| vec![Val::ptr(pt[0]), Val::i64(n)]); }
                assert!(!vec_opt(&src.replace("load.i8 bool", "load.i8 bool volatile"), O3, false, x86, false).2);
            }
        }

        // x86 u8->u32 psadbw, AVX2 word sum (i32x8), signed byte bias, byte SAD.
        for (op, init) in [("iadd", 0u64), ("iadd", u32::MAX as u64 - 100), ("isub", 77)] {
            let (o, p, ch) = vec_opt(&widen_kernel(Type::I8, Type::I32, "uext", op, init, false), O3, false, true, false);
            assert!(ch && vector_ops(&p).iter().any(|d| matches!(*d, InstData::VBinary { op: BinaryOp::Ushr, shape: VecShape::I64x2, .. })));
            check_widen(&o, &p, (Type::I8, Type::I32, "uext"), op, init);
        }
        let wsum_base = widen_kernel(Type::I16, Type::I64, "uext", "iadd", u64::MAX - 512, false);
        for (lvl, avx2, want) in [(O3, true, true), (O3, false, false), (O2, true, false)] {
            let s = if avx2 { wsum_base.replacen(" export {", " export target_features \"avx2\" {", 1) } else { wsum_base.clone() };
            let (o, p, ch) = vec_opt(&s, lvl, false, true, false);
            assert!(ch && (count_insts(body(&p, "kernel"), |d| matches!(d, InstData::VReduce { op: BinaryOp::Iadd, shape: VecShape::I32x8, .. })) > 0) == want);
            check_widen(&o, &p, (Type::I16, Type::I64, "uext"), "iadd", u64::MAX - 512);
        }
        for (avx2, bsh, ssh) in [(false, VecShape::I8x16, VecShape::I64x2), (true, VecShape::I8x32, VecShape::I64x4)] {
            for (op, init, counted) in [("iadd", i64::MIN as u64, false), ("isub", i64::MAX as u64, true)] {
                let mut s = widen_kernel(Type::I8, Type::I64, "sext", op, init, counted);
                if avx2 { s = s.replacen(" export {", " export target_features \"avx2\" {", 1); }
                let (o, p, ch) = vec_opt(&s, O3, false, true, false);
                let ops = vector_ops(&p);
                assert!(
                    ch && ops.iter().any(|d| matches!(*d, InstData::VBinary { op: BinaryOp::Bxor, shape, .. } if shape == bsh))
                        && ops.iter().any(|d| matches!(*d, InstData::VBinary { op: BinaryOp::Ushr, shape, .. } if shape == ssh))
                        && !ops.iter().any(|d| matches!(d, InstData::VBinary { op: BinaryOp::Sshr, .. }))
                );
                check_widen(&o, &p, (Type::I8, Type::I64, "sext"), op, init);
            }
        }
        let sad_base = counted_loop(
            "i64, i64, i64, i64", "i64", "", "a: i64, b: i64, n: i64, seed: i64", "", ", seed", ", acc: i64",
            "  ap = iadd a, i\n  bp = iadd b, i\n  ax = load.i8 notrap ap\n  bx = load.i8 notrap bp\n  x = uext.i32 ax\n  y = uext.i32 bx\n  dif = isub x, y\n  z32 = iconst.i32 0\n  neg = ineg.i32 dif\n  negative = icmp slt dif, z32\n  abs = select negative, neg, dif\n  byte = trunc.i8 abs\n  word = uext.i64 byte\n  sum = iadd acc, word\n",
            ", sum", "return acc",
        );
        let sad_buf: Vec<u8> = (0..512).map(|i| ((i * 101 + i / 7) % 256) as u8).collect();
        for (feat, shape) in [("", VecShape::I8x16), (" target_features \"avx2\"", VecShape::I8x32)] {
            let s = sad_base.replacen(" export {", &format!(" export{feat} {{"), 1);
            let (o, p, ch) = vec_opt(&s, O3, false, true, false);
            let cnt = |m: &Module, op: BinaryOp| vector_ops(m).iter().filter(|&&d| matches!(d, InstData::VBinary { op: o, shape: sh, .. } if o == op && sh == shape)).count();
            assert!(ch && cnt(&p, BinaryOp::Umax) > 0 && cnt(&p, BinaryOp::Umax) == cnt(&p, BinaryOp::Umin));
            for &(ao, bo) in &[(0u64, 0u64), (0, 252), (3, 1)] {
                for n in [0i64, 1, 15, 16, 17, 32, 33, 65, 133] {
                    for seed in [0i64, -1, i64::MAX] {
                        check_shared_buf_kernel(&o, &p, "kernel", &sad_buf, |pt| vec![Val::ptr(pt + ao), Val::ptr(pt + bo), Val::i64(n), Val::i64(seed)]);
                    }
                }
            }
            for neg in [s.replace("uext.i32 ax", "sext.i32 ax"), s.replace("uext.i64 byte", "sext.i64 byte"), s.replace("icmp slt dif", "icmp ult dif"), s.replace("neg = ineg.i32 dif", "neg = bnot.i32 dif"), s.replace("load.i8 notrap ap", "load.i8 volatile ap")] {
                assert_eq!(cnt(&vec_opt(&neg, O3, false, true, false).1, BinaryOp::Umax), 0);
            }
        }

        // i64 minmax: declined on baseline x86-64, vectorized on AArch64, enabled on AVX512VL, disabled by FORGE_NO_V512.
        let b64 = fold_bytes(Type::I64, &fold_values(80));
        for op in ["umin", "umax", "smin", "smax"] {
            let red = fold_kernel(Type::I64, op, 25);
            assert!(!vec_opt(&red, O3, false, true, false).2 && vec_opt(&red, O3, false, false, false).2);
            let map = counted_loop(
                "ptr, ptr, ptr, i64", "", "  noalias_args 0 1 2\n", "pa: ptr, pb: ptr, pc: ptr, n: i64", "", "", "",
                &format!("  sh = iconst.i64 3\n  off = ishl i, sh\n  aa = iadd pa, off\n  ab = iadd pb, off\n  ac = iadd pc, off\n  x = load.i64 notrap aa\n  y = load.i64 notrap ab\n  r = {op} x, y\n  store notrap r, ac\n"),
                "", "return",
            );
            assert!(!vec_opt(&map, O3, false, true, false).2 && vec_opt(&map, O3, false, false, false).2);
            for feats in ["avx2", "avx512f", "avx512f,avx512vl"] {
                let s = red.replacen("export {", &format!("export target_features \"{feats}\" {{"), 1);
                let (o, p, ch) = vec_opt(&s, O3, false, true, false);
                assert_eq!(ch, feats.contains("avx512vl"));
                if ch {
                    assert!(count_insts(body(&p, "kernel"), |d| matches!(d, InstData::VReduce { shape: VecShape::I64x4, .. })) > 0);
                    for n in [0i64, 1, 4, 8, 9, 17, 33] { check_buf_kernel(&o, &p, "kernel", &[&b64], |pt| vec![Val::ptr(pt[0]), Val::i64(n)]); }
                }
            }
            let mut m = parse(&red.replacen("export {", "export target_features \"avx512f,avx512vl\" {", 1));
            m.decls.x86_64 = true;
            let k = m.decls.func_by_name("kernel").unwrap();
            let cx = PassCtx { decls: &m.decls, level: O3, attrs: None };
            assert!(target_of_with(m.body(k).unwrap(), &cx, false).qword_minmax);
            let dis = target_of_with(m.body(k).unwrap(), &cx, true);
            assert!(!dis.qword_minmax && !vectorize_loops(m.bodies[k.index()].as_mut().unwrap(), dis).0);
        }
    }

    // ---- 10. Ordered FP reductions & accumulator-first float min/max reductions ----

    #[test]
    fn ordered_fp_and_float_minmax_reductions() {
        let a32: Vec<u8> = (0..36).flat_map(|i| match i % 7 { 0 => 1e10f32, 1 => 1.0, 2 => -1e10, 3 => -0.0, 4 => f32::from_bits(1), 5 => -f32::from_bits(3), _ => (i as f32) * 0.137 - 2.5 }.to_le_bytes()).collect();
        let b32: Vec<u8> = (0..36).flat_map(|i| match i % 5 { 0 => 1.0f32, 1 => -0.0, 2 => 0.5, 3 => 1e-6, _ => -(i as f32) * 0.271 + 1.25 }.to_le_bytes()).collect();
        let dot_src = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @dot(i64, i64, i64, i64, i32) -> i32 export {
  noalias_args 0 2
block0(pa: i64, na: i64, pb: i64, nb: i64, init_b: i32):
  init = bitcast.f32 init_b
  z = iconst.i64 0
  jump block1(z, init)
block1(i: i64, acc: f32):
  go = icmp ugt na, i
  brif go, block2, block4
block2:
  one = iconst.i64 1
  inext = iadd i, one
  two = iconst.i64 2
  off = ishl i, two
  xa = iadd pa, off
  x = load.f32 notrap xa
  ok = icmp ugt nb, i
  brif ok, block3, block5
block3:
  xb = iadd pb, off
  y = load.f32 notrap xb
  prod = fmul x, y
  acc2 = fadd acc, prod
  jump block1(inext, acc2)
block4:
  bits = bitcast.i32 acc
  return bits
block5: cold
  call @panic_bounds(i, nb)
  trap 1
}
"#;
        let (od, pd) = (parse(dot_src), opt(dot_src, O3));
        let fd = body(&pd, "dot");
        assert!(count_insts(fd, |d| matches!(d, InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F32x4, .. })) > 0);
        assert!(count_insts(fd, |d| matches!(d, InstData::ExtractLane { shape: VecShape::F32x4, .. })) > 0 && count_insts(fd, |d| matches!(d, InstData::VReduce { .. })) == 0);
        for &init in &[0u32, 0x8000_0000, 0x7fc0_1234, (1e10f32).to_bits()] {
            for na in [0i64, 1, 4, 5, 16, 17, 33, 36] {
                for nb in [na, na.saturating_sub(1), 0] {
                    check_buf_kernel(&od, &pd, "dot", &[&a32, &b32], |p| vec![Val::ptr(p[0]), Val::i64(na), Val::ptr(p[1]), Val::i64(nb), Val::i32(init as i32)]);
                }
            }
        }

        let a64: Vec<u8> = (0..20).flat_map(|i| match i % 4 { 0 => 1e16f64, 1 => 1.0, 2 => -1e16, _ => -0.0 }.to_le_bytes()).collect();
        let b64: Vec<u8> = (0..20).flat_map(|i| (if i % 3 == 0 { -0.0f64 } else { 0.5 + i as f64 }).to_le_bytes()).collect();
        let dot64 = counted_loop(
            "i64, i64, i64, i64, i64", "i64", "", "pa: i64, pb: i64, n: i64, s0b: i64, d0b: i64",
            "  s0 = bitcast.f64 s0b\n  d0 = bitcast.f64 d0b\n", ", s0, d0", ", s: f64, d: f64",
            "  three = iconst.i64 3\n  off = ishl i, three\n  xa = iadd pa, off\n  xb = iadd pb, off\n  x = load.f64 notrap xa\n  y = load.f64 notrap xb\n  p = fmul x, y\n  s2 = fadd p, s\n  d2 = fsub d, p\n",
            ", s2, d2", "r = fadd s, d\n  bits = bitcast.i64 r\n  return bits",
        );
        let (o64, p64) = (parse(&dot64), opt(&dot64, O3));
        assert!(count_insts(body(&p64, "kernel"), |d| matches!(d, InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F64x2, .. })) > 0);
        for &(s0, d0) in &[(0u64, 0u64), (1 << 63, 1 << 63), (0x7ff8_0000_0000_1234, 0)] {
            for n in [0i64, 1, 2, 3, 8, 9, 19, 20] { check_buf_kernel(&o64, &p64, "kernel", &[&a64, &b64], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::i64(n), Val::u64(s0), Val::u64(d0)]); }
        }
        let mixed = counted_loop(
            "i64, i64, i64, i64", "i32", "  noalias_args 0 1 2\n", "pa: i64, pb: i64, pd: i64, n: i64",
            "  s0 = fconst.f32 0x0\n", ", s0", ", s: f32",
            "  two = iconst.i64 2\n  three = iconst.i64 3\n  o32 = ishl i, two\n  o64 = ishl i, three\n  xa = iadd pa, o32\n  xb = iadd pb, o64\n  xd = iadd pd, o64\n  x = load.f32 notrap xa\n  sq = fmul x, x\n  y = load.f64 notrap xb\n  w = fadd y, y\n  store notrap w, xd\n  s2 = fadd s, sq\n",
            ", s2", "bits = bitcast.i32 s\n  return bits",
        );
        let (om, pm) = (parse(&mixed), opt(&mixed, O3));
        assert!(count_insts(body(&pm, "kernel"), |d| matches!(d, InstData::ExtractLane { shape: VecShape::F32x4, lane: 1, .. })) > 0 && count_insts(body(&pm, "kernel"), |d| matches!(d, InstData::ExtractLane { shape: VecShape::F32x4, lane: 2 | 3, .. })) == 0);
        for n in [0i64, 1, 2, 3, 8, 16] { check_buf_kernel(&om, &pm, "kernel", &[&a32, &b64, &[0u8; 160]], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::ptr(p[2]), Val::i64(n)]); }

        let avx_dot = counted_loop(
            "i64, i64, i64", "f32", "", "pa: i64, pb: i64, n: i64",
            "  s0 = fconst.f32 0x0\n", ", s0", ", s: f32",
            "  two = iconst.i64 2\n  off = ishl i, two\n  xa = iadd pa, off\n  xb = iadd pb, off\n  x = load.f32 notrap xa\n  y = load.f32 notrap xb\n  p = fmul x, y\n  s2 = fadd s, p\n",
            ", s2", "return s",
        ).replacen(" export {", " export target_features \"avx2\" {", 1);
        assert!(count_insts(body(&opt_target(&avx_dot, O3, "x86_64-unknown-linux-gnu"), "kernel"), |d| matches!(d, InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F32x8, .. })) > 0);
        let wasm_dot = format!("ptr32\nwasm_simd\n{}", avx_dot.replace(" target_features \"avx2\"", "").replace("i64", "i32"));
        let wm = opt(&wasm_dot, O3);
        let wf = body(&wm, "kernel");
        assert!(count_insts(wf, |d| matches!(d, InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F32x4, .. })) > 0 && wf.layout_insts().all(|(_, i)| wasm_simd_ok(wf.inst(i))));

        // Accumulator-first fmin/fmax reductions (edge NaNs/signed zeros/subnormals/infs, top/bottom, SSE/AVX2/AArch64, RHS & wasm32 refused, mixed-width & dual).
        let edge_f32: Vec<u128> = [0u32, 0x8000_0000, 0x7f80_0000, 0xff80_0000, 1, 0x8000_0001, 0x007f_ffff, 0x3f80_0000, 0xbf80_0000, 0x7fc0_0000, 0xffc0_0000, 0x7fc0_1234, 0x7f80_0001, 0xffbf_1234]
            .into_iter().map(u128::from).chain((14..96).map(|i| ((i as f32) * 0.37 - 20.0).to_bits() as u128)).collect();
        let edge_f64: Vec<u128> = [0u64, 1 << 63, 0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000, 1, (1 << 63) | 1, 0x3ff0_0000_0000_0000, 0xbff0_0000_0000_0000, 0x7ff8_0000_0000_0000, 0xfff8_0000_dead_beef, 0x7ff0_0000_0000_0001]
            .into_iter().map(u128::from).chain((11..96).map(|i| ((i as f64) * 0.37 - 20.0).to_bits() as u128)).collect();
        let inits_f32 = [f32::NEG_INFINITY.to_bits() as u128, f32::INFINITY.to_bits() as u128, 0, 0x8000_0000, 0x7fc0_1234, 0x7f80_0001];
        let inits_f64 = [f64::NEG_INFINITY.to_bits() as u128, f64::INFINITY.to_bits() as u128, 0, 1 << 63, 0x7ff8_0000_1234_5678, 0x7ff0_0000_0000_0001];
        for (ty, t, bt, sh, step, bits, inits) in [(Type::F32, "f32", "i32", 2, 4, &edge_f32, &inits_f32[..]), (Type::F64, "f64", "i64", 3, 8, &edge_f64, &inits_f64[..])] {
            let raw: Vec<u8> = bits.iter().flat_map(|&b| if ty == Type::F32 { (b as u32).to_le_bytes().to_vec() } else { (b as u64).to_le_bytes().to_vec() }).collect();
            for (op, name) in [(BinaryOp::Fmax, "fmax"), (BinaryOp::Fmin, "fmin")] {
                for (bottom, acc_first) in [(false, true), (true, true), (false, false)] {
                    let upd = if acc_first { format!("{name} acc, x") } else { format!("{name} x, acc") };
                    for (triple, feat, shape) in [
                        ("x86_64-unknown-linux-gnu", "", if ty == Type::F32 { VecShape::F32x4 } else { VecShape::F64x2 }),
                        ("x86_64-unknown-linux-gnu", " target_features \"avx2\"", if ty == Type::F32 { VecShape::F32x8 } else { VecShape::F64x4 }),
                        ("aarch64-unknown-linux-gnu", "", if ty == Type::F32 { VecShape::F32x4 } else { VecShape::F64x2 }),
                    ] {
                        if !acc_first && !feat.is_empty() { continue; }
                        let src = if bottom {
                            format!("func @kernel(i64, i64, {bt}) -> {bt} export{feat} {{\nblock0(pa: i64, n: i64, ib: {bt}):\n  p0 = nonnull.i64 pa\n  init = bitcast.{t} ib\n  z = iconst.i64 0\n  empty = icmp eq n, z\n  brif empty, block3(init), block2(z, init)\nblock2(i: i64, acc: {t}):\n  sh = iconst.i64 {sh}\n  off = ishl i, sh\n  at = iadd p0, off\n  x = load.{t} notrap at\n  next = {upd}\n  one = iconst.i64 1\n  i2 = iadd i, one\n  done = icmp eq n, i2\n  brif done, block3(next), block2(i2, next)\nblock3(r: {t}):\n  b = bitcast.{bt} r\n  return b\n}}\n")
                        } else {
                            format!("func @kernel(i64, i64, {bt}) -> {bt} export{feat} {{\nblock0(pa: i64, n: i64, ib: {bt}):\n  p0 = nonnull.i64 pa\n  init = bitcast.{t} ib\n  sh = iconst.i64 {sh}\n  len = ishl n, sh\n  end = iadd p0, len\n  jump block1(p0, init)\nblock1(p: i64, acc: {t}):\n  go = icmp ne p, end\n  brif go, block2, block3\nblock2:\n  x = load.{t} notrap p\n  acc2 = {upd}\n  step = iconst.i64 {step}\n  p2 = iadd p, step\n  jump block1(p2, acc2)\nblock3:\n  b = bitcast.{bt} acc\n  return b\n}}\n")
                        };
                        let (orig, opt_m) = (parse(&src), opt_target(&src, O3, triple));
                        let f = body(&opt_m, "kernel");
                        if acc_first {
                            assert!(count_insts(f, |d| matches!(*d, InstData::VBinary { op: o, shape: s, .. } if o == op && s == shape)) > 0);
                            assert!(count_insts(f, |d| matches!(*d, InstData::VReduce { op: o, shape: s, .. } if o == op && s == shape)) > 0);
                            assert_eq!(count_insts(f, |d| matches!(d, InstData::ExtractLane { .. })), 0);
                        } else {
                            assert_eq!(count_insts(f, |d| matches!(*d, InstData::VReduce { op: o, .. } if o == op)), 0);
                        }
                        for &init in inits {
                            let iv = if ty == Type::F32 { Val::i32(init as u32 as i32) } else { Val::u64(init as u64) };
                            for &n in &[0i64, 1, 2, 4, 7, 8, 9, 17, 33, 65] {
                                check_buf_kernel(&orig, &opt_m, "kernel", &[&raw], |p| vec![Val::ptr(p[0]), Val::i64(n), iv]);
                                if n == 33 {
                                    let exp = bits[..33].iter().fold(init, |a, &x| if acc_first { float_minmax_bits(ty, a, x, op == BinaryOp::Fmax) } else { float_minmax_bits(ty, x, a, op == BinaryOp::Fmax) });
                                    let got = run_buf(&opt_m, "kernel", &[&raw], 100_000, |p| vec![Val::ptr(p[0]), Val::i64(33), iv]).0.unwrap()[0].as_u64();
                                    assert_eq!(got, exp as u64);
                                }
                            }
                        }
                    }
                }
            }
        }
        let wasm_mm = "ptr32\nwasm_simd\nfunc @kernel(i32, i32) -> f32 export {\nblock0(pa: i32, n: i32):\n  zero = iconst.i32 0\n  init = fconst.f32 0xff800000\n  jump block1(pa, zero, init)\nblock1(p: i32, i: i32, acc: f32):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n  x = load.f32 notrap p\n  acc2 = fmax acc, x\n  four = iconst.i32 4\n  p2 = iadd p, four\n  one = iconst.i32 1\n  i2 = iadd i, one\n  jump block1(p2, i2, acc2)\nblock3:\n  return acc\n}\n";
        assert!(!vec_o2(wasm_mm).2);

        let raw32: Vec<u8> = edge_f32.iter().flat_map(|&b| (b as u32).to_le_bytes()).collect();
        let raw64: Vec<u8> = edge_f64.iter().flat_map(|&b| (b as u64).to_le_bytes()).collect();
        let mixed_mm = counted_loop(
            "i64, i64, i64, i64, i32", "i32", "  noalias_args 0 1 2\n", "pa: i64, pb: i64, pd: i64, n: i64, init_bits: i32",
            "  init = bitcast.f32 init_bits\n", ", init", ", acc: f32",
            "  two = iconst.i64 2\n  three = iconst.i64 3\n  o32 = ishl i, two\n  o64 = ishl i, three\n  xa = iadd pa, o32\n  xb = iadd pb, o64\n  xd = iadd pd, o64\n  x = load.f32 notrap xa\n  y = load.f64 notrap xb\n  w = fadd y, y\n  store notrap w, xd\n  acc2 = fmax acc, x\n",
            ", acc2", "bits = bitcast.i32 acc\n  return bits",
        );
        let (omm, pmm) = (parse(&mixed_mm), opt_target(&mixed_mm, O3, "x86_64-unknown-linux-gnu"));
        for &init in &[inits_f32[0], inits_f32[2], inits_f32[4]] {
            for n in [0i64, 1, 2, 3, 8, 9, 17, 33] {
                check_buf_kernel(&omm, &pmm, "kernel", &[&raw32, &raw64, &[0u8; 512]], |p| {
                    vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::ptr(p[2]), Val::i64(n), Val::i32(init as u32 as i32)]
                });
            }
        }
        let dual_mm = "func @kernel(i64, i64, i32, i32) -> i64 export target_features \"avx2\" {\nblock0(pa: i64, n: i64, imx: i32, imn: i32):\n  p0 = nonnull.i64 pa\n  amax0 = bitcast.f32 imx\n  amin0 = bitcast.f32 imn\n  sh = iconst.i64 2\n  len = ishl n, sh\n  end = iadd p0, len\n  jump block1(p0, amax0, amin0)\nblock1(p: i64, amax: f32, amin: f32):\n  go = icmp ne p, end\n  brif go, block2, block3\nblock2:\n  x = load.f32 notrap p\n  mx = fmax amax, x\n  mn = fmin amin, x\n  four = iconst.i64 4\n  p2 = iadd p, four\n  jump block1(p2, mx, mn)\nblock3:\n  bm = bitcast.i32 amax\n  bn = bitcast.i32 amin\n  wm = uext.i64 bm\n  wn = uext.i64 bn\n  r = bxor wm, wn\n  return r\n}\n";
        let (odm, pdm) = (parse(dual_mm), opt_target(dual_mm, O3, "x86_64-unknown-linux-gnu"));
        assert!(count_insts(body(&pdm, "kernel"), |d| matches!(d, InstData::VReduce { op: BinaryOp::Fmax, shape: VecShape::F32x8, .. })) > 0 && count_insts(body(&pdm, "kernel"), |d| matches!(d, InstData::VReduce { op: BinaryOp::Fmin, shape: VecShape::F32x8, .. })) > 0);
        for n in [0i64, 1, 8, 17, 33, 65] {
            check_buf_kernel(&odm, &pdm, "kernel", &[&raw32], |p| vec![Val::ptr(p[0]), Val::i64(n), Val::i32(inits_f32[0] as u32 as i32), Val::i32(inits_f32[1] as u32 as i32)]);
        }
    }

    // ---- 11. AArch64 narrow halves, narrow absdiff, bounded SAD, word energy, and 32x32->64 widening product ----

    #[test]
    fn aarch64_narrow_halves_absdiff_bounded_sad_and_word_energy() {
        let mut words = fold_values(48);
        words[..4].copy_from_slice(&[0, u64::MAX, 1 << 31, 1]);
        let wbuf = fold_bytes(Type::I64, &words);
        let narrow = counted_loop(
            "i64, i64, i64, i32, i32", "", "", "src: i64, dst: i64, n: i64, l: i32, flag: i32",
            "  one32 = iconst.i32 1\n  q = band flag, one32\n", "", "",
            "  three = iconst.i64 3\n  two = iconst.i64 2\n  a = ishl i, three\n  b = ishl i, two\n  from = iadd src, a\n  to = iadd dst, b\n  x = load.i64 notrap aligned from\n  m = trunc.i32 x\n  shifted = ushr m, l\n  inv = bnot.i32 shifted\n  delta = band inv, q\n  count = iadd delta, l\n  bit = ishl one32, count\n  result = bxor bit, m\n  store notrap aligned result, to\n",
            "", "return",
        );
        let (on, pn, chn) = vec_opt(&narrow, O3, true, false, false);
        let fn_k = body(&pn, "kernel");
        assert!(chn && count_insts(fn_k, |d| matches!(d, InstData::Load { ty: Type::V128, .. })) == 2);
        assert!(count_insts(fn_k, |d| matches!(d, InstData::Shuffle { idx, .. } if *idx == lane_shuffle([0, 2, 4, 6]))) == 1);
        assert!(count_insts(fn_k, |d| matches!(d, InstData::VBinary { op: BinaryOp::Ushr | BinaryOp::Ishl, .. })) == 0 && count_insts(fn_k, |d| matches!(d, InstData::VSelect { .. })) == 1 && find_aliased_operand(fn_k).is_none());
        for l in [0i32, 1, 15, 31, 32, 63, i32::MIN, -1] {
            for q in [0, 1] {
                for (off, n) in [(224u64, 23i64), (8, 7)] {
                    check_shared_buf_kernel(&on, &pn, "kernel", &wbuf, |p| vec![Val::ptr(p), Val::ptr(p + off), Val::i64(n), Val::i32(l), Val::i32(q)]);
                }
            }
        }
        for var in [narrow.replace("band inv, q", "band inv, flag"), narrow.replace("ushr m, l", "ushr m, q"), narrow.replace("band inv, q", "band inv, m"), narrow.replace("bxor bit, m", "bxor bit, shifted")] {
            let (ov, pv, ch) = vec_opt(&var, O3, true, false, false);
            assert!(ch && count_insts(body(&pv, "kernel"), |d| matches!(d, InstData::VBinary { op: BinaryOp::Ushr, .. })) > 0);
            check_shared_buf_kernel(&ov, &pv, "kernel", &wbuf, |p| vec![Val::ptr(p), Val::ptr(p + 224), Val::i64(19), Val::i32(31), Val::i32(3)]);
        }
        let hi_src = narrow.replace("result = bxor bit, m", "width = iconst.i64 32\n  upper = ushr x, width\n  high = trunc.i32 upper\n  pred = icmp ult high, m\n  result = select pred, high, m");
        let (oh, ph, chh) = vec_opt(&hi_src, O2, true, false, false);
        assert!(chh && [[0, 2, 4, 6], [1, 3, 5, 7]].into_iter().all(|l| count_insts(body(&ph, "kernel"), |d| matches!(d, InstData::Shuffle { idx, .. } if *idx == lane_shuffle(l))) > 0));
        check_shared_buf_kernel(&oh, &ph, "kernel", &wbuf, |p| vec![Val::ptr(p), Val::ptr(p + 224), Val::i64(23), Val::i32(0), Val::i32(0)]);
        let simple = narrow.replace("result = bxor bit, m", "result = iadd m, one32");
        for (v, arm, x86) in [
            (simple.replace("store notrap aligned", "store aligned"), true, false),
            (simple.replace("one = iconst.i64 1", "store notrap m, to+128\n  one = iconst.i64 1"), true, false),
            (narrow.replace("aligned result, to", "aligned bit, to"), true, false),
            (simple.clone(), false, true),
            (format!("ptr32\nwasm_simd\n{}", simple.replace("i64", "i32").replace("load.i32", "load.i64")), false, false),
        ] {
            let (_, pm, ch) = vec_opt(&v, O3, arm, x86, false);
            assert!(ch && count_insts(body(&pm, "kernel"), |d| matches!(d, InstData::Shuffle { idx, .. } if *idx == lane_shuffle([0, 2, 4, 6]))) == 0);
        }

        // AArch64 narrow absdiff (uext/sext) + bounded DotProd byte SAD (65536 limit & gating).
        let abs_src = |ea: &str, eb: &str, cond: &str| {
            counted_loop(
                "i64, i64, i64, i64", "i64", "", "p: i64, q: i64, n: i64, init: i64", "", ", init", ", acc: i64",
                &format!("  px = iadd p, i\n  qx = iadd q, i\n  x = load.i8 notrap px\n  y = load.i8 notrap qx\n  a = {ea}.i32 x\n  b = {eb}.i32 y\n  d = isub a, b\n  z32 = iconst.i32 0\n  neg = ineg.i32 d\n  m = icmp {cond}\n  mag = select m, neg, d\n  byte = trunc.i8 mag\n  sample = uext.i64 byte\n  sum = iadd acc, sample\n"),
                ", sum", "return acc",
            )
        };
        let (ab1, ab2) = (fill_bytes(71, 160), fill_bytes(72, 160));
        let has_vicmp = |m: &Module, cc: IntCC| count_insts(body(m, "kernel"), |d| matches!(*d, InstData::VIcmp { cc: c, shape: VecShape::I8x16, .. } if c == cc)) > 0;
        for (ext, cc) in [("uext", IntCC::Ult), ("sext", IntCC::Slt)] {
            for cond in ["slt d, z32", "sle d, z32", "sgt z32, d"] {
                let (oa, pa, ch) = vec_opt(&abs_src(ext, ext, cond), O3, true, false, false);
                assert!(ch && has_vicmp(&pa, cc));
                for n in [0i64, 1, 15, 16, 17, 33, 65, 129] { check_buf_kernel(&oa, &pa, "kernel", &[&ab1, &ab2], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::i64(n), Val::i64(0)]); }
            }
        }
        assert!(!has_vicmp(&vec_opt(&abs_src("uext", "sext", "slt d, z32"), O3, true, false, false).1, IntCC::Ult));
        assert!(!has_vicmp(&vec_opt(&abs_src("uext", "uext", "sgt d, z32"), O3, true, false, false).1, IntCC::Ult));
        assert!(!has_vicmp(&vec_opt(&abs_src("uext", "uext", "slt d, z32"), O3, false, true, false).1, IntCC::Ult));

        let bsad = abs_src("uext", "uext", "slt d, z32");
        let has_bsad = |m: &Module| count_insts(body(m, "kernel"), |d| matches!(d, InstData::VReduce { op: BinaryOp::Iadd, shape: VecShape::I32x4, .. })) > 0;
        let (ob, pb, chb) = vec_opt(&bsad, O3, true, false, true);
        let fk = body(&pb, "kernel");
        assert!(chb && has_bsad(&pb) && count_insts(fk, |d| matches!(*d, InstData::Icmp { cc: IntCC::Ugt, args: [_, lim] } if iconst_of(fk, lim).is_some_and(|(_, n)| n == SAD_MAX_TRIPS - SAD_MIN_TRIPS))) > 0);
        let (ff, zz) = (vec![0xffu8; 65_560], vec![0u8; 65_560]);
        for (idx, n) in [0i64, 1, 16, 17, 65, 127, 128, 129, 255, 65_535, 65_536, 65_537, 65_546].into_iter().enumerate() {
            let init = if idx % 2 == 0 { 5u64 } else { u64::MAX - 7 };
            if n <= 255 {
                check_buf_kernel(&ob, &pb, "kernel", &[&ff[..300], &zz[..300]], |p| vec![Val::ptr(p[0] + 7), Val::ptr(p[1] + 7), Val::i64(n), Val::u64(init)]);
            } else {
                let (r0, _, _, _) = run_buf(&ob, "kernel", &[&ff, &zz], 2_000_000, |p| vec![Val::ptr(p[0] + 7), Val::ptr(p[1] + 7), Val::i64(n), Val::u64(init)]);
                let (r1, _, _, _) = run_buf(&pb, "kernel", &[&ff, &zz], 2_000_000, |p| vec![Val::ptr(p[0] + 7), Val::ptr(p[1] + 7), Val::i64(n), Val::u64(init)]);
                assert_eq!(r0.unwrap()[0].as_u64(), init.wrapping_add(n as u64 * 255));
                assert_eq!(r1.unwrap()[0].as_u64(), init.wrapping_add(n as u64 * 255));
            }
        }
        for (lvl, arm, dot, want) in [(O3, true, true, true), (O3, true, false, false), (O2, true, true, false), (O3, false, true, false)] {
            assert_eq!(has_bsad(&vec_opt(&bsad, lvl, arm, !arm, dot).1), want);
        }
        for neg in [bsad.replace("uext.i32", "sext.i32"), bsad.replace("slt d, z32", "sgt d, z32"), bsad.replace("x = load.i8 notrap px", "x = load.i8 px"), bsad.replace("mag = select", "store notrap x, qx\n  mag = select")] {
            assert!(!has_bsad(&vec_opt(&neg, O3, true, false, true).1));
        }

        // AArch64 signed i16 word energy squares + negative matcher checks.
        let mut wvals = fold_values(140);
        wvals[..8].copy_from_slice(&[0x8000, 0x8000, 0x8000, 0x8000, 0x7fff, 0, 0xffff, 1]);
        let wb = fold_bytes(Type::I16, &wvals);
        for (ext, epi) in [("  e = sext.i64 x", "  w = imul e, e"), ("  e = sext.i32 x", "  sq = imul e, e\n  w = uext.i64 sq"), ("  e = sext.i32 x", "  sq = imul e, e\n  w = sext.i64 sq")] {
            let src = widen_kernel(Type::I16, Type::I64, "sext", "iadd", u64::MAX - (1 << 30) + 1, false).replace("  w = sext.i64 x", &format!("{ext}\n{epi}"));
            let (oe, pe, ch) = vec_opt(&src, O3, true, false, false);
            let ops = vector_ops(&pe);
            let muls = ops.iter().filter(|d| matches!(d, InstData::VBinary { op: BinaryOp::Imul, shape: VecShape::I32x4, .. })).count();
            let pairs = ops.iter().filter(|d| matches!(d, InstData::VBinary { op: BinaryOp::Ushr, shape: VecShape::I64x2, .. })).count();
            assert!(ch && muls >= 2 && pairs == muls);
            for n in [0i64, 1, 7, 8, 16, 17, 33, 65, 130] { check_buf_kernel(&oe, &pe, "kernel", &[&wb], |p| vec![Val::ptr(p[0]), Val::i64(n)]); }
        }
        let sq_base = widen_kernel(Type::I16, Type::I64, "sext", "iadd", 0, true).replace("  w = sext.i64 x", "  e = sext.i32 x\n  sq = imul e, e\n  w = uext.i64 sq");
        for (s, want) in [(sq_base.clone(), true), (sq_base.replace("sext.i32 x", "uext.i32 x"), false), (sq_base.replace("sq = imul e, e", "c = iconst.i32 5\n  sq = imul e, c"), false)] {
            let m = parse(&s);
            let f = body(&m, "kernel");
            let mut uses = FxHashMap::default();
            for (_, i) in f.layout_insts() { f.for_each_arg(i, |v| *uses.entry(f.resolve(v)).or_default() += 1); }
            let insts = f.layout_insts().map(|(_, i)| (i, ())).collect();
            let x = f.layout_insts().find_map(|(_, i)| matches!(*f.inst(i), InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, .. }).then(|| f.first_result(i))).unwrap();
            assert_eq!(widening_word_square(f, BinaryOp::Iadd, x, Type::I64, &uses, &insts).is_some(), want);
        }
    }

    #[test]
    fn aarch64_widening_product_ir_refinement_negatives_and_targets() {
        let prod_ir = |signed: bool, sq: bool, counted: bool, init: u64| {
            let ext = if signed { "sext" } else { "uext" };
            let body_ir = if sq {
                format!("  sh = iconst.i64 2\n  off = ishl i, sh\n  aa = iadd pa, off\n  x = load.i32 notrap aa\n  wx = {ext}.i64 x\n  prod = imul wx, wx\n  next = iadd acc, prod\n  one = iconst.i64 1\n  i2 = iadd i, one\n")
            } else {
                format!("  sh = iconst.i64 2\n  off = ishl i, sh\n  aa = iadd pa, off\n  bb = iadd pb, off\n  x = load.i32 notrap aa\n  y = load.i32 notrap bb\n  wx = {ext}.i64 x\n  wy = {ext}.i64 y\n  prod = imul wx, wy\n  next = iadd acc, prod\n  one = iconst.i64 1\n  i2 = iadd i, one\n")
            };
            if counted {
                format!("func @kernel(i64, i64, i64) -> i64 export {{\nblock0(pa: i64, pb: i64, n: i64):\n  zero = iconst.i64 0\n  init = iconst.i64 {init}\n  jump block1(zero, init)\nblock1(i: i64, acc: i64):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n{body_ir}  jump block1(i2, next)\nblock3:\n  return acc\n}}\n")
            } else {
                format!("func @kernel(i64, i64, i64) -> i64 export {{\nblock0(pa: i64, pb: i64, n: i64):\n  zero = iconst.i64 0\n  init = iconst.i64 {init}\n  empty = icmp eq n, zero\n  brif empty, block3(init), block2(zero, init)\nblock2(i: i64, acc: i64):\n{body_ir}  done = icmp eq n, i2\n  brif done, block3(next), block2(i2, next)\nblock3(r: i64):\n  return r\n}}\n")
            }
        };
        let mut va = vec![0u64, 1, u32::MAX as u64, 0x8000_0000, 0x7fff_ffff, 0xffff_ffff, 2, 0xdead_beef];
        va.extend(fold_values(160).into_iter().skip(8));
        let vb: Vec<u64> = fold_values(160).into_iter().enumerate().map(|(i, x)| x ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)).collect();
        let (ba, bb) = (fold_bytes(Type::I32, &va), fold_bytes(Type::I32, &vb));

        for signed in [false, true] {
            for sq in [false, true] {
                for counted in [false, true] {
                    let per = if sq { 1 } else { 2 };
                    let s0 = prod_ir(signed, sq, counted, 0);
                    let (_, o2m, ch2) = vec_opt(&s0, O2, true, false, false);
                    let (orig, o3m, ch3) = vec_opt(&s0, O3, true, false, false);
                    assert!(ch2 && ch3 && kernel_loads(&o2m, Type::I32) == (per * 2, per) && kernel_loads(&o3m, Type::I32) == (per * 9, per));
                    let f = body(&o3m, "kernel");
                    let idxs: Vec<[u8; 16]> = f.layout_insts().filter_map(|(_, i)| match *f.inst(i) { InstData::Shuffle { idx, .. } => Some(idx), _ => None }).collect();
                    if signed {
                        assert!(idxs.contains(&S32_LOW_IDX) && idxs.contains(&S32_HIGH_IDX) && !idxs.contains(&VecShape::WIDEN_LOW_U32));
                    } else {
                        assert!(idxs.contains(&VecShape::WIDEN_LOW_U32) && idxs.contains(&VecShape::WIDEN_HIGH_U32) && count_insts(f, |d| matches!(d, InstData::VBinary { op: BinaryOp::Sshr, shape: VecShape::I64x2, .. })) == 0);
                    }
                    assert!(f.layout_insts().filter_map(|(_, i)| match *f.inst(i) { InstData::VBinary { op: BinaryOp::Imul, shape: VecShape::I64x2, args: [a, b] } => Some(f.resolve(a) == f.resolve(b)), _ => None }).all(|same| same == sq));
                    let full = opt_target(&s0, O3, "aarch64-unknown-linux-gnu");
                    for n in [0i64, 1, 3, 4, 7, 8, 9, 16, 17, 33, 65, 140] {
                        check_buf_kernel(&orig, &full, "kernel", &[&ba, &bb], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::i64(n)]);
                    }
                }
            }
            let (ow, pw, chw) = vec_opt(&prod_ir(signed, false, true, u64::MAX - 255), O3, true, false, false);
            assert!(chw);
            for n in [0i64, 1, 7, 8, 33, 65] { check_buf_kernel(&ow, &pw, "kernel", &[&ba, &bb], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::i64(n)]); }
        }

        let base = prod_ir(false, false, true, 0);
        let i64_mul = counted_loop(
            "i64, i64, i64", "i64", "", "pa: i64, pb: i64, n: i64", "  init = iconst.i64 0\n", ", init", ", acc: i64",
            "  sh = iconst.i64 3\n  off = ishl i, sh\n  aa = iadd pa, off\n  bb = iadd pb, off\n  x = load.i64 notrap aa\n  y = load.i64 notrap bb\n  prod = imul x, y\n  na = iadd acc, prod\n",
            ", na", "return acc",
        );
        for neg in [
            base.replace("wy = uext.i64 y", "wy = sext.i64 y"),
            base.replace("next = iadd acc, prod", "next = isub acc, prod"),
            base.replace("  next = iadd acc, prod", "  store notrap x, bb\n  next = iadd acc, prod"),
            base.replace("x = load.i32 notrap aa", "x = load.i32 volatile aa"),
            base.replace("sh = iconst.i64 2", "sh = iconst.i64 3"),
            base.replace("aa = iadd pa, off\n  bb = iadd pb, off", "aa = isub pa, off\n  bb = isub pb, off"),
            base.replace("x = load.i32 notrap aa", "x = load.i32 notrap aa\n  m = iconst.i32 255\n  xm = band x, m").replace("wx = uext.i64 x", "wx = uext.i64 xm"),
            base.replace("prod = imul wx, wy", "ex = iadd wx, wx\n  prod = imul wx, wy"),
            base.replace("prod = imul wx, wy", "prod = imul wx, wy\n  ex = iadd prod, prod"),
            prod_ir(false, true, true, 0).replace("prod = imul wx, wx", "ex = iadd wx, wx\n  prod = imul wx, wx"),
            i64_mul,
        ] {
            assert!(!vec_opt(&neg, O3, true, false, false).2, "{neg}");
        }
        assert!(!vec_opt(&base, O3, false, false, false).2 && !vec_opt(&base, O2, false, true, false).2 && !vec_opt(&prod_ir(true, false, true, 0), O3, false, true, false).2);
        let (_, x86m, chx) = vec_opt(&base, O3, false, true, false);
        assert!(chx && count_insts(body(&x86m, "kernel"), |d| matches!(d, InstData::VBinary { op: BinaryOp::Imul, shape: VecShape::I64x2, .. })) > 0 && count_insts(body(&x86m, "kernel"), |d| matches!(d, InstData::VBinary { op: BinaryOp::Sshr, shape: VecShape::I64x2, .. })) == 0);
        let wasm_p = format!(
            "ptr32\nwasm_simd\n{}",
            base.replace("(i64, i64, i64)", "(i32, i32, i32)").replace("pa: i64, pb: i64, n: i64", "pa: i32, pb: i32, n: i32")
                .replace("zero = iconst.i64 0", "zero = iconst.i32 0").replace("i: i64", "i: i32")
                .replace("sh = iconst.i64 2", "sh = iconst.i32 2").replace("one = iconst.i64 1", "one = iconst.i32 1")
        );
        assert!(vec_opt(&wasm_p, O3, false, false, false).2);
    }

    // ---- 12. AArch64 multi-stream pointer-IV promotion ----

    #[test]
    fn aarch64_multi_stream_pointer_iv() {
        let vbs = |f: &Function| f.layout.iter().copied().filter(|&b| f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. }))).collect::<Vec<_>>();
        let sh_cnt = |f: &Function, b: Block| f.block_insts(b).iter().filter(|&&i| matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Ishl, .. })).count();
        let assert_piv = |f: &Function, groups: usize| {
            let bs = vbs(f);
            assert!(!bs.is_empty());
            for b in bs {
                assert_eq!(f.block_params(b).iter().filter(|&&p| f.value_type(p) == f.ptr_ty()).count(), groups, "{f}");
                assert_eq!(sh_cnt(f, b), 0, "{f}");
                assert!(f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::Icmp { cc: IntCC::Ne, .. })));
            }
        };
        let assert_no_piv = |f: &Function| { let bs = vbs(f); assert!(!bs.is_empty() && bs.iter().any(|&b| sh_cnt(f, b) > 0), "{f}"); };
        let assert_tail_ind_end = |f: &Function| {
            let sbody = f.layout.iter().copied().find(|&b| f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::Load { ty, .. } if ty != Type::V128 && ty.is_int()))).expect("scalar tail");
            let header = match *f.inst(f.terminator(sbody).unwrap()) { InstData::Jump { dest } => dest.block, _ => panic!("scalar latch:\n{f}") };
            let (hpos, bs) = (f.layout.iter().position(|&b| b == header).unwrap(), vbs(f));
            let mut found = false;
            for &b in &f.layout {
                let Some(t) = f.terminator(b) else { continue };
                let mut check = |bc: BlockCall| {
                    if bc.block != header { return; }
                    let Some(&v) = f.list(bc.args).first() else { return };
                    let ValueDef::Result(inst, 0) = f.value_def(v) else { return };
                    if matches!(*f.inst(inst), InstData::Binary { op: BinaryOp::Iadd, .. })
                        && let Some(gb) = f.layout.iter().copied().find(|&bb| f.block_insts(bb).contains(&inst))
                        && !bs.contains(&gb)
                        && f.layout.iter().position(|&bb| bb == gb).is_some_and(|pos| pos < hpos)
                    {
                        found = true;
                    }
                };
                match *f.inst(t) {
                    InstData::Jump { dest } => check(dest),
                    InstData::Brif { then_dest, else_dest, .. } => { check(then_dest); check(else_dest); }
                    _ => {}
                }
            }
            assert!(found, "scalar tail not re-entered with ind_end:\n{f}");
        };

        let two_stream = |elem: &str, sh: u32, start: u64, cc: &str, mask: Option<u64>| {
            let (ms, bnd) = match mask { Some(m) => (format!("  mask = iconst.i64 {m}\n  n = band n_raw, mask\n"), "n"), None => (String::new(), "n_raw") };
            format!("func @kernel(i64, i64, i64) -> {elem} export {{\nblock0(pa: i64, pb: i64, n_raw: i64):\n{ms}  st = iconst.i64 {start}\n  zacc = iconst.{elem} 0\n  jump block1(st, zacc)\nblock1(i: i64, acc: {elem}):\n  go = icmp {cc} i, {bnd}\n  brif go, block2, block3\nblock2:\n  sh = iconst.i64 {sh}\n  off = ishl i, sh\n  from = iadd pa, off\n  other = iadd pb, off\n  x = load.{elem} notrap from\n  y = load.{elem} notrap other\n  z = bxor x, y\n  acc2 = iadd acc, z\n  one = iconst.i64 1\n  next = iadd i, one\n  jump block1(next, acc2)\nblock3:\n  return acc\n}}\n")
        };
        let (ba, bb) = (fill_bytes(81, 768), fill_bytes(82, 768));

        for (elem, sh, start, cc, mask, lvl, arm, x86, expect_piv) in [
            ("i32", 2, 0, "ult", Some(255), O3, true, false, true),
            ("i64", 3, 0, "ult", Some(255), O3, true, false, true),
            ("i32", 2, 3, "ult", Some(255), O3, true, false, true),
            ("i32", 2, 0, "ne", Some(255), O2, true, false, true),
            ("i32", 2, 1, "ne", Some(255), O2, true, false, false),
            ("i32", 2, 0, "ult", None, O3, true, false, false),
            ("i32", 2, 0, "slt", Some(255), O3, true, false, false),
            ("i32", 2, 0, "ult", Some(255), O3, false, false, false),
            ("i32", 2, 0, "ult", Some(255), O3, false, true, false),
        ] {
            let (orig, opt_m, ch) = vec_opt(&two_stream(elem, sh, start, cc, mask), lvl, arm, x86, false);
            assert!(ch);
            let f = body(&opt_m, "kernel");
            if expect_piv { assert_piv(f, 2); assert_tail_ind_end(f); } else { assert_no_piv(f); }
            for len in [0i64, 1, 7, 8, 9, 17, 33] {
                check_buf_kernel(&orig, &opt_m, "kernel", &[&ba, &bb], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::i64(start as i64 + len)]);
            }
        }

        // 3-stream load/load/store (i32 shift 2 and i8 shift 0) with overlap guard.
        for (ty, step) in [("i32", "  two = iconst.i64 2\n  off = ishl i, two\n  from_a = iadd pa, off\n  from_b = iadd pb, off\n  to = iadd out, off\n"), ("i8", "  from_a = iadd pa, i\n  from_b = iadd pb, i\n  to = iadd out, i\n")] {
            let s3 = counted_loop(
                "i64, i64, i64, i64", "", "", "out: i64, pa: i64, pb: i64, n_raw: i64",
                "  mask = iconst.i64 255\n  n = band n_raw, mask\n", "", "",
                &format!("{step}  x = load.{ty} notrap from_a\n  y = load.{ty} notrap from_b\n  z = iadd x, y\n  store notrap z, to\n"),
                "", "return",
            );
            let (o3s, p3s, ch) = vec_opt(&s3, O3, true, false, false);
            assert!(ch);
            assert_piv(body(&p3s, "kernel"), 3);
            let mem = fill_bytes(83, 1024);
            for disp in [0u64, 256, 512, 516] {
                for n in [0i64, 1, 8, 9, 17, 33] { check_shared_buf_kernel(&o3s, &p3s, "kernel", &mem, |p| vec![Val::ptr(p + disp), Val::ptr(p), Val::ptr(p + 256), Val::i64(n)]); }
            }
        }

        // Mixed u32/u64 shifts, same-base shared (1 group) & distinct shifts (2 groups).
        for (m, ok) in [(255u64, true), (0x2000_0000_0000_00ff, false)] {
            let ms = counted_loop(
                "i64, i64, i64", "i64", "", "pa: i64, pb: i64, n_raw: i64",
                &format!("  mask = iconst.i64 {m}\n  n = band n_raw, mask\n  z32 = iconst.i32 0\n  z64 = iconst.i64 0\n"),
                ", z32, z64", ", acc32: i32, acc64: i64",
                "  two = iconst.i64 2\n  three = iconst.i64 3\n  o32 = ishl i, two\n  o64 = ishl i, three\n  xa = iadd pa, o32\n  xb = iadd pb, o64\n  x = load.i32 notrap xa\n  y = load.i64 notrap xb\n  a32 = iadd acc32, x\n  a64 = iadd acc64, y\n",
                ", a32, a64", "w = uext.i64 acc32\n  r = bxor w, acc64\n  return r",
            );
            let (om, pm, ch) = vec_opt(&ms, O3, true, false, false);
            assert!(ch);
            if ok { assert_piv(body(&pm, "kernel"), 2); } else { assert_no_piv(body(&pm, "kernel")); }
            for n in [0i64, 1, 8, 9, 17, 33] { check_buf_kernel(&om, &pm, "kernel", &[&ba, &bb], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::i64(n)]); }
        }
        let same_sh = counted_loop(
            "i64, i64", "i32", "", "pa: i64, n_raw: i64", "  mask = iconst.i64 255\n  n = band n_raw, mask\n  zacc = iconst.i32 0\n",
            ", zacc", ", acc: i32", "  two = iconst.i64 2\n  off = ishl i, two\n  p = iadd pa, off\n  x = load.i32 notrap p\n  y = load.i32 notrap p+4\n  z = bxor x, y\n  acc2 = iadd acc, z\n",
            ", acc2", "return acc",
        );
        assert_piv(body(&vec_opt(&same_sh, O3, true, false, false).1, "kernel"), 1);
        let diff_sh = counted_loop(
            "i64, i64", "i64", "", "pa: i64, n_raw: i64", "  mask = iconst.i64 255\n  n = band n_raw, mask\n  zacc = iconst.i64 0\n",
            ", zacc", ", acc: i64", "  two = iconst.i64 2\n  three = iconst.i64 3\n  o32 = ishl i, two\n  o64 = ishl i, three\n  p32 = iadd pa, o32\n  p64 = iadd pa, o64\n  x = load.i32 notrap p32\n  y = load.i64 notrap p64\n  w = uext.i64 x\n  z = bxor w, y\n  acc2 = iadd acc, z\n",
            ", acc2", "return acc",
        );
        assert_piv(body(&vec_opt(&diff_sh, O3, true, false, false).1, "kernel"), 2);

        // Group cap (4 promotes, 5 stays indexed) + negative shapes (extra IV/scale use, base_in_body, 2 inductions, wasm32).
        for (ng, ok) in [(4usize, true), (5, false)] {
            let sig = vec!["i64"; ng + 1].join(", ");
            let ps = (0..ng).map(|i| format!("b{i}: i64")).chain(["n_raw: i64".into()]).collect::<Vec<_>>().join(", ");
            let lds: String = (0..ng).map(|i| format!("  p{i} = iadd b{i}, off\n  x{i} = load.i32 notrap p{i}\n")).collect();
            let xors: String = (1..ng).map(|i| format!("  t{i} = bxor {}, x{i}\n", if i == 1 { "x0".into() } else { format!("t{}", i - 1) })).collect();
            let s = counted_loop(
                &sig, "i32", "", &ps, "  mask = iconst.i64 255\n  n = band n_raw, mask\n  zacc = iconst.i32 0\n",
                ", zacc", ", acc: i32", &format!("  two = iconst.i64 2\n  off = ishl i, two\n{lds}{xors}  acc2 = iadd acc, t{}\n", ng - 1),
                ", acc2", "return acc",
            );
            let (_, pm, ch) = vec_opt(&s, O3, true, false, false);
            assert!(ch);
            if ok { assert_piv(body(&pm, "kernel"), 4); } else { assert_no_piv(body(&pm, "kernel")); }
        }
        let b64_2 = two_stream("i64", 3, 0, "ult", Some(255));
        assert_no_piv(body(&vec_opt(&b64_2.replace("acc2 = iadd acc, z", "w = iadd z, i\n  acc2 = iadd acc, w"), O3, true, false, false).1, "kernel"));
        assert_no_piv(body(&vec_opt(&b64_2.replace("acc2 = iadd acc, z", "w = iadd z, off\n  acc2 = iadd acc, w"), O3, true, false, false).1, "kernel"));
        let base_in_body = counted_loop(
            "i64, i64, i64", "i64", "", "pa: i64, pb: i64, n_raw: i64",
            "  mask = iconst.i64 255\n  n = band n_raw, mask\n  zacc = iconst.i64 0\n", ", zacc", ", acc: i64",
            "  two = iconst.i64 2\n  three = iconst.i64 3\n  c1 = iconst.i64 1\n  off2 = ishl i, two\n  p1 = iadd pa, off2\n  base2 = iadd p1, c1\n  p2 = iadd base2, off2\n  off3 = ishl i, three\n  p3 = iadd pb, off3\n  y = load.i64 notrap p2\n  z = load.i64 notrap p3\n  w = bxor y, z\n  acc2 = iadd acc, w\n",
            ", acc2", "return acc",
        );
        let (obib, pbib, chbib) = vec_opt(&base_in_body, O3, true, false, false);
        assert!(chbib);
        assert_no_piv(body(&pbib, "kernel"));
        for n in [0i64, 1, 8, 9, 17] { check_buf_kernel(&obib, &pbib, "kernel", &[&ba, &bb], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::i64(n)]); }
        let two_ind = b64_2
            .replace("jump block1(st, zacc)", "jump block1(st, st, zacc)")
            .replace("block1(i: i64, acc: i64):", "block1(i: i64, j: i64, acc: i64):")
            .replace("other = iadd pb, off", "offj = ishl j, sh\n  other = iadd pb, offj")
            .replace("jump block1(next, acc2)", "j2 = iadd j, one\n  jump block1(next, j2, acc2)");
        assert_no_piv(body(&vec_opt(&two_ind, O3, true, false, false).1, "kernel"));
        let wasm_2 = format!("ptr32\nwasm_simd\n{}", two_stream("i32", 2, 0, "ult", Some(255)).replace("i64", "i32"));
        assert_no_piv(body(&vec_opt(&wasm_2, O3, false, false, false).1, "kernel"));
    }
}
