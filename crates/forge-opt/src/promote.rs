//! Loop scalar promotion: promotes a loop-invariant `(base, offset, type)`
//! memory location into a loop-carried block parameter.
//!
//! Full promotion (sinking stores to exits) requires:
//! * one preheader ending in `jump` to the header, no atomics/fences, and
//!   all unwind pads outside the loop;
//! * every potentially aliasing loop access is an exact plain load/store of
//!   the location, except rare/cold side calls which receive pre-call
//!   writebacks and (if writing) post-call reloads ([`AliasInfo`]);
//! * stores dominate all normal exits, or the location is an unseen local
//!   stack slot with no non-cold calls (exits write back the preheader value,
//!   exposing conditional-store branches to if-conversion);
//! * if the entry value may be read, loading it in the preheader cannot fault.
//!
//! Load-only promotion (`keep_stores`) leaves stores in place and removes
//! redundant loads when every clobber is followed by a store or cold reload
//! before any load, capped at [`MAX_KEPT`]; an unsafe preheader load may be
//! placed behind a copy of a pure header guard.

use forge_ir::analysis::{Cfg, DomTree, Loop, LoopInfo};
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, Loc, decompose, loc};
use crate::util::*;

/// Promotions per run (each recomputes the analyses).
const MAX_PROMOTIONS: usize = 32;
/// Memory instructions of a loop that are checked against a location.
const MAX_MEM: usize = 256;
/// Instructions of a header copied in front of its loop as a guard.
const MAX_GUARD: usize = 8;
/// Max locations kept in registers with stores left in place (past this they spill).
const MAX_KEPT: usize = 4;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    promote_loops(f, cx, None)
}

pub(crate) fn run_after_vectorize(f: &mut Function, cx: &PassCtx) -> bool {
    let mut headers = Vec::new();
    if !promote_loops(f, cx, Some(&mut headers)) {
        return false;
    }
    for h in headers {
        crate::vectorize::retry_promoted(f, cx, h);
    }
    true
}

fn promote_loops(f: &mut Function, cx: &PassCtx, mut retry: Option<&mut Vec<Block>>) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let mut changed = false;
    let mut guarded = false;
    let mut unstored: Vec<Block> = Vec::new();
    let mut remaining = MAX_PROMOTIONS;
    while remaining > 0 {
        match promote_one(f, cx, remaining, retry.as_deref_mut()) {
            Some((applied, g, u)) => {
                remaining = remaining.saturating_sub(applied);
                guarded |= g;
                unstored.extend(u);
            }
            None => break,
        }
        changed = true;
    }
    // A guarded loop's entry test is now decided, enabling rotation.
    if guarded {
        crate::run_pass("rotate", f, cx);
    }
    // Branches that only stored now compute values; let if-conversion fold them.
    if !unstored.is_empty() && !crate::options().disabled.iter().any(|d| d == "ifconv") {
        let mut blocks = BitSet::new(f.blocks.len());
        for b in unstored {
            blocks.insert(b.index());
        }
        crate::ifconv::run_in(f, &blocks);
    }
    changed
}

/// Promotion plan for one loop-invariant location.
struct Plan {
    base: Base,
    off: i32,
    ty: Type,
    /// Loads and stores replaced by the promoted value.
    accesses: SmallVec<[Inst; 8]>,
    /// Whether the pre-loop value may be read (requires a preheader load).
    load_init: bool,
    /// Whether the preheader load is known in-bounds (slot or deref arg).
    init_notrap: bool,
    load_flags: MemFlags,
    store_flags: MemFlags,
    /// Load-only mode: keep stores in place and emit no exit stores.
    keep_stores: bool,
    /// Copy the pure header test into the preheader to guard the init load ([`guard`]).
    guard: bool,
    /// Some exit had no dominating store (unseen stack slot); try if-conversion.
    unstored_exit: bool,
    /// Rare/cold loop calls needing a pre-call writeback (`!keep_stores`).
    writebacks: SmallVec<[Inst; 2]>,
    /// Rare/cold clobber calls needing a post-call reload.
    reloads: SmallVec<[Inst; 2]>,
}

struct LoopScan {
    ph: Block,
    in_loop: BitSet,
    latches: SmallVec<[Block; 2]>,
    mem: Vec<Inst>,
    unwinds: bool,
}

/// Promotes non-aliasing locations across one or more independent loops in a
/// single analysis pass, returning `(applied_count, guarded, unstored_blocks)`.
fn promote_one(
    f: &mut Function,
    cx: &PassCtx,
    max_apply: usize,
    mut retry: Option<&mut Vec<Block>>,
) -> Option<(usize, bool, Vec<Block>)> {
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    if li.loops.is_empty() {
        return None;
    }
    let mut alias: Option<AliasInfo> = None;
    let iblock = inst_blocks(f);
    // Cache per-loop scans across both `keep_stores` passes.
    let mut scans: Vec<Option<Option<LoopScan>>> = (0..li.loops.len()).map(|_| None).collect();
    let mut total_applied = 0usize;
    let mut unstored_all: Vec<Block> = Vec::new();
    let mut touched_loops = BitSet::new(li.loops.len());
    let mut touched_blocks = BitSet::new(f.blocks.len());
    let mut touched_headers: SmallVec<[Block; 8]> = SmallVec::new();
    // Innermost-first when sinking stores (outer loop can promote exit stores);
    // outermost-first for `keep_stores` so inner loops share the outer value.
    for keep_stores in [false, true] {
        // Refresh analyses before `keep_stores` if any store-sinking succeeded.
        if keep_stores && total_applied > 0 {
            break;
        }
        for k in 0..li.loops.len() {
            if total_applied >= max_apply {
                break;
            }
            let li_idx = if keep_stores { k } else { li.loops.len() - 1 - k };
            if touched_loops.contains(li_idx) {
                continue;
            }
            let l = &li.loops[li_idx];
            // Defer loops dominated by a promoted loop until analyses refresh.
            if touched_headers.iter().any(|&dh| dt.dominates(dh, l.header)) {
                continue;
            }
            let scan = scans[li_idx].get_or_insert_with(|| {
                let mut in_loop = BitSet::new(f.blocks.len());
                for &b in &l.blocks {
                    in_loop.insert(b.index());
                }
                let ph = preheader(f, cfg, l, &in_loop)?;
                let (mem, unwinds) = memory_insts(f, cx, l, &in_loop)?;
                let latches: SmallVec<[Block; 2]> = cfg
                    .preds(l.header)
                    .iter()
                    .copied()
                    .filter(|p| in_loop.contains(p.index()))
                    .collect();
                Some(LoopScan { ph, in_loop, latches, mem, unwinds })
            });
            let Some(scan) = scan.as_ref() else { continue };
            let ph = scan.ph;
            if touched_blocks.contains(ph.index()) || l.blocks.iter().any(|&b| touched_blocks.contains(b.index())) {
                continue;
            }
            let in_loop = &scan.in_loop;
            let latches = &scan.latches;
            let mem = &scan.mem;
            let unwinds = scan.unwinds;
            // Store-sinking requires every unwinding call to be a rare/cold
            // writeback site; `keep_stores` rejects non-cold hot calls (all
            // non-cold calls on x86-64) whose spill/reload cancels the win.
            let on_every_turn = |i: Inst| latches.iter().any(|&p| dt.dominates(iblock[i.index()], p));
            let is_cold_call = |i: Inst| is_rare_side_call(f, cx, cfg, l, in_loop, &iblock, i, on_every_turn(i), true);
            let has_non_rare_unwind = unwinds
                && mem.iter().any(|&i| {
                    let ib = iblock[i.index()];
                    let is_inv = invoke_normal_of(f, i, ib).is_some();
                    (is_inv || cx.call_may_unwind(f, i))
                        && (!is_cold_call(i)
                            || !matches!(f.inst(i), InstData::Call { .. })
                            || invoke_normal_of(f, i, ib).is_some_and(|nb| !in_loop.contains(nb.index())))
                });
            if (!keep_stores && has_non_rare_unwind)
                || (keep_stores
                    && mem.iter().any(|&i| {
                        matches!(f.inst(i), InstData::Call { .. } | InstData::CallIndirect { .. })
                            && !is_cold_call(i)
                            && (cx.decls.x86_64 || on_every_turn(i))
                    }))
            {
                continue;
            }
            let has_cold_call = keep_stores
                && mem.iter().any(|&i| {
                    let ib = iblock[i.index()];
                    ib != l.header && matches!(f.inst(i), InstData::Call { .. }) && is_cold_call(i)
                });
            // Candidates: invariant stored locations, plus hot slot loads
            // clobbered only by a cold call (in `keep_stores` mode).
            let mut cands: SmallVec<[(Base, i64, Type); 4]> = SmallVec::new();
            for &i in mem {
                let (flags, ty, addr, offset) = match *f.inst(i) {
                    InstData::Store { flags, value, addr, offset } => (flags, f.value_type(value), addr, offset),
                    InstData::Load { flags, ty, addr, offset } if has_cold_call && !f.blocks[iblock[i.index()].index()].cold => {
                        (flags, ty, addr, offset)
                    }
                    _ => continue,
                };
                if flags.contains(MemFlags::VOLATILE) || ty.is_vector() || !(ty.is_int() || ty.is_float()) {
                    continue;
                }
                let (base, off) = decompose(f, addr, i64::from(offset));
                let is_store = matches!(f.inst(i), InstData::Store { .. });
                let invariant = match base {
                    Base::Val(v) if is_store => defined_outside(f, &iblock, v, in_loop),
                    Base::Slot(_) => true,
                    Base::Sym(_) if is_store => true,
                    _ => false,
                };
                if invariant && i32::try_from(off).is_ok() && !cands.contains(&(base, off, ty)) {
                    cands.push((base, off, ty));
                }
            }
            if cands.is_empty() {
                continue;
            }
            let mut rpo_blocks: SmallVec<[Block; 16]> = l.blocks.iter().copied().filter(|b| dt.is_reachable(*b)).collect();
            rpo_blocks.sort_unstable_by_key(|b| dt.rpo_index[b.index()]);
            let mem_locs: SmallVec<[Option<(Loc, Type)>; 16]> = mem.iter().map(|&i| mem_loc(f, i)).collect();
            let a = alias.get_or_insert_with(|| AliasInfo::compute_with_lower_bounds_rpo(f, &dt.rpo, cx));
            let has_invoke_reload = |f: &Function, plan: &Plan| {
                plan.reloads.iter().any(|&c| invoke_normal_of(f, c, iblock[c.index()]).is_some())
            };
            let rem = max_apply - total_applied;
            let mut plans: SmallVec<[Plan; 4]> = SmallVec::new();
            let mut too_many = false;
            for (base, off, ty) in cands {
                let Some(plan) = check(f, cx, cfg, dt, li, l, in_loop, &rpo_blocks, latches, ph, mem, &mem_locs, &iblock, a, base, off, ty, keep_stores) else {
                    continue;
                };
                plans.push(plan);
                if keep_stores {
                    if plans.len() > MAX_KEPT {
                        too_many = true;
                        break;
                    }
                } else {
                    let last = plans.last().unwrap();
                    if plans.len() >= rem || last.guard || has_invoke_reload(f, last) {
                        break;
                    }
                }
            }
            if too_many || plans.is_empty() {
                continue;
            }
            let first = &plans[0];
            if first.guard || has_invoke_reload(f, first) {
                // Guarding or invoke-edge splitting mutates this loop's CFG;
                // defer if earlier loops were already modified this round.
                if total_applied > 0 {
                    continue;
                }
                let plan = plans.into_iter().next().unwrap();
                let ph = if plan.guard { guard(f, l, ph) } else { ph };
                let unstored = if plan.unstored_exit { l.blocks.clone() } else { Vec::new() };
                apply(f, cfg, &rpo_blocks, l, in_loop, ph, &plan);
                return Some((1, plan.guard, unstored));
            }
            let mut loop_applied = 0usize;
            let mut loop_unstored = false;
            for plan in plans {
                if total_applied + loop_applied >= max_apply || plan.guard || has_invoke_reload(f, &plan) {
                    break;
                }
                loop_unstored |= plan.unstored_exit;
                apply(f, cfg, &rpo_blocks, l, in_loop, ph, &plan);
                loop_applied += 1;
            }
            if loop_applied > 0 {
                // Only store-sinking on a single-block loop can expose a new
                // SIMD reduction; record at most one retry candidate per header.
                if !keep_stores
                    && !unwinds
                    && l.blocks.len() == 1
                    && let Some(headers) = retry.as_deref_mut()
                    && !headers.contains(&l.header)
                    && let InstData::Jump { dest } = *f.inst(f.terminator(ph).unwrap())
                    && !crate::rangever::is_vector_tail(f, cfg, dt, li, ph, f.list(dest.args))
                {
                    headers.push(l.header);
                }
                total_applied += loop_applied;
                if loop_unstored {
                    unstored_all.extend_from_slice(&l.blocks);
                }
                touched_headers.push(l.header);
                touched_blocks.insert(ph.index());
                for &b in &l.blocks {
                    touched_blocks.insert(b.index());
                    if !keep_stores {
                        for &s in cfg.succs(b) {
                            if !in_loop.contains(s.index()) {
                                touched_blocks.insert(s.index());
                            }
                        }
                    }
                }
                // Defer ancestor loops (and child loops under `keep_stores`) until refresh.
                touched_loops.insert(li_idx);
                let mut parent = l.parent;
                while let Some(pi) = parent {
                    touched_loops.insert(pi as usize);
                    parent = li.loops[pi as usize].parent;
                }
                if keep_stores {
                    for (ci, child) in li.loops.iter().enumerate() {
                        if in_loop.contains(child.header.index()) {
                            touched_loops.insert(ci);
                        }
                    }
                }
            }
        }
    }
    (total_applied > 0).then_some((total_applied, false, unstored_all))
}

/// Unique outside predecessor jumping to `l.header`, if no other block has outside entries.
fn preheader(f: &Function, cfg: &Cfg, l: &Loop, in_loop: &BitSet) -> Option<Block> {
    let mut outside = cfg.preds(l.header).iter().copied().filter(|p| !in_loop.contains(p.index()));
    let ph = outside.next()?;
    if outside.any(|p| p != ph) {
        return None;
    }
    let t = f.terminator(ph)?;
    if !matches!(*f.inst(t), InstData::Jump { dest } if dest.block == l.header) {
        return None;
    }
    let entered_elsewhere = l.blocks.iter().any(|&b| b != l.header && cfg.preds(b).iter().any(|p| !in_loop.contains(p.index())));
    (!entered_elsewhere).then_some(ph)
}

/// Collects memory/call instructions in `l` and whether any call may unwind.
/// Returns `None` on in-loop unwind pads, atomics, fences, other memory ops, or > `MAX_MEM`.
fn memory_insts(f: &Function, cx: &PassCtx, l: &Loop, in_loop: &BitSet) -> Option<(Vec<Inst>, bool)> {
    let mut mem = Vec::new();
    let mut unwinds = false;
    for &b in &l.blocks {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Load { .. } | InstData::Store { .. } | InstData::MemOp { .. } | InstData::Lifetime { .. } => mem.push(i),
                InstData::Call { .. } | InstData::CallIndirect { .. } => {
                    unwinds |= cx.call_may_unwind(f, i);
                    mem.push(i);
                }
                InstData::Invoke { unwind, .. } => {
                    if in_loop.contains(unwind.block.index()) {
                        return None;
                    }
                    unwinds = true;
                }
                ref d if d.reads_memory() || d.writes_memory() => return None,
                _ => {}
            }
        }
    }
    (mem.len() <= MAX_MEM).then_some((mem, unwinds))
}

fn invoke_normal_of(f: &Function, c: Inst, cb: Block) -> Option<Block> {
    let insts = f.block_insts(cb);
    if insts.len() >= 2
        && insts[insts.len() - 2] == c
        && let InstData::Invoke { normal, .. } = *f.inst(insts[insts.len() - 1])
    {
        return Some(normal.block);
    }
    None
}

/// True if `i` is a cold/noreturn non-dominating side call or a small
/// single-pred equality-guarded call triangle rejoining the bypass arm.
#[allow(clippy::too_many_arguments)]
fn is_rare_side_call(
    f: &Function,
    cx: &PassCtx,
    cfg: &Cfg,
    l: &Loop,
    in_loop: &BitSet,
    iblock: &[Block],
    i: Inst,
    on_every_turn: bool,
    allow_eq_triangle: bool,
) -> bool {
    let cb = iblock[i.index()];
    if cb == l.header || on_every_turn {
        return false;
    }
    if f.blocks[cb.index()].cold {
        return true;
    }
    let InstData::Call { callee, .. } = *f.inst(i) else {
        return false;
    };
    let d = cx.decls.func(callee);
    if d.cold || d.noreturn {
        return true;
    }
    if !allow_eq_triangle {
        return false;
    }
    let preds = cfg.preds(cb);
    if preds.len() != 1 {
        return false;
    }
    let p = preds[0];
    if !in_loop.contains(p.index()) {
        return false;
    }
    let Some(pt) = f.terminator(p) else { return false };
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(pt) else { return false };
    let (join, taken_on_true) = if then_dest.block == cb && else_dest.block != cb {
        (else_dest.block, true)
    } else if else_dest.block == cb && then_dest.block != cb {
        (then_dest.block, false)
    } else {
        return false;
    };
    if !in_loop.contains(join.index()) {
        return false;
    }
    let rare_cond = match f.value_inst_data(f.resolve(cond)) {
        Some(&InstData::Icmp { cc: IntCC::Eq, args: [a, b] }) => {
            taken_on_true && iconst_of(f, a).is_none() && iconst_of(f, b).is_none()
        }
        Some(&InstData::Icmp { cc: IntCC::Ne, args: [a, b] }) => {
            !taken_on_true && iconst_of(f, a).is_none() && iconst_of(f, b).is_none()
        }
        _ => false,
    };
    if !rare_cond {
        return false;
    }
    let Some(ct) = f.terminator(cb) else { return false };
    let rejoins = match *f.inst(ct) {
        InstData::Jump { dest } => dest.block == join,
        InstData::Invoke { normal, .. } => normal.block == join,
        _ => false,
    };
    if !rejoins {
        return false;
    }
    let non_const = f.block_insts(cb).iter().filter(|&&x| {
        !matches!(f.inst(x), InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Jump { .. } | InstData::Invoke { .. })
    }).count();
    non_const <= 8
}

fn defined_outside(f: &Function, iblock: &[Block], v: Value, in_loop: &BitSet) -> bool {
    match f.value_def(v) {
        ValueDef::Param(b, _) => !in_loop.contains(b.index()),
        ValueDef::Result(i, _) => iblock.get(i.index()).is_none_or(|b| !b.is_valid() || !in_loop.contains(b.index())),
        ValueDef::Alias(_) => false,
    }
}

fn mem_loc(f: &Function, i: Inst) -> Option<(Loc, Type)> {
    match *f.inst(i) {
        InstData::Load { ty, addr, offset, .. } => Some((loc(f, addr, i64::from(offset), u64::from(ty.bytes())), ty)),
        InstData::Store { value, addr, offset, .. } => {
            let ty = f.value_type(value);
            Some((loc(f, addr, i64::from(offset), u64::from(ty.bytes())), ty))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn check(
    f: &Function,
    cx: &PassCtx,
    cfg: &Cfg,
    dt: &DomTree,
    li: &LoopInfo,
    l: &Loop,
    in_loop: &BitSet,
    blocks: &[Block],
    latches: &[Block],
    ph: Block,
    mem: &[Inst],
    mem_locs: &[Option<(Loc, Type)>],
    iblock: &[Block],
    a: &AliasInfo,
    base: Base,
    off: i64,
    ty: Type,
    keep_stores: bool,
) -> Option<Plan> {
    let size = u64::from(ty.bytes());
    let target = Loc { base, off, size };
    let mut accesses: SmallVec<[Inst; 8]> = SmallVec::new();
    let mut load_flags = MemFlags(!0);
    let mut store_flags = MemFlags(!0);
    let mut any_load = false;
    let mut any_store = false;
    // What else may write the location, with the stores kept.
    let mut clobbers: SmallVec<[Inst; 4]> = SmallVec::new();
    for (&i, &ml) in mem.iter().zip(mem_locs) {
        if let Some((l2, t2)) = ml {
            if l2 == target && t2 == ty {
                let (InstData::Load { flags, .. } | InstData::Store { flags, .. }) = *f.inst(i) else { unreachable!() };
                // A `readonly` load promises nothing writes the location.
                if flags.contains(MemFlags::VOLATILE) || flags.contains(MemFlags::READONLY) {
                    return None;
                }
                if matches!(f.inst(i), InstData::Load { .. }) {
                    any_load = true;
                    load_flags = MemFlags(load_flags.0 & flags.0);
                } else {
                    any_store = true;
                    store_flags = MemFlags(store_flags.0 & flags.0);
                }
                accesses.push(i);
            } else if (!keep_stores || matches!(f.inst(i), InstData::Store { .. })) && a.may_alias_at(iblock[i.index()], i, &l2, &target) {
                // Under `keep_stores`, memory stays current for readers; track writers.
                if !keep_stores {
                    return None;
                }
                clobbers.push(i);
            }
            continue;
        }
        match *f.inst(i) {
            InstData::MemOp { kind, args: [d, s, n] } => {
                let len = iconst_of(f, n).map_or(u64::MAX, |(_, k)| k as u64);
                let ib = iblock[i.index()];
                let writes = a.may_alias_at(ib, i, &loc(f, d, 0, len), &target);
                if !keep_stores && (writes || (kind != MemOpKind::Set && a.may_alias_at(ib, i, &loc(f, s, 0, len), &target))) {
                    return None;
                }
                if writes {
                    clobbers.push(i);
                }
            }
            // Exit stores must not write a dead stack slot.
            InstData::Lifetime { slot, .. } => {
                let whole = Loc { base: Base::Slot(slot), off: 0, size: u64::from(f.slots[slot.index()].size) };
                if a.may_alias_at(iblock[i.index()], i, &whole, &target) {
                    return None;
                }
            }
            _ => {
                if !keep_stores {
                    let ib = iblock[i.index()];
                    let may_read = a.call_may_read(f, cx, i, &target);
                    let may_write = a.call_may_write(f, cx, i, &target);
                    let may_unwind = cx.call_may_unwind(f, i) || invoke_normal_of(f, i, ib).is_some();
                    if may_read || may_write || may_unwind {
                        clobbers.push(i);
                    }
                } else if a.call_may_write(f, cx, i, &target) {
                    clobbers.push(i);
                }
            }
        }
    }
    if keep_stores && !any_load {
        return None;
    }
    // Dataflow: blocks whose exit can be reached from header without a store.
    let is_access = |i: Inst| accesses.contains(&i);
    let mut out_init = BitSet::new(f.blocks.len());
    let mut load_init = false;
    loop {
        let mut grew = false;
        for &b in blocks {
            let mut init = b == l.header || cfg.preds(b).iter().any(|p| in_loop.contains(p.index()) && out_init.contains(p.index()));
            for &i in f.block_insts(b) {
                if !is_access(i) {
                    continue;
                }
                match f.inst(i) {
                    InstData::Load { .. } => load_init |= init,
                    _ => init = false,
                }
            }
            if init && out_init.insert(b.index()) {
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    let allow_eq_triangle = matches!(base, Base::Slot(_));
    if keep_stores
        && cx.decls.x86_64
        && !allow_eq_triangle
        && mem.iter().any(|&i| {
            let ib = iblock[i.index()];
            let on_every = latches.iter().any(|&lat| dt.dominates(ib, lat));
            matches!(f.inst(i), InstData::Call { .. } | InstData::CallIndirect { .. })
                && !is_rare_side_call(f, cx, cfg, l, in_loop, iblock, i, on_every, false)
        })
    {
        return None;
    }
    let mut writebacks: SmallVec<[Inst; 2]> = SmallVec::new();
    let mut reloads: SmallVec<[Inst; 2]> = SmallVec::new();
    let mut unreloadable: SmallVec<[Inst; 4]> = SmallVec::new();
    let can_reload_loc = match base {
        Base::Slot(s) => off >= 0 && off + size as i64 <= i64::from(f.slots[s.index()].size),
        Base::Val(v) => {
            let params = f.entry_block().map(|e| f.block_params(e)).unwrap_or(&[]);
            f.deref_args.iter().chain(&f.ro_args).any(|&(k, n)| params.get(k as usize) == Some(&v) && off >= 0 && off + size as i64 <= i64::from(n))
        }
        _ => false,
    };
    if !keep_stores {
        if !any_store {
            return None;
        }
        if !clobbers.is_empty() {
            let init_before = |target_inst: Inst| -> bool {
                let tb = iblock[target_inst.index()];
                let mut init = tb == l.header || cfg.preds(tb).iter().any(|p| in_loop.contains(p.index()) && out_init.contains(p.index()));
                for &i in f.block_insts(tb) {
                    if i == target_inst {
                        return init;
                    }
                    if is_access(i) && matches!(f.inst(i), InstData::Store { .. }) {
                        init = false;
                    }
                }
                init
            };
            for &c in &clobbers {
                let cb = iblock[c.index()];
                let on_every = latches.iter().any(|&lat| dt.dominates(cb, lat));
                if !matches!(f.inst(c), InstData::Call { .. })
                    || !is_rare_side_call(f, cx, cfg, l, in_loop, iblock, c, on_every, allow_eq_triangle)
                    || invoke_normal_of(f, c, cb).is_some_and(|nb| !in_loop.contains(nb.index()))
                {
                    return None;
                }
                let unstored_at_call = init_before(c);
                if unstored_at_call {
                    let Base::Slot(s) = base else { return None };
                    if !(off >= 0 && off + size as i64 <= i64::from(f.slots[s.index()].size) && a.slot_unseen_in(s, &l.blocks)) {
                        return None;
                    }
                    load_init = true;
                }
                writebacks.push(c);
                if a.call_may_write(f, cx, c, &target) {
                    if !can_reload_loc {
                        return None;
                    }
                    reloads.push(c);
                }
            }
            let has_hot_store = accesses.iter().any(|&i| {
                let ib = iblock[i.index()];
                matches!(f.inst(i), InstData::Store { .. })
                    && !f.blocks[ib.index()].cold
                    && !writebacks.iter().any(|&c| iblock[c.index()] == ib)
            });
            if !has_hot_store {
                return None;
            }
            if !any_load && (load_init || !reloads.is_empty()) {
                load_flags = MemFlags(store_flags.0 & (MemFlags::NOTRAP.0 | MemFlags::ALIGNED.0 | MemFlags::STACK.0));
            }
        }
    } else if !clobbers.is_empty() && !stored_before_read(f, cfg, in_loop, blocks, &accesses, &clobbers) {
        for &c in &clobbers {
            let cb = iblock[c.index()];
            let on_every = latches.iter().any(|&lat| dt.dominates(cb, lat));
            let is_cold_reloadable = can_reload_loc
                && matches!(f.inst(c), InstData::Call { .. })
                && is_rare_side_call(f, cx, cfg, l, in_loop, iblock, c, on_every, allow_eq_triangle)
                && match invoke_normal_of(f, c, cb) {
                    Some(nb) => in_loop.contains(nb.index()),
                    None => true,
                };
            if is_cold_reloadable {
                reloads.push(c);
            } else {
                unreloadable.push(c);
            }
        }
        if !stored_before_read_with_reloads(f, cfg, in_loop, blocks, &accesses, &reloads, &unreloadable) {
            return None;
        }
        if !reloads.is_empty() {
            let is_reload_block = |b: Block| {
                reloads.iter().any(|&c| {
                    let cb = iblock[c.index()];
                    cb == b || (invoke_normal_of(f, c, cb) == Some(b) && cfg.preds(b).len() == 1)
                })
            };
            let has_hot_load = accesses.iter().any(|&i| {
                matches!(f.inst(i), InstData::Load { .. })
                    && !is_reload_block(iblock[i.index()])
                    && !f.blocks[iblock[i.index()].index()].cold
            });
            if !has_hot_load {
                return None;
            }
        }
    } else if !any_store {
        return None;
    }
    let has_non_writeback_exit = |b: Block| -> bool {
        let Some(t) = f.terminator(b) else { return false };
        let skip_unwind = f.invoking_call(b).is_some_and(|c| writebacks.contains(&c));
        for e in 0..num_edges(f, t) {
            if skip_unwind && e == 1 {
                continue;
            }
            if !in_loop.contains(edge(f, t, e).block.index()) {
                return true;
            }
        }
        false
    };
    let exiting: SmallVec<[Block; 4]> = blocks.iter().copied().filter(|&b| has_non_writeback_exit(b)).collect();
    if exiting.is_empty() && writebacks.is_empty() {
        return None;
    }
    // Unstored exits write back the preheader value; sound only for a stack
    // slot unseen during the loop with no non-cold calls.
    let unstored_exit = !keep_stores && exiting.iter().any(|e| out_init.contains(e.index()));
    if unstored_exit {
        let Base::Slot(s) = base else { return None };
        let calls = mem.iter().any(|&i| {
            let ib = iblock[i.index()];
            let on_every = latches.iter().any(|&lat| dt.dominates(ib, lat));
            matches!(f.inst(i), InstData::Call { .. } | InstData::CallIndirect { .. })
                && !is_rare_side_call(f, cx, cfg, l, in_loop, iblock, i, on_every, allow_eq_triangle)
        });
        if calls || !a.slot_unseen_in(s, &l.blocks) {
            return None;
        }
        if !any_load {
            // The init load takes what the stores say of the location.
            load_flags = MemFlags(store_flags.0 & (MemFlags::NOTRAP.0 | MemFlags::ALIGNED.0 | MemFlags::STACK.0));
        }
        load_init = true;
    }
    let mut init_notrap = false;
    let mut guard = false;
    if load_init {
        debug_assert!(any_load || unstored_exit || !writebacks.is_empty());
        let in_bounds = |n: i64| off >= 0 && off + size as i64 <= n;
        init_notrap = match base {
            Base::Slot(s) => in_bounds(i64::from(f.slots[s.index()].size)),
            Base::Val(v) => {
                let params = f.entry_block().map(|e| f.block_params(e)).unwrap_or(&[]);
                f.deref_args.iter().chain(&f.ro_args).any(|&(k, n)| params.get(k as usize) == Some(&v) && in_bounds(i64::from(n)))
            }
            _ => false,
        };
        let safe = init_notrap
            || accesses.iter().any(|&i| matches!(f.inst(i), InstData::Load { .. }) && crate::ifconv::loaded_before_in(f, cfg, dt, i, ph))
            || accessed_every_turn(f, cfg, dt, li, l, in_loop, &exiting, &accesses);
        guard = !safe && keep_stores && guardable(f, l, in_loop, &accesses);
        if !safe && !guard {
            return None;
        }
    }
    Some(Plan { base, off: off as i32, ty, accesses, load_init, init_notrap, load_flags, store_flags, keep_stores, guard, unstored_exit, writebacks, reloads })
}

/// True if an innermost loop always reaches an access before any exit, call, or trap.
#[allow(clippy::too_many_arguments)]
fn accessed_every_turn(f: &Function, cfg: &Cfg, dt: &DomTree, li: &LoopInfo, l: &Loop, in_loop: &BitSet, exiting: &[Block], accesses: &[Inst]) -> bool {
    if li.loops.iter().any(|o| o.header != l.header && in_loop.contains(o.header.index())) {
        return false;
    }
    let latches: SmallVec<[Block; 2]> = cfg.preds(l.header).iter().copied().filter(|p| in_loop.contains(p.index())).collect();
    let stops = |i: Inst| stops(f, i);
    for &b in &l.blocks {
        let insts = f.block_insts(b);
        let Some(k) = insts.iter().position(|i| accesses.contains(i)) else { continue };
        if !exiting.iter().chain(&latches).all(|&e| dt.dominates(b, e)) {
            continue;
        }
        // Ensure nothing stops before `insts[k]` on the first iteration.
        let before = insts[..k].iter().any(|&i| stops(i))
            || l.blocks.iter().any(|&o| o != b && !dt.dominates(b, o) && f.block_insts(o).iter().any(|&i| stops(i)));
        if !before {
            return true;
        }
    }
    false
}

/// True if every load in `accesses` reachable from `clobbers` (including across
/// backedges) is preceded by a store or reload (`blocks` in RPO).
fn stored_before_read_with_reloads(
    f: &Function,
    cfg: &Cfg,
    in_loop: &BitSet,
    blocks: &[Block],
    accesses: &[Inst],
    reloads: &[Inst],
    clobbers: &[Inst],
) -> bool {
    if clobbers.is_empty() {
        return true;
    }
    let mut out = BitSet::new(f.blocks.len());
    loop {
        let mut grew = false;
        for &b in blocks {
            let mut dirty = cfg.preds(b).iter().any(|p| in_loop.contains(p.index()) && out.contains(p.index()));
            for &i in f.block_insts(b) {
                if clobbers.contains(&i) {
                    dirty = true;
                } else if reloads.contains(&i) {
                    dirty = false;
                } else if accesses.contains(&i) {
                    match f.inst(i) {
                        InstData::Load { .. } if dirty => return false,
                        InstData::Store { .. } => dirty = false,
                        _ => {}
                    }
                }
            }
            if dirty && out.insert(b.index()) {
                grew = true;
            }
        }
        if !grew {
            return true;
        }
    }
}

fn stored_before_read(f: &Function, cfg: &Cfg, in_loop: &BitSet, blocks: &[Block], accesses: &[Inst], clobbers: &[Inst]) -> bool {
    if clobbers.is_empty() {
        return true;
    }
    let mut out = BitSet::new(f.blocks.len());
    loop {
        let mut grew = false;
        for &b in blocks {
            let mut dirty = cfg.preds(b).iter().any(|p| in_loop.contains(p.index()) && out.contains(p.index()));
            for &i in f.block_insts(b) {
                if clobbers.contains(&i) {
                    dirty = true;
                } else if accesses.contains(&i) {
                    match f.inst(i) {
                        InstData::Load { .. } if dirty => return false,
                        InstData::Store { .. } => dirty = false,
                        _ => {}
                    }
                }
            }
            if dirty && out.insert(b.index()) {
                grew = true;
            }
        }
        if !grew {
            return true;
        }
    }
}

/// Instruction that may trap or not return.
fn stops(f: &Function, i: Inst) -> bool {
    match *f.inst(i) {
        InstData::Call { .. } | InstData::CallIndirect { .. } | InstData::Trap { .. } => true,
        InstData::Binary { op, .. } => op.can_trap(),
        _ => false,
    }
}

/// True if the header is a pure guard (`<= MAX_GUARD` insts + exiting `brif`,
/// no header values used outside) and every body path hits an access before
/// exiting, stopping, or returning to the header.
fn guardable(f: &Function, l: &Loop, in_loop: &BitSet, accesses: &[Inst]) -> bool {
    let h = l.header;
    let Some((&t, test)) = f.block_insts(h).split_last() else { return false };
    if test.len() > MAX_GUARD || !test.iter().all(|&i| f.inst(i).is_pure()) {
        return false;
    }
    let InstData::Brif { then_dest, else_dest, .. } = *f.inst(t) else { return false };
    let body = match (in_loop.contains(then_dest.block.index()), in_loop.contains(else_dest.block.index())) {
        (true, false) => then_dest.block,
        (false, true) => else_dest.block,
        _ => return false,
    };
    if body == h {
        return false;
    }
    // Exit gains preheader as predecessor; no outside use of header defs.
    let of_header = |v: Value| match f.value_def(f.resolve(v)) {
        ValueDef::Param(b, _) => b == h,
        ValueDef::Result(i, _) => test.contains(&i),
        ValueDef::Alias(_) => false,
    };
    for &b in f.layout.iter().filter(|b| !in_loop.contains(b.index())) {
        for &i in f.block_insts(b) {
            let mut uses = false;
            f.for_each_arg(i, |v| uses |= of_header(v));
            if uses {
                return false;
            }
        }
    }
    // Least fixpoint: blocks where every path reaches an access first.
    let mut first = BitSet::new(f.blocks.len());
    loop {
        let mut grew = false;
        for &b in &l.blocks {
            if b == h || first.contains(b.index()) {
                continue;
            }
            let ok = f.block_insts(b).iter().find_map(|&i| {
                if accesses.contains(&i) {
                    Some(true)
                } else if stops(f, i) {
                    Some(false)
                } else {
                    None
                }
            });
            let ok = ok.unwrap_or_else(|| {
                let succs = f.successors(b);
                !succs.is_empty() && succs.iter().all(|&s| s != h && in_loop.contains(s.index()) && first.contains(s.index()))
            });
            if ok {
                first.insert(b.index());
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    first.contains(body.index())
}

/// Clones the header's pure test into `ph` and returns a new preheader block
/// executed only when the first iteration enters the loop body.
fn guard(f: &mut Function, l: &Loop, ph: Block) -> Block {
    let h = l.header;
    let t = f.terminator(ph).unwrap();
    let InstData::Jump { dest } = *f.inst(t) else { unreachable!() };
    let entry: SmallVec<[Value; 8]> = f.list(dest.args).iter().copied().collect();
    let mut map: FxHashMap<Value, Value> = f.block_params(h).iter().copied().zip(entry.iter().copied()).collect();
    let insts: SmallVec<[Inst; 9]> = f.block_insts(h).iter().copied().collect();
    let (&ht, test) = insts.split_last().unwrap();
    let mut copies: SmallVec<[Inst; 9]> = SmallVec::new();
    for &i in test {
        let tys: SmallVec<[Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
        let n = f.make_inst(*f.inst(i), &tys);
        let args = f.inst_args(n);
        let sub: SmallVec<[(Value, Value); 4]> = args.iter().filter_map(|&a| map.get(&f.resolve(a)).map(|&m| (a, m))).collect();
        f.map_args(n, |v| sub.iter().find(|&&(a, _)| a == v).map_or(v, |&(_, m)| m));
        let pairs: SmallVec<[(Value, Value); 2]> = f.inst_results(i).zip(f.inst_results(n)).collect();
        map.extend(pairs);
        copies.push(n);
    }
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { unreachable!() };
    let q = f.create_block();
    let jump_dest = f.block_call(h, &entry);
    let j = f.make_inst(InstData::Jump { dest: jump_dest }, &[]);
    f.append_inst(q, j);
    let redirect = |f: &mut Function, bc: BlockCall| {
        if bc.block == h || l.blocks.contains(&bc.block) {
            return f.block_call(q, &[]);
        }
        let args: SmallVec<[Value; 4]> = f.list(bc.args).iter().map(|&a| map.get(&f.resolve(a)).copied().unwrap_or(a)).collect();
        f.block_call(bc.block, &args)
    };
    let then_dest = redirect(f, then_dest);
    let else_dest = redirect(f, else_dest);
    let cond = map.get(&f.resolve(cond)).copied().unwrap_or(cond);
    let br = f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]);
    let insts = &mut f.blocks[ph.index()].insts;
    insts.pop();
    insts.extend(copies);
    insts.push(br);
    let at = f.layout.iter().position(|&o| o == ph).map_or(f.layout.len(), |p| p + 1);
    f.layout.insert(at, q);
    pipe_fast_mark_cfg_dirty();
    q
}

fn apply(f: &mut Function, cfg: &Cfg, blocks: &[Block], l: &Loop, in_loop: &BitSet, ph: Block, plan: &Plan) {
    let ty = plan.ty;
    let ptr = f.ptr_ty();
    let mut pre: SmallVec<[Inst; 3]> = SmallVec::new();
    let addr = match plan.base {
        Base::Val(v) => v,
        Base::Slot(slot) => {
            let (i, v) = make1(f, InstData::StackAddr { slot, offset: 0 }, ptr);
            pre.push(i);
            v
        }
        Base::Sym(sym) => {
            let (i, v) = make1(f, InstData::SymbolAddr { sym, offset: 0 }, ptr);
            pre.push(i);
            v
        }
        Base::Tls(_) | Base::Unknown => unreachable!(),
    };
    let init = if plan.load_init
        && let Some(v) = known_at_end(f, ph, plan.base, i64::from(plan.off), ty)
    {
        v
    } else if plan.load_init {
        let mut flags = plan.load_flags.without(MemFlags::BOOL);
        if plan.init_notrap {
            flags = MemFlags(flags.0 | MemFlags::NOTRAP.0);
        }
        let (i, v) = make1(f, InstData::Load { ty, flags, addr, offset: plan.off }, ty);
        pre.push(i);
        v
    } else {
        // Never read: the loop stores before every load and exit.
        let d = if ty.is_float() { InstData::Fconst { ty, bits: 0 } } else { InstData::Iconst { ty, imm: 0 } };
        let (i, v) = make1(f, d, ty);
        pre.push(i);
        v
    };
    {
        let insts = &mut f.blocks[ph.index()].insts;
        let term = insts.pop().unwrap();
        insts.extend(pre);
        insts.push(term);
    }
    let h = l.header;
    let hp = f.append_block_param(h, ty);
    let t = f.terminator(ph).unwrap();
    append_edge_arg(f, t, 0, init);
    let mut out: FxHashMap<Block, Value> = FxHashMap::default();
    let mut joins: Vec<Block> = vec![h];
    let mut dead: Vec<Inst> = Vec::new();
    let reload_flags = {
        let mut fl = plan.load_flags.without(MemFlags::BOOL);
        if plan.init_notrap {
            fl = MemFlags(fl.0 | MemFlags::NOTRAP.0);
        }
        fl
    };
    // Snapshot exits before splitting invoke normal edges (new in-loop blocks
    // are absent from `in_loop` and must not receive exit stores).
    let mut incoming: FxHashMap<Block, usize> = FxHashMap::default();
    let mut exits: Vec<(Block, Inst, usize, Block)> = Vec::new();
    for &b in f.layout.iter().filter(|_| !plan.keep_stores) {
        let Some(t) = f.terminator(b) else { continue };
        let skip_unwind = f.invoking_call(b).is_some_and(|c| plan.writebacks.contains(&c));
        for e in 0..num_edges(f, t) {
            let x = edge(f, t, e).block;
            *incoming.entry(x).or_default() += 1;
            if skip_unwind && e == 1 {
                continue;
            }
            if in_loop.contains(b.index()) && !in_loop.contains(x.index()) {
                exits.push((b, t, e, x));
            }
        }
    }
    let invoke_reload_calls: SmallVec<[Inst; 2]> = plan
        .reloads
        .iter()
        .copied()
        .filter(|&c| {
            blocks.iter().any(|&blk| {
                let insts = f.block_insts(blk);
                insts.len() >= 2 && insts[insts.len() - 2] == c && matches!(f.inst(insts[insts.len() - 1]), InstData::Invoke { .. })
            })
        })
        .collect();
    let mut invoke_reload_targets: SmallVec<[Block; 2]> = SmallVec::new();
    let mut split_invoke_reloads: SmallVec<[(Block, Block, Block, Value); 2]> = SmallVec::new();
    for &b in blocks {
        let insts = f.block_insts(b);
        if insts.len() >= 2 && invoke_reload_calls.contains(&insts[insts.len() - 2]) {
            let term = insts[insts.len() - 1];
            if let InstData::Invoke { normal, unwind, catch } = *f.inst(term) {
                let nb = normal.block;
                if nb != h && cfg.preds(nb) == [b] {
                    invoke_reload_targets.push(nb);
                } else {
                    let n_blk = f.create_block();
                    f.blocks[n_blk.index()].cold = true;
                    let (ri, rv) = make1(f, InstData::Load { ty, flags: reload_flags, addr, offset: plan.off }, ty);
                    let j = f.make_inst(InstData::Jump { dest: normal }, &[]);
                    f.append_inst(n_blk, ri);
                    f.append_inst(n_blk, j);
                    let new_normal = f.block_call(n_blk, &[]);
                    *f.inst_mut(term) = InstData::Invoke { normal: new_normal, unwind, catch };
                    let at = f.layout.iter().position(|&o| o == b).map_or(f.layout.len(), |p| p + 1);
                    f.layout.insert(at, n_blk);
                    split_invoke_reloads.push((b, nb, n_blk, rv));
                }
            }
        }
    }
    for &b in blocks {
        let mut cur = if b == h {
            hp
        } else {
            let mut preds: SmallVec<[Block; 4]> = cfg.preds(b).iter().copied().collect();
            preds.sort_unstable();
            preds.dedup();
            match (preds.len(), preds.first().and_then(|p| out.get(p))) {
                (1, Some(&v)) => v,
                _ => {
                    joins.push(b);
                    f.append_block_param(b, ty)
                }
            }
        };
        if invoke_reload_targets.contains(&b) {
            let (ri, rv) = make1(f, InstData::Load { ty, flags: reload_flags, addr, offset: plan.off }, ty);
            let at = usize::from(f.blocks[b.index()].insts.first().is_some_and(|&x| matches!(f.inst(x), InstData::LandingPad)));
            f.blocks[b.index()].insts.insert(at, ri);
            cur = rv;
        }
        let mut k = 0;
        while k < f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            if plan.writebacks.contains(&i) {
                let si = f.make_inst(InstData::Store { flags: plan.store_flags, value: cur, addr, offset: plan.off }, &[]);
                f.blocks[b.index()].insts.insert(k, si);
                k += 1;
            }
            if plan.reloads.contains(&i) && !invoke_reload_calls.contains(&i) && matches!(f.inst(i), InstData::Call { .. }) {
                let (ri, rv) = make1(f, InstData::Load { ty, flags: reload_flags, addr, offset: plan.off }, ty);
                f.blocks[b.index()].insts.insert(k + 1, ri);
                cur = rv;
                k += 2;
                continue;
            }
            if !plan.accesses.contains(&i) {
                k += 1;
                continue;
            }
            match *f.inst(i) {
                InstData::Load { .. } => {
                    let r = f.first_result(i);
                    f.replace_uses(r, cur);
                }
                InstData::Store { value, .. } => {
                    cur = f.resolve(value);
                    if plan.keep_stores {
                        k += 1;
                        continue;
                    }
                }
                _ => unreachable!(),
            }
            dead.push(i);
            k += 1;
        }
        out.insert(b, cur);
    }
    for &b in &joins {
        let mut preds: SmallVec<[Block; 4]> = cfg.preds(b).iter().copied().filter(|p| in_loop.contains(p.index())).collect();
        preds.sort_unstable();
        preds.dedup();
        for p in preds {
            if let Some(&(_, _, n_blk, rv)) = split_invoke_reloads.iter().find(|&&(cb, nb, _, _)| cb == p && nb == b) {
                let nt = f.terminator(n_blk).unwrap();
                append_edge_arg(f, nt, 0, rv);
                continue;
            }
            let t = f.terminator(p).unwrap();
            let v = out[&p];
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == b {
                    append_edge_arg(f, t, e, v);
                }
            }
        }
    }
    for &c in plan.writebacks.iter().chain(&plan.reloads) {
        if let Some(b) = f.layout.iter().copied().find(|&b| f.block_insts(b).contains(&c)) {
            f.blocks[b.index()].cold = true;
        }
    }
    // Emit exit stores (splitting shared exits); unwinding calls already wrote back.
    let mut new_blocks = !split_invoke_reloads.is_empty();
    for (b, t, e, x) in exits {
        let si = f.make_inst(InstData::Store { flags: plan.store_flags, value: out[&b], addr, offset: plan.off }, &[]);
        if incoming[&x] == 1 {
            f.blocks[x.index()].insts.insert(0, si);
            continue;
        }
        let n = f.create_block();
        let tys: SmallVec<[Type; 4]> = f.block_params(x).iter().map(|&p| f.value_type(p)).collect();
        let params: SmallVec<[Value; 4]> = tys.iter().map(|&t| f.append_block_param(n, t)).collect();
        let old = edge(f, t, e);
        let args: SmallVec<[Value; 4]> = f.list(old.args).iter().copied().collect();
        let dest = f.block_call(x, &params);
        let j = f.make_inst(InstData::Jump { dest }, &[]);
        f.append_inst(n, si);
        f.append_inst(n, j);
        *edge_mut(f, t, e) = f.block_call(n, &args);
        let at = f.layout.iter().position(|&o| o == b).map_or(f.layout.len(), |p| p + 1);
        f.layout.insert(at, n);
        new_blocks = true;
    }
    for &b in blocks {
        f.blocks[b.index()].insts.retain(|i| !dead.contains(i));
    }
    // Resolve load-result aliases before returning (`compact` requires no aliases).
    resolve_aliases(f);
    if new_blocks {
        pipe_fast_mark_cfg_dirty();
    }
}

/// Returns the value held by `(base, off, ty)` at the end of `b` if last
/// loaded/stored there with no intervening memory write (avoids twin loads).
fn known_at_end(f: &Function, b: Block, base: Base, off: i64, ty: Type) -> Option<Value> {
    let at = |a: Value, offset: i32| decompose(f, a, i64::from(offset)) == (base, off);
    for &i in f.block_insts(b).iter().rev() {
        match *f.inst(i) {
            InstData::Load { ty: t, flags, addr: a, offset } if !flags.contains(MemFlags::VOLATILE) && at(a, offset) && t == ty => {
                return Some(f.first_result(i));
            }
            InstData::Store { flags, value, addr: a, offset } => {
                let same = !flags.contains(MemFlags::VOLATILE) && at(a, offset) && f.value_type(value) == ty;
                return same.then(|| f.resolve(value));
            }
            // What a marker leaves is undefined: the known value refines it.
            InstData::Lifetime { .. } => {}
            ref d if d.writes_memory() => return None,
            _ => {}
        }
    }
    None
}

fn append_edge_arg(f: &mut Function, term: Inst, e: usize, v: Value) {
    let bc = edge(f, term, e);
    let mut args: SmallVec<[Value; 8]> = f.list(bc.args).iter().copied().collect();
    args.push(v);
    *edge_mut(f, term, e) = f.block_call(bc.block, &args);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{body, check_buf_kernel, count_ops, interp_check_i64, opt_funcs, parse, run_passes_fn, text};
    use forge_interp::{Val, check_refines, run_outcome};

    fn promote_mod(src: &str, x86_64: bool) -> (Module, Module, String, bool) {
        let orig = parse(src);
        let mut m = orig.clone();
        m.decls.x86_64 = x86_64;
        let id = m.decls.func_by_name("f").unwrap();
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O3, attrs: None };
        let changed = run(m.bodies[id.index()].as_mut().unwrap(), &cx);
        let out = text(&m, "f");
        assert_eq!(find_aliased_operand(body(&m, "f")), None, "promote left an aliased operand\n{out}");
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{out}"));
        (orig, m, out, changed)
    }

    fn promote_buf(src: &str, ns: &[i64]) -> (String, bool) {
        let (orig, m, out, changed) = promote_mod(src, false);
        let buf: Vec<u8> = [5u64; 8].iter().flat_map(|x| x.to_le_bytes()).collect();
        for &n in ns {
            check_buf_kernel(&orig, &m, "f", &[&buf], |p| vec![Val::u64(p[0]), Val::i64(n)]);
        }
        (out, changed)
    }

    fn run_sum(src: &str, passes: &[&str]) -> String {
        let mut m = parse(src);
        m.decls.aarch64 = true;
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_passes(passes, m.bodies[0].as_mut().unwrap(), &cx);
        let out = text(&m, "f");
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{out}"));
        out
    }

    fn stores_kept(t: &str) -> (usize, usize) {
        (count_ops(t, " = load"), count_ops(t, "  store"))
    }

    fn loop_text(t: &str) -> &str {
        let t = &t[t.find("  jump block").unwrap()..];
        &t[..t.find("call @look(").unwrap()]
    }

    const BYTE_SUM: &str = "\
func @f(i64, i64, i64) export {\n  noalias_args 0 2\n\
block0(src: i64, n: i64, dst: i64):\n  zero = iconst.i64 0\n  empty = icmp eq n, zero\n  brif empty, block3, block1\n\
block1:\n  jump block2(zero)\n\
block2(i: i64):\n  old = load.i32 dst\n  p = iadd src, i\n  x = load.i8 p\n  w = uext.i32 x\n  sum = iadd old, w\n  store sum, dst\n  one = iconst.i64 1\n  next = iadd i, one\n  done = icmp eq next, n\n  brif done, block3, block2(next)\n\
block3:\n  return\n}\n";

    const ROTATED: &str = "\
decl @sink(i64) import nounwind\n\
func @f(i64, i64) local {\n  deref_args 0 16\n  noalias_args 0\n\
block0(v0: i64, v1: i64):\n  v2 = iconst.i64 0\n  v20 = icmp ult v2, v1\n  brif v20, block4, block3\n\
block4:\n  jump block1(v2)\n\
block1(v3: i64):\n  v4 = load.i64 v0\n  v5 = iconst.i64 3\n  v6 = imul v4, v5\n  v7 = iadd v6, v3\n  store v7, v0\n  v8 = iconst.i64 1\n  v9 = iadd v3, v8\n  v10 = icmp ult v9, v1\n  brif v10, block1(v9), block3\n\
block3:\n  return\n}\n";

    const SYN_ADVANCE_BACK_BY: &str = "\
func @advance_back_by(i64, i64) -> i64 export {\n  deref_args 0 24\n  noalias_args 0\n\
block0(v0: i64, v1: i64):\n  v2 = iconst.i64 0\n  brif v1, block1, block7\n\
block1:\n  v3 = nonnull.i64 v1\n  jump block2(v3)\n\
block2(v4: i64):\n  v5 = load.i64 notrap v0+16\n  store notrap v2, v0+16\n  brif v5, block5, block3\n\
block3:\n  v6 = load.i64 notrap v0+8\n  v7 = load.i64 notrap v0\n  v8 = nonnull.i64 v7\n  v9 = icmp eq v6, v8\n  brif v9, block6, block4\n\
block4:\n  v10 = nonnull.i64 v6\n  v11 = iconst.i64 -320\n  v12 = iadd v10, v11\n  store notrap v12, v0+8\n  jump block5\n\
block5:\n  v13 = nonnull.i64 v4\n  v14 = iconst.i64 -1\n  v15 = iadd v13, v14\n  brif v15, block2(v15), block7\n\
block6:\n  v16 = nonnull.i64 v4\n  return v16\n\
block7:\n  return v2\n}\n";

    const PUSH: &str = "\
func @grow(i64) local {\n\
block0(v0: i64):\n  v1 = load.i64 v0\n  v2 = iadd v1, v1\n  store v2, v0\n  v3 = iconst.i64 77\n  store v3, v0+16\n  return\n}\n\
func @f(i64, i64) -> i64 local {\n\
block0(v0: i64, v1: i64):\n  v2 = iconst.i64 0\n  jump block1(v2)\n\
block1(v3: i64):\n  v4 = icmp eq v3, v1\n  brif v4, block2(v3), block3\n\
block2(v20: i64):\n  return v20\n\
block3:\n  v5 = load.i64 v0+16\n  v6 = load.i64 v0\n  v7 = icmp eq v5, v6\n  brif v7, block4, block5\n\
block4:\n  call @grow(v0)\n  jump block5\n\
block5:\n  v8 = load.i64 v0+8\n  v9 = iadd v8, v5\n  v10 = trunc.i8 v3\n  store v10, v9\n  v11 = iconst.i64 1\n  v12 = iadd v5, v11\n  store v12, v0+16\n  v13 = iadd v3, v11\n  jump block1(v13)\n}\n\
func @main(i64) -> i64 export {\n  ss0 = slot 24 align 8\n  ss1 = slot 64 align 8\n\
block0(v0: i64):\n  v1 = stack_addr ss0\n  v2 = stack_addr ss1\n  v3 = iconst.i64 2\n  store v3, v1\n  store v2, v1+8\n  v4 = iconst.i64 0\n  store v4, v1+16\n  v5 = icmp eq v0, v4\n  v6 = select v5, v4, v1\n  v7 = call @f(v6, v0)\n  v8 = load.i64 v1+16\n  v9 = load.i64 v1\n  v10 = load.i64 v2\n  v11 = load.i64 v2+8\n  v12 = bxor v8, v9\n  v13 = bxor v12, v10\n  v14 = bxor v13, v11\n  v15 = bxor v14, v7\n  return v15\n}\n";

    const LOCAL_SUM: &str = "\
func @look(i64) -> i64 local {\n\
block0(v0: i64):\n  v1 = load.i64 v0\n  return v1\n}\n\
func @f(i64) -> i64 local {\n  ss0 = slot 8 align 8\n\
block0(v0: i64):\n  v1 = stack_addr ss0\n  v2 = iconst.i64 0\n  store notrap aligned stack v2, v1\n  jump block1(v2)\n\
block1(v3: i64):\n  v4 = icmp ult v3, v0\n  brif v4, block2, block4\n\
block2:\n  v5 = iconst.i64 3\n  v6 = band v3, v5\n  v7 = iconst.i64 1\n  v8 = iadd v3, v7\n  brif v6, block1(v8), block3\n\
block3:\n  v9 = load.i64 notrap aligned stack v1\n  v10 = iadd v9, v3\n  store notrap aligned stack v10, v1\n  jump block1(v8)\n\
block4:\n  v11 = call @look(v1)\n  return v11\n}\n";

    const COLLECT: &str = "\
unwind\n\
func @slow(i64) local cold {\n\
block0(p: i64):\n  old = load.i64 p\n  one = iconst.i64 1\n  new = iadd old, one\n  store new, p\n  return\n}\n\
func @f(i64) -> i64 local {\n  ss0 = slot 8 align 8\n\
block0(n: i64):\n  p = stack_addr ss0\n  z = iconst.i64 0\n  one = iconst.i64 1\n  two = iconst.i64 2\n  store z, p\n  jump block1(z)\n\
block1(i: i64):\n  more = icmp ult i, n\n  brif more, block2, block6\n\
block2:\n  len = load.i64 p\n  fast = icmp ult len, two\n  brif fast, block3, block4\n\
block3:\n  inc = iadd len, one\n  store inc, p\n  jump block5(i)\n\
block4: cold\n  call @slow(p)\n  invoke block5(i), unwind block7\n\
block5(j: i64):\n  next = iadd j, one\n  jump block1(next)\n\
block6:\n  result = load.i64 p\n  return result\n\
block7: cold\n  ex = landingpad\n  dropped = load.i64 p\n  return dropped\n}\n";

    fn promote_collect(src: &str, cases: &[(i64, i64)]) -> String {
        let orig = parse(src);
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let table = crate::fnattr::solve_module(&m.bodies, &m.decls).unwrap();
        let attrs = Some(crate::fnattr::AttrView { table: &table, hidden: None });
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs };
        assert!(run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        let out = text(&m, "f");
        assert_eq!(find_aliased_operand(body(&m, "f")), None, "{out}");
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{out}"));
        for &(n, expected) in cases {
            let args = [Val::i64(n)];
            let a = run_outcome(&orig, id, &args, 100_000);
            assert_eq!(a.result, Ok(vec![Val::i64(expected)]));
            check_refines(&a, &run_outcome(&m, id, &args, 100_000)).unwrap_or_else(|e| panic!("f({n}): {e}\n{out}"));
        }
        out
    }

    #[test]
    fn vectorize_retry_only_on_promoted_reduction() {
        for src in [BYTE_SUM.to_string(), BYTE_SUM.replace("uext", "sext")] {
            for passes in [&["loop_vectorize"][..], &["promote"]] {
                assert!(!run_sum(&src, passes).contains("load.v128"));
            }
            let t = run_sum(&src, &["loop_vectorize", "promote"]);
            assert!(t.contains("load.v128") && count_ops(&t, "store ") == 1 && count_ops(&t, "load.i8 ") == 1, "{t}");
        }
        let prev = crate::VECTORIZE_OVERRIDE.with(|o| o.replace(Some(false)));
        let t = run_sum(BYTE_SUM, &["loop_vectorize", "promote"]);
        crate::VECTORIZE_OVERRIDE.with(|o| o.set(prev));
        assert!(!t.contains("load.v128"), "{t}");

        // Live-out of final `sum` vectorizes; `old`/`w` reject retry and keep scalar exit.
        let live = BYTE_SUM
            .replace("brif done, block3,", "brif done, block4,")
            .replace("block3:", "block4:\n  store sum, dst+4\n  jump block3\nblock3:");
        assert!(run_sum(&live, &["loop_vectorize", "promote"]).contains("load.v128"));
        for v in ["old", "w"] {
            let src = live.replace("store sum, dst+4", &format!("store {v}, dst+4"));
            assert_eq!(run_sum(&src, &["loop_vectorize", "promote"]), run_sum(&src, &["promote"]));
        }
    }

    #[test]
    fn promotion_leaves_unrelated_vectorizable_loop_alone_and_blocks_unsafe_retries() {
        let two_loops = BYTE_SUM.replace("block3:\n  return", "block3:\n  init = iconst.i32 0\n  brif empty, block5(init), block4(zero, init)\nblock4(j: i64, acc: i32):\n  q = iadd src, j\n  y = load.i8 q\n  z = uext.i32 y\n  add = iadd acc, z\n  step = iconst.i64 1\n  j2 = iadd j, step\n  stop = icmp eq j2, n\n  brif stop, block5(add), block4(j2, add)\nblock5(result: i32):\n  store result, dst+4\n  return");
        let mut m = parse(&two_loops);
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O3, attrs: None };
        let f = m.bodies[0].as_mut().unwrap();
        let other = f.layout[4];
        assert!(crate::vectorize::takes(f, &cx, other));
        let before = Cfg::compute(f);
        assert!(run_after_vectorize(f, &cx));
        forge_ir::verify::verify_function(f, Some(&decls)).unwrap();
        assert_eq!(Cfg::compute(f).preds(other), before.preds(other));
        assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::V128, .. })));

        let alias = BYTE_SUM.replace("noalias_args 0 2", "");
        let t = run_sum(&alias, &["loop_vectorize", "promote"]);
        let b = &t[t.find("load.i8").unwrap()..];
        assert!(b[..b.find("brif").unwrap()].contains("store "), "{t}");
        let early = BYTE_SUM
            .replace("  one =", "  brif x, block4, block5\nblock5:\n  one =")
            .replace("block3:", "block4:\n  return\nblock3:");
        for src in [
            alias,
            BYTE_SUM.replace("load.i32 dst", "load.i32 volatile dst"),
            BYTE_SUM.replace("store sum", "store volatile sum"),
            BYTE_SUM.replace("load.i32 dst", "atomic_load.i32 relaxed dst"),
            BYTE_SUM.replace("store sum", "atomic_store relaxed sum"),
            BYTE_SUM.replace("load.i8 p", "load.i8 volatile p"),
            early,
            BYTE_SUM.replace("load.i32 dst", "load.f32 dst").replace("uext.i32 x", "utof.f32 x").replace("iadd old", "fadd old"),
        ] {
            let t = run_sum(&src, &["loop_vectorize", "promote"]);
            assert!(!t.contains("load.v128") && t == run_sum(&src, &["promote"]), "{src}\n{t}");
        }
    }

    #[test]
    fn rotated_accumulator_compact_aliases_exits_and_entry_safety() {
        let (t, changed) = promote_buf(ROTATED, &[0, 1, 7]);
        assert!(changed, "{t}");
        let b = &t[t.find("imul").unwrap()..];
        let b = &b[..b.find("\nblock").unwrap()];
        assert!(!b.contains("load") && !b.contains("store") && count_ops(&t, "store") == 1, "{t}");
        // Shared exit gets a split block ending in a jump.
        let at = t.find("  store").unwrap();
        assert!(t[at..].lines().nth(1).unwrap().starts_with("  jump block"), "{t}");

        // Store-load-store leaves no aliased operand for `compact`.
        let sls = ROTATED.replace(
            "  store v7, v0\n  v8 = iconst.i64 1\n  v9 = iadd v3, v8",
            "  store v7, v0\n  v30 = load.i64 v0\n  v31 = iconst.i64 1\n  v32 = bxor v30, v31\n  store v32, v0\n  v9 = iadd v3, v31",
        );
        assert!(promote_buf(&sls, &[0, 1, 7]).1);
        let (orig, m) = run_passes_fn(&sls, "f", &["promote", "compact"], crate::OptLevel::O3);
        let buf: Vec<u8> = [5u64; 8].iter().flat_map(|x| x.to_le_bytes()).collect();
        for n in [0, 1, 7] {
            check_buf_kernel(&orig, &m, "f", &[&buf], |p| vec![Val::u64(p[0]), Val::i64(n)]);
        }

        // Regression: syn 2 `advance_back_by` promoted load feeding `brif` cond across O1..O3.
        for level in [crate::OptLevel::O1, crate::OptLevel::O2, crate::OptLevel::O3] {
            let m = opt_funcs(SYN_ADVANCE_BACK_BY, level);
            assert_eq!(find_aliased_operand(body(&m, "advance_back_by")), None, "{level:?}");
        }

        // Store-only needs no preheader load; two exits emit two stores.
        let only = ROTATED.replace("  v4 = load.i64 v0\n", "  v4 = iadd v3, v3\n").replace("  deref_args 0 16\n  noalias_args 0\n", "");
        let (t, changed) = promote_buf(&only, &[0, 1, 7]);
        assert!(changed && !t.contains("load"), "{t}");
        let two = ROTATED.replace("  v8 = iconst.i64 1\n", "  v23 = iconst.i64 100\n  v24 = icmp ugt v7, v23\n  brif v24, block7, block5\nblock7:\n  return\nblock5:\n  v8 = iconst.i64 1\n");
        let (t, changed) = promote_buf(&two, &[0, 1, 3, 9]);
        assert!(changed && count_ops(&t, "store") == 2, "{t}");

        // Access on every turn proves entry load safe, unless preceded by a trap or call.
        let no_deref = ROTATED.replace("  deref_args 0 16\n", "");
        assert!(promote_buf(&no_deref, &[0, 1, 7]).1);
        assert!(!promote_buf(&no_deref.replace("  v4 = load.i64 v0\n", "  v30 = udiv v1, v3\n  v4 = load.i64 v0\n"), &[]).1);
        assert!(!promote_buf(&no_deref.replace("  v4 = load.i64 v0\n", "  call @sink(v3)\n  v4 = load.i64 v0\n"), &[0, 1, 7]).1);
    }

    #[test]
    fn vec_len_guard_blockers_and_x86_64_cold_calls() {
        let (orig, m, t, changed) = promote_mod(PUSH, false);
        assert!(changed && count_ops(&t, "load.i64 v0+16") == 1 && count_ops(&t, "store v") == 2, "{t}");
        let guard = &t[t.find("block0").unwrap()..t.find("block1(").unwrap()];
        assert!(guard.contains("icmp eq") && guard.contains("brif"), "{t}");
        interp_check_i64(&orig, &m, "main", &[&[0], &[1], &[2], &[3], &[9], &[40]]);

        let blockers = [
            ("after", PUSH.replace("  store v12, v0+16\n", "  store v12, v0+16\n  call @grow(v0)\n"), false),
            ("every", PUSH.replace("  v8 = load.i64 v0+8\n", "  call @grow(v0)\n  v8 = load.i64 v0+8\n"), false),
            ("header", PUSH.replace("func @f(i64, i64) -> i64 local {\nblock0(v0: i64, v1: i64):", "func @f(i64, i64) -> i64 local {\n  ss0 = slot 8 align 8\nblock0(v0: i64, v31: i64):\n  v30 = stack_addr ss0\n  store v31, v30").replace("  v4 = icmp eq v3, v1\n", "  v1 = load.i64 v30\n  v4 = icmp eq v3, v1\n"), false),
            ("used", PUSH.replace("  brif v4, block2(v3), block3\nblock2(v20: i64):\n  return v20\n", "  brif v4, block2, block3\nblock2:\n  return v3\n"), false),
            ("x86-64", PUSH.to_string(), true),
        ];
        for (what, src, x86) in blockers {
            let (o, mm, out, ch) = promote_mod(&src, x86);
            assert!(!ch, "{what}\n{out}");
            interp_check_i64(&o, &mm, "main", &[&[0], &[1], &[2], &[3], &[9]]);
        }

        // Cold call + invoke promotes v0+16 with keep_stores even on x86-64.
        let push_f = &PUSH[PUSH.find("func @f").unwrap()..PUSH.find("func @main").unwrap()];
        let cold_inv = format!(
            "unwind\ndecl @grow(i64) import cold\ndecl @cleanup() import cold\n{}",
            push_f
                .replace("local {\n", "local {\n  deref_args 0 24\n  noalias_args 0\n")
                .replace("block4:\n  call @grow(v0)\n  jump block5", "block4: cold\n  call @grow(v0)\n  invoke block5, unwind block6\nblock6: cold\n  v21 = landingpad\n  call @cleanup()\n  trap 1")
                .replace("  v8 = load.i64 v0+8\n  v9 = iadd v8, v5\n  v10 = trunc.i8 v3\n  store v10, v9\n", "")
        );
        let (_, _, t, ch) = promote_mod(&cold_inv, true);
        assert!(ch && stores_kept(&t) == (2, 1), "{t}");
        assert!(!t.lines().any(|l| l.contains("load.i64") && l.contains("v0+16") && !l.contains("notrap")), "{t}");

        // Hot read-only slot loads with cold clobber call reload only in the cold block.
        let ro_slot = "\
decl @grow(i64) import cold\n\
func @f(i64) -> i64 export {\n  ss0 = slot 24 align 8\n\
block0(n: i64):\n  v = stack_addr ss0\n  z = iconst.i64 0\n  store z, v+0\n  store z, v+8\n  store z, v+16\n  jump block1(z, z)\n\
block1(i: i64, acc: i64):\n  done = icmp uge i, n\n  brif done, block5, block2\n\
block2:\n  cap = load.i64 notrap v+0\n  eq = icmp eq i, cap\n  brif eq, block3, block4\n\
block3: cold\n  call @grow(v)\n  jump block4\n\
block4:\n  ptr = load.i64 notrap v+8\n  acc2 = iadd acc, ptr\n  k1 = iconst.i64 1\n  i2 = iadd i, k1\n  jump block1(i2, acc2)\n\
block5:\n  return acc\n}\n";
        let (_, m, t, ch) = promote_mod(ro_slot, true);
        assert!(ch && count_ops(&t, "load.i64") <= 4, "{t}");
        let f = body(&m, "f");
        assert_eq!(f.block_insts(f.layout[2]).iter().filter(|&&i| matches!(f.inst(i), InstData::Load { .. })).count(), 0, "{t}");
    }

    #[test]
    fn keep_stores_while_conditional_nested_and_cap() {
        let while_fields = |n: usize| {
            let mut s = String::from("func @f(i64, i64) local {\n  deref_args 0 64\n  noalias_args 0\nblock0(v0: i64, v1: i64):\n  v2 = iconst.i64 0\n  jump block1(v2)\nblock1(v3: i64):\n  v4 = icmp ult v3, v1\n  brif v4, block2, block3\nblock2:\n");
            for k in 0..n {
                s += &format!("  v{} = load.i64 v0+{}\n  v{} = iadd v{}, v3\n  store v{}, v0+{}\n", 10 + 2 * k, 8 * k, 11 + 2 * k, 10 + 2 * k, 11 + 2 * k, 8 * k);
            }
            s + "  v8 = iconst.i64 1\n  v9 = iadd v3, v8\n  jump block1(v9)\nblock3:\n  return\n}\n"
        };
        let (t, ch) = promote_buf(&while_fields(1), &[0, 3]);
        assert!(ch && stores_kept(&t) == (1, 1), "{t}");
        for (n, kept) in [(MAX_KEPT, true), (MAX_KEPT + 1, false)] {
            assert_eq!(promote_buf(&while_fields(n), &[0, 3]).1, kept, "{n} fields");
        }
        let cond = ROTATED.replace("  store v7, v0\n  v8 = iconst.i64 1\n", "  v21 = iconst.i64 1\n  v22 = band v3, v21\n  brif v22, block5, block6\nblock5:\n  store v7, v0\n  jump block6\nblock6:\n  v8 = iconst.i64 1\n");
        let (t, ch) = promote_buf(&cond, &[0, 1, 4]);
        assert!(ch && stores_kept(&t) == (1, 1), "{t}");

        let nested = "\
func @f(i64, i64) local {\n  deref_args 0 16\n  noalias_args 0\n\
block0(v0: i64, v1: i64):\n  v2 = iconst.i64 0\n  jump block1(v2)\n\
block1(v3: i64):\n  v4 = icmp ult v3, v1\n  brif v4, block6, block5\n\
block6:\n  jump block2(v2)\n\
block2(v5: i64):\n  v6 = icmp ult v5, v3\n  brif v6, block3, block4\n\
block3:\n  v7 = load.i64 v0\n  v8 = iadd v7, v5\n  store v8, v0\n  v9 = iconst.i64 1\n  v10 = iadd v5, v9\n  jump block2(v10)\n\
block4:\n  v11 = load.i64 v0\n  v12 = bxor v11, v3\n  store v12, v0\n  v13 = iconst.i64 1\n  v14 = iadd v3, v13\n  jump block1(v14)\n\
block5:\n  return\n}\n";
        let (t, ch) = promote_buf(nested, &[0, 1, 2, 5]);
        assert!(ch && stores_kept(&t) == (1, 2), "{t}");
        let params: Vec<usize> = t.lines().filter(|l| l.starts_with("block") && l.contains('(')).skip(1).map(|l| count_ops(l, ": i64")).collect();
        assert_eq!(params, [2, 2], "{t}");
    }

    #[test]
    fn local_slot_conditional_store_and_escape_checks() {
        let (o, m, t, ch) = promote_mod(LOCAL_SUM, false);
        assert!(ch && loop_text(&t).contains("select") && !t.contains("load") && count_ops(&t, "  store") == 2, "{t}");
        interp_check_i64(&o, &m, "f", &[&[0], &[1], &[4], &[9]]);

        let apart = LOCAL_SUM.replace("  jump block1(v2)\n", "  jump block5\nblock5:\n  jump block1(v2)\n");
        let only = apart.replace("  v9 = load.i64 notrap aligned stack v1\n  v10 = iadd v9, v3\n", "  v10 = iadd v3, v3\n");
        for src in [apart, only] {
            let (o, m, t, ch) = promote_mod(&src, false);
            assert!(ch && count_ops(&t, " = load.i64 notrap aligned stack v") == 1 && loop_text(&t).contains("select"), "{t}");
            interp_check_i64(&o, &m, "f", &[&[0], &[1], &[4], &[9]]);
        }

        let before = LOCAL_SUM.replace("  jump block1(v2)\n", "  v20 = call @look(v1)\n  jump block1(v2)\n");
        let call = LOCAL_SUM.replace("  v10 = iadd v9, v3\n", "  v21 = call @look2(v3)\n  v10 = iadd v9, v21\n")
            + "func @look2(i64) -> i64 local {\nblock0(v0: i64):\n  return v0\n}\n";
        for src in [before, call] {
            let (o, m, t, _) = promote_mod(&src, false);
            let b = loop_text(&t);
            assert!(b.contains("store") && !b.contains("select"), "{t}");
            interp_check_i64(&o, &m, "f", &[&[0], &[1], &[4], &[9]]);
        }
    }

    #[test]
    fn aliasing_calls_volatiles_and_atomics() {
        let check_case = |line: &str, unwind: bool, noalias: bool| -> (String, bool) {
            let mut f = ROTATED
                .replace("func @f(i64, i64) local {", "func @f(i64, i64, i64) local {")
                .replace("block0(v0: i64, v1: i64):", "block0(v0: i64, v1: i64, v11: i64):")
                .replace("  store v7, v0\n", &format!("  store v7, v0\n{line}\n"));
            if !noalias {
                f = f.replace("  noalias_args 0\n", "");
            }
            let src = format!("{}decl @opaque() import\ndecl @readit(i64) import nounwind\ndecl @sink_mem(i64, i64) import nounwind\n{f}", if unwind { "unwind\n" } else { "" });
            let (orig, m, t, changed) = promote_mod(&src, false);
            let buf: Vec<u8> = [5u64; 2].iter().flat_map(|x| x.to_le_bytes()).collect();
            for n in [0, 1, 4] {
                check_buf_kernel(&orig, &m, "f", &[&buf, &buf], |p| vec![Val::u64(p[0]), Val::i64(n), Val::u64(if noalias { p[1] } else { p[0] })]);
            }
            (t, changed)
        };
        for (line, unwind, noalias, want) in [
            ("  store v3, v11", false, false, false),
            ("  v25 = load.i64 v11\n  call @sink(v25)", false, false, false),
            ("  call @readit(v0)", false, true, false),
            ("  v25 = iconst.i64 8\n  call @sink_mem(v0, v25)", false, true, false),
            ("  call @sink(v3)", false, false, false),
            ("  call @opaque()", true, true, false),
            ("  v25 = load.i64 volatile v0\n  call @sink(v25)", false, true, false),
            ("  v25 = atomic_load.i64 relaxed v11", false, true, false),
            ("  fence seqcst", false, true, false),
            ("  call @sink(v3)", false, true, true),
            ("  v25 = load.i64 v0+8\n  call @sink(v25)", false, true, true),
            ("  store v3, v0+8", false, true, true),
            ("  store v3, v11", false, true, true),
            ("  call @opaque()", false, true, true),
        ] {
            let (t, changed) = check_case(line, unwind, noalias);
            assert_eq!(changed, want, "{line}\n{t}");
        }
        // Partial read keeps stores in loop while promoting full-width loads.
        let (t, changed) = check_case("  v25 = load.i32 v0+4\n  v26 = uext.i64 v25\n  store v26, v11", false, true);
        let b = &t[t.find("imul").unwrap()..];
        let b = &b[..b.find("\nblock").unwrap()];
        assert!(changed && b.contains("store v") && !b.contains("load.i64"), "{t}");
    }

    #[test]
    fn invoke_writeback_and_reload_variants() {
        let cases: Vec<(String, &[(i64, i64)], Option<(usize, usize)>)> = vec![
            (COLLECT.to_string(), &[(0, 0), (2, 2), (3, 3), (5, 5)], Some((3, 3))),
            (COLLECT.replace("unwind\n", "unwind\ndecl @sink(i64) import nounwind\n").replace("  jump block1(z)", "  call @sink(p)\n  jump block1(z)"), &[(0, 0), (2, 2), (3, 3), (5, 5)], Some((4, 2))),
            (COLLECT.replace("invoke block5(i), unwind block7", "invoke block8, unwind block7\nblock8:\n  after = iadd i, one\n  done = icmp eq after, n\n  brif done, block6, block5(i)"), &[(0, 0), (1, 1), (3, 3), (6, 6)], Some((3, 4))),
            (COLLECT.replace("invoke block5(i),", "invoke block6,"), &[(0, 0), (2, 2), (3, 3), (6, 3)], None),
            (COLLECT.replace("  call @slow(p)", "  odd = band i, one\n  brif odd, block8, block9\nblock8: cold\n  call @slow(p)\n  call @slow(p)\n  invoke block5(i), unwind block7\nblock9: cold\n  call @slow(p)"), &[(2, 2), (3, 3), (4, 5), (5, 6)], Some((5, 5))),
        ];
        for (src, io, counts) in cases {
            let t = promote_collect(&src, io);
            if let Some(c) = counts {
                assert_eq!(stores_kept(&t), c, "{t}");
            }
        }
        let throwing_base = COLLECT.replace("unwind\n", "unwind\ndecl @__forge_test_throw(i64) import cold\n");
        for (at, expected) in [("store new, p", 2), ("return", 3)] {
            let t = promote_collect(&throwing_base.replacen(at, &format!("call @__forge_test_throw(one)\n  {at}"), 1), &[(1, 1), (5, expected)]);
            assert_eq!(stores_kept(&t), (3, 3), "{t}");
        }

        // Writeback alone (no loop load, all normal exits stored) still requires preheader load.
        let wb_only = "\
unwind\n\
decl @__forge_test_throw(i64) import cold\n\
func @f(i64) -> i64 local {\n  ss0 = slot 8 align 8\n\
block0(n: i64):\n  p = stack_addr ss0\n  z = iconst.i64 0\n  one = iconst.i64 1\n  store n, p\n  jump block6\n\
block6:\n  jump block1(z)\n\
block1(i: i64):\n  brif n, block2, block3\n\
block2: cold\n  call @__forge_test_throw(one)\n  invoke block3, unwind block4\n\
block3:\n  store i, p\n  next = iadd i, one\n  more = icmp ult next, n\n  brif more, block1(next), block5\n\
block4: cold\n  ex = landingpad\n  dropped = load.i64 p\n  return dropped\n\
block5:\n  result = load.i64 p\n  return result\n}\n";
        assert_eq!(stores_kept(&promote_collect(wb_only, &[(0, 0), (7, 7)])), (3, 3));
    }
}
