//! Module optimization driver: bottom-up parallel inlining over the call graph
//! plus early/late per-function pipelines, late devirtualized/tiny/PGO-hot rounds,
//! and dead-function/data removal.
//!
//! * Tarjan SCCs + cycle breaking keep recursion acyclic; a dependency-counting
//!   scheduler processes callees before callers across worker threads.
//! * Cost model runs on optimized callee bodies: `Always` inlines unless recursive,
//!   `Never` never; cold/noreturn sites are skipped (except small cleanup glue);
//!   thresholds scale with opt level, `InlinePolicy`, `Hint`, single-site, loops,
//!   PGO counts, target-feature compatibility, partial/cold-tail plans, and caller
//!   footprint/benefit/repeat caps.

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

use forge_ir::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::{OptLevel, PassCtx, run_passes};

/// The instructions of `f` that are code (not lifetime markers).
fn code_insts(f: &Function) -> usize {
    f.layout_insts().filter(|&(_, i)| !matches!(f.inst(i), InstData::Lifetime { .. })).count()
}

/// Inlining cost of a function body (roughly: machine instructions added).
pub fn inline_cost(f: &Function) -> usize {
    f.layout_insts().map(|(_, i)| inst_cost(f, i)).sum()
}

/// Extra per-unwinding-call cost (`FORGE_UNWIND_CALL_COST`, off by default) for non-cold calls.
fn unwind_call_cost() -> usize {
    crate::options().unwind_call_cost.unwrap_or(0)
}

/// The calls of block `b` that [`unwind_call_cost`] is about.
fn unwind_calls(f: &Function, b: Block, decls: &ModuleDecls) -> usize {
    if !decls.unwind || is_cold_block(f, b, decls) {
        return 0;
    }
    f.block_insts(b)
        .iter()
        .filter(|&&i| match *f.inst(i) {
            InstData::Call { callee, .. } => decls.may_unwind(callee),
            InstData::CallIndirect { .. } => true,
            _ => false,
        })
        .count()
}

/// [`inline_cost`] of a body as a callee: with `per_call` for each of its
/// [`unwind_calls`].
pub(crate) fn callee_cost(f: &Function, decls: &ModuleDecls, per_call: usize, unrolled: &[(Block, usize)]) -> usize {
    let calls: usize = if per_call == 0 { 0 } else { f.layout.iter().map(|&b| unwind_calls(f, b, decls)).sum() };
    let body_cost: usize = f.layout_insts().map(|(_, i)| inst_cost_with_decls(f, decls, i)).sum();
    body_cost + calls * per_call + unrolled_cost(unrolled, |_| true)
}

/// The unroller's copies (see [`crate::unroll::copies_cost`]) of the loops whose header passes `inc`.
fn unrolled_cost(unrolled: &[(Block, usize)], inc: impl Fn(Block) -> bool) -> usize {
    unrolled.iter().filter(|&&(h, _)| inc(h)).map(|&(_, c)| c).sum()
}

#[inline]
fn inst_cost_with_decls(f: &Function, decls: &ModuleDecls, i: Inst) -> usize {
    if let InstData::Call { callee, .. } = *f.inst(i)
        && crate::util::is_backend_intrinsic(decls.func(callee))
    {
        return 1;
    }
    inst_cost(f, i)
}

#[inline]
fn inst_cost(f: &Function, i: Inst) -> usize {
    match f.inst(i) {
        // (An `invoke` falls through to its normal edge.)
        InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Jump { .. } | InstData::Return { .. } | InstData::Invoke { .. } => 0,
        // Lifetime markers emit no code.
        InstData::Lifetime { .. } => 0,
        // Zero-cost register-sharing annotations/narrowings and zero-extended loads/icmps.
        InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Trunc, .. } => 0,
        InstData::Unary { op: UnaryOp::Uext, arg, .. }
            if matches!(f.value_inst_data(*arg), Some(InstData::Load { ty, .. }) if ty.is_int() && ty.bits() <= 32)
                || matches!(f.value_inst_data(*arg), Some(InstData::Icmp { .. })) => 0,
        InstData::Call { args, .. } => 2 + args.len() / 2,
        InstData::CallIndirect { args, .. } => 3 + args.len() / 2,
        InstData::Switch { table, .. } => 2 + f.switches[table.index()].cases.len() / 2,
        _ => 1,
    }
}

/// Stack slots (`<= 64` bytes) accessed only via non-volatile loads/stores.
fn private_slots(f: &Function) -> Vec<bool> {
    let mut private: Vec<bool> = f.slots.iter().map(|s| s.size <= 64).collect();
    let slot_of = |v: Value| match f.value_inst_data(f.resolve(v)) {
        Some(&InstData::StackAddr { slot, .. }) => Some(slot.index()),
        _ => None,
    };
    for (_, i) in f.layout_insts() {
        let (addr, volatile) = match *f.inst(i) {
            InstData::Load { flags, addr, .. } => (Some(addr), flags.contains(MemFlags::VOLATILE)),
            InstData::Store { flags, addr, .. } => (Some(addr), flags.contains(MemFlags::VOLATILE)),
            _ => (None, false),
        };
        let mut addr_uses = 0;
        f.for_each_arg(i, |v| {
            if let Some(s) = slot_of(v) {
                // (A store of the address to the slot itself names it twice.)
                if volatile || addr != Some(v) || addr_uses > 0 {
                    private[s] = false;
                }
                addr_uses += 1;
            }
        });
    }
    private
}

/// [`callee_cost`] remaining in `f` when entry params `consts` are constant:
/// evaluates folded integer ops/branches/switches (counting only reachable blocks)
/// and folds constant-filled private stack slots within each block.
fn pruned_cost(f: &Function, consts: &[(usize, u128)], decls: &ModuleDecls, unrolled: &[(Block, usize)]) -> usize {
    let Some(entry) = f.entry_block() else { return usize::MAX };
    let params = f.block_params(entry);
    // The integers the constants decide.
    let mut vals: FxHashMap<Value, u128> = FxHashMap::default();
    // Values that fold to constants (scalars, floats, vectors).
    let mut const_vals = vec![false; f.values.len()];
    for &(idx, c) in consts {
        if let Some(&p) = params.get(idx) {
            vals.insert(p, crate::util::mask(f.value_type(p), c));
            const_vals[p.index()] = true;
        }
    }
    let private = if f.slots.is_empty() { Vec::new() } else { private_slots(f) };
    // Per private slot: constant-filled byte mask in current block, non-const flag, pending cost.
    let mut filled = vec![0u64; private.len()];
    let mut opaque = vec![false; private.len()];
    let mut pending = vec![0usize; private.len()];
    // The private slot and the bytes of it that an access of `size` bytes at
    // `addr + offset` covers; no bytes when it leaves the slot.
    let slot_bytes = |addr: Value, offset: i32, size: u32| -> Option<(usize, u64)> {
        let &InstData::StackAddr { slot, offset: base } = f.value_inst_data(f.resolve(addr))? else { return None };
        let s = slot.index();
        if !private[s] {
            return None;
        }
        let start = i64::from(base) + i64::from(offset);
        let fits = size > 0 && start >= 0 && start + i64::from(size) <= i64::from(f.slots[s].size);
        Some((s, if fits { (u64::MAX >> (64 - size)) << start } else { 0 }))
    };
    let mut seen = vec![false; f.blocks.len()];
    let mut stack = vec![entry];
    seen[entry.index()] = true;
    let mut cost = 0;
    let mut folded_v128 = false;
    let per_call = unwind_call_cost();
    // A block is walked after its dominators: every path to it that the
    // constants leave goes through them.
    while let Some(b) = stack.pop() {
        // What another block stored is not known here: that block is on
        // some of the paths to this one, or this one runs again after it.
        filled.fill(0);
        let mut only = None;
        for &i in f.block_insts(b) {
            let known = |v: Value| -> Option<u128> {
                let v = f.resolve(v);
                vals.get(&v).copied().or_else(|| Some(crate::util::mask(f.value_type(v), f.iconst_value(v)? as u128)))
            };
            let konst = |v: Value| const_vals[f.resolve(v).index()];
            let val = match *f.inst(i) {
                InstData::Binary { op, args: [x, y] } if !op.is_float() => {
                    known(x).zip(known(y)).and_then(|(x, y)| crate::fold::binary(op, f.value_type(f.first_result(i)), x, y))
                }
                InstData::Unary { op, ty, arg } if op != UnaryOp::NonNull && ty.is_int() && f.value_type(arg).is_int() => {
                    known(arg).and_then(|x| crate::fold::unary(op, f.value_type(arg), ty, x))
                }
                InstData::Icmp { cc, args: [x, y] } if f.value_type(x).is_int() => {
                    known(x).zip(known(y)).map(|(p, q)| crate::fold::icmp(cc, f.value_type(x), p, q) as u128)
                }
                InstData::Select { cond, args: [x, y] } => known(cond).and_then(|c| known(if c != 0 { x } else { y })),
                _ => None,
            };
            // Whether the instruction costs nothing, and whether its result is a constant.
            let (free, folds) = match *f.inst(i) {
                _ if val.is_some() => (true, true),
                InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. } => (true, true),
                InstData::Binary { op, args: [a, b] } if !op.can_trap() => {
                    let c = konst(a) && konst(b);
                    (c, c)
                }
                InstData::Unary { op, arg, .. } if op != UnaryOp::NonNull => {
                    let c = konst(arg);
                    (c, c)
                }
                InstData::Splat { arg, .. }
                | InstData::ExtractLane { arg, .. }
                | InstData::VUnary { arg, .. }
                | InstData::VBitmask { arg, .. }
                | InstData::VReduce { arg, .. }
                | InstData::VHalf { arg, .. } => {
                    let c = konst(arg);
                    (c, c)
                }
                InstData::Icmp { args: [a, b], .. }
                | InstData::Fcmp { args: [a, b], .. }
                | InstData::Overflow { args: [a, b], .. }
                | InstData::InsertLane { args: [a, b], .. }
                | InstData::VBinary { args: [a, b], .. }
                | InstData::VIcmp { args: [a, b], .. }
                | InstData::VFcmp { args: [a, b], .. }
                | InstData::Shuffle { args: [a, b], .. }
                | InstData::VConcat { args: [a, b] } => {
                    let c = konst(a) && konst(b);
                    (c, c)
                }
                // The arm a known condition picks, a constant or not.
                InstData::Select { cond, args: [a, b] } => match known(cond) {
                    Some(c) => (true, konst(if c != 0 { a } else { b })),
                    None => {
                        let c = konst(cond) && konst(a) && konst(b);
                        (c, c)
                    }
                },
                InstData::VSelect { args: [m, a, b] } => {
                    let c = konst(m) && konst(a) && konst(b);
                    (c, c)
                }
                InstData::StackAddr { slot, .. } if private[slot.index()] => {
                    pending[slot.index()] += inst_cost(f, i);
                    (true, false)
                }
                InstData::Store { value, addr, offset, .. } => match slot_bytes(addr, offset, f.value_type(value).bytes()) {
                    Some((s, bytes)) => {
                        if bytes != 0 && konst(value) {
                            filled[s] |= bytes;
                        } else {
                            // Its bytes are no constants any more (all of
                            // them when it leaves the slot).
                            filled[s] &= if bytes != 0 { !bytes } else { 0 };
                            opaque[s] = true;
                        }
                        pending[s] += inst_cost(f, i);
                        (true, false)
                    }
                    None => (false, false),
                },
                InstData::Load { ty, addr, offset, .. } => match slot_bytes(addr, offset, ty.bytes()) {
                    Some((s, bytes)) => {
                        let c = bytes != 0 && filled[s] & bytes == bytes;
                        opaque[s] |= !c;
                        pending[s] += inst_cost(f, i);
                        (true, c)
                    }
                    None => (false, false),
                },
                InstData::Brif { cond, then_dest, else_dest } => {
                    only = known(cond).map(|c| if c != 0 { then_dest.block } else { else_dest.block });
                    (only.is_some(), false)
                }
                InstData::Switch { arg, table } => {
                    only = known(arg).map(|c| {
                        let d = &f.switches[table.index()];
                        d.cases.iter().find(|x| x.0 as u128 == c).map_or(d.default.block, |x| x.1.block)
                    });
                    (only.is_some(), false)
                }
                _ => (false, false),
            };
            if let Some(x) = val {
                vals.insert(f.first_result(i), x);
            }
            if folds {
                for r in f.inst_results(i) {
                    const_vals[r.index()] = true;
                    folded_v128 |= f.value_type(r).is_vector();
                }
            }
            if !free {
                cost += inst_cost_with_decls(f, decls, i);
            }
        }
        if per_call != 0 {
            cost += per_call * unwind_calls(f, b, decls);
        }
        let mut reach = |s: Block| {
            if !seen[s.index()] {
                seen[s.index()] = true;
                stack.push(s);
            }
        };
        match (only, f.terminator(b)) {
            (Some(s), _) => reach(s),
            (None, Some(t)) => (0..crate::util::num_edges(f, t)).for_each(|k| reach(crate::util::edge(f, t, k).block)),
            (None, None) => {}
        }
    }
    // A slot that something else than constants went through stays.
    cost += pending.iter().zip(&opaque).filter(|&(_, &o)| o).map(|(&c, _)| c).sum::<usize>();
    if cost == 0 && folded_v128 {
        cost = 1;
    }
    cost + unrolled_cost(unrolled, |h| seen[h.index()])
}

/// The value of `v` when it is a constant or a comparison of two constants.
fn const_cond(f: &Function, v: Value) -> Option<u128> {
    let v = f.resolve(v);
    match *f.value_inst_data(v)? {
        InstData::Iconst { imm, .. } => Some(crate::util::mask(f.value_type(v), imm as u128)),
        InstData::Icmp { cc, args: [a, b] } => {
            let (a, b) = (f.resolve(a), f.resolve(b));
            Some(crate::fold::icmp(cc, f.value_type(a), f.iconst_value(a)? as u128, f.iconst_value(b)? as u128) as u128)
        }
        _ => None,
    }
}

/// The one successor of terminator `t` when it branches on a constant.
fn const_succ(f: &Function, t: Inst) -> Option<Block> {
    match *f.inst(t) {
        InstData::Brif { cond, then_dest, else_dest } => const_cond(f, cond).map(|c| if c != 0 { then_dest.block } else { else_dest.block }),
        InstData::Switch { arg, table } => {
            let c = const_cond(f, arg)?;
            let d = &f.switches[table.index()];
            // The selector is masked to its type, a case key is not: a key
            // wider than the selector can never match (see `SwitchData`).
            Some(d.cases.iter().find(|x| x.0 as u128 == c).map_or(d.default.block, |x| x.1.block))
        }
        _ => None,
    }
}

/// Maps each block in a single-predecessor jump chain to the chain's head block.
fn jump_runs(f: &Function) -> FxHashMap<Block, Block> {
    let mut preds = vec![0u32; f.blocks.len()];
    for &b in &f.layout {
        for s in f.successors(b) {
            preds[s.index()] += 1;
        }
    }
    let entry = f.entry_block();
    let next = |b: Block| match f.terminator(b).map(|t| f.inst(t)) {
        Some(&InstData::Jump { dest }) if preds[dest.block.index()] == 1 && Some(dest.block) != entry => Some(dest.block),
        _ => None,
    };
    let mut inner = vec![false; f.blocks.len()];
    for &b in &f.layout {
        if let Some(s) = next(b) {
            inner[s.index()] = true;
        }
    }
    let mut runs = FxHashMap::default();
    for &head in &f.layout {
        // (A cycle of such jumps has no head, and nothing reaches it.)
        if inner[head.index()] {
            continue;
        }
        let mut b = head;
        while let Some(s) = next(b) {
            runs.insert(s, head);
            b = s;
        }
    }
    runs
}

fn mark_live(f: &Function, starts: &[Block], live: &mut [bool]) {
    let mut stack: SmallVec<[Block; 16]> = starts.iter().copied().collect();
    for &s in starts {
        live[s.index()] = true;
    }
    while let Some(b) = stack.pop() {
        let Some(t) = f.terminator(b) else { continue };
        let mut reach = |s: Block| {
            if !live[s.index()] {
                live[s.index()] = true;
                stack.push(s);
            }
        };
        match const_succ(f, t) {
            Some(s) => reach(s),
            None => (0..crate::util::num_edges(f, t)).for_each(|k| reach(crate::util::edge(f, t, k).block)),
        }
    }
}

/// Max callee cost inlined in cleanup code (landing pads and blocks they dominate).
const CLEANUP_THRESHOLD: usize = 45;

/// Max drop-glue cost inlined outside loops (and tighter limits when shared or in big callers).
const GLUE_THRESHOLD: usize = 45;
const COLD_GLUE_THRESHOLD: usize = 20;
const BIG_CALLER_GLUE_THRESHOLD: usize = 12;

/// Max shared non-leaf callee cost inlined in rare blocks outside loops.
const RARE_SHARED_THRESHOLD: usize = 20;

/// Max inlined copies of one callee (> `REPEAT_COST` in loops / `REPEAT_NOLOOP_COST` outside)
/// per caller; same-run sites in loops share one budget slot.
const REPEAT_MAX: u32 = 2;
/// Native O3 compact small-stack `#[inline]` helpers in non-rare loop blocks get `REPEAT_MAX + 2`.
const REPEAT_HINT_LOOP_COST: usize = O3_THRESHOLD;
const REPEAT_HINT_LOOP_MAX_SLOTS: u32 = 64;
const REPEAT_HINT_LOOP_MAX_CALLS: u8 = 2;
/// A callee up to this many times the threshold is walked for what its
/// constant arguments leave of it (see [`pruned_cost`]).
const PRUNED_MAX: usize = 4;
const REPEAT_COST: usize = 45;
const REPEAT_NOLOOP_COST: usize = 24;

struct ModInfo {
    /// Full-graph SCC id; recursive family members inline into each other only in loops.
    family: Vec<u32>,
    family_size: Vec<u32>,
    /// Members of a recursive family entered from outside it (called from
    /// another SCC, non-local, or address-taken).
    entry_member: BitSet,
    /// Scheduled bodies outside cycle heads and remaining multi-member SCCs.
    ordered_bodies: BitSet,
    call_sites: Vec<u32>,
    addr_taken: BitSet,
    /// Functions called by a recursive function: what they do runs as
    /// often as the recursion turns.
    rec_called: BitSet,
    /// Functions called from inside a loop (or through small forwarding
    /// wrappers called from a loop).
    loop_called: BitSet,
    /// Shared callees have the limits of [`InlinePolicy::ShareCallees`].
    share_callees: bool,
    /// Shared copies are charged against the caller's footprint budget
    /// (see [`FOOTPRINT_MIN`]).
    footprint: bool,
    /// Large shared copies need a benefit (see [`BENEFIT_COST`]).
    benefit: bool,
    /// The tighter few-site limits (see [`O3_FEW_SITES`]).
    few_limit: bool,
    /// Mid-size few-site copies need a benefit (see [`FEW_BENEFIT_COST`]).
    few_gate: bool,
    /// [`InlinePolicy::size_level`] at O2 (0 otherwise).
    size: u8,
    /// Module-wide PGO hotness cutoffs (`u64::MAX` when no PGO profile is active).
    pgo_hot_cutoff: u64,
    pgo_very_hot_cutoff: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PgoSite {
    Unknown,
    /// Call site inside an untrained / PGO-cold function (`pgo_entry_count == Some(0)`).
    ColdFunc,
    /// Zero-count block inside a PGO-executed function (`pgo_entry_count > Some(0)`).
    ColdBlock,
    Warm,
    Hot,
    VeryHot,
}

impl PgoSite {
    #[inline]
    fn is_hot(self) -> bool {
        matches!(self, PgoSite::Hot | PgoSite::VeryHot)
    }

    #[inline]
    fn is_cold(self) -> bool {
        matches!(self, PgoSite::ColdFunc | PgoSite::ColdBlock)
    }
}

const PGO_XCRATE_HOT: usize = 60;
const PGO_XCRATE_VERY_HOT: usize = 100;
const PGO_HOT_CAP: usize = 180;

/// Computes module-wide `(hot_cutoff, very_hot_cutoff)` from non-zero PGO block
/// counts across executed functions (cumulative 95% and 80% of dynamic counts).
fn compute_pgo_cutoffs(m: &Module) -> (u64, u64) {
    let mut counts: Vec<u64> = Vec::new();
    for f in m.bodies.iter().flatten() {
        if f.pgo_entry_count.is_some_and(|c| c > 0) && !f.pgo_block_counts.is_empty() {
            for &c in &f.pgo_block_counts {
                if c > 0 && c != crate::pgo::PGO_COUNT_UNKNOWN {
                    counts.push(c);
                }
            }
        }
    }
    if counts.is_empty() {
        return (u64::MAX, u64::MAX);
    }
    counts.sort_unstable_by(|a, b| b.cmp(a));
    let max_cnt = counts[0];
    let total: u128 = counts.iter().map(|&c| u128::from(c)).sum();
    let target_vh = (total * 80).div_ceil(100);
    let target_h = (total * 95).div_ceil(100);
    let mut cum = 0u128;
    let mut very_hot = max_cnt;
    let mut hot = max_cnt;
    let mut got_vh = false;
    for &c in &counts {
        cum += u128::from(c);
        if !got_vh && cum >= target_vh {
            very_hot = c;
            got_vh = true;
        }
        if cum >= target_h {
            hot = c;
            break;
        }
    }
    let min_hot = if max_cnt >= 100 { 16 } else { 1 };
    let hot = hot.max(min_hot);
    let very_hot = very_hot.max(hot);
    (hot, very_hot)
}

#[inline]
fn classify_pgo_site(f: &Function, b: Block, info: &ModInfo) -> PgoSite {
    if f.pgo_entry_count == Some(0) {
        return PgoSite::ColdFunc;
    }
    if f.pgo_entry_count.is_none() || f.pgo_block_counts.is_empty() {
        return PgoSite::Unknown;
    }
    let c = f.pgo_block_counts.get(b.index()).copied().unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN);
    if c == crate::pgo::PGO_COUNT_UNKNOWN {
        PgoSite::Unknown
    } else if c == 0 {
        PgoSite::ColdBlock
    } else if c >= info.pgo_very_hot_cutoff {
        PgoSite::VeryHot
    } else if c >= info.pgo_hot_cutoff {
        PgoSite::Hot
    } else {
        PgoSite::Warm
    }
}

impl ModInfo {
    /// Effective call-site count (adds 1 if exported or address-taken).
    #[inline]
    fn effective_sites(&self, fid: FuncId, d: &FuncDecl) -> u32 {
        let n = self.call_sites[fid.index()];
        if d.linkage != Linkage::Local || self.addr_taken.contains(fid.index()) {
            n.saturating_add(1)
        } else {
            n
        }
    }
}

struct Done {
    body: Function,
    cost: usize,
    /// Inlining cost of non-cold blocks only (excludes panic/cold blocks).
    hot_cost: usize,
    /// What the unroller adds to each copy, by loop header (in `cost` already).
    unrolled: SmallVec<[(Block, usize); 2]>,
    predicate_path: Option<usize>,
    /// An unhinted, mid-size body with several sites and work that is
    /// likely to survive copying into a caller (see [`costly_to_duplicate`]).
    costly_to_duplicate: bool,
    /// Every path from the entry to a `return` passes cold code (see
    /// [`returns_through_cold`]): an error constructor.
    error_path: bool,
    /// True if `#[cold]` or every path from entry to `return` passes through cold code.
    cold_return: bool,
    /// What a caller may remove of the body (see [`Specializes`]).
    specializes: Specializes,
    /// The body calls `__rust_alloc` itself.
    allocs: bool,
    /// The body calls `__rust_dealloc` itself.
    frees: bool,
    /// Non-cold direct call count (clamped at 255).
    non_cold_calls: u8,
    /// Whether the body contains a non-cold indirect call.
    has_indirect_call: bool,
    /// Whether the body contains a natural loop.
    has_loop: bool,
    /// Total bytes of stack slots declared in the body.
    slot_bytes: u32,
    /// Partial inlining plan (see [`partial_plan`]).
    partial: Option<Partial>,
    /// The same when the slow side is cold code (see [`cold_tail_plan`]).
    cold_tail: Option<Partial>,
    /// Second-guard split for high fan-out loop helpers ([`guard_split_plan`]).
    guard_split: Option<Box<Partial>>,
    /// Callees of direct calls the early pipeline made out of indirect
    /// ones, here or in a body inlined here (see [`inline_late_calls`]).
    late: SmallVec<[FuncId; 2]>,
    /// Callees whose calls the body kept because `REPEAT_MAX` copies were taken.
    repeat_capped: SmallVec<[FuncId; 2]>,
    /// Direct or transitive call to an eligible callee blocked by `target_features_compatible`.
    has_feature_blocked_calls: bool,
    /// Whether early passes deferred wide-slot (`>= 32` bytes) SROA/CSE so a
    /// feature-unlocking caller can coalesce and promote `V256` slots intact.
    deferred_wide_slots: bool,
    /// Acyclic `#[target_feature]` SIMD/intrinsic leaf wrapper ([`has_simd_or_intrinsic`]).
    is_simd_leaf: bool,
    /// Passes clean at the end of `pipeline_early` (bitmask over `PASSES`).
    early_clean: crate::PassMask,
}

/// Stage-1 dependency view: restricts lookups to ordered direct/transitive dependencies
/// (and requires address-taken targets to be direct dependencies to avoid data races).
struct Callees<'a> {
    caller: FuncId,
    direct: &'a [FuncId],
    info: &'a ModInfo,
    done: &'a [OnceLock<Done>],
}

impl<'a> Callees<'a> {
    #[inline]
    fn get(&self, g: FuncId) -> Option<&'a Done> {
        if g == self.caller
            || !self.info.ordered_bodies.contains(g.index())
            || (self.info.addr_taken.contains(g.index()) && self.direct.binary_search(&g).is_err())
        {
            return None;
        }
        Some(self.done[g.index()].get().expect("callee must finish before its caller"))
    }
}

impl Done {
    fn fits(&self, limit: usize) -> bool {
        self.cost <= limit || (self.cost <= limit.saturating_mul(4) && self.predicate_path.is_some_and(|c| c <= limit))
    }

    #[inline]
    fn is_leaf(&self) -> bool {
        self.non_cold_calls == 0 && !self.has_indirect_call
    }

    #[inline]
    fn is_simd_feature_leaf(&self, d: &FuncDecl) -> bool {
        self.is_simd_feature_leaf_at(d, self.cost)
    }

    /// [`Done::is_simd_feature_leaf`] evaluated at pruned call-site `cost`.
    #[inline]
    fn is_simd_feature_leaf_at(&self, d: &FuncDecl, cost: usize) -> bool {
        d.inline != InlineHint::Never && self.is_simd_leaf && !self.has_loop && cost <= FEATURE_LEAF_MAX
    }

    /// Whether a site keeping `cost` qualifies as a SIMD feature leaf (raw body `<= PRUNED_MAX * FEATURE_LEAF_MAX`).
    #[inline]
    fn is_simd_feature_leaf_site(&self, d: &FuncDecl, cost: usize, partial: bool) -> bool {
        self.is_simd_feature_leaf(d)
            || (!partial && self.cost <= PRUNED_MAX * FEATURE_LEAF_MAX && self.is_simd_feature_leaf_at(d, cost))
    }
}

/// Max cost for a SIMD `#[target_feature]` leaf wrapper bypassing caller/repeat caps.
const FEATURE_LEAF_MAX: usize = 64;

/// Whether `b` makes no real calls (only in-place backend instruction
/// intrinsics, including side-effecting ones such as `maskstore`/`prefetch`).
fn calls_only_backend_intrinsics(b: &Function, decls: &ModuleDecls) -> bool {
    b.layout_insts().all(|(_, i)| match *b.inst(i) {
        InstData::Call { callee, .. } => crate::util::is_backend_intrinsic(decls.func(callee)),
        InstData::CallIndirect { .. } => false,
        _ => true,
    })
}

/// [`calls_only_backend_intrinsics`], also allowing cold/noreturn calls in cold blocks.
fn calls_only_backend_intrinsics_or_panics(b: &Function, decls: &ModuleDecls) -> bool {
    b.layout.iter().all(|&blk| {
        let cold = b.blocks[blk.index()].cold;
        b.block_insts(blk).iter().all(|&i| match *b.inst(i) {
            InstData::Call { callee, .. } => {
                let d = decls.func(callee);
                crate::util::is_backend_intrinsic(d) || (cold && (d.noreturn || d.cold))
            }
            InstData::CallIndirect { .. } => false,
            _ => true,
        })
    })
}

/// True if `b` uses `V256`/`V512`, backend intrinsics, 32/64-byte `sret`/`byref`/copy
/// wrappers, or lane-vector ops ([`makes_lane_vector`]).
fn has_simd_or_intrinsic(b: &Function, decls: &ModuleDecls) -> bool {
    let wide = |ty: Type| matches!(ty, Type::V256 | Type::V512);
    let vector_bytes = |n: u32| matches!(n, 32 | 64);
    if b.sig.params.iter().any(|p| wide(p.ty)) || b.sig.returns.iter().any(|r| wide(r.ty)) {
        return true;
    }
    if b.sig.params.first().is_some_and(|p| p.purpose == ArgPurpose::StructReturn)
        && b.deref_args.iter().any(|&(idx, n)| idx == 0 && vector_bytes(n))
        && b.sig.params[1..].iter().all(|p| p.ty.is_int() || p.ty.is_float())
    {
        return true;
    }
    if b.sig.returns.is_empty()
        && b.sig
            .params
            .iter()
            .enumerate()
            .any(|(idx, p)| p.purpose == ArgPurpose::ByRef && b.deref_args.iter().any(|&(i, n)| i == idx as u32 && vector_bytes(n)))
        && b.layout_insts().all(|(_, i)| {
            matches!(
                *b.inst(i),
                InstData::Load { .. }
                    | InstData::Store { .. }
                    | InstData::MemOp { kind: MemOpKind::Copy | MemOpKind::Move, .. }
                    | InstData::Unary { op: UnaryOp::NonNull, .. }
                    | InstData::Iconst { .. }
                    | InstData::Jump { .. }
                    | InstData::Return { .. }
            )
        })
    {
        return true;
    }
    b.layout_insts().any(|(_, i)| {
        if b.inst_results(i).any(|v| wide(b.value_type(v))) {
            return true;
        }
        match *b.inst(i) {
            InstData::Load { ty, .. } => wide(ty),
            InstData::Store { value, .. } => wide(b.value_type(value)),
            InstData::MemOp { kind: MemOpKind::Copy | MemOpKind::Move, args: [_, _, len] } => {
                crate::util::iconst_of(b, len).is_some_and(|(_, k)| k == 32 || k == 64)
            }
            InstData::Call { callee, .. } => crate::util::is_backend_intrinsic(decls.func(callee)),
            _ => false,
        }
    }) || makes_lane_vector(b)
}

/// True if lane arithmetic/compares/shuffles produce a vector used outside scalar reductions.
fn makes_lane_vector(b: &Function) -> bool {
    let lanes = |d: &InstData| {
        matches!(
            d,
            InstData::VUnary { .. }
                | InstData::VBinary { .. }
                | InstData::VIcmp { .. }
                | InstData::VFcmp { .. }
                | InstData::VSelect { .. }
                | InstData::Shuffle { .. }
        )
    };
    b.layout_insts().any(|(_, i)| {
        let d = b.inst(i);
        if lanes(d) || matches!(d, InstData::VBitmask { .. } | InstData::VReduce { .. } | InstData::ExtractLane { .. }) {
            return false;
        }
        let mut takes = false;
        b.for_each_arg(i, |v| takes |= b.value_inst_data(b.resolve(v)).is_some_and(lanes));
        takes
    })
}

/// True if `body` directly or transitively calls an eligible callee blocked by target features.
fn body_has_feature_blocked_calls(
    body: &Function,
    fid: FuncId,
    decls: &ModuleDecls,
    callees: &Callees<'_>,
) -> bool {
    let fid_decl = decls.func(fid);
    body.layout_insts().any(|(_, i)| {
        if let InstData::Call { callee, .. } = *body.inst(i)
            && let Some(cd) = callees.get(callee)
        {
            let gd = decls.func(callee);
            inline_body_eligible(gd, &cd.body)
                && (!target_features_compatible(fid_decl, body, gd, &cd.body, decls)
                    || cd.has_feature_blocked_calls)
        } else {
            false
        }
    })
}

/// Longest-path decision cost for acyclic read-only 2-arg `-> i8` switch predicates.
fn predicate_path_cost(f: &Function) -> Option<usize> {
    if f.sig.params.len() != 2
        || !matches!(f.sig.returns.as_slice(), [r] if r.ty == Type::I8)
        || f.layout.len() > 512
        || !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Switch { table, .. } if f.switches[table.index()].cases.len() >= 4)) {
        return None;
    }
    for (_, i) in f.layout_insts() {
        match f.inst(i) {
            InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE) => {},
            InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Return { .. } | InstData::Trap { .. } => {},
            d if d.is_pure() => {},
            _ => return None,
        }
    }
    fn visit(f: &Function, b: Block, state: &mut [u8], memo: &mut [usize]) -> Option<usize> {
        match state[b.index()] { 1 => return None, 2 => return Some(memo[b.index()]), _ => {} }
        state[b.index()] = 1;
        let own: usize = f.block_insts(b).iter().map(|&i| {
            if matches!(f.inst(i), InstData::Switch { .. }) { 6 } else { inst_cost(f, i) }
        }).sum();
        let mut longest = 0;
        for next in f.successors(b) { longest = longest.max(visit(f, next, state, memo)?); }
        let cost = own + longest;
        state[b.index()] = 2;
        memo[b.index()] = cost;
        Some(cost)
    }
    visit(f, f.entry_block()?, &mut vec![0; f.blocks.len()], &mut vec![0; f.blocks.len()])
}

/// Partial-inline plan: keep the fast side inline and outline `slow`'s dominated `region` as a call.
struct Partial {
    slow: Block,
    region: Vec<bool>,
    fast_cost: usize,
    /// The slow side never returns (every path through it ends in a trap):
    /// neither does the call that replaces it.
    diverges: bool,
}

/// Partial plan when `f`'s side-effect-free entry branches to a dominant slow side (`rcost >= 3 * fast`).
fn partial_plan(f: &Function, cost: usize, decls: &ModuleDecls, unrolled: &[(Block, usize)]) -> Option<Partial> {
    let entry = f.entry_block()?;
    let insts = f.block_insts(entry);
    let (&term, body) = insts.split_last()?;
    if !body.iter().all(|&i| f.inst(i).is_pure() || matches!(f.inst(i), InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE))) {
        return None;
    }
    let InstData::Brif { then_dest, else_dest, .. } = *f.inst(term) else { return None };
    if then_dest.block == else_dest.block {
        return None;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let per_call = unwind_call_cost();
    let mut best: Option<Partial> = None;
    for s in [then_dest.block, else_dest.block] {
        if s == entry || cfg.preds(s) != [entry] {
            continue;
        }
        let mut region = vec![false; f.blocks.len()];
        let mut stack = vec![s];
        let mut rcost = 0usize;
        while let Some(x) = stack.pop() {
            region[x.index()] = true;
            for &i in f.block_insts(x) {
                rcost += match f.inst(i) {
                    InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Jump { .. } | InstData::Return { .. } => 0,
                    InstData::Call { args, .. } => 2 + f.list(*args).len() / 2,
                    _ => 1,
                };
            }
            if per_call != 0 {
                rcost += per_call * unwind_calls(f, x, decls);
            }
            stack.extend(dt.children[x.index()].iter().copied());
        }
        rcost += unrolled_cost(unrolled, |h| region[h.index()]);
        let fast = cost.saturating_sub(rcost) + 4 + f.block_params(entry).len() / 2;
        if rcost >= 3 * fast && best.as_ref().is_none_or(|b| fast < b.fast_cost) {
            best = Some(Partial { slow: s, region, fast_cost: fast, diverges: false });
        }
    }
    best
}

/// Largest body considered for cross-crate cold-tail inlining.
const COLD_TAIL_MAX: usize = 40;
/// Larger local bodies can share cold tails when several copies would
/// otherwise be made.
const SHARED_COLD_TAIL_COST: std::ops::RangeInclusive<usize> = 16..=160;

/// Partial plan when `f`'s side-effect-free entry branches to one live successor and cold tail(s).
fn cold_tail_plan(f: &Function, cost: usize, decls: &ModuleDecls, unrolled: &[(Block, usize)]) -> Option<Partial> {
    let entry = f.entry_block()?;
    let insts = f.block_insts(entry);
    let (&term, body) = insts.split_last()?;
    if !matches!(f.inst(term), InstData::Brif { .. } | InstData::Switch { .. }) {
        return None;
    }
    if !body.iter().all(|&i| f.inst(i).is_pure() || matches!(f.inst(i), InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE))) {
        return None;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let mut targets = f.successors(entry);
    targets.sort_unstable();
    targets.dedup();
    let mut region = vec![false; f.blocks.len()];
    let mut slow = None;
    let mut rcost = 0usize;
    let mut live = 0usize;
    let mut diverges = true;
    for &s in targets.iter() {
        // A cold side: entered from the entry only, without arguments,
        // every path through it ends in a panic or a trap.
        let mut cold = s != entry && cfg.preds(s) == [entry] && f.block_params(s).is_empty();
        let mut blocks: SmallVec<[Block; 4]> = SmallVec::new();
        let mut stack: SmallVec<[Block; 4]> = SmallVec::new();
        let mut traps = true;
        stack.push(s);
        while let (true, Some(x)) = (cold, stack.pop()) {
            let succs = f.successors(x);
            cold = if succs.is_empty() { is_cold_block(f, x, decls) } else { succs.iter().all(|&t| dt.dominates(s, t)) };
            traps &= !succs.is_empty() || matches!(f.terminator(x).map(|t| f.inst(t)), Some(InstData::Trap { .. }));
            blocks.push(x);
            stack.extend(dt.children[x.index()].iter().copied());
        }
        if !cold {
            live += 1;
            continue;
        }
        diverges &= traps;
        for &x in &blocks {
            region[x.index()] = true;
            rcost += f.block_insts(x).iter().map(|&i| inst_cost_with_decls(f, decls, i)).sum::<usize>();
        }
        slow.get_or_insert(s);
    }
    rcost += unrolled_cost(unrolled, |h| region[h.index()]);
    let call = 2 + f.block_params(entry).len() / 2;
    match slow {
        Some(slow) if live == 1 && rcost > call => Some(Partial { slow, region, fast_cost: cost.saturating_sub(rcost), diverges }),
        _ => None,
    }
}

/// Replayable two-way guard: side-effect-free (no stores, atomics, volatiles, calls, or `stack_addr`).
fn replayable_guard(f: &Function, b: Block) -> Option<(Block, Block)> {
    let (&term, body) = f.block_insts(b).split_last()?;
    if !body.iter().all(|&i| match f.inst(i) {
        InstData::Load { flags, .. } => !flags.contains(MemFlags::VOLATILE),
        InstData::StackAddr { .. } | InstData::VariadicStart => false,
        d => d.is_pure(),
    }) {
        return None;
    }
    let InstData::Brif { then_dest, else_dest, .. } = *f.inst(term) else { return None; };
    (then_dest.block != else_dest.block).then_some((then_dest.block, else_dest.block))
}

/// Second-guard partial plan for widely shared loop helpers: both entry and second
/// guard are replayable, `slow` dominates the loop (no loop on fast side), and
/// the kept fast side has its own return and costs `< cost / 2`.
fn guard_split_plan(f: &Function, cost: usize, decls: &ModuleDecls, unrolled: &[(Block, usize)]) -> Option<Partial> {
    let entry = f.entry_block()?;
    // Forward leading `sret` unchanged; disallow byval/byref/variadic/unwind/indirect calls.
    if f.sig.variadic_from.is_some()
        || f.sig.params.iter().enumerate().any(|(k, p)| match p.purpose {
            ArgPurpose::Normal => false,
            ArgPurpose::StructReturn => k != 0,
            _ => true,
        })
        // Indirect calls (cold ones too) and unwind edges are outside this
        // rule: the synthetic call must stay a plain, re-inlinable call.
        || f.has_invoke()
        || f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::CallIndirect { .. }))
    {
        return None;
    }
    let (ea, eb) = replayable_guard(f, entry)?;
    // Cheap shape check before building the CFG/dominator analyses.
    if ![ea, eb].into_iter().any(|g| g != entry && replayable_guard(f, g).is_some()) {
        return None;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    if !cfg.preds(entry).is_empty() || !f.layout.iter().all(|&b| dt.is_reachable(b)) {
        return None;
    }
    let per_call = unwind_call_cost();
    let mut best: Option<Partial> = None;
    for g in [ea, eb] {
        if g == entry || cfg.preds(g) != [entry] {
            continue;
        }
        let keep_entry = if g == ea { eb } else { ea };
        let Some((sa, sb)) = replayable_guard(f, g) else { continue };
        for slow in [sa, sb] {
            if slow == entry || slow == g || cfg.preds(slow) != [g] {
                continue;
            }
            let keep_guard = if slow == sa { sb } else { sa };
            let mut region = vec![false; f.blocks.len()];
            let mut rcost = 0usize;
            for &b in &f.layout {
                if !dt.dominates(slow, b) {
                    continue;
                }
                region[b.index()] = true;
                for &i in f.block_insts(b) {
                    rcost += inst_cost_with_decls(f, decls, i);
                }
                if per_call != 0 {
                    rcost += per_call * unwind_calls(f, b, decls);
                }
            }
            rcost += unrolled_cost(unrolled, |h| region[h.index()]);
            // Both arms of the first guard that are not the second guard
            // stay inline.
            if !region[slow.index()]
                || region[entry.index()]
                || region[g.index()]
                || region[keep_entry.index()]
                || region[keep_guard.index()]
            {
                continue;
            }
            // A natural backedge must be removed with the region; a loop on
            // the kept side would be the code this rule means to keep.
            let mut region_loop = false;
            let mut fast_loop = false;
            for &h in &f.layout {
                for &p in cfg.preds(h) {
                    if !dt.dominates(h, p) {
                        continue;
                    }
                    if region[h.index()] && region[p.index()] {
                        region_loop = true;
                    } else if !region[h.index()] && !region[p.index()] {
                        fast_loop = true;
                    }
                }
            }
            if !region_loop || fast_loop {
                continue;
            }
            // `slow` is the sole entry to the dominated region and the guard's
            // targets are distinct, so no kept block can reach it.
            debug_assert!(f.layout.iter().all(|&b| {
                region[b.index()] || f.successors(b).into_iter().all(|t| !region[t.index()] || (b == g && t == slow))
            }));
            // The fast side needs its own exit: the clone must be able to
            // reach `cont` without the removed region.
            if !f.layout.iter().any(|&b| {
                !region[b.index()] && matches!(f.terminator(b).map(|t| f.inst(t)), Some(InstData::Return { .. }))
            }) {
                continue;
            }
            let fast = cost.saturating_sub(rcost) + 4 + f.block_params(entry).len() / 2;
            if fast.saturating_mul(2) < cost && best.as_ref().is_none_or(|p| fast < p.fast_cost) {
                best = Some(Partial { slow, region, fast_cost: fast, diverges: false });
            }
        }
    }
    best
}

/// The out-of-line call replays the guard in a new frame.
fn replayable_cold_tail(callee: &Done) -> Option<&Partial> {
    let plan = callee.cold_tail.as_ref()?;
    let f = &callee.body;
    let (_, guard) = f.block_insts(f.entry_block()?).split_last()?;
    if f.sig.params.iter().any(|p| p.purpose != ArgPurpose::Normal)
        || !guard.iter().all(|&i| f.inst(i).is_pure() && !matches!(f.inst(i), InstData::StackAddr { .. } | InstData::VariadicStart))
    {
        return None;
    }
    Some(plan)
}

/// Use the original function as a slow path when the fast path is already
/// worth inlining and there is enough cold work to pay for keeping a body.
fn shared_cold_tail_cost(callee: &Done, sites: u32) -> Option<usize> {
    let plan = replayable_cold_tail(callee).filter(|p| p.diverges)?;
    let copied = plan.fast_cost + 4 + callee.body.sig.params.len();
    (callee.cost >= 2 * copied
        && (callee.cost - copied) * sites as usize > callee.cost + 8).then_some(copied)
}

fn direct_callees(f: &Function) -> impl Iterator<Item = FuncId> + '_ {
    f.layout_insts().filter_map(move |(_, i)| match f.inst(i) {
        InstData::Call { callee, .. } => Some(*callee),
        _ => None,
    })
}

/// Breaks SCC cycles by cutting edges into large/head members (sparing small,
/// single-site `<= SINGLE`, and `#[inline(always)]` members where possible) so
/// non-head helpers inline bottom-up. Returns `(scc_ids, heads, pruned_succ)`.
fn break_cycles(
    nf: usize,
    succ: Vec<Vec<FuncId>>,
    sizes: &[usize],
    single: &[bool],
    always: &[bool],
) -> (Vec<u32>, BitSet, Vec<Vec<FuncId>>) {
    let mut head = BitSet::new(nf);
    let mut cur = succ;
    // Cut members > SMALL first, then repeatedly cut the largest remaining non-always cycle member.
    const SMALL: usize = 40;
    const SINGLE: usize = 250;
    {
        let scc = sccs(nf, &cur);
        let mut count = vec![0u32; nf];
        for &c in &scc {
            count[c as usize] += 1;
        }
        // Keep `#[inline(always)]` members uncut so their callers can still inline them.
        let big: Vec<bool> = (0..nf)
            .map(|f| count[scc[f] as usize] > 1 && sizes[f] > SMALL && !(single[f] && sizes[f] <= SINGLE) && !always[f])
            .collect();
        for (f, &is_big) in big.iter().enumerate() {
            if is_big {
                head.insert(f);
            }
        }
        for f in 0..nf {
            cur[f].retain(|g| !(big[g.index()] && scc[g.index()] == scc[f]));
        }
    }
    for _ in 0..64 {
        let scc = sccs(nf, &cur);
        let mut count = vec![0u32; nf];
        for &c in &scc {
            count[c as usize] += 1;
        }
        if !count.iter().any(|&n| n > 1) {
            return (scc, head, cur);
        }
        let mut pick: Vec<Option<usize>> = vec![None; nf];
        for f in 0..nf {
            let c = scc[f] as usize;
            if count[c] < 2 {
                continue;
            }
            // When a small cycle still needs a cut, prefer a member without
            // the always-inline hint so an always member can stay ordered.
            let better = match pick[c] {
                None => true,
                Some(g) if always[g] != always[f] => !always[f],
                Some(g) => sizes[f] > sizes[g] || (sizes[f] == sizes[g] && f < g),
            };
            if better {
                pick[c] = Some(f);
            }
        }
        for g in pick.into_iter().flatten() {
            head.insert(g);
            let c = scc[g];
            for f in 0..nf {
                if scc[f] == c {
                    cur[f].retain(|x| x.index() != g);
                }
            }
        }
    }
    let scc = sccs(nf, &cur);
    (scc, head, cur)
}

/// Tarjan's SCC algorithm (iterative). Returns the SCC id of each node.
fn sccs(n: usize, succ: &[Vec<FuncId>]) -> Vec<u32> {
    let mut index = vec![u32::MAX; n];
    let mut low = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut comp = vec![u32::MAX; n];
    let mut next_index = 0u32;
    let mut next_comp = 0u32;
    let mut call: Vec<(usize, usize)> = Vec::new();
    for root in 0..n {
        if index[root] != u32::MAX {
            continue;
        }
        call.push((root, 0));
        while let Some(&mut (v, ref mut ei)) = call.last_mut() {
            if *ei == 0 && index[v] == u32::MAX {
                index[v] = next_index;
                low[v] = next_index;
                next_index += 1;
                stack.push(v);
                on_stack[v] = true;
            }
            if *ei < succ[v].len() {
                let w = succ[v][*ei].index();
                *ei += 1;
                if index[w] == u32::MAX {
                    call.push((w, 0));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
                continue;
            }
            // Done with v.
            call.pop();
            if let Some(&(p, _)) = call.last() {
                low[p] = low[p].min(low[v]);
            }
            if low[v] == index[v] {
                loop {
                    let w = stack.pop().unwrap();
                    on_stack[w] = false;
                    comp[w] = next_comp;
                    if w == v {
                        break;
                    }
                }
                next_comp += 1;
            }
        }
    }
    comp
}

/// How freely bodies that other callers share are copied.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InlinePolicy {
    #[default]
    Default,
    /// At O3 outside loops (non-whole-program, no explicit threshold), cap surviving
    /// cost of shared bodies at `SHARED_THRESHOLD` / `SHARED_HINT` (or take fast side).
    ShareCallees,
    /// `-Copt-level=s`: O2 pipeline with `SIZE_THRESHOLD` for shared callees (> `SIZE_FEW_SITES`).
    Size,
    /// `-Copt-level=z`: like `Size` with `MIN_SIZE_THRESHOLD` and no loop bonus.
    MinSize,
}

impl InlinePolicy {
    /// 0 for speed, 1 for `Size`, 2 for `MinSize`.
    pub fn size_level(self) -> u8 {
        match self {
            InlinePolicy::Default | InlinePolicy::ShareCallees => 0,
            InlinePolicy::Size => 1,
            InlinePolicy::MinSize => 2,
        }
    }
}

pub fn optimize_module_with_inlining(m: &mut Module, level: OptLevel) {
    optimize_module_hooked(m, level, None)
}

/// [`optimize_module_with_inlining`], invoking `after_inline` between early and late phases.
pub fn optimize_module_hooked(m: &mut Module, level: OptLevel, after_inline: Option<&mut dyn FnMut(&Module)>) {
    optimize_module_staged(m, level, after_inline, false, InlinePolicy::Default)
}

/// Bound pipeline workers by body and instruction count.
fn pipeline_threads(bodies: usize, insts: usize, max_threads: usize) -> usize {
    max_threads.min(bodies / 4 + 1).min(insts / 600 + 1)
}

/// [`optimize_module_hooked`] under `policy`; if `stop_after_hook`, returns right after `after_inline`.
pub fn optimize_module_staged(m: &mut Module, level: OptLevel, after_inline: Option<&mut dyn FnMut(&Module)>, stop_after_hook: bool, policy: InlinePolicy) {
    optimize_module_staged_with_threads(m, level, after_inline, stop_after_hook, policy, forge_ir::threads::limit());
}

fn optimize_module_staged_with_threads(
    m: &mut Module,
    level: OptLevel,
    after_inline: Option<&mut dyn FnMut(&Module)>,
    stop_after_hook: bool,
    policy: InlinePolicy,
    max_threads: usize,
) {
    let nf = m.decls.funcs.len();
    m.bodies.resize_with(nf, || None);
    // Drop unreachable library bodies first in whole-program builds so call-site counts stay accurate.
    let keep_dead = std::env::var_os("FORGE_OPT_DEAD_FUNCTIONS").is_some();
    if m.decls.whole_program && !keep_dead {
        remove_dead_functions_with_threads(m, max_threads);
    }
    // Merge identical wide-switch dispatch helpers before counting call sites.
    let few_limit = level >= OptLevel::O3;
    if level >= OptLevel::O2 && std::env::var_os("FORGE_NO_ICF").is_none() {
        crate::merge_funcs::merge_dispatch_helpers(m, O3_FEW_SITES as usize);
    }
    // Devirtualize known indirect calls and build the call graph before scheduling.
    let mut succ: Vec<Vec<FuncId>> = vec![Vec::new(); nf];
    let mut call_sites = vec![0u32; nf];
    let mut addr_taken = BitSet::new(nf);
    // Callees of each `#[inline(always)]` body (see `spread_always_inline_sites`).
    let mut always_calls: Vec<(usize, Vec<FuncId>)> = Vec::new();
    {
        let defined_count = m.bodies.iter().filter(|b| b.is_some()).count();
        let scan_threads = max_threads.min(defined_count / 32 + 1);
        let decls = &m.decls;
        if scan_threads <= 1 {
            for id in 0..nf {
                match m.bodies[id].as_mut() {
                    Some(f) => devirtualize(f, decls),
                    None => continue,
                }
                let f = m.bodies[id].as_ref().unwrap();
                let always = decls.funcs[id].inline == InlineHint::Always;
                let mut f_calls: Vec<FuncId> = Vec::new();
                for (_, i) in f.layout_insts() {
                    match f.inst(i) {
                        InstData::Call { callee, .. } => {
                            call_sites[callee.index()] += 1;
                            if always {
                                f_calls.push(*callee);
                            }
                            if m.bodies[callee.index()].is_some() && !succ[id].contains(callee) {
                                succ[id].push(*callee);
                            }
                        }
                        InstData::SymbolAddr { sym: Symbol::Func(g), .. } => {
                            addr_taken.insert(g.index());
                        }
                        _ => {}
                    }
                }
                if !f_calls.is_empty() {
                    always_calls.push((id, f_calls));
                }
            }
        } else {
            let has_body: Vec<bool> = m.bodies.iter().map(Option::is_some).collect();
            let slots: Vec<Mutex<Option<(usize, &mut Function)>>> = m
                .bodies
                .iter_mut()
                .enumerate()
                .filter_map(|(id, b)| b.as_mut().map(|f| Mutex::new(Some((id, f)))))
                .collect();
            let ns = slots.len();
            type ScanResult = (usize, Vec<FuncId>, Vec<FuncId>, Vec<usize>);
            let results: Vec<Mutex<Option<ScanResult>>> =
                (0..ns).map(|_| Mutex::new(None)).collect();
            let next = std::sync::atomic::AtomicUsize::new(0);
            forge_ir::threads::run(scan_threads, || {
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some(slot) = slots.get(k) else { break };
                    let (id, f) = slot.lock().unwrap().take().unwrap();
                    devirtualize(f, decls);
                    let mut f_succ: Vec<FuncId> = Vec::new();
                    let mut f_calls: Vec<FuncId> = Vec::new();
                    let mut f_addr: Vec<usize> = Vec::new();
                    for (_, i) in f.layout_insts() {
                        match *f.inst(i) {
                            InstData::Call { callee, .. } => {
                                f_calls.push(callee);
                                if has_body[callee.index()] && !f_succ.contains(&callee) {
                                    f_succ.push(callee);
                                }
                            }
                            InstData::SymbolAddr { sym: Symbol::Func(g), .. } => {
                                f_addr.push(g.index());
                            }
                            _ => {}
                        }
                    }
                    *results[k].lock().unwrap() = Some((id, f_succ, f_calls, f_addr));
                }
            });
            for r in results {
                let (id, f_succ, f_calls, f_addr) = r.into_inner().unwrap().unwrap();
                succ[id] = f_succ;
                for &c in &f_calls {
                    call_sites[c.index()] += 1;
                }
                if !f_calls.is_empty() && decls.funcs[id].inline == InlineHint::Always {
                    always_calls.push((id, f_calls));
                }
                for a in f_addr {
                    addr_taken.insert(a);
                }
            }
        }
    }
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(g) = r.target {
                addr_taken.insert(g.index());
            }
        }
    }
    spread_always_inline_sites(&m.decls, &always_calls, &mut call_sites, &addr_taken);
    // Skip optimizing unreached functions unless `FORGE_OPT_DEAD_FUNCTIONS` is set.
    let unreferenced = if keep_dead || m.decls.whole_program {
        BitSet::new(nf)
    } else {
        let (dead_f, dead_d) = unreached_with_threads(m, max_threads);
        forge_ir::remove_datas(m, &dead_d);
        dead_f
    };
    let decls = &m.decls;
    let sizes: Vec<usize> = (0..nf).map(|f| m.bodies[f].as_ref().map_or(0, code_insts)).collect();
    let family = sccs(nf, &succ);
    let mut family_size = vec![0u32; nf];
    for &c in &family {
        family_size[c as usize] += 1;
    }
    let mut entry_member = BitSet::new(nf);
    for f in 0..nf {
        let in_cycle = family_size[family[f] as usize] > 1;
        if in_cycle && (decls.funcs[f].linkage != Linkage::Local || addr_taken.contains(f)) {
            entry_member.insert(f);
        }
        for &g in &succ[f] {
            if family[g.index()] != family[f] && family_size[family[g.index()] as usize] > 1 {
                entry_member.insert(g.index());
            }
        }
    }
    const WRAPPER_PROP_MAX: usize = 64;
    let propagate_wrappers = |set: &mut BitSet| {
        for _ in 0..16 {
            let mut added: SmallVec<[usize; 16]> = SmallVec::new();
            for f in set.iter() {
                if sizes[f] <= WRAPPER_PROP_MAX {
                    for &g in &succ[f] {
                        let gi = g.index();
                        let gd = &decls.funcs[gi];
                        if !set.contains(gi) && !gd.cold && !gd.noreturn && !gd.drop_glue {
                            added.push(gi);
                        }
                    }
                }
            }
            if added.is_empty() {
                break;
            }
            for g in added {
                set.insert(g);
            }
        }
    };
    // What a recursive function calls runs as often as the recursion turns.
    let mut rec_called = BitSet::new(nf);
    for f in 0..nf {
        if family_size[family[f] as usize] > 1 || succ[f].contains(&FuncId::new(f)) {
            for &g in &succ[f] {
                rec_called.insert(g.index());
            }
        }
    }
    if level >= OptLevel::O3 {
        propagate_wrappers(&mut rec_called);
    }
    let single: Vec<bool> = (0..nf)
        .map(|g| decls.funcs[g].linkage == Linkage::Local && call_sites[g] == 1 && !addr_taken.contains(g) && !succ[g].contains(&FuncId::new(g)))
        .collect();
    // Functions called from inside a loop, propagated through small
    // forwarding wrappers (e.g. trait adapters called in a loop).
    let mut loop_called = BitSet::new(nf);
    if level >= OptLevel::O3 {
        // Only functions that call at least one defined callee and can contain
        // a loop can contribute to `loop_called` (queried only on defined funcs).
        let loop_cands: Vec<usize> = (0..nf)
            .filter(|&f| {
                !unreferenced.contains(f)
                    && !succ[f].is_empty()
                    && m.bodies[f].as_ref().is_some_and(crate::util::may_have_loops)
            })
            .collect();
        let lc_threads = max_threads.min(loop_cands.len() / 16 + 1);
        if lc_threads <= 1 {
            for f in loop_cands {
                let body = m.bodies[f].as_ref().unwrap();
                let ana = crate::util::analyses_loops(body);
                let li = ana.li();
                if li.loops.is_empty() {
                    continue;
                }
                for &b in &body.layout {
                    if li.loop_depth(b) == 0 {
                        continue;
                    }
                    for &i in body.block_insts(b) {
                        if let InstData::Call { callee, .. } = *body.inst(i) {
                            loop_called.insert(callee.index());
                        }
                    }
                }
            }
        } else {
            let nc = loop_cands.len();
            let slots: Vec<Mutex<SmallVec<[usize; 8]>>> = (0..nc).map(|_| Mutex::new(SmallVec::new())).collect();
            let next = std::sync::atomic::AtomicUsize::new(0);
            let bodies_ref = &m.bodies;
            forge_ir::threads::run(lc_threads, || {
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= nc {
                        break;
                    }
                    let body = bodies_ref[loop_cands[k]].as_ref().unwrap();
                    let ana = crate::util::analyses_loops(body);
                    let li = ana.li();
                    if li.loops.is_empty() {
                        continue;
                    }
                    let mut hit: SmallVec<[usize; 8]> = SmallVec::new();
                    for &b in &body.layout {
                        if li.loop_depth(b) == 0 {
                            continue;
                        }
                        for &i in body.block_insts(b) {
                            if let InstData::Call { callee, .. } = *body.inst(i) {
                                hit.push(callee.index());
                            }
                        }
                    }
                    if !hit.is_empty() {
                        *slots[k].lock().unwrap() = hit;
                    }
                }
            });
            for s in slots {
                for g in s.into_inner().unwrap() {
                    loop_called.insert(g);
                }
            }
        }
        propagate_wrappers(&mut loop_called);
    }
    let always: Vec<bool> = (0..nf).map(|i| decls.funcs[i].inline == InlineHint::Always).collect();
    let (scc, head, mut succ) = break_cycles(nf, succ, &sizes, &single, &always);
    // AttrView hides all address-taken functions. Callees can also check
    // the caller's exact dependencies, so it can still inline a known
    // direct call to a function whose address is taken elsewhere.
    let mut unordered = BitSet::new(nf);
    let mut ordered_bodies = BitSet::new(nf);
    {
        let mut count = vec![0u32; nf];
        for &c in &scc {
            count[c as usize] += 1;
        }
        for f in 0..nf {
            let cyclic = head.contains(f) || count[scc[f] as usize] > 1;
            if cyclic || addr_taken.contains(f) {
                unordered.insert(f);
            }
            if !cyclic && m.bodies[f].is_some() && !unreferenced.contains(f) {
                ordered_bodies.insert(f);
            }
        }
    }
    let summaries = crate::fnattr::Summaries::new(decls);
    let share_callees = policy == InlinePolicy::ShareCallees
        && level >= OptLevel::O3
        && !decls.whole_program
        && crate::options().inline_threshold.is_none();
    let footprint = level >= OptLevel::O3 && crate::options().inline_threshold.is_none();
    let benefit = level >= OptLevel::O3 && crate::options().inline_threshold.is_none();
    let few_gate = few_limit && crate::options().inline_threshold.is_none();
    let size = if level == OptLevel::O2 { policy.size_level() } else { 0 };
    let (pgo_hot_cutoff, pgo_very_hot_cutoff) = compute_pgo_cutoffs(m);
    let info = ModInfo { family, family_size, entry_member, ordered_bodies, call_sites, addr_taken, rec_called, loop_called, share_callees, footprint, benefit, few_limit, few_gate, size, pgo_hot_cutoff, pgo_very_hot_cutoff };

    // Dependencies: callees in other SCCs.
    let mut deps = vec![0u32; nf];
    let mut rdeps: Vec<Vec<FuncId>> = vec![Vec::new(); nf];
    for f in 0..nf {
        if unreferenced.contains(f) {
            continue;
        }
        // Keep the exact dependency list for stage 1, including direct
        // calls resolved before the graph was built.
        succ[f].retain(|g| scc[g.index()] != scc[f]);
        succ[f].sort_unstable();
        deps[f] = succ[f].len() as u32;
        for &g in &succ[f] {
            rdeps[g.index()].push(FuncId::new(f));
        }
    }
    let todo: Vec<FuncId> = (0..nf).filter(|&i| m.bodies[i].is_some() && !unreferenced.contains(i)).map(FuncId::new).collect();
    let total_size: usize = m.bodies.iter().flatten().map(|b| b.insts.len()).sum();
    let own_work: Vec<u32> = (0..nf)
        .map(|i| match &m.bodies[i] {
            Some(b) if !unreferenced.contains(i) => {
                if b.pre_opt && deps[i] == 0 {
                    4
                } else {
                    (b.insts.len().max(1)).min(u32::MAX as usize / 2) as u32
                }
            }
            _ => 0,
        })
        .collect();

    free_later((0..nf).filter(|&i| unreferenced.contains(i)).filter_map(|i| m.bodies[i].take()).collect());
    let early_cache = forge_ir::body_cache::FunctionCache::open(m, "early", || ("early-v2", level as u8 | info.size << 4));
    let inputs: Vec<Mutex<Option<Function>>> = m.bodies.iter_mut().map(|b| Mutex::new(b.take())).collect();
    let done: Vec<OnceLock<Done>> = (0..nf).map(|_| OnceLock::new()).collect();

    let module_level = level;
    let refine_large_inlining = module_level == OptLevel::O3;
    // The cheapest body that `surviving_cost` is asked about.
    let specialize_above = if info.share_callees { SHARED_THRESHOLD } else { LARGE_CALLER_SPENT };
    let specialize_above = if info.benefit { specialize_above.min(BENEFIT_COST) } else { specialize_above };
    let process = |fid: FuncId| {
        let mut body = inputs[fid.index()].lock().unwrap().take().unwrap();
        let level = crate::capped(module_level, &body);
        let func_size = crate::effective_size_level(module_level, info.size, level, &body);
        let attrs = Some(crate::fnattr::AttrView { table: &summaries, hidden: Some((&unordered, fid)) });
        let cx = PassCtx { decls, level, attrs };
        let t0 = Instant::now();
        let callees = Callees { caller: fid, direct: &succ[fid.index()], info: &info, done: &done };
        let mut out = InlineOut::default();
        let before_inline = inline_into(&mut body, decls, &callees, level, func_size, &mut out);
        let InlineOut { mut late, repeat_capped } = out;
        let inlined = before_inline.is_some();
        crate::INLINE_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if inlined && crate::options().print_after.as_deref().is_some_and(|p| p == "inline" || p == "all") && crate::options().prints(&body.name) {
            eprintln!("; after inline\n{}", forge_ir::print::function_to_string(&body, Some(decls)));
        }
        // Defer wide-slot (`>= 32`B) SROA/CSE when feature-blocked SIMD calls remain,
        // so a feature-unlocking caller promotes V256/V512 slots intact.
        let pre_blocked = level >= OptLevel::O1 && body_has_feature_blocked_calls(&body, fid, decls, &callees);
        // A `pre_opt` body may have come from an O1 producer, whose early
        // pipeline does not run compact.
        let early_clean = if inlined || !body.pre_opt {
            // An indirect call may become a direct one in there (the
            // closure behind a `&mut dyn FnMut` of a callee inlined above).
            let watch = level >= OptLevel::O1 && body.layout_insts().any(|(_, i)| matches!(body.inst(i), InstData::CallIndirect { .. }));
            let before: SmallVec<[FuncId; 8]> = if watch { direct_callees(&body).collect() } else { SmallVec::new() };
            let _defer_guard = crate::util::DeferWideSlotsGuard::enter(pre_blocked);
            let cache_ref = if pre_blocked { None } else { early_cache.as_ref() };
            let clean = run_early(&mut body, fid, &cx, func_size, cache_ref);
            drop(_defer_guard);
            if watch {
                for g in direct_callees(&body) {
                    if g != fid && info.addr_taken.contains(g.index()) && !before.contains(&g) && !late.contains(&g) {
                        late.push(g);
                    }
                }
            }
            if pre_blocked { 0 } else { clean }
        } else if pre_blocked {
            0
        } else {
            crate::imported_clean_mask(level, decls.unwind && body.has_invoke())
        };
        if decls.func(fid).linkage != Linkage::Weak {
            let t0 = crate::options().time.then(Instant::now);
            let sum = attrs.and_then(|a| crate::fnattr::summarize(&body, fid, decls, &|g| a.get(g)));
            if let Some(t0) = t0 {
                crate::FNATTR_NANOS[0].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            if decls.unwind && attrs.is_some_and(|a| crate::fnattr::body_nounwind(&body, fid, decls, &|g| a.nounwind(g))) {
                summaries.set_nounwind(fid);
            }
            if let Some(s) = sum {
                summaries.set(fid, s);
            }
        }
        // Each site of a shared callee pays its unrolled copies; few-site limits were tuned on rolled bodies.
        let eff_sites = info.effective_sites(fid, decls.func(fid));
        let shared = info.call_sites[fid.index()] > O3_FEW_SITES;
        let unrolled = if shared && crate::pipeline_late(level).contains(&"unroll") {
            crate::unroll::copies_cost(&body, decls, level, &crate::unroll::limits(level), inst_cost)
        } else {
            SmallVec::new()
        };
        let cost = callee_cost(&body, decls, unwind_call_cost(), &unrolled);
        let partial = if level >= OptLevel::O2 { partial_plan(&body, cost, decls, &unrolled) } else { None };
        let mut allocs = false;
        let mut frees = false;
        let mut non_cold_calls = 0u8;
        let mut has_indirect_call = false;
        let mut has_feature_blocked_calls = false;
        let mut hot_cost = 0usize;
        let mut used_slots = BitSet::new(body.slots.len());
        let fid_decl = decls.func(fid);
        for &b in &body.layout {
            let cold_b = is_cold_block(&body, b, decls);
            for &i in body.block_insts(b) {
                if !cold_b {
                    hot_cost += inst_cost_with_decls(&body, decls, i);
                }
                match *body.inst(i) {
                    InstData::StackAddr { slot, .. } => {
                        used_slots.insert(slot.index());
                    }
                    InstData::Call { callee, .. } => {
                        if !allocs && crate::heapfwd::callee_is(decls, callee, "__rust_alloc") {
                            allocs = true;
                        }
                        if !frees && crate::heapfwd::callee_is(decls, callee, "__rust_dealloc") {
                            frees = true;
                        }
                        if !cold_b {
                            let d = decls.func(callee);
                            if !d.cold && !d.noreturn && !crate::util::is_backend_intrinsic(d) {
                                non_cold_calls = non_cold_calls.saturating_add(1);
                            }
                        }
                        if !has_feature_blocked_calls
                            && let Some(cd) = callees.get(callee)
                        {
                            let gd = decls.func(callee);
                            if inline_body_eligible(gd, &cd.body)
                                && (!target_features_compatible(fid_decl, &body, gd, &cd.body, decls)
                                    || cd.has_feature_blocked_calls)
                            {
                                has_feature_blocked_calls = true;
                            }
                        }
                    }
                    InstData::CallIndirect { .. } if !cold_b => {
                        has_indirect_call = true;
                    }
                    _ => {}
                }
            }
        }
        let has_loop = crate::util::may_have_loops(&body);
        let slot_bytes = used_slots
            .iter()
            .fold(0u32, |acc, idx| acc.saturating_add(body.slots[idx].size));
        let shared_cold = eff_sites >= 3
            && SHARED_COLD_TAIL_COST.contains(&cost)
            && !matches!(decls.func(fid).inline, InlineHint::Always | InlineHint::Never);
        let xcrate_cold = decls.whole_program && partial.is_none() && cost <= COLD_TAIL_MAX;
        let cold_tail = if level >= OptLevel::O2 && (shared_cold || xcrate_cold) && inline_body_eligible(decls.func(fid), &body) {
            cold_tail_plan(&body, cost, decls, &unrolled)
        } else {
            None
        };
        // Second-guard split applies only to high fan-out x86-64 O3 loop helpers.
        let guard_split = if decls.x86_64
            && policy == InlinePolicy::Default
            && level == OptLevel::O3
            && !decls.whole_program
            && crate::options().inline_threshold.is_none()
            && info.call_sites[fid.index()] >= GUARD_SPLIT_SITES
            && has_loop
            && non_cold_calls == 0
            && !has_feature_blocked_calls
            && cost > O2_THRESHOLD
            && matches!(decls.func(fid).inline, InlineHint::None | InlineHint::Hint)
            && decls.func(fid).linkage != Linkage::Weak
            && !decls.func(fid).drop_glue
        {
            guard_split_plan(&body, cost, decls, &unrolled).map(Box::new)
        } else {
            None
        };
        let predicate_path = predicate_path_cost(&body);
        let costly_to_duplicate = refine_large_inlining
            && decls.func(fid).inline == InlineHint::None
            && (2..=O3_FEW_SITES).contains(&eff_sites)
            && (O3_DUPLICATE_COST..=O3_FEW_THRESHOLD).contains(&cost)
            && predicate_path.is_none()
            && costly_to_duplicate(&body, decls, before_inline.is_some_and(|before| before <= cost / 2));
        let specializes = if refine_large_inlining && (cost > specialize_above || (non_cold_calls > 0 && cost > O2_THRESHOLD)) {
            specializes(&body)
        } else {
            Specializes::default()
        };
        let cold_return = if (!decls.ptr_32 && level >= OptLevel::O2) || (decls.ptr_32 && level >= OptLevel::O3) {
            let is_cold_callee = |g: FuncId| {
                let gd = decls.func(g);
                gd.cold || gd.noreturn || callees.get(g).is_some_and(|d| d.cold_return)
            };
            decls.func(fid).cold || returns_through_cold_with(&body, decls, &is_cold_callee)
        } else {
            false
        };
        let error_path = info.benefit
            && cost > BENEFIT_COST
            && if decls.ptr_32 && level >= OptLevel::O3 {
                cold_return
            } else {
                returns_through_cold(&body, decls)
            };
        let is_simd_leaf = fid_decl.target_features.is_some()
            && !has_loop
            && calls_only_backend_intrinsics_or_panics(&body, decls)
            && has_simd_or_intrinsic(&body, decls);
        let deferred_wide_slots = pre_blocked || has_feature_blocked_calls;
        let _ = done[fid.index()].set(Done {
            body,
            cost,
            hot_cost,
            unrolled,
            predicate_path,
            costly_to_duplicate,
            error_path,
            cold_return,
            specializes,
            allocs,
            frees,
            non_cold_calls,
            has_indirect_call,
            has_loop,
            slot_bytes,
            partial,
            cold_tail,
            guard_split,
            late,
            repeat_capped,
            has_feature_blocked_calls,
            deferred_wide_slots,
            is_simd_leaf,
            early_clean,
        });
    };

    let threads = pipeline_threads(todo.len(), total_size, max_threads);
    if threads <= 1 {
        // Sequential: process in dependency order.
        let mut deps = deps;
        let mut q: VecDeque<FuncId> = todo.iter().copied().filter(|f| deps[f.index()] == 0).collect();
        while let Some(f) = q.pop_front() {
            process(f);
            for &c in &rdeps[f.index()] {
                deps[c.index()] -= 1;
                if deps[c.index()] == 0 {
                    q.push_back(c);
                }
            }
        }
    } else {
        // Bottom-up critical-path weights along the SCC DAG prioritize long call chains.
        let mut cp = own_work.clone();
        let mut out_deg: Vec<u32> = rdeps.iter().map(|v| v.len() as u32).collect();
        let mut rev_q: VecDeque<FuncId> = todo
            .iter()
            .copied()
            .filter(|f| out_deg[f.index()] == 0)
            .collect();
        while let Some(c) = rev_q.pop_front() {
            let c_cp = cp[c.index()];
            for &g in &succ[c.index()] {
                let cand = c_cp.saturating_add(own_work[g.index()]);
                if cand > cp[g.index()] {
                    cp[g.index()] = cand;
                }
                let d = &mut out_deg[g.index()];
                *d = d.saturating_sub(1);
                if *d == 0 {
                    rev_q.push_back(g);
                }
            }
        }
        type ReadyItem = (u32, std::cmp::Reverse<usize>, FuncId);
        struct Sched {
            ready: std::collections::BinaryHeap<ReadyItem>,
            deps: Vec<u32>,
            remaining: usize,
            /// A worker panicked: the others stop instead of waiting for
            /// functions that will never become ready.
            aborted: bool,
        }
        /// Signals other workers to abort on panic so they don't deadlock on `cv`.
        struct AbortOnPanic<'a>(&'a Mutex<Sched>, &'a Condvar);
        impl Drop for AbortOnPanic<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
                    g.aborted = true;
                    self.1.notify_all();
                }
            }
        }
        let ready: std::collections::BinaryHeap<ReadyItem> = todo
            .iter()
            .copied()
            .filter(|f| deps[f.index()] == 0)
            .map(|f| (cp[f.index()], std::cmp::Reverse(f.index()), f))
            .collect();
        let sched = Mutex::new(Sched { ready, deps, remaining: todo.len(), aborted: false });
        let cv = Condvar::new();
        /// Functions a worker takes from the queue at once, at most.
        const MAX_BATCH: usize = 8;
        /// Approximate instruction budget per batch: heavy or critical-path
        /// functions run alone so their callers unblock immediately.
        const BATCH_WORK_BUDGET: u32 = 192;
        forge_ir::threads::run(threads, || {
            let mut batch: Vec<FuncId> = Vec::with_capacity(MAX_BATCH);
            let mut g = sched.lock().unwrap();
            loop {
                let found = loop {
                    if g.aborted {
                        break false;
                    }
                    if let Some((_, _, first)) = g.ready.pop() {
                        let max_n = ((g.ready.len() + 1) / threads).clamp(1, MAX_BATCH);
                        batch.push(first);
                        let mut work = own_work[first.index()];
                        while batch.len() < max_n && work < BATCH_WORK_BUDGET {
                            let Some((_, _, next)) = g.ready.pop() else { break };
                            work = work.saturating_add(own_work[next.index()]);
                            batch.push(next);
                        }
                        break true;
                    }
                    if g.remaining == 0 {
                        break false;
                    }
                    g = cv.wait(g).unwrap();
                };
                drop(g);
                if !found {
                    break;
                }
                {
                    let _abort = AbortOnPanic(&sched, &cv);
                    for &f in &batch {
                        process(f);
                    }
                }
                g = sched.lock().unwrap();
                g.remaining -= batch.len();
                let mut released = 0usize;
                for f in batch.drain(..) {
                    for &c in &rdeps[f.index()] {
                        g.deps[c.index()] -= 1;
                        if g.deps[c.index()] == 0 {
                            g.ready.push((cp[c.index()], std::cmp::Reverse(c.index()), c));
                            released += 1;
                        }
                    }
                }
                // Wake one waiter per extra released function, or all at completion.
                if g.remaining == 0 {
                    cv.notify_all();
                } else {
                    for _ in 1..released {
                        cv.notify_one();
                    }
                }
            }
        });
    }

    if let Some(c) = early_cache { c.publish(); }
    let mut lates: Vec<(FuncId, SmallVec<[FuncId; 2]>)> = Vec::new();
    let mut early_clean: Vec<crate::PassMask> = vec![0; nf];
    let mut deferred_wide = BitSet::new(nf);
    for (i, d) in done.into_iter().enumerate() {
        if let Some(d) = d.into_inner() {
            if !m.decls.ptr_32 && d.cold_return {
                m.decls.funcs[i].cold = true;
            }
            m.bodies[i] = Some(d.body);
            early_clean[i] = d.early_clean;
            if d.deferred_wide_slots {
                deferred_wide.insert(i);
            }
            if !d.late.is_empty() {
                lates.push((FuncId::new(i), d.late));
            }
        }
    }
    if !lates.is_empty() {
        let attrs = |fid: FuncId| Some(crate::fnattr::AttrView { table: &summaries, hidden: Some((&unordered, fid)) });
        for &(fid, _) in &lates {
            early_clean[fid.index()] = 0;
        }
        inline_late_calls(m, &lates, level, &attrs, max_threads);
    }
    remove_dead_functions_with_threads(m, max_threads);
    // Optional debug check: verify IR print/parse round-trip fidelity at mid-pipeline.
    if std::env::var_os("FORGE_IR_ROUNDTRIP_MID").is_some() {
        let decls = &m.decls;
        for (i, b) in m.bodies.iter_mut().enumerate() {
            let Some(f) = b else { continue };
            let mut text = String::new();
            forge_ir::print::write_function(&mut text, f, Some(decls), Some(FuncId::new(i))).unwrap();
            *f = forge_ir::parse::parse_function(&text, decls).unwrap_or_else(|e| panic!("{}: IR round trip: {e}", f.name));
        }
    }
    if let Some(hook) = after_inline {
        for b in m.bodies.iter_mut().flatten() {
            b.pre_opt = true;
        }
        hook(m);
        if stop_after_hook {
            return;
        }
        for b in m.bodies.iter_mut().flatten() {
            b.pre_opt = false;
        }
    }
    // One walk of the module, then only the bodies it changed: worth it at
    // O1 too (a `&dyn` helper's calls, a function pointer argument).
    if level >= OptLevel::O1 {
        let mut ipcp_touched = BitSet::new(nf);
        // The calls a known function pointer made direct, by caller.
        let mut direct: Vec<(FuncId, FuncId)> = Vec::new();
        crate::ipcp::propagate_constant_args_marked(m, &mut ipcp_touched, m.decls.whole_program, true, &mut direct);
        // Fold vtable loads in IPCP-touched bodies to expose devirtualized calls for late inlining.
        let decls = &m.decls;
        for i in ipcp_touched.iter() {
            early_clean[i] = 0;
            let (fid, Some(f)) = (FuncId::new(i), m.bodies[i].as_mut()) else { continue };
            if !f.layout_insts().any(|(_, x)| matches!(f.inst(x), InstData::CallIndirect { .. })) {
                continue;
            }
            let before: SmallVec<[FuncId; 8]> = direct_callees(f).collect();
            run_passes(&["instcombine"], f, &PassCtx { decls, level: crate::capped(level, f), attrs: None });
            for g in direct_callees(f) {
                if !before.contains(&g) && !direct.contains(&(fid, g)) {
                    direct.push((fid, g));
                }
            }
        }
        let mut lates: Vec<(FuncId, SmallVec<[FuncId; 2]>)> = Vec::new();
        direct.sort_unstable_by_key(|&(f, g)| (f.index(), g.index()));
        direct.dedup();
        for (f, g) in direct {
            if f == g {
                continue;
            }
            match lates.last_mut() {
                Some((last, gs)) if *last == f => gs.push(g),
                _ => lates.push((f, SmallVec::from_slice(&[g]))),
            }
        }
        if !lates.is_empty() {
            let attrs = |fid: FuncId| Some(crate::fnattr::AttrView { table: &summaries, hidden: Some((&unordered, fid)) });
            inline_late_calls(m, &lates, level, &attrs, max_threads);
        }
    }
    // Whole-program pre-late ICF collapses identical monomorphizations before argfacts/late passes.
    if m.decls.whole_program && level >= OptLevel::O2 && std::env::var_os("FORGE_NO_ICF").is_none() {
        if crate::options().const_merge {
            crate::merge_funcs::dedup_anon_data(m);
        }
        crate::merge_funcs::merge_direct_duplicates_pre_late_with_threads(m, max_threads);
    }
    // Calls are final: elide redundant bool masks, infer private-slot arg facts, and drop empty calls.
    if level >= OptLevel::O1 {
        let mut masks_gone = BitSet::new(nf);
        crate::boolmask::run(m, &mut masks_gone);
        for i in masks_gone.iter() {
            early_clean[i] = 0;
        }
    }
    if level >= OptLevel::O1 {
        let t0 = Instant::now();
        crate::argfacts::run(m);
        crate::ARGFACTS_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    if level >= OptLevel::O1 {
        for i in elide_empty_calls(m).iter() {
            early_clean[i] = 0;
        }
    }
    // Phase 2: solve whole-module summaries (including recursive SCCs) and run the late pipeline.
    let (_, late) = crate::pipeline_indices_sized(level, size);
    let decls = &m.decls;
    let t0 = Instant::now();
    let solved = crate::fnattr::solve_module(&m.bodies, decls);
    crate::FNATTR_NANOS[1].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let has_useful_summary = |s: &crate::fnattr::Summaries, id: FuncId| {
        s.get(id) != s.abi_only(id) || (decls.unwind && s.nounwind(id))
    };
    let mut attr_changed = BitSet::new(nf);
    for i in 0..nf {
        let id = FuncId::new(i);
        let changed = if unordered.contains(i) {
            solved.as_ref().is_some_and(|s2| has_useful_summary(s2, id))
        } else {
            solved.as_ref().is_some_and(|s2| {
                summaries.get(id) != s2.get(id) || (decls.unwind && summaries.nounwind(id) != s2.nounwind(id))
            })
        };
        if changed {
            attr_changed.insert(i);
        }
    }
    let summaries = solved.unwrap_or(summaries);
    // Collect tiny callees and (under whole-program x86-64 O3 PGO) single-site hot helpers.
    let tiny = if level >= OptLevel::O1 { tiny_callees(m) } else { Vec::new() };
    let any_tiny = tiny.iter().any(|t| t.is_some());
    let automatic_hot = level == OptLevel::O3
        && size == 0
        && m.decls.whole_program
        && m.decls.target_arch() == Some(TargetArch::X86_64)
        && m.bodies.iter().flatten().any(crate::pgo::has_hot_pgo);
    let (late_snapshot, late_owners, late_cutoff) = if automatic_hot {
        let (hot, _) = compute_pgo_cutoffs(m);
        let (snapshot, owners) = single_hot_snapshot(m, 2000, hot);
        (snapshot, owners, hot)
    } else {
        (Vec::new(), Vec::new(), u64::MAX)
    };
    let cache = forge_ir::body_cache::FunctionCache::open(m, "bodies", || ("bodies-v2", level as u8 | size << 4));
    let mut bodies: Vec<(FuncId, &mut Function)> = m.bodies.iter_mut().enumerate().filter_map(|(i, b)| b.as_mut().map(|b| (FuncId::new(i), b))).collect();
    let total: usize = bodies.iter().map(|(_, b)| b.insts.len()).sum();
    let threads = pipeline_threads(bodies.len(), total, max_threads);
    // Every summary is final now.
    let attrs = Some(crate::fnattr::AttrView { table: &summaries, hidden: None });
    let cx = PassCtx { decls, level, attrs };
    let attrs_mask = crate::attrs_pass_mask();
    let finish = |fid: FuncId, f: &mut Function| {
        let mut clean = early_clean[fid.index()];
        let lv = crate::capped(level, f);
        let fsize = crate::effective_size_level(level, size, lv, f);
        let (ran_tiny, inlined_simd_leaf) = if any_tiny {
            inline_tiny(f, fid, decls, &tiny)
        } else {
            (false, false)
        };
        let needs_wide_sroa = lv >= OptLevel::O1 && deferred_wide.contains(fid.index()) && !f.slots.is_empty();
        if ran_tiny || needs_wide_sroa {
            let cleanup = if needs_wide_sroa || (inlined_simd_leaf && !f.slots.is_empty()) {
                LATE_CLEANUP
            } else {
                TINY_CLEANUP
            };
            run_passes(cleanup, f, &PassCtx { level: lv, ..cx });
            clean = 0;
        }
        if !late_snapshot.is_empty()
            && lv == OptLevel::O3
            && fsize == 0
            && crate::pgo::has_hot_pgo(f)
            && inline_hot_snapshot(f, fid, decls, late_cutoff, &late_snapshot, &late_owners)
        {
            run_passes(LATE_CLEANUP, f, &PassCtx { level: lv, ..cx });
            clean = 0;
        }
        // Invalidate summary-reading passes in `clean` when any callee's summary improved.
        if clean & attrs_mask != 0
            && direct_callees(f).any(|g| attr_changed.contains(g.index()) || (g == fid && has_useful_summary(&summaries, fid)))
        {
            clean &= !attrs_mask;
        }
        let use_cache = f.pgo_entry_count.is_none() && f.pgo_block_counts.is_empty();
        let facts = |g: FuncId| (summaries.get(g).map_or(0, |s| s.encode()), summaries.nounwind(g));
        let key = if use_cache { cache.as_ref().and_then(|c| c.key_with_state(fid, f, decls, clean, Some(&facts))) } else { None };
        if let (Some(c), Some(k)) = (&cache, &key)
            && let Some(saved) = c.restore_function(k) {
            *f = saved;
            return;
        }
        let run = |f: &mut Function| {
            if lv != level || fsize != size {
                let (_, late) = crate::pipeline_indices_sized(lv, fsize);
                crate::run_pass_indices_with_clean(late.iter().copied(), f, &PassCtx { level: lv, ..cx }, clean);
            } else {
                crate::run_pass_indices_with_clean(late.iter().copied(), f, &cx, clean);
            }
        };
        match &key {
            Some(k) => {
                // A summary read outside the key's functions is one it does
                // not cover: the result is not recorded.
                let ((), queried) = k.track(|| crate::fnattr::track_queries(|| run(f)));
                if queried.into_iter().any(|g| !k.covers(Symbol::Func(g))) {
                    k.escape();
                }
            }
            None => run(f),
        }
        if let (Some(c), Some(k)) = (&cache, &key) {
            c.record_function(k, f);
        }
    };
    if threads <= 1 {
        for (fid, b) in bodies {
            finish(fid, b);
        }
    } else {
        // Largest first for load balance; workers pull from a shared index.
        bodies.sort_by_key(|(_, b)| std::cmp::Reverse(b.insts.len()));
        let slots: Vec<Mutex<Option<(FuncId, &mut Function)>>> = bodies.into_iter().map(|b| Mutex::new(Some(b))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        forge_ir::threads::run(threads, || {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(slot) = slots.get(i) else { break };
                let (fid, f) = slot.lock().unwrap().take().unwrap();
                finish(fid, f);
            }
        });
    }
    if let Some(c) = cache {
        c.publish();
    }
    if any_tiny || !late_snapshot.is_empty() {
        remove_dead_functions_with_threads(m, max_threads);
    }
}

/// Cost slack above call overhead for [`inline_tiny`] at any site count, plus limits when the callee vanishes.
const TINY_SLACK: usize = 2;
const TINY_MAX: usize = 24;
const TINY_FUNCTION: usize = 24;
/// Max nesting depth for [`inline_tiny`].
const TINY_DEPTH: u8 = 4;
/// Minimal cleanup after [`inline_tiny`] (the late pipeline runs immediately after).
const TINY_CLEANUP: &[&str] = &["cfg_simplify"];

/// Callees costing about as much as their call (plus SIMD feature leaves) to inline before the late phase.
fn tiny_callees(m: &Module) -> Vec<Option<(Function, bool)>> {
    let nf = m.decls.funcs.len();
    // Direct call sites; `u32::MAX` for a function whose address is taken
    // (it stays, whatever happens to its calls).
    let mut sites = vec![0u32; nf];
    for b in m.bodies.iter().flatten() {
        for (_, i) in b.layout_insts() {
            match b.inst(i) {
                InstData::Call { callee, .. } => sites[callee.index()] = sites[callee.index()].saturating_add(1),
                InstData::SymbolAddr { sym: Symbol::Func(g), .. } => sites[g.index()] = u32::MAX,
                _ => {}
            }
        }
    }
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(g) = r.target {
                sites[g.index()] = u32::MAX;
            }
        }
    }
    m.bodies
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let b = b.as_ref()?;
            let d = &m.decls.funcs[i];
            let entry = b.entry_block()?;
            if d.inline == InlineHint::Never || d.linkage == Linkage::Weak || b.sig.variadic_from.is_some() || b.sig != d.sig {
                return None;
            }
            // A call of these marks its block as cold.
            if d.cold || d.noreturn {
                return None;
            }
            let inst_count = code_insts(b);
            let max_insts = if d.target_features.is_some() { 2 * FEATURE_LEAF_MAX } else { 2 * TINY_MAX };
            // Nothing larger is ever looked at.
            if b.layout.len() > 4 || inst_count > max_insts {
                return None;
            }
            if direct_callees(b).any(|g| g.index() == i) {
                return None;
            }
            let call = 2 + b.block_params(entry).len() / 2;
            let cost = callee_cost(b, &m.decls, 0, &[]);
            let vanishes = sites[i] != u32::MAX;
            let feature_leaf = d.target_features.is_some()
                && cost <= FEATURE_LEAF_MAX
                && !crate::util::may_have_loops(b)
                && calls_only_backend_intrinsics(b, &m.decls)
                && has_simd_or_intrinsic(b, &m.decls);
            let fits = feature_leaf
                || (inst_count <= 2 * TINY_MAX
                    && (cost <= call + TINY_SLACK
                        || (vanishes && cost <= TINY_MAX && (cost - call) * sites[i] as usize <= cost + TINY_FUNCTION)));
            fits.then(|| (b.clone(), feature_leaf))
        })
        .collect()
}

/// Inlines every call of a [`tiny_callees`] body in `f`. Returns `(changed,
/// inlined_simd_feature_leaf)`.
fn inline_tiny(f: &mut Function, fid: FuncId, decls: &ModuleDecls, tiny: &[Option<(Function, bool)>]) -> (bool, bool) {
    let skip_cold = crate::pgo::has_hot_pgo(f);
    let caller_decl = decls.func(fid);
    let has_simd_leaf = direct_callees(f).any(|g| {
        g != fid
            && tiny
                .get(g.index())
                .and_then(|t| t.as_ref())
                .is_some_and(|(b, is_simd)| *is_simd && target_features_compatible(caller_decl, f, decls.func(g), b, decls))
    });
    let changed = inline_calls_of(f, fid, decls, TINY_DEPTH, skip_cold, false, None, None, &|g, _| {
        if g != fid { tiny.get(g.index()).and_then(|t| t.as_ref()).map(|(b, _)| b) } else { None }
    });
    (changed, changed && has_simd_leaf)
}

/// Whether the automatic hot round may take `body`, the body of `g` of
/// inlining cost `cost`: eligible, profiled, neither cold nor self-recursive,
/// within `limit`.
fn hot_body_ok(g: FuncId, body: &Function, cost: usize, limit: usize, decls: &ModuleDecls) -> bool {
    let d = decls.func(g);
    cost <= limit
        && inline_body_eligible(d, body)
        && !d.cold
        && !d.noreturn
        && !d.drop_glue
        && crate::pgo::has_hot_pgo(body)
        && !direct_callees(body).any(|c| c == g)
}

/// Snapshot single-site local non-address-taken callees invoked at a hot block (`>= 4x` caller entry).
fn single_hot_snapshot(m: &Module, limit: usize, cutoff: u64) -> (Vec<Option<Function>>, Vec<Option<FuncId>>) {
    let nf = m.decls.funcs.len();
    let mut sites = vec![0u32; nf];
    let mut owners = vec![None; nf];
    for (i, b) in m.bodies.iter().enumerate() {
        let Some(f) = b else { continue };
        let entry = f.pgo_entry_count.filter(|&c| c > 0 && c != crate::pgo::PGO_COUNT_UNKNOWN);
        for (block, inst) in f.layout_insts() {
            match *f.inst(inst) {
                InstData::Call { callee, .. } => {
                    let k = callee.index();
                    sites[k] = sites[k].saturating_add(1);
                    if k != i && f.opt_size == OptSize::None
                        && let Some(entry) = entry
                        && let Some(&count) = f.pgo_block_counts.get(block.index())
                        && count != crate::pgo::PGO_COUNT_UNKNOWN
                        && count >= cutoff
                        && count >= entry.saturating_mul(4)
                    {
                        owners[k] = Some(FuncId::new(i));
                    }
                }
                InstData::SymbolAddr { sym: Symbol::Func(g), .. } => sites[g.index()] = u32::MAX,
                _ => {}
            }
        }
    }
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(g) = r.target {
                sites[g.index()] = u32::MAX;
            }
        }
    }
    let snapshot: Vec<_> = m.bodies.iter().enumerate().map(|(i, b)| {
        if sites[i] != 1 || owners[i].is_none() || m.decls.funcs[i].linkage != Linkage::Local {
            return None;
        }
        let b = b.as_ref()?;
        hot_body_ok(FuncId::new(i), b, callee_cost(b, &m.decls, 0, &[]), limit, &m.decls).then(|| b.clone())
    }).collect();
    if snapshot.iter().any(Option::is_some) { (snapshot, owners) } else { (Vec::new(), Vec::new()) }
}

/// Inline snapshot callees only into their original single-site owner (never newly exposed duplicates).
fn inline_hot_snapshot(
    f: &mut Function, fid: FuncId, decls: &ModuleDecls, cutoff: u64,
    snapshot: &[Option<Function>], owners: &[Option<FuncId>],
) -> bool {
    let mut seen = FxHashSet::default();
    let mut repeated = FxHashSet::default();
    for g in direct_callees(f) {
        if owners.get(g.index()) == Some(&Some(fid)) && !seen.insert(g) {
            repeated.insert(g);
        }
    }
    inline_calls_of(f, fid, decls, 0, true, false, Some(MAX_CALLER_SIZE), Some(cutoff), &|g, _| {
        if g != fid && owners.get(g.index()) == Some(&Some(fid)) && !repeated.contains(&g) {
            snapshot.get(g.index()).and_then(Option::as_ref)
        } else { None }
    })
}

/// Cost limits (outside / inside loops) and cleanup for [`inline_late_calls`].
const LATE_THRESHOLD: usize = 30;
const LATE_LOOP_THRESHOLD: usize = 60;
const LATE_CLEANUP: &[&str] = &["cfg_simplify", "sroa", "instcombine", "cse", "dce", "cfg_simplify"];

/// Inline small direct calls newly exposed by devirtualization/IPCP after stage 1,
/// reading from an immutable snapshot before applying [`LATE_CLEANUP`].
fn inline_late_calls<'a>(
    m: &mut Module,
    lates: &[(FuncId, SmallVec<[FuncId; 2]>)],
    level: OptLevel,
    attrs: &(dyn Fn(FuncId) -> Option<crate::fnattr::AttrView<'a>> + Sync),
    max_threads: usize,
) {
    #[derive(Copy, Clone, PartialEq, Eq)]
    enum LateScope {
        Never,
        LoopOnly,
        Any,
    }
    struct LateBody {
        body: Function,
        o1: LateScope,
        o2: LateScope,
    }
    // By callee: its body and per-level eligibility (`o1` vs `o2+`).
    let mut bodies: FxHashMap<FuncId, LateBody> = FxHashMap::default();
    for &g in lates.iter().flat_map(|(_, gs)| gs.iter()) {
        if bodies.contains_key(&g) {
            continue;
        }
        let d = m.decls.func(g);
        let Some(b) = m.bodies[g.index()].as_ref() else { continue };
        if !matches!(d.linkage, Linkage::Local | Linkage::Hidden)
            || d.inline == InlineHint::Never
            || d.cold
            || d.noreturn
            || b.sig.variadic_from.is_some()
            || b.sig != d.sig
            || b.entry_block().is_none()
        {
            continue;
        }
        if direct_callees(b).any(|c| c == g) {
            continue;
        }
        let hint = if d.inline == InlineHint::Hint { 2 } else { 1 };
        let cost = inline_cost(b);
        // (The bodies that cost what their call does are left to
        // `inline_tiny`, which needs no cleanup after them.)
        let call = 2 + b.block_params(b.entry_block().unwrap()).len() / 2;
        let pred_path = if cost > call + TINY_SLACK { predicate_path_cost(b) } else { None };

        let o2 = if d.inline == InlineHint::Always || (cost > call + TINY_SLACK && cost <= hint * LATE_THRESHOLD) {
            LateScope::Any
        } else if cost > call + TINY_SLACK
            && (cost <= hint * LATE_LOOP_THRESHOLD
                || (cost <= 8 * LATE_LOOP_THRESHOLD && pred_path.is_some_and(|path| path <= hint * LATE_LOOP_THRESHOLD)))
        {
            LateScope::LoopOnly
        } else {
            LateScope::Never
        };

        // Match first-round O1 limits (without double-multiplying O1_HINT_THRESHOLD by `hint`).
        let o1_base = if d.inline == InlineHint::Hint {
            O1_HINT_THRESHOLD
        } else if direct_callees(b).next().is_none() && b.slots.is_empty() && !crate::util::may_have_loops(b) {
            O1_LEAF_THRESHOLD
        } else {
            O1_THRESHOLD
        };
        let o1_loop = o1_base + o1_base / 4;
        let o1 = if d.inline == InlineHint::Always || (cost > call + TINY_SLACK && cost <= o1_base) {
            LateScope::Any
        } else if cost > call + TINY_SLACK
            && (cost <= o1_loop || (cost <= 8 * o1_loop && pred_path.is_some_and(|path| path <= o1_loop)))
        {
            LateScope::LoopOnly
        } else {
            LateScope::Never
        };

        if o1 != LateScope::Never || o2 != LateScope::Never {
            bodies.insert(g, LateBody { body: b.clone(), o1, o2 });
        }
    }
    if bodies.is_empty() {
        return;
    }
    let decls = &m.decls;
    let by_caller: FxHashMap<FuncId, &[FuncId]> = lates.iter().map(|(f, gs)| (*f, &gs[..])).collect();
    let work: Vec<(FuncId, &[FuncId], &mut Function)> = m
        .bodies
        .iter_mut()
        .enumerate()
        .filter_map(|(i, b)| {
            let (fid, f) = (FuncId::new(i), b.as_mut()?);
            let gs = *by_caller.get(&fid)?;
            let lv = crate::capped(level, f);
            let caller_decl = decls.func(fid);
            let any = direct_callees(f).any(|g| {
                g != fid
                    && gs.contains(&g)
                    && bodies.get(&g).is_some_and(|lb| {
                        let scope = if lv == OptLevel::O1 { lb.o1 } else { lb.o2 };
                        scope != LateScope::Never
                            && target_features_compatible(caller_decl, f, decls.func(g), &lb.body, decls)
                    })
            });
            any.then_some((fid, gs, f))
        })
        .collect();
    let one = |(fid, gs, f): (FuncId, &[FuncId], &mut Function)| {
        let lv = crate::capped(level, f);
        let body_of = |g: FuncId, looped: bool| {
            if g != fid && gs.contains(&g) {
                bodies.get(&g).and_then(|lb| {
                    let scope = if lv == OptLevel::O1 { lb.o1 } else { lb.o2 };
                    match scope {
                        LateScope::Any => Some(&lb.body),
                        LateScope::LoopOnly if looped => Some(&lb.body),
                        _ => None,
                    }
                })
            } else {
                None
            }
        };
        let max_caller_size = (lv == OptLevel::O1).then_some(O1_MAX_CALLER_SIZE);
        if inline_calls_of(f, fid, decls, 0, true, true, max_caller_size, None, &body_of) {
            run_passes(LATE_CLEANUP, f, &PassCtx { decls, level: lv, attrs: attrs(fid) });
        }
    };
    let threads = max_threads.min(work.len() / 8 + 1);
    if threads <= 1 {
        work.into_iter().for_each(one);
    } else {
        let slots: Vec<_> = work.into_iter().map(|w| Mutex::new(Some(w))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        forge_ir::threads::run(threads, || {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(slot) = slots.get(i) else { break };
                one(slot.lock().unwrap().take().unwrap());
            }
        });
    }
}

/// Under MSVC EH, refuse inlining a catching body into cleanup code (no nested catch funclets).
fn catches_in_pad(f: &Function, b: Block, body: &Function, decls: &ModuleDecls) -> bool {
    decls.msvc_eh && forge_ir::unwind::catches(body) && forge_ir::unwind::cleanup_blocks(f).get(b.index()).copied().unwrap_or(false)
}

/// True if code reachable from `pad` reads its `landingpad` exception value (conservative if absent).
fn reads_exception(f: &Function, pad: Block) -> bool {
    let Some(e) = f.block_insts(pad).iter().find(|&&i| matches!(*f.inst(i), InstData::LandingPad)).map(|&i| f.first_result(i)) else {
        return true;
    };
    // Every use of `e` (or a block parameter it flows into) is dominated by its
    // definition, so it must be reachable from `pad`.
    let mut reach = Vec::new();
    let mut seen = FxHashSet::default();
    let mut stack = vec![pad];
    while let Some(b) = stack.pop() {
        if seen.insert(b) {
            reach.push(b);
            stack.extend(f.successors(b));
        }
    }
    let mut held = vec![e];
    let mut k = 0;
    while k < held.len() {
        let v = held[k];
        k += 1;
        for &b in &reach {
            for &i in f.block_insts(b) {
                let mut args: SmallVec<[Value; 4]> = SmallVec::new();
                f.for_each_arg(i, |a| args.push(f.resolve(a)));
                f.for_each_dest(i, |d| {
                    for (&p, &a) in f.block_params(d.block).iter().zip(f.list(d.args)) {
                        let a = f.resolve(a);
                        if let Some(j) = args.iter().position(|&x| x == a) {
                            args.swap_remove(j);
                        }
                        if a == v && !held.contains(&p) {
                            held.push(p);
                        }
                    }
                });
                if args.contains(&v) {
                    return true;
                }
            }
        }
    }
    false
}

fn is_resume(f: &Function, decls: &ModuleDecls, inst: Inst) -> bool {
    matches!(*f.inst(inst), InstData::Call { callee, .. } if decls.func(callee).name == "_Unwind_Resume")
}

fn normal_successors(f: &Function, b: Block) -> SmallVec<[Block; 2]> {
    match f.terminator(b).map(|t| *f.inst(t)) {
        Some(InstData::Invoke { normal, .. }) => smallvec::smallvec![normal.block],
        _ => f.successors(b),
    }
}

/// Returns `pad`'s reachable dead-end region if the catch handler cannot continue
/// (no return, invoke, resume, or nested landingpad); mirrors `wineh::handler_continues`.
fn handler_region_if_not_continuing(f: &Function, decls: &ModuleDecls, pad: Block) -> Option<FxHashSet<Block>> {
    let mut seen = FxHashSet::default();
    let mut stack = vec![pad];
    while let Some(b) = stack.pop() {
        if !seen.insert(b) {
            continue;
        }
        // Every reachable block must be a terminating dead end so sibling unwind edges don't form a continuing join.
        if f.terminator(b).is_none()
            || f.block_insts(b).iter().any(|&i| {
                matches!(*f.inst(i), InstData::Return { .. } | InstData::Invoke { .. })
                    || (b != pad && matches!(*f.inst(i), InstData::LandingPad))
                    || is_resume(f, decls, i)
            })
        {
            return None;
        }
        stack.extend(f.successors(b));
    }
    Some(seen)
}

/// Per-function cache for MSVC terminate-pad checks during inlining.
#[derive(Default)]
struct TerminatePadCache {
    pads: FxHashMap<Block, Option<Vec<Block>>>,
    /// Blocks in the normal-reachable region of any cached terminate pad;
    /// inlining into one of them invalidates the cache.
    watched: FxHashSet<Block>,
    /// Committed terminate-pad handler regions (further inlining into them is refused).
    committed: FxHashSet<Block>,
}

impl TerminatePadCache {
    /// Seeds `committed` with the handler region of any terminate pad already
    /// targeted by a non-resume catching invoke in cleanup code (e.g. left by
    /// an earlier inlining pass before `inline_tiny`).
    fn for_function(f: &Function, decls: &ModuleDecls) -> Self {
        let mut cache = Self::default();
        if !decls.msvc_eh || !f.has_invoke() {
            return cache;
        }
        let mut cleanup = FxHashSet::default();
        let mut stack: Vec<Block> = f
            .layout
            .iter()
            .filter_map(|&b| match f.terminator(b).map(|t| *f.inst(t)) {
                Some(InstData::Invoke { unwind, catch: false, .. }) => Some(unwind.block),
                _ => None,
            })
            .collect();
        while let Some(b) = stack.pop() {
            if cleanup.insert(b) {
                stack.extend(normal_successors(f, b));
            }
        }
        for &b in &cleanup {
            let Some(t) = f.terminator(b) else { continue };
            let InstData::Invoke { unwind, catch: true, .. } = *f.inst(t) else { continue };
            if f.invoking_call(b).is_some_and(|c| is_resume(f, decls, c)) {
                continue;
            }
            if let Some(region) = handler_region_if_not_continuing(f, decls, unwind.block) {
                cache.committed.extend(region);
            }
        }
        cache
    }

    fn is_committed(&self, b: Block) -> bool {
        self.committed.contains(&b)
    }

    fn on_inline(&mut self, b: Block) {
        if !self.watched.is_empty() && self.watched.contains(&b) {
            self.pads.clear();
            self.watched.clear();
        }
    }

    /// With MSVC C++ EH, is `pad` a terminate pad (`catch (...)` that neither
    /// reads the exception nor can continue)? Matches `forge_codegen::wineh`.
    fn is_terminate_pad(&mut self, f: &Function, decls: &ModuleDecls, pad: Block) -> bool {
        if let Some(entry) = self.pads.get(&pad) {
            return entry.is_some();
        }
        let region = handler_region_if_not_continuing(f, decls, pad)
            .filter(|_| !reads_exception(f, pad))
            .map(|seen| {
                self.watched.extend(seen.iter().copied());
                seen.into_iter().collect::<Vec<_>>()
            });
        let res = region.is_some();
        self.pads.insert(pad, region);
        res
    }

    fn commit(&mut self, pad: Block) {
        if let Some(Some(region)) = self.pads.get(&pad) {
            self.committed.extend(region.iter().copied());
        }
    }
}

/// Inline eligible calls in `f` returned by `body_of` (up to `max_depth`), respecting cold/count/size guards.
#[allow(clippy::too_many_arguments)]
fn inline_calls_of<'a>(
    f: &mut Function,
    fid: FuncId,
    decls: &ModuleDecls,
    max_depth: u8,
    skip_cold: bool,
    loops: bool,
    max_caller_size: Option<usize>,
    min_count: Option<u64>,
    body_of: &dyn Fn(FuncId, bool) -> Option<&'a Function>,
) -> bool {
    let caller_decl = decls.func(fid);
    let takes = |f: &Function, g: FuncId, body: &Function| {
        let d = decls.func(g);
        inline_body_eligible(d, body) && target_features_compatible(caller_decl, f, d, body, decls)
    };
    if !direct_callees(f).any(|g| body_of(g, loops).is_some_and(|body| takes(f, g, body))) {
        return false;
    }
    let mut caller_size = max_caller_size.map(|_| inline_cost(f)).unwrap_or(0);
    // Which blocks are in a loop of `f`, when the caller asks (`loops`).
    let mut in_loop: Vec<bool> = if loops && crate::util::may_have_loops(f) {
        let ana = crate::util::analyses_loops(f);
        (0..f.blocks.len()).map(|b| ana.li().loop_depth(Block::new(b)) > 0).collect()
    } else {
        Vec::new()
    };
    let mut after: FxHashMap<Block, SmallVec<[Block; 4]>> = FxHashMap::default();
    let mut terminate_pads = TerminatePadCache::for_function(f, decls);
    let mut work: Vec<(Block, u8)> = f.layout.iter().rev().map(|&b| (b, 0)).collect();
    let mut count = 0usize;
    while let Some((b, depth)) = work.pop() {
        if max_caller_size.is_some_and(|limit| caller_size >= limit) {
            break;
        }
        if terminate_pads.is_committed(b) {
            continue;
        }
        if skip_cold
            && (is_cold_block(f, b, decls)
                || f.pgo_entry_count == Some(0)
                || (crate::pgo::has_hot_pgo(f)
                    && f.pgo_block_counts
                        .get(b.index())
                        .copied()
                        .unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN)
                        == 0))
        {
            continue;
        }
        if let Some(min) = min_count {
            let c = f.pgo_block_counts.get(b.index()).copied().unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN);
            if c == crate::pgo::PGO_COUNT_UNKNOWN || c < min {
                continue;
            }
        }
        let looped = in_loop.get(b.index()).copied().unwrap_or(false);
        let pick = f.block_insts(b).iter().enumerate().find_map(|(pos, &i)| match *f.inst(i) {
            InstData::Call { callee, args } => {
                body_of(callee, looped)
                    .filter(|body| {
                        takes(f, callee, body)
                            && call_matches_signature(f, i, args, &body.sig)
                            && !catches_in_pad(f, b, body, decls)
                    })
                    .map(|body| (pos, i, body))
            }
            _ => None,
        });
        let Some((pos, call, body)) = pick else { continue };
        let body_cost = if max_caller_size.is_some() { inline_cost(body) } else { 0 };
        let (mut blocks, cont) = inline_call_ex(f, b, pos, call, body, None, Some(decls), Some(&mut terminate_pads));
        if max_caller_size.is_some() {
            caller_size = caller_size.saturating_add(body_cost);
        }
        if !in_loop.is_empty() {
            // The body runs as often as its call did.
            in_loop.resize(f.blocks.len(), looped);
        }
        work.push((cont, depth));
        if depth < max_depth {
            work.extend(blocks.iter().rev().map(|&nb| (nb, depth + 1)));
        }
        blocks.push(cont);
        after.entry(b).or_default().extend(blocks);
        count += 1;
        if count > 10_000 {
            break;
        }
    }
    if count == 0 {
        return false;
    }
    // Inlined blocks follow their call site.
    let mut layout = Vec::with_capacity(f.blocks.len());
    let mut stack: Vec<Block> = Vec::new();
    for &b in f.layout.iter() {
        stack.push(b);
        while let Some(x) = stack.pop() {
            layout.push(x);
            if let Some(list) = after.get(&x) {
                stack.extend(list.iter().rev().copied());
            }
        }
    }
    f.layout = layout;
    if decls.unwind {
        forge_ir::unwind::split_unwind_edges(f);
    }
    true
}

/// O0 always-inliner: inlines non-recursive `#[inline(always)]` callees bottom-up
/// and removes unreferenced inlined local bodies. Returns whether any call was inlined.
pub fn inline_always(m: &mut Module) -> bool {
    let nf = m.decls.funcs.len();
    m.bodies.resize_with(nf, || None);
    let always: Vec<bool> = (0..nf)
        .map(|i| {
            let d = &m.decls.funcs[i];
            d.inline == InlineHint::Always && m.bodies[i].as_ref().is_some_and(|b| inline_body_eligible(d, b))
        })
        .collect();
    if !always.contains(&true) {
        return false;
    }
    let succ: Vec<Vec<FuncId>> = (0..nf)
        .map(|i| match &m.bodies[i] {
            Some(b) if always[i] => {
                let mut s: Vec<FuncId> = direct_callees(b).filter(|g| always[g.index()]).collect();
                s.sort_unstable();
                s.dedup();
                s
            }
            _ => Vec::new(),
        })
        .collect();
    let family = sccs(nf, &succ);
    let mut family_size = vec![0u32; nf];
    for &c in &family {
        family_size[c as usize] += 1;
    }
    let target: Vec<bool> = (0..nf)
        .map(|i| always[i] && family_size[family[i] as usize] == 1 && !succ[i].contains(&FuncId::new(i)))
        .collect();
    // Callees before their callers.
    let mut order: Vec<usize> = Vec::new();
    let mut seen = vec![false; nf];
    for root in (0..nf).filter(|&i| target[i]) {
        if seen[root] {
            continue;
        }
        seen[root] = true;
        let mut stack = vec![(root, 0usize)];
        while let Some((f, k)) = stack.pop() {
            if let Some(&g) = succ[f].get(k) {
                stack.push((f, k + 1));
                if target[g.index()] && !seen[g.index()] {
                    seen[g.index()] = true;
                    stack.push((g.index(), 0));
                }
            } else {
                order.push(f);
            }
        }
    }
    order.extend((0..nf).filter(|&i| !target[i] && m.bodies[i].is_some()));
    let mut inlined = false;
    for i in order {
        let Some(mut f) = m.bodies[i].take() else { continue };
        let bodies = &m.bodies;
        if inline_calls_of(&mut f, FuncId::new(i), &m.decls, 0, false, false, None, None, &|g, _| {
            if target[g.index()] { bodies[g.index()].as_ref() } else { None }
        }) {
            // Unoptimized code keeps every variable in a place of its own,
            // as without inlining (rustc gives `-O0` no lifetime markers).
            crate::util::drop_lifetimes_where(&mut f, |_| true);
            // MSVC EH: chain promoted catch-handler `_Unwind_Resume`s into jumps even at O0.
            if m.decls.msvc_eh && m.decls.unwind {
                let cx = PassCtx { decls: &m.decls, level: OptLevel::O0, attrs: None };
                crate::cfg_simplify::chain_resumes(&mut f, &cx);
            }
            inlined = true;
        }
        m.bodies[i] = Some(f);
    }
    if inlined {
        remove_inlined_bodies(m, &target);
    }
    inlined
}

/// Drops bodies of `inlined` local functions with no remaining references (keeping
/// non-local, personality, data-reloc, and still-referenced bodies; leaves other items intact).
fn remove_inlined_bodies(m: &mut Module, inlined: &[bool]) {
    let nf = m.decls.funcs.len();
    let mut live = BitSet::new(nf);
    let mut work: Vec<usize> = Vec::new();
    let mut keep = |g: FuncId, work: &mut Vec<usize>| {
        if inlined[g.index()] && live.insert(g.index()) {
            work.push(g.index());
        }
    };
    let references = |f: &Function, work: &mut Vec<usize>, keep: &mut dyn FnMut(FuncId, &mut Vec<usize>)| {
        for (_, inst) in f.layout_insts() {
            if let InstData::Call { callee: g, .. } | InstData::SymbolAddr { sym: Symbol::Func(g), .. } = *f.inst(inst) {
                keep(g, work);
            }
        }
    };
    for (i, d) in m.decls.funcs.iter().enumerate() {
        if d.linkage != Linkage::Local {
            keep(FuncId::new(i), &mut work);
        }
    }
    if let Some(p) = m.decls.personality.or_else(|| m.decls.func_by_name("rust_eh_personality")) {
        keep(p, &mut work);
    }
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(g) = r.target {
                keep(g, &mut work);
            }
        }
    }
    for (i, f) in m.bodies.iter().enumerate() {
        if let Some(f) = f
            && !inlined[i]
        {
            references(f, &mut work, &mut keep);
        }
    }
    while let Some(i) = work.pop() {
        if let Some(f) = &m.bodies[i] {
            references(f, &mut work, &mut keep);
        }
    }
    let dead: Vec<Function> = (0..m.bodies.len()).filter(|&i| inlined[i] && !live.contains(i)).filter_map(|i| m.bodies[i].take()).collect();
    free_later(dead);
}

/// The bottom-up worker has finished inlining. Its early passes read the
/// resulting IR, declarations, and the summaries visible to this caller.
/// Recheck the summaries actually queried by the previous evaluation.
fn run_early(body: &mut Function, fid: FuncId, cx: &PassCtx, size: u8, cache: Option<&forge_ir::body_cache::FunctionCache>) -> crate::PassMask {
    let (early, _) = crate::pipeline_indices_sized(cx.level, size);
    let run = |f: &mut Function| crate::run_pass_indices_with_clean(early.iter().copied(), f, cx, 0);
    if body.pgo_entry_count.is_some() || !body.pgo_block_counts.is_empty() {
        return run(body);
    }
    let Some((cache, key)) = cache.and_then(|c| c.key(fid, body, cx.decls).map(|key| (c, key))) else {
        return run(body);
    };
    let facts = |id| {
        cx.attrs.map_or((0u128, false), |a| (a.get(id).map_or(0, |s| s.encode()), a.nounwind(id)))
    };
    // The summaries the passes read, by position in the key (the IDs of
    // the functions are not the key's), as they were then.
    type Queries = Vec<(u32, (u128, bool))>;
    // The late pipeline skips passes known clean when the early pipeline
    // finished. Reconstructing only a subset can rerun a pass and change
    // instruction order on an otherwise identical rebuild.
    if let Some(((queries, clean), saved)) = cache.restore_with_function::<(Queries, crate::PassMask)>(&key)
        && clean.leading_zeros() as usize >= crate::PassMask::BITS as usize - crate::PASSES.len()
        && queries.iter().all(|&(position, before)| matches!(key.symbol(position), Some(Symbol::Func(id)) if facts(id) == before)) {
        *body = saved;
        return clean;
    }
    let (clean, ids) = key.track(|| crate::fnattr::track_queries(|| run(body)));
    let mut queries: Queries = Vec::with_capacity(ids.len());
    for id in ids {
        match key.position(Symbol::Func(id)) {
            Some(position) => queries.push((position, facts(id))),
            // A summary of a function the key does not cover.
            None => key.escape(),
        }
    }
    queries.sort_unstable_by_key(|&(position, _)| position);
    cache.record_with_function(&key, &(queries, clean), body);
    clean
}

/// `call_indirect` of `symbol_addr @f` with a matching signature becomes a
/// direct call (so it can be inlined).
pub fn devirtualize(f: &mut Function, decls: &ModuleDecls) {
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for k in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            if let InstData::CallIndirect { sig, callee, args } = *f.inst(i)
                && let Some(&InstData::SymbolAddr { sym: Symbol::Func(g), offset: 0 }) = f.value_inst_data(callee)
                && g.index() < decls.funcs.len()
                && decls.func(g).sig == f.sigs[sig.index()]
            {
                f.insts[i.index()] = InstData::Call { callee: g, args };
            }
        }
    }
}

/// Static rarity shift (`1 / (1 << RARE_SHIFT)` = 1/8) for rare-block throttling.
const RARE_SHIFT: u32 = 3;
/// O1 budgets: small unhinted, zero-slot acyclic leaf, and `#[inline]` (loop/leaf/total/slot) caps.
const O1_THRESHOLD: usize = 16;
const O1_LEAF_THRESHOLD: usize = 28;
const O1_HINT_THRESHOLD: usize = 55;
const O1_HINT_LOOP_THRESHOLD: usize = 95;
const O1_HINT_LEAF_THRESHOLD: usize = 95;
const O1_HINT_LEAF_MAX_TOTAL: usize = 160;
const O1_HINT_LEAF_MAX_SLOTS: u32 = 64;
const O1_MAX_CALLER_SIZE: usize = 8_000;
const O2_THRESHOLD: usize = 45;
/// Single-site caps in very-rare (`>= 16`-arm) dispatchers once the caller is non-trivial.
const RARE_SINGLE_CALLER_SLOTS: u32 = 256;
const RARE_SINGLE_CALLEE_SLOTS: u32 = 64;
const RARE_SINGLE_THRESHOLD: usize = 90;
const RARE_SINGLE_HEAVY_THRESHOLD: usize = O2_THRESHOLD;
/// Looping-arm cap in hot (loop/recursive) wide dispatchers.
const RARE_SINGLE_HOT_LOOP: usize = RARE_SINGLE_THRESHOLD;
/// In-loop rare-branch caps at O2/O3 (`<= 1/8` frequency).
const RARE_LOOP_NONLEAF_THRESHOLD: usize = 45;
const RARE_LOOP_HINT_THRESHOLD: usize = 95;
const RARE_LOOP_LEAF_THRESHOLD: usize = 110;
const RARE_LOOP_SLOT_LIMIT: u32 = 32;
/// In-loop conditional-branch caps for non-trivial callers at O2/O3.
const LOOP_COND_CALLER: usize = 160;
const LOOP_COND_HUGE_CALLER: usize = 600;
const LOOP_COND_HUGE_SLOTS: u32 = 512;
const LOOP_COND_LARGE_NONLEAF: usize = 220;
const LOOP_COND_SLOT_CALLEE: usize = 120;
const LOOP_COND_SLOT_BYTES: u32 = 128;
/// `-Os`/`-Oz` (`Size`/`MinSize`) budgets: few-site O2 retention, shared caps, and native single-site cap
/// (wasm32 keeps the O2 single-site budget to preserve dead-branch pruning with virtual locals).
const SIZE_FEW_SITES: u32 = 2;
const SIZE_THRESHOLD: usize = 20;
const MIN_SIZE_THRESHOLD: usize = 6;
const SIZE_SINGLE_SITE_THRESHOLD: usize = 120;
/// PGO-cold caps: single-site local move limit (untrained callers only) and tiny-helper slacks/slot cap.
const PGO_COLD_SINGLE_SITE_THRESHOLD: usize = SIZE_SINGLE_SITE_THRESHOLD;
const PGO_COLD_SINGLE_SITE_MAX_SLOTS: u32 = 256;
const PGO_COLD_FUNC_TINY_SLACK: usize = 8;
const PGO_COLD_BLOCK_TINY_SLACK: usize = TINY_SLACK;
const PGO_COLD_TINY_MAX_SLOTS: u32 = 32;

/// Static block rarity from `switch` splits (ignoring back edges and `brif`s):
/// `3` = `<= 1/16` via `>= 4`-way switches, `2` = `<= 1/8`, `1` = `<= 1/4`, `0` = frequent.
fn rare_blocks(f: &Function, decls: &ModuleDecls) -> Vec<u8> {
    const ONE: u32 = 1 << 16;
    let is_switch = |b: Block| matches!(f.terminator(b).map(|t| f.inst(t)), Some(InstData::Switch { .. }));
    let Some(entry) = f.entry_block() else { return Vec::new() };
    if !f.layout.iter().any(|&b| is_switch(b)) {
        return Vec::new();
    }
    // Reverse postorder.
    let n = f.blocks.len();
    let mut seen = vec![false; n];
    let mut post: Vec<Block> = Vec::with_capacity(f.layout.len());
    let mut stack: Vec<(Block, SmallVec<[Block; 2]>, usize)> = vec![(entry, f.successors(entry), 0)];
    seen[entry.index()] = true;
    while let Some((b, succs, k)) = stack.last_mut() {
        if let Some(&s) = succs.get(*k) {
            *k += 1;
            if !std::mem::replace(&mut seen[s.index()], true) {
                stack.push((s, f.successors(s), 0));
            }
        } else {
            post.push(*b);
            stack.pop();
        }
    }
    let mut order = vec![u32::MAX; n];
    for (k, &b) in post.iter().rev().enumerate() {
        order[b.index()] = k as u32;
    }
    let mut freq = vec![0u32; n];
    let mut wide_freq = vec![0u32; n];
    freq[entry.index()] = ONE;
    wide_freq[entry.index()] = ONE;
    for &b in post.iter().rev() {
        let unwind = match f.terminator(b).map(|t| f.inst(t)) {
            Some(InstData::Invoke { unwind, .. }) => Some(unwind.block),
            _ => None,
        };
        let succs = f.successors(b);
        let mut live: SmallVec<[Block; 4]> = succs.iter().copied().filter(|&s| Some(s) != unwind && !is_cold_block(f, s, decls)).collect();
        live.sort_unstable();
        live.dedup();
        let sw = is_switch(b);
        let share = if sw { freq[b.index()] / live.len().max(1) as u32 } else { freq[b.index()] };
        let wide_share = if sw && live.len() >= 4 {
            wide_freq[b.index()] / live.len() as u32
        } else {
            wide_freq[b.index()]
        };
        for &s in &live {
            if order[s.index()] > order[b.index()] {
                freq[s.index()] = freq[s.index()].max(share);
                wide_freq[s.index()] = (wide_freq[s.index()] + wide_share).min(ONE);
            }
        }
    }
    let rare: Vec<u8> = freq
        .iter()
        .zip(wide_freq.iter())
        .map(|(&x, &wx)| {
            if wx <= ONE >> (RARE_SHIFT + 1) {
                3
            } else if x <= ONE >> RARE_SHIFT {
                2
            } else if x <= ONE >> (RARE_SHIFT - 1) {
                1
            } else {
                0
            }
        })
        .collect();
    // (Blocks out of the layout have no frequency.)
    if f.layout.iter().any(|&b| rare[b.index()] != 0) { rare } else { Vec::new() }
}

/// Static rarity of blocks within their enclosing loop (`2` = `<= 1/8`, `1` = `<= 1/4`, `0` = frequent/outside).
fn loop_rare_blocks(f: &Function, decls: &ModuleDecls, dt: &forge_ir::analysis::DomTree, li: &forge_ir::analysis::LoopInfo) -> Vec<u8> {
    const ONE: u32 = 1 << 16;
    if li.loops.is_empty()
        || !f.layout.iter().any(|&b| {
            li.loop_depth(b) > 0 && matches!(f.terminator(b).map(|t| f.inst(t)), Some(InstData::Switch { .. }))
        })
    {
        return Vec::new();
    }
    let n = f.blocks.len();
    let mut order = vec![u32::MAX; n];
    for (k, &b) in dt.rpo.iter().enumerate() {
        order[b.index()] = k as u32;
    }
    let mut is_header = vec![false; n];
    for lp in &li.loops {
        is_header[lp.header.index()] = true;
    }
    let mut freq = vec![0u32; n];
    let mut entry = vec![0u32; n];
    for &b in &dt.rpo {
        let d = li.loop_depth(b);
        if d == 0 {
            continue;
        }
        if is_header[b.index()] {
            entry[b.index()] = if d == 1 { ONE } else { freq[b.index()] };
            freq[b.index()] = ONE;
        }
        let fb = freq[b.index()];
        if fb == 0 {
            continue;
        }
        let term = f.terminator(b).map(|t| f.inst(t));
        let unwind = match term {
            Some(InstData::Invoke { unwind, .. }) => Some(unwind.block),
            _ => None,
        };
        let is_sw = matches!(term, Some(InstData::Switch { .. }));
        let succs = f.successors(b);
        let mut live: SmallVec<[Block; 4]> = succs
            .iter()
            .copied()
            .filter(|&s| Some(s) != unwind && li.loop_depth(s) >= d && !is_cold_block(f, s, decls))
            .collect();
        live.sort_unstable();
        live.dedup();
        let share = if is_sw { fb / live.len().max(1) as u32 } else { fb };
        for &s in &live {
            if order[s.index()] > order[b.index()] {
                freq[s.index()] = freq[s.index()].saturating_add(share).min(ONE);
            }
        }
        // Propagate inner-loop entry frequency across exits back into an enclosing loop body.
        for &s in succs.iter() {
            let ds = li.loop_depth(s);
            if ds == 0 || ds >= d || Some(s) == unwind || order[s.index()] <= order[b.index()] || is_cold_block(f, s, decls) {
                continue;
            }
            if let Some(mut l) = li.block_loop[b.index()] {
                while li.loops[l as usize].depth > ds + 1 {
                    let Some(p) = li.loops[l as usize].parent else { break };
                    l = p;
                }
                let h = li.loops[l as usize].header;
                freq[s.index()] = freq[s.index()].max(entry[h.index()]);
            }
        }
    }
    let mut out = vec![0u8; n];
    let mut any = false;
    for &b in &f.layout {
        if li.loop_depth(b) == 0 {
            continue;
        }
        let x = freq[b.index()];
        let r = if x <= ONE >> RARE_SHIFT {
            2
        } else if x <= ONE >> (RARE_SHIFT - 1) {
            1
        } else {
            0
        };
        out[b.index()] = r;
        any |= r != 0;
    }
    if any { out } else { Vec::new() }
}

/// Non-recursive callers past `BIG_CALLER` tighten outside-loop limits (sparing
/// single-site callers up to `BIG_SINGLE_CALLER`, `ends_meet` up to `BIG_CALLER_MEET`,
/// single-site callees, `Always`, and fitting partial plans).
const BIG_CALLER: usize = 150;
/// Base whole-program cross-crate threshold for `pre_opt` bodies calling another crate's plain function.
const XCRATE_THRESHOLD: usize = 8;

const BIG_CALLER_THRESHOLD: usize = 45;
const BIG_PLAIN_CALLER_THRESHOLD: usize = 180;
const BIG_SINGLE_CALLER: usize = 500;
const BIG_CALLER_MEET: usize = 110;

/// What [`BIG_CALLER`] needs to know of the caller.
struct CallerInfo {
    /// The rule can apply: not recursive, not called by a recursive
    /// function (see [`BIG_CALLER`]).
    settled: bool,
    /// A local function with one call site.
    single: bool,
    /// Calls `__rust_alloc`, itself or in a callee's body.
    allocs: bool,
}

fn caller_info(f: &Function, decls: &ModuleDecls, callees: &Callees<'_>) -> CallerInfo {
    let fid = callees.caller;
    let info = callees.info;
    let recursive = info.family_size[info.family[fid.index()] as usize] > 1 || direct_callees(f).any(|g| g == fid);
    let single = decls.func(fid).linkage == Linkage::Local && info.call_sites[fid.index()] == 1 && !info.addr_taken.contains(fid.index());
    // Include blocks inlined so far, which are not in the layout yet.
    // Count allocations in the caller's original direct dependencies only.
    let allocs = f.blocks.iter().flat_map(|b| b.insts.iter()).any(|&i| match *f.inst(i) {
        InstData::Call { callee: g, .. } => {
            crate::heapfwd::callee_is(decls, g, "__rust_alloc")
                || (callees.direct.binary_search(&g).is_ok() && callees.get(g).is_some_and(|d| d.allocs))
        }
        _ => false,
    });
    CallerInfo { settled: !recursive && !info.rec_called.contains(fid.index()), single, allocs }
}

/// True if inlining `callee` may pair `__rust_alloc` and `__rust_dealloc` for `heap2stack`/`heapfwd`.
fn ends_meet(callee: &Done, caller: &CallerInfo) -> bool {
    callee.allocs || (callee.frees && caller.allocs)
}

#[inline]
fn is_cold_block(f: &Function, b: Block, decls: &ModuleDecls) -> bool {
    is_cold_block_with(f, b, decls, &|g| {
        let d = decls.func(g);
        d.noreturn || d.cold
    })
}

#[inline]
fn is_cold_block_with(f: &Function, b: Block, _decls: &ModuleDecls, is_cold_callee: &impl Fn(FuncId) -> bool) -> bool {
    if f.blocks[b.index()].cold {
        return true;
    }
    let insts = f.block_insts(b);
    if let Some(InstData::Trap { .. }) = insts.last().map(|&i| f.inst(i)) { return true }
    insts.iter().any(|&i| match f.inst(i) {
        InstData::Call { callee, .. } => is_cold_callee(*callee),
        _ => false,
    })
}

/// Propagate call-site counts through `#[inline(always)]` bodies (callers first)
/// so callees inside copied `Always` wrappers are not misclassified as single-site.
fn spread_always_inline_sites(decls: &ModuleDecls, always_calls: &[(usize, Vec<FuncId>)], call_sites: &mut [u32], addr_taken: &BitSet) {
    if always_calls.is_empty() {
        return;
    }
    let index: FxHashMap<usize, usize> = always_calls.iter().enumerate().map(|(k, &(f, _))| (f, k)).collect();
    let mut indegree = vec![0u32; always_calls.len()];
    for (_, calls) in always_calls {
        for g in calls {
            if let Some(&k) = index.get(&g.index()) {
                indegree[k] += 1;
            }
        }
    }
    let mut ready: Vec<usize> = (0..always_calls.len()).filter(|&k| indegree[k] == 0).collect();
    while let Some(k) = ready.pop() {
        let (f, ref calls) = always_calls[k];
        let kept = decls.funcs[f].linkage != Linkage::Local || addr_taken.contains(f);
        let copies = call_sites[f].saturating_add(u32::from(kept)).max(1);
        for g in calls {
            call_sites[g.index()] = call_sites[g.index()].saturating_add(copies - 1);
            if let Some(&j) = index.get(&g.index()) {
                indegree[j] -= 1;
                if indegree[j] == 0 {
                    ready.push(j);
                }
            }
        }
    }
}

/// True when `callee`'s target features (and `aarch64_fp16`) are a subset of `caller`'s.
#[inline]
fn target_features_compatible(
    caller_decl: &FuncDecl,
    caller_body: &Function,
    callee_decl: &FuncDecl,
    callee_body: &Function,
    decls: &ModuleDecls,
) -> bool {
    if !callee_decl.target_features_compatible_with_arch(caller_decl, decls.target_arch()) {
        return false;
    }
    if callee_body.aarch64_fp16 == Some(true) && caller_body.aarch64_fp16 == Some(false) {
        return false;
    }
    true
}

fn inline_body_eligible(d: &FuncDecl, body: &Function) -> bool {
    d.inline != InlineHint::Never
        && d.linkage != Linkage::Weak
        && body.sig.variadic_from.is_none()
        && body.sig == d.sig
        && body.entry_block().is_some()
}

/// True if call `i`'s argument and result types match `sig` (guards ABI mismatches like `sret` vs direct).
fn call_matches_signature(f: &Function, i: Inst, args: ValueList, sig: &Signature) -> bool {
    let args = f.list(args);
    args.len() == sig.params.len()
        && args.iter().zip(&sig.params).all(|(&a, p)| f.value_type(a) == p.ty)
        && f.inst_results(i).count() == sig.returns.len()
        && f.inst_results(i).zip(&sig.returns).all(|(r, p)| f.value_type(r) == p.ty)
}

/// Common eligibility for full inlining and every partial plan.
fn inline_candidate<'a>(
    caller_decl: &FuncDecl,
    caller_body: &Function,
    callee: FuncId,
    d: &FuncDecl,
    decls: &ModuleDecls,
    callees: &Callees<'a>,
    loop_depth: u32,
) -> Option<&'a Done> {
    let info = callees.info;
    let caller = callees.caller;
    let fam = info.family[callee.index()];
    if fam == info.family[caller.index()] && info.family_size[fam as usize] > 1 && loop_depth == 0 && info.entry_member.contains(callee.index()) {
        return None;
    }
    let cd = callees.get(callee)?;
    (inline_body_eligible(d, &cd.body) && target_features_compatible(caller_decl, caller_body, d, &cd.body, decls))
        .then_some(cd)
}

#[allow(clippy::too_many_arguments)]
fn should_inline(
    caller: FuncId,
    callee: FuncId,
    decls: &ModuleDecls,
    info: &ModInfo,
    cd: &Done,
    level: OptLevel,
    caller_size: u8,
    caller_orig_size: usize,
    cold_site: bool,
    loop_depth: u32,
    nconst_args: usize,
    consts: &[(usize, u128)],
    pruned_only: bool,
    dropped: bool,
    pgo_site: PgoSite,
    resolved_callback: bool,
) -> Option<(usize, bool)> {
    let d = decls.func(callee);
    if d.inline == InlineHint::Always && !pruned_only {
        return Some((cd.cost, false));
    }
    let single_site = d.linkage == Linkage::Local
        && info.call_sites[callee.index()] == 1
        && !info.addr_taken.contains(callee.index());
    if pgo_site.is_cold() {
        if level == OptLevel::O0 || pruned_only || cold_site || d.cold || d.noreturn {
            return None;
        }
        // Move single-site local callees into untrained callers (size win), never into hot callers' cold blocks.
        if pgo_site == PgoSite::ColdFunc
            && single_site
            && cd.cost <= PGO_COLD_SINGLE_SITE_THRESHOLD
            && cd.slot_bytes <= PGO_COLD_SINGLE_SITE_MAX_SLOTS
        {
            return Some((cd.cost, false));
        }
        // Allow tiny size-neutral / size-reducing acyclic helpers (wrappers,
        // getters, casts, simple arithmetic) even at PGO-cold call sites.
        if !cd.has_loop
            && cd.slot_bytes <= PGO_COLD_TINY_MAX_SLOTS
            && !cd.cold_return
        {
            let call_overhead = 2 + d.sig.params.len() / 2;
            let mut tiny_limit = match pgo_site {
                PgoSite::ColdFunc if caller_size >= 2 => call_overhead + PGO_COLD_BLOCK_TINY_SLACK,
                PgoSite::ColdFunc => call_overhead + PGO_COLD_FUNC_TINY_SLACK,
                PgoSite::ColdBlock => call_overhead + PGO_COLD_BLOCK_TINY_SLACK,
                _ => unreachable!(),
            };
            if caller_size >= 2 {
                tiny_limit = tiny_limit.min(MIN_SIZE_THRESHOLD);
            }
            if cd.cost <= tiny_limit {
                return Some((cd.cost, false));
            }
        }
        return None;
    }
    if cold_site || d.cold || d.noreturn || (decls.ptr_32 && level >= OptLevel::O3 && cd.cold_return && !single_site && (cd.has_loop || cd.cost > SIZE_THRESHOLD)) {
        return None;
    }
    let in_loop_caller = loop_depth > 0 || info.loop_called.contains(caller.index()) || pgo_site.is_hot();
    let rec_caller = info.family_size[info.family[caller.index()] as usize] > 1 || info.rec_called.contains(caller.index());
    let hot_caller = in_loop_caller || rec_caller;
    // Tighten few-site copying outside loops when the few-site and benefit
    // gates are enabled; spare tiny forwarding wrappers (`orig_size < NONHOT_WRAPPER`)
    // and widely shared callers (`call_sites > O3_FEW_SITES`) to avoid shrinking
    // a shared helper below `O3_THRESHOLD` and fanning it out to its callers.
    let nonwrapper = caller_size == 0 && info.few_limit && info.benefit && caller_orig_size >= NONHOT_WRAPPER;
    let nonhot_few_caller = nonwrapper && !hot_caller && info.call_sites[caller.index()] <= O3_FEW_SITES;
    let wasm32 = decls.ptr_32;
    let o1_hint_leaf = level == OptLevel::O1
        && d.inline == InlineHint::Hint
        && !cd.has_loop
        && !cd.has_indirect_call
        && cd.non_cold_calls <= 1
        && cd.slot_bytes <= O1_HINT_LEAF_MAX_SLOTS;
    let o1_hint_loop = level == OptLevel::O1
        && d.inline == InlineHint::Hint
        && !o1_hint_leaf
        && loop_depth > 0
        && cd.slot_bytes <= O1_HINT_LEAF_MAX_SLOTS;
    let eff_sites = info.effective_sites(callee, d);
    let base = match level {
        OptLevel::O0 => return None,
        OptLevel::O1 if d.inline == InlineHint::None && !cd.has_loop && cd.is_leaf() && cd.slot_bytes == 0 => O1_LEAF_THRESHOLD,
        OptLevel::O1 => O1_THRESHOLD,
        OptLevel::O2 if caller_size > 0 && eff_sites <= SIZE_FEW_SITES => O2_THRESHOLD,
        OptLevel::O2 if caller_size >= 2 => MIN_SIZE_THRESHOLD,
        OptLevel::O2 if caller_size == 1 => SIZE_THRESHOLD,
        OptLevel::O2 => O2_THRESHOLD,
        // Cold and large callers still use the separate limits below.
        OptLevel::O3 if info.call_sites[callee.index()] > O3_FEW_SITES => O3_THRESHOLD,
        OptLevel::O3 if loop_depth == 0 => {
            if wasm32 {
                // On wasm32, non-loop calls have no prologue/callee-save cost,
                // while duplicating large multi-site `#[inline]` bodies across
                // monomorphizations bloats module size past runtime caps.
                O3_THRESHOLD
            } else if nonwrapper && !in_loop_caller && d.inline == InlineHint::None {
                if nonhot_few_caller { O3_FEW_NONHOT_THRESHOLD } else { O3_FEW_NOLOOP_THRESHOLD }
            } else {
                O3_FEW_THRESHOLD
            }
        }
        OptLevel::O3 => O3_FEW_LOOP_THRESHOLD,
    };
    let base = crate::options().inline_threshold.map_or(base, |t| if level >= OptLevel::O2 { t } else { base });
    let mut threshold = base;
    let min_size = caller_size >= 2;
    if d.inline == InlineHint::Hint {
        if level == OptLevel::O1 {
            threshold = if o1_hint_leaf {
                O1_HINT_LEAF_THRESHOLD
            } else if o1_hint_loop {
                O1_HINT_LOOP_THRESHOLD
            } else {
                O1_HINT_THRESHOLD
            };
        } else if nonhot_few_caller && loop_depth == 0 && crate::options().inline_threshold.is_none() {
            threshold = (threshold * 2).min(O3_NONHOT_HINT_CAP);
        } else if level >= OptLevel::O3 && !single_site && loop_depth == 0 && crate::options().inline_threshold.is_none() {
            threshold = (threshold * 2).min(O3_FEW_THRESHOLD);
        } else {
            threshold *= 2;
        }
    }
    if single_site {
        threshold = threshold.max(match level {
            OptLevel::O1 => 250,
            _ if caller_size > 0 && !wasm32 => SIZE_SINGLE_SITE_THRESHOLD,
            _ => 1000,
        });
    }
    if level == OptLevel::O3 && !wasm32 && !hot_caller && !resolved_callback
        && crate::options().inline_threshold.is_none() && !cd.is_leaf()
    {
        // A call outside a hot path costs little next to the loop it enters.
        // Don't copy the loop and its nested calls into several callers.
        // A constant argument can specialize the body (xxh3's default
        // secret), which is worth more than the copy costs.
        if !single_site && cd.has_loop && nconst_args == 0 {
            threshold = threshold.min(O3_THRESHOLD);
        }
        // Once a non-leaf helper is shared beyond the few-site budget,
        // copying its nested calls into non-hot callers rarely pays for
        // itself without a constant argument to specialize on.
        if nonwrapper && info.call_sites[callee.index()] > O3_FEW_SITES && nconst_args == 0 {
            threshold = threshold.min(O2_THRESHOLD);
        }
    }
    if loop_depth > 0 {
        if level == OptLevel::O1 {
            threshold += threshold / 4;
        } else if !min_size {
            threshold += threshold / 2;
        }
    } else if d.drop_glue && !single_site {
        threshold = threshold.min(GLUE_THRESHOLD);
    }
    if wasm32
        && level >= OptLevel::O3
        && !single_site
        && !pgo_site.is_hot()
        && !(resolved_callback && caller_size == 0)
        && crate::options().inline_threshold.is_none()
    {
        // Cap multi-site non-leaf and outside-loop looping helpers on wasm32 (keeping acyclic/in-loop leaves uncapped).
        if loop_depth == 0 && cd.has_loop && !cd.is_leaf() {
            threshold = threshold.min(O2_THRESHOLD);
        } else if !cd.is_leaf() || (cd.has_loop && loop_depth == 0) {
            threshold = threshold.min(O3_THRESHOLD);
        }
    }
    threshold += 4 * nconst_args;
    if level >= OptLevel::O2 && caller_size == 0 && crate::options().inline_threshold.is_none() {
        let cap = PGO_HOT_CAP;
        match pgo_site {
            PgoSite::Hot => {
                let boosted = (threshold.saturating_mul(3) / 2).max(160);
                threshold = threshold.max(boosted.min(cap));
            }
            PgoSite::VeryHot => {
                let boosted = threshold.saturating_mul(2).max(220);
                threshold = threshold.max(boosted.min(cap));
            }
            _ => {}
        }
        // Inlining a higher-order walker whose callback/vtable parameter is a
        // known `SymbolAddr` devirtualizes its `call_indirect` into a direct
        // (and often inlineable) closure call and unlocks SROA/CSE.
        if resolved_callback {
            let cap = if loop_depth > 0 { 400 } else { 320 };
            let boosted = (threshold + (threshold / 2).max(60)).min(cap);
            threshold = threshold.max(boosted);
        }
    }
    if dropped && caller_size == 0 {
        threshold = threshold.max(DROPPED_RESULT_THRESHOLD);
    }
    if cd.is_simd_feature_leaf(d) {
        threshold = threshold.max(FEATURE_LEAF_MAX);
    }
    let o1_hot_fits = o1_hint_leaf && cd.hot_cost <= threshold && cd.cost <= O1_HINT_LEAF_MAX_TOTAL;
    let fits_direct = if o1_hint_leaf {
        (cd.fits(threshold) && cd.cost <= O1_HINT_LEAF_MAX_TOTAL) || o1_hot_fits
    } else {
        cd.fits(threshold)
    };
    if fits_direct && !pruned_only {
        let cost = if !consts.is_empty() && cd.cost > REPEAT_NOLOOP_COST {
            cd.cost.min(pruned_cost(&cd.body, consts, decls, &cd.unrolled))
        } else {
            cd.cost
        };
        return Some((cost, false));
    }
    // What the constant arguments leave of the body.
    if !consts.is_empty() && cd.cost <= PRUNED_MAX * threshold {
        let pc = pruned_cost(&cd.body, consts, decls, &cd.unrolled);
        if pc <= threshold && (!pruned_only || pc < cd.cost) {
            return Some((pc, false));
        }
    }
    if pruned_only {
        return None;
    }
    // Partial inlining: the fast side only (never for the function itself:
    // its out-of-line call is the slow side).
    if let Some(p) = &cd.partial && p.fast_cost <= threshold {
        return Some((p.fast_cost, true));
    }
    None
}

/// Budgets for inlining allocating callees whose result the caller drops immediately ([`dropped_at_once`]).
const DROPPED_RESULT_THRESHOLD: usize = 1500;
const DROPPED_RESULT_CALLER: usize = 80;
const DROPPED_RESULT_NESTED: usize = 400;

/// Hard caller growth cap (4x own size or +3000 below this; `Always` / SIMD feature leaves exempt).
const MAX_CALLER_SIZE: usize = 60_000;

/// Extra growth room for single-site local bodies (which move rather than duplicate).
const MOVED_BODY_ROOM: usize = 1500;

/// Extra budget and per-callee copy cap past `max_size` for small zero-slot leaves
/// inside explicit `#[target_feature]` callers (avoids `vzeroupper` + vector spills).
const FEATURE_CALLER_LEAF_ROOM: usize = 1500;
const FEATURE_CALLER_LEAF_MAX_COPIES: u32 = 8;

/// O3 shared threshold, high fan-out second-guard split threshold, and few-site budgets.
const O3_THRESHOLD: usize = 110;
const GUARD_SPLIT_SITES: u32 = 256;
const O3_FEW_THRESHOLD: usize = 400;
const NONHOT_WRAPPER: usize = 6;
const O3_FEW_NOLOOP_THRESHOLD: usize = 200;
const O3_FEW_NONHOT_THRESHOLD: usize = O3_THRESHOLD;
const O3_NONHOT_HINT_CAP: usize = 250;
/// Outside-loop O3 non-leaf call/slot penalties and hint limits.
const O3_NONLEAF_CALL_PENALTY: usize = 25;
const O3_NONLEAF_HINT_LIMIT: usize = 180;
const O3_NONHOT_NONLEAF_HINT_LIMIT: usize = 140;
const O3_FEW_LOOP_THRESHOLD: usize = 165;
const O3_FEW_SITES: u32 = 4;

/// O3 few-site gate: outside-loop unhinted non-leaf copies (2..=`O3_FEW_SITES` sites)
/// above this cost require `surviving_cost <= FEW_BENEFIT_COST` (else partial/call).
const FEW_BENEFIT_COST: usize = LARGE_CALLER_THRESHOLD;

/// Consider sharing an unhinted body of at least this cost between sites
/// outside loops in large callers.
const O3_DUPLICATE_COST: usize = 150;

fn costly_to_duplicate(f: &Function, decls: &ModuleDecls, grew: bool) -> bool {
    // Inlining can scalarize a by-value argument's private copy or resolve
    // an indirect call when the caller supplies the closure or its vtable.
    if f.sig.params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. })) {
        return false;
    }
    let mut costly = grew;
    for (b, i) in f.layout_insts() {
        match *f.inst(i) {
            InstData::CallIndirect { .. } => return false,
            InstData::Call { callee, .. } if !f.blocks[b.index()].cold => {
                let d = decls.func(callee);
                costly |= !d.cold && !d.noreturn;
            }
            InstData::Switch { table, .. } => costly |= f.switches[table.index()].cases.len() >= 8,
            InstData::StackAddr { slot, .. } => costly |= f.slots[slot.index()].size >= 256,
            _ => {}
        }
    }
    costly || (crate::util::may_have_loops(f) && !crate::util::analyses_loops(f).li().loops.is_empty())
}

/// Outside-loop surviving-cost caps for large callers (including recursive ones), tightening once doubled.
const LARGE_CALLER: usize = 256;
const LARGE_CALLER_THRESHOLD: usize = 180;
const LARGE_CALLER_HINT: usize = 250;
const LARGE_CALLER_SPENT: usize = 120;
const LARGE_CALLER_HINT_SPENT: usize = 180;
const LARGE_CALLER_COPIES: usize = 512;

/// [`InlinePolicy::ShareCallees`] surviving-cost caps outside loops.
const SHARED_THRESHOLD: usize = 110;
const SHARED_HINT: usize = 220;

/// Caller footprint budget at O3: shared copies (`>= FOOTPRINT_SITES`, non-wrapper callers)
/// beyond `orig_size.max(FOOTPRINT_MIN)` require `surviving_cost <= FOOTPRINT_LIMIT`.
const FOOTPRINT_MIN: usize = 256;
const FOOTPRINT_SITES: u32 = 3;
const FOOTPRINT_WRAPPER: usize = 16;
const FOOTPRINT_LIMIT: usize = O3_THRESHOLD;

/// O3 benefit gate: shared copies (`>= 2` sites) above `BENEFIT_COST` on error paths,
/// drop glue, or recursive types require `surviving_cost <= BENEFIT_COST` (1.5x in loops).
const BENEFIT_COST: usize = O3_THRESHOLD;

/// True if every path from entry to a `return` traverses a cold block (and at least one return is reachable).
pub(crate) fn returns_through_cold(f: &Function, decls: &ModuleDecls) -> bool {
    returns_through_cold_with(f, decls, &|g| {
        let d = decls.func(g);
        d.noreturn || d.cold
    })
}

fn returns_through_cold_with(f: &Function, decls: &ModuleDecls, is_cold_callee: &impl Fn(FuncId) -> bool) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let is_return = |b: Block| f.terminator(b).is_some_and(|t| matches!(f.inst(t), InstData::Return { .. }));
    let mut seen = vec![false; f.blocks.len()];
    let mut stack = vec![entry];
    let mut cold = Vec::new();
    seen[entry.index()] = true;
    while let Some(b) = stack.pop() {
        if is_cold_block_with(f, b, decls, is_cold_callee) {
            cold.push(b);
            continue;
        }
        if is_return(b) {
            return false;
        }
        for s in f.successors(b) {
            if !seen[s.index()] {
                seen[s.index()] = true;
                stack.push(s);
            }
        }
    }
    // Positive evidence: a return behind one of the cold blocks reached.
    let mut seen = vec![false; f.blocks.len()];
    for &b in &cold {
        seen[b.index()] = true;
    }
    while let Some(b) = cold.pop() {
        if is_return(b) {
            return true;
        }
        for s in f.successors(b) {
            if !seen[s.index()] {
                seen[s.index()] = true;
                cold.push(s);
            }
        }
    }
    false
}

/// Blocks that are not cold themselves, reach a cold block, and reach `return` only through cold blocks.
fn error_blocks(f: &Function, decls: &ModuleDecls) -> Vec<bool> {
    let n = f.blocks.len();
    let mut preds: Vec<SmallVec<[Block; 2]>> = vec![SmallVec::new(); n];
    let mut cold = vec![false; n];
    let mut hot = vec![false; n];
    let mut stack = Vec::new();
    let mut colds = Vec::new();
    for &b in &f.layout {
        cold[b.index()] = is_cold_block(f, b, decls);
        for s in f.successors(b) {
            preds[s.index()].push(b);
        }
        if cold[b.index()] {
            colds.push(b);
        } else if f.terminator(b).is_some_and(|t| matches!(f.inst(t), InstData::Return { .. })) {
            hot[b.index()] = true;
            stack.push(b);
        }
    }
    if stack.is_empty() || colds.is_empty() {
        return Vec::new();
    }
    while let Some(b) = stack.pop() {
        for &p in &preds[b.index()] {
            if !hot[p.index()] && !cold[p.index()] {
                hot[p.index()] = true;
                stack.push(p);
            }
        }
    }
    // The blocks that reach a cold block.
    let mut reach = vec![false; n];
    while let Some(b) = colds.pop() {
        for &p in &preds[b.index()] {
            if !reach[p.index()] && !cold[p.index()] {
                reach[p.index()] = true;
                colds.push(p);
            }
        }
    }
    let mut err = vec![false; n];
    let mut any = false;
    for &b in &f.layout {
        let e = reach[b.index()] && !hot[b.index()] && !cold[b.index()];
        err[b.index()] = e;
        any |= e;
    }
    if any { err } else { Vec::new() }
}

/// What the arguments of a call may remove of a body.
#[derive(Default)]
struct Specializes {
    /// Per param, the accesses through it and the address arithmetic for
    /// them (none if its address goes anywhere else): they disappear with a
    /// stack slot of the caller's.
    access: SmallVec<[u32; 4]>,
    /// Bitmask of entry params (`k < 64`) that are called directly or have a
    /// function pointer loaded through them (e.g. a `&dyn FnMut` vtable).
    callback_params: u64,
    /// Fallback when a callback param has index `>= 64`.
    callback_any: bool,
}

fn specializes(f: &Function) -> Specializes {
    let Some(entry) = f.entry_block() else { return Specializes::default() };
    let params = f.block_params(entry);
    let mut access: SmallVec<[Option<u32>; 4]> = SmallVec::from_elem(Some(0), params.len());
    // The param behind an address in one of its objects.
    let base = |mut v: Value| {
        for _ in 0..4 {
            v = f.resolve(v);
            match f.value_def(v) {
                ValueDef::Param(b, k) => return (b == entry).then_some(k as usize),
                _ => v = match *f.value_inst_data(v)? {
                    InstData::Unary { op: UnaryOp::NonNull, arg, .. } => arg,
                    InstData::Binary { op: BinaryOp::Iadd, args: [a, k] } if f.iconst_value(k).is_some() => a,
                    InstData::Binary { op: BinaryOp::Iadd, args: [k, a] } if f.iconst_value(k).is_some() => a,
                    _ => return None,
                },
            }
        }
        None
    };
    let mut callback_params = 0u64;
    let mut callback_any = false;
    for (_, i) in f.layout_insts() {
        let mut credit = |v: Value, n: u32| {
            if let Some(k) = base(v) {
                access[k] = access[k].map(|c| c + n);
            }
        };
        let addr = match *f.inst(i) {
            InstData::Load { addr, flags, .. } | InstData::Store { addr, flags, .. } if !flags.contains(MemFlags::VOLATILE) => {
                credit(addr, 1);
                Some(addr)
            }
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => Some(arg),
            InstData::Binary { op: BinaryOp::Iadd, args: [a, k] } if f.iconst_value(k).is_some() => {
                credit(a, 1);
                Some(a)
            }
            InstData::Icmp { .. } => continue,
            InstData::CallIndirect { callee, .. } => {
                let mut c = f.resolve(callee);
                if let Some(&InstData::Load { addr, .. }) = f.value_inst_data(c) {
                    c = addr;
                }
                if let Some(k) = base(c) {
                    if k < 64 {
                        callback_params |= 1u64 << k;
                    } else {
                        callback_any = true;
                    }
                }
                None
            }
            _ => None,
        };
        // A stored value, a call's argument: the address escapes there.
        let mut skip = addr.is_some();
        f.for_each_arg(i, |v| {
            if skip && Some(v) == addr {
                skip = false;
            } else if let Some(k) = base(v) {
                access[k] = None;
            }
        });
    }
    Specializes { access: access.iter().map(|c| c.unwrap_or(0)).collect(), callback_params, callback_any }
}

/// True when the caller passes a known `SymbolAddr` (function pointer or
/// vtable) to a parameter the callee uses for an indirect call.
fn resolves_callback(f: &Function, args: &[Value], sp: &Specializes) -> bool {
    if sp.callback_params == 0 && !sp.callback_any {
        return false;
    }
    args.iter().enumerate().any(|(k, &a)| {
        let matches_param = (k < 64 && (sp.callback_params & (1u64 << k)) != 0) || sp.callback_any;
        matches_param && matches!(f.value_inst_data(f.resolve(a)), Some(InstData::SymbolAddr { .. }))
    })
}

/// Estimated cost surviving caller specialization (constants, stack slots, `byval`, callbacks, `ends_meet`).
fn surviving_cost(f: &Function, args: &[Value], callee: &Done, consts: &[(usize, u128)], cost: usize, meets: bool, decls: &ModuleDecls) -> usize {
    let arg = |a: Value| f.value_inst_data(f.resolve(a));
    let sp = &callee.specializes;
    if callee.body.sig.params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. }))
        || resolves_callback(f, args, sp)
    {
        return 0;
    }
    let mut left = if consts.is_empty() { cost } else { cost.min(pruned_cost(&callee.body, consts, decls, &callee.unrolled)) };
    for (k, &a) in args.iter().enumerate() {
        left = left.saturating_sub(match arg(a) {
            Some(InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. } | InstData::SymbolAddr { .. } | InstData::TlsAddr { .. }) => 4,
            _ if slot_of(f, a).is_some() => 4 + sp.access.get(k).copied().unwrap_or(0) as usize,
            _ => 0,
        });
    }
    left.saturating_sub(if meets { O2_THRESHOLD } else { 0 })
}

/// Outside-loop caps for callees with `>= MANY_SITES` call sites.
const MANY_SITES: u32 = 16;
const MANY_SITES_THRESHOLD: usize = 250;
const MANY_SITES_O3_THRESHOLD: usize = 140;
const MANY_SITES_O3_NONLEAF_HINT_THRESHOLD: usize = 120;

/// What [`dropped_at_once`] needs of a function (rebuilt after every inlining).
struct DropInfo {
    /// `(from, to)`: a value loaded from slot `from` is stored into slot
    /// `to`, or `from` is copied to `to`.
    flows: Vec<(u32, u32)>,
    /// Deallocations of a pointer loaded from a slot.
    frees: Vec<(Inst, u32)>,
}

/// The stack slot `v` is an address in.
fn slot_of(f: &Function, v: Value) -> Option<u32> {
    let mut v = f.resolve(v);
    for _ in 0..4 {
        match *f.value_inst_data(v)? {
            InstData::StackAddr { slot, .. } => return Some(slot.0),
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => v = f.resolve(arg),
            InstData::Binary { op: BinaryOp::Iadd, args: [a, k] } if f.iconst_value(k).is_some() => v = f.resolve(a),
            _ => return None,
        }
    }
    None
}

/// True if a 2-arg read-only `-> i8` loop call compares against a stack-slot or loop-invariant search key.
fn loop_key_predicate(f: &Function, args: ValueList, body: &Function, depth: &[u32], call_depth: u32, home: &mut Option<Vec<Block>>) -> bool {
    let [a, b] = f.list(args) else { return false };
    if body.ro_args.len() != 2 || !matches!(body.sig.returns.as_slice(), [r] if r.ty == Type::I8) {
        return false;
    }
    [*a, *b].iter().any(|&v| {
        if slot_of(f, v).is_some() {
            return true;
        }
        let block = match f.value_def(f.resolve(v)) {
            ValueDef::Param(b, _) => b,
            ValueDef::Result(i, _) => {
                let blocks = home.get_or_insert_with(|| crate::util::inst_blocks(f));
                let Some(&b) = blocks.get(i.index()) else { return false };
                b
            }
            ValueDef::Alias(_) => unreachable!(),
        };
        depth.get(block.index()).is_some_and(|&d| d < call_depth)
    })
}

/// The stack slots `v` (or the pointer it is an offset of) was loaded
/// from, looking through block parameters (`srcs`: their incoming values).
fn loaded_slots(f: &Function, srcs: &FxHashMap<Value, SmallVec<[Value; 2]>>, v: Value, depth: u32, out: &mut SmallVec<[u32; 4]>) {
    let mut v = f.resolve(v);
    for _ in 0..4 {
        match f.value_inst_data(v) {
            Some(&InstData::Load { addr, .. }) => {
                if let Some(s) = slot_of(f, addr)
                    && !out.contains(&s)
                {
                    out.push(s);
                }
                return;
            }
            Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => v = f.resolve(arg),
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, k] }) if f.iconst_value(k).is_some() => v = f.resolve(a),
            Some(_) => return,
            None => {
                if depth < 3 {
                    for &s in srcs.get(&v).map(|l| l.as_slice()).unwrap_or(&[]) {
                        loaded_slots(f, srcs, s, depth + 1, out);
                    }
                }
                return;
            }
        }
    }
}

fn drop_info(f: &Function, decls: &ModuleDecls) -> DropInfo {
    let mut info = DropInfo { flows: Vec::new(), frees: Vec::new() };
    // Every block: the ones inlined so far are not in the layout yet.
    let insts = || f.blocks.iter().flat_map(|b| b.insts.iter().copied());
    if !insts().any(|i| matches!(*f.inst(i), InstData::Call { callee, .. } if crate::heapfwd::callee_is(decls, callee, "__rust_dealloc"))) {
        return info;
    }
    let mut srcs: FxHashMap<Value, SmallVec<[Value; 2]>> = FxHashMap::default();
    for i in insts() {
        if f.inst(i).is_terminator() {
            f.for_each_dest(i, |bc| {
                // A block outside the layout can be dead code that still
                // passes arguments to a block whose parameters a pass
                // removed: those arguments flow nowhere.
                for (&a, &p) in f.list(bc.args).iter().zip(f.block_params(bc.block)) {
                    let a = f.resolve(a);
                    let e = srcs.entry(p).or_default();
                    if !e.contains(&a) {
                        e.push(a);
                    }
                }
            });
        }
    }
    let mut from: SmallVec<[u32; 4]> = SmallVec::new();
    for i in insts() {
        match *f.inst(i) {
            InstData::Store { value, addr, .. } => {
                let Some(y) = slot_of(f, addr) else { continue };
                from.clear();
                loaded_slots(f, &srcs, value, 0, &mut from);
                for &x in &from {
                    if x != y && !info.flows.contains(&(x, y)) {
                        info.flows.push((x, y));
                    }
                }
            }
            InstData::MemOp { kind: MemOpKind::Copy | MemOpKind::Move, args: [dst, src, _] } => {
                if let (Some(x), Some(y)) = (slot_of(f, src), slot_of(f, dst))
                    && x != y
                    && !info.flows.contains(&(x, y))
                {
                    info.flows.push((x, y));
                }
            }
            InstData::Call { callee, args } if crate::heapfwd::callee_is(decls, callee, "__rust_dealloc") => {
                from.clear();
                if let Some(&p) = f.list(args).first() {
                    loaded_slots(f, &srcs, p, 0, &mut from);
                }
                for &s in &from {
                    info.frees.push((i, s));
                }
            }
            _ => {}
        }
    }
    info
}

/// True if `call` writes into a stack slot whose loaded pointer reaches `__rust_dealloc`
/// before any other call, allowing `heap2stack` to eliminate the temporary allocation.
fn dropped_at_once(f: &Function, decls: &ModuleDecls, info: &DropInfo, b: Block, pos: usize, call: Inst) -> bool {
    if info.frees.is_empty() {
        return false;
    }
    let InstData::Call { args, .. } = *f.inst(call) else { return false };
    let mut slots: SmallVec<[u32; 4]> = f.list(args).iter().filter_map(|&a| slot_of(f, a)).collect();
    if slots.is_empty() {
        return false;
    }
    let mut k = 0;
    while k < slots.len() {
        let s = slots[k];
        k += 1;
        for &(x, y) in &info.flows {
            if x == s && !slots.contains(&y) {
                slots.push(y);
            }
        }
    }
    let targets: SmallVec<[Inst; 4]> = info.frees.iter().filter(|(_, s)| slots.contains(s)).map(|&(i, _)| i).collect();
    if targets.is_empty() {
        return false;
    }
    let mut seen: SmallVec<[Block; 16]> = SmallVec::new();
    let mut work: SmallVec<[(Block, usize); 8]> = SmallVec::new();
    work.push((b, pos + 1));
    while let Some((x, start)) = work.pop() {
        if seen.len() > 48 {
            return false;
        }
        let insts = f.block_insts(x);
        let mut open = true;
        for &i in &insts[start.min(insts.len())..] {
            if targets.contains(&i) {
                return true;
            }
            match *f.inst(i) {
                InstData::Call { callee, .. } if !crate::heapfwd::callee_is(decls, callee, "__rust_dealloc") => {
                    open = false;
                    break;
                }
                InstData::CallIndirect { .. } => {
                    open = false;
                    break;
                }
                _ => {}
            }
        }
        if open {
            for s in f.successors(x) {
                if !f.blocks[s.index()].cold && !seen.contains(&s) {
                    seen.push(s);
                    work.push((s, 0));
                }
            }
        }
    }
    false
}

/// Inlines the profitable direct calls of `f`. Returns its original cost
/// when it grows, for the cost model of callers that may copy this body.
/// What [`inline_into`] reports besides the size before inlining (see the fields of [`Done`]).
#[derive(Default)]
struct InlineOut {
    late: SmallVec<[FuncId; 2]>,
    repeat_capped: SmallVec<[FuncId; 2]>,
}

fn inline_into(
    f: &mut Function,
    decls: &ModuleDecls,
    callees: &Callees<'_>,
    level: OptLevel,
    caller_size: u8,
    out: &mut InlineOut,
) -> Option<usize> {
    let fid = callees.caller;
    let info = callees.info;
    let InlineOut { late, repeat_capped: capped_out } = out;
    // Quick exit: `pre_opt` bodies only revisit single-site local, xcrate, or PGO-hot callees.
    let pre = f.pre_opt;
    let xlimit = XCRATE_THRESHOLD;
    let xcrate = |g: FuncId| pre && xlimit > 0 && decls.from_another_module(fid, g);
    let judged = |g: FuncId| pre && !(decls.func(g).linkage == Linkage::Local && info.call_sites[g.index()] == 1 && !info.addr_taken.contains(g.index())) && !xcrate(g);
    let has_pgo_hot_site = crate::pgo::has_hot_pgo(f)
        && f.layout.iter().any(|&b| classify_pgo_site(f, b, info).is_hot());
    let any = callees.direct.iter().any(|&g| callees.get(g).is_some() && (!judged(g) || has_pgo_hot_site));
    if !any {
        return None;
    }
    let orig_size = crate::inline::inline_cost(f).max(1);
    let max_size = if level == OptLevel::O1 {
        (orig_size * 2).max(orig_size + 600).min(O1_MAX_CALLER_SIZE)
    } else {
        (orig_size * 4).max(orig_size + 3000).min(MAX_CALLER_SIZE)
    };
    let mut size = orig_size;
    let mut caller_slot_bytes: u32 = f.slots.iter().fold(0u32, |acc, s| acc.saturating_add(s.size));

    // Without a backward edge in the layout there is no loop.
    let (mut depth, mut loop_cond, mut loop_rare): (Vec<u32>, Vec<bool>, Vec<u8>) = if crate::util::may_have_loops(f) {
        let ana = crate::util::analyses_loops(f);
        let li = ana.li();
        let dt = ana.dt();
        let depth: Vec<u32> = (0..f.blocks.len()).map(|b| li.loop_depth(Block::new(b))).collect();
        let mut loop_cond = vec![false; f.blocks.len()];
        if !li.loops.is_empty() {
            let mut latches: Vec<SmallVec<[Block; 2]>> = Vec::with_capacity(li.loops.len());
            for lp in &li.loops {
                let mut ls = SmallVec::new();
                for &p in ana.cfg.preds(lp.header) {
                    if dt.is_reachable(p) && dt.dominates(lp.header, p) {
                        ls.push(p);
                    }
                }
                latches.push(ls);
            }
            for &b in &f.layout {
                if let Some(li_idx) = li.block_loop[b.index()] {
                    let ls = &latches[li_idx as usize];
                    if !ls.is_empty() && !ls.iter().all(|&p| dt.dominates(b, p)) {
                        loop_cond[b.index()] = true;
                    }
                }
            }
        }
        let loop_rare = if level >= OptLevel::O2 {
            loop_rare_blocks(f, decls, dt, li)
        } else {
            Vec::new()
        };
        (depth, loop_cond, loop_rare)
    } else {
        (vec![0; f.blocks.len()], vec![false; f.blocks.len()], Vec::new())
    };

    // Cleanup code (see `CLEANUP_THRESHOLD`); the blocks inlined there
    // are cleanup code as well.
    // Rarely executed blocks (see `rare_blocks`); the blocks inlined there
    // are as rare.
    let hot_fn = info.loop_called.contains(fid.index())
        || info.rec_called.contains(fid.index())
        || info.family_size[info.family[fid.index()] as usize] > 1;
    let nonhot_few = caller_size == 0 && info.few_limit && info.benefit && orig_size >= NONHOT_WRAPPER && !hot_fn && info.call_sites[fid.index()] <= O3_FEW_SITES;
    let mut rare: Vec<u8> = if level >= OptLevel::O3 {
        rare_blocks(f, decls)
    } else {
        Vec::new()
    };
    let mut in_pad: Vec<bool> = if decls.unwind { forge_ir::unwind::cleanup_blocks(f) } else { Vec::new() };
    let mut after: FxHashMap<Block, SmallVec<[Block; 4]>> = FxHashMap::default();
    let mut terminate_pads = TerminatePadCache::for_function(f, decls);
    // Visit hotter blocks before rare/conditional switch arms so caller growth
    // and `REPEAT_MAX` budgets go to hot sites first. Within each tier, keep
    // layout order.
    let mut work: Vec<Block> = if crate::pgo::has_hot_pgo(f) {
        // Visit hottest PGO blocks first (popped from back of `work`) so caller
        // growth and repeat budgets go to genuinely hot call sites first.
        let mut ordered: Vec<(u64, usize, Block)> = f
            .layout
            .iter()
            .enumerate()
            .map(|(idx, &b)| {
                let c = f.pgo_block_counts.get(b.index()).copied().unwrap_or(0);
                let sort_c = if c == crate::pgo::PGO_COUNT_UNKNOWN { 0 } else { c };
                (sort_c, idx, b)
            })
            .collect();
        ordered.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
        ordered.into_iter().map(|(_, _, b)| b).collect()
    } else if !rare.is_empty() || !loop_rare.is_empty() || loop_cond.iter().any(|&c| c) || (level == OptLevel::O1 && depth.iter().any(|&d| d > 0)) {
        // Explicit cases of a wide switch with a non-cold default are visited
        // after its default region (e.g. `match c { '*' => ..., _ => push(c) }`).
        let mut switch_case = vec![false; f.blocks.len()];
        let mut switch_default = vec![false; f.blocks.len()];
        let mut default_roots: SmallVec<[Block; 4]> = SmallVec::new();
        let mut case_roots: SmallVec<[Block; 8]> = SmallVec::new();
        for &b in &f.layout {
            if let Some(InstData::Switch { table, .. }) = f.terminator(b).map(|t| f.inst(t)) {
                let sw = &f.switches[table.index()];
                if sw.cases.len() >= 4 && !is_cold_block(f, sw.default.block, decls) {
                    if !switch_default[sw.default.block.index()] {
                        switch_default[sw.default.block.index()] = true;
                        default_roots.push(sw.default.block);
                    }
                    for &(_, bc) in &sw.cases {
                        if bc.block != sw.default.block && !switch_case[bc.block.index()] {
                            switch_case[bc.block.index()] = true;
                            case_roots.push(bc.block);
                        }
                    }
                }
            }
        }
        if !default_roots.is_empty() {
            let ana = crate::util::analyses_dom(f);
            let dt = ana.dt();
            let mark_dom = |roots: &[Block], dst: &mut [bool], blocked: &[bool]| {
                for &root in roots {
                    if !dt.is_reachable(root) {
                        continue;
                    }
                    let mut stack: SmallVec<[Block; 8]> = SmallVec::new();
                    stack.push(root);
                    while let Some(x) = stack.pop() {
                        dst[x.index()] = true;
                        for &child in &dt.children[x.index()] {
                            if !blocked[child.index()] && !dst[child.index()] && !is_cold_block(f, child, decls) {
                                stack.push(child);
                            }
                        }
                    }
                }
            };
            mark_dom(&default_roots, &mut switch_default, &switch_case);
            mark_dom(&case_roots, &mut switch_case, &switch_default);
        }
        let mut ordered: Vec<(u8, Block)> = f
            .layout
            .iter()
            .copied()
            .map(|b| {
                let r = if depth.get(b.index()).copied().unwrap_or(0) > 0 {
                    loop_rare.get(b.index()).copied().unwrap_or(0)
                } else {
                    rare.get(b.index()).copied().unwrap_or(0)
                };
                let lc = loop_cond.get(b.index()).copied().unwrap_or(false);
                let d = depth.get(b.index()).copied().unwrap_or(0);
                let is_def = switch_default[b.index()] && !switch_case[b.index()];
                let is_case = switch_case[b.index()];
                let prio = if d > 0 && !lc && r == 0 && !is_case {
                    0
                } else if r == 0 && !lc && !is_case {
                    1
                } else if r == 0 && is_def {
                    2
                } else if r == 0 && !is_case {
                    3
                } else if r == 1 && !is_case {
                    4
                } else if is_def {
                    5
                } else if r >= 3 {
                    7
                } else {
                    6
                };
                (prio, b)
            })
            .collect();
        ordered.sort_by_key(|&(prio, _)| prio);
        ordered.into_iter().rev().map(|(_, b)| b).collect()
    } else {
        f.layout.iter().rev().copied().collect()
    };
    // Blocks reached past constant branches; the others are never looked at (see `mark_live`).
    let mut live = vec![false; f.blocks.len()];
    if let Some(entry) = f.entry_block() {
        mark_live(f, &[entry], &mut live);
    }
    // Copies still allowed of callees a body inlined here kept as calls for `REPEAT_MAX`, as many as its cut-away part could hold.
    let mut reopened: SmallVec<[(FuncId, u32); 4]> = SmallVec::new();
    // Loop depth of the blocks of such a body (the others have the depth of their call site).
    let mut real_depth: FxHashMap<Block, u32> = FxHashMap::default();
    let mut changed = false;
    let mut count = 0usize;
    // Blocks of a body inlined for its dropped result: their calls were
    // judged in the callee and are looked at again only for the same reason
    // (the error constructor inside the parser that was just inlined).
    let mut dropped_only: rustc_hash::FxHashSet<Block> = Default::default();
    // Blocks of such a body (and what follows the calls inlined in them).
    let mut nested: rustc_hash::FxHashSet<Block> = Default::default();
    // Blocks of a body inlined at a call with constant arguments: a call
    // in them that the callee turned down is looked at again when it now
    // has constant arguments that cut its callee down (`pruned_cost`).
    let mut pruned_only: rustc_hash::FxHashSet<Block> = Default::default();
    // Blocks cloned from a callee whose body retained calls blocked by
    // `target_features_compatible` into a caller with strictly wider target
    // features: revisit for full inlining (even under `pre_opt`).
    let mut feature_reopened: rustc_hash::FxHashSet<Block> = Default::default();
    let mut dinfo: Option<DropInfo> = None;
    let mut key_home = None;
    let mut big: Option<CallerInfo> = None;
    // Copies taken per callee (see `REPEAT_MAX`).
    let mut repeats: FxHashMap<FuncId, u32> = FxHashMap::default();
    // The first block of the run each block belongs to (itself when absent):
    // blocks joined by a jump that is the only way in, and what follows an
    // inlined call. They all run when the first does.
    let mut runs = jump_runs(f);
    let run_of = |runs: &FxHashMap<Block, Block>, b: Block| runs.get(&b).copied().unwrap_or(b);
    // The runs a counted copy of each callee was taken in.
    let mut run_copies: SmallVec<[(FuncId, Block); 8]> = SmallVec::new();
    // Cost of the shared bodies copied outside loops (see `LARGE_CALLER`).
    let mut copies = 0usize;
    // What the footprint budget has been charged (see `FOOTPRINT_MIN`).
    let mut footprint_copies = 0usize;
    // Extra cost and per-callee copy counts spent past `max_size` for small
    // acyclic leaves in explicit `#[target_feature]` callers.
    let mut feature_caller_leaf_cost = 0usize;
    let mut feature_caller_leaf_copies: FxHashMap<FuncId, u32> = FxHashMap::default();
    let cold_wasm_o3 = decls.ptr_32 && level >= OptLevel::O3;
    let is_cold_callee = |g: FuncId| {
        let gd = decls.func(g);
        gd.cold || gd.noreturn || (cold_wasm_o3 && callees.get(g).is_some_and(|d| d.cold_return))
    };
    let cold_caller = cold_wasm_o3 && (decls.func(fid).cold || returns_through_cold_with(f, decls, &is_cold_callee));
    // Error blocks (see `error_blocks`); the blocks inlined there are
    // error blocks too.
    let mut errs: Vec<bool> = if caller_size == 0 && info.benefit { error_blocks(f, decls) } else { Vec::new() };
    // Only small callers can take a first dropped-result callee. A larger
    // caller therefore has no nested dropped-result sites to revisit either.
    let mut swept = level < OptLevel::O2 || caller_size > 0 || orig_size > DROPPED_RESULT_CALLER;
    loop {
        let Some(b) = work.pop() else {
            if swept {
                break;
            }
            // The destructor of a result is often a call itself (drop
            // glue), inlined after the call that produced the result was
            // looked at: one more sweep, for dropped results only.
            swept = true;
            if !changed {
                break;
            }
            let mut all: Vec<Block> = Vec::new();
            let mut stack: Vec<Block> = f.layout.iter().rev().copied().collect();
            while let Some(x) = stack.pop() {
                all.push(x);
                if let Some(list) = after.get(&x) {
                    stack.extend(list.iter().rev().copied());
                }
            }
            dropped_only.extend(all.iter().copied());
            work.extend(all.into_iter().rev());
            continue;
        };
        if !live[b.index()] || terminate_pads.is_committed(b) {
            continue;
        }
        let pgo_site = classify_pgo_site(f, b, info);
        let pgo_hot = pgo_site.is_hot();
        let cold_block = is_cold_block_with(f, b, decls, &is_cold_callee);
        let only = dropped_only.contains(&b);
        let block_ponly = pruned_only.contains(&b);
        let block_freopen = feature_reopened.contains(&b);
        let pad = in_pad.get(b.index()).copied().unwrap_or(false);
        let mut pick = None;
        let mut shared_copy = false;
        let mut footprint_charge = 0usize;
        let mut picked_feature_caller_leaf = false;
        for (pos, &i) in f.block_insts(b).iter().enumerate() {
            if let InstData::Call { callee, args } = *f.inst(i) {
                if judged(callee) && !pgo_hot && !block_freopen {
                    continue;
                }
                let reopen = block_ponly && reopened.iter().any(|&(g, n)| g == callee && n > 0);
                let lvl_depth = if reopen { real_depth.get(&b).copied() } else { None }.unwrap_or_else(|| depth.get(b.index()).copied().unwrap_or(0));
                let d = decls.func(callee);
                let Some(dn) = inline_candidate(decls.func(fid), f, callee, d, decls, callees, lvl_depth) else { continue };
                if !call_matches_signature(f, i, args, &dn.body.sig) {
                    continue;
                }
                let nconst = f.list(args).iter().filter(|&&a| f.value_inst_data(a).is_some_and(|d| matches!(d, InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::SymbolAddr { .. } | InstData::StackAddr { .. }))).count();
                let consts: SmallVec<[(usize, u128); 2]> =
                    f.list(args).iter().enumerate().filter_map(|(k, &a)| Some((k, f.iconst_value(f.resolve(a))? as u128))).collect();
                // A call its callee kept only for `REPEAT_MAX` is judged like any other.
                let ponly = block_ponly && !reopen;
                if ponly && consts.is_empty() {
                    continue;
                }
                // Inside a cold/error-only caller on wasm32, allow single-site
                // non-looping helpers (which eliminate the callee) and tiny
                // wrappers, but never duplicate multi-site or looping bodies.
                let cold = cold_block
                    || (cold_caller
                        && !(d.linkage == Linkage::Local
                            && info.call_sites[callee.index()] == 1
                            && !info.addr_taken.contains(callee.index())
                            && !dn.has_loop)
                        && (dn.has_loop || dn.cost > SIZE_THRESHOLD));
                let resolved_callback = resolves_callback(f, f.list(args), &dn.specializes);
                let mut choice = if only { None } else { should_inline(fid, callee, decls, info, dn, level, caller_size, orig_size, cold && !pad, lvl_depth, nconst, &consts, ponly, false, pgo_site, resolved_callback) };
                // Whether `choice` takes a SIMD feature leaf: judged by what
                // this site keeps of the body (see `Done::is_simd_feature_leaf_at`).
                let feature_leaf_site = |choice: Option<(usize, bool)>| choice.is_some_and(|(cost, partial)| dn.is_simd_feature_leaf_site(d, cost, partial));
                // The partial plan in `choice` is the callee's `cold_tail`.
                let mut cold_tail = false;
                if choice.is_none() && !pgo_site.is_cold() && !only && !ponly && lvl_depth == 0 && nonhot_few && !cold && !pad
                    && !d.cold && !d.noreturn
                    && dn.partial.is_none()
                    && (!xcrate(callee) || dn.cost <= COLD_TAIL_MAX)
                    && let Some(c) = shared_cold_tail_cost(dn, info.call_sites[callee.index()]).filter(|&c| c <= O3_FEW_NONHOT_THRESHOLD)
                {
                    choice = Some((c, true));
                    cold_tail = true;
                }
                let rtier = rare.get(b.index()).copied().unwrap_or(0);
                let is_rare = !pgo_hot && (rtier >= 2 || (rtier >= 1 && nonhot_few));
                if level >= OptLevel::O3 && lvl_depth == 0 && is_rare {
                    let d = decls.func(callee);
                    let single = d.linkage == Linkage::Local && info.call_sites[callee.index()] == 1 && !info.addr_taken.contains(callee.index());
                    if d.inline != InlineHint::Always {
                        if single {
                            if rtier >= 3
                                && crate::options().inline_threshold.is_none()
                                && (size >= BIG_CALLER || caller_slot_bytes >= RARE_SINGLE_CALLER_SLOTS)
                                && let Some((cost, partial)) = choice
                            {
                                // A dispatcher that a loop or a recursion runs keeps
                                // its straight-line arms (see `RARE_SINGLE_HOT_LOOP`).
                                let heavy = if hot_fn {
                                    dn.has_loop && cost > RARE_SINGLE_HOT_LOOP
                                } else {
                                    cost > O3_THRESHOLD
                                        || dn.has_loop
                                        || dn.slot_bytes >= RARE_SINGLE_CALLEE_SLOTS
                                        || (!dn.is_leaf() && cost > O2_THRESHOLD)
                                };
                                if heavy {
                                    let base_limit = if hot_fn {
                                        RARE_SINGLE_HOT_LOOP
                                    } else if dn.slot_bytes >= RARE_SINGLE_CALLEE_SLOTS || dn.has_loop {
                                        RARE_SINGLE_HEAVY_THRESHOLD
                                    } else {
                                        RARE_SINGLE_THRESHOLD
                                    };
                                    let limit = base_limit + 4 * nconst;
                                    if cost > limit && (partial || !dn.fits(limit)) {
                                        choice = dn.partial.as_ref().filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true));
                                    }
                                }
                            }
                        } else {
                            let limit = O2_THRESHOLD * if d.inline == InlineHint::Hint { 2 } else { 1 } + 4 * nconst;
                            choice = choice.filter(|&(cost, partial)| cost <= limit || (!partial && dn.fits(limit)));
                        }
                    }
                }
                // Guard rare/conditional loop branches against heavy non-leaf/stack helpers.
                let is_loop_cond = loop_cond.get(b.index()).copied().unwrap_or(false);
                let lrtier = loop_rare.get(b.index()).copied().unwrap_or(0);
                if level >= OptLevel::O2
                    && lvl_depth > 0
                    && !pgo_hot
                    && !cold
                    && !pad
                    && !ponly
                    && crate::options().inline_threshold.is_none()
                    && choice.is_some_and(|(_, partial)| !partial)
                    && decls.func(callee).inline != InlineHint::Always
                {
                    let d = decls.func(callee);
                    let (cost, _) = choice.unwrap();
                    let huge_caller = size >= LOOP_COND_HUGE_CALLER || caller_slot_bytes >= LOOP_COND_HUGE_SLOTS;
                    let loop_limit = if resolved_callback && caller_size == 0 && dn.slot_bytes < RARE_LOOP_SLOT_LIMIT {
                        Some(220 + 4 * nconst)
                    } else if lrtier >= 2 || (lrtier >= 1 && huge_caller) {
                        let base_limit = if dn.has_loop {
                            RARE_LOOP_NONLEAF_THRESHOLD
                        } else if !dn.is_leaf() {
                            if d.inline == InlineHint::Hint && !dn.has_indirect_call && dn.non_cold_calls <= 1 && dn.slot_bytes < RARE_LOOP_SLOT_LIMIT {
                                RARE_LOOP_HINT_THRESHOLD
                            } else if d.drop_glue && ends_meet(dn, big.get_or_insert_with(|| caller_info(f, decls, callees))) {
                                GLUE_THRESHOLD
                            } else {
                                RARE_LOOP_NONLEAF_THRESHOLD
                            }
                        } else if dn.slot_bytes >= RARE_LOOP_SLOT_LIMIT {
                            RARE_LOOP_NONLEAF_THRESHOLD
                        } else {
                            RARE_LOOP_LEAF_THRESHOLD
                        };
                        Some(base_limit + 4 * nconst)
                    } else if is_loop_cond
                        && d.inline == InlineHint::None
                        && !dn.is_leaf()
                        && dn.predicate_path.is_none()
                        && (size >= LOOP_COND_CALLER || caller_slot_bytes >= LOOP_COND_HUGE_SLOTS)
                    {
                        if dn.slot_bytes >= LOOP_COND_SLOT_BYTES
                            || (caller_slot_bytes >= LOOP_COND_HUGE_SLOTS && dn.slot_bytes >= RARE_LOOP_SLOT_LIMIT)
                        {
                            Some(LOOP_COND_SLOT_CALLEE + 4 * nconst)
                        } else if dn.body.layout.len() >= 16 && (dn.has_loop || dn.allocs || huge_caller) {
                            Some(LOOP_COND_LARGE_NONLEAF + 4 * nconst)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(limit) = loop_limit
                        && cost > limit
                        && !dn.fits(limit)
                    {
                        choice = dn.partial.as_ref().filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true));
                    }
                }
                // A large caller, outside its loops (see `BIG_CALLER`).
                if level >= OptLevel::O3 && lvl_depth == 0 && !pgo_hot && size > BIG_CALLER && choice.is_some_and(|(cost, _)| cost > BIG_CALLER_THRESHOLD) {
                    let d = decls.func(callee);
                    let single = d.linkage == Linkage::Local && info.call_sites[callee.index()] == 1 && !info.addr_taken.contains(callee.index());
                    let ci = big.get_or_insert_with(|| caller_info(f, decls, callees));
                    if ci.settled && !(ci.single && size <= BIG_SINGLE_CALLER) && !single && d.inline != InlineHint::Always && !(ends_meet(dn, ci) && choice.is_some_and(|(cost, _)| cost <= BIG_CALLER_MEET)) {
                        let base = if dn.allocs || dn.frees { BIG_CALLER_THRESHOLD } else { BIG_PLAIN_CALLER_THRESHOLD };
                        let limit = base * if d.inline == InlineHint::Hint { 2 } else { 1 } + 4 * nconst;
                        let keep_shared = dn.costly_to_duplicate
                            && !ci.single
                            && decls.func(fid).inline != InlineHint::Always
                            && nconst == 0
                            && !f.list(args).iter().any(|&a| {
                                slot_of(f, a).is_some()
                                    || matches!(f.value_inst_data(a), Some(InstData::Vconst { .. } | InstData::TlsAddr { .. }))
                            });
                        choice = match choice {
                            Some((cost, false)) if keep_shared || (cost > limit && !dn.fits(limit)) => dn.partial.as_ref().filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true)),
                            c => c.filter(|&(cost, partial)| cost <= limit || (!partial && dn.fits(limit))),
                        };
                    }
                }
                // A body that stays shared, copied outside the loops of a
                // large caller (see `LARGE_CALLER`).
                shared_copy = false;
                footprint_charge = 0;
                let mut capped = false;
                // The full copy a footprint-charged site would take, and
                // what survives of it once asked (see `FOOTPRINT_MIN`).
                let mut charged: Option<(usize, Option<usize>)> = None;
                if level >= OptLevel::O3 && lvl_depth == 0 && !pgo_hot && choice.is_some_and(|(cost, partial)| !partial && cost > REPEAT_COST) {
                    let d = decls.func(callee);
                    let single = d.linkage == Linkage::Local && info.call_sites[callee.index()] == 1 && !info.addr_taken.contains(callee.index());
                    shared_copy = !single && d.inline != InlineHint::Always;
                    let shared_limit = if d.inline == InlineHint::Hint { SHARED_HINT } else { SHARED_THRESHOLD };
                    let large = size >= LARGE_CALLER && choice.is_some_and(|(cost, _)| cost > LARGE_CALLER_SPENT);
                    capped = shared_copy && info.share_callees && choice.is_some_and(|(cost, _)| cost > shared_limit);
                    let hint_exempt = d.inline == InlineHint::Hint && choice.is_some_and(|(cost, _)| cost <= O3_THRESHOLD);
                    let footprint_site = shared_copy
                        && info.footprint
                        && !hint_exempt
                        && orig_size >= FOOTPRINT_WRAPPER
                        && info.effective_sites(callee, d) >= FOOTPRINT_SITES
                        && !f.list(args).iter().any(|&a| {
                            matches!(f.value_inst_data(a), Some(InstData::Vconst { .. } | InstData::TlsAddr { .. }))
                        });
                    if footprint_site {
                        charged = choice.map(|(cost, _)| (cost, None));
                    }
                    let over = footprint_site && choice.is_some_and(|(cost, _)| footprint_copies + cost > orig_size.max(FOOTPRINT_MIN));
                    if capped || (shared_copy && large) || over {
                        let limit = match (d.inline == InlineHint::Hint, copies > orig_size.max(LARGE_CALLER_COPIES)) {
                            _ if !large => shared_limit,
                            (false, false) => LARGE_CALLER_THRESHOLD,
                            (true, false) => LARGE_CALLER_HINT,
                            (false, true) => LARGE_CALLER_SPENT,
                            (true, true) => LARGE_CALLER_HINT_SPENT,
                        };
                        let limit = if capped { limit.min(shared_limit) } else { limit };
                        let limit = if over { limit.min(FOOTPRINT_LIMIT) } else { limit };
                        let ci = big.get_or_insert_with(|| caller_info(f, decls, callees));
                        choice = choice
                            .filter(|&(cost, _)| {
                                dn.predicate_path.is_some() || {
                                    let left = surviving_cost(f, f.list(args), dn, &consts, cost, ends_meet(dn, ci), decls);
                                    if let Some(c) = charged.as_mut() {
                                        c.1 = Some(left);
                                    }
                                    left <= limit
                                }
                            })
                            .or_else(|| dn.partial.as_ref().filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true)));
                        // Past the footprint budget, try a replayable cold tail
                        // if the full copy and generic partial plan do not fit.
                        if over && choice.is_none() && (!xcrate(callee) || dn.cost <= COLD_TAIL_MAX) {
                            choice = replayable_cold_tail(dn).filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true));
                            cold_tail = choice.is_some();
                        }
                    }
                }
                if pad && decls.func(callee).inline != InlineHint::Always {
                    choice = choice.filter(|&(cost, partial)| !partial && cost <= CLEANUP_THRESHOLD);
                }
                if choice.is_some()
                    && xcrate(callee)
                    && decls.func(callee).inline != InlineHint::Always
                    && !feature_leaf_site(choice)
                {
                    let d = decls.func(callee);
                    let single = d.linkage == Linkage::Local && info.call_sites[callee.index()] == 1 && !info.addr_taken.contains(callee.index());
                    if !single {
                        let xlimit = if pgo_site == PgoSite::VeryHot {
                            PGO_XCRATE_VERY_HOT
                        } else if pgo_site == PgoSite::Hot {
                            PGO_XCRATE_HOT
                        } else if lvl_depth != 0 && loop_key_predicate(f, args, &dn.body, &depth, lvl_depth, &mut key_home) {
                            O2_THRESHOLD + O2_THRESHOLD / 2
                        } else if level >= OptLevel::O3 && !decls.ptr_32 && !pgo_site.is_cold() {
                            if lvl_depth != 0 {
                                if dn.is_leaf() && !dn.has_loop {
                                    if d.inline == InlineHint::Hint { 72 } else { 48 }
                                } else if !dn.has_loop {
                                    if d.inline == InlineHint::Hint { 48 } else { 32 }
                                } else if dn.is_leaf() {
                                    40
                                } else {
                                    16
                                }
                            } else if !cold && !pad && !is_rare {
                                let hot_caller = info.loop_called.contains(fid.index());
                                if !dn.has_loop {
                                    if dn.is_leaf() {
                                        if d.inline == InlineHint::Hint {
                                            56
                                        } else if dn.slot_bytes == 0 && (hot_caller || (nconst > 0 && orig_size <= 48)) {
                                            48
                                        } else if nconst > 0 {
                                            24
                                        } else {
                                            20
                                        }
                                    } else if d.inline == InlineHint::Hint {
                                        24
                                    } else {
                                        xlimit
                                    }
                                } else if dn.is_leaf()
                                    && (info.call_sites[callee.index()] <= 16
                                        || (dn.slot_bytes == 0 && (nconst >= 1 || (hot_caller && orig_size <= 96))))
                                {
                                    36
                                } else {
                                    xlimit
                                }
                            } else {
                                xlimit
                            }
                        } else {
                            xlimit
                        };
                        let xlimit = if caller_size == 0
                            && level >= OptLevel::O2
                            && !decls.ptr_32
                            && !pgo_site.is_cold()
                            && !cold
                            && !pad
                            && decls.func(fid).explicit_target_features
                            && dn.is_leaf()
                            && !dn.has_loop
                            && dn.slot_bytes == 0
                        {
                            let leaf_limit = if lvl_depth > 0 || info.loop_called.contains(fid.index()) {
                                REPEAT_COST
                            } else {
                                REPEAT_NOLOOP_COST
                            };
                            if dn.cost <= leaf_limit { xlimit.max(leaf_limit) } else { xlimit }
                        } else {
                            xlimit
                        };
                        let xfast = if level >= OptLevel::O3 && !decls.ptr_32 && !pgo_site.is_cold() && !cold && !pad && !is_rare && !dn.has_loop {
                            xlimit.max(16)
                        } else {
                            xlimit
                        };
                        choice = match choice {
                            Some((cost, false)) if cost > xlimit => {
                                let pruned = if level >= OptLevel::O3
                                    && !decls.ptr_32
                                    && !pgo_site.is_cold()
                                    && !cold
                                    && !pad
                                    && !is_rare
                                    && !consts.is_empty()
                                    && !dn.has_loop
                                    && dn.slot_bytes == 0
                                {
                                    let left = pruned_cost(&dn.body, &consts, decls, &dn.unrolled);
                                    (left <= xlimit.max(24)).then_some((left, false))
                                } else {
                                    None
                                };
                                if pruned.is_some() {
                                    pruned
                                } else {
                                    let plan = dn.partial.as_ref().filter(|p| p.fast_cost <= xfast);
                                    cold_tail = plan.is_none();
                                    plan.or(dn.cold_tail.as_ref().filter(|p| dn.partial.is_none() && dn.cost <= COLD_TAIL_MAX && p.fast_cost <= xfast))
                                        .map(|p| (p.fast_cost, true))
                                }
                            }
                            c => c.filter(|&(cost, _)| cost <= xlimit),
                        };
                    }
                }
                // On wasm32, outside loops and in callers never invoked from a
                // loop, duplicating an unhinted looping helper across many call
                // sites bloats code size without loop payoff.
                if decls.ptr_32
                    && level >= OptLevel::O3
                    && lvl_depth == 0
                    && !info.loop_called.contains(fid.index())
                    && choice.is_some_and(|(cost, partial)| !partial && cost > 12)
                    && info.call_sites[callee.index()] >= MANY_SITES
                    && decls.func(callee).inline == InlineHint::None
                    && dn.has_loop
                {
                    choice = None;
                }
                // A callee with many call sites (see `MANY_SITES`).
                if lvl_depth == 0
                    && !pgo_hot
                    && info.call_sites[callee.index()] >= MANY_SITES
                    && decls.func(callee).inline != InlineHint::Always
                    && !feature_leaf_site(choice)
                {
                    let d = decls.func(callee);
                    let base = if level >= OptLevel::O3 && crate::options().inline_threshold.is_none() && !(resolved_callback && caller_size == 0) {
                        if !decls.ptr_32 && !hot_fn && orig_size >= BIG_CALLER && nconst == 0
                            && !dn.is_leaf()
                        {
                            REPEAT_NOLOOP_COST
                        } else if d.inline == InlineHint::Hint && !dn.is_leaf() {
                            MANY_SITES_O3_NONLEAF_HINT_THRESHOLD
                        } else {
                            MANY_SITES_O3_THRESHOLD
                        }
                    } else {
                        MANY_SITES_THRESHOLD
                    };
                    let limit = base + 4 * nconst;
                    if let Some((cost, partial)) = choice
                        && cost > limit
                        && (partial || !dn.fits(limit))
                    {
                        choice = dn.partial.as_ref()
                            .filter(|p| p.fast_cost <= limit)
                            .map(|p| (p.fast_cost, true));
                    }
                }
                // Outside loops: drop glue that frees nothing the caller
                // allocated, and shared callees in rare blocks (see
                // `COLD_GLUE_THRESHOLD` and `RARE_SHARED_THRESHOLD`).
                if level >= OptLevel::O2 && lvl_depth == 0 && !pgo_hot && choice.is_some() {
                    let d = decls.func(callee);
                    let single = d.linkage == Linkage::Local && info.call_sites[callee.index()] == 1 && !info.addr_taken.contains(callee.index());
                    if d.inline != InlineHint::Always && !single && info.effective_sites(callee, d) >= 2 {
                        let fits = |choice: Option<(usize, bool)>, limit: usize| {
                            choice.is_some_and(|(cost, partial)| cost <= limit + 4 * nconst || (!partial && dn.fits(limit + 4 * nconst)))
                        };
                        if d.drop_glue {
                            let limit = if orig_size >= BIG_CALLER { BIG_CALLER_GLUE_THRESHOLD } else { COLD_GLUE_THRESHOLD };
                            if !fits(choice, limit) && !ends_meet(dn, big.get_or_insert_with(|| caller_info(f, decls, callees))) {
                                choice = None;
                            }
                        }
                        // An allocation and its release brought together keep
                        // their limit in a rare block too.
                        if level >= OptLevel::O3
                            && is_rare
                            && !fits(choice, RARE_SHARED_THRESHOLD)
                            && choice.is_some()
                            && !dn.is_leaf()
                            && !(resolved_callback && caller_size == 0 && dn.cost <= 220)
                            && !(d.drop_glue && ends_meet(dn, big.get_or_insert_with(|| caller_info(f, decls, callees))))
                        {
                            choice = None;
                        }
                    }
                }
                // What survives of the full copy at this site, once asked
                // (by the footprint rule or a benefit gate), with its cost.
                let mut survived: Option<(usize, usize)> = charged.and_then(|(c, left)| left.map(|l| (c, l)));
                // A large shared copy needs a benefit (see `BENEFIT_COST`).
                let mut gated = false;
                if info.benefit
                    && !cold
                    && !pad
                    && !ponly
                    && choice.is_some_and(|(cost, partial)| !partial && cost > BENEFIT_COST)
                    && info.effective_sites(callee, decls.func(callee)) >= 2
                    && decls.func(callee).inline != InlineHint::Always
                {
                    let d = decls.func(callee);
                    let fam = info.family[callee.index()];
                    // A recursive family, or a directly recursive callee
                    // (looked at last: it walks the body).
                    let recursive_type = || {
                        (info.family_size[fam as usize] > 1 && fam != info.family[fid.index()])
                            || (callee != fid && direct_callees(&dn.body).any(|g| g == callee))
                    };
                    let error = dn.error_path || errs.get(b.index()).copied().unwrap_or(false);
                    if error || d.drop_glue || recursive_type() {
                        let limit = if lvl_depth > 0 { BENEFIT_COST + BENEFIT_COST / 2 } else { BENEFIT_COST };
                        let (cost, _) = choice.unwrap();
                        let benefit = (dn.predicate_path.is_some() && !error) || {
                            let left = survived.filter(|s| s.0 == cost).map_or_else(
                                || {
                                    let ci = big.get_or_insert_with(|| caller_info(f, decls, callees));
                                    surviving_cost(f, f.list(args), dn, &consts, cost, ends_meet(dn, ci), decls)
                                },
                                |s| s.1,
                            );
                            survived = Some((cost, left));
                            if let Some(c) = charged.as_mut().filter(|c| c.0 == cost) {
                                c.1 = Some(left);
                            }
                            left <= limit
                        };
                        if !benefit {
                            gated = true;
                            choice = dn.partial.as_ref().filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true));
                            // Else the fast side of a replayable cold tail, as
                            // the footprint rule does.
                            if choice.is_none() && (!xcrate(callee) || dn.cost <= COLD_TAIL_MAX) {
                                choice = shared_cold_tail_cost(dn, info.call_sites[callee.index()]).filter(|&c| c <= limit).map(|c| (c, true));
                                cold_tail = choice.is_some();
                            }
                        }
                    }
                }
                // Outside loops at O3, penalize copying shared multi-call non-leaf bodies
                // into non-widely-shared callers (tighter when `!hot_fn`).
                if level >= OptLevel::O3
                    && info.few_limit
                    && lvl_depth == 0
                    && !pgo_hot
                    && !cold
                    && !pad
                    && !ponly
                    && info.call_sites[fid.index()] <= O3_FEW_SITES
                    && crate::options().inline_threshold.is_none()
                    && choice.is_some_and(|(cost, partial)| !partial && cost > O2_THRESHOLD)
                {
                    let d = decls.func(callee);
                    let single = d.linkage == Linkage::Local
                        && info.call_sites[callee.index()] == 1
                        && !info.addr_taken.contains(callee.index());
                    let (cost, _) = choice.unwrap();
                    let heavy_nonleaf = if hot_fn {
                        dn.non_cold_calls >= 2 && (cost > O3_THRESHOLD || dn.slot_bytes >= 128)
                    } else {
                        dn.non_cold_calls >= 3
                            || (dn.non_cold_calls >= 2 && (cost > O3_THRESHOLD || dn.slot_bytes >= 64))
                    };
                    let unlocks_features = dn.has_feature_blocked_calls
                        && !target_features_compatible(d, &dn.body, decls.func(fid), f, decls);
                    if !single
                        && d.inline != InlineHint::Always
                        && !unlocks_features
                        && heavy_nonleaf
                        && !dn.has_indirect_call
                        && dn.predicate_path.is_none()
                    {
                        let ci = big.get_or_insert_with(|| caller_info(f, decls, callees));
                        let left = survived.filter(|s| s.0 == cost).map_or_else(
                            || surviving_cost(f, f.list(args), dn, &consts, cost, ends_meet(dn, ci), decls),
                            |s| s.1,
                        );
                        survived = Some((cost, left));
                        let calls = dn.non_cold_calls.min(5) as usize;
                        let call_pen = calls * O3_NONLEAF_CALL_PENALTY;
                        let slot_pen = (dn.slot_bytes as usize / 32).min(40);
                        let limit = if d.inline == InlineHint::Hint {
                            if hot_fn { O3_NONLEAF_HINT_LIMIT } else { O3_NONHOT_NONLEAF_HINT_LIMIT }
                        } else {
                            O3_THRESHOLD
                        };
                        if left + call_pen + slot_pen > limit {
                            gated = true;
                            choice = dn.partial.as_ref().filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true));
                            if choice.is_none() && (!xcrate(callee) || dn.cost <= COLD_TAIL_MAX) {
                                choice = shared_cold_tail_cost(dn, info.effective_sites(callee, d))
                                    .filter(|&c| c <= limit)
                                    .map(|c| (c, true));
                                cold_tail = choice.is_some();
                            }
                        }
                    }
                }
                // A mid-size few-site copy needs a benefit (see `FEW_BENEFIT_COST`).
                if info.few_gate
                    && !gated
                    && !pgo_hot
                    && !cold
                    && !pad
                    && !ponly
                    && lvl_depth == 0
                    && orig_size >= FOOTPRINT_WRAPPER
                    && choice.is_some_and(|(cost, partial)| !partial && cost > FEW_BENEFIT_COST)
                    && (2..=O3_FEW_SITES).contains(&info.effective_sites(callee, decls.func(callee)))
                    && matches!(decls.func(callee).inline, InlineHint::None)
                    && !dn.is_leaf()
                    && (big.get_or_insert_with(|| caller_info(f, decls, callees)).settled
                        || size >= LARGE_CALLER)
                {
                    let (cost, _) = choice.unwrap();
                    let limit = FEW_BENEFIT_COST;
                    let benefit = dn.predicate_path.is_some() || {
                        let left = survived.filter(|s| s.0 == cost).map_or_else(
                            || {
                                let ci = big.as_ref().unwrap();
                                surviving_cost(f, f.list(args), dn, &consts, cost, ends_meet(dn, ci), decls)
                            },
                            |s| s.1,
                        );
                        if let Some(c) = charged.as_mut().filter(|c| c.0 == cost) {
                            c.1 = Some(left);
                        }
                        left <= limit
                    };
                    if !benefit {
                        gated = true;
                        choice = dn.partial.as_ref().filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true));
                    }
                }
                // Keep the accepted fast path at a normal call. The whole
                // original body is only needed on its diverging cold side.
                // Leave loops, known arguments and stack scalarization to
                // full inlining.
                if level >= OptLevel::O2 && lvl_depth == 0 && !cold && !pad && !xcrate(callee) && nconst == 0 && f.slots.is_empty()
                    && info.call_sites[callee.index()] >= 3
                    && decls.func(callee).inline != InlineHint::Always
                    && choice.is_some_and(|(_, partial)| !partial)
                    && !f.list(args).iter().any(|&a| matches!(f.value_inst_data(a), Some(InstData::Vconst { .. } | InstData::TlsAddr { .. })))
                    && let Some(cost) = shared_cold_tail_cost(dn, info.call_sites[callee.index()])
                {
                    choice = Some((cost, true));
                    cold_tail = true;
                }
                let mut dropped = false;
                let inner = nested.contains(&b);
                let fits = dn.allocs && if inner {
                    dn.cost <= DROPPED_RESULT_NESTED
                } else {
                    orig_size <= DROPPED_RESULT_CALLER
                };
                // (A call that `SHARED_THRESHOLD` or a benefit gate cut down to
                // its fast side still takes the whole body of a result that is
                // dropped at once.)
                if (choice.is_none() || capped || gated) && choice.is_none_or(|(_, partial)| partial) && !pgo_site.is_cold() && !ponly && level >= OptLevel::O2 && caller_size == 0 && !cold && fits && f.list(args).iter().any(|&a| slot_of(f, a).is_some()) {
                    let di = dinfo.get_or_insert_with(|| drop_info(f, decls));
                    let hit = dropped_at_once(f, decls, di, b, pos, i);
                    if hit {
                        let whole = should_inline(fid, callee, decls, info, dn, level, caller_size, orig_size, cold, lvl_depth, nconst, &consts, false, true, pgo_site, resolved_callback).filter(|&(_, partial)| !partial);
                        dropped = whole.is_some();
                        if dropped {
                            choice = whole;
                        }
                    }
                }
                let feature_leaf = feature_leaf_site(choice);
                if let Some((cost, _)) = choice {
                    let rep_cost = if (lvl_depth == 0 && !info.loop_called.contains(fid.index())) || (decls.ptr_32 && dn.has_loop) {
                        REPEAT_NOLOOP_COST
                    } else {
                        REPEAT_COST
                    };
                    let counted = cost > rep_cost && !dropped && !feature_leaf && decls.func(callee).inline != InlineHint::Always;
                    let hinted_o3_loop = level == OptLevel::O3
                        && caller_size == 0
                        && !decls.ptr_32
                        && lvl_depth > 0
                        && lrtier == 0
                        && !cold
                        && !pad
                        && decls.func(callee).inline == InlineHint::Hint
                        && cost <= REPEAT_HINT_LOOP_COST
                        && dn.slot_bytes <= REPEAT_HINT_LOOP_MAX_SLOTS
                        && dn.non_cold_calls <= REPEAT_HINT_LOOP_MAX_CALLS;
                    let rep_limit = if pgo_site == PgoSite::VeryHot || hinted_o3_loop { REPEAT_MAX + 2 } else { REPEAT_MAX };
                    // (See `REPEAT_MAX` for the sites that run with a copy already taken.)
                    let same_run = rep_cost == REPEAT_COST && run_copies.contains(&(callee, run_of(&runs, b)));
                    if counted && !same_run && repeats.get(&callee).copied().unwrap_or(0) >= rep_limit {
                        choice = None;
                        if !capped_out.contains(&callee) {
                            capped_out.push(callee);
                        }
                    }
                }
                if choice.is_some() && catches_in_pad(f, b, &dn.body, decls) {
                    choice = None;
                }
                if let Some((cost, partial)) = choice {
                    let always = decls.func(callee).inline == InlineHint::Always;
                    let d = decls.func(callee);
                    let moved = d.linkage == Linkage::Local && info.call_sites[callee.index()] == 1 && !info.addr_taken.contains(callee.index());
                    // Explicit `#[target_feature]` callers may inline small zero-slot acyclic leaves
                    // past `max_size` (bounded by `FEATURE_CALLER_LEAF_ROOM` and per-callee copy cap)
                    // to avoid `vzeroupper` and vector spills across out-of-line calls.
                    let fits_normal = size + cost <= max_size
                        || ((always || feature_leaf) && size + cost <= 200_000)
                        || (dropped && size + cost <= max_size + DROPPED_RESULT_THRESHOLD)
                        || (moved && size + cost <= (max_size + MOVED_BODY_ROOM).min(MAX_CALLER_SIZE));
                    let leaf_limit = if lvl_depth > 0 || info.loop_called.contains(fid.index()) {
                        REPEAT_COST
                    } else {
                        REPEAT_NOLOOP_COST
                    };
                    let by_feature_caller_leaf = !fits_normal
                        && caller_size == 0
                        && level >= OptLevel::O2
                        && !decls.ptr_32
                        && !pgo_site.is_cold()
                        && !cold
                        && !pad
                        && !partial
                        && decls.func(fid).explicit_target_features
                        && dn.is_leaf()
                        && !dn.has_loop
                        && dn.slot_bytes == 0
                        && dn.cost <= leaf_limit
                        && size + cost <= MAX_CALLER_SIZE
                        && feature_caller_leaf_cost + cost <= FEATURE_CALLER_LEAF_ROOM
                        && feature_caller_leaf_copies.get(&callee).copied().unwrap_or(0)
                            < FEATURE_CALLER_LEAF_MAX_COPIES;
                    if fits_normal || by_feature_caller_leaf {
                        picked_feature_caller_leaf = by_feature_caller_leaf;
                        let admitted_partial = partial;
                        // High fan-out loop helper: keep only fast side of a second replayable guard.
                        let selected = if !admitted_partial
                            && let Some(p) = dn.guard_split.as_deref()
                            && size + cost <= max_size
                            && level == OptLevel::O3
                            && orig_size >= LARGE_CALLER
                            && lvl_depth == 0
                            && !pgo_hot
                            && !cold
                            && !pad
                            && !only
                            && !ponly
                            && !dropped
                            && !resolved_callback
                            && !xcrate(callee)
                            && info.call_sites[fid.index()] <= O3_FEW_SITES
                            && consts.is_empty()
                        {
                            Some(p)
                        } else if admitted_partial {
                            if cold_tail { dn.cold_tail.as_ref() } else { dn.partial.as_ref() }
                        } else {
                            None
                        };
                        // A split keeps the full copy's charge: it occupies
                        // the admission it was judged under.
                        footprint_charge = match charged {
                            Some((c, left)) if !dropped && !admitted_partial && c == cost => left.unwrap_or(cost),
                            _ => 0,
                        };
                        pick = Some((pos, i, callee, dn, cost, admitted_partial, dropped, !consts.is_empty(), selected, lvl_depth));
                        break;
                    }
                }
            }
        }
        let Some((pos, call, callee, dn, cost, admitted_partial, dropped, had_consts, plan, site_depth)) = pick else { continue };
        if picked_feature_caller_leaf {
            feature_caller_leaf_cost += cost;
            *feature_caller_leaf_copies.entry(callee).or_insert(0) += 1;
        }
        if block_ponly && let Some(r) = reopened.iter_mut().find(|r| r.0 == callee && r.1 > 0) {
            r.1 -= 1;
        }
        dinfo = None;
        let body = &dn.body;
        let actual_partial = plan.is_some();
        let slow = plan.map(|p| (p, callee));
        let rep_cost = if (site_depth == 0 && !info.loop_called.contains(fid.index())) || (decls.ptr_32 && dn.has_loop) {
            REPEAT_NOLOOP_COST
        } else {
            REPEAT_COST
        };
        if cost > rep_cost
            && !dropped
            && !dn.is_simd_feature_leaf_site(decls.func(callee), cost, actual_partial)
            && decls.func(callee).inline != InlineHint::Always
        {
            *repeats.entry(callee).or_insert(0) += 1;
            let run = (callee, run_of(&runs, b));
            if !run_copies.contains(&run) {
                run_copies.push(run);
            }
        }
        let (mut blocks, cont) = inline_call_ex(f, b, pos, call, body, slow, Some(decls), Some(&mut terminate_pads));
        // What follows the call runs when the call returns.
        runs.insert(cont, run_of(&runs, b));
        // The calls of the body that are waiting for `inline_late_calls`
        // wait here now.
        for &g in &dn.late {
            if g != fid && !late.contains(&g) {
                late.push(g);
            }
        }
        if !actual_partial {
            for &g in &dn.repeat_capped {
                if g != fid && !capped_out.contains(&g) {
                    capped_out.push(g);
                }
            }
        }
        size += cost;
        if !admitted_partial {
            caller_slot_bytes = caller_slot_bytes.saturating_add(dn.slot_bytes);
        }
        if shared_copy && !admitted_partial {
            copies += cost;
        }
        footprint_copies += footprint_charge;
        count += 1;
        let d = depth.get(b.index()).copied().unwrap_or(0);
        depth.resize(f.blocks.len(), d);
        for &nb in blocks.iter() {
            depth[nb.index()] = d;
        }
        depth[cont.index()] = d;
        let lc = loop_cond.get(b.index()).copied().unwrap_or(false);
        loop_cond.resize(f.blocks.len(), lc);
        for &nb in blocks.iter() {
            loop_cond[nb.index()] = lc;
        }
        loop_cond[cont.index()] = lc;
        if !rare.is_empty() {
            let r = rare[b.index()];
            rare.resize(f.blocks.len(), r);
        }
        if !loop_rare.is_empty() {
            let lr = loop_rare[b.index()];
            loop_rare.resize(f.blocks.len(), lr);
        }
        if !in_pad.is_empty() {
            let p = in_pad[b.index()];
            in_pad.resize(f.blocks.len(), p);
        }
        if !errs.is_empty() {
            let e = errs[b.index()];
            errs.resize(f.blocks.len(), e);
        }
        if let Some(&rd) = real_depth.get(&b) {
            real_depth.insert(cont, rd);
        }
        live.resize(f.blocks.len(), false);
        mark_live(f, &[b], &mut live);
        if block_ponly {
            pruned_only.insert(cont);
        }
        if block_freopen {
            feature_reopened.insert(cont);
        }
        // Reopen cloned blocks for full inlining when `callee` retained calls
        // blocked by `target_features_compatible` and this caller enables
        // strictly more target features that can now unlock them.
        let reopen_features = !only
            && level >= OptLevel::O1
            && dn.has_feature_blocked_calls
            && !target_features_compatible(decls.func(callee), body, decls.func(fid), f, decls);
        if reopen_features {
            if !actual_partial && crate::util::may_have_loops(body) {
                let li = crate::util::analyses_loops(body);
                for (&cb, &nb) in body.layout.iter().zip(blocks.iter()) {
                    depth[nb.index()] = d + li.li().loop_depth(cb);
                }
            }
            for &nb in blocks.iter().rev() {
                feature_reopened.insert(nb);
                work.push(nb);
            }
        }
        if !dropped && !only && level >= OptLevel::O2 {
            let mut reopen_loop = false;
            if d > 0 && !actual_partial && !dn.repeat_capped.is_empty() {
                for &g in &dn.repeat_capped {
                    if let Some(gd) = callees.get(g)
                        && gd.cost <= REPEAT_COST
                        && !(decls.ptr_32 && gd.has_loop)
                    {
                        reopen_loop = true;
                        match reopened.iter_mut().find(|r| r.0 == g) {
                            Some(r) => r.1 = u32::MAX,
                            None => reopened.push((g, u32::MAX)),
                        }
                    }
                }
            }
            if !reopen_features && (had_consts || reopen_loop) {
                for &nb in blocks.iter().rev() {
                    pruned_only.insert(nb);
                    work.push(nb);
                }
            }
            if had_consts {
                let dead_cost: usize = blocks.iter().filter(|nb| !live[nb.index()]).map(|&nb| f.block_insts(nb).iter().map(|&i| inst_cost_with_decls(f, decls, i)).sum::<usize>()).sum();
                let mut granted = false;
                for &g in if actual_partial { &[][..] } else { &dn.repeat_capped[..] } {
                    let fits = dead_cost / callees.get(g).map_or(usize::MAX, |d| d.cost.max(1));
                    let n = fits.min(REPEAT_MAX as usize) as u32;
                    granted |= n > 0;
                    match reopened.iter_mut().find(|r| r.0 == g) {
                        Some(r) => r.1 = r.1.saturating_add(n).min(REPEAT_MAX).max(r.1),
                        None if n > 0 => reopened.push((g, n)),
                        None => {}
                    }
                }
                if granted && crate::util::may_have_loops(body) {
                    let li = crate::util::analyses_loops(body);
                    // A full copy clones the callee's layout in order.
                    for (&cb, &nb) in body.layout.iter().zip(blocks.iter()) {
                        real_depth.insert(nb, d + li.li().loop_depth(cb));
                    }
                }
            }
        }
        if dropped || only {
            if only {
                dropped_only.insert(cont);
            }
            if nested.contains(&b) {
                nested.insert(cont);
            }
            if dropped && !reopen_features {
                for &nb in blocks.iter().rev() {
                    dropped_only.insert(nb);
                    nested.insert(nb);
                    work.push(nb);
                }
            }
        }
        blocks.push(cont);
        after.entry(b).or_default().extend(blocks);
        work.push(cont);
        changed = true;
        if count > 10_000 {
            break;
        }
    }
    if changed {
        // Rebuild the layout: inlined blocks follow their call site.
        let mut layout = Vec::with_capacity(f.blocks.len());
        let mut stack: Vec<Block> = Vec::new();
        for &b in f.layout.iter() {
            stack.push(b);
            while let Some(x) = stack.pop() {
                layout.push(x);
                if let Some(list) = after.get(&x) {
                    for &y in list.iter().rev() {
                        stack.push(y);
                    }
                }
            }
        }
        f.layout = layout;
        // Calls inlined at an invoking call share its landing pad now:
        // one pad block per unwind edge again.
        if decls.unwind {
            forge_ir::unwind::split_unwind_edges(f);
        }
    }
    changed.then_some(orig_size)
}

/// Inlines `callee` at `call` (the `pos`-th instruction of `b`). Returns the
/// cloned blocks (in callee layout order) and the continuation block.
pub fn inline_call(f: &mut Function, b: Block, pos: usize, call: Inst, callee: &Function) -> (SmallVec<[Block; 4]>, Block) {
    inline_call_ex(f, b, pos, call, callee, None, None, None)
}

#[derive(Default)]
struct InlineCloneScratch {
    bmap: Vec<Block>,
    vmap: Vec<Value>,
    smap: Vec<StackSlot>,
    sigmap: Vec<SigRef>,
}

thread_local! {
    static INLINE_CLONE_SCRATCH: std::cell::RefCell<InlineCloneScratch> = const {
        std::cell::RefCell::new(InlineCloneScratch {
            bmap: Vec::new(),
            vmap: Vec::new(),
            smap: Vec::new(),
            sigmap: Vec::new(),
        })
    };
}

#[allow(clippy::too_many_arguments)]
fn inline_call_ex(
    f: &mut Function,
    b: Block,
    pos: usize,
    call: Inst,
    callee: &Function,
    partial: Option<(&Partial, FuncId)>,
    decls: Option<&ModuleDecls>,
    mut terminate_pads: Option<&mut TerminatePadCache>,
) -> (SmallVec<[Block; 4]>, Block) {
    if let Some(cache) = terminate_pads.as_mut() {
        cache.on_inline(b);
    }
    let InstData::Call { args, .. } = *f.inst(call) else { unreachable!() };
    let skip = |cb: Block| partial.is_some_and(|(p, _)| p.region[cb.index()]);
    let args: SmallVec<[Value; 8]> = f.list(args).iter().map(|&v| f.resolve(v)).collect();
    let cold = f.blocks[b.index()].cold;
    // Debug info: the source location of the call (0: none, as without
    // debug info).
    let call_loc = f.locs.get(call.index()).copied().unwrap_or(0);

    // Split the block after the call.
    let tail = f.blocks[b.index()].insts.split_off(pos + 1);
    let popped = f.blocks[b.index()].insts.pop();
    debug_assert_eq!(popped, Some(call));
    let cont = f.create_block();
    f.blocks[cont.index()].insts = tail;
    f.blocks[cont.index()].cold = cold;
    // The call results become the continuation's params (no aliases needed;
    // the call instruction is dropped).
    let results: SmallVec<[Value; 2]> = f.inst_results(call).collect();
    for (k, r) in results.into_iter().enumerate() {
        f.values[r.index()].def = ValueDef::Param(cont, k as u16);
        f.blocks[cont.index()].params.push(r);
    }

    // Clone the callee (room for all of it at once).
    f.blocks.reserve(callee.layout.len() + 1);
    f.insts.reserve(callee.insts.len() + 2);
    f.results.reserve(callee.insts.len() + 2);
    f.values.reserve(callee.values.len());
    f.pool.reserve(callee.pool.len());
    let mut sc = INLINE_CLONE_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    sc.bmap.clear();
    sc.bmap.resize(callee.blocks.len(), Block::INVALID);
    sc.vmap.clear();
    sc.vmap.resize(callee.values.len(), Value::INVALID);
    sc.smap.clear();
    sc.sigmap.clear();
    let InlineCloneScratch { mut bmap, mut vmap, mut smap, mut sigmap } = sc;
    let mut blocks: SmallVec<[Block; 4]> = SmallVec::new();
    for &cb in &callee.layout {
        if skip(cb) {
            continue;
        }
        let nb = f.create_block();
        f.blocks[nb.index()].cold = cold || callee.blocks[cb.index()].cold;
        bmap[cb.index()] = nb;
        blocks.push(nb);
    }
    // Partial: the slow side calls the function itself.
    if let Some((p, fid)) = partial {
        let sb = f.create_block();
        f.blocks[sb.index()].cold = cold;
        // Same params as the slow side's first block (the entry's edge
        // still passes them; unused).
        for &q in callee.block_params(p.slow) {
            f.append_block_param(sb, callee.value_type(q));
        }
        let la = f.make_list(&args);
        let tys: SmallVec<[Type; 2]> = callee.sig.returns.iter().map(|a| a.ty).collect();
        let ci = f.make_inst(InstData::Call { callee: fid, args: la }, &tys);
        f.copy_loc(call, ci);
        f.append_inst(sb, ci);
        if p.diverges {
            // Nothing is live across a call that does not come back.
            f.blocks[sb.index()].cold = true;
            let t = f.make_inst(InstData::Trap { code: TrapCode(1) }, &[]);
            f.append_inst(sb, t);
        } else {
            let rs: SmallVec<[Value; 2]> = f.inst_results(ci).collect();
            let jc = f.block_call(cont, &rs);
            let j = f.make_inst(InstData::Jump { dest: jc }, &[]);
            f.append_inst(sb, j);
        }
        // (Every block of the region the rest can name: a cold-tail plan
        // has several sides, all without params.)
        for (x, _) in p.region.iter().enumerate().filter(|(_, r)| **r) {
            bmap[x] = sb;
        }
        blocks.push(sb);
    }
    // Propagate & scale caller/callee PGO block counts into `cont` and all cloned blocks.
    if !f.pgo_block_counts.is_empty() {
        let site_cnt = f
            .pgo_block_counts
            .get(b.index())
            .copied()
            .unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN);
        if f.pgo_block_counts.len() < f.blocks.len() {
            f.pgo_block_counts.resize(f.blocks.len(), crate::pgo::PGO_COUNT_UNKNOWN);
        }
        f.pgo_block_counts[cont.index()] = site_cnt;
        let callee_has_pgo = !callee.pgo_block_counts.is_empty()
            && callee.pgo_entry_count.is_some_and(|e| e > 0);
        let ce = callee.pgo_entry_count.unwrap_or(0);
        for &cb in &callee.layout {
            if skip(cb) {
                continue;
            }
            let nb = bmap[cb.index()];
            let scaled = if site_cnt == crate::pgo::PGO_COUNT_UNKNOWN {
                crate::pgo::PGO_COUNT_UNKNOWN
            } else if site_cnt == 0 {
                0
            } else if callee_has_pgo {
                let cbc = callee
                    .pgo_block_counts
                    .get(cb.index())
                    .copied()
                    .unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN);
                if cbc == crate::pgo::PGO_COUNT_UNKNOWN {
                    crate::pgo::PGO_COUNT_UNKNOWN
                } else if cbc == 0 {
                    0
                } else {
                    ((u128::from(cbc) * u128::from(site_cnt)) / u128::from(ce))
                        .clamp(1, u128::from(crate::pgo::PGO_COUNT_MAX)) as u64
                }
            } else if f.blocks[nb.index()].cold {
                0
            } else {
                site_cnt
            };
            f.pgo_block_counts[nb.index()] = scaled;
        }
        if let Some((p, _)) = partial {
            let sb = bmap[p.slow.index()];
            let slow_cnt = if site_cnt == 0 || f.blocks[sb.index()].cold {
                0
            } else if site_cnt == crate::pgo::PGO_COUNT_UNKNOWN {
                crate::pgo::PGO_COUNT_UNKNOWN
            } else if callee_has_pgo {
                let cbc = callee
                    .pgo_block_counts
                    .get(p.slow.index())
                    .copied()
                    .unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN);
                if cbc == crate::pgo::PGO_COUNT_UNKNOWN {
                    crate::pgo::PGO_COUNT_UNKNOWN
                } else if cbc == 0 {
                    0
                } else {
                    ((u128::from(cbc) * u128::from(site_cnt)) / u128::from(ce))
                        .clamp(1, u128::from(crate::pgo::PGO_COUNT_MAX)) as u64
                }
            } else {
                0
            };
            f.pgo_block_counts[sb.index()] = slow_cnt;
        }
    }
    let centry = callee.layout[0];
    // The callee's frame lives while the inlined body runs: the slots it
    // brings without lifetime markers of their own (its byval copies too)
    // start before the body and end where it returns, so that the backend
    // can share their storage with the rest of the caller's slots.
    let scope = crate::options().lifetimes;
    let mut scoped_here: SmallVec<[StackSlot; 8]> = SmallVec::new();
    for ((&p, &a), param) in callee.block_params(centry).iter().zip(&args).zip(&callee.sig.params) {
        vmap[p.index()] = if let ArgPurpose::ByVal { size, align } = param.purpose {
            let slot = f.create_stack_slot(size, align);
            let mut state = forge_ir::builder::SsaState::default();
            let mut builder = forge_ir::builder::FunctionBuilder::new(f, &mut state);
            builder.switch_to_block(b);
            if scope {
                builder.lifetime(LifetimeKind::Start, slot);
                scoped_here.push(slot);
            }
            let copy = builder.stack_addr(slot, 0);
            let ptr_ty = builder.func.ptr_ty();
            let len = builder.iconst(ptr_ty, i64::from(size));
            builder.memop(MemOpKind::Copy, copy, a, len);
            copy
        } else {
            a
        };
    }
    for &cb in &callee.layout[1..] {
        if skip(cb) {
            continue;
        }
        for &p in callee.block_params(cb) {
            vmap[p.index()] = f.append_block_param(bmap[cb.index()], callee.value_type(p));
        }
    }
    smap.extend(callee.slots.iter().map(|s| f.create_stack_slot(s.size, s.align)));
    // The callee's buffers now live in the caller's frame: the caller is
    // protected at least as strongly as the callee asked to be.
    f.stack_protector = f.stack_protector.max(callee.stack_protector);
    sigmap.extend(callee.sigs.iter().map(|s| f.import_signature(s.clone())));
    // Number the instructions and their results in layout order first:
    // an operand can be defined in a block that follows its use in layout.
    let cloned_blocks = || callee.layout.iter().copied().filter(|&cb| !skip(cb));
    for cb in cloned_blocks() {
        let dest = &mut f.blocks[bmap[cb.index()].index()].insts;
        let insts = callee.block_insts(cb);
        let first = f.results.len();
        dest.extend((first..first + insts.len()).map(Inst::new));
        for &ci in insts {
            let ni = Inst::new(f.results.len());
            let results = callee.results[ci.index()];
            f.results.push(Results { first: f.values.len() as u32, len: results.len });
            if results.len == 1 {
                let r = Value(results.first);
                vmap[r.index()] = f.make_value(callee.value_type(r), ValueDef::Result(ni, 0));
            } else {
                for k in 0..results.len {
                    let r = Value(results.first + u32::from(k));
                    vmap[r.index()] = f.make_value(callee.value_type(r), ValueDef::Result(ni, k));
                }
            }
        }
    }
    // Pass 2: remap operands directly into `f.pool` (specializing on whether
    // `callee` has aliases so compacted callees skip `callee.resolve`).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn remap_cloned_inst<const HAS_ALIASES: bool>(
        f: &mut Function,
        callee: &Function,
        ci: Inst,
        bmap: &[Block],
        vmap: &[Value],
        smap: &[StackSlot],
        sigmap: &[SigRef],
        cont: Block,
    ) -> InstData {
        let mv = |v: Value| -> Value {
            let src = if HAS_ALIASES { callee.resolve(v) } else { v };
            let r = vmap[src.index()];
            debug_assert!(r.is_valid(), "inline: unmapped value {v} in {}", callee.name);
            r
        };
        let list = |f: &mut Function, l: ValueList| -> ValueList {
            if l.is_empty() {
                return ValueList::EMPTY;
            }
            let start = f.pool.len() as u32;
            f.pool.extend(callee.list(l).iter().map(|&v| mv(v)));
            ValueList { start, len: l.len }
        };
        match *callee.inst(ci) {
            InstData::Call { callee: g, args } => InstData::Call { callee: g, args: list(f, args) },
            InstData::CallIndirect { sig, callee: c, args } => {
                InstData::CallIndirect { sig: sigmap[sig.index()], callee: mv(c), args: list(f, args) }
            }
            InstData::Jump { dest } => {
                InstData::Jump { dest: BlockCall { block: bmap[dest.block.index()], args: list(f, dest.args) } }
            }
            InstData::Brif { cond, then_dest, else_dest } => InstData::Brif {
                cond: mv(cond),
                then_dest: BlockCall { block: bmap[then_dest.block.index()], args: list(f, then_dest.args) },
                else_dest: BlockCall { block: bmap[else_dest.block.index()], args: list(f, else_dest.args) },
            },
            InstData::Switch { arg, table } => {
                let t = &callee.switches[table.index()];
                let mut cases = Vec::with_capacity(t.cases.len());
                for &(v, bc) in &t.cases {
                    cases.push((v, BlockCall { block: bmap[bc.block.index()], args: list(f, bc.args) }));
                }
                let default = BlockCall { block: bmap[t.default.block.index()], args: list(f, t.default.args) };
                let table = f.create_switch(SwitchData { cases, default });
                InstData::Switch { arg: mv(arg), table }
            }
            InstData::Return { args } => {
                InstData::Jump { dest: BlockCall { block: cont, args: list(f, args) } }
            }
            InstData::Invoke { normal, unwind, catch } => InstData::Invoke {
                normal: BlockCall { block: bmap[normal.block.index()], args: list(f, normal.args) },
                unwind: BlockCall { block: bmap[unwind.block.index()], args: list(f, unwind.args) },
                catch,
            },
            InstData::StackAddr { slot, offset } => InstData::StackAddr { slot: smap[slot.index()], offset },
            InstData::Lifetime { kind, slot } => InstData::Lifetime { kind, slot: smap[slot.index()] },
            InstData::Load { ty, flags, addr, offset } if flags.contains(MemFlags::SCOPED) => InstData::Load {
                ty,
                flags: flags.without(MemFlags::SCOPED).without(MemFlags::READONLY),
                addr: mv(addr),
                offset,
            },
            mut d => {
                crate::util::remap_fixed(&mut d, mv);
                d
            }
        }
    }
    let first_clone = f.insts.len();
    if callee.has_aliases() {
        for &ci in cloned_blocks().flat_map(|cb| callee.block_insts(cb)) {
            let d = remap_cloned_inst::<true>(f, callee, ci, &bmap, &vmap, &smap, &sigmap, cont);
            f.insts.push(d);
        }
    } else {
        for &ci in cloned_blocks().flat_map(|cb| callee.block_insts(cb)) {
            let d = remap_cloned_inst::<false>(f, callee, ci, &bmap, &vmap, &smap, &sigmap, cont);
            f.insts.push(d);
        }
    }
    // Debug info: an instruction of the body keeps its source location
    // (the line table has the callee's line; the frame is the caller's,
    // there are no inlined-subroutine records), or has the call's.
    if call_loc != 0 || !callee.locs.is_empty() {
        f.locs.resize(first_clone, 0);
        f.locs.extend(
            cloned_blocks()
                .flat_map(|cb| callee.block_insts(cb))
                .map(|&ci| callee.locs.get(ci.index()).copied().filter(|&l| l != 0).unwrap_or(call_loc)),
        );
    }
    if scope && !smap.is_empty() {
        scope_inlined_slots(f, first_clone, &smap, b, &mut scoped_here);
    }
    if !scoped_here.is_empty() {
        let ends: SmallVec<[Inst; 8]> = scoped_here
            .iter()
            .map(|&slot| f.make_inst(InstData::Lifetime { kind: LifetimeKind::End, slot }, &[]))
            .collect();
        f.blocks[cont.index()].insts.splice(0..0, ends);
    }
    // Enter the inlined body.
    let entry_call = f.block_call(bmap[centry.index()], &[]);
    let j = f.make_inst(InstData::Jump { dest: entry_call }, &[]);
    f.append_inst(b, j);
    // Rewrite invoking calls: inner potentially-unwinding calls now invoke the caller's landing pad.
    if let Some(&t) = f.blocks[cont.index()].insts.last()
        && let InstData::Invoke { normal, unwind, catch } = f.insts[t.index()]
        && f.invoking_call(cont).is_none()
    {
        f.insts[t.index()] = InstData::Jump { dest: normal };
        // Under MSVC EH, a terminate pad (`catch (...)` that neither reads exception nor continues)
        // keeps inner cleanups unpromoted (`catch: false`); continuing catch pads promote them.
        let is_term = catch
            && decls.is_some_and(|d| {
                d.msvc_eh
                    && match terminate_pads.as_mut() {
                        Some(cache) => cache.is_terminate_pad(f, d, unwind.block),
                        None => TerminatePadCache::default().is_terminate_pad(f, d, unwind.block),
                    }
            });
        let promote = catch && !is_term;
        let mut kept_cleanup = false;
        let mut k = 0;
        while k < blocks.len() {
            let nb = blocks[k];
            k += 1;
            // The unwinder looks for a handler before it runs any cleanup:
            // under a catching call, the body's own cleanups (which end by
            // resuming, to that pad) must stop the search themselves, or it
            // walks past the frame that catches.
            if let Some(&last) = f.blocks[nb.index()].insts.last()
                && let InstData::Invoke { catch: inner, .. } = &mut f.insts[last.index()]
            {
                if promote {
                    *inner = true;
                } else if is_term && !*inner {
                    kept_cleanup = true;
                }
            }
            let own = f.invoking_call(nb);
            let insts = &f.blocks[nb.index()].insts;
            let pos = insts.iter().position(|&i| {
                Some(i) != own
                    && match f.insts[i.index()] {
                        InstData::Call { callee, .. } => !decls.is_some_and(|d| d.func(callee).nounwind),
                        InstData::CallIndirect { .. } => true,
                        _ => false,
                    }
            });
            let Some(pos) = pos else { continue };
            let rest_insts = f.blocks[nb.index()].insts.split_off(pos + 1);
            let rest = f.create_block();
            f.blocks[rest.index()].insts = rest_insts;
            f.blocks[rest.index()].cold = f.blocks[nb.index()].cold;
            let ua: SmallVec<[Value; 8]> = f.list(unwind.args).iter().copied().collect();
            let ul = f.make_list(&ua);
            let inv = f.make_inst(
                InstData::Invoke {
                    normal: BlockCall { block: rest, args: ValueList::EMPTY },
                    unwind: BlockCall { block: unwind.block, args: ul },
                    catch,
                },
                &[],
            );
            f.append_inst(nb, inv);
            blocks.insert(k, rest);
        }
        if kept_cleanup
            && let Some(cache) = terminate_pads.as_mut()
        {
            cache.commit(unwind.block);
        }
    }
    if [bmap.capacity(), vmap.capacity(), smap.capacity(), sigmap.capacity()].into_iter().all(|cap| cap <= 1 << 16) {
        let _ = INLINE_CLONE_SCRATCH.try_with(|s| *s.borrow_mut() = InlineCloneScratch { bmap, vmap, smap, sigmap });
    }
    (blocks, cont)
}

/// Emit `Lifetime::Start` in `b` (and queue `End` for `cont`) for used unmarked slots `>= SCOPED_SLOT_MIN_BYTES`.
fn scope_inlined_slots(f: &mut Function, first_clone: usize, smap: &[StackSlot], b: Block, scoped: &mut SmallVec<[StackSlot; 8]>) {
    let base = smap[0].index();
    debug_assert!(smap.iter().enumerate().all(|(k, s)| s.index() == base + k), "inlined slots are numbered in order");
    // Per inlined slot: 1 = used, 2 = has markers.
    let mut state = vec![0u8; smap.len()];
    for d in &f.insts[first_clone..] {
        match *d {
            InstData::StackAddr { slot, .. } if slot.index() >= base => state[slot.index() - base] |= 1,
            InstData::Lifetime { slot, .. } if slot.index() >= base => state[slot.index() - base] |= 2,
            _ => {}
        }
    }
    for (k, &st) in state.iter().enumerate() {
        if st == 1 && f.slots[base + k].size >= SCOPED_SLOT_MIN_BYTES {
            let slot = StackSlot::new(base + k);
            let i = f.make_inst(InstData::Lifetime { kind: LifetimeKind::Start, slot }, &[]);
            f.append_inst(b, i);
            scoped.push(slot);
        }
    }
}

/// Reachable functions and data from module roots (non-local items, loader roots, personality, data aliases).
fn reachable_with_threads(m: &Module, max_threads: usize) -> (BitSet, BitSet) {
    let nf = m.decls.funcs.len();
    let nd = m.decls.datas.len();
    let mut live_f = BitSet::new(nf);
    let mut live_d = BitSet::new(nd);
    let mut work_f: Vec<usize> = Vec::new();
    let mut work_d: Vec<usize> = Vec::new();
    for (i, d) in m.decls.funcs.iter().enumerate() {
        if d.linkage != Linkage::Local {
            live_f.insert(i);
            work_f.push(i);
        }
    }
    if let Some(p) = m.decls.personality.or_else(|| m.decls.func_by_name("rust_eh_personality"))
        && live_f.insert(p.index())
    {
        work_f.push(p.index());
    }
    for (i, d) in m.decls.datas.iter().enumerate() {
        if d.is_root() {
            live_d.insert(i);
            work_d.push(i);
        }
    }
    for a in &m.decls.data_aliases {
        if a.linkage != Linkage::Local && live_d.insert(a.target.index()) {
            work_d.push(a.target.index());
        }
    }
    // Parallel pre-extraction of per-function symbol references for large modules.
    let threads = max_threads.min(nf / 64 + 1);
    type BodyRefs = (SmallVec<[u32; 8]>, SmallVec<[u32; 4]>);
    type BodyRefEntry = (usize, SmallVec<[u32; 8]>, SmallVec<[u32; 4]>);
    let body_refs: Option<Vec<BodyRefs>> = if threads > 1 && nf >= 128 {
        let mut live_ids: Vec<usize> = Vec::with_capacity(nf);
        for (i, b) in m.bodies.iter().enumerate() {
            if b.is_some() {
                live_ids.push(i);
            }
        }
        let nl = live_ids.len();
        if nl >= 128 {
            let eff_threads = threads.min(nl / 32 + 1);
            if eff_threads > 1 {
                let mut refs: Vec<BodyRefs> =
                    vec![(SmallVec::new(), SmallVec::new()); nf];
                let slots: Vec<Mutex<Vec<BodyRefEntry>>> =
                    (0..eff_threads).map(|_| Mutex::new(Vec::new())).collect();
                let next_chunk = std::sync::atomic::AtomicUsize::new(0);
                let chunk = nl.div_ceil(eff_threads);
                let bodies = &m.bodies;
                let live_ids_ref = &live_ids;
                forge_ir::threads::run(eff_threads, || {
                    loop {
                        let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
                        if cid >= eff_threads {
                            break;
                        }
                        let start = (cid * chunk).min(nl);
                        let end = (start + chunk).min(nl);
                        let mut local = Vec::with_capacity(end - start);
                        for &fi in &live_ids_ref[start..end] {
                            let f = bodies[fi].as_ref().unwrap();
                            let mut frefs = SmallVec::<[u32; 8]>::new();
                            let mut drefs = SmallVec::<[u32; 4]>::new();
                            for &b in &f.layout {
                                for &inst in &f.blocks[b.index()].insts {
                                    match f.insts[inst.index()] {
                                        InstData::Call { callee: g, .. }
                                        | InstData::SymbolAddr { sym: Symbol::Func(g), .. } => {
                                            frefs.push(g.0);
                                        }
                                        InstData::SymbolAddr { sym: Symbol::Data(d), .. }
                                        | InstData::TlsAddr { data: d } => {
                                            drefs.push(d.0);
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            if !frefs.is_empty() || !drefs.is_empty() {
                                local.push((fi, frefs, drefs));
                            }
                        }
                        *slots[cid].lock().unwrap() = local;
                    }
                });
                for s in slots {
                    for (fi, frefs, drefs) in s.into_inner().unwrap() {
                        refs[fi] = (frefs, drefs);
                    }
                }
                Some(refs)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    loop {
        if let Some(i) = work_f.pop() {
            if let Some(refs) = &body_refs {
                let (frefs, drefs) = &refs[i];
                for &g in frefs {
                    if live_f.insert(g as usize) {
                        work_f.push(g as usize);
                    }
                }
                for &d in drefs {
                    if live_d.insert(d as usize) {
                        work_d.push(d as usize);
                    }
                }
            } else {
                let Some(f) = m.bodies.get(i).and_then(|b| b.as_ref()) else { continue };
                for (_, inst) in f.layout_insts() {
                    match f.inst(inst) {
                        InstData::Call { callee: g, .. } | InstData::SymbolAddr { sym: Symbol::Func(g), .. } => {
                            if live_f.insert(g.index()) {
                                work_f.push(g.index());
                            }
                        }
                        InstData::SymbolAddr { sym: Symbol::Data(d), .. } | InstData::TlsAddr { data: d } => {
                            if live_d.insert(d.index()) {
                                work_d.push(d.index());
                            }
                        }
                        _ => {}
                    }
                }
            }
        } else if let Some(i) = work_d.pop() {
            for r in &m.decls.datas[i].relocs {
                match r.target {
                    Symbol::Func(g) => {
                        if live_f.insert(g.index()) {
                            work_f.push(g.index());
                        }
                    }
                    Symbol::Data(d) => {
                        if live_d.insert(d.index()) {
                            work_d.push(d.index());
                        }
                    }
                }
            }
        } else {
            break;
        }
    }
    (live_f, live_d)
}

/// Local functions and data not reachable from module roots ([`reachable_with_threads`]).
fn unreached_with_threads(m: &Module, max_threads: usize) -> (BitSet, BitSet) {
    let (live_f, live_d) = reachable_with_threads(m, max_threads);
    let mut dead_f = BitSet::new(m.decls.funcs.len());
    for i in 0..m.decls.funcs.len() {
        if !live_f.contains(i) && m.bodies.get(i).is_some_and(|b| b.is_some()) {
            dead_f.insert(i);
        }
    }
    let mut dead_d = BitSet::new(m.decls.datas.len());
    for i in 0..m.decls.datas.len() {
        if !live_d.contains(i) {
            dead_d.insert(i);
        }
    }
    (dead_f, dead_d)
}

/// Removes unreachable local function bodies and local data objects.
pub fn remove_dead_functions(m: &mut Module) {
    remove_dead_functions_with_threads(m, forge_ir::threads::limit());
}

fn remove_dead_functions_with_threads(m: &mut Module, max_threads: usize) {
    let (dead_f, dead_d) = unreached_with_threads(m, max_threads);
    free_later((0..m.bodies.len()).filter(|&i| dead_f.contains(i)).filter_map(|i| m.bodies[i].take()).collect());
    forge_ir::remove_datas(m, &dead_d);
}

/// True if `b` consists solely of an empty `return` (no-op call, even if `noinline`).
fn returns_immediately(b: &Function) -> bool {
    let Some(entry) = b.entry_block() else { return false };
    matches!(b.block_insts(entry), [t] if matches!(b.inst(*t), InstData::Return { args } if b.list(*args).is_empty()))
}

/// Drops calls of [`returns_immediately`] functions that produce no result.
/// The arguments stay (they may have effects of their own); the passes after
/// this one remove the pure ones. Returns the functions it changed.
fn elide_empty_calls(m: &mut Module) -> BitSet {
    let empty: Vec<bool> = (0..m.bodies.len())
        .map(|i| {
            m.bodies[i].as_ref().is_some_and(returns_immediately)
                // A weak definition can be replaced at link time.
                && m.decls.funcs.get(i).is_none_or(|d| d.linkage != Linkage::Weak)
        })
        .collect();
    let mut changed = BitSet::new(empty.len());
    if !empty.contains(&true) {
        return changed;
    }
    let mut doomed: SmallVec<[Inst; 4]> = SmallVec::new();
    for (i, b) in m.bodies.iter_mut().enumerate() {
        let Some(f) = b else { continue };
        for bi in 0..f.layout.len() {
            let block = f.layout[bi];
            doomed.clear();
            {
                let insts = f.block_insts(block);
                for (k, &inst) in insts.iter().enumerate() {
                    let InstData::Call { callee, .. } = f.inst(inst) else { continue };
                    if !empty[callee.index()] || f.num_results(inst) != 0 {
                        continue;
                    }
                    // The call an `invoke` terminator belongs to must stay:
                    // it is what unwinds.
                    if insts.get(k + 1).is_some_and(|&next| matches!(f.inst(next), InstData::Invoke { .. })) {
                        continue;
                    }
                    doomed.push(inst);
                }
            }
            if !doomed.is_empty() {
                f.blocks[block.index()].insts.retain(|i| !doomed.contains(i));
                changed.insert(i);
            }
        }
    }
    changed
}

/// Drops `bodies`; many of them on another thread (freeing the thousands
/// of functions a whole program does not use takes milliseconds, and the
/// thread that removes them is the one everything else waits for).
fn free_later(bodies: Vec<Function>) {
    if bodies.len() < 256 {
        return;
    }
    // If the thread cannot be started, the closure is dropped here.
    let _ = std::thread::Builder::new().spawn(move || drop(bodies));
}

#[cfg(test)]
mod tests {
    use std::fmt::Write;

    use forge_interp::{Interpreter, Trap, Val, run_outcome};
    use forge_ir::verify::verify_module;

    use super::*;
    use crate::test_util::{body, interp_check, interp_check_i64, parse, text};

    const AVX2_FEATURES: &str = "avx,avx2,sse3,sse4.1,sse4.2,ssse3";

    fn fid(m: &Module, name: &str) -> FuncId {
        m.decls.func_by_name(name).unwrap_or_else(|| panic!("missing @{name}"))
    }

    fn has_body(m: &Module, name: &str) -> bool {
        m.body(fid(m, name)).is_some()
    }

    fn calls(m: &Module, caller: &str, callee: &str) -> bool {
        direct_callees(body(m, caller)).any(|g| m.decls.func(g).name == callee)
    }

    fn call_count(m: &Module, caller: &str, callee: &str) -> usize {
        let cid = fid(m, callee);
        body(m, caller)
            .layout_insts()
            .filter(|&(_, i)| matches!(*body(m, caller).inst(i), InstData::Call { callee, .. } if callee == cid))
            .count()
    }

    /// `n` non-folding arithmetic pairs (`2n + 1` insts) on `a` and `b`.
    fn chain(prefix: &str, a: &str, b: &str, n: usize) -> String {
        let mut s = format!("  {prefix}0 = bxor {a}, {b}\n");
        for k in 0..n {
            writeln!(s, "  {prefix}mul{k} = imul {prefix}{k}, {b}").unwrap();
            writeln!(s, "  {prefix}{} = iadd {prefix}mul{k}, {a}", k + 1).unwrap();
        }
        s
    }

    fn optimize_early_with(src: &str, policy: InlinePolicy) -> (Module, Module) {
        let orig = parse(src);
        let mut opt = orig.clone();
        optimize_module_staged(&mut opt, OptLevel::O3, Some(&mut |_: &Module| {}), true, policy);
        verify_module(&opt).unwrap();
        (orig, opt)
    }

    fn profile(m: &mut Module, name: &str, count: u64) {
        let id = fid(m, name);
        let f = m.bodies[id.index()].as_mut().unwrap();
        f.pgo_entry_count = Some(count);
        f.pgo_block_counts = vec![count; f.blocks.len()];
    }

    // -------------------------------------------------------------------------
    // Parallel determinism (in-process 1 vs 4 threads) & body cache
    // -------------------------------------------------------------------------

    #[test]
    fn parallel_pipeline_matches_serial_for_dag_cycles_and_unscheduled_calls() {
        let run_digest = |input: &Module, threads: usize| -> (Module, [u8; 32]) {
            let mut m = input.clone();
            optimize_module_staged_with_threads(&mut m, OptLevel::O3, None, false, InlinePolicy::Default, threads);
            verify_module(&m).unwrap();
            let d = forge_ir::body_cache::module_digest(&m, ()).unwrap();
            (m, d)
        };

        // 1) Independent DAG (320 local/export pairs): callees become ready together.
        let mut dag_src = String::new();
        for i in 0..320 {
            writeln!(dag_src, "func @f{i}(i64) -> i64 local {{\nblock0(x: i64):\n  c = iconst.i64 {i}\n  y = iadd x, c\n  return y\n}}").unwrap();
            writeln!(dag_src, "func @g{i}(i64) -> i64 export {{\nblock0(x: i64):\n  y = call @f{i}(x)\n  z = imul y, x\n  return z\n}}").unwrap();
        }
        let dag = parse(&dag_src);
        let size: usize = dag.bodies.iter().flatten().map(|b| b.insts.len()).sum();
        assert_eq!(pipeline_threads(640, size, 4), 4);
        let (s1, d1) = run_digest(&dag, 1);
        let (_, d4) = run_digest(&dag, 4);
        assert_eq!(d1, d4, "DAG parallel output diverged from serial");
        interp_check_i64(&dag, &s1, "g7", &[&[3], &[19]]);

        // 2) Cyclic SCC pairs with equal work: cold_return never leaks across cut cycle edges.
        let work = chain("v", "x", "y", 157);
        let mut cyc_src = String::from("decl @slow() import cold\ndecl @fast() import\n");
        for k in 0..12 {
            writeln!(cyc_src, "func @a{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n{work}  call @slow()\n  r = call @b{k}(v157, y)\n  return r\n}}").unwrap();
            writeln!(cyc_src, "func @b{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n{work}  call @fast()\n  r = call @a{k}(v157, y)\n  return r\n}}").unwrap();
        }
        let cyc = parse(&cyc_src);
        let (cs1, cd1) = run_digest(&cyc, 1);
        for _ in 0..4 {
            let (cs4, cd4) = run_digest(&cyc, 4);
            assert_eq!(cd1, cd4, "cyclic parallel output diverged from serial");
            for k in 0..12 {
                assert!(cs4.decls.func(fid(&cs4, &format!("a{k}"))).cold);
                assert!(!cs4.decls.func(fid(&cs4, &format!("b{k}"))).cold);
            }
        }
        assert!(cs1.decls.func(fid(&cs1, "a0")).cold && !cs1.decls.func(fid(&cs1, "b0")).cold);

        // 3) Unscheduled devirtualized calls and >64-node bidirectional cycle chain.
        let mut un_src = String::from(
            r#"decl @slow() import cold
func @callback() export noinline {
block0:
  call @slow()
  return
}
func @direct() export {
  sig0 = ()
block0:
  fp = symbol_addr @callback
  call_indirect sig0, fp()
  return
}
func @apply(ptr) local alwaysinline {
  sig0 = ()
block0(fp: ptr):
  call_indirect sig0, fp()
  return
}
func @driver() export {
block0:
  fp = symbol_addr @callback
  call @apply(fp)
  return
}
"#,
        );
        for k in 0usize..66 {
            writeln!(un_src, "func @c{k}() export noinline {{\nblock0:").unwrap();
            if k == 0 { un_src.push_str("  call @slow()\n"); } else { writeln!(un_src, "  call @c{}()", k - 1).unwrap(); }
            if k < 65 { writeln!(un_src, "  call @c{}()", k + 1).unwrap(); }
            if k < 64 { un_src.push_str(&"  call @slow()\n".repeat(20)); } else if k == 64 { un_src.push_str("  call @slow()\n"); }
            un_src.push_str("  return\n}\n");
        }
        let un = parse(&un_src);
        let (um1, ud1) = run_digest(&un, 1);
        let (_, ud4) = run_digest(&un, 4);
        assert_eq!(ud1, ud4, "unscheduled-call parallel output diverged from serial");
        assert!(calls(&um1, "direct", "callback") && um1.decls.func(fid(&um1, "direct")).cold);
        assert!(calls(&um1, "driver", "callback") && !um1.decls.func(fid(&um1, "driver")).cold);
        assert!(um1.decls.func(fid(&um1, "c64")).cold && !um1.decls.func(fid(&um1, "c65")).cold);
    }

    #[test]
    fn body_cache_preserves_early_and_late_clean_masks() {
        use forge_ir::body_cache::{BodyCacheOptions, FunctionCache, module_digest, with_body_cache, with_body_cache_opts};

        // 1) Early cache round-trips exact clean mask.
        let mut early_ir = String::from("func @f(i64) -> i64 export {\nblock0(v0: i64):\n");
        for i in 1..=32 {
            writeln!(early_ir, "  v{i} = iadd v{}, v0", i - 1).unwrap();
        }
        early_ir.push_str("  return v32\n}\n");
        let mut m = parse(&early_ir);
        let f_id = fid(&m, "f");
        m.decls.whole_program = true;
        for i in 1..512 {
            let name = format!("other{i}");
            let id = m.declare_func(&name, Signature::default(), Linkage::Local);
            m.define_func(id, Function::new(name, Signature::default()));
        }
        let dir = std::env::temp_dir().join(format!("forge-inline-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        with_body_cache(Some(dir.join("early.bodies")), || {
            let open = || FunctionCache::open(&m, "early", || 3u8).unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            let cache = open();
            let mut first = m.body(f_id).unwrap().clone();
            let clean = run_early(&mut first, f_id, &cx, 0, Some(&cache));
            cache.publish();
            let cache = open();
            let mut second = m.body(f_id).unwrap().clone();
            assert_eq!(run_early(&mut second, f_id, &cx, 0, Some(&cache)), clean);
        });

        // 2) Late cache key covers `attr_changed` clean-mask flips (adding `symbol_addr @g`).
        let source = |added: bool| {
            let mut ir = if added {
                String::from("func @h() -> ptr export {\nblock0:\n  p = symbol_addr @g\n  return p\n}\n")
            } else {
                String::new()
            };
            ir += "func @g(i64) -> i64 export noinline {\nblock0(x: i64):\n  k = iconst.i64 3\n  y = imul x, k\n  return y\n}\n";
            ir += "func @f(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n  a0 = call @g(x)\n";
            for i in 1..=40 {
                let op = ["iadd", "imul", "bxor", "isub"][i % 4];
                writeln!(ir, "  k{i} = iconst.i64 {}\n  a{i} = {op} a{}, k{i}", i * 7 + 3, i - 1).unwrap();
            }
            ir += "  r = iadd a40, y\n  return r\n}\n";
            for i in 0..512 {
                writeln!(ir, "func @filler{i}() export {{\nblock0:\n  return\n}}").unwrap();
            }
            let mut mod_ir = parse(&ir);
            mod_ir.decls.whole_program = true;
            mod_ir
        };
        let path = dir.join("late.bodies");
        let run_cached = |added: bool, cache: Option<std::path::PathBuf>| {
            let mut mod_ir = source(added);
            let (_, stats) = with_body_cache_opts(cache, BodyCacheOptions::default(), || {
                optimize_module_with_inlining(&mut mod_ir, OptLevel::O3);
            });
            verify_module(&mod_ir).unwrap();
            (module_digest(&mod_ir, ()).unwrap(), stats)
        };
        let (_, cold) = run_cached(false, Some(path.clone()));
        assert_eq!(cold.bodies.hits, 0);
        let (warm_d, warm) = run_cached(false, Some(path.clone()));
        assert_eq!(warm.bodies.misses, 0);
        assert_eq!(warm_d, run_cached(false, None).0);
        let (rebuilt_d, rebuilt) = run_cached(true, Some(path));
        assert_eq!(rebuilt_d, run_cached(true, None).0);
        assert_eq!(rebuilt.bodies.hits, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -------------------------------------------------------------------------
    // Recursion, SCC cycle breaking & declaration-order independence
    // -------------------------------------------------------------------------

    #[test]
    fn recursion_scc_cycle_breaking_and_order_independence() {
        // 1) Self-recursion stays a call; mutual recursion cuts the large head while
        //    still inlining small and `alwaysinline` members inside the SCC.
        let src = format!(
            r#"func @fib(i64) -> i64 export {{
block0(n: i64):
  one = iconst.i64 1
  done = icmp sle n, one
  brif done, block1, block2
block1:
  return n
block2:
  m1 = isub n, one
  m2 = isub m1, one
  r1 = call @fib(m1)
  r2 = call @fib(m2)
  out = iadd r1, r2
  return out
}}
func @step_always(i64, i64) -> i64 local alwaysinline {{
block0(n: i64, acc: i64):
  r = call @head(n, acc)
  return r
}}
func @small_bounce(i64, i64) -> i64 local {{
block0(n: i64, acc: i64):
  one = iconst.i64 1
  m = isub n, one
  a2 = iadd acc, n
  r = call @step_always(m, a2)
  return r
}}
func @head(i64, i64) -> i64 export {{
block0(n: i64, acc: i64):
  z = iconst.i64 0
  done = icmp sle n, z
  brif done, block1, block2
block1:
  return acc
block2:
{}  r = call @small_bounce(n, acc)
  out = isub q25, r
  return out
}}
"#,
            chain("q", "n", "acc", 25)
        );
        let orig = parse(&src);
        let mut opt = orig.clone();
        optimize_module_with_inlining(&mut opt, OptLevel::O3);
        verify_module(&opt).unwrap();
        assert!(calls(&opt, "fib", "fib"), "self-recursion must remain a call");
        assert!(!calls(&opt, "head", "small_bounce"), "small helper in SCC must inline into head:\n{opt}");
        assert!(!calls(&opt, "head", "step_always"), "alwaysinline helper in SCC must inline into head:\n{opt}");
        assert!(calls(&opt, "head", "head"), "head keeps recursive edge to itself:\n{opt}");
        interp_check_i64(&orig, &opt, "fib", &[&[0], &[1], &[6]]);
        interp_check_i64(&orig, &opt, "head", &[&[0, 5], &[5, 0], &[10, 3]]);

        // 2) Cycle order never defers wide-slot SROA across cut mutual-cycle heads.
        let pad = "  call @opaque()\n".repeat(41);
        let gated = format!("func @gated(i64) -> i64 export target_features \"avx2\" {{\nblock0(x: i64):\n  z = call @probe(x)\n{pad}  return z\n}}\n");
        let probe = format!("func @probe(i64) -> i64 export {{\n  ss0 = slot 32 align 8\nblock0(x: i64):\n  p = stack_addr ss0\n  store notrap x, p\n  y = call @gated(x)\n  a = load.i64 notrap p\n  z = iadd y, a\n{pad}  return z\n}}\n");
        for (a, b) in [(&gated, &probe), (&probe, &gated)] {
            let mut m = parse(&format!("decl @opaque() import\n{a}{b}"));
            optimize_module_staged(&mut m, OptLevel::O2, Some(&mut |_| {}), true, InlinePolicy::Default);
            verify_module(&m).unwrap();
            assert!(!body(&m, "probe").layout_insts().any(|(_, i)| matches!(body(&m, "probe").inst(i), InstData::StackAddr { .. })));
        }
    }

    // -------------------------------------------------------------------------
    // O0 alwaysinline, noinline/inlinehint/weak/empty/signature/stack_protector, O1
    // -------------------------------------------------------------------------

    #[test]
    fn o0_alwaysinline_and_unreferenced_body_removal() {
        let src = r#"
decl @describe(i32) import
func @exported(i32) export alwaysinline {
block0(x: i32):
  call @describe(x)
  return
}
func @in_body(i32) local alwaysinline {
block0(x: i32):
  call @describe(x)
  return
}
func @in_data(i32) local alwaysinline {
block0(x: i32):
  call @describe(x)
  return
}
func @from_kept(i32) local alwaysinline {
block0(x: i32):
  call @describe(x)
  return
}
func @keeps_another(i32) local alwaysinline {
block0(x: i32):
  p = symbol_addr @from_kept
  return
}
func @unreached(i32) local {
block0(x: i32):
  call @leaf(x)
  return
}
func @wide(i32) local alwaysinline target_features "avx2" {
block0(x: i32):
  call @describe(x)
  return
}
func @pers(i32) local alwaysinline {
block0(x: i32):
  call @describe(x)
  return
}
func @leaf(i32) local alwaysinline {
block0(x: i32):
  call @describe(x)
  return
}
func @chain(i32) local alwaysinline {
block0(x: i32):
  call @leaf(x)
  return
}
func @plain(i32) local {
block0(x: i32):
  call @describe(x)
  return
}
func @spin(i32) local alwaysinline {
block0(x: i32):
  call @spin(x)
  return
}
data @table local rodata align 8 zero 8 reloc 0 @in_data
data @unused local rodata align 8 = "\01\00\00\00\00\00\00\00"
func @f(i32) export {
block0(x: i32):
  call @exported(x)
  call @in_body(x)
  p = symbol_addr @in_body
  call @in_data(x)
  q = symbol_addr @keeps_another
  call @wide(x)
  call @pers(x)
  call @chain(x)
  call @plain(x)
  call @spin(x)
  return
}
personality @pers
"#;
        let before = parse(src);
        let mut m = before.clone();
        crate::optimize_module(&mut m, OptLevel::O0);
        verify_module(&m).unwrap();
        let ft = text(&m, "f");
        assert_eq!(ft.matches("call @describe(").count(), 5, "{ft}");
        assert!(ft.contains("call @wide(") && ft.contains("call @plain(") && ft.contains("call @spin("));
        assert!(!has_body(&m, "leaf") && !has_body(&m, "chain"));
        for kept in ["exported", "in_body", "in_data", "from_kept", "keeps_another", "unreached", "wide", "pers", "plain", "spin", "f"] {
            assert!(has_body(&m, kept), "@{kept} lost its body");
        }
        assert_eq!(m.decls.datas.len(), before.decls.datas.len());

        // Without any inlined call, O0 leaves the module untouched.
        let mut idle = parse("func @lonely(i32) -> i32 local alwaysinline {\nblock0(x: i32):\n  return x\n}\nfunc @g(i32) -> i32 export {\nblock0(x: i32):\n  return x\n}\n");
        let snap = idle.to_string();
        assert!(!inline_always(&mut idle));
        assert_eq!(idle.to_string(), snap);

        // Semantic check on transitive alwaysinline at O0.
        let arith = parse(r#"
func @twice(i64) -> i64 local alwaysinline {
block0(x: i64):
  y = iadd x, x
  return y
}
func @plus_twice(i64, i64) -> i64 local alwaysinline {
block0(a: i64, b: i64):
  t = call @twice(b)
  r = iadd a, t
  return r
}
func @f(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  r = call @plus_twice(a, b)
  s = call @twice(r)
  return s
}
"#);
        let mut opt = arith.clone();
        crate::optimize_module(&mut opt, OptLevel::O0);
        verify_module(&opt).unwrap();
        assert!(!has_body(&opt, "twice") && !has_body(&opt, "plus_twice"));
        interp_check_i64(&arith, &opt, "f", &[&[1, 2], &[-7, 40], &[i64::MAX, 3]]);
    }

    #[test]
    fn inline_guards_noinline_weak_empty_sig_mismatch_alias_and_stack_protector() {
        // 1) Weak functions never inline; data_alias targets stay alive; empty noinline void calls elide at O2+.
        let mut m = parse(r#"
data @impl_val local rodata align 8 = "\05\00\00\00\00\00\00\00"
data_alias @eii_static weak @impl_val
func @eii_default() -> i64 weak {
block0:
  v0 = iconst.i64 42
  return v0
}
func @marker() local noinline {
block0:
  return
}
func @work(i64) -> i64 local noinline {
block0(v0: i64):
  return v0
}
func @caller(i64) -> i64 export {
block0(v0: i64):
  call @marker()
  a = call @eii_default()
  b = call @work(v0)
  r = iadd a, b
  return r
}
"#);
        let orig = m.clone();
        crate::optimize_module(&mut m, OptLevel::O2);
        verify_module(&m).unwrap();
        assert!(calls(&m, "caller", "eii_default"), "weak callee must not inline");
        assert!(calls(&m, "caller", "work"), "non-empty noinline callee must not inline");
        assert!(!calls(&m, "caller", "marker"), "empty void call must be elided");
        assert!(m.decls.data_by_name("impl_val").is_some() && m.decls.data_aliases.len() == 1);
        interp_check_i64(&orig, &m, "caller", &[&[10]]);

        // 2) Call-site signature mismatch (`sret` definition vs direct return decl on wasm32) never inlines.
        let mut sm = parse("ptr32\nfunc @div(i64, i64) -> i64 local {\nblock0(a: i64, b: i64):\n  q = udiv a, b\n  return q\n}\nfunc @caller(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  r = call @div(a, b)\n  return r\n}\n");
        let mut def = parse("ptr32\nfunc @div(i32 sret, i64, i64) local {\nblock0(p: i32, a: i64, b: i64):\n  q = udiv a, b\n  store q, p\n  return\n}\n");
        let (div_id, def_id) = (fid(&sm, "div"), fid(&def, "div"));
        sm.bodies[div_id.index()] = def.bodies[def_id.index()].take();
        let c = body(&sm, "caller");
        let (_, ci) = c.layout_insts().next().unwrap();
        let InstData::Call { args, .. } = *c.inst(ci) else { panic!() };
        assert!(!call_matches_signature(c, ci, args, &sm.body(div_id).unwrap().sig));
        optimize_module_staged(&mut sm, OptLevel::O3, None, false, InlinePolicy::Default);
        assert!(calls(&sm, "caller", "div"));

        // 3) `inline_call` resolves aliased return value and propagates `stack_protector` monotonically.
        let mut am = parse("func @callee(i64) -> i64 local {\n  stack_protector strong\n  ss0 = slot 16 align 8\nblock0(x: i64):\n  a = iconst.i64 1\n  b = iconst.i64 2\n  return b\n}\nfunc @caller(i64) -> i64 export {\nblock0(x: i64):\n  r = call @callee(x)\n  return r\n}\n");
        let (cid, kid) = (fid(&am, "callee"), fid(&am, "caller"));
        let mut callee = am.bodies[cid.index()].take().unwrap();
        let insts = callee.block_insts(callee.layout[0]);
        let (a, b) = (callee.first_result(insts[0]), callee.first_result(insts[1]));
        callee.replace_uses(b, a);
        let caller = am.bodies[kid.index()].as_mut().unwrap();
        let (entry, call) = (caller.layout[0], caller.block_insts(caller.layout[0])[0]);
        let (cloned, cont) = inline_call(caller, entry, 0, call, &callee);
        caller.layout.extend(cloned);
        caller.layout.push(cont);
        assert_eq!(caller.stack_protector, forge_ir::StackProtector::Strong);
        verify_module(&am).unwrap();
        assert_eq!(run_outcome(&am, kid, &[Val::i64(0)], 50).result.unwrap(), vec![Val::i64(1)]);
    }

    #[test]
    fn o1_inlines_small_and_hinted_leaves_while_keeping_heavy_helpers_out_of_line() {
        let src = format!(
            r#"decl @sink(i64) import nounwind
func @always_fn(i64) -> i64 local alwaysinline {{
block0(x: i64):
  c = iconst.i64 7
  r = iadd x, c
  return r
}}
func @hint_leaf(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
{}  return v30
}}
func @hint_loop_small_stack(i64, i64) -> i64 local inlinehint {{
  ss0 = slot 32 align 8
block0(x: i64, y: i64):
  p0 = stack_addr ss0
  mask = iconst.i64 24
  off = band x, mask
  p = iadd p0, off
  store notrap x, p
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(x, y)
block1(acc: i64, n: i64):
  done = icmp eq n, zero
  brif done, block3, block2
block2:
{}  n1 = isub n, one
  jump block1(v34, n1)
block3:
  ld = load.i64 notrap p
  out = iadd acc, ld
  return out
}}
func @hint_loop_big_stack(i64, i64) -> i64 local inlinehint {{
  ss0 = slot 128 align 8
block0(x: i64, y: i64):
  p0 = stack_addr ss0
  mask = iconst.i64 120
  off = band x, mask
  p = iadd p0, off
  store notrap x, p
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(x, y)
block1(acc: i64, n: i64):
  done = icmp eq n, zero
  brif done, block3, block2
block2:
{}  n1 = isub n, one
  jump block1(v34, n1)
block3:
  ld = load.i64 notrap p
  out = iadd acc, ld
  return out
}}
func @heavy_plain(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{}  call @sink(v30)
  return v30
}}
func @nonloop_caller(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  a = call @always_fn(x)
  b = call @hint_leaf(a, y)
  c = call @hint_loop_small_stack(b, y)
  d = call @heavy_plain(c, y)
  return d
}}
func @loop_caller(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(x, n)
block1(acc: i64, i: i64):
  done = icmp eq i, zero
  brif done, block3, block2
block2:
  a = call @hint_loop_small_stack(acc, one)
  b = call @hint_loop_big_stack(a, one)
  c = call @hint_leaf(b, i)
  d = call @heavy_plain(c, i)
  i1 = isub i, one
  jump block1(d, i1)
block3:
  return acc
}}
func @other_caller(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  a = call @hint_loop_small_stack(x, y)
  b = call @hint_loop_big_stack(a, y)
  c = call @heavy_plain(b, y)
  return c
}}
"#,
            chain("v", "x", "y", 30),
            chain("v", "acc", "n", 34),
            chain("v", "acc", "n", 34),
            chain("v", "x", "y", 30),
        );
        let orig = parse(&src);
        let mut opt = orig.clone();
        optimize_module_with_inlining(&mut opt, OptLevel::O1);
        verify_module(&opt).unwrap();
        assert!(!calls(&opt, "nonloop_caller", "always_fn"));
        assert!(!calls(&opt, "nonloop_caller", "hint_leaf"));
        assert!(calls(&opt, "nonloop_caller", "hint_loop_small_stack"), "outside loop, hinted loop helper stays a call at O1");
        assert!(calls(&opt, "nonloop_caller", "heavy_plain"));
        assert!(!calls(&opt, "loop_caller", "hint_loop_small_stack"), "in loop, small-stack hinted helper inlines at O1");
        assert!(calls(&opt, "loop_caller", "hint_loop_big_stack"), "large-stack (>64B) hinted helper stays out of line at O1");
        assert!(calls(&opt, "loop_caller", "heavy_plain"));
        interp_check_i64(&orig, &opt, "nonloop_caller", &[&[5, 2]]);
        interp_check_i64(&orig, &opt, "loop_caller", &[&[5, 3]]);
    }

    // -------------------------------------------------------------------------
    // Target-feature compatibility, reopening, deferred wide slots & SIMD leaves
    // -------------------------------------------------------------------------

    #[test]
    fn target_feature_compatibility_and_arch_subset_implications() {
        // 1) x86-64: baseline/sse2/sse4.1/avx/avx2/fma/aes/sm4/avx512f/unknown + late devirtualization guard.
        let x86_src = r#"
func @base_fn(i64) -> i64 local alwaysinline {
block0(x: i64):
  k = iconst.i64 1
  r = iadd x, k
  return r
}
func @sse2_fn(i64) -> i64 local alwaysinline target_features "sse2" {
block0(x: i64):
  k = iconst.i64 8
  r = iadd x, k
  return r
}
func @sse41_fn(i64) -> i64 local alwaysinline target_features "sse4.1" {
block0(x: i64):
  k = iconst.i64 2
  r = iadd x, k
  return r
}
func @avx_fn(i64) -> i64 local alwaysinline target_features "avx" {
block0(x: i64):
  k = iconst.i64 3
  r = iadd x, k
  return r
}
func @avx2_fn(i64) -> i64 local alwaysinline target_features "avx2" {
block0(x: i64):
  k = iconst.i64 4
  r = iadd x, k
  return r
}
func @fma_fn(i64) -> i64 local alwaysinline target_features "fma" {
block0(x: i64):
  k = iconst.i64 5
  r = iadd x, k
  return r
}
func @avx512f_fn(i64) -> i64 local alwaysinline target_features "avx512f" {
block0(x: i64):
  k = iconst.i64 6
  r = iadd x, k
  return r
}
func @unknown_fn(i64) -> i64 local alwaysinline target_features "custom_isa_v9" {
block0(x: i64):
  k = iconst.i64 7
  r = iadd x, k
  return r
}
func @aes_tiny(i64) -> i64 local target_features "aes" {
block0(x: i64):
  return x
}
func @aes_late(i64) -> i64 local alwaysinline target_features "aes" {
block0(x: i64):
  k = iconst.i64 17
  a = iadd x, k
  b = imul a, x
  c = bxor b, k
  return c
}
func @apply(ptr, i64) -> i64 local {
  sig0 = (i64) -> i64
block0(fp: ptr, x: i64):
  r = call_indirect sig0, fp(x)
  return r
}
func @caller_base(i64) -> i64 export {
block0(x: i64):
  a = call @base_fn(x)
  b = call @avx2_fn(a)
  c = call @aes_tiny(b)
  fp = symbol_addr @aes_late
  d = call @apply(fp, c)
  return d
}
func @caller_avx2(i64) -> i64 export target_features "avx2" {
block0(x: i64):
  a = call @base_fn(x)
  b = call @sse41_fn(a)
  c = call @avx_fn(b)
  d = call @avx2_fn(c)
  e = call @fma_fn(d)
  f = call @avx512f_fn(e)
  g = call @unknown_fn(f)
  return g
}
func @caller_fma(i64) -> i64 export target_features "fma" {
block0(x: i64):
  a = call @avx_fn(x)
  b = call @avx2_fn(a)
  return b
}
func @caller_aes(i64) -> i64 export target_features "aes" {
block0(x: i64):
  a = call @sse2_fn(x)
  b = call @avx_fn(a)
  return b
}
func @caller_sm4(i64) -> i64 export target_features "sm4" {
block0(x: i64):
  a = call @avx2_fn(x)
  b = call @fma_fn(a)
  return b
}
"#;
        let orig = parse(x86_src);
        for level in [OptLevel::O1, OptLevel::O3] {
            let mut opt = orig.clone();
            crate::optimize_module_hooked_for_target(&mut opt, level, None, "x86_64-unknown-linux-gnu", InlinePolicy::Default);
            verify_module(&opt).unwrap();
            assert!(!calls(&opt, "caller_base", "base_fn"));
            assert!(calls(&opt, "caller_base", "avx2_fn") && calls(&opt, "caller_base", "aes_tiny") && calls(&opt, "caller_base", "aes_late"));
            assert!(!calls(&opt, "caller_avx2", "base_fn") && !calls(&opt, "caller_avx2", "sse41_fn") && !calls(&opt, "caller_avx2", "avx_fn") && !calls(&opt, "caller_avx2", "avx2_fn"));
            assert!(calls(&opt, "caller_avx2", "fma_fn") && calls(&opt, "caller_avx2", "avx512f_fn") && calls(&opt, "caller_avx2", "unknown_fn"));
            assert!(!calls(&opt, "caller_fma", "avx_fn") && calls(&opt, "caller_fma", "avx2_fn"));
            assert!(!calls(&opt, "caller_aes", "sse2_fn") && calls(&opt, "caller_aes", "avx_fn"));
            assert!(!calls(&opt, "caller_sm4", "avx2_fn") && calls(&opt, "caller_sm4", "fma_fn"));
            for name in ["caller_base", "caller_avx2", "caller_fma", "caller_aes", "caller_sm4"] {
                interp_check_i64(&orig, &opt, name, &[&[10]]);
            }
        }

        // 2) aarch64 feature implications + `aarch64_fp16` guard + wasm32 non-implication.
        let arm_src = r#"
func @neon_fn(i64) -> i64 local alwaysinline target_features "neon" {
block0(x: i64):
  k = iconst.i64 2
  r = iadd x, k
  return r
}
func @sha2_fn(i64) -> i64 local alwaysinline target_features "sha2" {
block0(x: i64):
  k = iconst.i64 5
  r = iadd x, k
  return r
}
func @fp16_fn(i64) -> i64 local alwaysinline {
  aarch64_fp16 1
block0(x: i64):
  k = iconst.i64 3
  r = iadd x, k
  return r
}
func @c_aes(i64) -> i64 export target_features "aes" {
block0(x: i64):
  r = call @neon_fn(x)
  return r
}
func @c_bf16(i64) -> i64 export target_features "bf16" {
block0(x: i64):
  r = call @neon_fn(x)
  return r
}
func @c_sha3(i64) -> i64 export target_features "sha3" {
block0(x: i64):
  a = call @neon_fn(x)
  b = call @sha2_fn(a)
  return b
}
func @c_no_fp16(i64) -> i64 export {
  aarch64_fp16 0
block0(x: i64):
  r = call @fp16_fn(x)
  return r
}
func @c_fp16(i64) -> i64 export {
  aarch64_fp16 1
block0(x: i64):
  r = call @fp16_fn(x)
  return r
}
"#;
        let a_orig = parse(arm_src);
        let mut a_opt = a_orig.clone();
        crate::optimize_module_hooked_for_target(&mut a_opt, OptLevel::O2, None, "aarch64-unknown-linux-gnu", InlinePolicy::Default);
        verify_module(&a_opt).unwrap();
        assert!(!calls(&a_opt, "c_aes", "neon_fn"), "aes implies neon on aarch64");
        assert!(calls(&a_opt, "c_bf16", "neon_fn"), "bf16 must not imply neon");
        assert!(!calls(&a_opt, "c_sha3", "neon_fn") && !calls(&a_opt, "c_sha3", "sha2_fn"));
        assert!(calls(&a_opt, "c_no_fp16", "fp16_fn") && !calls(&a_opt, "c_fp16", "fp16_fn"));

        let mut w_opt = a_orig;
        crate::optimize_module_hooked_for_target(&mut w_opt, OptLevel::O2, None, "wasm32-unknown-unknown", InlinePolicy::Default);
        assert!(calls(&w_opt, "c_aes", "neon_fn"), "aes must not imply neon on wasm32");
    }

    #[test]
    fn reopens_feature_blocked_calls_and_defers_wide_slot_sroa() {
        // 1) Nested helper ladder + deferred wide-slot SROA promotes 32B accumulator to a V256 loop phi.
        let src = r#"
func @avx_add(i64, i64, i64) local inlinehint target_features "avx2" {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
block0(sret: i64, a: i64, b: i64):
  pa = stack_addr ss0
  pb = stack_addr ss1
  a0 = load.i64 notrap a
  store notrap a0, pa
  a1 = load.i64 notrap a+8
  store notrap a1, pa+8
  a2 = load.i64 notrap a+16
  store notrap a2, pa+16
  a3 = load.i64 notrap a+24
  store notrap a3, pa+24
  b0 = load.i64 notrap b
  store notrap b0, pb
  b1 = load.i64 notrap b+8
  store notrap b1, pb+8
  b2 = load.i64 notrap b+16
  store notrap b2, pb+16
  b3 = load.i64 notrap b+24
  store notrap b3, pb+24
  va = load.v256 notrap pa
  vb = load.v256 notrap pb
  s = viadd.i64x4 va, vb
  store notrap s, sret
  return
}
func @loop_helper(i64, i64, i64, i64) local alwaysinline {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
  ss2 = slot 32 align 32
  ss3 = slot 32 align 32
block0(sret: i64, init: i64, step: i64, n: i64):
  acc = stack_addr ss0
  needle = stack_addr ss1
  arg_a = stack_addr ss2
  tmp = stack_addr ss3
  i0 = load.i64 notrap init
  store notrap i0, acc
  i1 = load.i64 notrap init+8
  store notrap i1, acc+8
  i2 = load.i64 notrap init+16
  store notrap i2, acc+16
  i3 = load.i64 notrap init+24
  store notrap i3, acc+24
  s0 = load.i64 notrap step
  store notrap s0, needle
  s1 = load.i64 notrap step+8
  store notrap s1, needle+8
  s2 = load.i64 notrap step+16
  store notrap s2, needle+16
  s3 = load.i64 notrap step+24
  store notrap s3, needle+24
  z = iconst.i64 0
  jump block1(z)
block1(k: i64):
  c = icmp slt k, n
  brif c, block2, block3
block2:
  x0 = load.i64 notrap acc
  store notrap x0, arg_a
  x1 = load.i64 notrap acc+8
  store notrap x1, arg_a+8
  x2 = load.i64 notrap acc+16
  store notrap x2, arg_a+16
  x3 = load.i64 notrap acc+24
  store notrap x3, arg_a+24
  call @avx_add(tmp, arg_a, needle)
  r0 = load.i64 notrap tmp
  store notrap r0, acc
  r1 = load.i64 notrap tmp+8
  store notrap r1, acc+8
  r2 = load.i64 notrap tmp+16
  store notrap r2, acc+16
  r3 = load.i64 notrap tmp+24
  store notrap r3, acc+24
  one = iconst.i64 1
  kn = iadd k, one
  jump block1(kn)
block3:
  o0 = load.i64 notrap acc
  store notrap o0, sret
  o1 = load.i64 notrap acc+8
  store notrap o1, sret+8
  o2 = load.i64 notrap acc+16
  store notrap o2, sret+16
  o3 = load.i64 notrap acc+24
  store notrap o3, sret+24
  return
}
func @wrap(i64, i64, i64, i64) local alwaysinline {
block0(sret: i64, init: i64, step: i64, n: i64):
  call @loop_helper(sret, init, step, n)
  return
}
func @caller_avx2(v256, v256, i64) -> v256 export target_features "avx2" {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
  ss2 = slot 32 align 32
block0(x: v256, y: v256, n: i64):
  px = stack_addr ss0
  py = stack_addr ss1
  pr = stack_addr ss2
  store notrap x, px
  store notrap y, py
  call @wrap(pr, px, py, n)
  res = load.v256 notrap pr
  return res
}
func @caller_plain(v256, v256, i64) -> v256 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
  ss2 = slot 32 align 32
block0(x: v256, y: v256, n: i64):
  px = stack_addr ss0
  py = stack_addr ss1
  pr = stack_addr ss2
  store notrap x, px
  store notrap y, py
  call @wrap(pr, px, py, n)
  res = load.v256 notrap pr
  return res
}
"#;
        let orig = parse(src);
        let vx = Val::v256(0x0001_0002, 0x0003_0004);
        let vy = Val::v256(0x0010_0020, 0x0030_0040);
        let case = [vec![vx, vy, Val::i64(5)]];
        for level in [OptLevel::O1, OptLevel::O3] {
            let mut opt = orig.clone();
            crate::optimize_module(&mut opt, level);
            verify_module(&opt).unwrap();
            let f = body(&opt, "caller_avx2");
            assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Call { .. })).count(), 0);
            assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. } | InstData::Store { .. })).count(), 0);
            assert!(f.layout.iter().skip(1).any(|&b| f.block_params(b).iter().any(|&p| f.value_type(p) == Type::V256)));
            assert!(calls(&opt, "caller_plain", "avx_add"));
            interp_check(&orig, &opt, "caller_avx2", &case);
            interp_check(&orig, &opt, "caller_plain", &case);
        }

        // 2) Multi-tier ladder (`[avx,fma] -> [none] -> [avx] -> [avx,fma]`): `[avx]` stops at `fma_op`.
        let mut ladder = parse(r#"
func @fma_op(v256, v256) -> v256 local inlinehint target_features "avx,fma" {
block0(a: v256, b: v256):
  c = vfadd.f64x4 a, b
  d = vfmul.f64x4 c, a
  return d
}
func @h2(v256, v256) -> v256 local alwaysinline target_features "avx" {
block0(a: v256, b: v256):
  x = call @fma_op(a, b)
  return x
}
func @h1(v256, v256) -> v256 local alwaysinline {
block0(a: v256, b: v256):
  r = call @h2(a, b)
  return r
}
func @c_fma(v256, v256) -> v256 export target_features "avx,fma" {
block0(a: v256, b: v256):
  r = call @h1(a, b)
  return r
}
func @c_avx(v256, v256) -> v256 export target_features "avx" {
block0(a: v256, b: v256):
  r = call @h1(a, b)
  return r
}
"#);
        crate::optimize_module(&mut ladder, OptLevel::O2);
        verify_module(&ladder).unwrap();
        assert!(!calls(&ladder, "c_fma", "fma_op"));
        assert!(!calls(&ladder, "c_avx", "h2") && calls(&ladder, "c_avx", "fma_op"));
    }

    #[test]
    fn simd_feature_leaf_and_explicit_target_feature_caller_exemptions() {
        // 1) SIMD feature leaves (backend intrinsic, 32B sret/memop/byref, lane kernel) bypass
        //    caller-size & repeat caps, while scalar and v128-compare-to-mask leaves obey caps.
        let mut src = String::from(
            r#"decl @__forge_x86_broadcastf128_256(i64) -> v256 import nounwind
func @bcast(i64) -> v256 local inlinehint target_features "avx" {
block0(p: i64):
  v = call @__forge_x86_broadcastf128_256(p)
  return v
}
func @storeu(i64, i64) local inlinehint target_features "avx" {
block0(dst: i64, src: i64):
  n = iconst.i64 32
  memcpy dst, src, n
  return
}
func @eq32_mask(i64, i64, i64) -> i64 local inlinehint target_features "avx" {
block0(p: i64, q: i64, a: i64):
  a0 = load.v128 notrap p
  b0 = load.v128 notrap q
  e0 = vicmp.i8x16 eq a0, b0
  m = vbitmask.i8x16 e0
  mm = uext.i64 m
"#,
        );
        let eq_body = chain("s", "mm", "a", 15);
        writeln!(src, "{eq_body}  return s15\n}}").unwrap();
        src += "func @big_always(i64, i64) -> i64 local alwaysinline {\nblock0(a: i64, b: i64):\n";
        let mut pad = String::from("a");
        for i in 0..3200 {
            writeln!(src, "  pad{i} = iadd {pad}, b").unwrap();
            pad = format!("pad{i}");
        }
        writeln!(src, "  return {pad}\n}}").unwrap();
        src += r#"func @big_avx(i64, i64, i64) -> v256 export target_features "avx" {
  ss0 = slot 32 align 32
block0(p: i64, q: i64, k: i64):
  s = stack_addr ss0
  w = call @big_always(k, k)
  b0 = call @bcast(p)
  b1 = call @bcast(p)
  b2 = call @bcast(p)
  b3 = call @bcast(p)
  r0 = vfadd.f32x8 b0, b1
  r1 = vfadd.f32x8 b2, b3
  r = vfadd.f32x8 r0, r1
  store notrap r, s
  call @storeu(q, s)
  call @storeu(q, s)
  call @storeu(q, s)
  call @storeu(q, s)
  t0 = call @eq32_mask(p, q, w)
  t1 = call @eq32_mask(p, q, t0)
  t2 = call @eq32_mask(p, q, t1)
  t3 = call @eq32_mask(p, q, t2)
  z = iconst.i64 0
  c = icmp eq t3, z
  brif c, block1, block2
block1:
  return r
block2:
  return r0
}
"#;
        let mut opt = parse(&src);
        opt.decls.x86_64 = true;
        optimize_module_staged(&mut opt, OptLevel::O2, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&opt).unwrap();
        assert!(!calls(&opt, "big_avx", "bcast") && !calls(&opt, "big_avx", "storeu"));
        assert!(calls(&opt, "big_avx", "eq32_mask"), "v128 compare-to-mask must not bypass repeat/size caps");

        // 2) Explicit `#[target_feature]` caller admits small zero-slot baseline leaves past `max_size`
        //    (up to copy cap), rejecting stack-slot leaves and session-only target_feature callers.
        let mut ef_src = format!(
            "data @keep export rodata align 8 zero 16 reloc 0 @small_leaf reloc 8 @slot_leaf\n\
             func @small_leaf(i64, i64) -> i64 export inlinehint {{\nblock0(p: i64, len: i64):\n{}  return v5\n}}\n\
             func @slot_leaf(i64, i64) -> i64 export inlinehint {{\n  ss0 = slot 16 align 8\nblock0(p: i64, len: i64):\n  sp0 = stack_addr ss0\n  mask = iconst.i64 8\n  off = band len, mask\n  sp = iadd sp0, off\n  store notrap p, sp\n  ld = load.i64 notrap sp\n{}  return v5\n}}\n\
             func @big_always(i64, i64) -> i64 local alwaysinline {{\nblock0(a: i64, b: i64):\n",
            chain("v", "p", "len", 5),
            chain("v", "ld", "len", 5),
        );
        let mut pad = String::from("a");
        for k in 0..3400 {
            writeln!(ef_src, "  pad{k} = iadd {pad}, b").unwrap();
            pad = format!("pad{k}");
        }
        writeln!(ef_src, "  return {pad}\n}}").unwrap();
        writeln!(ef_src, "func @explicit_caller(i64, i64) -> i64 export target_features \"{AVX2_FEATURES}\" explicit_target_features {{\nblock0(a: i64, b: i64):\n  v0 = call @big_always(a, b)\n  v1 = call @small_leaf(v0, b)\n  v2 = call @slot_leaf(v1, b)\n  return v2\n}}").unwrap();
        writeln!(ef_src, "func @session_caller(i64, i64) -> i64 export target_features \"{AVX2_FEATURES}\" {{\nblock0(a: i64, b: i64):\n  v0 = call @big_always(a, b)\n  v1 = call @small_leaf(v0, b)\n  return v1\n}}").unwrap();
        writeln!(ef_src, "func @explicit_many(i64, i64) -> i64 export target_features \"{AVX2_FEATURES}\" explicit_target_features {{\nblock0(a: i64, b: i64):\n  v0 = call @big_always(a, b)").unwrap();
        for k in 0..12 {
            writeln!(ef_src, "  v{} = call @small_leaf(v{k}, b)", k + 1).unwrap();
        }
        writeln!(ef_src, "  return v12\n}}").unwrap();
        let ef_orig = parse(&ef_src);
        let mut ef_opt = ef_orig.clone();
        crate::optimize_module_hooked_for_target(&mut ef_opt, OptLevel::O2, None, "x86_64-unknown-linux-gnu", InlinePolicy::Default);
        verify_module(&ef_opt).unwrap();
        assert!(!calls(&ef_opt, "explicit_caller", "small_leaf"), "explicit target_feature caller inlines zero-slot leaf past max_size");
        assert!(calls(&ef_opt, "explicit_caller", "slot_leaf"), "stack-slot leaf must not bypass max_size");
        assert!(calls(&ef_opt, "session_caller", "small_leaf"), "session-only target_features must not bypass max_size");
        assert_eq!(call_count(&ef_opt, "explicit_many", "small_leaf"), 12 - FEATURE_CALLER_LEAF_MAX_COPIES as usize);
        interp_check_i64(&ef_orig, &ef_opt, "explicit_caller", &[&[7, 4]]);
    }

    // -------------------------------------------------------------------------
    // Unwind / invoke / terminate-pad rewriting (Itanium + MSVC EH)
    // -------------------------------------------------------------------------

    #[test]
    fn unwind_invoke_and_msvc_eh_terminate_pad_rewriting() {
        // 1) Itanium unwind + MSVC continuing catch pad vs terminate pad.
        let make_eh = |term_pad: bool| {
            let pad_body = if term_pad {
                "  exc = landingpad\n  call @abort_now()\n  trap 1\n"
            } else {
                "  exc = landingpad\n  neg = iconst.i64 -1\n  return neg\n"
            };
            format!(
                r#"unwind
decl @maybe_throw(i64) import cold
decl @_Unwind_Resume(ptr) import cold
decl @cleanup_log(i64) import nounwind
decl @abort_now() import cold noreturn nounwind
func @callee_cleanup(i64) -> i64 local alwaysinline {{
block0(x: i64):
  call @maybe_throw(x)
  invoke block1, unwind block2
block1:
  one = iconst.i64 1
  r = iadd x, one
  return r
block2: cold
  e = landingpad
  call @cleanup_log(x)
  call @_Unwind_Resume(e)
  trap 1
}}
func @caller(i64) -> i64 export {{
block0(x: i64):
  r = call @callee_cleanup(x)
  invoke block1(r), catch block2
block1(v: i64):
  return v
block2: cold
{pad_body}}}
"#
            )
        };

        // Itanium unwind (msvc_eh = false): inner throw rewrites to invoke outer catch pad; semantics match!
        let it_orig = parse(&make_eh(false));
        let mut it_opt = it_orig.clone();
        optimize_module_with_inlining(&mut it_opt, OptLevel::O2);
        verify_module(&it_opt).unwrap();
        assert!(!calls(&it_opt, "caller", "callee_cleanup"));
        let run_eh = |m: &Module, x: i64| {
            let logs = std::cell::RefCell::new(Vec::new());
            let mut interp = Interpreter::new(m);
            interp.register_host("cleanup_log", |_, args| { logs.borrow_mut().push(args[0].bits as i64); Ok(vec![]) });
            interp.register_host("maybe_throw", |_, args| if args[0].bits != 0 { Err(Trap::Unwind(7)) } else { Ok(vec![]) });
            let r = interp.call("caller", &[Val::i64(x)]).unwrap();
            (r, logs.take())
        };
        for x in [0, 5] {
            assert_eq!(run_eh(&it_opt, x), run_eh(&it_orig, x));
        }

        // MSVC continuing catch pad (O0): inner cleanup promotes to `catch: true` and `_Unwind_Resume` chains to jump.
        let mut msvc_cont = parse(&make_eh(false));
        msvc_cont.decls.msvc_eh = true;
        assert!(inline_always(&mut msvc_cont));
        verify_module(&msvc_cont).unwrap();
        let fc = body(&msvc_cont, "caller");
        assert!(!text(&msvc_cont, "caller").contains("call @_Unwind_Resume"), "O0 MSVC EH must chain promoted resume:\n{fc}");
        assert!(fc.layout_insts().any(|(_, i)| matches!(*fc.inst(i), InstData::Invoke { catch: true, .. })));
        for x in [0, 5] {
            assert_eq!(run_eh(&msvc_cont, x), run_eh(&it_orig, x));
        }

        // MSVC terminate pad (`catch (...)` that neither reads exception nor continues):
        // inner cleanup MUST stay unpromoted (`catch: false`) and `_Unwind_Resume` invokes the terminate pad.
        let mut msvc_term = parse(&make_eh(true));
        msvc_term.decls.msvc_eh = true;
        assert!(inline_always(&mut msvc_term));
        verify_module(&msvc_term).unwrap();
        let ft = body(&msvc_term, "caller");
        let has_unpromoted = ft.layout_insts().any(|(_, i)| matches!(*ft.inst(i), InstData::Invoke { catch: false, .. }));
        assert!(has_unpromoted, "MSVC terminate pad must keep inner cleanup unpromoted:\n{ft}");

        // 2) `catches_in_pad`: under MSVC EH, a catching callee must NOT inline into cleanup code.
        let catch_in_cleanup = r#"unwind
decl @maybe_throw(i64) import cold
decl @_Unwind_Resume(ptr) import cold
func @catching_helper(i64) -> i64 local alwaysinline {
block0(x: i64):
  call @maybe_throw(x)
  invoke block1, catch block2
block1:
  return x
block2: cold
  e = landingpad
  z = iconst.i64 0
  return z
}
func @outer(i64) -> i64 export {
block0(x: i64):
  call @maybe_throw(x)
  invoke block1, unwind block2
block1:
  return x
block2: cold
  e = landingpad
  ignored = call @catching_helper(x)
  call @_Unwind_Resume(e)
  trap 1
}
"#;
        let mut m_msvc = parse(catch_in_cleanup);
        m_msvc.decls.msvc_eh = true;
        optimize_module_with_inlining(&mut m_msvc, OptLevel::O2);
        verify_module(&m_msvc).unwrap();
        assert!(calls(&m_msvc, "outer", "catching_helper"), "MSVC EH must refuse catching callee in cleanup pad");

        let mut m_itanium = parse(catch_in_cleanup);
        optimize_module_with_inlining(&mut m_itanium, OptLevel::O2);
        verify_module(&m_itanium).unwrap();
        assert!(!calls(&m_itanium, "outer", "catching_helper"), "Itanium EH may inline catching callee in cleanup pad");
    }

    // -------------------------------------------------------------------------
    // Lifetimes, `byval` slot isolation & scoped load flags
    // -------------------------------------------------------------------------

    #[test]
    fn byval_slot_isolation_and_inlined_slot_lifetimes() {
        // 1) Inlining a `byval` callee isolates its writes into a fresh copy slot.
        let byval_orig = parse(r#"
func @mutate_copy(i64 byval 24 8, i64) -> i64 local {
block0(copy: i64, original: i64):
  ten = iconst.i64 10
  store ten, copy+16
  observed = load.i64 original+16
  return observed
}
func @driver(i64) -> i64 export {
  ss0 = slot 24 align 8
block0(x: i64):
  obj = stack_addr ss0
  store x, obj+16
  r = call @mutate_copy(obj, obj)
  return r
}
"#);
        let mut byval_opt = byval_orig.clone();
        optimize_module_with_inlining(&mut byval_opt, OptLevel::O2);
        verify_module(&byval_opt).unwrap();
        assert!(!calls(&byval_opt, "driver", "mutate_copy"));
        interp_check_i64(&byval_orig, &byval_opt, "driver", &[&[37], &[-9]]);

        // 2) `inline_call` emits Lifetime Start/End for unmarked slots `>= SCOPED_SLOT_MIN_BYTES` (64B)
        //    (skipping <64B slots) and strips `SCOPED`/`READONLY` flags on inlined loads; O0 drops lifetimes.
        let mut lm = parse(r#"
func @callee(ptr) -> i64 local alwaysinline {
  ss0 = slot 64 align 8
  ss1 = slot 16 align 8
block0(p: ptr):
  a = stack_addr ss0
  b = stack_addr ss1
  v = load.i64 notrap readonly scoped p
  store notrap v, a
  store notrap v, b
  x = load.i64 notrap a
  y = load.i64 notrap b
  r = iadd x, y
  return r
}
func @caller(ptr) -> i64 export {
block0(p: ptr):
  r = call @callee(p)
  return r
}
"#);
        let (cid, kid) = (fid(&lm, "callee"), fid(&lm, "caller"));
        let callee = lm.body(cid).unwrap().clone();
        let mut direct_caller = lm.body(kid).unwrap().clone();
        let (entry, call) = (direct_caller.layout[0], direct_caller.block_insts(direct_caller.layout[0])[0]);
        let (cloned, cont) = inline_call(&mut direct_caller, entry, 0, call, &callee);
        direct_caller.layout.extend(cloned);
        direct_caller.layout.push(cont);
        if crate::options().lifetimes {
            let starts = direct_caller.layout_insts().filter(|&(_, i)| matches!(direct_caller.inst(i), InstData::Lifetime { kind: LifetimeKind::Start, .. })).count();
            let ends = direct_caller.layout_insts().filter(|&(_, i)| matches!(direct_caller.inst(i), InstData::Lifetime { kind: LifetimeKind::End, .. })).count();
            assert_eq!((starts, ends), (1, 1), "only the 64B slot (>= SCOPED_SLOT_MIN_BYTES) gets Start/End");
        }
        assert!(direct_caller.layout_insts().all(|(_, i)| !matches!(*direct_caller.inst(i), InstData::Load { flags, .. } if flags.contains(MemFlags::SCOPED) || flags.contains(MemFlags::READONLY))));

        // O0 alwaysinline drops all lifetime markers.
        crate::optimize_module(&mut lm, OptLevel::O0);
        verify_module(&lm).unwrap();
        assert!(!body(&lm, "caller").layout_insts().any(|(_, i)| matches!(body(&lm, "caller").inst(i), InstData::Lifetime { .. })));
    }

    // -------------------------------------------------------------------------
    // Partial, cold-tail & x86-64 second-guard-split inlining
    // -------------------------------------------------------------------------

    #[test]
    fn partial_cold_tail_and_second_guard_split_inlining() {
        // 1) Diverging cold-tail sharing at O2/O3 (with unwind/invoke, single-site, alwaysinline, noinline, variadic).
        let cold = chain("v", "x", "y", 12);
        let guard_src = |hint: &str, sites: usize| {
            let mut s = format!(
                "unwind\ndecl @__forge_test_throw(i64) import noreturn\nfunc @guard(i64, i64, i64) -> i64 local {hint} {{\nblock0(tag: i64, x: i64, y: i64):\n  brif tag, block1, block2\nblock1:\n  a = iadd x, y\n  return a\nblock2: cold\n{cold}  call @__forge_test_throw(v12)\n  trap 1\n}}\n"
            );
            for n in 0..sites {
                writeln!(s, "func @site{n}(i64, i64, i64) -> i64 export {{\nblock0(tag: i64, x: i64, y: i64):\n  r = call @guard(tag, x, y)\n  invoke block1(r), catch block2\nblock1(res: i64):\n  return res\nblock2:\n  exc = landingpad\n  return exc\n}}").unwrap();
            }
            s
        };
        for level in [OptLevel::O2, OptLevel::O3] {
            for (hint, sites, shares) in [("", 1, false), ("alwaysinline", 4, false), ("", 4, true)] {
                let orig = parse(&guard_src(hint, sites));
                let mut opt = orig.clone();
                optimize_module_staged(&mut opt, level, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
                verify_module(&opt).unwrap();
                assert_eq!(calls(&opt, "site0", "guard"), shares, "{level:?} {hint} {sites}");
                let gid = fid(&opt, "guard");
                let f = body(&opt, "site0");
                for (b, i) in f.layout_insts() {
                    if matches!(*f.inst(i), InstData::Call { callee, .. } if callee == gid) {
                        assert!(f.blocks[b.index()].cold, "shared cold-tail call must live in a cold block");
                    }
                }
                interp_check_i64(&orig, &opt, "site0", &[&[1, 11, 3], &[0, 11, 3]]);
            }
        }
        // `noinline` and variadic callees never cold-tail split (call remains in warm entry block).
        for (hint, var_sig, var_body, var_arg) in [
            ("noinline", "", "", ""),
            ("", ", ...", "  ap = variadic_start\n  va = load.i64 ap\n", ", y"),
        ] {
            let mut s = format!(
                "decl @sink(i64) import cold nounwind\nfunc @guard(i64, i64, i64{var_sig}) -> i64 local {hint} {{\nblock0(tag: i64, x: i64, y: i64):\n  brif tag, block1, block2\nblock1:\n{var_body}  a = iadd x, {}\n  return a\nblock2: cold\n{cold}  call @sink(v12)\n  trap 1\n}}\n",
                if var_sig.is_empty() { "y" } else { "va" }
            );
            for n in 0..4 {
                writeln!(s, "func @site{n}(i64, i64, i64) -> i64 export {{\nblock0(tag: i64, x: i64, y: i64):\n  r = call @guard(tag, x, y{var_arg})\n  return r\n}}").unwrap();
            }
            let mut m = parse(&s);
            m.decls.whole_program = true;
            optimize_module_staged(&mut m, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
            verify_module(&m).unwrap();
            let gid = fid(&m, "guard");
            let f = body(&m, "site0");
            let call_b = f.layout_insts().find_map(|(b, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if callee == gid).then_some(b)).unwrap();
            assert!(!f.blocks[call_b.index()].cold);
        }

        // 2) x86-64 second-guard split (`guard_split_plan`): matches decoder shape, rejects unsafe guards,
        //    splits only in large non-shared callers on x86-64 Default O3 (never whole-program / ShareCallees / non-x86-64).
        let mut slow = String::new();
        let mut prev = String::from("acc4");
        for k in 0..40 {
            let next = format!("x{k}");
            let (op, arg) = if k % 2 == 0 { ("imul", "n") } else { ("iadd", "a") };
            writeln!(slow, "  {next} = {op} {prev}, {arg}").unwrap();
            prev = next;
        }
        let decoder = format!(
            r#"func @helper(i64 sret, i64, i64) local {{
  ss0 = slot 8 align 8
block0(p: i64, q: i64, bias: i64):
  n = load.i64 notrap q
  a = load.i64 notrap q+8
  zero = iconst.i64 0
  ok = icmp ult a, n
  brif ok, block10, block11
block10:
  b = load.i64 notrap q+8
  eight = iconst.i64 8
  small = icmp ult b, eight
  brif small, block1, block2
block1:
  r1 = iadd a, n
  jump block20(r1)
block11:
  r0 = isub n, a
  jump block20(r0)
block2:
  s0 = iadd a, a
  jump block3(s0, zero)
block3(acc3: i64, i3: i64):
  acc = iadd acc3, i3
  one = iconst.i64 1
  next = iadd i3, one
  more = icmp ult next, n
  brif more, block3(acc, next), block4(acc)
block4(acc4: i64):
{slow}  jump block20({prev})
block20(v: i64):
  w = iadd v, bias
  store w, p
  return
}}
"#
        );
        let plan_of = |s: &str| {
            let m = parse(s);
            let f = body(&m, "helper");
            guard_split_plan(f, callee_cost(f, &m.decls, 0, &[]), &m.decls, &[])
        };
        assert!(plan_of(&decoder).is_some());
        for bad in [
            decoder.replace("  b = load.i64 notrap q+8", "  store notrap a, p\n  b = load.i64 notrap q+8"),
            decoder.replace("  b = load.i64 notrap q+8", "  b = load.i64 volatile q+8"),
            decoder.replace("  b = load.i64 notrap q+8", "  b = atomic_load.i64 acquire q"),
            decoder.replace("  brif more, block3(acc, next), block4(acc)", "  jump block4(acc)"),
            decoder.replace("block1:\n  r1 = iadd a, n\n  jump block20(r1)", "block1:\n  jump block1"),
        ] {
            assert!(plan_of(&bad).is_none(), "unsafe guard accepted:\n{bad}");
        }
        if crate::options().inline_threshold.is_none() {
            let large_pad = format!("{}{}", chain("u", "a", "n", 80), chain("v", "u80", "n", 80));
            let mut full_src = decoder.clone();
            writeln!(full_src, "func @c0(i64, i64) -> i64 export {{\n  ss0 = slot 8 align 8\n  ss1 = slot 16 align 8\nblock0(a: i64, n: i64):\n  p = stack_addr ss0\n  q = stack_addr ss1\n{large_pad}  bias = iadd u80, v80\n  store notrap n, q\n  store notrap a, q+8\n  call @helper(p, q, bias)\n  r = load.i64 notrap p\n  return r\n}}").unwrap();
            for k in 1..260 {
                writeln!(full_src, "func @c{k}(i64, i64) -> i64 export {{\n  ss0 = slot 8 align 8\n  ss1 = slot 16 align 8\nblock0(a: i64, n: i64):\n  p = stack_addr ss0\n  q = stack_addr ss1\n  bias = iadd a, n\n  store notrap n, q\n  store notrap a, q+8\n  call @helper(p, q, bias)\n  r = load.i64 notrap p\n  return r\n}}").unwrap();
            }
            let orig = parse(&full_src);
            let mut x86 = orig.clone();
            x86.decls.x86_64 = true;
            optimize_module_staged(&mut x86, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
            verify_module(&x86).unwrap();
            assert!(calls(&x86, "c0", "helper") && !calls(&x86, "c1", "helper"));
            assert_eq!(text(&x86, "c0").matches("brif").count(), 2);
            interp_check_i64(&orig, &x86, "c0", &[&[3, 9], &[20, 40], &[9, 5], &[0, 0]]);

            // Stays off on non-x86-64, whole-program, and ShareCallees.
            for (is_x86, whole, pol) in [
                (false, false, InlinePolicy::Default),
                (true, true, InlinePolicy::Default),
                (true, false, InlinePolicy::ShareCallees),
            ] {
                let mut m = orig.clone();
                m.decls.x86_64 = is_x86;
                m.decls.whole_program = whole;
                optimize_module_staged(&mut m, OptLevel::O3, Some(&mut |_: &Module| {}), true, pol);
                assert!(!calls(&m, "c0", "helper"), "split must stay off for x86={is_x86} whole={whole} {pol:?}");
            }
        }
    }

    // -------------------------------------------------------------------------
    // Late devirtualized-call inlining, callback devirt bonus & tiny callees
    // -------------------------------------------------------------------------

    #[test]
    fn late_devirtualized_calls_callback_bonus_and_tiny_callees() {
        // 1) IPCP/early-devirtualized indirect call inlines in `inline_late_calls`
        //    (<= LATE_THRESHOLD anywhere; <= LATE_LOOP_THRESHOLD in loops only; respects `noinline`).
        let late_src = format!(
            r#"func @small_cb(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{}  return v6
}}
func @loop_cb(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{}  return v20
}}
func @never_cb(i64, i64) -> i64 local noinline {{
block0(x: i64, y: i64):
  r = iadd x, y
  return r
}}
func @dispatch_once(ptr, i64, i64) -> i64 local noinline {{
  sig0 = (i64, i64) -> i64
block0(cb: ptr, x: i64, y: i64):
  r = call_indirect sig0, cb(x, y)
  return r
}}
func @dispatch_loop(ptr, i64, i64) -> i64 local noinline {{
  sig0 = (i64, i64) -> i64
block0(cb: ptr, x: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(x, n)
block1(acc: i64, i: i64):
  done = icmp eq i, z
  brif done, block3, block2
block2:
  r = call_indirect sig0, cb(acc, i)
  i1 = isub i, one
  jump block1(r, i1)
block3:
  return acc
}}
func @dispatch_never(ptr, i64, i64) -> i64 local noinline {{
  sig0 = (i64, i64) -> i64
block0(cb: ptr, x: i64, y: i64):
  r = call_indirect sig0, cb(x, y)
  return r
}}
func @driver(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  p1 = symbol_addr @small_cb
  p2 = symbol_addr @loop_cb
  p3 = symbol_addr @never_cb
  a = call @dispatch_once(p1, x, n)
  b = call @dispatch_loop(p2, a, n)
  c = call @dispatch_never(p3, b, n)
  return c
}}
"#,
            chain("v", "x", "y", 6),
            chain("v", "x", "y", 20),
        );
        let orig = parse(&late_src);
        let mut opt = orig.clone();
        opt.decls.whole_program = true;
        optimize_module_with_inlining(&mut opt, OptLevel::O2);
        verify_module(&opt).unwrap();
        assert!(!calls(&opt, "dispatch_once", "small_cb"), "IPCP-devirtualized small callback must inline late:\n{opt}");
        assert!(!calls(&opt, "dispatch_loop", "loop_cb"), "IPCP-devirtualized loop callback must inline late:\n{opt}");
        assert!(calls(&opt, "dispatch_never", "never_cb"), "late inlining must respect noinline");
        interp_check_i64(&orig, &opt, "driver", &[&[7, 4]]);

        // 2) Higher-order walker gets callback-devirtualization bonus for known SymbolAddr
        //    (both native and wasm32) while keeping dynamic callback out of line.
        let walker_src = |ptr32: bool| {
            let (hdr, pt) = if ptr32 { ("ptr32\n", "i32") } else { ("", "ptr") };
            let mut s = format!(
                r#"{hdr}func @cb(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
  r = iadd x, y
  return r
}}
func @walker(i64, i64, {pt}) -> i64 local {{
  sig0 = (i64, i64) -> i64
block0(x: i64, n: i64, f: {pt}):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(x, n)
block1(acc: i64, i: i64):
  done = icmp eq i, z
  brif done, block3, block2
block2:
{}  r = call_indirect sig0, f(v60, i)
  i1 = isub i, one
  jump block1(r, i1)
block3:
  return acc
}}
func @known(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  p = symbol_addr @cb
  r = call @walker(x, n, p)
  return r
}}
"#,
                chain("v", "acc", "i", 60)
            );
            for k in 0..5 {
                writeln!(s, "func @dynamic{k}(i64, i64, {pt}) -> i64 export {{\nblock0(x: i64, n: i64, p: {pt}):\n  r = call @walker(x, n, p)\n  return r\n}}").unwrap();
            }
            s
        };
        for ptr32 in [false, true] {
            let w_orig = parse(&walker_src(ptr32));
            let mut m = w_orig.clone();
            optimize_module_staged(&mut m, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
            verify_module(&m).unwrap();
            assert!(!calls(&m, "known", "walker"), "known SymbolAddr callback must inline walker (ptr32={ptr32})");
            assert!(calls(&m, "dynamic0", "walker"), "dynamic callback must keep walker out of line (ptr32={ptr32})");
            if !ptr32 {
                interp_check_i64(&w_orig, &m, "known", &[&[5, 3]]);
            }
        }

        // 3) Tiny callees inline in phase 2 (even inside a cold block where stage 1 left them) and vanish when dead.
        let tiny_orig = parse(r#"
decl @panic_cold() import cold
func @tiny_id(i64) -> i64 local {
block0(x: i64):
  one = iconst.i64 1
  r = iadd x, one
  return r
}
func @caller(i64) -> i64 export {
block0(x: i64):
  brif x, block1, block2
block1:
  return x
block2: cold
  call @panic_cold()
  r = call @tiny_id(x)
  return r
}
"#);
        let mut tiny_opt = tiny_orig.clone();
        optimize_module_with_inlining(&mut tiny_opt, OptLevel::O2);
        verify_module(&tiny_opt).unwrap();
        assert!(!calls(&tiny_opt, "caller", "tiny_id"), "phase 2 tiny_callees must inline tiny helper");
        assert!(!has_body(&tiny_opt, "tiny_id"), "dead tiny helper must be removed");
        interp_check_i64(&tiny_orig, &tiny_opt, "caller", &[&[0], &[7]]);
    }

    // -------------------------------------------------------------------------
    // Automatic PGO hot/cold inlining & `single_hot_snapshot`
    // -------------------------------------------------------------------------

    #[test]
    fn pgo_cold_untrained_and_hot_caller_cold_block() {
        let mk_chain = |n: usize| {
            let mut s = String::from("  k = iconst.i64 3\n  v0 = imul x, k\n");
            for i in 1..n {
                if i % 2 == 1 {
                    writeln!(s, "  v{i} = bxor v{}, x", i - 1).unwrap();
                } else {
                    writeln!(s, "  v{i} = imul v{}, k", i - 1).unwrap();
                }
            }
            s
        };

        // 1) Untrained (`pgo_entry_count == Some(0)`) caller inlines single-site local (<= 120, <= 256B slots)
        //    and tiny helpers while keeping huge single-site, large-frame single-site, shared, and `noinline` out of line;
        //    O0 inlines none of them.
        let src = format!(
            r#"decl @sink_ptr(i64) import nounwind
func @single_local(i64) -> i64 local {{
block0(x: i64):
{}  return v39
}}
func @huge_single(i64) -> i64 local {{
block0(x: i64):
{}  return v149
}}
func @big_frame_single(i64) -> i64 local {{
  ss0 = slot 512 align 8
block0(x: i64):
  p0 = stack_addr ss0
  store notrap x, p0
  call @sink_ptr(p0)
  v = load.i64 notrap p0
{}  r = iadd v, v29
  return r
}}
func @tiny_wrap(i64) -> i64 export {{
block0(x: i64):
{}  return v6
}}
func @large_shared(i64) -> i64 export {{
block0(x: i64):
{}  return v35
}}
func @never_local(i64) -> i64 local noinline {{
block0(x: i64):
  k = iconst.i64 5
  a = iadd x, k
  return a
}}
func @cold_caller(i64) -> i64 export {{
block0(x: i64):
  r1 = call @single_local(x)
  r2 = call @huge_single(r1)
  r3 = call @big_frame_single(r2)
  r4 = call @tiny_wrap(r3)
  r5 = call @large_shared(r4)
  r6 = call @never_local(r5)
  return r6
}}
func @other(i64) -> i64 export {{
block0(x: i64):
  r = call @large_shared(x)
  return r
}}
"#,
            mk_chain(40),
            mk_chain(150),
            mk_chain(30),
            mk_chain(7),
            mk_chain(36),
        );
        let mut base = parse(&src);
        for f in base.bodies.iter_mut().flatten() {
            f.pgo_entry_count = Some(0);
            f.pgo_block_counts = vec![0; f.blocks.len()];
        }
        let mut o0 = base.clone();
        optimize_module_with_inlining(&mut o0, OptLevel::O0);
        assert!(calls(&o0, "cold_caller", "single_local") && calls(&o0, "cold_caller", "tiny_wrap"));

        let mut o3 = base.clone();
        optimize_module_with_inlining(&mut o3, OptLevel::O3);
        verify_module(&o3).unwrap();
        assert!(!calls(&o3, "cold_caller", "single_local") && !has_body(&o3, "single_local"));
        assert!(!calls(&o3, "cold_caller", "tiny_wrap"));
        assert!(calls(&o3, "cold_caller", "huge_single") && calls(&o3, "cold_caller", "big_frame_single"));
        assert!(calls(&o3, "cold_caller", "large_shared") && calls(&o3, "cold_caller", "never_local"));
        let eval_cold = |m: &Module, x: i64| {
            let mut it = Interpreter::new(m);
            it.register_host("sink_ptr", |_, _| Ok(vec![]));
            it.call("cold_caller", &[Val::i64(x)]).unwrap()
        };
        for x in [0, 7, -42] {
            assert_eq!(eval_cold(&o3, x), eval_cold(&base, x));
        }

        // 2) Hot caller's zero-count `ColdBlock` keeps medium single-site handler out of line,
        //    but inlines tiny size-reducing helper.
        let hot_src = format!(
            r#"func @single_handler(i64) -> i64 local {{
block0(x: i64):
{}  return v39
}}
func @tiny_helper(i64) -> i64 export {{
block0(x: i64):
  k = iconst.i64 11
  a = iadd x, k
  b = bxor a, x
  return b
}}
func @hot_caller(i64, i8) -> i64 export {{
block0(x: i64, mode: i8):
  switch mode, block1 [1: block2]
block1:
  k = iconst.i64 2
  r = imul x, k
  return r
block2:
  e1 = call @single_handler(x)
  e2 = call @tiny_helper(e1)
  return e2
}}
"#,
            mk_chain(40)
        );
        let mut hm = parse(&hot_src);
        profile(&mut hm, "single_handler", 0);
        profile(&mut hm, "tiny_helper", 0);
        let hid = fid(&hm, "hot_caller");
        hm.bodies[hid.index()].as_mut().unwrap().pgo_entry_count = Some(10_000);
        hm.bodies[hid.index()].as_mut().unwrap().pgo_block_counts = vec![10_000, 10_000, 0];
        let h_orig = hm.clone();
        optimize_module_with_inlining(&mut hm, OptLevel::O3);
        verify_module(&hm).unwrap();
        assert!(calls(&hm, "hot_caller", "single_handler"), "hot caller's cold block must not inline medium handler");
        assert!(!calls(&hm, "hot_caller", "tiny_helper"), "hot caller's cold block should inline tiny helper");
        interp_check(&h_orig, &hm, "hot_caller", &[vec![Val::i64(7), Val::i8(0)], vec![Val::i64(7), Val::i8(1)]]);
    }

    #[test]
    fn automatic_hot_snapshot_owner_isolation_and_dead_helper_removal() {
        // 1) `single_hot_snapshot` selects only single-site local non-addr-taken callees in >=4x hot blocks.
        let mut m = parse(r#"
func @repeat(i64) -> i64 local {
block0(x: i64):
  return x
}
func @once(i64) -> i64 local {
block0(x: i64):
  return x
}
func @shared(i64) -> i64 local {
block0(x: i64):
  return x
}
func @taken(i64) -> i64 local {
block0(x: i64):
  return x
}
func @never(i64) -> i64 local noinline {
block0(x: i64):
  return x
}
func @caller(i64) -> i64 export {
block0(x: i64):
  a = call @once(x)
  fp = symbol_addr @taken
  jump block1(a)
block1(v: i64):
  b = call @repeat(v)
  c = call @shared(b)
  d = call @taken(c)
  e = call @never(d)
  jump block2(e)
block2(v2: i64):
  f = call @shared(v2)
  return f
}
"#);
        for name in ["repeat", "once", "shared", "taken", "never", "caller"] {
            profile(&mut m, name, 100);
        }
        let cid = fid(&m, "caller");
        m.bodies[cid.index()].as_mut().unwrap().pgo_block_counts[1] = 1000;
        let (snap, owners) = single_hot_snapshot(&m, 2000, 100);
        assert_eq!(owners[fid(&m, "repeat").index()], Some(cid));
        assert!(snap[fid(&m, "repeat").index()].is_some());
        for name in ["once", "shared", "taken", "never"] {
            assert!(snap[fid(&m, name).index()].is_none(), "{name} must not enter hot snapshot");
        }

        // 2) Snapshot never duplicates through a tiny wrapper into non-owner callers.
        let mut w_src = format!("func @helper(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{}  return v400\n}}\n", chain("v", "x", "y", 400));
        w_src += "func @wrapper(i64, i64) -> i64 local {\nblock0(x: i64, y: i64):\n  r = call @helper(x, y)\n  return r\n}\n";
        for k in 0..8 {
            writeln!(w_src, "func @caller{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  r = call @wrapper(x, y)\n  return r\n}}").unwrap();
        }
        let mut wm = parse(&w_src);
        let (h_id, w_id) = (fid(&wm, "helper"), fid(&wm, "wrapper"));
        profile(&mut wm, "helper", 1000);
        profile(&mut wm, "wrapper", 100);
        wm.bodies[w_id.index()].as_mut().unwrap().pgo_block_counts[0] = 1000;
        for k in 0..8 { profile(&mut wm, &format!("caller{k}"), 1000); }
        let w_orig = wm.clone();
        let tiny = tiny_callees(&wm);
        let (snapshot, owners) = single_hot_snapshot(&wm, 2000, 100);
        assert_eq!(owners[h_id.index()], Some(w_id));
        for k in 0..8 {
            let id = fid(&wm, &format!("caller{k}"));
            let f = wm.bodies[id.index()].as_mut().unwrap();
            assert!(inline_tiny(f, id, &wm.decls, &tiny).0);
            assert!(!inline_hot_snapshot(f, id, &wm.decls, 100, &snapshot, &owners));
            assert!(direct_callees(f).any(|g| g == h_id));
        }
        let wf = wm.bodies[w_id.index()].as_mut().unwrap();
        assert!(inline_hot_snapshot(wf, w_id, &wm.decls, 100, &snapshot, &owners));
        verify_module(&wm).unwrap();
        interp_check_i64(&w_orig, &wm, "caller0", &[&[3, 5]]);

        // 3) End-to-end whole-program x86-64 O3 PGO moves SCC-blocked hot helper in phase 2 and removes dead body.
        let e2e_src = format!(
            r#"func @helper(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
  zero = iconst.i64 0
  cc = icmp eq x, zero
  brif cc, block1, block2
block1:
  r = call @owner(y, x)
  return r
block2:
{}  return v400
}}
func @owner(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  jump block1(x, y)
block1(v: i64, z: i64):
  r = call @helper(v, z)
{}  zero = iconst.i64 0
  c = icmp eq z, zero
  brif c, block2, block1(w40, zero)
block2:
  return w40
}}
"#,
            chain("v", "x", "y", 400),
            chain("w", "r", "z", 40),
        );
        let mut em = parse(&e2e_src);
        em.decls.whole_program = true;
        em.decls.x86_64 = true;
        profile(&mut em, "helper", 1000);
        profile(&mut em, "owner", 100);
        let oid = fid(&em, "owner");
        em.bodies[oid.index()].as_mut().unwrap().pgo_block_counts[1] = 1000;
        let e_orig = em.clone();
        optimize_module_hooked(&mut em, OptLevel::O3, Some(&mut |early| {
            assert!(calls(early, "owner", "helper"), "helper must survive stage 1");
        }));
        verify_module(&em).unwrap();
        assert!(!has_body(&em, "helper"), "late-inlined dead helper must be removed");
        assert!(!calls(&em, "owner", "helper"));
        interp_check_i64(&e_orig, &em, "owner", &[&[3, 5], &[0, 7]]);
    }

    // -------------------------------------------------------------------------
    // InlinePolicy::{Size, MinSize, ShareCallees}, mixed LTO & O3 behavioral gates
    // -------------------------------------------------------------------------

    #[test]
    fn size_minsize_policies_wasm_single_site_pruning_and_mixed_lto() {
        let mul_chain = |n: usize| {
            let mut s = String::new();
            for i in 0..n {
                writeln!(s, "  x{} = imul x{i}, x{i}", i + 1).unwrap();
            }
            s
        };

        // 1) Shared mid-size callee & native single-site move cap under Default / Size / MinSize.
        let big = SIZE_SINGLE_SITE_THRESHOLD + 40;
        let small = SIZE_SINGLE_SITE_THRESHOLD / 2;
        let sz_src = format!(
            "func @mid(i64) -> i64 local {{\nblock0(x0: i64):\n{}  return x24\n}}\n\
             func @big_once(i64) -> i64 local {{\nblock0(x0: i64):\n{}  return x{big}\n}}\n\
             func @small_once(i64) -> i64 local {{\nblock0(x0: i64):\n{}  return x{small}\n}}\n\
             func @a(i64) -> i64 export {{\nblock0(v: i64):\n  r = call @mid(v)\n  s = call @big_once(r)\n  t = call @small_once(s)\n  return t\n}}\n\
             func @b(i64) -> i64 export {{\nblock0(v: i64):\n  r = call @mid(v)\n  return r\n}}\n\
             func @c(i64) -> i64 export {{\nblock0(v: i64):\n  r = call @mid(v)\n  return r\n}}\n",
            mul_chain(24),
            mul_chain(big),
            mul_chain(small),
        );
        let run_pol = |pol: InlinePolicy| {
            let mut m = parse(&sz_src);
            let mut captured = String::new();
            crate::optimize_module_early_with_policy(&mut m, OptLevel::O2, pol, &mut |mid| {
                captured = text(mid, "a");
            });
            (captured.contains("call @mid"), captured.contains("call @big_once"), captured.contains("call @small_once"))
        };
        assert_eq!(run_pol(InlinePolicy::Default), (false, false, false));
        assert_eq!(run_pol(InlinePolicy::Size), (true, true, false));
        assert_eq!(run_pol(InlinePolicy::MinSize), (true, true, false));

        // 2) On wasm32 (`ptr32`), Size/MinSize keep the O2 single-site budget so outer tag checks prune dead branches.
        let wasm_src = format!(
            r#"ptr32
decl @float_fmt(i32) -> i32 import
decl @fast_fmt(i32) -> i32 import
func @format_unexpected(i32, i32) -> i32 local {{
block0(tag: i32, x0: i32):
  zero = iconst.i32 0
  is_f = icmp eq tag, zero
  brif is_f, block1, block2
block1:
  f = call @float_fmt(x0)
  return f
block2:
{}  r = iadd x{big}, tag
  return r
}}
func @caller(i32, i32) -> i32 export {{
block0(tag: i32, x: i32):
  zero = iconst.i32 0
  is_f = icmp eq tag, zero
  brif is_f, block1, block2
block1:
  f = call @fast_fmt(x)
  return f
block2:
  r = call @format_unexpected(tag, x)
  return r
}}
"#,
            mul_chain(big)
        );
        for pol in [InlinePolicy::Size, InlinePolicy::MinSize] {
            let mut m = parse(&wasm_src);
            m.decls.whole_program = true;
            crate::optimize_module_hooked_for_target(&mut m, OptLevel::O2, None, "wasm32-wasip1", pol);
            verify_module(&m).unwrap();
            let t = text(&m, "caller");
            assert!(!t.contains("call @format_unexpected") && !t.contains("call @float_fmt") && !has_body(&m, "format_unexpected"));
        }

        // 3) Mixed-profile LTO: per-function `opt_size s`/`z` preserves size inlining and skips unroll inside O3 module.
        let mut lto_src = format!(
            r#"decl @sink(i64) import
func @mid(i64) -> i64 local {{
block0(x0: i64):
{}  return x30
}}
func @small(i64) -> i64 local {{
block0(x0: i64):
{}  return x14
}}
func @c_o3(i64) -> i64 export {{
block0(x: i64):
  a = call @mid(x)
  b = call @small(a)
  return b
}}
func @c_os(i64) -> i64 export {{
  opt_cap 2
  opt_size s
block0(x: i64):
  a = call @mid(x)
  b = call @small(a)
  return b
}}
func @loop_o3(i64) -> i64 export {{
block0(x: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  four = iconst.i64 4
  jump block1(zero, x)
block1(i: i64, acc: i64):
  c = icmp ult i, four
  brif c, block2, block3
block2:
  call @sink(acc)
  a = imul acc, x
  b = iadd a, i
  ni = iadd i, one
  jump block1(ni, b)
block3:
  return acc
}}
func @loop_os(i64) -> i64 export {{
  opt_cap 2
  opt_size s
block0(x: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  four = iconst.i64 4
  jump block1(zero, x)
block1(i: i64, acc: i64):
  c = icmp ult i, four
  brif c, block2, block3
block2:
  call @sink(acc)
  a = imul acc, x
  b = iadd a, i
  ni = iadd i, one
  jump block1(ni, b)
block3:
  return acc
}}
"#,
            mul_chain(30),
            mul_chain(14),
        );
        for k in 0..4 {
            writeln!(lto_src, "func @c_oz{k}(i64) -> i64 export {{\n  opt_cap 2\n  opt_size z\nblock0(x: i64):\n  a = call @mid(x)\n  b = call @small(a)\n  return b\n}}").unwrap();
        }
        let lto_orig = parse(&lto_src);
        let mut lto_opt = lto_orig.clone();
        lto_opt.decls.whole_program = true;
        crate::optimize_module_hooked_for_target(&mut lto_opt, OptLevel::O3, None, "aarch64-apple-darwin", InlinePolicy::Default);
        verify_module(&lto_opt).unwrap();
        assert!(!calls(&lto_opt, "c_o3", "mid") && !calls(&lto_opt, "c_o3", "small"));
        assert!(calls(&lto_opt, "c_os", "mid") && !calls(&lto_opt, "c_os", "small"));
        assert!(calls(&lto_opt, "c_oz0", "mid") && calls(&lto_opt, "c_oz0", "small"));
        assert!(!crate::util::may_have_loops(body(&lto_opt, "loop_o3")));
        assert!(crate::util::may_have_loops(body(&lto_opt, "loop_os")));
        interp_check_i64(&lto_orig, &lto_opt, "loop_o3", &[&[3]]);
        interp_check_i64(&lto_orig, &lto_opt, "loop_os", &[&[3]]);
    }

    #[test]
    fn share_callees_policy_and_o3_behavioral_gates() {
        // 1) `InlinePolicy::ShareCallees` keeps unspecialized shared bodies out of small callers,
        //    takes fast sides (`partial_plan`) and constant/stack-specialized calls, spares loops/hints/always/single-site,
        //    and matches `Default` in whole-program or O2.
        let body78 = chain("v", "x", "y", 78);
        let mut fields = String::from("  s0 = bxor x, x\n");
        let mut stores = String::new();
        for k in 0..32 {
            writeln!(fields, "  l{k} = load.i64 p+{}\n  store x, p+{}\n  t{k} = imul s{k}, x\n  s{} = iadd t{k}, l{k}", k * 8, k * 8, k + 1).unwrap();
            writeln!(stores, "  pp{k} = stack_addr ss0+{}\n  store x, pp{k}", k * 8).unwrap();
        }
        let sh_src = format!(
            r#"decl @sink(i64) import nounwind
func @work(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{body78}  call @sink(v78)
  return v78
}}
func @hinted(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
{}  call @sink(v100)
  return v100
}}
func @once(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{body78}  call @sink(v78)
  return v78
}}
func @lazy(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
  brif y, block1, block2
block1:
  r = iadd x, y
  return r
block2:
{body78}  call @sink(v78)
  return v78
}}
func @select(i64, i64) -> i64 local {{
block0(x: i64, mode: i64):
  call @sink(x)
  brif mode, block1, block2
block1:
  r = iadd x, mode
  return r
block2:
{}  return w78
}}
func @fields(i64, ptr) -> i64 local {{
block0(x: i64, p: ptr):
{fields}  return s32
}}
func @shared(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  r = call @work(x, y)
  return r
}}
func @guarded(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  r = call @lazy(x, y)
  return r
}}
func @memory(i64, ptr) -> i64 export {{
block0(x: i64, p: ptr):
  r = call @fields(x, p)
  return r
}}
func @constant(i64) -> i64 export {{
block0(x: i64):
  k = iconst.i64 3
  r = call @select(x, k)
  return r
}}
func @stack(i64) -> i64 export {{
  ss0 = slot 256 align 8
block0(x: i64):
  p = stack_addr ss0
{stores}  r = call @fields(x, p)
  return r
}}
func @hint(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  r = call @hinted(x, y)
  return r
}}
func @owner(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  r = call @once(x, y)
  return r
}}
func @looped(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  one = iconst.i64 1
  jump block1(x, y)
block1(acc: i64, n: i64):
  r = call @work(acc, y)
  s = call @stack(r)
  next = isub n, one
  brif next, block1(s, next), block2
block2:
  return s
}}
func @others(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  a = call @select(x, y)
  b = call @lazy(a, y)
  c = call @hinted(b, y)
  return c
}}
"#,
            chain("v", "x", "y", 100),
            chain("w", "x", "mode", 78),
        );
        if crate::options().inline_threshold.is_none() {
            let (orig, sh) = optimize_early_with(&sh_src, InlinePolicy::ShareCallees);
            assert!(calls(&sh, "shared", "work") && calls(&sh, "memory", "fields"));
            assert!(calls(&sh, "guarded", "lazy") && body(&sh, "guarded").layout.len() > 1, "takes fast side of partial_plan");
            for (c, g) in [("constant", "select"), ("stack", "fields"), ("hint", "hinted"), ("owner", "once"), ("looped", "work")] {
                assert!(!calls(&sh, c, g), "ShareCallees should inline {g} into {c}");
            }
            let (_, def) = optimize_early_with(&sh_src, InlinePolicy::Default);
            assert!(!calls(&def, "shared", "work") && !calls(&def, "memory", "fields"));
            interp_check_i64(&orig, &sh, "shared", &[&[11, 3]]);
            interp_check_i64(&orig, &sh, "guarded", &[&[11, 0], &[11, 3]]);
            interp_check_i64(&orig, &sh, "constant", &[&[11]]);
            interp_check_i64(&orig, &sh, "stack", &[&[11]]);
            interp_check_i64(&orig, &sh, "looped", &[&[11, 3]]);

            // Whole-program and O2 ignore ShareCallees.
            let mut whole_sh = orig.clone();
            whole_sh.decls.whole_program = true;
            let mut whole_def = whole_sh.clone();
            optimize_module_staged(&mut whole_sh, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::ShareCallees);
            optimize_module_staged(&mut whole_def, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
            assert_eq!(whole_sh.to_string(), whole_def.to_string());
        }

        // 2) Drop glue outside loops (`ends_meet` pairs alloc+dealloc; `drop_info` ignores dead block args).
        if crate::options().inline_threshold.is_none() {
            let mut glue_src = String::from(
                "decl @__rust_alloc(i64, i64) -> i64 import nounwind\ndecl @__rust_dealloc(i64, i64, i64) import nounwind\n",
            );
            writeln!(glue_src, "func @glue(i64, i64) -> i64 local dropglue {{\nblock0(x: i64, y: i64):\n{}  return v15\n}}", chain("v", "x", "y", 15)).unwrap();
            writeln!(glue_src, "func @glue_free(i64, i64) -> i64 local dropglue {{\nblock0(p: i64, y: i64):\n  x = load.i64 p\n  eight = iconst.i64 8\n  call @__rust_dealloc(p, eight, eight)\n{}  return v13\n}}", chain("v", "x", "y", 13)).unwrap();
            for k in 0..3 {
                writeln!(glue_src, "func @once{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  r = call @glue(x, y)\n  return r\n}}").unwrap();
                writeln!(glue_src, "func @frees{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  sz = iconst.i64 8\n  p = call @__rust_alloc(sz, sz)\n  store x, p\n  r = call @glue_free(p, y)\n  return r\n}}").unwrap();
            }
            let (g_orig, g_opt) = optimize_early_with(&glue_src, InlinePolicy::Default);
            assert!(calls(&g_opt, "once0", "glue") && !calls(&g_opt, "frees0", "glue_free"));
            interp_check_i64(&g_orig, &g_opt, "once0", &[&[11, 3]]);
        }
        // `drop_info` tolerates dead off-layout blocks jumping with stale arguments.
        let mut dm = parse("decl @__rust_dealloc(i64, i64, i64) import\nfunc @f(i64) export {\nblock0(v0: i64):\n  v1 = iconst.i64 8\n  call @__rust_dealloc(v0, v1, v1)\n  jump block1\nblock1:\n  return\n}\n");
        let df_id = fid(&dm, "f");
        let df = dm.bodies[df_id.index()].as_mut().unwrap();
        let (target, v0) = (df.layout[1], df.block_params(df.layout[0])[0]);
        let dead = df.create_block();
        let dest = df.block_call(target, &[v0]);
        let jmp = df.make_inst(InstData::Jump { dest }, &[]);
        df.append_inst(dead, jmp);
        assert!(drop_info(df, &dm.decls).flows.is_empty());

        // 3) Pure backend intrinsic loop helper (`__forge_x86_pshufb`) inlines all 4 unrolled steps and is `no_write`.
        let mut simd_step = String::from("  acc0 = load.v128 notrap state\n  t = vconst 0x0706050403020100, 0x0f0e0d0c0b0a0908\n");
        let mut prev = String::from("acc0");
        for k in 0..3 {
            writeln!(simd_step, "  sh{k} = call @__forge_x86_pshufb(t, {prev})\n  mx{k} = vbxor.i8x16 sh{k}, x").unwrap();
            prev = format!("mx{k}");
        }
        for k in 0..22 {
            writeln!(simd_step, "  p{k} = vbor.i8x16 {prev}, x").unwrap();
            prev = format!("p{k}");
        }
        writeln!(simd_step, "  store notrap {prev}, state").unwrap();
        let pshuf_src = format!(
            "decl @__forge_x86_pshufb(v128, v128) -> v128 import nounwind\n\
             func @step(i64, v128) local inlinehint {{\nblock0(state: i64, x: v128):\n{simd_step}  return\n}}\n\
             func @step4(i64, v128, v128, v128, v128) local inlinehint {{\nblock0(state: i64, a: v128, b: v128, c: v128, d: v128):\n  call @step(state, a)\n  call @step(state, b)\n  call @step(state, c)\n  call @step(state, d)\n  return\n}}\n\
             func @scan(i64, v128) -> v128 export {{\n  ss0 = slot 16 align 16\nblock0(n: i64, x: v128):\n  p = stack_addr ss0\n  store notrap stack x, p\n  one = iconst.i64 1\n  zero = iconst.i64 0\n  jump block1(n)\nblock1(i: i64):\n  done = icmp eq i, zero\n  brif done, block3, block2\nblock2:\n  call @step4(p, x, x, x, x)\n  i2 = isub i, one\n  jump block1(i2)\nblock3:\n  out = load.v128 notrap stack p\n  return out\n}}\n"
        );
        let mut pm = parse(&pshuf_src);
        crate::optimize_module(&mut pm, OptLevel::O3);
        verify_module(&pm).unwrap();
        assert!(!calls(&pm, "scan", "step4") && !calls(&pm, "scan", "step"));
        assert!(crate::fnattr::Summaries::new(&pm.decls).get(fid(&pm, "__forge_x86_pshufb")).is_some_and(|s| s.no_write));

        // 4) O3 hinted loop helper gets `REPEAT_MAX + 2` in native O3 hot loops (keeping `REPEAT_MAX` at O2 / non-loop / wasm32).
        if crate::options().inline_threshold.is_none() {
            let hbody = chain("v", "x", "y", 28);
            let rep_src = format!(
                r#"decl @sink(i64) import nounwind
func @hint_helper(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
{hbody}  return v28
}}
func @loop_caller(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(x, n)
block1(acc: i64, i: i64):
  r0 = call @hint_helper(acc, i)
  c0 = icmp ne r0, z
  brif c0, block2(r0), block3(acc)
block2(a1: i64):
  call @sink(a1)
  a1b = iadd a1, one
  jump block3(a1b)
block3(a2: i64):
  r1 = call @hint_helper(a2, i)
  c1 = icmp ne r1, z
  brif c1, block4(r1), block5(a2)
block4(a3: i64):
  call @sink(a3)
  a3b = iadd a3, one
  jump block5(a3b)
block5(a4: i64):
  r2 = call @hint_helper(a4, i)
  c2 = icmp ne r2, z
  brif c2, block6(r2), block7(a4)
block6(a5: i64):
  call @sink(a5)
  a5b = iadd a5, one
  jump block7(a5b)
block7(a6: i64):
  r3 = call @hint_helper(a6, i)
  c3 = icmp ne r3, z
  brif c3, block8(r3), block9(a6)
block8(a7: i64):
  call @sink(a7)
  a7b = iadd a7, one
  jump block9(a7b)
block9(a8: i64):
  r4 = call @hint_helper(a8, i)
  i2 = isub i, one
  brif i2, block1(r4, i2), block10(r4)
block10(out: i64):
  return out
}}
func @nonloop_caller(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  r0 = call @hint_helper(x, y)
  c0 = icmp ne r0, z
  brif c0, block1(r0), block2(x)
block1(a1: i64):
  call @sink(a1)
  a1b = iadd a1, one
  jump block2(a1b)
block2(a2: i64):
  r1 = call @hint_helper(a2, y)
  c1 = icmp ne r1, z
  brif c1, block3(r1), block4(a2)
block3(a3: i64):
  call @sink(a3)
  a3b = iadd a3, one
  jump block4(a3b)
block4(a4: i64):
  r2 = call @hint_helper(a4, y)
  c2 = icmp ne r2, z
  brif c2, block5(r2), block6(a4)
block5(a5: i64):
  call @sink(a5)
  a5b = iadd a5, one
  jump block6(a5b)
block6(a6: i64):
  r3 = call @hint_helper(a6, y)
  out = iadd r3, a6
  return out
}}
"#
            );
            let r_orig = parse(&rep_src);
            let mut r_o3 = r_orig.clone();
            optimize_module_with_inlining(&mut r_o3, OptLevel::O3);
            assert_eq!(call_count(&r_o3, "loop_caller", "hint_helper"), 5 - (REPEAT_MAX + 2) as usize);
            assert_eq!(call_count(&r_o3, "nonloop_caller", "hint_helper"), 4 - REPEAT_MAX as usize);

            let mut r_o2 = r_orig.clone();
            optimize_module_with_inlining(&mut r_o2, OptLevel::O2);
            assert_eq!(call_count(&r_o2, "loop_caller", "hint_helper"), 5 - REPEAT_MAX as usize);

            let mut r_wasm = r_orig;
            r_wasm.decls.ptr_32 = true;
            for f in r_wasm.bodies.iter_mut().flatten() { f.ptr_32 = true; }
            optimize_module_with_inlining(&mut r_wasm, OptLevel::O3);
            assert_eq!(call_count(&r_wasm, "loop_caller", "hint_helper"), 5 - REPEAT_MAX as usize);
        }

        // 5) Cross-crate `pre_opt` O3 inlines small leaf & loop-leaf while keeping heavy non-leaf out of line,
        //    and native O3 propagates `cold_return` to decl after inlining.
        let xc_src = format!(
            r#"decl @ext(i64) import nounwind
decl @finish_cold(i64) -> i64 import cold nounwind
func @small_leaf(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{}  return v8
}}
func @heavy_nonleaf(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{}  call @ext(v16)
  return v16
}}
func @cold_wrapper(i64) -> i64 export {{
block0(x: i64):
  r = call @finish_cold(x)
  return r
}}
func @caller(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  a = call @small_leaf(x, y)
  b = call @heavy_nonleaf(a, y)
  return b
}}
func @other(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  a = call @small_leaf(x, y)
  b = call @heavy_nonleaf(a, y)
  return b
}}
"#,
            chain("v", "x", "y", 8),
            chain("v", "x", "y", 16),
        );
        let xc_orig = parse(&xc_src);
        let mut xc = xc_orig.clone();
        xc.decls.home = vec![0; xc.decls.funcs.len()];
        for name in ["small_leaf", "heavy_nonleaf"] {
            let id = fid(&xc, name);
            xc.decls.home[id.index()] = 1;
            xc.bodies[id.index()].as_mut().unwrap().pre_opt = true;
        }
        for name in ["caller", "other"] {
            let id = fid(&xc, name);
            xc.decls.home[id.index()] = 2;
            xc.bodies[id.index()].as_mut().unwrap().pre_opt = true;
        }
        optimize_module_with_inlining(&mut xc, OptLevel::O3);
        verify_module(&xc).unwrap();
        assert!(!calls(&xc, "caller", "small_leaf"), "xcrate small leaf should inline at O3");
        assert!(calls(&xc, "caller", "heavy_nonleaf"), "xcrate heavy non-leaf should stay out of line");
        assert!(xc.decls.func(fid(&xc, "cold_wrapper")).cold, "native O3 propagates cold_return to decl");
        interp_check_i64(&xc_orig, &xc, "caller", &[&[5, 3]]);
    }

    // -------------------------------------------------------------------------
    // Dead-function & dead-data removal
    // -------------------------------------------------------------------------

    #[test]
    fn remove_dead_functions_cleans_cycles_and_preserves_roots() {
        let mut m = parse(r#"
data @live_data local rodata align 8 = "\01\00\00\00\00\00\00\00"
data @dead_data local rodata align 8 = "\02\00\00\00\00\00\00\00"
data @dead_vtable local rodata align 8 zero 8 reloc 0 @dead_method
data @alias_target local rodata align 8 = "\03\00\00\00\00\00\00\00"
data_alias @exported_alias export @alias_target
func @dead_method() local {
block0:
  return
}
func @dead_cyc_a() local {
block0:
  call @dead_cyc_b()
  return
}
func @dead_cyc_b() local {
block0:
  call @dead_cyc_a()
  p = symbol_addr @dead_vtable
  return
}
func @live_helper() -> ptr local {
block0:
  p = symbol_addr @live_data
  return p
}
func @rust_eh_personality() local {
block0:
  return
}
func @root() -> ptr export {
block0:
  p = call @live_helper()
  return p
}
"#);
        remove_dead_functions(&mut m);
        verify_module(&m).unwrap();
        for dead in ["dead_method", "dead_cyc_a", "dead_cyc_b"] {
            assert!(!has_body(&m, dead), "unreachable @{dead} must be removed");
        }
        for alive in ["root", "live_helper", "rust_eh_personality"] {
            assert!(has_body(&m, alive), "reachable/root @{alive} must stay");
        }
        assert!(m.decls.data_by_name("live_data").is_some());
        assert!(m.decls.data_by_name("alias_target").is_some());
        assert!(m.decls.data_by_name("dead_data").is_none());
        assert!(m.decls.data_by_name("dead_vtable").is_none());
    }
}
