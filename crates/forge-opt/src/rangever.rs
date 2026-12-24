//! Loop versioning on range checks (`range_version`).
//!
//! ```text
//! p:  jump h(0, s)                       p:  g = n <= len_a - 1 && 1 <= len_a && n <= len_b
//! h(i, q):                                   brif g, h'(0, s), h(0, s)
//!     brif q == s + n, exit, b0          h'(i, q):                (the copy)
//! b0: brif i + 1 < len_a, b1, panic          brif q == s + n, exit, b0'
//! b1: brif i < len_b, b2, panic          b0': jump b1'
//! b2: ...                                b1': jump b2'
//!     jump h(i + 1, q + 1)               b2': ...
//!                                            jump h'(i + 1, q + 1)
//!                                        h(i, q): (the loop as it was)
//! ```
//! Clones an innermost loop when every bounds check `x0 + t * dx < len` can be
//! proven before entry from the loop's own exit test (`n` trips): the cloned
//! copy drops the checks and collapses the resulting jump chain, while the
//! original loop runs on guard failure so any panic fires at the same trip with
//! the same partial writes.
//!
//! Qualifying loops (`O3` only, <= [`MAX_BODY`] insts, <= [`MAX_BLOCKS`] blocks):
//! * single outside entry (not `invoke`; `brif`/`switch` entry splits into a
//!   fresh guard block), single latch, and no calls, invokes, landing pads, or
//!   switches in the body;
//! * header exit test (`==`/`!=` or ordered `<` with `lo0 <= hi` guard) advancing
//!   by `+/- 2^k` (`k <= MAX_EXIT_SHIFT`), using [`crate::carry`] wrapping linear
//!   sums up to 64 bits;
//! * every non-header exit traps/panics, and every check in the body is an
//!   unsigned `x < len` advancing by `+2^k` (`k <= MAX_CHECK_SHIFT`) or `-1`;
//! * outside uses either sit behind a failing check or are header-defined and
//!   dominated by the normal exit with `>= MIN_LIVE_OUT_TRIPS` constant trips;
//! * the loop is not the scalar tail of a SIMD loop emitted by `loop_vectorize`.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::carry::{Lin, MAX_WALK, lin};
use crate::util::*;

/// Largest loop (instructions across all its blocks) that is copied.
const MAX_BODY: usize = 96;
/// Most blocks in a versioned loop (matches `loop_vectorize`'s chain cap).
const MAX_BLOCKS: usize = 16;
const MAX_LOOPS: usize = 8;
/// Max blocks from an outside use back to the failing check.
const MAX_CHAIN: usize = 8;
const MAX_CHECKS: usize = 8;
/// Max power-of-two shift for exit steps (up to 64-byte element stride).
const MAX_EXIT_SHIFT: u32 = 6;
/// Max power-of-two shift for forward check strides (up to 16x).
const MAX_CHECK_SHIFT: u32 = 4;
/// Min constant trip count to version a loop with live-out header values
/// (amortizes entry guard and exit merge on loops `loop_vectorize` declined).
const MIN_LIVE_OUT_TRIPS: u64 = 32;

fn has_simd_ops(f: &Function, b: Block) -> bool {
    f.block_insts(b).iter().any(|&i| match *f.inst(i) {
        InstData::Load { ty, .. } => ty.is_vector(),
        InstData::Store { value, .. } => f.value_type(value).is_vector(),
        InstData::VBinary { .. }
        | InstData::VUnary { .. }
        | InstData::VSelect { .. }
        | InstData::Shuffle { .. } => true,
        _ => false,
    })
}

/// Whether `b` is in a SIMD loop that does not contain `outside`.
fn is_simd_loop_exit_pred(
    f: &Function,
    li: &forge_ir::analysis::LoopInfo,
    b: Block,
    outside: Block,
) -> bool {
    let Some(lp) = li.block_loop[b.index()] else {
        return false;
    };
    !li.loops[lp as usize].blocks.contains(&outside)
        && li.loops[lp as usize]
            .blocks
            .iter()
            .any(|&lb| li.block_loop[lb.index()] == Some(lp) && has_simd_ops(f, lb))
}

/// Whether `b` is an exit (or 1-hop jump bridge) of a SIMD loop.
fn is_simd_exit(
    f: &Function,
    cfg: &forge_ir::analysis::Cfg,
    li: &forge_ir::analysis::LoopInfo,
    b: Block,
    depth: usize,
) -> bool {
    let preds = cfg.preds(b);
    if preds.is_empty() {
        return false;
    }
    preds.iter().all(|&p| {
        if p == b {
            return false;
        }
        if is_simd_loop_exit_pred(f, li, p, b) {
            return true;
        }
        depth > 0
            && matches!(f.terminator(p).map(|t| f.inst(t)), Some(InstData::Jump { dest }) if dest.block == b)
            && is_simd_exit(f, cfg, li, p, depth - 1)
    })
}

/// Whether `b` is a straight-line SIMD body or a 1-hop jump bridge from one.
fn is_simd_straight_body(f: &Function, cfg: &forge_ir::analysis::Cfg, mut b: Block) -> bool {
    for _ in 0..2 {
        if has_simd_ops(f, b) {
            return true;
        }
        let &[p] = cfg.preds(b) else { return false };
        if p == b
            || !matches!(f.terminator(p).map(|t| f.inst(t)), Some(InstData::Jump { dest }) if dest.block == b)
        {
            return false;
        }
        b = p;
    }
    false
}

/// Whether `ph` is the preheader of a scalar tail after a SIMD loop,
/// `runroll`-cloned SIMD loop, or fully-unrolled vector body.
pub(crate) fn is_vector_tail(
    f: &Function,
    cfg: &forge_ir::analysis::Cfg,
    dt: &forge_ir::analysis::DomTree,
    li: &forge_ir::analysis::LoopInfo,
    ph: Block,
    entry_args: &[Value],
) -> bool {
    if is_simd_exit(f, cfg, li, ph, 1) {
        return true;
    }
    let preds = cfg.preds(ph);
    if preds.len() < 2 {
        return false;
    }
    let ph_is_jump = matches!(f.terminator(ph).map(|t| f.inst(t)), Some(InstData::Jump { .. }));
    let forwards_ph_param =
        entry_args.iter().any(|&a| matches!(f.value_def(f.resolve(a)), ValueDef::Param(b, _) if b == ph));
    preds.iter().any(|&p| {
        if (ph_is_jump || forwards_ph_param) && is_simd_exit(f, cfg, li, p, 1) {
            return true;
        }
        if !forwards_ph_param {
            return false;
        }
        if is_simd_loop_exit_pred(f, li, p, ph) && preds.iter().any(|&q| q != p && dt.dominates(q, p)) {
            return true;
        }
        ph_is_jump
            && matches!(f.terminator(p).map(|t| f.inst(t)), Some(InstData::Jump { dest }) if dest.block == ph)
            && is_simd_straight_body(f, cfg, p)
    })
}

/// Constant trip count when `dist` is aligned to `1 << step_shift` and `start` holds.
fn constant_trips(
    f: &Function,
    ty: Type,
    dist: &Lin,
    step_shift: u32,
    start: &Option<(Lin, Value, bool)>,
) -> Option<u64> {
    if let Some((lo0, hi, signed)) = start
        && start_truth(f, ty, lo0, *hi, *signed) != Some(true)
    {
        return None;
    }
    let mut raw = u128::from(dist.k);
    for &(v, c) in &dist.terms {
        let (_, bits) = iconst_of(f, v)?;
        raw = raw.wrapping_add(bits.wrapping_mul(u128::from(c)));
    }
    let d = mask(ty, raw) as u64;
    let step_mask = (1u64 << step_shift) - 1;
    if (d & step_mask) != 0 {
        return None;
    }
    Some(d >> step_shift)
}

/// If `dd` (mod `ty`) is `+/- 2^sh` (`sh <= max_shift`, `sh < bits`), returns `(sh, is_positive)`.
fn pow2_step(ty: Type, dd: u64, max_shift: u32) -> Option<(u32, bool)> {
    let bits = ty.bits();
    let m = mask(ty, u128::from(dd)) as u64;
    if m != 0 && m.is_power_of_two() {
        let sh = m.trailing_zeros();
        if sh <= max_shift && sh < bits {
            return Some((sh, true));
        }
    }
    let neg = mask(ty, u128::from(dd.wrapping_neg())) as u64;
    if neg != 0 && neg.is_power_of_two() {
        let sh = neg.trailing_zeros();
        if sh <= max_shift && sh < bits {
            return Some((sh, false));
        }
    }
    None
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let mut done: SmallVec<[Block; 8]> = SmallVec::new();
    let mut changed = false;
    for _ in 0..MAX_LOOPS {
        let Some(c) = pick(f, cx.decls, &done) else { break };
        done.push(c.header);
        let copy = version(f, &c);
        done.push(copy);
        changed = true;
    }
    changed
}

/// Whether `b` (or a short jump / `invoke` normal-edge chain) unconditionally
/// traps or calls `noreturn` (bounds-check panics under `panic=abort`/`unwind`).
fn is_trap_exit(f: &Function, decls: &ModuleDecls, mut b: Block) -> bool {
    for _ in 0..4 {
        let insts = f.block_insts(b);
        for &i in insts {
            match *f.inst(i) {
                InstData::Trap { .. } => return true,
                InstData::Call { callee, .. } if decls.func(callee).noreturn => return true,
                _ => {}
            }
        }
        let Some(&last) = insts.last() else { return false };
        let next = match *f.inst(last) {
            InstData::Jump { dest } => dest.block,
            InstData::Invoke { normal, .. } => normal.block,
            _ => return false,
        };
        if next == b {
            return false;
        }
        b = next;
    }
    false
}

#[derive(Copy, Clone)]
enum CheckStep {
    /// Forward by `1 << sh` per trip.
    Forward(u32),
    /// Backward by `1` per trip (`x0 - t`).
    BackwardUnit,
}

struct Check {
    /// Block ended by the check branch.
    block: Block,
    /// Edge taken when the index is in range.
    keep: usize,
    /// Index on the first trip (`t = 0`).
    x0: Lin,
    step: CheckStep,
    len: Value,
}

struct Candidate {
    header: Block,
    blocks: Vec<Block>,
    /// Single outside entry edge `(terminator, edge_idx)`.
    entry: (Inst, usize),
    /// Normal exit block and header terminator edge leaving to it.
    out: Block,
    exit_edge: usize,
    /// When true, live-out params attach directly to `out` instead of a new join.
    out_sole_pred: bool,
    /// Header-defined values used after normal exit, paired with outside user blocks.
    live_outs: SmallVec<[(Value, SmallVec<[Block; 2]>); 4]>,
    ty: Type,
    /// Raw distance before `>> step_shift`.
    dist: Lin,
    step_shift: u32,
    /// `lo0 <= hi` (unsigned or signed) for an ordered `<` exit test.
    start: Option<(Lin, Value, bool /* signed */)>,
    checks: SmallVec<[Check; 4]>,
}

/// Evaluates `x` on trip `t` as `x0 + t * dx` from header entry args and steps;
/// all other terms must be loop-invariant.
fn at_trip(
    f: &Function,
    x: &Lin,
    h: Block,
    entry: &[Value],
    steps: &[Option<u64>],
    invariant: &impl Fn(Value) -> bool,
) -> Option<(Lin, u64)> {
    let mut x0 = Lin { terms: SmallVec::new(), k: x.k };
    let mut dx = 0u64;
    for &(v, c) in &x.terms {
        match f.value_def(v) {
            ValueDef::Param(b, k) if b == h => {
                let step = (*steps.get(k as usize)?)?;
                let mut budget = MAX_WALK;
                x0.add_scaled(&lin(f, *entry.get(k as usize)?, &mut budget)?, c)?;
                dx = dx.wrapping_add(step.wrapping_mul(c));
            }
            _ if invariant(v) => x0.add_scaled(&Lin::atom(v), c)?,
            _ => return None,
        }
    }
    Some((x0.sorted(), dx))
}

fn value_lin(f: &Function, v: Value) -> Option<Lin> {
    let mut budget = MAX_WALK;
    Some(lin(f, v, &mut budget)?.sorted())
}

fn pick(f: &Function, decls: &ModuleDecls, done: &[Block]) -> Option<Candidate> {
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    let mut iblock: Option<Vec<Block>> = None;
    let mut users: Option<Vec<SmallVec<[Block; 2]>>> = None;
    let mut in_loop = BitSet::new(f.blocks.len());
    'loops: for (idx, l) in li.loops.iter().enumerate().rev() {
        let h = l.header;
        if done.contains(&h) || l.blocks.len() > MAX_BLOCKS {
            continue;
        }
        // Only version innermost loops: outer loops containing inner loops
        // bloat code with no vectorization payoff.
        if li.loops.iter().any(|other| other.parent == Some(idx as u32)) {
            continue;
        }
        let size: usize = l.blocks.iter().map(|&b| f.block_insts(b).len()).sum();
        if size > MAX_BODY {
            continue;
        }
        in_loop.clear();
        for &b in &l.blocks {
            if f.blocks[b.index()].cold || li.block_loop[b.index()] != Some(idx as u32) {
                continue 'loops;
            }
            in_loop.insert(b.index());
            // Refuse invokes/landing pads (unsafe to clone) and calls/switches (state machines).
            if f.block_insts(b).iter().any(|&i| {
                matches!(
                    *f.inst(i),
                    InstData::LandingPad
                        | InstData::Invoke { .. }
                        | InstData::Switch { .. }
                        | InstData::Call { .. }
                        | InstData::CallIndirect { .. }
                )
            }) {
                continue 'loops;
            }
        }
        // One outside entry edge (not an invoke) and one latch.
        let (mut ph, mut latch) = (None, None);
        for &p in cfg.preds(h) {
            if !dt.is_reachable(p) {
                continue 'loops;
            }
            let slot = if in_loop.contains(p.index()) { &mut latch } else { &mut ph };
            if slot.replace(p).is_some_and(|q| q != p) {
                continue 'loops;
            }
        }
        let (Some(ph), Some(latch)) = (ph, latch) else { continue };
        let Some(et) = f.terminator(ph) else { continue };
        if matches!(*f.inst(et), InstData::Invoke { .. }) {
            continue;
        }
        let entry_edges: SmallVec<[usize; 2]> = (0..num_edges(f, et)).filter(|&e| edge(f, et, e).block == h).collect();
        let [ee] = entry_edges[..] else { continue };
        let dest = edge(f, et, ee);
        let entry_args: SmallVec<[Value; 8]> = f.list(dest.args).iter().copied().collect();
        if is_vector_tail(f, cfg, dt, li, ph, &entry_args) {
            continue;
        }
        let Some(lt) = f.terminator(latch) else { continue };
        let back: SmallVec<[usize; 2]> = (0..num_edges(f, lt)).filter(|&e| edge(f, lt, e).block == h).collect();
        let [be] = back[..] else { continue };
        let Some(ht) = f.terminator(h) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { continue };
        let (body_on_true, out) = match (in_loop.contains(then_dest.block.index()), in_loop.contains(else_dest.block.index())) {
            (true, false) => (true, else_dest.block),
            (false, true) => (false, then_dest.block),
            _ => continue,
        };
        if out == h {
            continue;
        }
        let Some(&InstData::Icmp { cc, args: [a, b] }) = f.value_inst_data(cond) else { continue };
        let ty = f.value_type(a);
        if !ty.is_int() || ty.bits() > 64 || f.value_type(b) != ty {
            continue;
        }
        // Require every non-header loop exit to trap/panic so early-exit
        // search loops (e.g. DFA state machines) are never cloned.
        let mut body_trap_brifs = 0usize;
        for &bb in &l.blocks {
            if bb == h {
                continue;
            }
            let Some(t) = f.terminator(bb) else { continue 'loops };
            let mut exits = 0usize;
            for e in 0..num_edges(f, t) {
                let target = edge(f, t, e).block;
                if !in_loop.contains(target.index()) {
                    if !is_trap_exit(f, decls, target) {
                        continue 'loops;
                    }
                    exits += 1;
                }
            }
            if matches!(*f.inst(t), InstData::Brif { .. }) && exits > 0 {
                body_trap_brifs += 1;
            }
        }
        if body_trap_brifs == 0 {
            continue;
        }
        let latch_args: SmallVec<[Value; 8]> = f.list(edge(f, lt, be).args).iter().copied().collect();
        let iblock = iblock.get_or_insert_with(|| inst_blocks(f));
        let invariant = |v: Value| match f.value_def(v) {
            ValueDef::Param(b, _) => !in_loop.contains(b.index()),
            ValueDef::Result(i, _) => iblock.get(i.index()).is_some_and(|b| b.is_valid() && !in_loop.contains(b.index())),
            ValueDef::Alias(_) => false,
        };
        // Each parameter's step: what the latch passes it, less itself.
        let steps: SmallVec<[Option<u64>; 8]> = f
            .block_params(h)
            .iter()
            .zip(&latch_args)
            .map(|(&q, &a)| {
                let mut d = value_lin(f, a)?;
                d.add_scaled(&Lin::atom(q), u64::MAX)?;
                d.terms.is_empty().then_some(d.k)
            })
            .collect();
        let cc = if body_on_true { cc } else { cc.inverse() };
        let trip = |v: &Lin| at_trip(f, v, h, &entry_args, &steps, &invariant);
        let (dist, step_shift, start) = match cc {
            IntCC::Ne => {
                let Some(mut d) = value_lin(f, a) else { continue };
                let Some(lb) = value_lin(f, b) else { continue };
                if d.add_scaled(&lb, u64::MAX).is_none() {
                    continue;
                }
                let Some((d0, dd)) = trip(&d.sorted()) else { continue };
                let Some((sh, pos)) = pow2_step(ty, dd, MAX_EXIT_SHIFT) else { continue };
                // `d0 + t * dd == 0 (mod 2^W)` first at `t = dist >> sh` if aligned.
                let dist = if pos { d0.scaled(u64::MAX).sorted() } else { d0 };
                (dist, sh, None)
            }
            IntCC::Ult | IntCC::Ugt | IntCC::Slt | IntCC::Sgt => {
                let signed = matches!(cc, IntCC::Slt | IntCC::Sgt);
                let (lo, hi) = if matches!(cc, IntCC::Ult | IntCC::Slt) { (a, b) } else { (b, a) };
                let hi = f.resolve(hi);
                let hi_const = iconst_of(f, hi);
                if !invariant(hi) && hi_const.is_none() {
                    continue;
                }
                let Some((lo0, dx)) = value_lin(f, lo).and_then(|x| trip(&x)) else { continue };
                let Some((sh, true)) = pow2_step(ty, dx, MAX_EXIT_SHIFT) else { continue };
                let mut dist = if let Some((_, bits)) = hi_const {
                    Lin { terms: SmallVec::new(), k: bits as u64 }
                } else {
                    Lin::atom(hi)
                };
                if dist.add_scaled(&lo0, u64::MAX).is_none() {
                    continue;
                }
                let start = (lo0, hi, signed);
                if start_truth(f, ty, &start.0, start.1, signed) == Some(false) {
                    continue;
                }
                (dist.sorted(), sh, Some(start))
            }
            _ => continue,
        };
        let mut checks: SmallVec<[Check; 4]> = SmallVec::new();
        for &bb in &l.blocks {
            if bb == h {
                continue;
            }
            let Some(t) = f.terminator(bb) else { continue };
            let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { continue };
            let Some(&InstData::Icmp { cc, args: [p, q] }) = f.value_inst_data(cond) else { continue };
            let (x, len, keep) = match cc {
                IntCC::Ult => (p, q, 0),
                IntCC::Ugt => (q, p, 0),
                IntCC::Uge => (p, q, 1),
                IntCC::Ule => (q, p, 1),
                _ => continue,
            };
            let (kept, failed) = if keep == 0 { (then_dest.block, else_dest.block) } else { (else_dest.block, then_dest.block) };
            if !in_loop.contains(kept.index()) || in_loop.contains(failed.index()) || kept == failed {
                continue;
            }
            let len = f.resolve(len);
            if f.value_type(x) != ty || f.value_type(len) != ty || !invariant(len) {
                continue;
            }
            let Some((x0, dx)) = value_lin(f, x).and_then(|x| trip(&x)) else { continue };
            let step = match pow2_step(ty, dx, MAX_CHECK_SHIFT) {
                Some((sh, true)) => CheckStep::Forward(sh),
                Some((0, false)) => CheckStep::BackwardUnit,
                _ => continue,
            };
            if checks.len() == MAX_CHECKS {
                break;
            }
            checks.push(Check { block: bb, keep, x0, step, len });
        }
        // Require every trap-exit check in the body to be eliminated; partial
        // versioning still blocks vectorization while paying guard + size overhead.
        if checks.is_empty() || checks.len() != body_trap_brifs {
            continue;
        }
        let typed = |l: &Lin| l.terms.iter().all(|&(v, _)| f.value_type(v) == ty);
        if !typed(&dist) || !checks.iter().all(|c| typed(&c.x0)) || start.as_ref().is_some_and(|s| !typed(&s.0)) {
            continue;
        }
        // Outside uses must lie behind a failing check or be header-defined
        // and dominated by `out` (forwarded via exit-merge block params).
        let users = users.get_or_insert_with(|| outside_users(f));
        let in_header = |v: Value| match f.value_def(v) {
            ValueDef::Param(b, _) => b == h,
            ValueDef::Result(i, _) => iblock.get(i.index()).copied() == Some(h),
            ValueDef::Alias(_) => false,
        };
        let out_preds = cfg.preds(out);
        let out_sole_pred = out_preds == [h];
        let out_dominated_by_h =
            out_sole_pred || out_preds.iter().all(|&p| p == h || (dt.is_reachable(p) && dt.dominates(out, p)));
        let behind_check = |u: Block| -> bool {
            let mut cur = u;
            for _ in 0..MAX_CHAIN {
                let [p] = cfg.preds(cur) else { return false };
                if in_loop.contains(p.index()) {
                    return checks.iter().any(|c| {
                        c.block == *p
                            && f.terminator(*p)
                                .is_some_and(|t| edge(f, t, 1 - c.keep).block == cur && edge(f, t, c.keep).block != cur)
                    });
                }
                cur = *p;
            }
            false
        };
        let mut live_outs: SmallVec<[(Value, SmallVec<[Block; 2]>); 4]> = SmallVec::new();
        for &bb in &l.blocks {
            let params = f.block_params(bb).iter().copied();
            let results = f.block_insts(bb).iter().flat_map(|&i| f.inst_results(i));
            for v in params.chain(results) {
                let mut out_users: SmallVec<[Block; 2]> = SmallVec::new();
                for &u in users.get(v.index()).map_or(&[][..], |u| &u[..]) {
                    if in_loop.contains(u.index()) || behind_check(u) {
                        continue;
                    }
                    if in_header(v) && out_dominated_by_h && dt.dominates(out, u) {
                        out_users.push(u);
                        continue;
                    }
                    continue 'loops;
                }
                if !out_users.is_empty() {
                    live_outs.push((v, out_users));
                }
            }
        }
        // Require a known trip count >= MIN_LIVE_OUT_TRIPS so entry guard and
        // exit merge overhead are amortized on non-vectorized loops.
        if !live_outs.is_empty()
            && constant_trips(f, ty, &dist, step_shift, &start).is_none_or(|n| n < MIN_LIVE_OUT_TRIPS)
        {
            continue;
        }
        let exit_edge = if body_on_true { 1 } else { 0 };
        return Some(Candidate {
            header: h,
            blocks: l.blocks.clone(),
            entry: (et, ee),
            out,
            exit_edge,
            out_sole_pred,
            live_outs,
            ty,
            dist,
            step_shift,
            start,
            checks,
        });
    }
    None
}

/// Deduplicated user blocks per value (aliases resolved), built once per `pick`.
fn outside_users(f: &Function) -> Vec<SmallVec<[Block; 2]>> {
    let mut users: Vec<SmallVec<[Block; 2]>> = vec![SmallVec::new(); f.values.len()];
    for &u in &f.layout {
        for &i in f.block_insts(u) {
            f.for_each_arg(i, |v| {
                let us = &mut users[f.resolve(v).index()];
                if us.last() != Some(&u) {
                    us.push(u);
                }
            });
        }
    }
    users
}

/// Constant truth of `lo0 <= hi`: `Some(true)` omits guard, `Some(false)` rejects loop.
fn start_truth(f: &Function, ty: Type, lo0: &Lin, hi: Value, signed: bool) -> Option<bool> {
    let cc = if signed { IntCC::Sle } else { IntCC::Ule };
    let lo = lo0.terms.is_empty().then(|| mask(ty, u128::from(lo0.k)));
    let hi_bits = iconst_of(f, hi).map(|(_, bits)| bits);
    if let (Some(a), Some(b)) = (lo, hi_bits) {
        return Some(crate::fold::icmp(cc, ty, a, b));
    }
    let full = mask(ty, u128::MAX);
    let taut = if signed {
        let smin = -(1i128 << (ty.bits() - 1));
        let smax = (1i128 << (ty.bits() - 1)) - 1;
        lo.is_some_and(|a| sext(ty, a) == smin) || hi_bits.is_some_and(|b| sext(ty, b) == smax)
    } else {
        lo == Some(0) || hi_bits == Some(full)
    };
    taut.then_some(true)
}

/// Returns `base` when `dist == base << shift` without losing high bits of
/// `base`, so `(base << shift) >>u shift == base` is the exact trip count.
fn shift_base(f: &Function, ty: Type, dist: &Lin, shift: u32) -> Option<Value> {
    if shift == 0 || shift >= ty.bits() || mask(ty, u128::from(dist.k)) != 0 || dist.terms.len() != 1 {
        return None;
    }
    let (base, coef) = dist.terms[0];
    if mask(ty, u128::from(coef)) != (1u128 << shift) {
        return None;
    }
    let full = mask(ty, u128::MAX);
    (crate::instcombine::umax_of(f, base, 0) <= full >> shift).then_some(base)
}

fn emit_lin(f: &mut Function, b: Block, l: &Lin, ty: Type) -> Value {
    let emit = |f: &mut Function, d: InstData| {
        let (i, v) = make1(f, d, ty);
        f.append_inst(b, i);
        v
    };
    let neg1 = mask(ty, u128::from(u64::MAX));
    let mut acc: Option<Value> = None;
    let mut subs: SmallVec<[Value; 4]> = SmallVec::new();
    for &(v, c) in &l.terms {
        let cm = mask(ty, u128::from(c));
        if cm == 0 {
            continue;
        }
        if cm == neg1 {
            subs.push(v);
            continue;
        }
        let term = if cm == 1 {
            v
        } else if cm.is_power_of_two() && cm.trailing_zeros() < ty.bits() {
            let sh = emit(f, const_data(ty, u128::from(cm.trailing_zeros())).expect("integer constant"));
            emit(f, InstData::Binary { op: BinaryOp::Ishl, args: [v, sh] })
        } else {
            let k = emit(f, const_data(ty, cm).expect("integer constant"));
            emit(f, InstData::Binary { op: BinaryOp::Imul, args: [v, k] })
        };
        acc = Some(match acc {
            None => term,
            Some(a) => emit(f, InstData::Binary { op: BinaryOp::Iadd, args: [a, term] }),
        });
    }
    let k = mask(ty, u128::from(l.k));
    if k != 0 {
        let kv = emit(f, const_data(ty, k).expect("integer constant"));
        acc = Some(match acc {
            None => kv,
            Some(a) => emit(f, InstData::Binary { op: BinaryOp::Iadd, args: [a, kv] }),
        });
    }
    for v in subs {
        acc = Some(match acc {
            None => emit(f, InstData::Unary { op: UnaryOp::Ineg, ty, arg: v }),
            Some(a) => emit(f, InstData::Binary { op: BinaryOp::Isub, args: [a, v] }),
        });
    }
    acc.unwrap_or_else(|| emit(f, const_data(ty, 0).expect("integer constant")))
}

fn version(f: &mut Function, c: &Candidate) -> Block {
    let (bmap, vmap) = crate::tagsplit::clone_blocks_mapped(f, &c.blocks);
    let copy = bmap[&c.header];
    // Forward live-out header values through exit-merge block params to preserve dominance.
    if !c.live_outs.is_empty() {
        let ht = f.terminator(c.header).expect("header has exit terminator");
        let ct = f.terminator(copy).expect("cloned header has exit terminator");
        let mut orig_args: SmallVec<[Value; 8]> = f.list(edge(f, ht, c.exit_edge).args).iter().copied().collect();
        let mut copy_args: SmallVec<[Value; 8]> = f.list(edge(f, ct, c.exit_edge).args).iter().copied().collect();
        let mut merged_params: SmallVec<[Value; 4]> = SmallVec::with_capacity(c.live_outs.len());
        if c.out_sole_pred {
            for &(v, _) in &c.live_outs {
                merged_params.push(f.append_block_param(c.out, f.value_type(v)));
                orig_args.push(v);
                copy_args.push(vmap[&v]);
            }
            let orig_list = f.make_list(&orig_args);
            let copy_list = f.make_list(&copy_args);
            edge_mut(f, ht, c.exit_edge).args = orig_list;
            edge_mut(f, ct, c.exit_edge).args = copy_list;
        } else {
            let join = f.create_block();
            let mut forward_params: SmallVec<[Value; 4]> = SmallVec::with_capacity(orig_args.len());
            for &a in &orig_args {
                forward_params.push(f.append_block_param(join, f.value_type(a)));
            }
            for &(v, _) in &c.live_outs {
                merged_params.push(f.append_block_param(join, f.value_type(v)));
                orig_args.push(v);
                copy_args.push(vmap[&v]);
            }
            let to_out = f.block_call(c.out, &forward_params);
            let j = f.make_inst(InstData::Jump { dest: to_out }, &[]);
            f.append_inst(join, j);
            let pos = f.layout.iter().position(|&b| b == c.out).unwrap();
            f.layout.insert(pos, join);
            *edge_mut(f, ht, c.exit_edge) = f.block_call(join, &orig_args);
            *edge_mut(f, ct, c.exit_edge) = f.block_call(join, &copy_args);
        }
        if f.has_aliases() {
            resolve_aliases(f);
        }
        for ((v, out_users), p_v) in c.live_outs.iter().zip(merged_params) {
            for &u in out_users {
                let n = f.block_insts(u).len();
                for idx in 0..n {
                    let inst = f.block_insts(u)[idx];
                    f.map_args(inst, |a| if a == *v { p_v } else { a });
                }
            }
        }
    }
    // In the copy, every check passes.
    for ch in &c.checks {
        let t = f.terminator(bmap[&ch.block]).expect("a check ends its block");
        let dest = edge(f, t, ch.keep);
        *f.inst_mut(t) = InstData::Jump { dest };
    }
    // Collapse check-eliminated jump chains inside the cloned body right away
    // so downstream passes (`carry_store`, `slp`, `bump`) see one body block.
    let mut cloned: SmallVec<[Block; 16]> = c.blocks.iter().map(|b| bmap[b]).collect();
    loop {
        let mut merged_any = false;
        let mut idx = 0;
        while idx < cloned.len() {
            let b = cloned[idx];
            let next_b = match f.terminator(b).map(|t| *f.inst(t)) {
                Some(InstData::Jump { dest })
                    if dest.block != b
                        && dest.block != copy
                        && f.list(dest.args).is_empty()
                        && f.block_params(dest.block).is_empty()
                        && cloned.contains(&dest.block) =>
                {
                    let dst = dest.block;
                    let mut preds = 0usize;
                    for &cb in &cloned {
                        if let Some(ct) = f.terminator(cb) {
                            for e in 0..num_edges(f, ct) {
                                if edge(f, ct, e).block == dst {
                                    preds += 1;
                                }
                            }
                        }
                    }
                    (preds == 1).then_some(dst)
                }
                _ => None,
            };
            if let Some(dst) = next_b {
                f.blocks[b.index()].insts.pop();
                let moved = std::mem::take(&mut f.blocks[dst.index()].insts);
                f.blocks[b.index()].insts.extend(moved);
                if let Some(pos) = f.layout.iter().position(|&x| x == dst) {
                    f.layout.remove(pos);
                }
                if let Some(pos) = cloned.iter().position(|&x| x == dst) {
                    cloned.remove(pos);
                    if pos < idx {
                        idx -= 1;
                    }
                }
                merged_any = true;
            } else {
                idx += 1;
            }
        }
        if !merged_any {
            break;
        }
    }
    // Reuse a jump preheader or split a branch/switch entry edge into a guard block.
    let (et, ee) = c.entry;
    let dest = edge(f, et, ee);
    let guard_blk = if matches!(*f.inst(et), InstData::Jump { .. }) {
        let ph = {
            let blocks = inst_blocks(f);
            blocks[et.index()]
        };
        f.blocks[ph.index()].insts.pop();
        ph
    } else {
        let gb = f.create_block();
        let empty = f.make_list(&[]);
        *edge_mut(f, et, ee) = BlockCall { block: gb, args: empty };
        let pos = f.layout.iter().position(|&b| b == c.header).unwrap();
        f.layout.insert(pos, gb);
        gb
    };
    let ty = c.ty;
    let emit = |f: &mut Function, d: InstData, t: Type| {
        let (i, v) = make1(f, d, t);
        f.append_inst(guard_blk, i);
        v
    };
    let folded_n = shift_base(f, ty, &c.dist, c.step_shift);
    let emitted_dist = folded_n.is_none().then(|| emit_lin(f, guard_blk, &c.dist, ty));
    let mut ok: Option<Value> = None;
    let mut and = |f: &mut Function, x: Value| match iconst_of(f, x).map(|(_, bits)| bits) {
        Some(0) => ok = Some(x),
        Some(_) => {}
        None => {
            if ok.is_some_and(|o| iconst_of(f, o).is_some_and(|(_, bits)| bits == 0)) {
                return;
            }
            ok = Some(match ok {
                None => x,
                Some(o) => emit(f, InstData::Binary { op: BinaryOp::Band, args: [o, x] }, Type::I8),
            });
        }
    };
    if let Some((lo0, hi, signed)) = &c.start
        && start_truth(f, ty, lo0, *hi, *signed) != Some(true)
    {
        let lo0 = emit_lin(f, guard_blk, lo0, ty);
        let hi_val = if let Some((_, bits)) = iconst_of(f, *hi) {
            emit(f, const_data(ty, bits).expect("integer constant"), ty)
        } else {
            *hi
        };
        let cc = if *signed { IntCC::Sle } else { IntCC::Ule };
        let ge = emit(f, InstData::Icmp { cc, args: [lo0, hi_val] }, Type::I8);
        and(f, ge);
    }
    let n = if let Some(base) = folded_n {
        base
    } else {
        let dist = emitted_dist.expect("distance emitted when not folded");
        if c.step_shift == 0 {
            dist
        } else {
            let step_mask = (1u64 << c.step_shift) - 1;
            let always_aligned =
                (c.dist.k & step_mask) == 0 && c.dist.terms.iter().all(|&(_, coef)| (coef & step_mask) == 0);
            if !always_aligned {
                let m = emit(f, const_data(ty, u128::from(step_mask)).expect("integer constant"), ty);
                let rem = emit(f, InstData::Binary { op: BinaryOp::Band, args: [dist, m] }, ty);
                let zero = emit(f, const_data(ty, 0).expect("integer constant"), ty);
                let aligned = emit(f, InstData::Icmp { cc: IntCC::Eq, args: [rem, zero] }, Type::I8);
                and(f, aligned);
            }
            let sh = emit(f, const_data(ty, u128::from(c.step_shift)).expect("integer constant"), ty);
            emit(f, InstData::Binary { op: BinaryOp::Ushr, args: [dist, sh] }, ty)
        }
    };
    let mut n_zero: Option<Value> = None;
    let mut n_minus_one: Option<Value> = None;
    let mut one_val: Option<Value> = None;
    for ch in &c.checks {
        let x0_zero = ch.x0.terms.is_empty() && mask(ty, u128::from(ch.x0.k)) == 0;
        if matches!(ch.step, CheckStep::Forward(0)) && x0_zero {
            let all = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [n, ch.len] }, Type::I8);
            and(f, all);
            continue;
        }
        let x0 = emit_lin(f, guard_blk, &ch.x0, ty);
        match ch.step {
            CheckStep::Forward(0) => {
                let fits = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [x0, ch.len] }, Type::I8);
                and(f, fits);
                let room = emit(f, InstData::Binary { op: BinaryOp::Isub, args: [ch.len, x0] }, ty);
                let all = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [n, room] }, Type::I8);
                and(f, all);
            }
            CheckStep::Forward(k) => {
                let nz = *n_zero.get_or_insert_with(|| {
                    let z = emit(f, const_data(ty, 0).expect("integer constant"), ty);
                    emit(f, InstData::Icmp { cc: IntCC::Eq, args: [n, z] }, Type::I8)
                });
                let one = *one_val.get_or_insert_with(|| emit(f, const_data(ty, 1).expect("integer constant"), ty));
                let nm1 = *n_minus_one.get_or_insert_with(|| emit(f, InstData::Binary { op: BinaryOp::Isub, args: [n, one] }, ty));
                let in0 = emit(f, InstData::Icmp { cc: IntCC::Ult, args: [x0, ch.len] }, Type::I8);
                let len_m1 = emit(f, InstData::Binary { op: BinaryOp::Isub, args: [ch.len, one] }, ty);
                let room = if x0_zero {
                    len_m1
                } else {
                    emit(f, InstData::Binary { op: BinaryOp::Isub, args: [len_m1, x0] }, ty)
                };
                let sh = emit(f, const_data(ty, u128::from(k)).expect("integer constant"), ty);
                let max_steps = emit(f, InstData::Binary { op: BinaryOp::Ushr, args: [room, sh] }, ty);
                let fits = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [nm1, max_steps] }, Type::I8);
                let both = emit(f, InstData::Binary { op: BinaryOp::Band, args: [in0, fits] }, Type::I8);
                let pass = emit(f, InstData::Binary { op: BinaryOp::Bor, args: [nz, both] }, Type::I8);
                and(f, pass);
            }
            CheckStep::BackwardUnit => {
                let nz = *n_zero.get_or_insert_with(|| {
                    let z = emit(f, const_data(ty, 0).expect("integer constant"), ty);
                    emit(f, InstData::Icmp { cc: IntCC::Eq, args: [n, z] }, Type::I8)
                });
                let one = *one_val.get_or_insert_with(|| emit(f, const_data(ty, 1).expect("integer constant"), ty));
                let nm1 = *n_minus_one.get_or_insert_with(|| emit(f, InstData::Binary { op: BinaryOp::Isub, args: [n, one] }, ty));
                let in0 = emit(f, InstData::Icmp { cc: IntCC::Ult, args: [x0, ch.len] }, Type::I8);
                let no_underflow = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [nm1, x0] }, Type::I8);
                let both = emit(f, InstData::Binary { op: BinaryOp::Band, args: [in0, no_underflow] }, Type::I8);
                let pass = emit(f, InstData::Binary { op: BinaryOp::Bor, args: [nz, both] }, Type::I8);
                and(f, pass);
            }
        }
    }
    let args: SmallVec<[Value; 8]> = f.list(dest.args).iter().copied().collect();
    let then_dest = f.block_call(copy, &args);
    let guard = match ok {
        Some(cond) => f.make_inst(InstData::Brif { cond, then_dest, else_dest: dest }, &[]),
        // Every guard was trivially true: the check-free copy always runs.
        None => f.make_inst(InstData::Jump { dest: then_dest }, &[]),
    };
    f.append_inst(guard_blk, guard);
    f.emit_order.clear();
    pipe_fast_mark_cfg_dirty();
    copy
}

#[cfg(test)]
mod tests {
    use crate::test_util::{body, check_buf_kernel, count_ops, interp_check_i64, parse, run_pass_fn, text};
    use crate::{OptLevel, PassCtx, run_pass};
    use forge_interp::Val;
    use forge_ir::verify::verify_module;

    const PANIC: &str = "decl @panic_bounds(i64, i64) import cold noreturn\n";

    fn rv(src: &str, name: &str) -> (forge_ir::Module, forge_ir::Module, bool) {
        run_pass_fn(src, name, "range_version", OptLevel::O3)
    }

    fn f32_bytes(xs: &[f32]) -> Vec<u8> {
        xs.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// Pointer-stepped `iter_mut().enumerate()` over `f32` slices (step = 4)
    /// versions cleanly and preserves partial writes before a panic on short slices.
    #[test]
    fn pointer_stepped_enumerate_versions_and_preserves_partial_writes() {
        let src = format!(
            "{PANIC}func @kernel(i64, i64, i64, i64, i64, i64) local {{\n\
             block0(buf: i64, n: i64, a: i64, na: i64, b: i64, nb: i64):\n  sh = iconst.i64 2\n  bytes = ishl n, sh\n  end = iadd buf, bytes\n  z = iconst.i64 0\n  jump block1(buf, z)\n\
             block1(p: i64, i: i64):\n  pnn = nonnull.i64 p\n  done = icmp eq end, pnn\n  brif done, block5, block2\n\
             block2:\n  four = iconst.i64 4\n  pnext = iadd pnn, four\n  one = iconst.i64 1\n  inext = iadd i, one\n  al = load.f32 notrap p\n  oka = icmp ult i, na\n  brif oka, block3, block6\n\
             block3:\n  off = ishl i, sh\n  pa = iadd a, off\n  x = load.f32 notrap pa\n  okb = icmp ult i, nb\n  brif okb, block4, block7\n\
             block4:\n  pb = iadd b, off\n  y = load.f32 notrap pb\n  diff = fsub y, x\n  prod = fmul al, diff\n  res = fadd x, prod\n  store notrap res, p\n  jump block1(pnext, inext)\n\
             block5:\n  return\n\
             block6: cold\n  call @panic_bounds(i, na)\n  trap 1\n\
             block7: cold\n  call @panic_bounds(i, nb)\n  trap 1\n}}\n"
        );
        let (orig, m, changed) = rv(&src, "kernel");
        assert!(changed);
        let ir = text(&m, "kernel");
        assert_eq!((count_ops(&ir, "call @panic_bounds"), count_ops(&ir, "store notrap ")), (2, 2), "{ir}");

        let buf = f32_bytes(&[0.0, 0.5, 1.0, 0.0]);
        let a = f32_bytes(&[2.0; 4]);
        let b = f32_bytes(&[4.0; 4]);
        for (n, na, nb) in [(0, 0, 0), (1, 1, 1), (3, 3, 3), (3, 3, 2), (3, 1, 3), (2, 0, 2)] {
            check_buf_kernel(&orig, &m, "kernel", &[buf.as_slice(), a.as_slice(), b.as_slice()], |p| {
                vec![Val::u64(p[0]), Val::i64(n), Val::u64(p[1]), Val::i64(na), Val::u64(p[2]), Val::i64(nb)]
            });
        }
    }

    /// Signed `<` exit, reverse check `n - 1 - i`, and `brif` preheader version soundly.
    #[test]
    fn signed_exit_reverse_check_and_brif_preheader_version_soundly() {
        let src = format!(
            "{PANIC}func @rev_copy(i8, i64, i64, i64, i64) -> i64 export {{\n\
             block0(flag: i8, n: i64, src: i64, len: i64, init: i64):\n  z = iconst.i64 0\n  brif flag, block1(z, init), block6(init)\n\
             block1(i: i64, acc: i64):\n  go = icmp slt i, n\n  brif go, block2, block6(acc)\n\
             block2:\n  one = iconst.i64 1\n  nm1 = isub n, one\n  rev = isub nm1, i\n  ok = icmp ult rev, len\n  brif ok, block3, block5\n\
             block3:\n  sh = iconst.i64 3\n  off = ishl rev, sh\n  p = iadd src, off\n  v = load.i64 notrap p\n  acc2 = iadd acc, v\n  inext = iadd i, one\n  jump block1(inext, acc2)\n\
             block5: cold\n  call @panic_bounds(rev, len)\n  trap 1\n\
             block6(res: i64):\n  return res\n}}\n"
        );
        let (orig, m, changed) = rv(&src, "rev_copy");
        assert!(changed);
        let buf: Vec<u8> = [11i64, 22, 33, 44, 0, 0, 0, 0].into_iter().flat_map(i64::to_le_bytes).collect();
        for flag in [0i8, 1] {
            for n in [-2i64, 0, 1, 3, 4, 5] {
                for len in [0i64, 2, 4, 8] {
                    check_buf_kernel(&orig, &m, "rev_copy", &[buf.as_slice()], |p| {
                        vec![Val::i8(flag), Val::i64(n), Val::u64(p[0]), Val::i64(len), Val::i64(0)]
                    });
                }
            }
        }
    }

    /// Guard emission: unsigned `0 <=u n` is omitted while signed `0 <=s n` stays;
    /// `(base << 2) >>u 2` folds only when `base` cannot overflow the shift;
    /// `end - start` emits `isub` (no `imul`) even with an internal non-trap branch.
    #[test]
    fn guard_emission_start_shift_and_distance() {
        let start_ir = |cc: &str| {
            format!(
                "{PANIC}func @loop(i64, i64) -> i64 export {{\n\
                 block0(n: i64, len: i64):\n  z = iconst.i64 0\n  jump block1(z)\n\
                 block1(i: i64):\n  go = icmp {cc} i, n\n  brif go, block2, block5\n\
                 block2:\n  ok = icmp ult i, len\n  brif ok, block3, block4\n\
                 block3:\n  one = iconst.i64 1\n  inext = iadd i, one\n  jump block1(inext)\n\
                 block4: cold\n  call @panic_bounds(i, len)\n  trap 1\n\
                 block5:\n  return z\n}}\n"
            )
        };
        let start_cases: [(&str, usize, usize, &[&[i64]]); 2] = [
            ("ult", 1, 0, &[&[0, 0], &[1, 0], &[3, 4], &[4, 3], &[3, 3]]),
            ("slt", 1, 1, &[&[-2, 0], &[-1, 4], &[0, 0], &[1, 0], &[3, 4], &[4, 3]]),
        ];
        for (cc, ule, sle, cases) in start_cases {
            let (orig, m, changed) = rv(&start_ir(cc), "loop");
            assert!(changed);
            let ir = text(&m, "loop");
            assert_eq!((count_ops(&ir, "icmp ule"), count_ops(&ir, "icmp sle")), (ule, sle), "{ir}");
            interp_check_i64(&orig, &m, "loop", cases);
        }

        let shift_ir = |setup: &str, base: &str| {
            format!(
                "{PANIC}func @loop(i64, i64, i64) -> i64 export {{\n\
                 block0(buf: i64, n: i64, len: i64):\n  z = iconst.i64 0\n{setup}  sh = iconst.i64 2\n  bytes = ishl {base}, sh\n  end = iadd buf, bytes\n  jump block1(buf, z)\n\
                 block1(p: i64, i: i64):\n  pnn = nonnull.i64 p\n  done = icmp eq end, pnn\n  brif done, block5, block2\n\
                 block2:\n  ok = icmp ult i, len\n  brif ok, block3, block6\n\
                 block3:\n  one = iconst.i64 1\n  inext = iadd i, one\n  four = iconst.i64 4\n  pnext = iadd pnn, four\n  jump block1(pnext, inext)\n\
                 block5:\n  return z\n\
                 block6: cold\n  call @panic_bounds(i, len)\n  trap 1\n}}\n"
            )
        };
        let (_, m_fold, ch1) = rv(&shift_ir("  m = iconst.i64 255\n  bounded = band n, m\n", "bounded"), "loop");
        assert!(ch1);
        let ir_fold = text(&m_fold, "loop");
        assert_eq!((count_ops(&ir_fold, "ushr"), count_ops(&ir_fold, "ishl")), (0, 1), "{ir_fold}");

        let (_, m_keep, ch2) = rv(&shift_ir("", "n"), "loop");
        assert!(ch2);
        assert_eq!(count_ops(&text(&m_keep, "loop"), "ushr"), 1);

        let fill_ir = format!(
            "{PANIC}func @fill_nonzero(i64, i64, i64, i64, i8) export {{\n\
             block0(buf: i64, start: i64, end: i64, len: i64, flag: i8):\n  jump block1(start)\n\
             block1(i: i64):\n  go = icmp ult i, end\n  brif go, block2, block7\n\
             block2:\n  ok = icmp ult i, len\n  brif ok, block3, block6\n\
             block3:\n  brif flag, block4, block5\n\
             block4:\n  p = iadd buf, i\n  one8 = iconst.i8 1\n  store notrap one8, p\n  jump block5\n\
             block5:\n  one = iconst.i64 1\n  inext = iadd i, one\n  jump block1(inext)\n\
             block6: cold\n  call @panic_bounds(i, len)\n  trap 1\n\
             block7:\n  return\n}}\n"
        );
        let (_, m_fill, ch3) = rv(&fill_ir, "fill_nonzero");
        assert!(ch3);
        let ir_fill = text(&m_fill, "fill_nonzero");
        assert!(ir_fill.contains("isub") && !ir_fill.contains("imul"), "{ir_fill}");
    }

    /// Live-out header values (>= 32 constant trips): sole-pred exit (with collapsed
    /// cloned body and panic index preservation) and post-loop header exit (join block).
    #[test]
    fn live_out_header_values_and_post_loop_join() {
        let dot32 = format!(
            "{PANIC}func @dot32(i64, i64, i64) -> f32 local {{\n\
             block0(a: i64, b: i64, nb: i64):\n  z = iconst.i64 0\n  s0 = fconst.f32 0x0\n  jump block1(z, s0)\n\
             block1(i: i64, acc: f32):\n  na = iconst.i64 32\n  go = icmp ugt na, i\n  brif go, block2, block4\n\
             block2:\n  one = iconst.i64 1\n  inext = iadd i, one\n  two = iconst.i64 2\n  off = ishl i, two\n  pa = iadd a, off\n  x = load.f32 notrap pa\n  ok = icmp ugt nb, i\n  brif ok, block3, block5\n\
             block3:\n  pb = iadd b, off\n  y = load.f32 notrap pb\n  prod = fmul x, y\n  acc2 = fadd acc, prod\n  jump block1(inext, acc2)\n\
             block4:\n  return acc\n\
             block5: cold\n  call @panic_bounds(i, nb)\n  trap 1\n}}\n"
        );
        let (orig, m, changed) = rv(&dot32, "dot32");
        assert!(changed);
        let ir = text(&m, "dot32");
        assert_eq!((count_ops(&ir, "call @panic_bounds"), count_ops(&ir, "fmul ")), (1, 2), "{ir}");
        // Cloned loop has header + 1 collapsed body block (8 blocks total).
        assert_eq!(body(&m, "dot32").layout.len(), 8, "{ir}");
        let a = f32_bytes(&[1.0; 32]);
        let b = f32_bytes(&[2.0; 32]);
        for nb in [0, 1, 15, 31, 32, 40] {
            check_buf_kernel(&orig, &m, "dot32", &[a.as_slice(), b.as_slice()], |p| vec![Val::u64(p[0]), Val::u64(p[1]), Val::i64(nb)]);
        }

        let two_loops = format!(
            "{PANIC}func @two_loops(i64, i64) -> i64 export {{\n\
             block0(len: i64, extra: i64):\n  n = iconst.i64 32\n  z = iconst.i64 0\n  jump block1(z, z)\n\
             block1(i: i64, acc: i64):\n  go = icmp ult i, n\n  brif go, block2, block4(z)\n\
             block2:\n  ok = icmp ult i, len\n  brif ok, block3, block6\n\
             block3:\n  one = iconst.i64 1\n  inext = iadd i, one\n  acc2 = iadd acc, inext\n  jump block1(inext, acc2)\n\
             block4(j: i64):\n  more = icmp ult j, extra\n  brif more, block5, block7\n\
             block5:\n  one2 = iconst.i64 1\n  jnext = iadd j, one2\n  jump block4(jnext)\n\
             block6: cold\n  call @panic_bounds(i, len)\n  trap 1\n\
             block7:\n  res = iadd acc, i\n  return res\n}}\n"
        );
        let (orig2, m2, ch2) = rv(&two_loops, "two_loops");
        assert!(ch2);
        interp_check_i64(&orig2, &m2, "two_loops", &[&[0, 0], &[1, 1], &[16, 2], &[31, 3], &[32, 0], &[40, 2]]);
    }

    #[test]
    fn skips_vectorized_loop_epilogue_after_licm_preheader() {
        let src = format!(
            "{PANIC}func @scale_checked(i64, i64, i64, i64, f32) export {{\n  noalias_args 0 2\n\
             block0(src: i64, n: i64, dst: i64, dlen: i64, k: f32):\n  z = iconst.i64 0\n  jump block1(z)\n\
             block1(i: i64):\n  go = icmp ult i, n\n  brif go, block2, block4\n\
             block2:\n  ok = icmp ult i, dlen\n  brif ok, block3, block5\n\
             block3:\n  two = iconst.i64 2\n  off = ishl i, two\n  ps = iadd src, off\n  pd = iadd dst, off\n  x = load.f32 notrap ps\n  y = fmul x, k\n  store notrap y, pd\n  one = iconst.i64 1\n  ni = iadd i, one\n  jump block1(ni)\n\
             block4:\n  return\n\
             block5: cold\n  call @panic_bounds(i, dlen)\n  trap 1\n}}\n"
        );
        let mut m = parse(&src);
        let id = m.decls.func_by_name("scale_checked").unwrap();
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: OptLevel::O3, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(run_pass("loop_vectorize", f, &cx), "expected loop_vectorize to vectorize");
        run_pass("licm", f, &cx);
        let changed = run_pass("range_version", f, &cx);
        assert!(!changed, "epilogue cloned:\n{}", text(&m, "scale_checked"));
        verify_module(&m).unwrap();
    }

    /// Rejects loops with non-trap early exits, calls, switches, nested inner
    /// loops, unprovable partial trap checks, or short/unknown live-out trips.
    #[test]
    fn skips_non_versionable_loops() {
        let checked = |decl: &str, name: &str, init: &str, bound: &str, exit_edge: &str, body: &str, exit_blk: &str| {
            format!(
                "{PANIC}{decl}func @{name}(i64, i64, i64, i64) -> i64 export {{\n\
                 block0(hay: i64, len: i64, end: i64, extra: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  {init}\n\
                 block1(at: i64, acc: i64):\n  go = icmp ult at, {bound}\n  brif go, block2, {exit_edge}\n\
                 block2:\n  ok = icmp ult at, len\n  brif ok, block3, block8\n\
                 block3:\n  p = iadd hay, at\n  byte = load.i8 notrap p\n  b64 = uext.i64 byte\n{body}\n\
                 block8: cold\n  call @panic_bounds(at, len)\n  trap 1\n\
                 {exit_blk}\n}}\n"
            )
        };
        let poly_body = "  c31 = iconst.i64 31\n  hm = imul acc, c31\n  h2 = iadd hm, b64\n  next = iadd at, one\n  jump block1(next, h2)";
        let (ret_arg, ret_live) = ("block9(res: i64):\n  return res", "block9:\n  return acc");
        let copy4 = format!(
            "{PANIC}func @copy4(i64, i64, i64, i64, i64) export {{\n\
             block0(buf: i64, out0: i64, end: i64, src0: i64, len: i64):\n  jump block1(out0, src0)\n\
             block1(out_p: i64, src_p: i64):\n  go = icmp ult out_p, end\n  brif go, block2, block6\n\
             block2:\n  three = iconst.i64 3\n  s3 = iadd src_p, three\n  ok1 = icmp ult s3, len\n  brif ok1, block3, block5\n\
             block3:\n  four = iconst.i64 4\n  s4 = iadd src_p, four\n  ok2 = icmp ule src_p, s4\n  brif ok2, block4, block5\n\
             block4:\n  p_src = iadd buf, src_p\n  v = load.i32 notrap p_src\n  p_out = iadd buf, out_p\n  store notrap v, p_out\n  onext = iadd out_p, four\n  jump block1(onext, s4)\n\
             block5: cold\n  z = iconst.i64 0\n  call @panic_bounds(z, len)\n  trap 1\n\
             block6:\n  return\n}}\n"
        );
        for (name, src) in [
            (
                "dfa_find_fwd",
                checked(
                    "",
                    "dfa_find_fwd",
                    "nonempty = icmp ult z, end\n  brif nonempty, block1(z, z), block9(z)",
                    "end",
                    "block9(acc)",
                    "  nsid = iadd acc, b64\n  is_spec = icmp uge nsid, extra\n  brif is_spec, block9(nsid), block4\nblock4:\n  next = iadd at, one\n  jump block1(next, nsid)",
                    ret_arg,
                ),
            ),
            (
                "dfa_call",
                checked(
                    "decl @step_state(i64, i8) -> i64 import\n",
                    "dfa_call",
                    "jump block1(z, z)",
                    "end",
                    "block9(acc)",
                    "  nsid = call @step_state(acc, byte)\n  next = iadd at, one\n  jump block1(next, nsid)",
                    ret_arg,
                ),
            ),
            (
                "dfa_switch",
                checked(
                    "",
                    "dfa_switch",
                    "jump block1(z, z)",
                    "end",
                    "block9(acc)",
                    "  switch byte, block4(acc) [0: block4(acc), 1: block5(acc)]\nblock4(s1: i64):\n  ns1 = iadd s1, one\n  jump block6(ns1)\nblock5(s2: i64):\n  two = iconst.i64 2\n  ns2 = iadd s2, two\n  jump block6(ns2)\nblock6(ns: i64):\n  next = iadd at, one\n  jump block1(next, ns)",
                    ret_arg,
                ),
            ),
            (
                "dfa_nested",
                checked(
                    "",
                    "dfa_nested",
                    "jump block1(z, z)",
                    "end",
                    "block9(acc)",
                    "  jump block4(b64, acc)\nblock4(k: i64, s: i64):\n  more = icmp ugt k, z\n  brif more, block5(k, s), block6(s)\nblock5(k2: i64, s2: i64):\n  knext = isub k2, one\n  snext = iadd s2, one\n  jump block4(knext, snext)\nblock6(s3: i64):\n  next = iadd at, one\n  jump block1(next, s3)",
                    ret_arg,
                ),
            ),
            ("copy4", copy4),
            ("poly", checked("", "poly", "jump block1(z, extra)", "end", "block9", poly_body, ret_live)),
            ("poly16", checked("", "poly16", "lim = iconst.i64 16\n  jump block1(z, extra)", "lim", "block9", poly_body, ret_live)),
        ] {
            assert!(!rv(&src, name).2, "{name} must not be versioned");
        }
    }

    /// Rejects scalar tails after a SIMD loop, a fully-unrolled straight-line
    /// SIMD body, or a `runroll`-cloned SIMD loop.
    #[test]
    fn skips_vector_tail_loops() {
        let make = |name: &str, prefix: &str, bound_inst: &str, bound_val: &str| {
            format!(
                "{PANIC}func @{name}(i64, i64, i64, i64) export {{\n\
                 block0(src: i64, dst: i64, n: i64, len: i64):\n  z = iconst.i64 0\n{prefix}\n\
                 block6(start: i64):\n  jump block7(start)\n\
                 block7(i: i64):\n  {bound_inst}go = icmp ult i, {bound_val}\n  brif go, block8, block10\n\
                 block8:\n  ok = icmp ult i, len\n  brif ok, block9, block11\n\
                 block9:\n  sh = iconst.i64 2\n  off = ishl i, sh\n  ps = iadd src, off\n  pd = iadd dst, off\n\
                   x = load.i32 notrap ps\n  store notrap x, pd\n  one = iconst.i64 1\n  inext = iadd i, one\n  jump block7(inext)\n\
                 block10:\n  return\n\
                 block11: cold\n  call @panic_bounds(i, len)\n  trap 1\n}}\n"
            )
        };
        let simd_loop = "\
  mask = iconst.i64 -4\n  vn = band n, mask\n  has_vec = icmp ne vn, z\n  brif has_vec, block1(z), block6(z)
block1(vi: i64):
  vsh = iconst.i64 2\n  voff = ishl vi, vsh\n  vps = iadd src, voff\n  vpd = iadd dst, voff
  vx = load.v128 notrap vps\n  store notrap vx, vpd\n  vfour = iconst.i64 4\n  vnext = iadd vi, vfour
  vmore = icmp ne vnext, vn\n  brif vmore, block1(vnext), block2
block2:
  jump block6(vnext)";
        let unrolled = "\
  c31 = iconst.i64 31\n  ok_len = icmp ugt len, c31\n  brif ok_len, block1, block6(z)
block1:
  v1 = vconst 0x101010101010101, 0x101010101010101
  ux0 = load.v128 notrap src\n  uy0 = viadd.i8x16 ux0, v1\n  store notrap uy0, dst
  uc32 = iconst.i64 32\n  jump block6(uc32)";
        let runrolled = "\
  c31 = iconst.i64 31\n  rc32 = iconst.i64 32\n  ok_len = icmp ugt len, c31\n  brif ok_len, block1(z), block6(z)
block1(vi: i64):
  more4 = icmp ne vi, rc32\n  brif more4, block2, block3(vi)
block2:
  vsh = iconst.i64 2\n  voff = ishl vi, vsh\n  vps = iadd src, voff\n  vpd = iadd dst, voff
  vx = load.v128 notrap vps\n  store notrap vx, vpd\n  vnext = iadd vi, rc32
  cont = icmp ne vnext, rc32\n  brif cont, block1(vnext), block5
block3(ri: i64):
  jump block4(ri)
block4(vj: i64):
  vsh2 = iconst.i64 2\n  voff2 = ishl vj, vsh2\n  vps2 = iadd src, voff2\n  vpd2 = iadd dst, voff2
  vx2 = load.v128 notrap vps2\n  store notrap vx2, vpd2\n  vfour = iconst.i64 4\n  vjnext = iadd vj, vfour
  cont2 = icmp ne vjnext, rc32\n  brif cont2, block4(vjnext), block5
block5:
  jump block6(rc32)";
        for (name, prefix, bound_inst, bound_val) in [
            ("tail", simd_loop, "", "n"),
            ("unrolled_tail", unrolled, "c32 = iconst.i64 32\n  ", "c32"),
            ("runrolled_tail", runrolled, "c32 = iconst.i64 32\n  ", "c32"),
        ] {
            let (_, _, changed) = rv(&make(name, prefix, bound_inst, bound_val), name);
            assert!(!changed, "{name} must not be versioned");
        }
    }
}
