//! Block scheduling for FP division/sqrt chains and recurrences (`fsched`).
//!
//! Lowering follows IR order. On OoO cores where ready non-critical FP ops can
//! bind ports ahead of critical chains, greedy list scheduling prioritizes
//! *head* instructions (divisions/square roots and their transitive in-block
//! feeders) while preserving in-block data and effect dependences (terminator
//! last). When `CAP` or more in-block values are live and no head is ready,
//! only instructions consuming a live value are eligible; ready heads always
//! bypass `CAP` because stalling the shared non-pipelined div/sqrt unit costs
//! more than extra register pressure.

use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::{OptLevel, PassCtx};

#[derive(Default)]
struct FschedScratch {
    home_block: Vec<Block>,
    home_count: Vec<u32>,
    nuses: Vec<u32>,
    const_def: Vec<Block>,
    const_ncd: Vec<Block>,
    const_list: Vec<(Inst, Block)>,
    fp_heavy: Vec<bool>,
    insts_buf: Vec<Inst>,
}

thread_local! {
    static FSCHED_SCRATCH: crate::util::ScratchPool<FschedScratch> = crate::util::ScratchPool::default();
}

const CAP: usize = 6;
const MAX_INSTS: usize = 2000;

pub(crate) fn expensive(d: &InstData) -> bool {
    matches!(
        d,
        InstData::Binary { op: BinaryOp::Fdiv, .. }
            | InstData::Unary { op: UnaryOp::Sqrt, .. }
            | InstData::VBinary { op: BinaryOp::Fdiv, .. }
            | InstData::VUnary { op: UnaryOp::Sqrt, .. }
    )
}

/// Scalar floating-point arithmetic that [`schedule_recurrence`] reorders.
fn fp_arith(d: &InstData) -> bool {
    matches!(d, InstData::Binary { op: BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul, .. })
}

/// Relative instruction latencies (cycles) for scheduling heuristics.
fn latency(d: &InstData) -> i64 {
    if fp_arith(d) || matches!(d, InstData::VBinary { op: BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul, .. }) {
        3
    } else if expensive(d) {
        13
    } else if matches!(d, InstData::Load { .. }) {
        4
    } else {
        1
    }
}

/// Maximum loop header size for [`schedule_recurrence`].
const MAX_LOOP_INSTS: usize = 64;
/// Minimum recurrence length (cycles/iter) for [`schedule_recurrence`].
const MIN_RECURRENCE: i64 = 6;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // At O1, only reorder qualifying blocks; skip whole-function sinking.
    if cx.level < OptLevel::O2 {
        return schedule_blocks(f);
    }
    let mut sc = crate::util::ScratchPool::take(&FSCHED_SCRATCH, |sc| {
        sc.home_block.capacity() <= 1 << 16
            && sc.home_count.capacity() <= 1 << 16
            && sc.nuses.capacity() <= 1 << 16
            && sc.const_def.capacity() <= 1 << 16
            && sc.const_ncd.capacity() <= 1 << 16
            && sc.const_list.capacity() <= 1 << 15
            && sc.fp_heavy.capacity() <= 1 << 14
            && sc.insts_buf.capacity() <= 1 << 14
    });
    let mut changed = sink_constants(f, &mut sc);
    changed |= sink_increments(f, &mut sc);
    changed |= sink_slack(f);
    changed |= crate::regpress::run(f, cx);
    changed |= schedule_blocks(f);
    changed
}

/// Minimum critical-path depth (cycles) for [`sink_slack`] to consider a block.
const SINK_SLACK_MIN_MAKESPAN: i64 = 32;
/// Minimum slack (cycles) an instruction must have to be sunk toward its first use.
const SINK_SLACK_MIN_SLACK: i64 = 6;
/// Minimum instruction count in a block for [`sink_slack`].
const SINK_SLACK_MIN_INSTS: usize = 48;

fn sink_slack_candidate(f: &Function, i: Inst) -> bool {
    if f.num_results(i) != 1 {
        return false;
    }
    let ty = f.value_type(f.first_result(i));
    if !ty.is_int() || ty.bits() > 64 {
        return false;
    }
    let d = f.inst(i);
    if !d.is_pure() {
        return false;
    }
    match *d {
        // Keep multi-cycle multiplies in place so their latency remains hidden.
        InstData::Binary { op: BinaryOp::Imul | BinaryOp::Smulhi | BinaryOp::Umulhi, .. } => false,
        InstData::Binary { .. } | InstData::Icmp { .. } | InstData::Select { .. } => true,
        InstData::Unary { op, .. } => op != UnaryOp::NonNull,
        _ => false,
    }
}

fn is_remat_const(f: &Function, v: Value) -> bool {
    matches!(
        f.value_inst_data(v),
        Some(InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. })
    )
}

/// Sinks high-slack single-cycle integer ops toward their first in-block use
/// when live register pressure does not grow (`dies_at_k <= 1`), preventing
/// off-critical-path feeders from stalling zero-slack serial chains on OoO
/// schedulers while leaving symmetric parallel chains untouched.
///
/// Phase 1 lifts high-slack partial ops out of contiguous low-slack chains
/// feeding a shared consumer; Phase 2 walks backwards to sink feeder chains
/// and zero-die single-use integer ops right before their first consumer.
fn sink_slack(f: &mut Function) -> bool {
    let any_big = f.layout.iter().any(|&b| {
        let len = f.block_insts(b).len();
        (SINK_SLACK_MIN_INSTS..=MAX_INSTS).contains(&len)
    });
    if !any_big {
        return false;
    }
    let total_uses = f.use_counts();
    let mut changed = false;

    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let n = f.end_insert_pos(b);
        if !(SINK_SLACK_MIN_INSTS..=MAX_INSTS).contains(&n) {
            continue;
        }
        let orig = f.block_insts(b);
        if orig[..n].iter().any(|&i| matches!(f.inst(i), InstData::LandingPad)) {
            continue;
        }
        // Build index map for instructions in `0..n` and local use counts.
        let mut pos_in_orig: FxHashMap<Inst, usize> = FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut local_uses: FxHashMap<Value, u32> = FxHashMap::with_capacity_and_hasher(n, Default::default());
        for (k, &i) in orig[..n].iter().enumerate() {
            pos_in_orig.insert(i, k);
        }
        let mut preds: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); n];
        let mut users: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); n];
        for (k, &i) in orig[..n].iter().enumerate() {
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                *local_uses.entry(v).or_insert(0) += 1;
                if let Some(d) = f.value_inst(v)
                    && let Some(&p) = pos_in_orig.get(&d)
                    && !preds[k].contains(&p)
                {
                    preds[k].push(p);
                    users[p].push(k);
                }
            });
        }
        // Compute ASAP, height, and slack on the dataflow DAG.
        let mut lat = vec![1i64; n];
        for (k, &i) in orig[..n].iter().enumerate() {
            lat[k] = match *f.inst(i) {
                InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. } => 0,
                InstData::Binary { op: BinaryOp::Imul | BinaryOp::Smulhi | BinaryOp::Umulhi, .. } => 3,
                InstData::Binary { op: BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem, .. } => 12,
                InstData::Call { .. } | InstData::CallIndirect { .. } => 12,
                ref d => latency(d),
            };
        }
        let mut asap = vec![0i64; n];
        let mut makespan = 0i64;
        for k in 0..n {
            let mut t = 0i64;
            for &p in &preds[k] {
                t = t.max(asap[p] + lat[p]);
            }
            asap[k] = t;
            makespan = makespan.max(t + lat[k]);
        }
        if makespan < SINK_SLACK_MIN_MAKESPAN {
            continue;
        }
        let mut height = vec![0i64; n];
        for k in (0..n).rev() {
            let mut h = 0i64;
            for &u in &users[k] {
                h = h.max(height[u]);
            }
            height[k] = lat[k] + h;
        }
        let mut is_slack = vec![false; n];
        let mut slack_of: FxHashMap<Inst, i64> = FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut any_cand = false;
        for (k, &i) in orig[..n].iter().enumerate() {
            let sl = makespan - (asap[k] + height[k]);
            slack_of.insert(i, sl);
            if sink_slack_candidate(f, i) {
                any_cand = true;
                if sl >= SINK_SLACK_MIN_SLACK {
                    is_slack[k] = true;
                }
            }
        }
        if !any_cand {
            continue;
        }

        // Maintain mutable ordering of `0..n`, plus per-Value use lists (insts using v in 0..n).
        let mut order: Vec<Inst> = orig[..n].to_vec();
        let mut cur_pos: FxHashMap<Inst, usize> = order.iter().enumerate().map(|(k, &i)| (i, k)).collect();
        let mut val_users: FxHashMap<Value, SmallVec<[Inst; 4]>> = FxHashMap::with_capacity_and_hasher(n, Default::default());
        for &i in &order {
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                let list = val_users.entry(v).or_default();
                if !list.contains(&i) {
                    list.push(i);
                }
            });
        }

        // Start of contiguous low-slack chain ending at `end_idx` feeding `consumer`.
        let low_slack_chain_start = |f: &Function,
                                     order: &[Inst],
                                     cur_pos: &FxHashMap<Inst, usize>,
                                     slack_of: &FxHashMap<Inst, i64>,
                                     consumer: Inst,
                                     end_idx: usize,
                                     exclude: Inst|
         -> usize {
            let mut need: SmallVec<[Inst; 8]> = SmallVec::new();
            f.for_each_arg(consumer, |v| {
                let v = f.resolve(v);
                if let Some(d) = f.value_inst(v)
                    && d != exclude
                    && let Some(&p) = cur_pos.get(&d)
                    && p <= end_idx
                    && slack_of.get(&d).copied().unwrap_or(0) < SINK_SLACK_MIN_SLACK
                    && !need.contains(&d)
                {
                    need.push(d);
                }
            });
            if need.is_empty() {
                return end_idx + 1;
            }
            let mut start = end_idx + 1;
            let min_scan = end_idx.saturating_sub(7);
            for p in (min_scan..=end_idx).rev() {
                let it = order[p];
                if it == exclude
                    || !need.contains(&it)
                    || slack_of.get(&it).copied().unwrap_or(0) >= SINK_SLACK_MIN_SLACK
                {
                    break;
                }
                start = p;
                f.for_each_arg(it, |v| {
                    let v = f.resolve(v);
                    if let Some(d) = f.value_inst(v)
                        && d != exclude
                        && let Some(&dp) = cur_pos.get(&d)
                        && dp < p
                        && slack_of.get(&d).copied().unwrap_or(0) < SINK_SLACK_MIN_SLACK
                        && !need.contains(&d)
                    {
                        need.push(d);
                    }
                });
            }
            start
        };

        let mut block_changed = false;

        // Phase 1: lift a high-slack pure op sitting between a low-slack operand
        // chain and their shared consumer above that chain when operands are ready.
        let orig_copy: Vec<Inst> = orig[..n].to_vec();
        for (orig_k, &inst) in orig_copy.iter().enumerate() {
            if !is_slack[orig_k] {
                continue;
            }
            let r = f.first_result(inst);
            let k = cur_pos[&inst];
            if k == 0 || k + 1 >= order.len() {
                continue;
            }
            let Some(r_users) = val_users.get(&r) else { continue };
            if r_users.len() != 1 || total_uses[r.index()] != 1 {
                continue;
            }
            let u = r_users[0];
            let pos_u = cur_pos[&u];
            if pos_u != k + 1 || slack_of.get(&u).copied().unwrap_or(0) >= SINK_SLACK_MIN_SLACK {
                continue;
            }
            let chain_start = low_slack_chain_start(f, &order, &cur_pos, &slack_of, u, k - 1, inst);
            if chain_start >= k {
                continue;
            }
            // Verify all in-block operands of `inst` are defined strictly before `chain_start`.
            let mut max_pred = None;
            f.for_each_arg(inst, |v| {
                let v = f.resolve(v);
                if let Some(d) = f.value_inst(v)
                    && let Some(&dp) = cur_pos.get(&d)
                {
                    max_pred = Some(max_pred.map_or(dp, |m: usize| m.max(dp)));
                }
            });
            if max_pred.is_some_and(|mp| mp >= chain_start) {
                continue;
            }
            let moved = order.remove(k);
            debug_assert_eq!(moved, inst);
            order.insert(chain_start, inst);
            for (idx, &it) in order.iter().enumerate().take(k + 1).skip(chain_start) {
                cur_pos.insert(it, idx);
            }
            block_changed = true;
        }

        // Phase 2: walk backwards to sink high-slack feeders (`dies_at_k <= 1`)
        // and single-use zero-die integer ops (`dies_at_k == 0`) toward first use.
        for (orig_k, &inst) in orig_copy.iter().enumerate().rev() {
            let high_slack = is_slack[orig_k];
            if !high_slack && !sink_slack_candidate(f, inst) {
                continue;
            }
            let r = f.first_result(inst);
            if !high_slack && total_uses[r.index()] != 1 {
                continue;
            }
            let k = cur_pos[&inst];
            let Some(r_users) = val_users.get(&r) else { continue };
            let Some((first_u_inst, first_u)) = r_users.iter().map(|&u| (u, cur_pos[&u])).min_by_key(|&(_, p)| p) else {
                continue;
            };
            // Do not sink a loop counter / induction step straight into a branch comparison.
            if matches!(f.inst(first_u_inst), InstData::Icmp { .. }) {
                continue;
            }
            if first_u <= k + 2 {
                continue;
            }
            // Count distinct non-constant operands whose last use is `inst`.
            let mut ops: SmallVec<[Value; 4]> = SmallVec::new();
            f.for_each_arg(inst, |v| {
                let v = f.resolve(v);
                if !is_remat_const(f, v) && !ops.contains(&v) {
                    ops.push(v);
                }
            });
            let mut dies_at_k = 0usize;
            for &op in &ops {
                let ext = total_uses[op.index()] > local_uses.get(&op).copied().unwrap_or(0);
                if ext {
                    continue;
                }
                let has_later = val_users
                    .get(&op)
                    .is_some_and(|us| us.iter().any(|&u| cur_pos[&u] > k));
                if !has_later {
                    dies_at_k += 1;
                }
            }
            let max_dies = if high_slack { 1 } else { 0 };
            if dies_at_k > max_dies {
                continue;
            }
            // Sink before `first_u` (or before its low-slack chain for high-slack feeders).
            let mut target = first_u - 1;
            if high_slack && first_u > 0 && slack_of.get(&first_u_inst).copied().unwrap_or(0) < SINK_SLACK_MIN_SLACK {
                let chain_start = low_slack_chain_start(f, &order, &cur_pos, &slack_of, first_u_inst, first_u - 1, inst);
                if chain_start < first_u {
                    if chain_start <= k + 1 {
                        continue;
                    }
                    target = chain_start - 1;
                }
            }
            if target <= k {
                continue;
            }
            let moved = order.remove(k);
            debug_assert_eq!(moved, inst);
            order.insert(target, inst);
            for (idx, &it) in order.iter().enumerate().take(target + 1).skip(k) {
                cur_pos.insert(it, idx);
            }
            block_changed = true;
        }

        if block_changed {
            order.extend_from_slice(&f.blocks[b.index()].insts[n..]);
            f.blocks[b.index()].insts = order;
            changed = true;
        }
    }
    changed
}

/// Runs [`schedule`] on div/sqrt-heavy blocks and [`schedule_recurrence`] on FP loops.
fn schedule_blocks(f: &mut Function) -> bool {
    let mut changed = false;
    let mut incoming: Option<(crate::util::IncomingEdges, FxHashMap<Inst, Block>)> = None;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let insts = f.block_insts(b);
        if insts.len() > MAX_INSTS {
            continue;
        }
        if insts.len() >= 8 && insts.iter().filter(|&&i| expensive(f.inst(i))).count() >= 2 {
            changed |= schedule(f, b);
        } else if insts.len() <= MAX_LOOP_INSTS
            && !f.block_params(b).is_empty()
            && insts.iter().filter(|&&i| fp_arith(f.inst(i))).count() >= 3
        {
            let (inc, tb) = incoming.get_or_insert_with(|| {
                let tb: FxHashMap<Inst, Block> = f.layout.iter().filter_map(|&x| Some((f.terminator(x)?, x))).collect();
                (crate::util::incoming_edges(f), tb)
            });
            changed |= schedule_recurrence(f, b, inc, tb);
        }
    }
    changed
}

/// Reorders contiguous FP arithmetic runs in a recurrence-bound loop header by
/// steady-state start time at minimum initiation interval `II` (found by
/// binary search over Bellman-Ford relaxation where back-edge dependences
/// subtract `II`). Ties prefer an op consuming the one just placed to keep
/// chains contiguous, then original order; non-FP instructions stay fixed.
fn schedule_recurrence(f: &mut Function, b: Block, inc: &crate::util::IncomingEdges, tb: &FxHashMap<Inst, Block>) -> bool {
    let Some(term) = f.terminator(b) else { return false };
    // Unique back edge (self or single-predecessor latch).
    let mut back: Option<ValueList> = None;
    for &(t, k) in &inc[b.index()] {
        let is_back = t == term
            || tb.get(&t).is_some_and(|&l| {
                let into = &inc[l.index()];
                !into.is_empty() && into.iter().all(|&(u, _)| u == term)
            });
        if is_back {
            if back.is_some() {
                return false;
            }
            back = Some(crate::util::edge(f, t, k as usize).args);
        }
    }
    let Some(args) = back else { return false };
    let insts: Vec<Inst> = f.block_insts(b).to_vec();
    let n = f.end_insert_pos(b);
    if n == 0 || insts[..n].iter().any(|&i| matches!(f.inst(i), InstData::LandingPad)) {
        return false;
    }
    let pos: FxHashMap<Inst, usize> = insts[..n].iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let params: SmallVec<[Value; 8]> = f.block_params(b).iter().copied().collect();
    let next: SmallVec<[Value; 8]> = f.list(args).iter().map(|&v| f.resolve(v)).collect();
    if next.len() != params.len() {
        return false;
    }
    let lat: Vec<i64> = insts[..n].iter().map(|&i| latency(f.inst(i))).collect();
    let in_block = |v: Value| f.value_inst(v).and_then(|d| pos.get(&d).copied());
    // (from, to, iterations crossed)
    let mut deps: Vec<(usize, usize, i64)> = Vec::new();
    let mut last_effect: Option<usize> = None;
    for (k, &i) in insts[..n].iter().enumerate() {
        f.for_each_arg(i, |v| {
            let v = f.resolve(v);
            if let Some(p) = in_block(v) {
                deps.push((p, k, 0));
            } else if let Some(q) = params.iter().position(|&p| p == v)
                && let Some(p) = in_block(next[q])
            {
                deps.push((p, k, 1));
            }
        });
        if !f.inst(i).is_pure() {
            if let Some(e) = last_effect {
                deps.push((e, k, 0));
            }
            last_effect = Some(k);
        }
    }
    // Earliest start times at initiation interval `ii`, or `None` if infeasible.
    let starts = |ii: i64| -> Option<Vec<i64>> {
        let mut t = vec![0i64; n];
        for _ in 0..=n {
            let mut moved = false;
            for &(p, k, d) in &deps {
                let at = t[p] + lat[p] - ii * d;
                if at > t[k] {
                    t[k] = at;
                    moved = true;
                }
            }
            if !moved {
                return Some(t);
            }
        }
        None
    };
    // The longest recurrence: the fewest cycles per iteration that fit.
    let (mut lo, mut hi) = (0i64, lat.iter().sum::<i64>());
    if starts(lo).is_some() {
        return false;
    }
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if starts(mid).is_some() {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    if hi < MIN_RECURRENCE {
        return false;
    }
    let Some(t) = starts(hi) else { return false };
    let mut order: Vec<usize> = (0..n).collect();
    let mut k = 0;
    while k < n {
        if !fp_arith(f.inst(insts[k])) {
            k += 1;
            continue;
        }
        let s = k;
        while k < n && fp_arith(f.inst(insts[k])) {
            k += 1;
        }
        if k - s < 3 {
            continue;
        }
        let run = s..k;
        let mut placed = vec![false; k - s];
        let mut last: Option<usize> = None;
        for slot in run.clone() {
            let ready = |r: usize| deps.iter().all(|&(p, u, d)| u != r || d != 0 || !run.contains(&p) || placed[p - s]);
            let uses_last = |r: usize| last.is_some_and(|l| deps.iter().any(|&(p, u, d)| p == l && u == r && d == 0));
            let Some(pick) = run.clone().filter(|&r| !placed[r - s] && ready(r)).min_by_key(|&r| (t[r], !uses_last(r), r)) else {
                return false;
            };
            placed[pick - s] = true;
            order[slot] = pick;
            last = Some(pick);
        }
    }
    if order.iter().enumerate().all(|(a, &k)| a == k) {
        return false;
    }
    let mut out: Vec<Inst> = order.iter().map(|&k| insts[k]).collect();
    out.extend_from_slice(&insts[n..]);
    f.blocks[b.index()].insts = out;
    true
}

fn schedule(f: &mut Function, b: Block) -> bool {
    let insts: Vec<Inst> = f.block_insts(b).to_vec();
    // Keep invoking calls last (cleanup paths may use prior defs).
    let n = f.end_insert_pos(b);
    // Landingpad must stay first to read the unwinder's exception register.
    if insts[..n].iter().any(|&i| matches!(f.inst(i), InstData::LandingPad)) {
        return false;
    }
    let pos: FxHashMap<Inst, usize> = insts.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    // preds / users within the block.
    let mut preds: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); n];
    let mut users: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); n];
    // Values used by the terminator only do not count as pressure.
    let mut used_in_block = vec![0u32; n];
    let mut last_effect: Option<usize> = None;
    for k in 0..n {
        let i = insts[k];
        let mut ops: SmallVec<[Value; 4]> = SmallVec::new();
        f.for_each_arg(i, |v| ops.push(f.resolve(v)));
        for v in ops {
            if let Some(d) = f.value_inst(v)
                && let Some(&p) = pos.get(&d)
                && p < n
                && !preds[k].contains(&p)
            {
                preds[k].push(p);
                users[p].push(k);
                used_in_block[p] += 1;
            }
        }
        if !f.inst(i).is_pure() {
            if let Some(e) = last_effect
                && !preds[k].contains(&e)
            {
                preds[k].push(e);
            }
            last_effect = Some(k);
        }
    }
    // Effects chain: successors of each effect for readiness counting.
    let mut succs: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); n];
    for (k, predecessors) in preds.iter().enumerate() {
        for &p in predecessors {
            succs[p].push(k);
        }
    }
    let mut head = vec![false; n];
    for k in (0..n).rev() {
        head[k] = expensive(f.inst(insts[k])) || users[k].iter().any(|&u| head[u]);
    }
    let mut npred: Vec<usize> = preds.iter().map(|p| p.len()).collect();
    let mut remaining_users: Vec<u32> = used_in_block.clone();
    let mut ready: Vec<usize> = (0..n).filter(|&k| npred[k] == 0).collect();
    let mut live: usize = 0;
    let mut order: Vec<usize> = Vec::with_capacity(n);
    while !ready.is_empty() {
        let consumes = |k: usize| preds[k].iter().any(|&p| users[p].contains(&k) && remaining_users[p] > 0);
        let restrict = live >= CAP && !ready.iter().any(|&k| head[k]) && ready.iter().any(|&k| consumes(k));
        let mut best: Option<usize> = None;
        for (ri, &k) in ready.iter().enumerate() {
            if restrict && !consumes(k) {
                continue;
            }
            let better = match best {
                None => true,
                Some(bi) => {
                    let j = ready[bi];
                    (head[k], std::cmp::Reverse(k)) > (head[j], std::cmp::Reverse(j))
                }
            };
            if better {
                best = Some(ri);
            }
        }
        let k = ready.swap_remove(best.unwrap());
        order.push(k);
        // Pressure bookkeeping.
        let mut seen: SmallVec<[usize; 4]> = SmallVec::new();
        for &p in &preds[k] {
            if users[p].contains(&k) && !seen.contains(&p) {
                seen.push(p);
                let c = users[p].iter().filter(|&&u| u == k).count() as u32;
                remaining_users[p] -= c.min(remaining_users[p]);
                if remaining_users[p] == 0 {
                    live -= 1;
                }
            }
        }
        if used_in_block[k] > 0 {
            live += 1;
        }
        for &s in &succs[k] {
            npred[s] -= 1;
            if npred[s] == 0 {
                ready.push(s);
            }
        }
    }
    debug_assert_eq!(order.len(), n);
    if order.len() != n || order.iter().enumerate().all(|(a, &k)| a == k) {
        return false;
    }
    let mut out: Vec<Inst> = order.iter().map(|&k| insts[k]).collect();
    out.extend_from_slice(&insts[n..]);
    f.blocks[b.index()].insts = out;
    true
}

/// Sinks `q = p + k` right after `p`'s last non-terminator in-block use so `p`
/// and `q` can share a register and fold into post-indexed addressing.
fn sink_increments(f: &mut Function, sc: &mut FschedScratch) -> bool {
    let nv = f.values.len();
    if nv == 0 {
        return false;
    }
    let resolved = crate::util::pipe_operands_resolved(f);
    // Flat value-indexed tables instead of two FxHashMaps.
    sc.home_block.clear();
    sc.home_block.resize(nv, Block::INVALID);
    sc.home_count.clear();
    sc.home_count.resize(nv, 0);
    sc.nuses.clear();
    sc.nuses.resize(nv, 0);
    let mut has_inc_cand = false;
    {
        let home_block = &mut sc.home_block;
        let home_count = &mut sc.home_count;
        let nuses = &mut sc.nuses;
        for &b in &f.layout {
            macro_rules! rec {
                ($v:expr) => {{
                    let idx = if resolved { $v.index() } else { f.resolve($v).index() };
                    nuses[idx] += 1;
                    if home_block[idx] == Block::INVALID {
                        home_block[idx] = b;
                        home_count[idx] = 1;
                    } else if home_block[idx] != b {
                        home_count[idx] = u32::MAX;
                    } else {
                        home_count[idx] = home_count[idx].saturating_add(1);
                    }
                }};
            }
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Iconst { .. }
                    | InstData::Fconst { .. }
                    | InstData::Vconst { .. }
                    | InstData::StackAddr { .. }
                    | InstData::SymbolAddr { .. }
                    | InstData::TlsAddr { .. }
                    | InstData::Trap { .. }
                    | InstData::LandingPad
                    | InstData::Fence { .. }
                    | InstData::VariadicStart => {}
                    InstData::Unary { arg, .. }
                    | InstData::Load { addr: arg, .. }
                    | InstData::AtomicLoad { addr: arg, .. }
                    | InstData::Splat { arg, .. } => rec!(arg),
                    InstData::Binary { op, args: [x, y] } => {
                        if !has_inc_cand && matches!(op, BinaryOp::Iadd | BinaryOp::Isub) && f.value_type(x) == f.ptr_ty() {
                            has_inc_cand = true;
                        }
                        rec!(x);
                        rec!(y);
                    }
                    InstData::Icmp { args: [a, b2], .. }
                    | InstData::Fcmp { args: [a, b2], .. }
                    | InstData::Overflow { args: [a, b2], .. }
                    | InstData::Store { value: a, addr: b2, .. }
                    | InstData::AtomicStore { value: a, addr: b2, .. } => {
                        rec!(a);
                        rec!(b2);
                    }
                    InstData::Select { cond, args: [a, b2] } => {
                        rec!(cond);
                        rec!(a);
                        rec!(b2);
                    }
                    InstData::Jump { dest } => {
                        for &v in f.list(dest.args) {
                            rec!(v);
                        }
                    }
                    InstData::Brif { cond, then_dest, else_dest } => {
                        rec!(cond);
                        for &v in f.list(then_dest.args) {
                            rec!(v);
                        }
                        for &v in f.list(else_dest.args) {
                            rec!(v);
                        }
                    }
                    InstData::Call { args, .. } | InstData::Return { args } => {
                        for &v in f.list(args) {
                            rec!(v);
                        }
                    }
                    _ => f.for_each_arg(i, |v| rec!(v)),
                }
            }
        }
    }
    if !has_inc_cand {
        return false;
    }
    let home_block = &sc.home_block;
    let home_count = &sc.home_count;
    let nuses = &sc.nuses;
    let insts_buf = &mut sc.insts_buf;
    let mut changed = false;
    let mut moved: rustc_hash::FxHashSet<Inst> = rustc_hash::FxHashSet::default();
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let mut k = 0;
        while k < f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            k += 1;
            if !moved.is_empty() && moved.contains(&i) {
                continue;
            }
            let InstData::Binary { op, args: [x, y] } = *f.inst(i) else { continue };
            let (x, y) = (f.resolve(x), f.resolve(y));
            let p = match op {
                BinaryOp::Iadd if crate::util::iconst_of(f, y).is_some() => x,
                BinaryOp::Iadd if crate::util::iconst_of(f, x).is_some() => y,
                BinaryOp::Isub if crate::util::iconst_of(f, y).is_some() => x,
                _ => continue,
            };
            if f.value_type(p) != f.ptr_ty() {
                continue;
            }
            // The pointer and its `nonnull` view.
            let root = match f.value_inst_data(p) {
                Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => f.resolve(arg),
                _ => p,
            };
            let local = |v: Value| {
                let idx = v.index();
                home_block[idx] == b && home_count[idx] != u32::MAX
            };
            if !local(p) || !local(root) {
                continue;
            }
            let insts = f.block_insts(b);
            let n = insts.len();
            let uses_p = |j: usize| {
                let mut u = false;
                f.for_each_arg(insts[j], |v| {
                    let v = f.resolve(v);
                    u |= v == p || v == root;
                });
                u
            };
            if uses_p(n - 1) {
                continue;
            }
            let pos = k - 1;
            let Some(mut last) = (pos + 1..n - 1).rev().find(|&j| uses_p(j) && !(f.num_results(insts[j]) == 1 && f.first_result(insts[j]) == p)) else { continue };
            // A load whose only use is an extension is emitted there (fused).
            if matches!(f.inst(insts[last]), InstData::Load { .. }) && f.num_results(insts[last]) == 1 {
                let r = f.first_result(insts[last]);
                if nuses[r.index()] == 1
                    && let Some(j) = (last + 1..n - 1).find(|&j| {
                        let mut u = false;
                        f.for_each_arg(insts[j], |v| u |= f.resolve(v) == r);
                        u
                    })
                    && matches!(f.inst(insts[j]), InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, .. })
                {
                    last = j;
                }
            }
            // Do not move past an invoking call (unwind edge may need prior defs).
            if last >= f.end_insert_pos(b) {
                continue;
            }
            let q = f.first_result(i);
            // Move `nonnull(q)` views along; any other intervening use blocks the move.
            let mut group: SmallVec<[usize; 4]> = SmallVec::from_elem(pos, 1);
            let mut vals: SmallVec<[Value; 4]> = SmallVec::from_elem(q, 1);
            let mut blocked = false;
            for (j, &inst) in insts.iter().enumerate().take(last + 1).skip(pos + 1) {
                let mut u = false;
                f.for_each_arg(inst, |v| u |= vals.contains(&f.resolve(v)));
                if !u {
                    continue;
                }
                match *f.inst(inst) {
                    InstData::Unary { op: UnaryOp::NonNull, .. } if j != last => {
                        group.push(j);
                        vals.push(f.first_result(inst));
                    }
                    _ => {
                        blocked = true;
                        break;
                    }
                }
            }
            if blocked {
                continue;
            }
            let target_inst = insts[last];
            insts_buf.clear();
            insts_buf.extend(group.iter().map(|&j| insts[j]));
            let v = &mut f.blocks[b.index()].insts;
            v.retain(|x| !insts_buf.contains(x));
            let at = v.iter().position(|&x| x == target_inst).unwrap() + 1;
            for (o, &m) in insts_buf.iter().enumerate() {
                v.insert(at + o, m);
                moved.insert(m);
            }
            moved.insert(i);
            changed = true;
            k -= 1;
        }
    }
    changed
}

/// Sinks constants to the nearest common dominator of their uses when not
/// entering a deeper loop, avoiding holding registers across cold paths.
fn sink_constants(f: &mut Function, sc: &mut FschedScratch) -> bool {
    if f.layout.len() <= 1 || f.values.is_empty() {
        return false;
    }
    let resolved = crate::util::pipe_operands_resolved(f);
    let nv = f.values.len();
    let nb = f.blocks.len();
    sc.const_def.clear();
    sc.const_def.resize(nv, Block::INVALID);
    sc.const_ncd.clear();
    sc.const_ncd.resize(nv, Block::INVALID);
    sc.const_list.clear();
    sc.fp_heavy.clear();
    sc.fp_heavy.resize(nb, false);
    for &b in &f.layout {
        let mut exp_count = 0u32;
        for &i in f.block_insts(b) {
            let d = f.inst(i);
            if matches!(d, InstData::Iconst { .. } | InstData::Fconst { .. }) {
                let r = f.first_result(i);
                sc.const_def[r.index()] = b;
                sc.const_list.push((i, b));
            } else if exp_count < 2 && expensive(d) {
                exp_count += 1;
            }
        }
        if exp_count >= 2 {
            sc.fp_heavy[b.index()] = true;
        }
    }
    if sc.const_list.is_empty() {
        return false;
    }
    let mut dom: Option<std::rc::Rc<crate::util::Analyses>> = None;
    let mut any_candidate = false;
    {
        let const_def = &sc.const_def;
        let const_ncd = &mut sc.const_ncd;
        for &b in &f.layout {
            macro_rules! visit_use {
                ($v:expr) => {{
                    let idx = if resolved { $v.index() } else { f.resolve($v).index() };
                    let def_b = const_def[idx];
                    if def_b.is_valid() {
                        let cur = const_ncd[idx];
                        if cur != def_b {
                            if b == def_b {
                                const_ncd[idx] = def_b;
                            } else if !cur.is_valid() {
                                const_ncd[idx] = b;
                                any_candidate = true;
                            } else if cur != b {
                                let dt = dom.get_or_insert_with(|| crate::util::analyses_dom(f)).dt();
                                if !dt.is_reachable(b) || !dt.is_reachable(cur) {
                                    const_ncd[idx] = def_b;
                                } else {
                                    let mut ncd = cur;
                                    while !dt.dominates(ncd, b) {
                                        match dt.idom(ncd) {
                                            Some(p) => ncd = p,
                                            None => break,
                                        }
                                    }
                                    const_ncd[idx] = ncd;
                                }
                            }
                        }
                    }
                }};
            }
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Iconst { .. }
                    | InstData::Fconst { .. }
                    | InstData::Vconst { .. }
                    | InstData::StackAddr { .. }
                    | InstData::SymbolAddr { .. }
                    | InstData::TlsAddr { .. }
                    | InstData::Trap { .. }
                    | InstData::LandingPad
                    | InstData::Fence { .. }
                    | InstData::VariadicStart => {}
                    InstData::Unary { arg, .. }
                    | InstData::Load { addr: arg, .. }
                    | InstData::AtomicLoad { addr: arg, .. }
                    | InstData::Splat { arg, .. } => visit_use!(arg),
                    InstData::Binary { args: [a, b2], .. }
                    | InstData::Icmp { args: [a, b2], .. }
                    | InstData::Fcmp { args: [a, b2], .. }
                    | InstData::Overflow { args: [a, b2], .. }
                    | InstData::Store { value: a, addr: b2, .. }
                    | InstData::AtomicStore { value: a, addr: b2, .. } => {
                        visit_use!(a);
                        visit_use!(b2);
                    }
                    InstData::Select { cond, args: [a, b2] } => {
                        visit_use!(cond);
                        visit_use!(a);
                        visit_use!(b2);
                    }
                    InstData::Jump { dest } => {
                        for &v in f.list(dest.args) {
                            visit_use!(v);
                        }
                    }
                    InstData::Brif { cond, then_dest, else_dest } => {
                        visit_use!(cond);
                        for &v in f.list(then_dest.args) {
                            visit_use!(v);
                        }
                        for &v in f.list(else_dest.args) {
                            visit_use!(v);
                        }
                    }
                    InstData::Call { args, .. } | InstData::Return { args } => {
                        for &v in f.list(args) {
                            visit_use!(v);
                        }
                    }
                    _ => f.for_each_arg(i, |v| visit_use!(v)),
                }
            }
        }
    }
    if !any_candidate {
        return false;
    }
    let mut moves: Vec<(Inst, Block, Block)> = Vec::new();
    let mut loops_ana: Option<std::rc::Rc<crate::util::Analyses>> = None;
    let may_loop = crate::util::may_have_loops(f);
    for &(i, b) in &sc.const_list {
        let r = f.first_result(i);
        let ncd = sc.const_ncd[r.index()];
        if !ncd.is_valid() || ncd == b || sc.fp_heavy[b.index()] || sc.fp_heavy[ncd.index()] {
            continue;
        }
        let dt = dom.get_or_insert_with(|| crate::util::analyses_dom(f)).dt();
        if !dt.is_reachable(b) || !dt.is_reachable(ncd) || !dt.dominates(b, ncd) {
            continue;
        }
        if may_loop {
            let li = loops_ana.get_or_insert_with(|| crate::util::analyses_loops(f)).li();
            let inner_ok = match li.block_loop[ncd.index()] {
                None => true,
                Some(l) => {
                    let mut x = Some(l);
                    let mut ok = true;
                    while let Some(y) = x {
                        if !li.loops[y as usize].blocks.contains(&b) {
                            ok = false;
                            break;
                        }
                        x = li.loops[y as usize].parent;
                    }
                    ok
                }
            };
            if !inner_ok {
                continue;
            }
        }
        moves.push((i, b, ncd));
    }
    if moves.is_empty() {
        return false;
    }
    let mut removed = BitSet::new(f.insts.len());
    let mut touched_from = BitSet::new(nb);
    for &(i, from, _) in &moves {
        removed.insert(i.index());
        touched_from.insert(from.index());
    }
    for from_idx in touched_from.iter() {
        f.blocks[from_idx].insts.retain(|x| !removed.contains(x.index()));
    }
    for (i, _, to) in moves {
        // Insert before first use in `to` (or before terminator / invoking call).
        let r = f.first_result(i);
        let insts = f.block_insts(to);
        let at = insts
            .iter()
            .position(|&j| {
                let mut u = false;
                f.for_each_arg(j, |v| u |= (if resolved { v } else { f.resolve(v) }) == r);
                u
            })
            .unwrap_or(insts.len() - 1)
            .min(f.end_insert_pos(to));
        f.blocks[to.index()].insts.insert(at, i);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{body, interp_check, run_pass_fn, text};
    use forge_interp::Val;

    #[test]
    fn o1_orders_a_recurrence_and_sinks_nothing() {
        let src = r#"func @f(f64, f64, i64) -> f64 export {
block0(cr: f64, ci: f64, k: i64):
  z = fconst.f64 0x0
  n0 = iconst.i32 0
  big = iconst.i64 99
  jump block1(n0, z, z, z, z)
block1(i: i32, tr: f64, ti: f64, zr: f64, zi: f64):
  a = fadd zr, zr
  b = fmul a, zi
  zi2 = fadd b, ci
  c = fsub tr, ti
  zr2 = fadd c, cr
  tr2 = fmul zr2, zr2
  ti2 = fmul zi2, zi2
  one = iconst.i32 1
  i2 = iadd i, one
  lim = iconst.i32 50
  more = icmp slt i2, lim
  brif more, block2, block3
block2:
  s = fadd tr2, ti2
  four = fconst.f64 0x4010000000000000
  inside = fcmp le s, four
  brif inside, block1(i2, tr2, ti2, zr2, zi2), block3
block3:
  r = fadd tr2, ti2
  wide = icmp ugt k, big
  out = select wide, r, cr
  return out
}"#;
        let (orig, o1, _) = run_pass_fn(src, "f", "fsched", OptLevel::O1);
        let (_, o2, _) = run_pass_fn(src, "f", "fsched", OptLevel::O2);
        let fp_order = |m: &Module| -> Vec<Inst> {
            let f = body(m, "f");
            f.block_insts(f.layout[1]).iter().copied().filter(|&i| fp_arith(f.inst(i))).collect()
        };
        let entry = |m: &Module| {
            let f = body(m, "f");
            f.block_insts(f.layout[0]).to_vec()
        };
        let o1_ir = text(&o1, "f");
        assert_ne!(fp_order(&o1), fp_order(&orig), "O1 should order recurrence:\n{o1_ir}");
        assert_eq!(fp_order(&o1), fp_order(&o2), "O1 should match O2 recurrence order:\n{o1_ir}");
        assert_eq!(entry(&o1), entry(&orig), "O1 should sink no constant:\n{o1_ir}");
        assert_ne!(entry(&o2), entry(&orig), "O2 should sink exit-only constant");
        interp_check(&orig, &o1, "f", &[
            vec![Val::f64(-0.5), Val::f64(0.25), Val::u64(7)],
            vec![Val::f64(0.3), Val::f64(0.6), Val::u64(100)],
            vec![Val::f64(-2.0), Val::f64(1.0), Val::u64(0)],
        ]);
    }

    #[test]
    fn keeps_the_landingpad_first_in_a_cleanup_block() {
        let src = "\
unwind\nfunc @f(f64, f64) -> f64 export {\n\
block0(a: f64, b: f64):\n  invoke block1, catch block2\n\
block1:\n  return a\n\
block2: cold\n  v0 = landingpad\n  k = fconst.f64 0x3ff8000000000000\n  d1 = fdiv a, b\n  d2 = fdiv d1, k\n  x = fadd d1, d2\n  y = fsub x, k\n  z = fadd y, d2\n  return z\n}";
        let (_, m, _) = run_pass_fn(src, "f", "fsched", OptLevel::O3);
        let f = body(&m, "f");
        let pad = f.layout.iter().copied().find(|&b| f.block_insts(b).iter().any(|&i| matches!(f.inst(i), InstData::LandingPad))).unwrap();
        assert!(matches!(f.inst(f.block_insts(pad)[0]), InstData::LandingPad), "moved code before landingpad:\n{}", text(&m, "f"));
    }

    #[test]
    fn sink_slack_interleaves_feeders_and_sinks_zero_die_single_use() {
        let mut src = String::from(
            "func @f(i32, i32, i32, i32) -> i32 export {\n\
             block0(a: i32, b: i32, c: i32, d: i32):\n\
               k1 = iconst.i32 5\n  k2 = iconst.i32 7\n  m = imul c, d\n  ctr = iadd a, k1\n\
               f0 = bxor c, d\n  f1 = iadd f0, k1\n  f2 = bxor f1, k2\n",
        );
        let mut prev = String::from("a");
        for step in 0..36 {
            let next = format!("s{step}");
            src.push_str(&if step % 2 == 0 { format!("  {next} = iadd {prev}, b\n") } else { format!("  {next} = bxor {prev}, k1\n") });
            prev = next;
        }
        src.push_str(&format!(
            "  late_sh = ishl {prev}, k1\n  lo0 = bxor {prev}, b\n  lo1 = band lo0, c\n  lo2 = bxor lo1, d\n\
               part = iadd f2, k2\n  u1 = iadd part, lo2\n  u2 = iadd u1, late_sh\n  u3 = iadd u2, m\n  u4 = iadd u3, {prev}\n\
               cmp_done = icmp ult ctr, k2\n  out = select cmp_done, u4, a\n  return out\n}}\n"
        ));
        let (orig, after, _) = run_pass_fn(&src, "f", "fsched", OptLevel::O2);
        let f = body(&after, "f");
        let b0 = f.layout[0];
        let insts = f.block_insts(b0);
        fn pos(f: &Function, insts: &[Inst], p: impl Fn(&InstData) -> bool) -> usize {
            insts.iter().position(|&i| p(f.inst(i))).unwrap()
        }
        let pos_imul = pos(f, insts, |d| matches!(d, InstData::Binary { op: BinaryOp::Imul, .. }));
        let pos_ishl = pos(f, insts, |d| matches!(d, InstData::Binary { op: BinaryOp::Ishl, .. }));
        let pos_band = pos(f, insts, |d| matches!(d, InstData::Binary { op: BinaryOp::Band, .. }));
        let pos_ctr = pos(f, insts, |d| matches!(d, InstData::Binary { op: BinaryOp::Iadd, args } if args[0] == f.block_params(b0)[0] && matches!(crate::util::iconst_of(f, args[1]), Some((_, 5)))));
        let pos_f0 = pos(f, insts, |d| matches!(d, InstData::Binary { op: BinaryOp::Bxor, args } if *args == [f.block_params(b0)[2], f.block_params(b0)[3]]));
        assert!(pos_imul < 10 && pos_ctr < 10, "imul ({pos_imul}) and cmp counter ({pos_ctr}) stay near top:\n{f}");
        assert!(pos_ishl > pos_band, "zero-die single-use ishl should sink past band:\n{f}");
        assert!(pos_f0 > 20 && pos_f0 < pos_band, "high-slack f0 ({pos_f0}) should sink near lo0..lo2 (band={pos_band}):\n{f}");
        let cases: Vec<Vec<Val>> = [[1, 2, 3, 4], [0x1234_5678, 0x9abc_def0u32 as i32, 0xdead_beefu32 as i32, 42]]
            .into_iter()
            .map(|r| r.into_iter().map(Val::i32).collect())
            .collect();
        interp_check(&orig, &after, "f", &cases);
    }
}
