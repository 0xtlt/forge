//! Block scheduling for floating-point division/square-root chains
//! (`fsched`).
//!
//! On Apple cores a ready floating-point operation that is not on the
//! critical path can delay one that is, even with ports idle (uops bind to
//! a port when dispatched). In a block with several divisions or square
//! roots (an unrolled n-body step), the code leading to them is the
//! critical path, and the IR order (one body pair after another) leaves
//! each chain waiting behind the previous pair's updates.
//!
//! Greedy list scheduling of such blocks:
//! * dependences: operands defined in the block, plus the original order
//!   among instructions with side effects or memory accesses; the
//!   terminator stays last;
//! * an instruction is a *head* if it is a division / square root or one
//!   of them uses it (transitively, in the block); ready heads go first,
//!   ties keep the original order;
//! * register pressure: while `CAP` or more values defined in the block are
//!   still waiting for in-block users, only ready instructions using one of
//!   them are picked (when there is one).
//!
//! Lowering follows IR order, so this is the machine order. Measured on
//! nbody (M4): 514M -> ~450M cycles for the same instructions; a cap of
//! 5-6 is best (larger spills, smaller serializes the chains).

use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;

const CAP: usize = 6;
const MAX_INSTS: usize = 2000;

fn expensive(d: &InstData) -> bool {
    matches!(
        d,
        InstData::Binary { op: BinaryOp::Fdiv, .. }
            | InstData::Unary { op: UnaryOp::Sqrt, .. }
            | InstData::VBinary { op: BinaryOp::Fdiv, .. }
            | InstData::VUnary { op: UnaryOp::Sqrt, .. }
    )
}

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    let mut changed = sink_constants(f);
    changed |= sink_increments(f);
    for b in f.layout.clone() {
        let insts = f.block_insts(b);
        if insts.len() < 8 || insts.len() > MAX_INSTS || insts.iter().filter(|&&i| expensive(f.inst(i))).count() < 2 {
            continue;
        }
        changed |= schedule(f, b);
    }
    changed
}

/// Blocks `fsched` reorders (several divisions / square roots): their
/// measured instruction order is kept.
fn fp_heavy(f: &Function, b: Block) -> bool {
    f.block_insts(b).iter().filter(|&&i| expensive(f.inst(i))).count() >= 2
}

fn schedule(f: &mut Function, b: Block) -> bool {
    let insts: Vec<Inst> = f.block_insts(b).to_vec();
    // Keep the invoking call at the end: values defined before it can
    // be needed by cleanup code, even when the call does not use them.
    let n = f.end_insert_pos(b);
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
        let restrict = live >= CAP && ready.iter().any(|&k| consumes(k));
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

/// `q = p + k` moves right after the last use of `p` when every use of `p`
/// is in this block (not its terminator): `p` then dies where `q` is born,
/// so both can share a register (no copy on the back edge) and the backend
/// can fold the add into the access as a post-index (`ldrb w, [x], #1`).
fn sink_increments(f: &mut Function) -> bool {
    let nv = f.values.len();
    if nv == 0 {
        return false;
    }
    // Flat value-indexed tables instead of two FxHashMaps.
    let mut home_block = vec![Block::INVALID; nv];
    let mut home_count = vec![0u32; nv];
    let mut nuses = vec![0u32; nv];
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                let idx = f.resolve(v).index();
                nuses[idx] += 1;
                if home_block[idx] == Block::INVALID {
                    home_block[idx] = b;
                    home_count[idx] = 1;
                } else if home_block[idx] != b {
                    home_count[idx] = u32::MAX;
                } else {
                    home_count[idx] = home_count[idx].saturating_add(1);
                }
            });
        }
    }
    let mut changed = false;
    let mut moved: rustc_hash::FxHashSet<Inst> = rustc_hash::FxHashSet::default();
    let mut insts_buf: Vec<Inst> = Vec::new();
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
            if f.value_type(p) != Type::I64 {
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
            // Moving after an invoking call would make the result
            // unavailable on its unwind edge.
            if last >= f.end_insert_pos(b) {
                continue;
            }
            let q = f.first_result(i);
            // `nonnull(q)` views move along; any other use of q before the
            // new place forbids the move.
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

/// Constants move to the nearest common dominator of their uses when that
/// block is not inside a deeper loop: a constant deduplicated into a loop
/// header but used on a rare path (the lexer's `//` and `/*` tests) no
/// longer occupies a register through the loop or gets rematerialized at
/// the header on every iteration.
fn sink_constants(f: &mut Function) -> bool {
    if f.layout.len() <= 1 {
        return false;
    }
    let ana = crate::util::analyses_loops(f);
    let (_cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    let mut users: FxHashMap<Value, SmallVec<[Block; 4]>> = FxHashMap::default();
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                if matches!(f.value_inst_data(v), Some(InstData::Iconst { .. } | InstData::Fconst { .. })) {
                    let e = users.entry(v).or_default();
                    if e.last() != Some(&b) && !e.contains(&b) {
                        e.push(b);
                    }
                }
            });
        }
    }
    if users.is_empty() {
        return false;
    }
    let mut moves: Vec<(Inst, Block, Block)> = Vec::new();
    for &b in &f.layout {
        if !dt.is_reachable(b) {
            continue;
        }
        for &i in f.block_insts(b) {
            if !matches!(f.inst(i), InstData::Iconst { .. } | InstData::Fconst { .. }) {
                continue;
            }
            let Some(us) = users.get(&f.first_result(i)) else { continue };
            if us.iter().any(|&u| !dt.is_reachable(u)) {
                continue;
            }
            // Nearest common dominator.
            let mut ncd = us[0];
            for &u in &us[1..] {
                while !dt.dominates(ncd, u) {
                    match dt.idom(ncd) {
                        Some(p) => ncd = p,
                        None => break,
                    }
                }
            }
            if ncd == b || !dt.dominates(b, ncd) || fp_heavy(f, ncd) || fp_heavy(f, b) {
                continue;
            }
            // Never into a loop that does not contain `b`.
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
            moves.push((i, b, ncd));
        }
    }
    let changed = !moves.is_empty();
    for (i, from, to) in moves {
        f.blocks[from.index()].insts.retain(|&x| x != i);
        // Right before its first use in `to` (or at its end, before the
        // terminator, when only dominated blocks use it).
        let r = f.first_result(i);
        let insts = f.block_insts(to);
        let at = insts
            .iter()
            .position(|&j| {
                let mut u = false;
                f.for_each_arg(j, |v| u |= f.resolve(v) == r);
                u
            })
            .unwrap_or(insts.len() - 1)
            // (Not after an invoking call: the unwind path may use it.)
            .min(f.end_insert_pos(to));
        f.blocks[to.index()].insts.insert(at, i);
    }
    changed
}
