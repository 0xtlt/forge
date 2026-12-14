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
//! A loop that indexes slices with its induction variable, against lengths
//! its own test does not bound (`for (i, c) in s.iter().enumerate() {
//! row[i + 1] = .. row[i] .. }`: the test is on the iterator, the checks on
//! `row`), runs a compare and a branch per index every trip. Each such check is the
//! index `x0 + t` against a bound `len` fixed in the loop, where `t` counts
//! the trips: before the loop, `x0 <= len && n <= len - x0`, with `n` the
//! trips the loop's own test allows, says every check of every trip passes.
//! When it holds, a copy of the loop without the checks runs; otherwise
//! the loop as it was, which fails the same check at the same trip with the
//! same values. Every trip of either copy does what the loop did, so this
//! is the same program; only the branches the guard decided go.
//!
//! The loop qualifies when:
//! * it has one preheader, which only jumps to the header, and one latch;
//! * its header ends with its exit test, with one side out of the loop and
//!   the other in it: `q == e` (or `!=`) for a parameter `q` (or a sum of
//!   parameters and invariants) that moves by one each trip, so the body
//!   runs for trips `0 .. n` with `n = e - q0`; or `q < e` (unsigned), with
//!   `q0 <= e` added to the guard;
//! * each check is a `brif` of an unsigned `x < len` (any of its four
//!   spellings) in a block of the loop other than the header, whose failing
//!   side leaves the loop, with `len` defined before it and `x` a sum of the
//!   header's parameters and invariants that moves by one each trip, of the
//!   test's type;
//! * every value of the loop used after it is used only behind the failing
//!   side of one of those checks (the panic that reports the index): the
//!   copy never goes there.
//!
//! The sums are those of [`crate::carry`] (wrapping, at most 64 bits wide,
//! with the parameters' steps from what the latch passes them). Only at
//! `O3`, for loops of at most [`MAX_BODY`] instructions.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::carry::{Lin, MAX_WALK, lin};
use crate::util::*;

/// Largest loop (instructions of all its blocks) that is copied.
const MAX_BODY: usize = 96;
/// Loops versioned per function.
const MAX_LOOPS: usize = 4;
/// Blocks from a use after the loop up to the check that fails into it.
const MAX_CHAIN: usize = 8;
/// Checks versioned per loop.
const MAX_CHECKS: usize = 8;

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let mut done: SmallVec<[Block; 8]> = SmallVec::new();
    let mut changed = false;
    for _ in 0..MAX_LOOPS {
        let Some(c) = pick(f, &done) else { break };
        done.push(c.header);
        let copy = version(f, &c);
        done.push(copy);
        changed = true;
    }
    changed
}

struct Check {
    /// The block the check ends.
    block: Block,
    /// The edge taken when the index is in range.
    keep: usize,
    /// The index on the first trip.
    x0: Lin,
    len: Value,
}

struct Candidate {
    header: Block,
    blocks: Vec<Block>,
    /// The preheader's jump into the loop.
    entry: Inst,
    ty: Type,
    /// The trips the body runs.
    n: Lin,
    /// `q0 <= e`, for an unsigned `<` test.
    start: Option<(Lin, Value)>,
    checks: SmallVec<[Check; 4]>,
}

/// `x` on trip `t` of the loop with header `h`, as `x0 + t * dx`: the
/// header's parameters, by their values on the way in (`entry`) and their
/// steps; every other term must be defined before the loop.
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

fn pick(f: &Function, done: &[Block]) -> Option<Candidate> {
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    let mut iblock: Option<Vec<Block>> = None;
    let mut users: Option<Vec<SmallVec<[Block; 2]>>> = None;
    let mut in_loop = BitSet::new(f.blocks.len());
    'loops: for l in li.loops.iter().rev() {
        let h = l.header;
        if done.contains(&h) || f.blocks[h.index()].cold {
            continue;
        }
        let size: usize = l.blocks.iter().map(|&b| f.block_insts(b).len()).sum();
        if size > MAX_BODY {
            continue;
        }
        in_loop.clear();
        for &b in &l.blocks {
            in_loop.insert(b.index());
            // A copied invoke or landing pad would no longer be entered
            // through the edge it belongs to.
            if f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::LandingPad | InstData::Invoke { .. })) {
                continue 'loops;
            }
        }
        // One preheader that only jumps here, one latch.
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
        let Some(entry) = f.terminator(ph) else { continue };
        let InstData::Jump { dest } = *f.inst(entry) else { continue };
        if dest.block != h {
            continue;
        }
        let entry_args: SmallVec<[Value; 8]> = f.list(dest.args).iter().copied().collect();
        let Some(lt) = f.terminator(latch) else { continue };
        let back: SmallVec<[usize; 2]> = (0..num_edges(f, lt)).filter(|&e| edge(f, lt, e).block == h).collect();
        let [be] = back[..] else { continue };
        // The exit test: the trips the body runs (checked before building
        // `inst_blocks` and computing linear steps).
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
        // Range checks must live in a loop block other than the header.
        let has_body_brif = l.blocks.iter().any(|&blk| {
            blk != h && matches!(f.terminator(blk).map(|t| f.inst(t)), Some(InstData::Brif { .. }))
        });
        if !has_body_brif {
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
        // The condition that keeps the body running.
        let cc = if body_on_true { cc } else { cc.inverse() };
        let trip = |v: &Lin| at_trip(f, v, h, &entry_args, &steps, &invariant);
        let (n, start) = match cc {
            IntCC::Ne => {
                let Some(mut d) = value_lin(f, a) else { continue };
                let Some(lb) = value_lin(f, b) else { continue };
                if d.add_scaled(&lb, u64::MAX).is_none() {
                    continue;
                }
                let Some((d0, dd)) = trip(&d.sorted()) else { continue };
                // `d0 + t * dd == 0` first at `t = n`.
                match dd {
                    1 => (d0.scaled(u64::MAX).sorted(), None),
                    u64::MAX => (d0, None),
                    _ => continue,
                }
            }
            IntCC::Ult | IntCC::Ugt => {
                let (lo, hi) = if cc == IntCC::Ult { (a, b) } else { (b, a) };
                if !invariant(f.resolve(hi)) {
                    continue;
                }
                let Some((lo0, 1)) = value_lin(f, lo).and_then(|x| trip(&x)) else { continue };
                let mut n = Lin::atom(f.resolve(hi));
                if n.add_scaled(&lo0, u64::MAX).is_none() {
                    continue;
                }
                (n.sorted(), Some((lo0, f.resolve(hi))))
            }
            _ => continue,
        };
        // The checks.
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
            let Some((x0, 1)) = value_lin(f, x).and_then(|x| trip(&x)) else { continue };
            if checks.len() == MAX_CHECKS {
                break;
            }
            checks.push(Check { block: bb, keep, x0, len });
        }
        if checks.is_empty() {
            continue;
        }
        // What the guard computes is made of values of the preheader's
        // type.
        let typed = |l: &Lin| l.terms.iter().all(|&(v, _)| f.value_type(v) == ty);
        if !typed(&n) || !checks.iter().all(|c| typed(&c.x0)) || start.as_ref().is_some_and(|s| !typed(&s.0)) {
            continue;
        }
        // Values of the loop used after it: only past the failing side of
        // a check (single predecessors up to it), which the copy drops.
        let users = users.get_or_insert_with(|| outside_users(f));
        let mut seen: SmallVec<[Block; 8]> = SmallVec::new();
        for &bb in &l.blocks {
            let params = f.block_params(bb).iter().copied();
            let results = f.block_insts(bb).iter().flat_map(|&i| f.inst_results(i));
            for v in params.chain(results) {
                for &u in users.get(v.index()).map_or(&[][..], |u| &u[..]) {
                    if in_loop.contains(u.index()) || seen.contains(&u) {
                        continue;
                    }
                    seen.push(u);
                    let mut cur = u;
                    let mut ok = false;
                    for _ in 0..MAX_CHAIN {
                        let [p] = cfg.preds(cur) else { break };
                        if in_loop.contains(p.index()) {
                            ok = checks.iter().any(|c| {
                                c.block == *p
                                    && f.terminator(*p).is_some_and(|t| edge(f, t, 1 - c.keep).block == cur && edge(f, t, c.keep).block != cur)
                            });
                            break;
                        }
                        cur = *p;
                    }
                    if !ok {
                        continue 'loops;
                    }
                }
            }
        }
        return Some(Candidate { header: h, blocks: l.blocks.clone(), entry, ty, n, start, checks });
    }
    None
}

/// The blocks that use each value (by the value's index, aliases
/// resolved), each once: one walk of the function for every loop
/// [`pick`] looks at.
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

/// Emits `l` (of type `ty`) at the end of `b`.
fn emit_lin(f: &mut Function, b: Block, l: &Lin, ty: Type) -> Value {
    let emit = |f: &mut Function, d: InstData| {
        let (i, v) = make1(f, d, ty);
        f.append_inst(b, i);
        v
    };
    let mut acc: Option<Value> = None;
    for &(v, c) in &l.terms {
        let term = if c == 1 {
            v
        } else {
            let k = emit(f, const_data(ty, mask(ty, u128::from(c))).expect("integer constant"));
            emit(f, InstData::Binary { op: BinaryOp::Imul, args: [v, k] })
        };
        acc = Some(match acc {
            None => term,
            Some(a) => emit(f, InstData::Binary { op: BinaryOp::Iadd, args: [a, term] }),
        });
    }
    let k = mask(ty, u128::from(l.k));
    match acc {
        None => emit(f, const_data(ty, k).expect("integer constant")),
        Some(a) if k == 0 => a,
        Some(a) => {
            let kv = emit(f, const_data(ty, k).expect("integer constant"));
            emit(f, InstData::Binary { op: BinaryOp::Iadd, args: [a, kv] })
        }
    }
}

fn version(f: &mut Function, c: &Candidate) -> Block {
    let bmap = crate::tagsplit::clone_blocks(f, &c.blocks);
    let copy = bmap[&c.header];
    // In the copy, every check passes.
    for ch in &c.checks {
        let t = f.terminator(bmap[&ch.block]).expect("a check ends its block");
        let dest = edge(f, t, ch.keep);
        *f.inst_mut(t) = InstData::Jump { dest };
    }
    // The guard, at the end of the preheader.
    let ph = {
        let blocks = inst_blocks(f);
        blocks[c.entry.index()]
    };
    let InstData::Jump { dest } = *f.inst(c.entry) else { unreachable!() };
    f.blocks[ph.index()].insts.pop();
    let ty = c.ty;
    let emit = |f: &mut Function, d: InstData, t: Type| {
        let (i, v) = make1(f, d, t);
        f.append_inst(ph, i);
        v
    };
    let n = emit_lin(f, ph, &c.n, ty);
    let mut ok: Option<Value> = None;
    let mut and = |f: &mut Function, x: Value| {
        ok = Some(match ok {
            None => x,
            Some(o) => emit(f, InstData::Binary { op: BinaryOp::Band, args: [o, x] }, Type::I8),
        });
    };
    if let Some((lo0, hi)) = &c.start {
        let lo0 = emit_lin(f, ph, lo0, ty);
        let ge = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [lo0, *hi] }, Type::I8);
        and(f, ge);
    }
    for ch in &c.checks {
        let x0 = emit_lin(f, ph, &ch.x0, ty);
        let fits = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [x0, ch.len] }, Type::I8);
        and(f, fits);
        let room = emit(f, InstData::Binary { op: BinaryOp::Isub, args: [ch.len, x0] }, ty);
        let all = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [n, room] }, Type::I8);
        and(f, all);
    }
    let args: SmallVec<[Value; 8]> = f.list(dest.args).iter().copied().collect();
    let then_dest = f.block_call(copy, &args);
    let guard = f.make_inst(InstData::Brif { cond: ok.expect("at least one check"), then_dest, else_dest: dest }, &[]);
    f.append_inst(ph, guard);
    f.emit_order.clear();
    pipe_fast_mark_cfg_dirty();
    copy
}
