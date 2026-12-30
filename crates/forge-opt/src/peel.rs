//! Repeated peeling of loops that walk constant data.
//!
//! ```text
//! for (i, ch) in "&&".chars().enumerate() { .. }   (syn's peek_punct, inlined
//!                                                  with a constant token)
//! ```
//! The iterator is a pointer into read-only data and its step depends on the
//! bytes it reads (UTF-8 width), so the unroller cannot count iterations.
//! Peeling one iteration in front of the loop, with the constant entry
//! values, lets constant folding read the bytes: the peeled copy decodes
//! `'&'` and enters the loop with another constant pointer. Peeling repeats
//! while that holds; when the loop's entry edge folds away the loop is gone
//! (fully unrolled by partial evaluation). If it is still there after a few
//! peels, the function is restored.
//!
//! The byte loads may go through block params of the loop: the iterator's
//! `next()` returns an `Option<&u8>`, a param that is the pointer or 0.
//! Folding one copy takes several cleanup rounds then (each round resolves
//! one level of params), so the cleanup repeats until the loop's new entry
//! is constant again. After the last peel the copies are folded to the end
//! and `deadloop` runs: work of the last iteration that only fed the next
//! one (syn's cursor walk computing `rest`) is dead.

use forge_ir::analysis::{Cfg, DomTree, LoopInfo};
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{Base, decompose};
use crate::tagsplit::clone_blocks;
use crate::util::*;

const MAX_PEELS: usize = 8;
const MAX_LOOP: usize = 200;
const MAX_FIRST_ITER_LOOP: usize = 48;
const MAX_ROUNDS: usize = 6;
const MAX_LATE_PEEL: usize = 140;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    // Constant-data peeling requires a read-only data pointer on an entry edge.
    let ptr_ty = f.ptr_ty();
    let has_rodata_arg = f.layout.iter().any(|&b| {
        f.terminator(b).is_some_and(|t| {
            (0..num_edges(f, t)).any(|e| {
                f.list(edge(f, t, e).args)
                    .iter()
                    .any(|&a| f.value_type(a) == ptr_ty && rodata(f, cx, a))
            })
        })
    });
    let mut changed = false;
    if has_rodata_arg {
        let mut tried: Vec<Block> = Vec::new();
        for _ in 0..8 {
            match peel_some_loop(f, cx, &mut tried) {
                Some(true) => changed = true,
                Some(false) => {}
                None => break,
            }
        }
    }
    let mut tried_first: Vec<Block> = Vec::new();
    for _ in 0..4 {
        match peel_first_iter_loop(f, cx, &mut tried_first, false) {
            Some(true) => changed = true,
            Some(false) => {}
            None => break,
        }
    }
    if changed {
        // The last copy may be half folded. Once it is, the cursor walk that
        // computed the unused `rest` of the last iteration is a dead loop.
        for _ in 0..MAX_ROUNDS {
            let mut ch = crate::run_pass("cfg_simplify", f, cx);
            ch |= crate::run_pass("instcombine", f, cx);
            ch |= crate::run_pass("dce", f, cx);
            if !ch {
                break;
            }
        }
        if crate::run_pass("deadloop", f, cx) {
            crate::run_pass("cfg_simplify", f, cx);
        }
    }
    changed
}

fn rodata(f: &Function, cx: &PassCtx, v: Value) -> bool {
    let (base, _) = decompose(f, v, 0);
    let Base::Sym(Symbol::Data(d)) = base else { return false };
    cx.decls.datas.get(d.index()).is_some_and(|dd| dd.kind == DataKind::ReadOnly && dd.linkage != Linkage::Import && !dd.linkage.is_interposable())
}

fn strip(f: &Function, v: Value) -> Value {
    let mut v = f.resolve(v);
    loop {
        match f.value_inst_data(v) {
            Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => v = f.resolve(arg),
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) if iconst_of(f, b).is_some() => v = f.resolve(a),
            _ => return v,
        }
    }
}

/// The loop with header `h`, its blocks, the single entry edge, and the index
/// of a header param that walks read-only data (constant on entry, used as a
/// load address in the loop).
fn analyze(f: &Function, cx: &PassCtx, h: Block) -> Option<(Vec<Block>, Inst, usize, usize)> {
    let ana = crate::util::analyses_loops(f);
    let (cfg, _dt, li) = (&ana.cfg, ana.dt(), ana.li());
    analyze_in(f, cx, h, cfg, li)
}

/// [`analyze`] with the CFG and loops of `f` at hand.
fn analyze_in(f: &Function, cx: &PassCtx, h: Block, cfg: &Cfg, li: &LoopInfo) -> Option<(Vec<Block>, Inst, usize, usize)> {
    let l = li.loops.iter().find(|l| l.header == h)?;
    let size: usize = l.blocks.iter().map(|&b| f.block_insts(b).len()).sum();
    if size > MAX_LOOP {
        return None;
    }
    let mut in_loop = BitSet::new(f.blocks.len());
    for &b in &l.blocks {
        in_loop.insert(b.index());
    }
    let mut entry: Option<(Inst, usize)> = None;
    for &p in cfg.preds(h) {
        if in_loop.contains(p.index()) {
            continue;
        }
        let t = f.terminator(p)?;
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == h {
                if entry.is_some() {
                    return None;
                }
                entry = Some((t, e));
            }
        }
    }
    let (t, e) = entry?;
    let args: SmallVec<[Value; 8]> = f.list(edge(f, t, e).args).iter().copied().collect();
    let params: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(h));
    // The walking param first: few loops have one, and the uses outside
    // the loop are a walk over the whole function.
    let pi = args.iter().zip(&params).position(|(&a, &p)| rodata(f, cx, a) && loads_through(f, &l.blocks, &in_loop, h, p))?;
    if !outside_uses(f, &l.blocks, &in_loop).iter().all(|&v| is_const(f, v)) {
        return None;
    }
    let mut blocks = l.blocks.clone();
    // Header first.
    blocks.retain(|&b| b != h);
    blocks.insert(0, h);
    Some((blocks, t, e, pi))
}

/// Whether the loop loads from an address derived from the header param
/// `p`: `p` plus constants, possibly through block params inside the loop
/// (the `Option<&u8>` of the iterator's `next()`: a phi of the pointer and 0).
fn loads_through(f: &Function, blocks: &[Block], in_loop: &BitSet, h: Block, p: Value) -> bool {
    let mut derived: SmallVec<[Value; 8]> = SmallVec::new();
    derived.push(p);
    loop {
        let n = derived.len();
        for &b in blocks {
            let Some(t) = f.terminator(b) else { continue };
            for k in 0..num_edges(f, t) {
                let e = edge(f, t, k);
                if e.block == h || !in_loop.contains(e.block.index()) {
                    continue;
                }
                for (&a, &q) in f.list(e.args).iter().zip(f.block_params(e.block)) {
                    if derived.contains(&strip(f, a)) && !derived.contains(&q) {
                        derived.push(q);
                    }
                }
            }
        }
        if derived.len() == n {
            break;
        }
    }
    blocks.iter().any(|&b| {
        f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::Load { addr, .. } if derived.contains(&strip(f, addr))))
    })
}

fn is_const(f: &Function, v: Value) -> bool {
    matches!(f.value_inst_data(v), Some(InstData::Iconst { .. } | InstData::SymbolAddr { .. }))
}

/// Values defined in the loop and used outside it.
pub(crate) fn outside_uses(f: &Function, blocks: &[Block], in_loop: &BitSet) -> Vec<Value> {
    let mut def = BitSet::new(f.values.len());
    for &b in blocks {
        for &p in f.block_params(b) {
            def.insert(p.index());
        }
        for &i in f.block_insts(b) {
            for r in f.inst_results(i) {
                def.insert(r.index());
            }
        }
    }
    let mut out = Vec::new();
    for &b in &f.layout {
        if in_loop.contains(b.index()) {
            continue;
        }
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                if def.contains(v.index()) && !out.contains(&v) {
                    out.push(v);
                }
            });
        }
    }
    out
}

// A second cursor can keep the loop going independently of the constant
// cursor. Look for a path back to the header guarded only by input loads
// and equality tests on them, with the same input pointer plus an offset.
// Folding the constant reads leaves those tests in each copy. Avoid the
// speculative whole-function copies and cleanup rounds in that case.
// This is only a profitability test: it never removes a path from the IR.
fn input_driven_cycle(f: &Function, cx: &PassCtx, h: Block, blocks: &[Block], args: ValueList) -> bool {
    for (k, (&p, &init)) in f.block_params(h).iter().zip(f.list(args)).enumerate() {
        if f.value_type(p) != f.ptr_ty() || rodata(f, cx, init) {
            continue;
        }
        let input = |v| matches!(f.value_inst_data(v), Some(&InstData::Load { addr, .. }) if strip(f, addr) == p);
        let mut seen: SmallVec<[Block; 8]> = smallvec::smallvec![h];
        let mut i = 0;
        while i < seen.len() {
            let b = seen[i];
            i += 1;
            let Some(t) = f.terminator(b) else { continue };
            match *f.inst(t) {
                InstData::Jump { .. } => {}
                InstData::Brif { cond, .. } => {
                    let dynamic = input(cond) || matches!(
                        f.value_inst_data(cond),
                        Some(&InstData::Icmp { cc: IntCC::Eq | IntCC::Ne, args: [x, y] })
                            if f.resolve(x) != f.resolve(y) && (input(x) || input(y))
                    );
                    if !dynamic {
                        continue;
                    }
                }
                _ => continue,
            }
            for e in 0..num_edges(f, t) {
                let bc = edge(f, t, e);
                if bc.block == h {
                    if f.list(bc.args).get(k).is_some_and(|&a| strip(f, a) == p) {
                        return true;
                    }
                } else if blocks.contains(&bc.block) && !seen.contains(&bc.block) {
                    seen.push(bc.block);
                }
            }
        }
    }
    false
}

// Only full expansion of a read-only walk pays for the copies. If the
// sole exit tests an induction variable with a known start and common
// step on every latch, check just the prefix we could afford to peel.
// Use the IR comparison at each step so wraparound and signed bounds
// behave as they do when folding an actual copy.
fn beyond_budget(f: &Function, h: Block, blocks: &[Block], args: ValueList) -> Option<bool> {
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(f.terminator(h)?) else { return None };
    let InstData::Icmp { cc, args: [x, y] } = *f.value_inst_data(cond)? else { return None };
    let (iv, cc, limit) = if let Some((_, limit)) = iconst_of(f, y) {
        (f.resolve(x), cc, limit)
    } else {
        (f.resolve(y), cc.swap(), iconst_of(f, x)?.1)
    };
    let slot = f.block_params(h).iter().position(|&p| p == iv)?;
    let (ty, mut value) = iconst_of(f, *f.list(args).get(slot)?)?;
    if ty.bits() > 64 {
        return None;
    }
    let cc = match (blocks.contains(&then_dest.block), blocks.contains(&else_dest.block)) {
        (true, false) => cc,
        (false, true) => cc.inverse(),
        _ => return None,
    };
    let mut step = None;
    for &b in blocks {
        if b == h {
            continue;
        }
        let t = f.terminator(b)?;
        for k in 0..num_edges(f, t) {
            let dest = edge(f, t, k);
            if dest.block == h {
                let delta = crate::idiom::step_from(f, *f.list(dest.args).get(slot)?, iv)?;
                if step.replace(delta).is_some_and(|s| s != delta) {
                    return None;
                }
            } else if !blocks.contains(&dest.block) {
                return None;
            }
        }
    }
    let step = step? as u128;
    for _ in 0..=MAX_PEELS {
        if !crate::fold::icmp(cc, ty, value, limit) {
            return Some(false);
        }
        value = value.wrapping_add(step);
    }
    Some(true)
}

fn peel_some_loop(f: &mut Function, cx: &PassCtx, tried: &mut Vec<Block>) -> Option<bool> {
    let ana = crate::util::analyses_loops(f);
    let (cfg, li) = (&ana.cfg, ana.li());
    let (blocks, t, e, _) = li.loops.iter().rev().find_map(|l| {
        if tried.contains(&l.header) {
            return None;
        }
        analyze_in(f, cx, l.header, cfg, li)
    })?;
    let h = blocks[0];
    tried.push(h);
    let incoming = edge(f, t, e).args;
    if input_driven_cycle(f, cx, h, &blocks, incoming) || beyond_budget(f, h, &blocks, incoming) == Some(true) {
        return Some(false);
    }
    let backup = f.clone();
    // Constants of the loop used after it move to the entry block, so they
    // dominate those uses whichever copy runs.
    {
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &blocks {
            in_loop.insert(b.index());
        }
        let outs = outside_uses(f, &blocks, &in_loop);
        let entry = f.entry_block()?;
        for v in outs {
            let Some(i) = f.value_inst(v) else { continue };
            for &b in &blocks {
                f.blocks[b.index()].insts.retain(|&x| x != i);
            }
            f.blocks[entry.index()].insts.insert(0, i);
        }
    }
    for _ in 0..MAX_PEELS {
        let Some((blocks, t, e, _)) = analyze(f, cx, h) else { break };
        let bmap = clone_blocks(f, &blocks);
        let hc = bmap[&h];
        // The copy's back edges continue into the original loop.
        for &b in &blocks {
            let c = bmap[&b];
            let Some(ct) = f.terminator(c) else { continue };
            for k in 0..num_edges(f, ct) {
                if edge(f, ct, k).block == hc {
                    edge_mut(f, ct, k).block = h;
                }
            }
        }
        // Enter the copy instead of the loop.
        edge_mut(f, t, e).block = hc;
        // Fold the copy. One round resolves one level of block params (a
        // folded branch makes its target's params constants for the next
        // round), so repeat until the loop is gone, its new entry is
        // constant again, or nothing changes.
        for _ in 0..MAX_ROUNDS {
            let mut ch = crate::run_pass("cfg_simplify", f, cx);
            ch |= crate::run_pass("instcombine", f, cx);
            crate::run_pass("dce", f, cx);
            ch |= crate::run_pass("cfg_simplify", f, cx);
            let ana = crate::util::analyses_dom(f);
            let (cfg, dt) = (&ana.cfg, ana.dt());
            if !dt.is_reachable(h) {
                return Some(true);
            }
            if !ch || analyze_in(f, cx, h, cfg, &LoopInfo::compute(f, cfg, dt)).is_some() {
                break;
            }
        }
    }
    *f = backup;
    Some(false)
}

/// SROA can leave distinct definitions of the same integer on incoming
/// edges (e.g. the length of both paths through a chunks_exact iterator).
/// CFG simplification recognizes identical SSA values only. Materialize
/// the common constant at the join, where it dominates all uses.
/// Wave29.join_eq requires *every* incoming edge, including back edges.
fn fold_equal_args(f: &mut Function, blocks: &[Block]) -> bool {
    let incoming = incoming_edges(f);
    let mut changed = false;
    for &b in blocks {
        let inc = &incoming[b.index()];
        if inc.len() < 2 || f.block_params(b).is_empty() || f.entry_block() == Some(b) {
            continue;
        }
        let mut keep = SmallVec::<[bool; 8]>::from_elem(true, f.block_params(b).len());
        for (j, retain) in keep.iter_mut().enumerate() {
            let arg = |&(t, e): &(Inst, u32)| f.resolve(f.list(edge(f, t, e as usize).args)[j]);
            let v = arg(&inc[0]);
            let Some(k) = iconst_of(f, v) else { continue };
            if !inc.iter().all(|e| iconst_of(f, arg(e)) == Some(k)) {
                continue;
            }
            let inst = f.make_inst(*f.value_inst_data(v).unwrap(), &[k.0]);
            f.blocks[b.index()].insts.insert(0, inst);
            f.replace_uses(f.block_params(b)[j], f.first_result(inst));
            *retain = false;
            changed = true;
        }
        remove_block_params(f, b, &keep, inc);
    }
    changed
}

/// After inlining, peel at most one first-iteration dispatch. Only the
/// header is duplicated: its successors get their live-ins as arguments,
/// and both copies share the large part of the iteration after dispatch.
pub fn late(f: &mut Function, cx: &PassCtx) -> bool {
    if f.opt_size != OptSize::None || !may_have_loops(f) {
        return false;
    }
    peel_first_iter_loop(f, cx, &mut Vec::new(), true).unwrap_or(false)
}

/// Checks if loop `h` has a header parameter with a constant initial value
/// (`c_init`) on its single entry edge, a different steady-state constant
/// (`c_back`) on back edges (every back edge passes `c_back` or the param
/// itself, with at least one passing `c_back`), and a branch/select/compare
/// inside the loop testing that parameter (`.skip(1)`, `if first { first = false; .. }`).
fn analyze_first_iter(
    f: &Function,
    h: Block,
    cfg: &Cfg,
    dt: &DomTree,
    li: &LoopInfo,
    late: bool,
) -> Option<(Vec<Block>, Inst, usize)> {
    let l = li.loops.iter().find(|l| l.header == h)?;
    if f.blocks[h.index()].cold {
        return None;
    }
    if late {
        if f.block_insts(h).len() > MAX_LATE_PEEL
            || !matches!(f.inst(f.terminator(h)?), InstData::Brif { .. } | InstData::Switch { .. })
            || l.blocks.iter().any(|&b| {
                f.block_insts(b).iter().any(|&i| matches!(f.inst(i), InstData::LandingPad | InstData::Invoke { .. }))
            })
        {
            return None;
        }
        // The shared tail may need a parameter for each header live-out.
        let live = f.block_params(h).len() + f.block_insts(h).iter().map(|&i| f.num_results(i)).sum::<usize>();
        if f.successors(h).iter().any(|&b| f.block_params(b).len() + live > u16::MAX as usize + 1) {
            return None;
        }
    } else if l.blocks.iter().map(|&b| f.block_insts(b).len()).sum::<usize>() > MAX_FIRST_ITER_LOOP {
        return None;
    }
    let mut in_loop = BitSet::new(f.blocks.len());
    for &b in &l.blocks {
        in_loop.insert(b.index());
    }
    // Innermost loops only.
    if li.loops.iter().any(|o| o.header != h && in_loop.contains(o.header.index())) {
        return None;
    }
    // Single entering edge.
    let mut entry: Option<(Inst, usize)> = None;
    for &p in cfg.preds(h) {
        if in_loop.contains(p.index()) {
            continue;
        }
        let t = f.terminator(p)?;
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == h {
                if entry.is_some() {
                    return None;
                }
                entry = Some((t, e));
            }
        }
    }
    let (t, e) = entry?;
    let params: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(h));
    let entry_args: SmallVec<[Value; 8]> = f.list(edge(f, t, e).args).iter().copied().collect();
    // Collect back-edge argument lists to `h`.
    let mut back_args: SmallVec<[ValueList; 4]> = SmallVec::new();
    for &b in &l.blocks {
        let Some(bt) = f.terminator(b) else { continue };
        for ke in 0..num_edges(f, bt) {
            let bc = edge(f, bt, ke);
            if bc.block == h {
                back_args.push(bc.args);
            }
        }
    }
    if back_args.is_empty() {
        return None;
    }
    let tested_in_loop = |p: Value| -> bool {
        if late {
            return f.terminator(h).is_some_and(|t| matches!(*f.inst(t),
                InstData::Brif { cond, .. } | InstData::Switch { arg: cond, .. } if f.resolve(cond) == p));
        }
        for &b in &l.blocks {
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Brif { cond, .. } | InstData::Select { cond, .. } if f.resolve(cond) == p => return true,
                    InstData::Icmp { args: [a, b_arg], .. } if f.resolve(a) == p || f.resolve(b_arg) == p => return true,
                    _ => {}
                }
            }
        }
        false
    };
    let mut found = false;
    for (pi, (&p, &ea)) in params.iter().zip(&entry_args).enumerate() {
        let Some((ty, c_init)) = iconst_of(f, f.resolve(ea)) else { continue };
        if !ty.is_int() {
            continue;
        }
        let mut c_back: Option<u128> = None;
        let mut ok = true;
        for &ba_list in &back_args {
            let ba = f.resolve(f.list(ba_list)[pi]);
            if !late && ba == p {
                continue;
            }
            if let Some((_, k)) = iconst_of(f, ba) {
                if k == c_init || c_back.is_some_and(|prev| prev != k) {
                    ok = false;
                    break;
                }
                c_back = Some(k);
            } else {
                ok = false;
                break;
            }
        }
        if ok && c_back.is_some() && tested_in_loop(p) {
            found = true;
            break;
        }
    }
    if !found || !first_iter_settles(f, h, dt, &l.blocks, &in_loop, &entry_args) {
        return None;
    }
    let mut blocks = l.blocks.clone();
    blocks.retain(|&b| b != h);
    blocks.insert(0, h);
    Some((blocks, t, e))
}

/// Whether some param of the innermost loop `h` has one value from its second
/// iteration on. Peeling the first iteration makes it that value in the loop
/// and pays. Otherwise the loop stays as it was: a `found` flag that an
/// iteration may leave alone is still tested in all the others.
///
/// Follows the edges that the first iteration can take, given the constants
/// among its `entry_args`: a walk over the loop, where a trial costs a copy of
/// the function and several passes over it.
fn first_iter_settles(f: &Function, h: Block, dt: &DomTree, blocks: &[Block], in_loop: &BitSet, entry_args: &[Value]) -> bool {
    #[derive(Clone, Copy, PartialEq)]
    enum Val {
        Const(Type, u128),
        /// A value from before the loop.
        Fixed(Value),
        Varies,
    }
    let mut order: SmallVec<[Block; 16]> = SmallVec::from_slice(blocks);
    order.sort_unstable_by_key(|b| dt.rpo_index[b.index()]);
    let params = f.block_params(h);
    let outer = |v: Value| match const_of(f, v) {
        Some((ty, c)) => Val::Const(ty, c),
        None => Val::Fixed(v),
    };
    // What each value of the loop is. For the back edges in general, then
    // for the first iteration.
    let mut vals: FxHashMap<Value, Val> = FxHashMap::default();
    for &b in &order {
        vals.extend(f.block_params(b).iter().map(|&p| (p, Val::Varies)));
        for &i in f.block_insts(b) {
            vals.extend(f.inst_results(i).filter(|&r| const_of(f, r).is_none()).map(|r| (r, Val::Varies)));
        }
    }
    let get = |vals: &FxHashMap<Value, Val>, v: Value| {
        let v = f.resolve(v);
        vals.get(&v).copied().unwrap_or_else(|| outer(v))
    };
    // The value of each param after an iteration.
    let mut next: SmallVec<[Option<Val>; 8]> = SmallVec::from_elem(None, params.len());
    let mut meet = |k: usize, v: Val| {
        let old = *next[k].get_or_insert(v);
        if old != v {
            next[k] = Some(Val::Varies);
        }
    };
    for &b in &order {
        let Some(t) = f.terminator(b) else { return true };
        f.for_each_dest(t, |bc| {
            if bc.block == h {
                for (k, &a) in f.list(bc.args).iter().enumerate() {
                    // (The param itself is the value it already had.)
                    if f.resolve(a) != params[k] {
                        meet(k, get(&vals, a));
                    }
                }
            }
        });
    }
    let mut reached = BitSet::new(f.blocks.len());
    reached.insert(h.index());
    vals.extend(params.iter().zip(entry_args).map(|(&p, &a)| (p, outer(f.resolve(a)))));
    for &b in &order {
        if !reached.contains(b.index()) {
            continue;
        }
        let known = |vals: &FxHashMap<Value, Val>, v: Value| match get(vals, v) {
            Val::Const(ty, c) => Some((ty, c)),
            _ => None,
        };
        for &i in f.block_insts(b) {
            let c = match *f.inst(i) {
                InstData::Unary { op, ty, arg } => known(&vals, arg).and_then(|(from, x)| Some((ty, crate::fold::unary(op, from, ty, x)?))),
                InstData::Binary { op, args: [x, y] } => {
                    known(&vals, x).zip(known(&vals, y)).and_then(|((ty, x), (_, y))| Some((ty, crate::fold::binary(op, ty, x, y)?)))
                }
                InstData::Icmp { cc, args: [x, y] } => {
                    known(&vals, x).zip(known(&vals, y)).map(|((ty, x), (_, y))| (Type::I8, u128::from(crate::fold::icmp(cc, ty, x, y))))
                }
                InstData::Select { cond, args: [x, y] } => known(&vals, cond).and_then(|(_, c)| known(&vals, if c != 0 { x } else { y })),
                _ => None,
            };
            if let Some((ty, c)) = c {
                vals.insert(f.first_result(i), Val::Const(ty, c));
            }
        }
        let Some(t) = f.terminator(b) else { return true };
        let taken = match *f.inst(t) {
            InstData::Brif { cond, .. } => known(&vals, cond).map(|(_, c)| usize::from(c == 0)),
            InstData::Switch { arg, table } => known(&vals, arg).map(|(_, c)| {
                let cases = &f.switches[table.index()].cases;
                cases.iter().position(|&(k, _)| u128::from(k) == c).unwrap_or(cases.len())
            }),
            _ => None,
        };
        for e in 0..num_edges(f, t) {
            let bc = edge(f, t, e);
            let s = bc.block;
            if taken.is_some_and(|only| only != e) || !in_loop.contains(s.index()) {
                continue;
            }
            if s == h {
                for (k, &a) in f.list(bc.args).iter().enumerate() {
                    meet(k, get(&vals, a));
                }
                continue;
            }
            if dt.rpo_index[s.index()] <= dt.rpo_index[b.index()] {
                return true; // a cycle that is no natural loop: try it
            }
            let first = !reached.contains(s.index());
            reached.insert(s.index());
            for (&p, &a) in f.block_params(s).iter().zip(f.list(bc.args)) {
                let v = get(&vals, a);
                if first || vals[&p] != v {
                    vals.insert(p, if first { v } else { Val::Varies });
                }
            }
        }
    }
    next.iter().any(|v| *v != Some(Val::Varies))
}

fn count_loop_branches(f: &Function, blocks: &[Block]) -> usize {
    let mut n = 0;
    for &b in blocks {
        for &i in f.block_insts(b) {
            if matches!(*f.inst(i), InstData::Brif { .. } | InstData::Select { .. } | InstData::Switch { .. }) {
                n += 1;
            }
        }
    }
    n
}

fn peel_first_iter_loop(f: &mut Function, cx: &PassCtx, tried: &mut Vec<Block>, late: bool) -> Option<bool> {
    let ana = crate::util::analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    let (h, blocks, t, e) = li.loops.iter().rev().find_map(|l| {
        if tried.contains(&l.header) {
            return None;
        }
        let (blocks, t, e) = analyze_first_iter(f, l.header, cfg, dt, li, late)?;
        Some((l.header, blocks, t, e))
    })?;
    tried.push(h);
    let backup = f.clone();
    let branches_before = count_loop_branches(f, &blocks);
    let params_before = f.block_params(h).len();
    // Wave29.peel_eq: a zero-trip exit is still taken in the copy. A
    // continuation executes the same tail and returns to the old header.
    let region = if late { &blocks[..1] } else { &blocks[..] };
    let mut in_loop = BitSet::new(f.blocks.len());
    for &b in region {
        in_loop.insert(b.index());
    }
    if !crate::unroll::carry_loop_exit_values(f, cfg, dt, region, &in_loop) {
        *f = backup;
        return Some(false);
    }
    let bmap = clone_blocks(f, region);
    let hc = bmap[&h];
    // The peeled copy's back edges enter the steady-state loop `h`.
    for &b in region {
        let c = bmap[&b];
        let Some(ct) = f.terminator(c) else { continue };
        for k in 0..num_edges(f, ct) {
            if edge(f, ct, k).block == hc {
                edge_mut(f, ct, k).block = h;
            }
        }
    }
    // Route the single loop entry edge through the peeled copy `hc`.
    edge_mut(f, t, e).block = hc;
    pipe_fast_mark_cfg_dirty();
    if late && fold_equal_args(f, &blocks) {
        resolve_aliases(f);
    }
    for _ in 0..3 {
        let mut ch = crate::run_pass("cfg_simplify", f, cx);
        ch |= crate::run_pass("instcombine", f, cx);
        crate::run_pass("dce", f, cx);
        ch |= crate::run_pass("cfg_simplify", f, cx);
        if !ch {
            break;
        }
    }
    if late {
        // Specialization alone drops the tag parameter. Charge the copy
        // and every surviving successor, even if cleanup merged away h.
        // Require fewer conditional dispatches with no net IR growth.
        let cost = |g: &Function| {
            let mut size = 0;
            let mut branches = 0;
            for &b in &g.layout {
                size += g.block_insts(b).len();
                if g.terminator(b).is_some_and(|t| matches!(g.inst(t), InstData::Brif { .. } | InstData::Switch { .. })) {
                    branches += 1;
                }
            }
            (size, branches)
        };
        let (old_size, old_branches) = cost(&backup);
        let (size, branches) = cost(f);
        if size <= old_size && branches < old_branches {
            return Some(true);
        }
        *f = backup;
        pipe_fast_mark_cfg_dirty();
        return Some(false);
    }
    let ana2 = crate::util::analyses_dom(f);
    let (cfg2, dt2) = (&ana2.cfg, ana2.dt());
    if !dt2.is_reachable(h) {
        return Some(true);
    }
    let li2 = LoopInfo::compute(f, cfg2, dt2);
    let improved = match li2.loops.iter().find(|l| l.header == h) {
        None => true,
        Some(l2) => {
            count_loop_branches(f, &l2.blocks) < branches_before
                || f.block_params(h).len() < params_before
        }
    };
    if improved {
        Some(true)
    } else {
        *f = backup;
        pipe_fast_mark_cfg_dirty();
        Some(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};

    #[test]
    fn late_peel_shares_tail_and_folds_only_unanimous_inputs() {
        let src = r#"
func @f(i64, i64) -> i64 export {
block0(n: i64, seed: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, z, seed)
block1(i: i64, tag: i64, value: i64):
  done = icmp eq i, n
  switch tag, block7 [0: block2, 1: block3]
block2:
  first = iadd value, one
  a = iconst.i64 4
  brif done, block6(value), block4(i, first, a)
block3:
  next = bxor value, seed
  b = iconst.i64 4
  brif done, block6(value), block4(i, next, b)
block4(j: i64, x: i64, step: i64):
  flag = iconst.i64 1
  y = iadd x, step
  j2 = iadd j, one
  jump block1(j2, flag, y)
block6(out: i64):
  return out
block7: cold
  trap 1
}
"#;
        // An expensive header still loses its tag, but copying the live
        // arithmetic costs more than the eliminated dispatch saves.
        let mut work = String::new();
        let mut last = "value".to_string();
        for i in 0..10 {
            work.push_str(&format!("  m{i} = imul {last}, seed\n  x{i} = bxor m{i}, n\n"));
            last = format!("x{i}");
        }
        let expensive = src.replace("  done =", &(work + "  done ="))
            .replace("iadd value, one", "iadd x9, one").replace("bxor value, seed", "bxor x9, seed");
        for (source, expected) in [
            (src.to_owned(), true),
            (expensive, false),
            (src.replace("b = iconst.i64 4", "b = iconst.i64 5"), true),
            (src.replace("j2, flag, y", "j2, j2, y"), false),
            (src.replace("jump block1(j2, flag, y)", "brif seed, block1(j2, flag, y), block1(j2, z, y)"), false),
        ] {
            let orig = forge_ir::parse::parse_module(&source).unwrap();
            forge_ir::verify::verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            assert_eq!(late(m.bodies[id.index()].as_mut().unwrap(), &cx), expected);
            forge_ir::verify::verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            if expected {
                assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Switch { .. })), "{f}");
            }
            for n in [0, 1, 2, 3, 7, 13, 31] {
                for seed in [0, 1, -1, 11, i64::MIN, i64::MAX] {
                    let args = [Val::i64(n), Val::i64(seed)];
                    check_refines(&run_outcome(&orig, id, &args, 5000), &run_outcome(&m, id, &args, 5000)).unwrap();
                }
            }
        }
    }

    #[test]
    fn a_runtime_cursor_keeps_a_backedge_unless_the_constant_stream_controls_it() {
        let src = r#"
data @bytes local rodata align 1 = "a\00"
func @f(i64) -> i32 export {
block0(v0: i64):
  v1 = symbol_addr @bytes
  jump block1(v0, v1)
block1(v2: i64, v3: i64):
  v4 = load.i8 v2
  v5 = load.i8 v3
  v6 = icmp eq v4, v5
  brif v6, block2, block4
block2:
  brif v4, block3, block5
block3:
  v7 = iconst.i64 1
  v8 = iadd v2, v7
  v9 = iadd v3, v7
  jump block1(v8, v9)
block4:
  v10 = iconst.i32 0
  return v10
block5:
  v11 = iconst.i32 1
  return v11
}
"#;
        for (src, skip) in [
            (src.to_owned(), true),
            (src.replace("brif v4,", "brif v5,"), false),
            (src.replace("jump block1(v0, v1)", "jump block1(v1, v1)"), false),
            (src.replace("jump block1(v8, v9)", "jump block1(v1, v9)"), false),
        ] {
            let m = forge_ir::parse::parse_module(&src).unwrap();
            forge_ir::verify::verify_module(&m).unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            let (_, f) = m.defined_funcs().next().unwrap();
            let ana = crate::util::analyses_loops(f);
            let h = ana.li().loops[0].header;
            let (blocks, t, e, _) = analyze_in(f, &cx, h, &ana.cfg, ana.li()).unwrap();
            assert_eq!(input_driven_cycle(f, &cx, h, &blocks, edge(f, t, e).args), skip);
        }

        // An input mismatch can leave early, but a constant sentinel
        // still bounds the loop. The ordinary peeler must get that chance.
        let mut m = forge_ir::parse::parse_module(&src.replace("brif v4,", "brif v5,")).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        forge_ir::verify::verify_module(&m).unwrap();
        assert!(crate::util::analyses_loops(m.body(id).unwrap()).li().loops.is_empty());
    }

    #[test]
    fn compare_the_peel_budget_with_wrapping_induction_and_side_exits() {
        let src = r#"
func @f(i32) -> i32 export {
block0(v0: i32):
  v1 = iconst.i8 0
  v2 = iconst.i8 9
  v3 = iconst.i8 1
  jump block1(v1)
block1(v4: i8):
  v5 = icmp ult v4, v2
  brif v5, block2, block4
block2:
  jump block3
block3:
  v6 = iadd v3, v4
  jump block1(v6)
block4:
  return v0
}
"#;
        let check = |src: &str| {
            let m = forge_ir::parse::parse_module(src).unwrap();
            forge_ir::verify::verify_module(&m).unwrap();
            let (_, f) = m.defined_funcs().next().unwrap();
            let ana = crate::util::analyses_loops(f);
            let l = &ana.li().loops[0];
            let t = f.terminator(f.entry_block().unwrap()).unwrap();
            beyond_budget(f, l.header, &l.blocks, edge(f, t, 0).args)
        };
        assert_eq!(check(src), Some(true));
        assert_eq!(check(&src.replace("i8 9", "i8 8")), Some(false));
        assert_eq!(check(&src.replace("ult v4, v2", "sgt v2, v4")), Some(true));
        assert_eq!(check(&src.replace("ult", "uge").replace("v5, block2, block4", "v5, block4, block2")), Some(true));
        assert_eq!(check(&src.replace("i8 0", "i8 252").replace("i8 9", "i8 3").replace("ult", "ne")), Some(false));
        assert_eq!(check(&src.replace("jump block3", "brif v0, block3, block4")), None);
        let descending = src
            .replace("i8 0", "i8 10")
            .replace("i8 9", "i8 1")
            .replace("iadd v3, v4", "isub v4, v3")
            .replace("ult", "sgt");
        assert_eq!(check(&descending), Some(true));
        let two = src.replace("jump block3", "brif v0, block3, block5").replace(
            "block4:",
            "block5:\n  v7 = iadd v4, v3\n  jump block1(v7)\nblock4:",
        );
        assert_eq!(check(&two), Some(true));
        assert_eq!(check(&two.replace("iadd v4, v3", "isub v4, v3")), None);
        assert_eq!(check(&src.replace("i8", "i128")), None);
    }

    #[test]
    fn peels_first_iteration_skip_guard_out_of_hot_loop() {
        // `.skip(1)` / `if first { first = false; ... }` pattern:
        // `skip` starts at 1, first iteration takes skip arm and sets `skip = 0`;
        // steady-state loop has zero `skip` branch!
        let src = r#"
func @f(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, one, z)
block1(i: i64, skip: i64, acc: i64):
  done = icmp uge i, n
  brif done, block5, block2
block2:
  ni = iadd i, one
  brif skip, block3, block4
block3:
  jump block1(ni, z, acc)
block4:
  nacc = bxor acc, i
  jump block1(ni, skip, nacc)
block5:
  return acc
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        forge_ir::verify::verify_module(&m).unwrap();
        let f_opt = m.body(id).unwrap();
        let ana = crate::util::analyses_loops(f_opt);
        assert_eq!(ana.li().loops.len(), 1);
        let l = &ana.li().loops[0];
        let loop_brifs = count_loop_branches(f_opt, &l.blocks);
        assert_eq!(loop_brifs, 1, "hot loop should only keep exit brif:\n{}", forge_ir::print::function_to_string(f_opt, Some(&m.decls)));
        for n in [0u64, 1, 2, 3, 5, 10] {
            let args = [Val::u64(n)];
            check_refines(&run_outcome(&orig, id, &args, 500), &run_outcome(&m, id, &args, 500)).unwrap();
        }

        // Negative: toggling flag (`1 - flag`) on back-edge is NOT constant steady-state -> must NOT peel!
        let neg = r#"
func @f(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, one, z)
block1(i: i64, flag: i64, acc: i64):
  done = icmp uge i, n
  brif done, block5, block2
block2:
  ni = iadd i, one
  nflag = isub one, flag
  brif flag, block3, block4
block3:
  jump block1(ni, nflag, acc)
block4:
  nacc = iadd acc, i
  jump block1(ni, nflag, nacc)
block5:
  return acc
}
"#;
        let mut m2 = forge_ir::parse::parse_module(neg).unwrap();
        let id2 = m2.decls.func_by_name("f").unwrap();
        let cx2 = PassCtx { decls: &m2.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(!run(m2.bodies[id2.index()].as_mut().unwrap(), &cx2));
    }

    /// Whether the first loop of `src` is one whose first iteration differs
    /// from all the others, and what peeling it does.
    fn first_iteration(src: &str) -> (bool, bool) {
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let settles = {
            let ana = crate::util::analyses_loops(f);
            analyze_first_iter(f, ana.li().loops[0].header, &ana.cfg, ana.dt(), ana.li(), false).is_some()
        };
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        let changed = run(f, &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        (settles, changed)
    }

    #[test]
    fn a_flag_that_an_iteration_may_leave_alone_is_not_tried() {
        // `if (found) ..; if (a[i] == x) found = 1;`: the flag is still 0
        // after a first iteration that finds nothing.
        let found = r#"
func @f(i64, i64) -> i64 export {
block0(n: i64, x: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, z, z)
block1(i: i64, found: i64, acc: i64):
  done = icmp uge i, n
  brif done, block6, block2
block2:
  ni = iadd i, one
  brif found, block3, block4
block3:
  nacc = iadd acc, i
  jump block1(ni, found, nacc)
block4:
  hit = icmp eq i, x
  brif hit, block5, block1(ni, found, acc)
block5:
  jump block1(ni, one, acc)
block6:
  return acc
}
"#;
        assert_eq!(first_iteration(found), (false, false));
        // The same with a flag that the first iteration always sets, through
        // a value it computes and a block of its own.
        let first = found.replace("hit = icmp eq i, x", "hit = icmp eq i, z");
        assert_eq!(first_iteration(&first), (true, true));
    }
}
