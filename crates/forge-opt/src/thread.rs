//! Jump threading on block parameters and correlated control-flow simplification.
//!
//! A block `b` qualifies for parameter threading when its non-terminator body is
//! pure, its branch/switch outcome is known on an incoming edge after parameter
//! substitution, it is not a loop header, and every outside use of its params
//! lies in the dominator subtree of a `b`-only successor (or a threaded shared
//! successor whose other predecessors lie under an unthreaded `b`-only
//! successor). Threaded successors gain params to preserve SSA dominance.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::fold;
use crate::util::*;

#[derive(Default)]
struct ThreadScratch {
    use_block: Vec<u32>,
    incoming: IncomingEdges,
    uses: Vec<u32>,
    lpos: Vec<u32>,
}

thread_local! {
    static THREAD_SCRATCH: ScratchPool<ThreadScratch> = ScratchPool::default();
}

fn take_thread_scratch() -> ScratchGuard<ThreadScratch> {
    ScratchPool::take(&THREAD_SCRATCH, |sc| {
        sc.use_block.capacity() <= 1 << 16
            && sc.incoming.capacity() <= 1 << 16
            && sc.uses.capacity() <= 1 << 16
            && sc.lpos.capacity() <= 1 << 16
    })
}

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    // Every rewrite needs a distinct source and destination block.
    if f.layout.len() < 2 {
        return false;
    }
    let entry = f.entry_block();
    let has_params = f.layout.iter().any(|&b| Some(b) != entry && !f.blocks[b.index()].params.is_empty());
    let a = if has_params { branch_tail_dup(f) } else { false };
    let b = eq_thread(f);
    let c = merge_range_checks(f) | bit_tests(f);
    let (d, e) = if has_params || a || b || c {
        let has_p = f.layout.iter().any(|&blk| Some(blk) != f.entry_block() && !f.blocks[blk.index()].params.is_empty());
        if has_p {
            let d = fold_param_compares(f) | sink_ord_compares(f) | sink_param_truncs(f);
            let e = jump_thread(f);
            (d, e)
        } else {
            (false, false)
        }
    } else {
        (false, false)
    };
    let f_dup = dup_correlated_join(f);
    // Threading a `None` edge past a niche test leaves tests of one value in
    // a row (`x != '\''` then `x == '='`).
    if e || f_dup {
        if crate::cfg_simplify::remove_trivial_params(f) {
            f.resolve_all_aliases();
        }
        if e {
            merge_range_checks(f);
        }
    }
    if a | b | c | d | e | f_dup {
        fold_constants(f);
    }
    let g = ord_switch_dup(f);
    let h = redundant_join_bounds(f);
    a | b | c | d | e | f_dup | g | h
}

/// A readonly bound in a join often repeats checks already performed on each
/// incoming index (e.g. linear and hash-table paths both checked their index).
/// Match only loads from the same immutable entry argument, offset and width.
/// A zero extension preserves unsigned ordering, so narrow guards can prove
/// the widened join comparison too.
fn readonly_bound(f: &Function, v: Value) -> Option<(Type, Value, i32)> {
    let v = uext_source(f, f.resolve(v));
    let InstData::Load { ty, flags, addr, offset } = *f.value_inst_data(v)? else { return None };
    let addr = f.resolve(addr);
    if !ty.is_int() || !flags.contains(MemFlags::READONLY) || !flags.contains(MemFlags::NOTRAP)
        || flags.contains(MemFlags::VOLATILE)
        || !matches!(f.value_def(addr), ValueDef::Param(b, _) if Some(b) == f.entry_block())
    {
        return None;
    }
    Some((ty, addr, offset))
}

/// The strict unsigned less-than fact represented by a taken branch.
fn unsigned_bound_guard(f: &Function, term: Inst, truth: bool) -> Option<(Value, (Type, Value, i32))> {
    let InstData::Brif { cond, .. } = *f.inst(term) else { return None };
    let InstData::Icmp { cc, args: [x, y] } = *f.value_inst_data(f.resolve(cond))? else { return None };
    let (idx, bound) = match if truth { cc } else { cc.inverse() } {
        IntCC::Ult => (x, y),
        IntCC::Ugt => (y, x),
        _ => return None,
    };
    Some((uext_source(f, f.resolve(idx)), readonly_bound(f, bound)?))
}

pub(crate) fn redundant_join_bounds(f: &mut Function) -> bool {
    // Fast reject without computing dominators on functions without a
    // parameter-specific bound check.
    let candidates: Vec<_> = f.layout.iter().filter_map(|&b| {
        if Some(b) == f.entry_block() || f.block_params(b).is_empty() {
            return None;
        }
        let term = f.terminator(b)?;
        let InstData::Brif { then_dest, else_dest, .. } = *f.inst(term) else { return None };
        if then_dest.block == else_dest.block { return None; }
        let (idx, bound) = unsigned_bound_guard(f, term, true)?;
        let ValueDef::Param(pb, k) = f.value_def(idx) else { return None };
        if pb != b { return None; }
        Some((b, term, k as usize, bound, then_dest))
    }).collect();
    if candidates.is_empty() { return false; }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let mut edits = Vec::new();
    for (b, term, k, bound, dest) in candidates {
        if !dt.is_reachable(b) || cfg.preds(b).len() < 2 { continue; }
        let mut checked = 0;
        let mut seen = SmallVec::<[Block; 4]>::new();
        let mut all = true;
        'preds: for &p in cfg.preds(b) {
            if seen.contains(&p) || !dt.is_reachable(p) { continue; }
            seen.push(p);
            // No proof from a backedge: the check may itself be the fact
            // relied on to prove a later iteration.
            if dt.dominates(b, p) { all = false; break; }
            let Some(pt) = f.terminator(p) else { all = false; break; };
            for e in 0..num_edges(f, pt) {
                let bc = edge(f, pt, e);
                if bc.block != b { continue; }
                let idx = uext_source(f, f.resolve(f.list(bc.args)[k]));
                let expected = Some((idx, bound));
                // Compare on this exact edge, or a branch whose uniquely
                // entered successor dominates the predecessor.
                let mut proven = unsigned_bound_guard(f, pt, e == 0) == expected;
                let mut cur = p;
                for _ in 0..32 {
                    if proven { break; }
                    if let [gp] = cfg.preds(cur)
                        && let Some(gt) = f.terminator(*gp)
                        && let InstData::Brif { then_dest, else_dest, .. } = *f.inst(gt)
                        && then_dest.block != else_dest.block
                    {
                        proven = unsigned_bound_guard(f, gt, then_dest.block == cur) == expected;
                    }
                    let Some(d) = dt.idom(cur) else { break };
                    cur = d;
                }
                if !proven { all = false; break 'preds; }
                checked += 1;
            }
        }
        if all && checked >= 2 { edits.push((term, dest)); }
    }
    for &(term, dest) in &edits {
        f.insts[term.index()] = InstData::Jump { dest };
    }
    if edits.is_empty() { return false; }
    remove_unreachable_blocks(f);
    true
}

/// Replaces a single-param switch (or `brif` on Equal leading into a single-pred
/// switch) with direct compare-and-branch on predecessors passing a three-way
/// `Ordering` (`instcombine::ord3`). Predecessors that already proved inequality
/// skip the equality check; the param must have no other uses.
pub fn ord_switch_dup(f: &mut Function) -> bool {
    let entry = f.entry_block();
    if !f.layout.iter().any(|&j| Some(j) != entry && f.block_params(j).len() == 1 && f.block_insts(j).len() == 1) {
        return false;
    }
    let mut sc = take_thread_scratch();
    let mut has_incoming = false;
    let mut home: Option<Vec<Block>> = None;
    // Of the function as it was on entry: a param's own uses do not change.
    let mut has_uses = false;
    let mut changed = false;
    for j in f.layout.clone() {
        if Some(j) == entry || f.block_params(j).len() != 1 || f.block_insts(j).len() != 1 {
            continue;
        }
        let p = f.block_params(j)[0];
        // The cases of the switch, its default, and the uses of the param
        // that it accounts for.
        let (cases, default, own_uses): (SmallVec<[(u64, BlockCall); 4]>, BlockCall, u32) = match *f.inst(f.block_insts(j)[0]) {
            InstData::Switch { arg, table } if f.resolve(arg) == p => {
                let t = &f.switches[table.index()];
                (t.cases.iter().copied().collect(), t.default, 1)
            }
            // `brif p, k, equal` with `k: switch p [..]`, entered only from
            // here (`a.cmp(b).then_with(..)` matched on: Equal goes on to
            // the next field, the rest to the `match`): one switch, whose
            // case 0 is the branch's other side.
            InstData::Brif { cond, then_dest, else_dest } if f.resolve(cond) == p && then_dest.args.is_empty() => {
                let k = then_dest.block;
                if k == j || Some(k) == entry || !f.block_params(k).is_empty() || f.block_insts(k).len() != 1 {
                    continue;
                }
                let InstData::Switch { arg, table } = *f.inst(f.block_insts(k)[0]) else { continue };
                if f.resolve(arg) != p {
                    continue;
                }
                if !has_incoming {
                    incoming_edges_into(f, &mut sc.incoming);
                    has_incoming = true;
                }
                if sc.incoming[k.index()].len() != 1 {
                    continue;
                }
                let t = &f.switches[table.index()];
                let mut cases: SmallVec<[(u64, BlockCall); 4]> = t.cases.iter().copied().filter(|c| c.0 != 0).collect();
                cases.push((0, else_dest));
                (cases, t.default, 2)
            }
            _ => continue,
        };
        // The param is only switched on (a target that read it, or was
        // passed it, would be left without it by a predecessor that goes
        // straight there), and a few predecessors share the switch (each
        // gets up to two compares of its own).
        if cases.len() > 3 {
            continue;
        }
        if !has_uses {
            use_counts_into(f, &mut sc.uses);
            has_uses = true;
        }
        if sc.uses[p.index()] != own_uses {
            continue;
        }
        if !has_incoming {
            incoming_edges_into(f, &mut sc.incoming);
            has_incoming = true;
        }
        let edges: SmallVec<[(Inst, u32); 4]> = SmallVec::from_slice(&sc.incoming[j.index()]);
        if edges.is_empty() || edges.len() > 4 {
            continue;
        }
        for &(pt, e) in &edges {
            let here = edge(f, pt, e as usize);
            if here.block != j {
                continue;
            }
            let a = f.resolve(f.list(here.args)[0]);
            let Some((x, y, signed, vals)) = crate::instcombine::ord3(f, a, 0) else { continue };
            if f.value_type(a) != f.value_type(p) {
                continue;
            }
            let target = |bits: u128| cases.iter().find(|c| c.0 as u128 == bits).map_or(default, |c| c.1);
            let (less, equal, greater) = (target(vals[0]), target(vals[1]), target(vals[2]));
            // Did this edge already ask whether the two are equal?
            let known_ne = match *f.inst(pt) {
                InstData::Brif { cond, .. } => match f.value_inst_data(cond) {
                    Some(&InstData::Icmp { cc, args: [c, d] }) => {
                        let (c, d) = (f.resolve(c), f.resolve(d));
                        ((c, d) == (x, y) || (c, d) == (y, x)) && ((cc == IntCC::Ne && e == 0) || (cc == IntCC::Eq && e == 1))
                    }
                    _ => false,
                },
                _ => false,
            };
            let call = |f: &mut Function, bc: BlockCall| {
                let vals: SmallVec<[Value; 4]> = f.list(bc.args).iter().copied().collect();
                f.block_call(bc.block, &vals)
            };
            let cold = f.blocks[j.index()].cold;
            let mut new: SmallVec<[Block; 2]> = SmallVec::new();
            // Where the two differ: one target for both ways (`a == b`
            // was all the `match` asked), or a second compare.
            let differ = if less.block == greater.block && f.list(less.args) == f.list(greater.args) {
                call(f, less)
            } else {
                let b2 = f.create_block();
                f.blocks[b2.index()].cold = cold;
                let (ci, cv) = make1(f, InstData::Icmp { cc: if signed { IntCC::Slt } else { IntCC::Ult }, args: [x, y] }, Type::I8);
                f.append_inst(b2, ci);
                let (l, g) = (call(f, less), call(f, greater));
                let br = f.make_inst(InstData::Brif { cond: cv, then_dest: l, else_dest: g }, &[]);
                f.append_inst(b2, br);
                new.push(b2);
                f.block_call(b2, &[])
            };
            let first = if known_ne {
                differ
            } else {
                let b1 = f.create_block();
                f.blocks[b1.index()].cold = cold;
                let (ci, cv) = make1(f, InstData::Icmp { cc: IntCC::Eq, args: [x, y] }, Type::I8);
                f.append_inst(b1, ci);
                let q = call(f, equal);
                let br = f.make_inst(InstData::Brif { cond: cv, then_dest: q, else_dest: differ }, &[]);
                f.append_inst(b1, br);
                new.insert(0, b1);
                f.block_call(b1, &[])
            };
            *edge_mut(f, pt, e as usize) = first;
            let pb = home.get_or_insert_with(|| crate::util::inst_blocks(f)).get(pt.index()).copied().unwrap_or(j);
            let at = f.layout.iter().position(|&b| b == pb).map_or(f.layout.len(), |k| k + 1);
            f.layout.splice(at..at, new);
            changed = true;
        }
        if changed {
            // The edges of the targets changed.
            has_incoming = false;
        }
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

/// Folds constant-operand instructions exposed after threading (including
/// `(a - b) <_u 1` -> `a == b`), since no `instcombine` runs after late threading.
fn fold_constants(f: &mut Function) -> bool {
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for k in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            let get = |f: &Function, v: Value| const_of(f, f.resolve(v));
            let folded = match *f.inst(i) {
                InstData::Unary { op, ty, arg } => get(f, arg).and_then(|(at, x)| Some((ty, fold::unary(op, at, ty, x)?))),
                InstData::Binary { op, args: [x, y] } => match (get(f, x), get(f, y)) {
                    (Some((ty, a)), Some((_, c))) => {
                        let rty = f.value_type(f.first_result(i));
                        if rty == ty { fold::binary(op, ty, a, c).map(|r| (ty, r)) } else { None }
                    }
                    _ => None,
                },
                InstData::Icmp { cc, args: [x, y] } => match (get(f, x), get(f, y)) {
                    (Some((ty, a)), Some((_, c))) if ty.is_int() => Some((Type::I8, fold::icmp(cc, ty, a, c) as u128)),
                    (None, Some((ty, c))) if ty.is_int() => {
                        if let Some(rw) = fold_sub_cmp_zero_one(f, cc, x, c) {
                            f.insts[i.index()] = rw;
                            changed = true;
                        }
                        None
                    }
                    (Some((ty, c)), None) if ty.is_int() => {
                        if let Some(rw) = fold_sub_cmp_zero_one(f, cc.swap(), y, c) {
                            f.insts[i.index()] = rw;
                            changed = true;
                        }
                        None
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some((ty, bits)) = folded
                && f.value_type(f.first_result(i)) == ty
                && let Some(d) = const_data(ty, bits)
            {
                f.insts[i.index()] = d;
                changed = true;
            }
        }
    }
    changed
}

/// Rewrites `(a - b) <_u 1`, `(a - b) <=_u 0`, `(a - b) == 0` to `a == b`
/// (and their duals `>=_u 1`, `>_u 0`, `!= 0` to `a != b`). Unconditionally
/// sound in modular arithmetic because `a.wrapping_sub(b) == 0 <=> a == b`.
fn fold_sub_cmp_zero_one(f: &Function, cc: IntCC, lhs: Value, k: u128) -> Option<InstData> {
    let eq_cc = match (cc, k) {
        (IntCC::Ult, 1) | (IntCC::Ule, 0) | (IntCC::Eq, 0) => IntCC::Eq,
        (IntCC::Uge, 1) | (IntCC::Ugt, 0) | (IntCC::Ne, 0) => IntCC::Ne,
        _ => return None,
    };
    let lhs = f.resolve(lhs);
    let &InstData::Binary { op: BinaryOp::Isub | BinaryOp::Bxor, args } = f.value_inst_data(lhs)? else {
        return None;
    };
    Some(InstData::Icmp { cc: eq_cc, args })
}

/// Threads edges into a pure single-`brif` block when a dominating
/// single-predecessor branch edge already establishes the condition's truth
/// value, chaining through consecutive such blocks.
pub fn fact_thread(f: &mut Function) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let nb = f.blocks.len();
    let mut test: Vec<Option<(Value, BlockCall, BlockCall)>> = vec![None; nb];
    let mut any = false;
    for &b in &f.layout {
        if b == entry || !f.block_params(b).is_empty() || f.block_insts(b).len() != 1 {
            continue;
        }
        if let InstData::Brif { cond, then_dest, else_dest } = *f.inst(f.block_insts(b)[0])
            && then_dest.block != else_dest.block
        {
            test[b.index()] = Some((f.resolve(cond), then_dest, else_dest));
            any = true;
        }
    }
    if !any {
        return false;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    // The condition known on entry to a block: it has one incoming edge, a
    // side of a `brif`.
    let mut fact: Vec<Option<(Value, bool)>> = vec![None; nb];
    for &p in &f.layout {
        let Some(t) = f.terminator(p) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { continue };
        if then_dest.block == else_dest.block {
            continue;
        }
        for (d, truth) in [(then_dest, true), (else_dest, false)] {
            if cfg.preds(d.block) == [p] {
                fact[d.block.index()] = Some((f.resolve(cond), truth));
            }
        }
    }
    let known = |p: Block, c: Value| -> Option<bool> {
        let mut d = p;
        for _ in 0..64 {
            if let Some((c2, t)) = fact[d.index()]
                && c2 == c
            {
                return Some(t);
            }
            d = dt.idom(d)?;
        }
        None
    };
    let mut edits: Vec<(Inst, usize, BlockCall)> = Vec::new();
    for &j in &f.layout {
        if test[j.index()].is_none() || !dt.is_reachable(j) {
            continue;
        }
        let mut done: SmallVec<[Block; 4]> = SmallVec::new();
        for &p in cfg.preds(j) {
            if p == j || done.contains(&p) || !dt.is_reachable(p) {
                continue;
            }
            done.push(p);
            let mut target: Option<BlockCall> = None;
            let mut cur = j;
            for _ in 0..64 {
                let Some((c, t, e)) = test[cur.index()] else { break };
                let Some(k) = known(p, c) else { break };
                let d = if k { t } else { e };
                target = Some(d);
                if !d.args.is_empty() || d.block == cur || d.block == j {
                    break;
                }
                cur = d.block;
            }
            let Some(d) = target else { continue };
            let Some(pt) = f.terminator(p) else { continue };
            for e in 0..num_edges(f, pt) {
                if edge(f, pt, e).block == j {
                    edits.push((pt, e, d));
                }
            }
        }
    }
    if edits.is_empty() {
        return false;
    }
    for (pt, e, d) in edits {
        let vals: SmallVec<[Value; 4]> = f.list(d.args).iter().copied().collect();
        let bc = f.block_call(d.block, &vals);
        *edge_mut(f, pt, e) = bc;
    }
    remove_unreachable_blocks(f);
    true
}

/// Sinks a single-use `trunc p` on block param `p` onto incoming edges when
/// every incoming arg can fold with `trunc` (constant, bitwise, or ext),
/// narrowing the param to expose constants for jump threading.
pub fn sink_param_truncs(f: &mut Function) -> bool {
    let entry = f.entry_block();
    let mut changed = false;
    let mut sc: Option<ScratchGuard<ThreadScratch>> = None;
    let mut has_incoming = false;
    let mut has_uses = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if Some(b) == entry || f.blocks[b.index()].params.is_empty() {
            continue;
        }
        for pos in 0..f.block_insts(b).len() {
            let i = f.block_insts(b)[pos];
            let InstData::Unary { op: UnaryOp::Trunc, ty, arg } = *f.inst(i) else { continue };
            let p = f.resolve(arg);
            let ValueDef::Param(pb, pi) = f.values[p.index()].def else { continue };
            if pb != b || !ty.is_int() {
                continue;
            }
            let s = sc.get_or_insert_with(take_thread_scratch);
            if !has_uses {
                use_counts_into(f, &mut s.uses);
                has_uses = true;
            }
            if s.uses[p.index()] != 1 {
                continue;
            }
            // These rewrites change edge arguments but preserve terminators and targets.
            if !has_incoming {
                incoming_edges_with_args_into(f, &mut s.incoming);
                has_incoming = true;
            }
            let edges: SmallVec<[(Inst, u32); 4]> = SmallVec::from_slice(&s.incoming[b.index()]);
            let folds = |f: &Function, a: Value| {
                iconst_of(f, a).is_some()
                    || matches!(
                        f.value_inst_data(a),
                        Some(
                            InstData::Binary { op: BinaryOp::Bor | BinaryOp::Band, .. }
                                | InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, .. }
                        )
                    )
            };
            let arg_of = |f: &Function, t: Inst, e: u32| f.resolve(f.list(edge(f, t, e as usize).args)[pi as usize]);
            if edges.is_empty() || !edges.iter().all(|&(t, e)| folds(f, arg_of(f, t, e))) {
                continue;
            }
            let np = f.append_block_param(b, ty);
            let home = inst_blocks(f);
            for &(t, e) in &edges {
                let a = arg_of(f, t, e);
                let pblk = home[t.index()];
                let (ti, tv) = make1(f, InstData::Unary { op: UnaryOp::Trunc, ty, arg: a }, ty);
                // An unwind edge needs its argument before the invoking
                // call; a normal edge may compute it after the call.
                let pos = if e == 1 && matches!(f.inst(t), InstData::Invoke { .. }) {
                    f.end_insert_pos(pblk)
                } else {
                    f.blocks[pblk.index()].insts.len() - 1
                };
                f.blocks[pblk.index()].insts.insert(pos, ti);
                append_edge_args(f, t, e as usize, &[tv]);
            }
            replace_param_use(f, b, pi, i, np, &edges);
            changed = true;
            has_uses = false;
            break;
        }
    }
    if changed {
        f.resolve_all_aliases();
    }
    changed
}

/// Sinks a single-use `icmp cc p, k` on block param `p` onto incoming edges
/// when every incoming arg is a constant or three-way `Ordering`
/// (`instcombine::ord3`), letting instcombine fold it directly.
pub fn sink_ord_compares(f: &mut Function) -> bool {
    let entry = f.entry_block();
    let mut changed = false;
    let mut sc: Option<ScratchGuard<ThreadScratch>> = None;
    let mut has_incoming = false;
    // Of the function as it was on entry: the first compare of a param
    // with a constant asks, and nothing is rewritten before one passed.
    let mut has_uses = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if Some(b) == entry || f.blocks[b.index()].params.is_empty() {
            continue;
        }
        for pos in 0..f.block_insts(b).len() {
            let i = f.block_insts(b)[pos];
            let InstData::Icmp { cc, args: [x, y] } = *f.inst(i) else { continue };
            let (x, y) = (f.resolve(x), f.resolve(y));
            let (p, cc, k) = match (iconst_of(f, x), iconst_of(f, y)) {
                (None, Some((_, k))) => (x, cc, k),
                (Some((_, k)), None) => (y, cc.swap(), k),
                _ => continue,
            };
            let ValueDef::Param(pb, pi) = f.values[p.index()].def else { continue };
            if pb != b {
                continue;
            }
            let s = sc.get_or_insert_with(take_thread_scratch);
            if !has_uses {
                use_counts_into(f, &mut s.uses);
                has_uses = true;
            }
            if s.uses[p.index()] != 1 {
                continue;
            }
            // These rewrites change edge arguments but preserve terminators and targets.
            if !has_incoming {
                incoming_edges_with_args_into(f, &mut s.incoming);
                has_incoming = true;
            }
            let edges: SmallVec<[(Inst, u32); 4]> = SmallVec::from_slice(&s.incoming[b.index()]);
            if edges.is_empty() {
                continue;
            }
            let ok = edges.iter().all(|&(t, e)| {
                let a = f.resolve(f.list(edge(f, t, e as usize).args)[pi as usize]);
                iconst_of(f, a).is_some() || crate::instcombine::ord3(f, a, 0).is_some()
            });
            if !ok {
                continue;
            }
            let np = f.append_block_param(b, Type::I8);
            let kty = f.value_type(p);
            for &(t, e) in &edges {
                let a = f.resolve(f.list(edge(f, t, e as usize).args)[pi as usize]);
                // On an unwind edge the compare must precede the call,
                // not just the predecessor's terminator.
                let pblk = f.layout.iter().copied().find(|&bb| f.terminator(bb) == Some(t)).unwrap();
                let (ki, kv) = make_const(f, kty, k).unwrap();
                let (ci, cv) = make1(f, InstData::Icmp { cc, args: [a, kv] }, Type::I8);
                let pos = if e == 1 && matches!(f.inst(t), InstData::Invoke { .. }) {
                    f.end_insert_pos(pblk)
                } else {
                    f.blocks[pblk.index()].insts.len() - 1
                };
                f.blocks[pblk.index()].insts.insert(pos, ki);
                f.blocks[pblk.index()].insts.insert(pos + 1, ci);
                append_edge_args(f, t, e as usize, &[cv]);
            }
            replace_param_use(f, b, pi, i, np, &edges);
            changed = true;
            break;
        }
    }
    if changed {
        f.resolve_all_aliases();
    }
    changed
}

/// The result of the sunk instruction now arrives as the new parameter.
fn replace_param_use(f: &mut Function, b: Block, pi: u16, i: Inst, np: Value, edges: &[(Inst, u32)]) {
    f.replace_uses(f.first_result(i), np);
    f.blocks[b.index()].insts.retain(|&x| x != i);
    let mut keep = vec![true; f.block_params(b).len()];
    keep[pi as usize] = false;
    remove_block_params(f, b, &keep, edges);
}

/// `icmp cc p, k` on a block param `p` whose every incoming argument decides
/// the compare the same way (by its constant value or its range) becomes
/// that constant: `p` is a decoded `char` or the `None` niche, and every edge
/// passes a decoded value.
pub fn fold_param_compares(f: &mut Function) -> bool {
    let entry = f.entry_block();
    let mut sc: Option<ScratchGuard<ThreadScratch>> = None;
    let mut has_incoming = false;
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let mut idx = 0;
        while idx < f.blocks[b.index()].insts.len() {
            let ins = f.blocks[b.index()].insts[idx];
            idx += 1;
            let InstData::Icmp { cc, args: [x, y] } = *f.inst(ins) else { continue };
            let (x, y) = (f.resolve(x), f.resolve(y));
            let (p, cc, k) = match (iconst_of(f, x), iconst_of(f, y)) {
                (None, Some((_, k))) => (x, cc, k),
                (Some((_, k)), None) => (y, cc.swap(), k),
                _ => continue,
            };
            let ValueDef::Param(pb, pi) = f.values[p.index()].def else { continue };
            if Some(pb) == entry {
                continue;
            }
            let ty = f.value_type(p);
            let s = sc.get_or_insert_with(take_thread_scratch);
            if !has_incoming {
                incoming_edges_with_args_into(f, &mut s.incoming);
                has_incoming = true;
            }
            let inc = &s.incoming;
            let mut res: Option<bool> = None;
            let mut ok = !inc[pb.index()].is_empty();
            for &(t, e) in &inc[pb.index()] {
                let a = f.resolve(f.list(edge(f, t, e as usize).args)[pi as usize]);
                let r = match iconst_of(f, a) {
                    Some((_, c)) => Some(fold::icmp(cc, ty, c, k)),
                    None => icmp_by_bits(f, pb, &[], &[], a, cc, (ty, k)),
                };
                match (r, res) {
                    (Some(r), None) => res = Some(r),
                    (Some(r), Some(q)) if r == q => {}
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            let (true, Some(r)) = (ok, res) else { continue };
            let Some((ci, cv)) = make_const(f, Type::I8, r as u128) else { continue };
            let old = f.first_result(ins);
            f.blocks[b.index()].insts[idx - 1] = ci;
            f.replace_uses(old, cv);
            changed = true;
        }
    }
    if changed {
        f.resolve_all_aliases();
    }
    changed
}

/// The values of `x` for which `icmp cc x, k` is `want`, as an interval
/// `[lo, hi]` in the signed or unsigned order (`signed`), if it is one.
fn cc_range(cc: IntCC, k: u128, ty: Type, want: bool) -> Option<(bool, u128, u128)> {
    let cc = if want { cc } else { cc.inverse() };
    let umax = mask(ty, u128::MAX);
    let (smin, smax) = (fold::signed_min_bits(ty), fold::signed_max_bits(ty));
    Some(match cc {
        IntCC::Uge => (false, k, umax),
        IntCC::Ugt if k < umax => (false, k + 1, umax),
        IntCC::Ule => (false, 0, k),
        IntCC::Ult if k > 0 => (false, 0, k - 1),
        IntCC::Sge => (true, k, smax),
        IntCC::Sgt if k != smax => (true, mask(ty, k.wrapping_add(1)), smax),
        IntCC::Sle => (true, smin, k),
        IntCC::Slt if k != smin => (true, smin, mask(ty, k.wrapping_sub(1))),
        IntCC::Eq => (false, k, k),
        // All but an end of the range (a niche: `Option<char>`'s `None`).
        IntCC::Ne if k == umax => (false, 0, umax - 1),
        IntCC::Ne if k == 0 => (false, 1, umax),
        _ => return None,
    })
}

/// Merges consecutive range checks on the same value with a shared failure
/// target into a single unsigned range test `(x - lo) ule (hi - lo)`.
pub fn merge_range_checks(f: &mut Function) -> bool {
    // A merged test can merge with the one above it: a few rounds.
    let mut changed = false;
    for _ in 0..4 {
        if !merge_range_checks_once(f) {
            break;
        }
        changed = true;
    }
    changed
}

/// True if `n` is known to satisfy `0 <=u n <=u signed_max_bits(bound_ty)` on
/// entry to block `at`, either statically (`umax_of`) or from a dominating
/// branch edge.
fn nonneg_at(
    f: &Function,
    cfg: &forge_ir::analysis::Cfg,
    dt: &forge_ir::analysis::DomTree,
    at: Block,
    n: Value,
    bound_ty: Type,
) -> bool {
    let n = f.resolve(n);
    let ty = f.value_type(n);
    if !ty.is_int() {
        return false;
    }
    let lim = fold::signed_max_bits(bound_ty);
    if crate::instcombine::umax_of(f, n, 0) <= lim {
        return true;
    }
    let same_ty = ty == bound_ty;
    let neg1 = mask(ty, u128::MAX);
    let mut cur = at;
    for _ in 0..64 {
        let Some(p) = dt.idom(cur) else { break };
        if cfg.preds(cur) == [p]
            && let Some(t) = f.terminator(p)
            && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t)
            && then_dest.block != else_dest.block
            && let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(f.resolve(cond))
        {
            let cc = if then_dest.block == cur { cc } else { cc.inverse() };
            let (x, y) = (f.resolve(x), f.resolve(y));
            let proves = |lhs: Value, c: IntCC, rhs: Value| -> bool {
                if lhs != n {
                    return false;
                }
                match c {
                    IntCC::Sge if same_ty => iconst_of(f, rhs).is_some_and(|(_, k)| sext(ty, k) >= 0)
                        || crate::instcombine::is_nonnegative(f, rhs),
                    IntCC::Sgt if same_ty => iconst_of(f, rhs).is_some_and(|(_, k)| k == neg1 || sext(ty, k) >= 0)
                        || crate::instcombine::is_nonnegative(f, rhs),
                    IntCC::Eq => iconst_of(f, rhs).is_some_and(|(_, k)| k <= lim)
                        || crate::instcombine::umax_of(f, rhs, 0) <= lim,
                    IntCC::Ule => iconst_of(f, rhs).is_some_and(|(_, k)| k <= lim)
                        || crate::instcombine::umax_of(f, rhs, 0) <= lim,
                    IntCC::Ult => iconst_of(f, rhs).is_some_and(|(_, k)| k <= lim.saturating_add(1))
                        || crate::instcombine::umax_of(f, rhs, 0) <= lim.saturating_add(1),
                    _ => false,
                }
            };
            if proves(x, cc, y) || proves(y, cc.swap(), x) {
                return true;
            }
        }
        cur = p;
    }
    false
}

fn merge_range_checks_once(f: &mut Function) -> bool {
    let test = |f: &Function, c: Value| -> Option<(Value, IntCC, u128)> {
        let &InstData::Icmp { cc, args: [a, b] } = f.value_inst_data(c)? else { return None };
        match (iconst_of(f, a), iconst_of(f, b)) {
            (None, Some((_, k))) => Some((f.resolve(a), cc, k)),
            (Some((_, k)), None) => Some((f.resolve(b), cc.swap(), k)),
            _ => None,
        }
    };
    let mut changed = false;
    // Both analyses describe the original graph. Initialize each at its first
    // qualifying pair, before the first edit, and reuse it for the round.
    let mut ana = None;
    let mut dead: Vec<Block> = Vec::new();
    // Replaced conditions, with the block that tested them.
    let mut stale: Vec<(Block, Value)> = Vec::new();
    // Values used outside the block that defines them.
    let mut outside = None;
    for bi in 0..f.layout.len() {
        let a = f.layout[bi];
        if dead.contains(&a) {
            continue;
        }
        let Some(ta) = f.terminator(a) else { continue };
        let InstData::Brif { cond: ca, then_dest: at, else_dest: ae } = *f.inst(ta) else { continue };
        let Some(&InstData::Icmp { cc: raw_cca, args: raw_args_a }) = f.value_inst_data(f.resolve(ca)) else { continue };
        let ty_a = f.value_type(raw_args_a[0]);
        if !ty_a.is_int() || ty_a.bits() > 64 {
            continue;
        }
        let const_a = test(f, ca);
        for (to_b, fail_a, b_on_true) in [(at, ae, true), (ae, at, false)] {
            let b = to_b.block;
            if b == a || !to_b.args.is_empty() || dead.contains(&b) || !f.block_params(b).is_empty() {
                continue;
            }
            let ins = f.block_insts(b);
            let Some(&tb) = ins.last() else { continue };
            let InstData::Brif { cond: cb, then_dest: bt, else_dest: be } = *f.inst(tb) else { continue };
            let Some(&InstData::Icmp { cc: raw_ccb, args: raw_args_b }) = f.value_inst_data(f.resolve(cb)) else { continue };
            let ty_b = f.value_type(raw_args_b[0]);
            if !ty_b.is_int() || ty_b.bits() > 64 {
                continue;
            }
            let const_b = test(f, cb);
            let same_const_var = ty_b == ty_a
                && match (const_a, const_b) {
                    (Some((xa, _, _)), Some((xb, _, _))) => xa == xb,
                    _ => false,
                };
            // Quick syntactic filter before computing CFG/DomTree.
            if !same_const_var {
                let cca_eff = if b_on_true { raw_cca } else { raw_cca.inverse() };
                let has_dyn_pair = [true, false].into_iter().any(|ok_on_true| {
                    let ccb_eff = if ok_on_true { raw_ccb } else { raw_ccb.inverse() };
                    crate::instcombine::match_nonneg_upper_check(f, cca_eff, raw_args_a, ccb_eff, raw_args_b, false).is_some()
                });
                if !has_dyn_pair {
                    continue;
                }
                // For dynamic non-negative range checks, allow a few pure cheap
                // helper ops in `b` (e.g. `sext`/`uext` casting `nr: i32` to `usize`,
                // or cheap address/offset arithmetic) that hoist cleanly into `a`.
                let mut pure_ops = 0usize;
                let ok_body = ins.iter().all(|&i| {
                    i == tb
                        || match *f.inst(i) {
                            InstData::Iconst { .. } | InstData::Icmp { .. } => true,
                            InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc | UnaryOp::NonNull, .. }
                            | InstData::Binary {
                                op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr,
                                ..
                            } => {
                                pure_ops += 1;
                                pure_ops <= 4
                            }
                            _ => false,
                        }
                });
                if !ok_body {
                    continue;
                }
            } else if !ins.iter().all(|&i| i == tb || matches!(f.inst(i), InstData::Iconst { .. } | InstData::Icmp { .. })) {
                continue;
            }
            let ana_ref = ana.get_or_insert_with(|| crate::util::analyses_dom(f));
            if ana_ref.cfg.preds(b) != [a] {
                continue;
            }
            let local: SmallVec<[Value; 4]> = ins.iter().flat_map(|&i| f.inst_results(i)).collect();
            for (ok, fail_b, ok_on_true) in [(bt, be, true), (be, bt, false)] {
                let same_fail = fail_b.block == fail_a.block && f.list(fail_b.args) == f.list(fail_a.args);
                if !same_fail {
                    continue;
                }
                // Non-constant signed two-sided range check:
                // `(x >=s 0) && (x <s/<=s/<u/<=u N)` (incl. widened `sext`/`uext`)
                // with `N <= signed_max(bound_ty)` -> `x ult N` (or `ule`).
                if !same_const_var {
                    let cca_eff = if b_on_true { raw_cca } else { raw_cca.inverse() };
                    let ccb_eff = if ok_on_true { raw_ccb } else { raw_ccb.inverse() };
                    let Some(m) =
                        crate::instcombine::match_nonneg_upper_check(f, cca_eff, raw_args_a, ccb_eff, raw_args_b, false)
                    else {
                        continue;
                    };
                    let cb_r = f.resolve(cb);
                    let cb_inst = f.value_inst(cb_r).filter(|ci| ins.contains(ci));
                    // Only `cb_inst` is dropped; every other instruction in `b`
                    // (pure casts/consts/arithmetic) is hoisted verbatim to `a`,
                    // preserving SSA dominance for all uses in `ok` and beyond.
                    if let Some(ci) = cb_inst {
                        if m.x == cb_r
                            || m.n == cb_r
                            || f.list(ok.args).iter().any(|v| f.resolve(*v) == cb_r)
                            || f.list(fail_b.args).iter().any(|v| f.resolve(*v) == cb_r)
                        {
                            continue;
                        }
                        let mut used_in_b = false;
                        for &i in ins {
                            if i != tb && i != ci {
                                f.for_each_arg(i, |v| used_in_b |= f.resolve(v) == cb_r);
                            }
                        }
                        if used_in_b {
                            continue;
                        }
                        let used = outside.get_or_insert_with(|| used_outside(f).set);
                        if used.contains(cb_r.index()) {
                            continue;
                        }
                    }
                    if !nonneg_at(f, &ana_ref.cfg, ana_ref.dt(), a, m.n, m.bound_ty) {
                        continue;
                    }
                    let hoist: SmallVec<[Inst; 6]> = ins
                        .iter()
                        .copied()
                        .filter(|&i| i != tb && Some(i) != cb_inst)
                        .collect();
                    let pos = f.blocks[a.index()].insts.len() - 1;
                    let (qi, qv) = make1(f, InstData::Icmp { cc: m.combined, args: [m.x, m.n] }, Type::I8);
                    for (k, hi) in hoist.iter().copied().enumerate() {
                        f.blocks[a.index()].insts.insert(pos + k, hi);
                    }
                    f.blocks[a.index()].insts.insert(pos + hoist.len(), qi);
                    if !hoist.is_empty() {
                        f.blocks[b.index()].insts.retain(|i| !hoist.contains(i));
                    }
                    let okv: SmallVec<[Value; 4]> = f.list(ok.args).iter().copied().collect();
                    let failv: SmallVec<[Value; 4]> = f.list(fail_a.args).iter().copied().collect();
                    let okc = f.block_call(ok.block, &okv);
                    let failc = f.block_call(fail_a.block, &failv);
                    f.insts[ta.index()] = InstData::Brif { cond: qv, then_dest: okc, else_dest: failc };
                    stale.push((a, f.resolve(ca)));
                    dead.push(b);
                    changed = true;
                    break;
                }
                if f.list(ok.args).iter().any(|v| local.contains(&f.resolve(*v))) {
                    continue;
                }
                let (Some((x, cca, ka)), Some((_, ccb, kb))) = (const_a, const_b) else { continue };
                let ty = ty_a;
                // Any value of b other than the branch must be unused elsewhere.
                let Some((sb, lb, hb)) = cc_range(ccb, kb, ty, ok_on_true) else { continue };
                let (sa, la, ha) = match cc_range(cca, ka, ty, b_on_true) {
                    Some(r) => r,
                    // b accepts one value and a lets it through (`x != '\''`
                    // then `x == '='`): a adds nothing.
                    None if lb == hb && fold::icmp(cca, ty, lb, ka) == b_on_true => (sb, lb, hb),
                    None => continue,
                };
                if sa != sb {
                    continue;
                }
                let key = |v: u128| if sa { v ^ fold::signed_min_bits(ty) } else { v };
                let (lo, hi) = if key(la) >= key(lb) { (la, None) } else { (lb, None::<()>) };
                let hi_v = if key(ha) <= key(hb) { ha } else { hb };
                let _ = hi;
                if key(lo) > key(hi_v) {
                    continue;
                }
                let used = outside.get_or_insert_with(|| used_outside(f).set);
                if local.iter().any(|v| used.contains(v.index())) {
                    continue;
                }
                let span = mask(ty, hi_v.wrapping_sub(lo));
                // Rewrite a's branch: d = x - lo; brif (d ule span), ok, fail
                // (x == lo for a single value, or x ule span directly when lo == 0).
                let pos = f.blocks[a.index()].insts.len() - 1;
                let qv = if span == 0 {
                    let (ki, kv) = make_const(f, ty, lo).unwrap();
                    let (qi, qv) = make1(f, InstData::Icmp { cc: IntCC::Eq, args: [x, kv] }, Type::I8);
                    for (k, i) in [ki, qi].into_iter().enumerate() {
                        f.blocks[a.index()].insts.insert(pos + k, i);
                    }
                    qv
                } else if lo == 0 {
                    let (si, sv) = make_const(f, ty, span).unwrap();
                    let (qi, qv) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [x, sv] }, Type::I8);
                    for (k, i) in [si, qi].into_iter().enumerate() {
                        f.blocks[a.index()].insts.insert(pos + k, i);
                    }
                    qv
                } else {
                    let (ki, kv) = make_const(f, ty, lo).unwrap();
                    let (di, dv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [x, kv] }, ty);
                    let (si, sv) = make_const(f, ty, span).unwrap();
                    let (qi, qv) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [dv, sv] }, Type::I8);
                    for (k, i) in [ki, di, si, qi].into_iter().enumerate() {
                        f.blocks[a.index()].insts.insert(pos + k, i);
                    }
                    qv
                };
                let okv: SmallVec<[Value; 4]> = f.list(ok.args).iter().copied().collect();
                let failv: SmallVec<[Value; 4]> = f.list(fail_a.args).iter().copied().collect();
                let okc = f.block_call(ok.block, &okv);
                let failc = f.block_call(fail_a.block, &failv);
                f.insts[ta.index()] = InstData::Brif { cond: qv, then_dest: okc, else_dest: failc };
                stale.push((a, f.resolve(ca)));
                dead.push(b);
                changed = true;
                break;
            }
            if changed && dead.last() == Some(&b) {
                break;
            }
        }
    }
    if changed {
        remove_unreachable_blocks(f);
        // The old compares are usually dead now.
        let uses = use_counts(f);
        for (a, c) in stale {
            if uses[c.index()] == 0
                && let Some(i) = f.value_inst(c)
            {
                f.blocks[a.index()].insts.retain(|&x| x != i);
            }
        }
    }
    changed
}

/// The values `[lo, hi]` (unsigned, `hi < 64`) of `x` for which `cond` is
/// true: `x == k`, `x ule k`, `x ult k`, `(x - lo) ule span`.
fn small_set(f: &Function, cond: Value) -> Option<(Value, u128, u128)> {
    let &InstData::Icmp { cc, args: [a, b] } = f.value_inst_data(cond)? else { return None };
    let (_, k) = iconst_of(f, b)?;
    let a = f.resolve(a);
    let ty = f.value_type(a);
    if !ty.is_int() || ty.bits() > 64 {
        return None;
    }
    let (x, lo, hi) = match cc {
        IntCC::Eq => (a, k, k),
        IntCC::Ule | IntCC::Ult => {
            let hi = if cc == IntCC::Ule { k } else { k.checked_sub(1)? };
            match f.value_inst_data(a) {
                Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, d] }) if iconst_of(f, d).is_some() => {
                    let lo = mask(ty, iconst_of(f, d)?.1.wrapping_neg());
                    (f.resolve(x), lo, lo.checked_add(hi)?)
                }
                Some(&InstData::Binary { op: BinaryOp::Isub, args: [x, d] }) if iconst_of(f, d).is_some() => {
                    let lo = iconst_of(f, d)?.1;
                    (f.resolve(x), lo, lo.checked_add(hi)?)
                }
                _ => (a, 0, hi),
            }
        }
        _ => return None,
    };
    (hi < 64 && lo <= hi && iconst_of(f, x).is_none()).then_some((x, lo, hi))
}

/// Folds a chain of small-constant (`< 64`) membership checks sharing a hit
/// target into a range guard `x ule top` followed by a bitmask test.
pub fn bit_tests(f: &mut Function) -> bool {
    let mut ana = None;
    // Of the function as it was on entry: the first chain link asks, and
    // nothing is rewritten before a chain has a link.
    let mut uo: Option<UsedOutside> = None;
    let mut dead = BitSet::new(f.blocks.len());
    let mut changed = false;
    for a in f.layout.clone() {
        if dead.contains(a.index()) {
            continue;
        }
        let Some(ta) = f.terminator(a) else { continue };
        let InstData::Brif { cond, then_dest: hit, else_dest: mut miss } = *f.inst(ta) else { continue };
        let Some((x, lo, hi)) = small_set(f, cond) else { continue };
        let mut set: u64 = (u64::MAX >> (63 - (hi - lo) as u32)) << lo;
        let mut chain: SmallVec<[Block; 4]> = SmallVec::new();
        let mut cur = a;
        loop {
            let b = miss.block;
            if b == a || chain.contains(&b) || !miss.args.is_empty() || !f.block_params(b).is_empty() {
                break;
            }
            let ins = f.block_insts(b);
            let Some(&tb) = ins.last() else { break };
            let InstData::Brif { cond: cb, then_dest: bh, else_dest: bm } = *f.inst(tb) else { break };
            let Some((xb, lb, hb)) = small_set(f, cb) else { break };
            if xb != x || bh.block != hit.block || f.list(bh.args) != f.list(hit.args) {
                break;
            }
            if ana.get_or_insert_with(|| crate::util::analyses(f)).cfg.preds(b) != [cur] {
                break;
            }
            let used_outside = &uo.get_or_insert_with(|| used_outside(f)).set;
            let pure = ins.iter().all(|&i| {
                i == tb
                    || (f.inst(i).is_pure()
                        && matches!(f.inst(i), InstData::Iconst { .. } | InstData::Icmp { .. } | InstData::Binary { .. })
                        && f.inst_results(i).all(|v| !used_outside.contains(v.index())))
            });
            if !pure {
                break;
            }
            set |= (u64::MAX >> (63 - (hb - lb) as u32)) << lb;
            chain.push(b);
            cur = b;
            miss = bm;
        }
        if chain.is_empty() || set.count_ones() < 3 {
            continue;
        }
        // The final miss edge must not use values of the dropped blocks.
        let missv: SmallVec<[Value; 4]> = f.list(miss.args).iter().map(|&v| f.resolve(v)).collect();
        let home = &uo.as_ref().expect("a chain link asked").home;
        if missv.iter().any(|&v| f.value_inst(v).is_some_and(|d| chain.contains(&home[d.index()]))) {
            continue;
        }
        let ty = f.value_type(x);
        let top = 63 - set.leading_zeros() as u128;
        let hitv: SmallVec<[Value; 4]> = f.list(hit.args).iter().copied().collect();
        // a: brif (x ule top), t, miss
        let (ki, kv) = make_const(f, ty, top).unwrap();
        let (qi, qv) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [x, kv] }, Type::I8);
        let pos = f.blocks[a.index()].insts.len() - 1;
        f.blocks[a.index()].insts.insert(pos, ki);
        f.blocks[a.index()].insts.insert(pos + 1, qi);
        let t = f.create_block();
        let tc = f.block_call(t, &[]);
        let mc = f.block_call(miss.block, &missv);
        f.insts[ta.index()] = InstData::Brif { cond: qv, then_dest: tc, else_dest: mc };
        // t: brif ((set >> x) & 1), hit, miss
        let x64 = if ty == Type::I64 {
            x
        } else {
            let (i, v) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg: x }, Type::I64);
            f.append_inst(t, i);
            v
        };
        let (si, sv) = make_const(f, Type::I64, set as u128).unwrap();
        let (hi_, hv) = make1(f, InstData::Binary { op: BinaryOp::Ushr, args: [sv, x64] }, Type::I64);
        let (oi, ov) = make_const(f, Type::I64, 1).unwrap();
        let (bi, bv) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [hv, ov] }, Type::I64);
        for i in [si, hi_, oi, bi] {
            f.append_inst(t, i);
        }
        let hc = f.block_call(hit.block, &hitv);
        let mc2 = f.block_call(miss.block, &missv);
        let br = f.make_inst(InstData::Brif { cond: bv, then_dest: hc, else_dest: mc2 }, &[]);
        f.append_inst(t, br);
        let at = f.layout.iter().position(|&b| b == a).unwrap();
        f.layout.insert(at + 1, t);
        for &c in &chain {
            dead.insert(c.index());
        }
        changed = true;
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

/// [`inst_blocks`], and the values used outside the block that defines
/// them. Walks every operand: computed when a candidate first asks.
struct UsedOutside {
    home: Vec<Block>,
    set: BitSet,
}

fn used_outside(f: &Function) -> UsedOutside {
    let mut set = BitSet::new(f.values.len());
    let home = inst_blocks(f);
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                if f.value_inst(v).is_some_and(|d| home[d.index()] != b) {
                    set.insert(v.index());
                }
            });
        }
    }
    UsedOutside { home, set }
}

const UNUSED_BLOCK: u32 = u32::MAX;

/// Moves constants (`iconst`, `symbol_addr`) used in exactly one other
/// block to the start of that block.
fn sink_constants(f: &mut Function, use_block: &mut Vec<u32>) {
    // Per value: the one block using it, `MANY` for several, `UNUSED_BLOCK`.
    const MANY: u32 = u32::MAX - 1;
    let resolved = crate::util::pipe_operands_resolved(f);
    use_block.clear();
    use_block.resize(f.values.len(), UNUSED_BLOCK);
    let mut consts: SmallVec<[(Block, Inst); 16]> = SmallVec::new();
    macro_rules! mark_val {
        ($v:expr, $b:expr) => {{
            let v = if resolved { $v } else { f.resolve($v) };
            let u = &mut use_block[v.index()];
            if *u == UNUSED_BLOCK {
                *u = $b.0;
            } else if *u != $b.0 {
                *u = MANY;
            }
        }};
    }
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Iconst { .. } | InstData::SymbolAddr { .. } => {
                    consts.push((b, i));
                }
                InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::StackAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::Trap { .. }
                | InstData::LandingPad
                | InstData::VariadicStart
                | InstData::Fence { .. } => {}
                InstData::Unary { arg, .. }
                | InstData::Load { addr: arg, .. }
                | InstData::AtomicLoad { addr: arg, .. }
                | InstData::Splat { arg, .. } => mark_val!(arg, b),
                InstData::Binary { args: [a, b2], .. }
                | InstData::Icmp { args: [a, b2], .. }
                | InstData::Fcmp { args: [a, b2], .. }
                | InstData::Overflow { args: [a, b2], .. }
                | InstData::Store { value: a, addr: b2, .. }
                | InstData::AtomicStore { value: a, addr: b2, .. } => {
                    mark_val!(a, b);
                    mark_val!(b2, b);
                }
                InstData::Select { cond, args: [a, b2] } => {
                    mark_val!(cond, b);
                    mark_val!(a, b);
                    mark_val!(b2, b);
                }
                InstData::Call { args, .. } | InstData::Return { args } => {
                    for &v in f.list(args) {
                        mark_val!(v, b);
                    }
                }
                InstData::Jump { dest } => {
                    for &v in f.list(dest.args) {
                        mark_val!(v, b);
                    }
                }
                InstData::Brif { cond, then_dest, else_dest } => {
                    mark_val!(cond, b);
                    for &v in f.list(then_dest.args) {
                        mark_val!(v, b);
                    }
                    for &v in f.list(else_dest.args) {
                        mark_val!(v, b);
                    }
                }
                _ => {
                    f.for_each_arg(i, |v| {
                        mark_val!(v, b);
                    });
                }
            }
        }
    }
    let mut moves: SmallVec<[(Block, Inst, Block); 8]> = SmallVec::new();
    for (b, i) in consts {
        let r = f.first_result(i);
        let u = use_block[r.index()];
        if u != UNUSED_BLOCK && u != MANY && u != b.0 {
            moves.push((b, i, Block(u)));
        }
    }
    for (b, i, u) in moves {
        f.blocks[b.index()].insts.retain(|&x| x != i);
        f.blocks[u.index()].insts.insert(0, i);
    }
}

/// Threads edges through a parameterless single-`brif` (plus optional local
/// `icmp`/consts) block using dominating branch and switch facts (equalities,
/// inequalities, range bounds, and repeated condition tests). Local defs must
/// not escape or be forwarded as edge args.
pub fn eq_thread(f: &mut Function) -> bool {
    // Moving operand-free constants leaves the use blocks of every value unchanged.
    let mut use_block = THREAD_SCRATCH.try_with(|s| std::mem::take(&mut s.borrow_mut().use_block)).unwrap_or_default();
    sink_constants(f, &mut use_block);
    let nb = f.blocks.len();
    let entry = f.entry_block();
    // Qualifying blocks: no params; only an optional `icmp` (and constants)
    // feeding `brif cond`, nothing defined here used elsewhere.
    // Check before building DomTree: most functions have no qualifying block.
    let mut q: Vec<Option<(Value, EdgeTest, BlockCall, BlockCall)>> = Vec::new();
    for &b in &f.layout {
        if Some(b) == entry || !f.block_params(b).is_empty() {
            continue;
        }
        let ins = f.block_insts(b);
        let Some(&t) = ins.last() else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { continue };
        if then_dest.block == else_dest.block {
            continue;
        }
        let cond = f.resolve(cond);
        let defined_here = |v: Value| f.value_inst(f.resolve(v)).is_some_and(|i| ins.contains(&i));
        let ci = f.value_inst(cond).filter(|i| ins.contains(i));
        if !ins.iter().all(|&i| i == t || Some(i) == ci || matches!(f.inst(i), InstData::Iconst { .. })) {
            continue;
        }
        let test = if let Some(i) = f.value_inst(cond)
            && let InstData::Icmp { cc, args: [a, c] } = *f.inst(i)
        {
            if !matches!(cc, IntCC::Eq | IntCC::Ne) && ci.is_some() {
                continue;
            }
            let (a, c) = (f.resolve(a), f.resolve(c));
            let test = EdgeTest::compare(f, cc, a, c);
            match test {
                EdgeTest::Constant(_, x, _) if defined_here(x) => continue,
                EdgeTest::Pair(_, x, y) if defined_here(x) || defined_here(y) => continue,
                _ => test,
            }
        } else if ci.is_some() {
            continue;
        } else {
            EdgeTest::Constant(IntCC::Ne, cond, 0)
        };
        // Definitions in this block must be local to the test. In particular,
        // bypassing the block cannot forward its own results as edge arguments.
        if f.list(then_dest.args).iter().chain(f.list(else_dest.args)).any(|&v| defined_here(v)) {
            continue;
        }
        if ins.iter().any(|&i| f.inst_results(i).any(|v| {
            let u = use_block[v.index()];
            u != UNUSED_BLOCK && u != b.0
        })) {
            continue;
        }
        if q.is_empty() {
            q.resize(nb, None);
        }
        q[b.index()] = Some((cond, test, then_dest, else_dest));
    }
    if use_block.capacity() <= 1 << 16 {
        let _ = THREAD_SCRATCH.try_with(|s| s.borrow_mut().use_block = use_block);
    }
    if q.is_empty() {
        return false;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    #[derive(Clone, Copy)]
    enum DomFact {
        Brif(Value, bool),
        EqConst(Value, u128),
    }
    // Branch or switch fact established on entry to each single-pred block.
    let mut fact: Vec<Option<DomFact>> = vec![None; nb];
    for &b in &f.layout {
        let [p] = cfg.preds(b) else { continue };
        let Some(t) = f.terminator(*p) else { continue };
        match *f.inst(t) {
            InstData::Brif { cond, then_dest, else_dest } if then_dest.block != else_dest.block => {
                fact[b.index()] = Some(DomFact::Brif(f.resolve(cond), then_dest.block == b));
            }
            InstData::Switch { arg, table } => {
                let sw = &f.switches[table.index()];
                if sw.default.block != b {
                    let mut hits = sw.cases.iter().filter(|(_, bc)| bc.block == b);
                    if let Some(&(k, _)) = hits.next() && hits.next().is_none() {
                        fact[b.index()] = Some(DomFact::EqConst(f.resolve(arg), mask(f.value_type(arg), k as u128)));
                    }
                }
            }
            _ => {}
        }
    }
    let eval_edge_fact = |pt: Inst, e: usize, cond: Value, test: EdgeTest| -> Option<bool> {
        match *f.inst(pt) {
            InstData::Brif { cond: guard, .. } => {
                let truth = e == 0;
                let guard = f.resolve(guard);
                if guard == cond {
                    return Some(truth);
                }
                test.under(f, guard, truth)
            }
            InstData::Switch { arg, table } => {
                let sw = &f.switches[table.index()];
                let &(k, _) = sw.cases.get(e)?;
                let arg = f.resolve(arg);
                test.under_eq_const(f, arg, mask(f.value_type(arg), k as u128))
            }
            _ => None,
        }
    };
    let eval_dom_facts = |p: Block, cond: Value, test: EdgeTest| -> Option<bool> {
        let mut d = Some(p);
        let mut n = 0;
        while let Some(cur) = d {
            if let Some(df) = fact[cur.index()] {
                let r = match df {
                    DomFact::Brif(guard, truth) => {
                        if guard == cond { Some(truth) } else { test.under(f, guard, truth) }
                    }
                    DomFact::EqConst(v, k) => test.under_eq_const(f, v, k),
                };
                if r.is_some() {
                    return r;
                }
            }
            n += 1;
            if n > 64 {
                return None;
            }
            d = dt.idom(cur);
        }
        None
    };
    let mut edits: Vec<(Inst, usize, BlockCall)> = Vec::new();
    for &b in &f.layout {
        if q[b.index()].is_none() || !dt.is_reachable(b) {
            continue;
        }
        let mut seen_preds: SmallVec<[Block; 4]> = SmallVec::new();
        for &p in cfg.preds(b) {
            if p == b || !dt.is_reachable(p) || seen_preds.contains(&p) {
                continue;
            }
            seen_preds.push(p);
            let Some(pt) = f.terminator(p) else { continue };
            for e in 0..num_edges(f, pt) {
                if e == 1 && matches!(f.inst(pt), InstData::Invoke { .. }) {
                    continue;
                }
                let bc = edge(f, pt, e);
                if bc.block != b || !bc.args.is_empty() {
                    continue;
                }
                let (cond0, test0, t0, e0) = q[b.index()].unwrap();
                let Some(mut outcome) = eval_edge_fact(pt, e, cond0, test0).or_else(|| eval_dom_facts(p, cond0, test0)) else {
                    continue;
                };
                let mut dest = if outcome { t0 } else { e0 };
                let mut cur = b;
                let mut steps = 1;
                while dest.args.is_empty() && dest.block != b && dest.block != cur && steps < 64 {
                    let Some((cond_n, test_n, tn, en)) = q[dest.block.index()] else { break };
                    let Some(next_out) = eval_edge_fact(pt, e, cond_n, test_n).or_else(|| eval_dom_facts(p, cond_n, test_n)) else {
                        break;
                    };
                    cur = dest.block;
                    outcome = next_out;
                    dest = if outcome { tn } else { en };
                    steps += 1;
                }
                edits.push((pt, e, dest));
            }
        }
    }
    if edits.is_empty() {
        return false;
    }
    for (pt, e, dest) in edits {
        let vals: SmallVec<[Value; 4]> = f.list(dest.args).iter().copied().collect();
        let bc = f.block_call(dest.block, &vals);
        *edge_mut(f, pt, e) = bc;
    }
    remove_unreachable_blocks(f);
    true
}

/// Duplicates a single-instruction `brif param` block into jumping predecessors
/// when its params do not escape, letting predecessors branch directly.
pub fn branch_tail_dup(f: &mut Function) -> bool {
    let entry = f.entry_block();
    let mut changed = false;
    let mut cands: SmallVec<[Block; 8]> = SmallVec::new();
    for &b in &f.layout {
        if Some(b) == entry {
            continue;
        }
        let insts = f.block_insts(b);
        if let [t] = insts
            && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(*t)
            && f.block_params(b).contains(&cond)
            && then_dest.block != b
            && else_dest.block != b
        {
            cands.push(b);
        }
    }
    if cands.is_empty() {
        return false;
    }
    // B's params must not be used outside B's own branch.
    let mut owner: rustc_hash::FxHashMap<Value, Block> = rustc_hash::FxHashMap::default();
    for &b in &cands {
        for &p in f.block_params(b) {
            owner.insert(p, b);
        }
    }
    let mut bad = BitSet::new(f.blocks.len());
    for &blk in &f.layout {
        for &i in f.block_insts(blk) {
            f.for_each_arg(i, |v| {
                if let Some(&o) = owner.get(&f.resolve(v))
                    && o != blk
                {
                    bad.insert(o.index());
                }
            });
        }
    }
    let mut is_cand = BitSet::new(f.blocks.len());
    for &b in &cands {
        if !bad.contains(b.index()) {
            is_cand.insert(b.index());
        }
    }
    let layout = f.layout.clone();
    for p in layout {
        let Some(term) = f.terminator(p) else { continue };
        let InstData::Jump { dest } = *f.inst(term) else { continue };
        let b = dest.block;
        if b == p || !is_cand.contains(b.index()) {
            continue;
        }
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(f.terminator(b).unwrap()) else { continue };
        let params: SmallVec<[Value; 4]> = f.block_params(b).iter().copied().collect();
        let incoming: SmallVec<[Value; 4]> = f.list(dest.args).iter().copied().collect();
        let map = |v: Value| params.iter().position(|&q| q == v).map_or(v, |k| incoming[k]);
        let c = map(cond);
        let ta: SmallVec<[Value; 4]> = f.list(then_dest.args).iter().map(|&v| map(v)).collect();
        let ea: SmallVec<[Value; 4]> = f.list(else_dest.args).iter().map(|&v| map(v)).collect();
        let t = f.block_call(then_dest.block, &ta);
        let e = f.block_call(else_dest.block, &ea);
        *f.inst_mut(term) = InstData::Brif { cond: c, then_dest: t, else_dest: e };
        changed = true;
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

const MAX_ROUNDS: usize = 32;
const MAX_BODY: usize = 4;

pub fn jump_thread(f: &mut Function) -> bool {
    // Candidates need params and a conditional terminator.
    let entry = f.entry_block();
    let any = f.layout.iter().any(|&b| {
        Some(b) != entry
            && !f.blocks[b.index()].params.is_empty()
            && f.block_insts(b).len() <= MAX_BODY + 1
            && f.terminator(b).is_some_and(|t| matches!(f.inst(t), InstData::Brif { .. } | InstData::Switch { .. }))
    });
    if !any {
        return false;
    }
    let mut changed = false;
    let mut skip = BitSet::new(f.blocks.len());
    let mut analyses: Option<std::rc::Rc<crate::util::Analyses>> = None;
    let mut incoming = THREAD_SCRATCH.try_with(|s| std::mem::take(&mut s.borrow_mut().incoming)).unwrap_or_default();
    let mut incoming_valid = false;
    for _ in 0..MAX_ROUNDS {
        match thread_one(f, &mut skip, &mut analyses, &mut incoming, &mut incoming_valid) {
            Some(true) => changed = true,
            Some(false) => continue,
            None => break,
        }
    }
    if incoming.capacity() <= 1 << 16 {
        let _ = THREAD_SCRATCH.try_with(|s| s.borrow_mut().incoming = incoming);
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

/// Evaluates `v` at the end of `b` given the incoming `args` for its params.
fn eval(f: &Function, b: Block, body: &[Inst], v: Value, args: &[Value], depth: u32) -> Option<(Type, u128)> {
    let v = f.resolve(v);
    if depth > 8 {
        return None;
    }
    match f.values[v.index()].def {
        ValueDef::Param(pb, i) if pb == b => const_of(f, f.resolve(*args.get(i as usize)?)),
        ValueDef::Result(inst, 0) if body.contains(&inst) => {
            let ty = f.value_type(v);
            match *f.inst(inst) {
                InstData::Iconst { .. } | InstData::Fconst { .. } => const_of(f, v),
                InstData::Unary { op, ty, arg } => {
                    let (at, x) = eval(f, b, body, arg, args, depth + 1)?;
                    Some((ty, fold::unary(op, at, ty, x)?))
                }
                InstData::Binary { op, args: [x, y] } => {
                    let (_, a) = eval(f, b, body, x, args, depth + 1)?;
                    let (_, c) = eval(f, b, body, y, args, depth + 1)?;
                    Some((ty, fold::binary(op, ty, a, c)?))
                }
                InstData::Icmp { cc, args: [x, y] } => {
                    match (eval(f, b, body, x, args, depth + 1), eval(f, b, body, y, args, depth + 1)) {
                        (Some((t, a)), Some((_, c))) => Some((Type::I8, fold::icmp(cc, t, a, c) as u128)),
                        (None, Some((t, c))) => Some((Type::I8, icmp_by_bits(f, b, body, args, x, cc, (t, c))? as u128)),
                        (Some((t, c)), None) => Some((Type::I8, icmp_by_bits(f, b, body, args, y, cc.swap(), (t, c))? as u128)),
                        _ => None,
                    }
                }
                InstData::Select { cond, args: [x, y] } => {
                    let (_, c) = eval(f, b, body, cond, args, depth + 1)?;
                    eval(f, b, body, if c != 0 { x } else { y }, args, depth + 1)
                }
                _ => None,
            }
        }
        ValueDef::Result(..) => const_of(f, v),
        _ => None,
    }
}

/// Bits of `v` with a known value, as `(known mask, value)`: constants and
/// `band`/`bor`/shifts/extensions of them. With `sub = (b, body, args)`,
/// `v` is evaluated at the end of `b` entered with `args` for its params
/// (which are substituted in `body` instructions only: an incoming
/// argument may be computed from the params of an earlier iteration).
fn known_bits(f: &Function, v: Value, sub: Option<(Block, &[Inst], &[Value])>, depth: u32) -> (u128, u128) {
    let v = f.resolve(v);
    let ty = f.value_type(v);
    if !ty.is_int() || depth > 6 {
        return (0, 0);
    }
    let all = mask(ty, u128::MAX);
    let (inst, sub) = match f.values[v.index()].def {
        ValueDef::Param(pb, i) => {
            return match sub {
                Some((b, _, args)) if pb == b => args.get(i as usize).map_or((0, 0), |&a| known_bits(f, a, None, depth + 1)),
                _ => (0, 0),
            };
        }
        ValueDef::Result(inst, 0) => (inst, sub.filter(|(_, body, _)| body.contains(&inst))),
        _ => return (0, 0),
    };
    let shift_of = |y: Value| iconst_of(f, y).map(|(_, k)| k).filter(|&k| k < ty.bits() as u128).map(|k| k as u32);
    match *f.inst(inst) {
        InstData::Iconst { .. } => const_of(f, v).map_or((0, 0), |(_, c)| (all, c & all)),
        InstData::Unary { op: UnaryOp::Trunc, arg, .. } => {
            let (k, x) = known_bits(f, arg, sub, depth + 1);
            (k & all, x & all)
        }
        InstData::Unary { op: UnaryOp::Uext, arg, .. } => {
            let (k, x) = known_bits(f, arg, sub, depth + 1);
            let am = mask(f.value_type(f.resolve(arg)), u128::MAX);
            ((k & am) | (all & !am), x & am)
        }
        InstData::Binary { op: op @ (BinaryOp::Band | BinaryOp::Bor), args: [x, y] } => {
            let (ka, va) = known_bits(f, x, sub, depth + 1);
            let (kb, vb) = known_bits(f, y, sub, depth + 1);
            let (ones_a, zeros_a, ones_b, zeros_b) = (ka & va, ka & !va, kb & vb, kb & !vb);
            let (ones, zeros) =
                if op == BinaryOp::Bor { (ones_a | ones_b, zeros_a & zeros_b) } else { (ones_a & ones_b, zeros_a | zeros_b) };
            ((ones | zeros) & all, ones & all)
        }
        InstData::Binary { op: BinaryOp::Ishl, args: [x, y] } => match shift_of(y) {
            Some(c) => {
                let (k, x) = known_bits(f, x, sub, depth + 1);
                (((k << c) | ((1u128 << c) - 1)) & all, (x << c) & all)
            }
            None => (0, 0),
        },
        InstData::Binary { op: BinaryOp::Ushr, args: [x, y] } => match shift_of(y) {
            Some(c) => {
                let (k, x) = known_bits(f, x, sub, depth + 1);
                (((k & all) >> c) | (all & !(all >> c)), (x & all) >> c)
            }
            None => (0, 0),
        },
        InstData::Icmp { .. } | InstData::Fcmp { .. } => (all & !1, 0),
        _ => (0, 0),
    }
}

/// `icmp cc x, k` decided by the known bits of `x` at the end of `b`
/// entered with `args` (`None` tags written into the low half of a word
/// that keeps its other bits), else by its unsigned range.
fn icmp_by_bits(f: &Function, b: Block, body: &[Inst], args: &[Value], x: Value, cc: IntCC, (ty, k): (Type, u128)) -> Option<bool> {
    if ty.is_int() {
        let (known, val) = known_bits(f, x, Some((b, body, args)), 0);
        let all = mask(ty, u128::MAX);
        if known == all {
            return Some(fold::icmp(cc, ty, val, k));
        }
        if (val ^ k) & known != 0 && matches!(cc, IntCC::Eq | IntCC::Ne) {
            return Some(cc == IntCC::Ne);
        }
    }
    icmp_by_range(f, b, args, x, cc, k, ty)
}

/// `icmp cc x, k` when the unsigned range of `x` (a param of `b`, taken from
/// its incoming argument, or any other value) decides it.
fn icmp_by_range(f: &Function, b: Block, args: &[Value], x: Value, cc: IntCC, k: u128, ty: Type) -> Option<bool> {
    let x = f.resolve(x);
    let src = match f.values[x.index()].def {
        ValueDef::Param(pb, i) if pb == b => f.resolve(*args.get(i as usize)?),
        ValueDef::Param(..) => return None,
        _ => x,
    };
    if !ty.is_int() || f.value_type(src) != ty {
        return None;
    }
    let m = crate::instcombine::umax_upto(f, src, 0, 8);
    match cc {
        IntCC::Eq if k > m => Some(false),
        IntCC::Ne if k > m => Some(true),
        IntCC::Ult if m < k => Some(true),
        IntCC::Ule if m <= k => Some(true),
        IntCC::Ugt if m <= k => Some(false),
        IntCC::Uge if m < k => Some(false),
        _ => None,
    }
}

/// Lifts `iconst`s of `b` used outside `b` to `entry` (before any invoking call
/// so unwind paths stay dominated), unblocking threading of `b`.
fn lift_constants(f: &mut Function, b: Block, entry: Block) -> bool {
    let consts: SmallVec<[Inst; 4]> =
        f.block_insts(b).iter().copied().filter(|&i| matches!(f.inst(i), InstData::Iconst { .. })).collect();
    if consts.is_empty() {
        return false;
    }
    let mut used: SmallVec<[Inst; 4]> = SmallVec::new();
    for &ub in &f.layout {
        if ub == b {
            continue;
        }
        for &i in f.block_insts(ub) {
            f.for_each_arg(i, |v| {
                if let ValueDef::Result(d, _) = f.values[f.resolve(v).index()].def
                    && consts.contains(&d)
                    && !used.contains(&d)
                {
                    used.push(d);
                }
            });
        }
    }
    if used.is_empty() {
        return false;
    }
    f.blocks[b.index()].insts.retain(|i| !used.contains(i));
    // Before the invoking call of an entry that ends in an `invoke`: what
    // follows that call only runs on the normal edge, and the constants
    // may be used on the unwind path.
    let at = f.end_insert_pos(entry);
    for (k, i) in used.into_iter().enumerate() {
        f.blocks[entry.index()].insts.insert(at + k, i);
    }
    true
}

fn uext_source(f: &Function, mut v: Value) -> Value {
    for _ in 0..4 {
        let Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) = f.value_inst_data(v) else { break };
        v = f.resolve(arg);
    }
    v
}

#[derive(Clone, Copy)]
enum EdgeTest {
    Pair(IntCC, Value, Value),
    Constant(IntCC, Value, u128),
}

impl EdgeTest {
    fn compare(f: &Function, cc: IntCC, a: Value, b: Value) -> Self {
        if let Some((_, k)) = iconst_of(f, b) {
            Self::Constant(cc, a, k)
        } else if let Some((_, k)) = iconst_of(f, a) {
            Self::Constant(cc.swap(), b, k)
        } else {
            Self::Pair(cc, a, b)
        }
    }

    fn under_eq_const(self, f: &Function, x: Value, k: u128) -> Option<bool> {
        let EdgeTest::Constant(q, v, bound) = self else { return None };
        if v == x {
            return crate::cse::compare_under_constant(f.value_type(v), (IntCC::Eq, k), (q, bound));
        }
        let vs = uext_source(f, v);
        if vs != v && vs == x {
            return crate::cse::compare_under_constant(f.value_type(v), (IntCC::Eq, k), (q, bound));
        }
        None
    }

    fn under(self, f: &Function, guard: Value, truth: bool) -> Option<bool> {
        use EdgeTest::{Constant, Pair};
        use crate::cse::{compare_under_constant, compare_under_relation};
        if let Constant(q, v, bound) = self
            && v == guard
        {
            let known = if matches!(f.value_inst_data(guard), Some(InstData::Icmp { .. } | InstData::Fcmp { .. })) {
                (IntCC::Eq, u128::from(truth))
            } else {
                (if truth { IntCC::Ne } else { IntCC::Eq }, 0)
            };
            return compare_under_constant(f.value_type(v), known, (q, bound));
        }
        let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(guard) else {
            return None;
        };
        let (x, y) = (f.resolve(x), f.resolve(y));
        let cc = if truth { cc } else { cc.inverse() };
        match self {
            Pair(q, a, b) if (a, b) == (x, y) => compare_under_relation(cc, q),
            Pair(q, a, b) if (a, b) == (y, x) => compare_under_relation(cc.swap(), q),
            Constant(q, v, bound) => {
                if v == x || v == y {
                    let (op, other) = if v == x { (cc, y) } else { (cc.swap(), x) };
                    let known = if let Some((_, k)) = iconst_of(f, other) {
                        (op, k)
                    } else if op == IntCC::Ugt {
                        // The strict upper endpoint is nonzero in unsigned order.
                        (IntCC::Ne, 0)
                    } else {
                        return None;
                    };
                    return compare_under_constant(f.value_type(v), known, (q, bound));
                }
                // Unsigned/equality facts on a narrow value carry across zero-extension.
                let vs = uext_source(f, v);
                if vs != v && (vs == x || vs == y) {
                    let (op, other) = if vs == x { (cc, y) } else { (cc.swap(), x) };
                    if !op.is_signed()
                        && let Some((_, k)) = iconst_of(f, other)
                    {
                        return compare_under_constant(f.value_type(v), (op, k), (q, bound));
                    }
                }
                None
            }
            _ => None,
        }
    }
}

/// Decode a branch testing a masked word for zero/nonzero. The boolean records
/// whether the branch's true outcome means at least one selected bit is set.
fn mask_test(f: &Function, cond: Value) -> Option<(Value, u128, bool)> {
    let mut cond = f.resolve(cond);
    let mut nonzero = true;
    if let Some(&InstData::Icmp { cc: cc @ (IntCC::Eq | IntCC::Ne), args: [a, b] }) = f.value_inst_data(cond) {
        cond = if iconst_of(f, a).is_some_and(|(_, k)| k == 0) {
            f.resolve(b)
        } else if iconst_of(f, b).is_some_and(|(_, k)| k == 0) {
            f.resolve(a)
        } else {
            return None;
        };
        nonzero = cc == IntCC::Ne;
    }
    let &InstData::Binary { op: BinaryOp::Band, args: [a, b] } = f.value_inst_data(cond)? else { return None };
    let (x, k) = if let Some((_, k)) = iconst_of(f, b) { (f.resolve(a), k) }
        else { (f.resolve(b), iconst_of(f, a)?.1) };
    f.value_type(x).is_int().then_some((x, k, nonzero))
}

/// Combine two adjacent, mixed-polarity masked tests of the same word
/// when the profile shows both tests have genuinely uncertain outcomes.
pub fn hot_mask_pairs(f: &mut Function, cx: &PassCtx) -> bool {
    if cx.level != crate::OptLevel::O3 || !cx.decls.x86_64
        || f.opt_size.level() != 0 || !crate::pgo::has_hot_pgo(f)
        || f.layout.len() < 4
    {
        return false;
    }
    let Some(head) = f.entry_block() else { return false };
    if f.blocks[head.index()].cold {
        return false;
    }
    let Some(term) = f.terminator(head) else { return false };
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { return false };
    let Some((x, m1, nz1)) = mask_test(f, cond) else { return false };
    // A load feeding AND then CMP adds a dependent instruction to the
    // branch's critical path. With a strongly biased input this can lose
    // to the two original tests, even if training predicted both branches
    // poorly. Limit fusion to register-fed predicates in the entry block:
    // the first four ordinary integer args are register-passed on both
    // SysV and Win64. Check the cheap shape before building CFG/use data.
    let ValueDef::Param(source, index) = f.value_def(x) else { return false };
    let index = usize::from(index);
    if source != head || index >= 4
        || !f.sig.params.get(..=index).is_some_and(|params| params.iter().all(|p| {
            p.purpose == ArgPurpose::Normal && matches!(p.ty, Type::I8 | Type::I16 | Type::I32 | Type::I64)
        }))
        || f.block_insts(head).iter().any(|&i| i != term && !matches!(f.inst(i),
            InstData::Iconst { .. } | InstData::Binary { op: BinaryOp::Band, .. } | InstData::Icmp { .. }))
    {
        return false;
    }
    let count = |b: Block| {
        f.pgo_block_counts.get(b.index()).copied().filter(|&n| n != crate::pgo::PGO_COUNT_UNKNOWN)
    };
    let Some(n) = count(head).filter(|&n| n > 0) else { return false };
    // The word must die at its two tests, avoiding a destructive mask's
    // extra register copy when the original value stays live.
    if use_counts(f)[x.index()] != 2 {
        return false;
    }
    let ana = analyses(f);
    let cfg = &ana.cfg;
    let mut plan = None;
    for (mid, miss, truth1) in [(then_dest, else_dest, true), (else_dest, then_dest, false)] {
        let b = mid.block;
        if b == head || miss.block == head || b == miss.block
            || !mid.args.is_empty() || !f.block_params(b).is_empty()
            || cfg.preds(b) != [head] || f.blocks[b.index()].cold
        {
            continue;
        }
        let Some(k) = count(b) else { continue };
        // Two predictable TEST/Jcc pairs can macro-fuse. The
        // longer AND/CMP dependency only pays for itself when
        // eliminating an uncertain branch. Require balanced outcomes
        // on both tests, based on single-predecessor destinations.
        let uncertain = |taken: u64, total: u64| total > 0
            && u128::from(taken) * 4 >= u128::from(total)
            && u128::from(taken) * 4 <= u128::from(total) * 3;
        if !uncertain(k, n) {
            continue;
        }
        let Some(t2) = f.terminator(b) else { continue };
        let InstData::Brif { cond: c2, then_dest: a2, else_dest: b2 } = *f.inst(t2) else { continue };
        let Some((y, m2, nz2)) = mask_test(f, c2) else { continue };
        if x != y || m1 == 0 || m2 == 0 || m1 & m2 != 0
            || (m1 | m2) > i32::MAX as u128
        {
            continue;
        }
        let same_miss = |edge: BlockCall| edge.block == miss.block
            && f.list(edge.args) == f.list(miss.args);
        let (hit, truth2) = if same_miss(b2) { (a2, true) }
            else if same_miss(a2) { (b2, false) }
            else { continue };
        if hit.block == head || hit.block == b || hit.block == miss.block {
            continue;
        }
        if cfg.preds(hit.block) != [b] || !count(hit.block).is_some_and(|h| uncertain(h, k)) {
            continue;
        }
        let want1 = nz1 == truth1;
        let want2 = nz2 == truth2;
        if want1 == want2 || (want1 && !m1.is_power_of_two()) || (want2 && !m2.is_power_of_two()) {
            continue;
        }
        // Nothing except the comparisons (and their constants) may
        // execute in the skipped block. Reject all local live-outs.
        let local = f.block_insts(b);
        if local.iter().any(|&i| i != t2 && !matches!(f.inst(i),
            InstData::Iconst { .. } | InstData::Binary { op: BinaryOp::Band, .. } | InstData::Icmp { .. }))
        {
            continue;
        }
        let is_local = |v: Value| f.value_inst(f.resolve(v)).is_some_and(|i| local.contains(&i));
        if f.list(hit.args).iter().chain(f.list(miss.args)).any(|&v| is_local(v)) {
            continue;
        }
        let mut external_nonconst = false;
        for &other in &f.layout {
            if other == b { continue; }
            for &i in f.block_insts(other) {
                f.for_each_arg(i, |v| {
                    if let Some(def) = f.value_inst(f.resolve(v))
                        && local.contains(&def) && !matches!(f.inst(def), InstData::Iconst { .. })
                    {
                        external_nonconst = true;
                    }
                });
            }
        }
        if external_nonconst { continue; }
        let expected = if want1 { m1 } else { m2 };
        plan = Some((b, m1 | m2, expected, hit, miss));
        break;
    }
    let Some((mid, mask, expected, hit, miss)) = plan else { return false };
    lift_constants(f, mid, head);
    let ty = f.value_type(x);
    let (ki, kv) = make_const(f, ty, mask).unwrap();
    let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [x, kv] }, ty);
    let (ei, ev) = make_const(f, ty, expected).unwrap();
    let (ci, cv) = make1(f, InstData::Icmp { cc: IntCC::Eq, args: [av, ev] }, Type::I8);
    let pos = f.blocks[head.index()].insts.len() - 1;
    f.blocks[head.index()].insts.splice(pos..pos, [ki, ai, ei, ci]);
    f.insts[term.index()] = InstData::Brif { cond: cv, then_dest: hit, else_dest: miss };
    pipe_fast_mark_cfg_dirty();
    remove_unreachable_blocks(f);
    if !f.emit_order.is_empty() {
        let mut live = BitSet::new(f.blocks.len());
        for &block in &f.layout {
            live.insert(block.index());
        }
        // Placement already decided the relative order of the original
        // hot and cold paths. Removing the intermediate test must not
        // flip the original fallthrough or invalidate the block order.
        f.emit_order.retain(|b| live.contains(b.index()));
    }
    crate::dce::dce(f);
    true
}

/// Fold an in-place branch or select after late transforms have exposed a redundant
/// path test. Unlike jump threading, the block may have side effects and
/// local definitions: only the predicate user is replaced, so side effects still execute.
/// Use facts established by a single-predecessor edge; SSA values are
/// unchanged, and all original edge arguments are preserved.
pub fn late_path_tests(f: &mut Function, cx: &PassCtx) -> bool {
    if cx.level != crate::OptLevel::O3 || !cx.decls.x86_64
        || f.opt_size.level() != 0 || !f.pgo_block_counts.is_empty()
        || f.layout.len() < 2
    {
        return false;
    }
    #[derive(Clone, Copy)]
    enum Site { Branch(BlockCall, BlockCall), Select([Value; 2]) }
    let mut queries = Vec::new();
    let mut has_guard = false;
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Brif { cond, then_dest, else_dest } => {
                    has_guard = true;
                    queries.push((b, i, cond, Site::Branch(then_dest, else_dest)));
                }
                InstData::Switch { .. } => has_guard = true,
                InstData::Select { cond, args } => queries.push((b, i, cond, Site::Select(args))),
                _ => {}
            }
        }
    }
    if !has_guard || queries.is_empty() { return false; }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let mut edits = Vec::new();
    for (b, t, cond, site) in queries {
        if !dt.is_reachable(b) { continue; }
        let cond = f.resolve(cond);
        if iconst_of(f, cond).is_some() || !f.value_type(cond).is_int() { continue; }
        let query = match f.value_inst_data(cond) {
            Some(&InstData::Icmp { cc, args: [x, y] }) => EdgeTest::compare(f, cc, f.resolve(x), f.resolve(y)),
            _ => EdgeTest::Constant(IntCC::Ne, cond, 0),
        };
        let masked = mask_test(f, cond);
        let mut cur = Some(b);
        for _ in 0..48 {
            let Some(d) = cur else { break };
            cur = dt.idom(d);
            let [p] = cfg.preds(d) else { continue };
            if !dt.is_reachable(*p) { continue; }
            let Some(pt) = f.terminator(*p) else { continue };
            let answer = match *f.inst(pt) {
                InstData::Brif { cond: guard, then_dest: a, else_dest: z } if a.block != z.block => {
                    let guard = f.resolve(guard);
                    let truth = a.block == d;
                    if guard == cond { Some(truth) }
                    else if let Some(r) = query.under(f, guard, truth) { Some(r) }
                    else if let (Some((x, q, qnz)), Some((y, k, knz))) = (masked, mask_test(f, guard)) {
                        if x != y { None }
                        // Every bit in the smaller mask is zero; or at least
                        // one bit in the smaller mask is set.
                        else if truth != knz && q & !k == 0 { Some(!qnz) }
                        else if truth == knz && k & !q == 0 { Some(qnz) }
                        else { None }
                    } else { None }
                }
                InstData::Switch { arg, table } => {
                    let sw = &f.switches[table.index()];
                    let arg = f.resolve(arg);
                    let ty = f.value_type(arg);
                    if sw.cases.len() > 64 { continue; }
                    if sw.default.block == d {
                        // If every matching case for k avoids d, the default
                        // edge proves arg != k. Out-of-width keys cannot match.
                        if let EdgeTest::Constant(cc @ (IntCC::Eq | IntCC::Ne), x, k) = query
                            && x == arg && k <= ty.mask() as u128
                            && sw.cases.iter().any(|&(v, _)| v as u128 == k)
                            && sw.cases.iter().all(|&(v, bc)| v as u128 != k || bc.block != d)
                        { Some(cc == IntCC::Ne) } else { None }
                    } else {
                        // All reachable labels targeting d must imply the
                        // same answer; ignore impossible out-of-width labels.
                        let mut result = None;
                        let mut ok = true;
                        for &(k, bc) in &sw.cases {
                            if bc.block != d || k > ty.mask() { continue; }
                            let r = query.under_eq_const(f, arg, k as u128);
                            if r.is_none() || result.is_some_and(|v| Some(v) != r) {
                                ok = false;
                                break;
                            }
                            result = r;
                        }
                        if ok { result } else { None }
                    }
                }
                _ => None,
            };
            if let Some(truth) = answer {
                edits.push((b, t, site, truth));
                break;
            }
        }
    }
    if edits.is_empty() { return false; }
    let mut cfg_changed = false;
    for (b, t, site, truth) in edits {
        match site {
            Site::Branch(then_dest, else_dest) => {
                f.insts[t.index()] = InstData::Jump { dest: if truth { then_dest } else { else_dest } };
                cfg_changed = true;
            }
            Site::Select(args) => {
                let value = f.first_result(t);
                f.replace_uses(value, if truth { args[0] } else { args[1] });
                f.blocks[b.index()].insts.retain(|&i| i != t);
            }
        }
    }
    f.resolve_all_aliases();
    if cfg_changed {
        crate::util::pipe_fast_mark_cfg_dirty();
        remove_unreachable_blocks(f);
    }
    crate::dce::dce(f);
    true
}

/// Substitute block parameters just once. A comparison passed in as an
/// argument was already evaluated before entry, so its operands stay as is.
fn incoming_test(f: &Function, b: Block, body: &[Inst], cond: Value, args: &[Value]) -> Option<(Value, EdgeTest)> {
    let subst = |v| match f.value_def(v) {
        ValueDef::Param(pb, i) if pb == b => f.resolve(args[i as usize]),
        _ => f.resolve(v),
    };
    let arg = subst(cond);
    let test = if let Some(i) = f.value_inst(arg)
        && let InstData::Icmp { cc, args: [a, c] } = *f.inst(i)
    {
        let (a, c) = (f.resolve(a), f.resolve(c));
        let (a, c) = if body.contains(&i) { (subst(a), subst(c)) } else { (a, c) };
        EdgeTest::compare(f, cc, a, c)
    } else {
        EdgeTest::Constant(IntCC::Ne, arg, 0)
    };
    Some((arg, test))
}

/// Try the actual incoming edge first, then nearby dominating edges.
/// The latter need a unique incoming edge to establish the branch outcome.
fn thread_from_guard(
    f: &Function,
    incoming: &IncomingEdges,
    dt: &forge_ir::analysis::DomTree,
    mut from: Block,
    (pt, e): (Inst, u32),
    (cond, query): (Value, EdgeTest),
) -> Option<usize> {
    let on_edge = |term, e| match *f.inst(term) {
        InstData::Brif { cond: guard, .. } => {
            let truth = e == 0;
            let guard = f.resolve(guard);
            if guard == cond {
                return Some(usize::from(!truth));
            }
            query.under(f, guard, truth).map(|t| usize::from(!t))
        }
        InstData::Switch { arg, table } => {
            let sw = &f.switches[table.index()];
            let &(k, _) = sw.cases.get(e as usize)?;
            let arg = f.resolve(arg);
            query.under_eq_const(f, arg, mask(f.value_type(arg), k as u128)).map(|t| usize::from(!t))
        }
        _ => None,
    };
    if let Some(t) = on_edge(pt, e) {
        return Some(t);
    }
    for _ in 0..16 {
        let parent = dt.idom(from)?;
        if let &[(t, e)] = &incoming[from.index()]
            && let Some(t) = on_edge(t, e)
        {
            return Some(t);
        }
        from = parent;
    }
    None
}

/// The branch edge taken for these incoming parameters. A nonzero bit
/// decides a brif even if the payload bits vary. A switch takes its
/// default if every case conflicts with at least one known tag bit.
fn thread_target(f: &Function, b: Block, term: Inst, body: &[Inst], cond: Value, args: &[Value]) -> Option<usize> {
    let all = mask(f.value_type(cond), u128::MAX);
    let (known, val) = match eval(f, b, body, cond, args, 0) {
        Some((_, c)) => (all, c),
        None => known_bits(f, cond, Some((b, body, args)), 0),
    };
    match *f.inst(term) {
        InstData::Brif { .. } if val & known != 0 => Some(0),
        InstData::Brif { .. } if known == all => Some(1),
        InstData::Switch { table, .. } => {
            let cases = &f.switches[table.index()].cases;
            if known == all {
                return Some(cases.iter().position(|&(k, _)| k as u128 == val).unwrap_or(cases.len()));
            }
            // Bound the extra work per incoming edge of large dispatches.
            (known != 0 && cases.len() <= 8 && cases.iter().all(|&(k, _)| ((k as u128 ^ val) & known) != 0))
                .then_some(cases.len())
        }
        _ => None,
    }
}

/// Returns `Some(true)` if a block was threaded, `Some(false)` if a
/// candidate was rejected (marked in `skip`), `None` if nothing is left.
fn thread_one(
    f: &mut Function,
    skip: &mut BitSet,
    analyses: &mut Option<std::rc::Rc<crate::util::Analyses>>,
    incoming: &mut IncomingEdges,
    incoming_valid: &mut bool,
) -> Option<bool> {
    let entry = f.entry_block()?;
    if analyses.is_none() {
        let mut cands: SmallVec<[Block; 8]> = SmallVec::new();
        for &b in &f.layout {
            if b == entry || skip.contains(b.index()) || f.blocks[b.index()].params.is_empty() {
                continue;
            }
            let insts = f.block_insts(b);
            if insts.len() > MAX_BODY + 1 {
                continue;
            }
            let Some((&term, body)) = insts.split_last() else { continue };
            if matches!(*f.inst(term), InstData::Brif { .. } | InstData::Switch { .. })
                && body.iter().all(|&i| f.inst(i).is_pure())
            {
                cands.push(b);
            }
        }
        if cands.is_empty() {
            return None;
        }
        if !*incoming_valid {
            incoming_edges_into(f, incoming);
            *incoming_valid = true;
        }
        // Pre-screen candidates using only `incoming` before paying for DomTree:
        // blocks whose incoming edges never evaluate the branch or expose a
        // guard test can be skipped immediately.
        let mut any_viable = false;
        for &b in &cands {
            let insts = f.block_insts(b);
            let (&term, body) = insts.split_last().unwrap();
            let (is_brif, cond) = match *f.inst(term) {
                InstData::Brif { cond, .. } => (true, cond),
                InstData::Switch { arg, .. } => (false, arg),
                _ => continue,
            };
            let mut viable = false;
            for &(pt, e) in &incoming[b.index()] {
                if e == 1 && matches!(f.inst(pt), InstData::Invoke { .. }) {
                    continue;
                }
                let args = f.list(edge(f, pt, e as usize).args);
                if thread_target(f, b, term, body, cond, args).is_some()
                    || (is_brif && incoming_test(f, b, body, cond, args).is_some())
                {
                    viable = true;
                    break;
                }
            }
            if viable {
                any_viable = true;
            } else {
                skip.insert(b.index());
            }
        }
        if !any_viable {
            return None;
        }
    }
    if !*incoming_valid {
        incoming_edges_into(f, incoming);
        *incoming_valid = true;
    }
    let ana = analyses.take().unwrap_or_else(|| crate::util::analyses_dom(f));
    let (cfg, dt) = (&ana.cfg, ana.dt());
    // Find a candidate.
    type TaggedLoads = SmallVec<[(Inst, u32, usize); 4]>;
    let mut cand: Option<(Block, TaggedLoads)> = None;
    for &b in &dt.rpo {
        if b == entry || skip.contains(b.index()) || f.blocks[b.index()].params.is_empty() {
            continue;
        }
        let insts = f.block_insts(b);
        if insts.len() > MAX_BODY + 1 {
            continue;
        }
        let (&term, body) = insts.split_last()?;
        if !body.iter().all(|&i| f.inst(i).is_pure()) {
            continue;
        }
        let cond = match *f.inst(term) {
            InstData::Brif { cond, .. } => cond,
            InstData::Switch { arg, .. } => arg,
            _ => continue,
        };
        // Not a loop header, no self-successor. (A predecessor that an
        // earlier round left unreachable is no back edge: `dominates` says
        // yes for every unreachable block.)
        if cfg.preds(b).iter().any(|&p| dt.is_reachable(p) && dt.dominates(b, p)) || cfg.succs(b).contains(&b) {
            continue;
        }
        let mut threads: SmallVec<[(Inst, u32, usize); 4]> = SmallVec::new();
        // Both lists are in source layout order. IncomingEdges also keeps
        // duplicates when two arms from one predecessor enter this block.
        let mut preds = cfg.preds(b).iter().copied();
        let mut from = preds.next();
        for &(pt, e) in &incoming[b.index()] {
            if from.and_then(|source| f.terminator(source)) != Some(pt) {
                from = preds.by_ref().find(|&source| f.terminator(source) == Some(pt));
            }
            if e == 1 && matches!(f.inst(pt), InstData::Invoke { .. }) {
                continue;
            }
            let args = f.list(edge(f, pt, e as usize).args);
            let target = thread_target(f, b, term, body, cond, args).or_else(|| {
                if !matches!(f.inst(term), InstData::Brif { .. }) {
                    return None;
                }
                let query = incoming_test(f, b, body, cond, args)?;
                thread_from_guard(f, incoming, dt, from?, (pt, e), query)
            });
            let Some(target) = target else { continue };
            // Args of the target edge must be computable on the threaded edge.
            let tbc = edge(f, term, target);
            let ok = f.list(tbc.args).iter().all(|&a| {
                let a = f.resolve(a);
                match f.values[a.index()].def {
                    ValueDef::Result(i, _) if body.contains(&i) => {
                        eval(f, b, body, a, args, 0).is_some_and(|(t, c)| const_data(t, c).is_some())
                    }
                    _ => true,
                }
            });
            if ok {
                threads.push((pt, e, target));
            }
        }
        if threads.is_empty() {
            skip.insert(b.index());
            continue;
        }
        cand = Some((b, threads));
        break;
    }
    let (b, mut threads) = cand?;
    let insts: SmallVec<[Inst; 8]> = SmallVec::from_slice(f.block_insts(b));
    let (&term, body) = insts.split_last().unwrap();
    let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(b));

    // For each successor edge index: the B-only successor block owning uses.
    let nsucc = num_edges(f, term);
    let succ_blocks: SmallVec<[Block; 4]> = (0..nsucc).map(|k| edge(f, term, k).block).collect();
    // A target that other successors of `b` also reach (see `shared_ok`)
    // and whose region uses `b`'s values goes first: the edges into those
    // other successors wait for the next round.
    if threads.len() > 1 {
        let mut wait: SmallVec<[Block; 4]> = SmallVec::new();
        for &(_, _, k) in &threads {
            let s = succ_blocks[k];
            if cfg.preds(s) == [b] || !dt.is_reachable(s) || !dt.dominates(b, s) {
                continue;
            }
            let mut ys: SmallVec<[Block; 4]> = SmallVec::new();
            let covered = cfg.preds(s).iter().all(|&q| {
                q == b
                    || (dt.is_reachable(q)
                        && succ_blocks.iter().find(|&&y| y != s && cfg.preds(y) == [b] && dt.dominates(y, q)).is_some_and(|&y| {
                            ys.push(y);
                            true
                        }))
            });
            if covered && region_uses(f, dt, s, b, body) {
                wait.extend(ys);
            }
        }
        if !wait.is_empty() {
            threads.retain(|t| !wait.contains(&succ_blocks[t.2]));
        }
    }
    let mut threaded_targets = BitSet::new(f.blocks.len());
    for &(_, _, k) in &threads {
        threaded_targets.insert(succ_blocks[k].index());
    }
    let b_only = |s: Block| cfg.preds(s) == [b];
    // A threaded target entered from elsewhere too qualifies when each
    // other predecessor lies under a `b`-only successor that takes no
    // threaded edge: those stay dominated by `b` and pass its params
    // (the `None` arm of a peeked `Option` that the arms of a test of
    // the `Some` value also reach).
    let shared_ok = |s: Block| {
        threaded_targets.contains(s.index())
            && cfg.preds(s).iter().all(|&q| {
                q == b
                    || (dt.is_reachable(q)
                        && succ_blocks.iter().any(|&y| {
                            y != s && b_only(y) && !threaded_targets.contains(y.index()) && dt.dominates(y, q)
                        }))
            })
    };
    // Collect all blocks that could possibly use `b`'s values: strictly
    // dominated blocks (via `dt.children[b]`), plus any unreachable blocks
    // still in `f.layout` from an earlier round. Each strictly dominated
    // block already knows its direct child of `b` in O(1).
    let mut outside: SmallVec<[(Inst, Block); 4]> = SmallVec::new();
    let mut owners: SmallVec<[(Block, Block); 8]> = SmallVec::new();
    let mut owned_set: BitSet = BitSet::new(0);
    let can_clone = body.iter().all(|&i| f.num_results(i) == 1);
    let mut bad = false;
    let has_unreachable = dt.rpo.len() != f.layout.len();
    let has_children = !dt.children[b.index()].is_empty();
    if has_children || has_unreachable {
        let mut candidates: SmallVec<[(Block, Option<Block>); 8]> = SmallVec::new();
        if has_children {
            let mut stack: SmallVec<[(Block, Option<Block>); 8]> = SmallVec::new();
            for &x in &dt.children[b.index()] {
                let ow = (succ_blocks.contains(&x) && (b_only(x) || shared_ok(x))).then_some(x);
                stack.push((x, ow));
            }
            while let Some((u, ow)) = stack.pop() {
                candidates.push((u, ow));
                for &c in &dt.children[u.index()] {
                    stack.push((c, ow));
                }
            }
        }
        if has_unreachable {
            for &ub in &f.layout {
                if ub != b && !dt.is_reachable(ub) {
                    candidates.push((ub, None));
                }
            }
        }
        if candidates.len() > 1 {
            let mut lpos = THREAD_SCRATCH.try_with(|s| std::mem::take(&mut s.borrow_mut().lpos)).unwrap_or_default();
            lpos.clear();
            lpos.resize(f.blocks.len(), u32::MAX);
            for (idx, &lb) in f.layout.iter().enumerate() {
                lpos[lb.index()] = idx as u32;
            }
            candidates.sort_unstable_by_key(|&(ub, _)| lpos[ub.index()]);
            if lpos.capacity() <= 1 << 16 {
                let _ = THREAD_SCRATCH.try_with(|s| s.borrow_mut().lpos = lpos);
            }
        }
        'uses: for &(ub, ow) in &candidates {
            let mut ub_owned = false;
            for &i in f.block_insts(ub) {
                let (mut hit, mut param) = (false, false);
                f.for_each_arg(i, |v| match f.values[f.resolve(v).index()].def {
                    ValueDef::Result(d, _) if body.contains(&d) => hit = true,
                    ValueDef::Param(pb, _) if pb == b => param = true,
                    _ => {}
                });
                if hit || param {
                    let Some(x) = ow else {
                        bad = true;
                        break 'uses;
                    };
                    if !ub_owned {
                        ub_owned = true;
                        if owned_set.is_empty() {
                            owned_set = BitSet::new(f.blocks.len());
                        }
                        if owned_set.insert(ub.index()) {
                            owners.push((ub, x));
                        }
                    }
                    if hit && threaded_targets.contains(x.index()) {
                        if !can_clone {
                            bad = true;
                            break 'uses;
                        }
                        if owned_set.insert(x.index()) {
                            owners.push((x, x));
                        }
                        outside.push((i, x));
                    }
                }
            }
        }
    }
    if bad {
        // Constants are no obstacle: they go to the entry block, and `b`
        // is looked at again (the CFG is as it was).
        let lifted = lift_constants(f, b, entry);
        if !lifted {
            skip.insert(b.index());
        }
        *analyses = Some(ana);
        return Some(lifted);
    }
    let untouched = outside.is_empty();
    if !outside.is_empty() {
        let mut clones: SmallVec<[(Block, Value, Value); 4]> = SmallVec::new();
        for &(i, x) in &outside {
            let mut vals: SmallVec<[Value; 2]> = SmallVec::new();
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                if matches!(f.values[v.index()].def, ValueDef::Result(d, _) if body.contains(&d)) && !vals.contains(&v) {
                    vals.push(v);
                }
            });
            for &v in &vals {
                clone_body_value(f, body, x, v, &mut clones);
            }
            if f.inst(i).is_terminator() || f.inst(i).is_call() {
                clone_lists(f, i);
            }
            resolve_args(f, i);
            f.map_args(i, |v| clones.iter().find(|&&(cx, o, _)| cx == x && o == v).map_or(v, |&(_, _, n)| n));
        }
    }
    // needs[s_block] = params of b used in s's region
    let mut needs: Vec<(Block, SmallVec<[usize; 4]>)> = Vec::new();
    if owners.len() > 1 {
        let mut lpos = THREAD_SCRATCH.try_with(|s| std::mem::take(&mut s.borrow_mut().lpos)).unwrap_or_default();
        lpos.clear();
        lpos.resize(f.blocks.len(), u32::MAX);
        for (idx, &lb) in f.layout.iter().enumerate() {
            lpos[lb.index()] = idx as u32;
        }
        owners.sort_unstable_by_key(|&(ub, _)| lpos[ub.index()]);
        if lpos.capacity() <= 1 << 16 {
            let _ = THREAD_SCRATCH.try_with(|s| s.borrow_mut().lpos = lpos);
        }
    }
    for &(ub, x) in &owners {
        if !threaded_targets.contains(x.index()) {
            continue;
        }
        for &i in f.block_insts(ub) {
            f.for_each_arg(i, |v| {
                match f.value_def(v) {
                    ValueDef::Result(d, _) if body.contains(&d) => bad = true,
                    ValueDef::Param(pb, pi) if pb == b => {
                        let pi = pi as usize;
                        match needs.iter_mut().find(|(s, _)| *s == x) {
                            Some((_, l)) => {
                                if !l.contains(&pi) {
                                    l.push(pi)
                                }
                            }
                            None => needs.push((x, SmallVec::from_slice(&[pi]))),
                        }
                    }
                    _ => {}
                }
            });
        }
    }
    if bad {
        if untouched {
            *analyses = Some(ana);
        } else {
            *incoming_valid = false;
            skip.clear();
        }
        skip.insert(b.index());
        return Some(false);
    }
    // Successors receiving threaded edges get params for the b values they use.
    let mut new_params = Vec::new();
    for &(_, _, k) in &threads {
        let s = succ_blocks[k];
        if new_params.iter().any(|(x, _)| *x == s) {
            continue;
        }
        let used: SmallVec<[usize; 4]> = needs.iter().find(|(x, _)| *x == s).map(|(_, l)| l.clone()).unwrap_or_default();
        let mut np: SmallVec<[(usize, Value); 4]> = SmallVec::new();
        for &pi in &used {
            let p = f.append_block_param(s, f.value_type(params[pi]));
            np.push((pi, p));
        }
        new_params.push((s, np));
    }
    // b's own edges to those successors pass its params, and so do the
    // other predecessors of a shared target (dominated by `b`).
    for k in 0..nsucc {
        let s = succ_blocks[k];
        if let Some((_, np)) = new_params.iter().find(|(x, _)| *x == s) {
            let vals: SmallVec<[Value; 4]> = np.iter().map(|&(pi, _)| params[pi]).collect();
            append_edge_args(f, term, k, &vals);
        }
    }
    for (s, np) in &new_params {
        if np.is_empty() {
            continue;
        }
        let vals: SmallVec<[Value; 4]> = np.iter().map(|&(pi, _)| params[pi]).collect();
        let mut qs: SmallVec<[Block; 4]> = cfg.preds(*s).iter().copied().filter(|&q| q != b).collect();
        qs.sort_unstable();
        qs.dedup();
        for q in qs {
            let Some(qt) = f.terminator(q) else { continue };
            for k in 0..num_edges(f, qt) {
                if edge(f, qt, k).block == *s {
                    append_edge_args(f, qt, k, &vals);
                }
            }
        }
    }
    // Rewrite uses inside the successors' regions (only blocks in `owners`
    // actually reference `b`'s params inside `*s`'s dominator subtree).
    for (s, np) in &new_params {
        if np.is_empty() {
            continue;
        }
        for &(ub, x) in &owners {
            if x != *s || ub == b {
                continue;
            }
            for k in 0..f.blocks[ub.index()].insts.len() {
                let i = f.blocks[ub.index()].insts[k];
                let mut hit = false;
                f.for_each_arg(i, |v| hit |= np.iter().any(|&(pi, _)| f.resolve(v) == params[pi]));
                if hit {
                    // Fresh lists for branch args so other users are unaffected.
                    if f.inst(i).is_terminator() || f.inst(i).is_call() || matches!(f.inst(i), InstData::Return { .. }) {
                        clone_lists(f, i);
                    }
                    f.map_args(i, |v| match np.iter().find(|&&(pi, _)| v == params[pi]) {
                        Some(&(_, p)) => p,
                        None => v,
                    });
                }
            }
        }
    }
    // Retarget the threaded edges.
    for &(pt, e, k) in &threads {
        let args: SmallVec<[Value; 4]> = f.list(edge(f, pt, e as usize).args).iter().map(|&v| f.resolve(v)).collect();
        let tbc = edge(f, term, k);
        let mut vals: SmallVec<[Value; 8]> = SmallVec::new();
        let mut consts: SmallVec<[Inst; 2]> = SmallVec::new();
        let n_orig = f.list(tbc.args).len()
            - new_params.iter().find(|(x, _)| *x == tbc.block).map_or(0, |(_, np)| np.len());
        for idx in 0..n_orig {
            let a = f.resolve(f.list(tbc.args)[idx]);
            let v = match f.values[a.index()].def {
                ValueDef::Param(pb, i) if pb == b => args[i as usize],
                ValueDef::Result(i, _) if body.contains(&i) => {
                    let (ty, c) = eval(f, b, body, a, &args, 0).unwrap();
                    let (ci, cv) = make_const(f, ty, c)?;
                    consts.push(ci);
                    cv
                }
                _ => a,
            };
            vals.push(v);
        }
        if let Some((_, np)) = new_params.iter().find(|(x, _)| *x == tbc.block) {
            for &(pi, _) in np {
                vals.push(args[pi]);
            }
        }
        let l = f.make_list(&vals);
        *edge_mut(f, pt, e as usize) = BlockCall { block: tbc.block, args: l };
        if !consts.is_empty() {
            let pb = f.layout.iter().copied().find(|&x| f.terminator(x) == Some(pt)).unwrap();
            // Constants have no operands and can precede an invoking call.
            let pos = f.end_insert_pos(pb);
            f.blocks[pb.index()].insts.splice(pos..pos, consts);
        }
    }
    *incoming_valid = false;
    skip.clear();
    Some(true)
}

/// Does an instruction in the dominator subtree of `s` use a param of `b`
/// or a value defined by `body`?
fn region_uses(f: &Function, dt: &forge_ir::analysis::DomTree, s: Block, b: Block, body: &[Inst]) -> bool {
    let mut stack: SmallVec<[Block; 8]> = SmallVec::from_slice(&[s]);
    while let Some(u) = stack.pop() {
        for &i in f.block_insts(u) {
            let mut hit = false;
            f.for_each_arg(i, |v| match f.values[f.resolve(v).index()].def {
                ValueDef::Result(d, _) if body.contains(&d) => hit = true,
                ValueDef::Param(pb, _) if pb == b => hit = true,
                _ => {}
            });
            if hit {
                return true;
            }
        }
        stack.extend(dt.children[u.index()].iter().copied());
    }
    false
}

/// Recomputes body value `v` of a threaded block at the top of successor `x`
/// (cloning its body operands first) and returns the copy.
fn clone_body_value(f: &mut Function, body: &[Inst], x: Block, v: Value, clones: &mut SmallVec<[(Block, Value, Value); 4]>) -> Value {
    if let Some(&(_, _, n)) = clones.iter().find(|&&(cx, o, _)| cx == x && o == v) {
        return n;
    }
    let ValueDef::Result(d, _) = f.values[v.index()].def else { return v };
    let mut ops: SmallVec<[Value; 2]> = SmallVec::new();
    f.for_each_arg(d, |a| ops.push(f.resolve(a)));
    let mut map: SmallVec<[(Value, Value); 2]> = SmallVec::new();
    for a in ops {
        if matches!(f.values[a.index()].def, ValueDef::Result(ad, _) if body.contains(&ad)) {
            let n = clone_body_value(f, body, x, a, clones);
            map.push((a, n));
        }
    }
    let data = *f.inst(d);
    let ty = f.value_type(v);
    let (ni, nv) = make1(f, data, ty);
    f.copy_loc(d, ni);
    resolve_args(f, ni);
    f.map_args(ni, |a| map.iter().find(|&&(o, _)| o == a).map_or(a, |&(_, n)| n));
    // After the copies it depends on (inserted at the top before it).
    let at = clones.iter().filter(|&&(cx, _, _)| cx == x).count();
    f.blocks[x.index()].insts.insert(at, ni);
    clones.push((x, v, nv));
    nv
}

pub(crate) fn clone_lists(f: &mut Function, i: Inst) {
    match *f.inst(i) {
        InstData::Call { callee, args } => {
            let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(args));
            let args = f.make_list(&v);
            f.insts[i.index()] = InstData::Call { callee, args };
        }
        InstData::CallIndirect { sig, callee, args } => {
            let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(args));
            let args = f.make_list(&v);
            f.insts[i.index()] = InstData::CallIndirect { sig, callee, args };
        }
        InstData::Return { args } => {
            let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(args));
            let args = f.make_list(&v);
            f.insts[i.index()] = InstData::Return { args };
        }
        _ => {
            for e in 0..num_edges(f, i) {
                let bc = edge(f, i, e);
                let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(bc.args));
                edge_mut(f, i, e).args = f.make_list(&v);
            }
        }
    }
}

const MAX_DUP_ROUNDS: usize = 8;
const MAX_DUP_REGION_INSTS: usize = 16;

/// Duplicates a tiny single-entry join region between a dominating `brif c`
/// and a downstream `brif c2` that is decided on both sides of `c` (such as
/// `String::push(char)`'s `is_ascii` check -> shared reserve check -> second
/// `is_ascii` check). Eliminates the second branch and live range of `c` on
/// all paths and exposes constant incoming params (e.g. `utf8_len = 1`).
pub fn dup_correlated_join(f: &mut Function) -> bool {
    if f.layout.len() < 4 {
        return false;
    }
    let mut brifs = 0usize;
    for &b in &f.layout {
        if let Some(t) = f.terminator(b)
            && let InstData::Brif { then_dest, else_dest, .. } = *f.inst(t)
            && then_dest.block != else_dest.block
        {
            brifs += 1;
            if brifs >= 2 {
                break;
            }
        }
    }
    if brifs < 2 {
        return false;
    }
    let mut changed = false;
    for _ in 0..MAX_DUP_ROUNDS {
        if !dup_correlated_join_one(f) {
            break;
        }
        changed = true;
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

fn clone_inst_with_fresh_lists(f: &mut Function, old_i: Inst, remap_blk: impl Fn(Block) -> Block) -> InstData {
    let remap_bc = |f: &mut Function, bc: BlockCall| {
        let args: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(bc.args));
        f.block_call(remap_blk(bc.block), &args)
    };
    match *f.inst(old_i) {
        InstData::Call { callee, args } => {
            let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(args));
            InstData::Call { callee, args: f.make_list(&v) }
        }
        InstData::CallIndirect { sig, callee, args } => {
            let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(args));
            InstData::CallIndirect { sig, callee, args: f.make_list(&v) }
        }
        InstData::Return { args } => {
            let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(args));
            InstData::Return { args: f.make_list(&v) }
        }
        InstData::Jump { dest } => InstData::Jump { dest: remap_bc(f, dest) },
        InstData::Brif { cond, then_dest, else_dest } => {
            let t = remap_bc(f, then_dest);
            let e = remap_bc(f, else_dest);
            InstData::Brif { cond, then_dest: t, else_dest: e }
        }
        InstData::Invoke { normal, unwind, catch } => {
            let n = remap_bc(f, normal);
            let u = remap_bc(f, unwind);
            InstData::Invoke { normal: n, unwind: u, catch }
        }
        InstData::Switch { arg, table } => {
            let cases: SmallVec<[(u64, BlockCall); 8]> = f.switches[table.index()].cases.iter().copied().collect();
            let default = f.switches[table.index()].default;
            let new_cases: Vec<(u64, BlockCall)> = cases.into_iter().map(|(k, bc)| (k, remap_bc(f, bc))).collect();
            let new_default = remap_bc(f, default);
            let new_table = f.create_switch(SwitchData { cases: new_cases, default: new_default });
            InstData::Switch { arg, table: new_table }
        }
        other => other,
    }
}

fn dup_correlated_join_one(f: &mut Function) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let mut incoming = THREAD_SCRATCH.try_with(|s| std::mem::take(&mut s.borrow_mut().incoming)).unwrap_or_default();
    let mut has_incoming = false;
    let mut home: Option<Vec<Block>> = None;

    struct Plan {
        join: Block,
        detour: Option<Block>,
        retest: Block,
        win_t: BlockCall,
        win_f: BlockCall,
        true_edges: SmallVec<[(Inst, u32); 4]>,
        def_in_r: SmallVec<[Value; 16]>,
        region_t_blocks: SmallVec<[Block; 8]>,
        merge_needs: SmallVec<[(Block, SmallVec<[Value; 4]>); 2]>,
        merge_users: SmallVec<[(Block, Block); 8]>,
    }

    let mut plan: Option<Plan> = None;

    'retest: for &retest in &dt.rpo {
        if retest == entry {
            continue;
        }
        let Some(rterm) = f.terminator(retest) else { continue };
        let InstData::Brif { cond: rcond, then_dest: rt, else_dest: re } = *f.inst(rterm) else { continue };
        if rt.block == re.block {
            continue;
        }
        let rcond = f.resolve(rcond);
        let rtest = if let Some(i) = f.value_inst(rcond)
            && let InstData::Icmp { cc, args: [a, c] } = *f.inst(i)
        {
            EdgeTest::compare(f, cc, f.resolve(a), f.resolve(c))
        } else {
            EdgeTest::Constant(IntCC::Ne, rcond, 0)
        };

        // Walk up the dominator tree for a `brif` that decides `retest` on both sides.
        let mut cur = dt.idom(retest);
        for _ in 0..16 {
            let Some(head) = cur else { break };
            cur = dt.idom(head);
            let Some(hterm) = f.terminator(head) else { continue };
            let InstData::Brif { cond: hcond, then_dest: ht, else_dest: he } = *f.inst(hterm) else { continue };
            if ht.block == he.block {
                continue;
            }
            let hcond = f.resolve(hcond);
            let (out_t, out_f) = if hcond == rcond {
                (Some(true), Some(false))
            } else {
                (rtest.under(f, hcond, true), rtest.under(f, hcond, false))
            };
            let (Some(out_t), Some(out_f)) = (out_t, out_f) else { continue };
            if out_t == out_f {
                continue;
            }
            // If `retest` is already dominated by one arm of `head`, no join occurred here.
            if (cfg.preds(ht.block) == [head] && dt.dominates(ht.block, retest))
                || (cfg.preds(he.block) == [head] && dt.dominates(he.block, retest))
            {
                continue;
            }

            // Identify the single-entry region `R` = {join, optional detour, retest}.
            let (join, detour) = if retest != head && cfg.preds(retest).len() >= 2 && {
                let preds = cfg.preds(retest);
                // Prefer the 3-block diamond `{join, detour, retest}` over treating `retest` alone as `join`.
                let mut diamond = None;
                if preds.len() == 2 && f.block_params(retest).is_empty() {
                    for (j, d) in [(preds[0], preds[1]), (preds[1], preds[0])] {
                        if j != head
                            && j != retest
                            && d != retest
                            && dt.is_reachable(j)
                            && dt.is_reachable(d)
                            && dt.dominates(head, j)
                            && dt.dominates(j, d)
                            && cfg.preds(d) == [j]
                            && f.block_params(d).is_empty()
                            && let Some(jt) = f.terminator(j)
                            && let InstData::Brif { then_dest: jt1, else_dest: jt2, .. } = *f.inst(jt)
                            && ((jt1.block == d && jt2.block == retest) || (jt1.block == retest && jt2.block == d))
                            && jt1.args.is_empty()
                            && jt2.args.is_empty()
                            && let Some(dt_term) = f.terminator(d)
                            && match *f.inst(dt_term) {
                                InstData::Jump { dest } => dest.block == retest && dest.args.is_empty(),
                                InstData::Invoke { normal, .. } => normal.block == retest && normal.args.is_empty(),
                                _ => false,
                            }
                        {
                            diamond = Some((j, d));
                            break;
                        }
                    }
                }
                diamond.is_none()
            } {
                (retest, None)
            } else if cfg.preds(retest).len() == 1 && f.block_params(retest).is_empty() {
                let j = cfg.preds(retest)[0];
                if j == head || j == retest || !dt.is_reachable(j) || !dt.dominates(head, j) {
                    continue;
                }
                let Some(jt) = f.terminator(j) else { continue };
                let ok_edge = match *f.inst(jt) {
                    InstData::Jump { dest } => dest.block == retest && dest.args.is_empty(),
                    InstData::Brif { then_dest, else_dest, .. } => {
                        (then_dest.block == retest && then_dest.args.is_empty() && else_dest.block != retest)
                            || (else_dest.block == retest && else_dest.args.is_empty() && then_dest.block != retest)
                    }
                    _ => false,
                };
                if !ok_edge {
                    continue;
                }
                (j, None)
            } else if cfg.preds(retest).len() == 2 && f.block_params(retest).is_empty() {
                let preds = cfg.preds(retest);
                let mut found = None;
                for (j, d) in [(preds[0], preds[1]), (preds[1], preds[0])] {
                    if j != head
                        && j != retest
                        && d != retest
                        && dt.is_reachable(j)
                        && dt.is_reachable(d)
                        && dt.dominates(head, j)
                        && dt.dominates(j, d)
                        && cfg.preds(d) == [j]
                        && f.block_params(d).is_empty()
                        && let Some(jt) = f.terminator(j)
                        && let InstData::Brif { then_dest: jt1, else_dest: jt2, .. } = *f.inst(jt)
                        && ((jt1.block == d && jt2.block == retest) || (jt1.block == retest && jt2.block == d))
                        && jt1.args.is_empty()
                        && jt2.args.is_empty()
                        && let Some(dt_term) = f.terminator(d)
                        && match *f.inst(dt_term) {
                            InstData::Jump { dest } => dest.block == retest && dest.args.is_empty(),
                            InstData::Invoke { normal, .. } => normal.block == retest && normal.args.is_empty(),
                            _ => false,
                        }
                    {
                        found = Some((j, d));
                        break;
                    }
                }
                let Some((j, d)) = found else { continue };
                (j, Some(d))
            } else {
                continue;
            };

            let in_r = |blk: Block| blk == join || blk == retest || detour == Some(blk);
            if in_r(rt.block) || in_r(re.block) {
                continue;
            }
            // Never duplicate a loop header or self-looping join.
            if cfg.preds(join).iter().any(|&p| dt.is_reachable(p) && dt.dominates(join, p))
                || cfg.succs(join).contains(&join)
            {
                continue;
            }
            // Check region size and side-effect restrictions.
            let mut r_blocks: SmallVec<[Block; 3]> = SmallVec::new();
            r_blocks.push(join);
            if let Some(d) = detour {
                r_blocks.push(d);
            }
            if retest != join {
                r_blocks.push(retest);
            }
            let mut cost = 0usize;
            let mut r_ok = true;
            for &rb in &r_blocks {
                let is_detour = detour == Some(rb);
                for &i in f.block_insts(rb) {
                    let d = f.inst(i);
                    if matches!(d, InstData::LandingPad) {
                        r_ok = false;
                        break;
                    }
                    if !is_detour
                        && matches!(
                            d,
                            InstData::Call { .. }
                                | InstData::CallIndirect { .. }
                                | InstData::Invoke { .. }
                                | InstData::MemOp { .. }
                        )
                    {
                        r_ok = false;
                        break;
                    }
                    if !matches!(d, InstData::Iconst { .. }) {
                        cost += 1;
                    }
                }
                if is_detour
                    && !f.blocks[rb.index()].cold
                    && f.block_insts(rb).len() > 4
                    && f.block_insts(rb).iter().any(|&i| {
                        matches!(
                            f.inst(i),
                            InstData::Call { .. } | InstData::CallIndirect { .. } | InstData::Invoke { .. }
                        )
                    })
                {
                    r_ok = false;
                }
                if !r_ok || cost > MAX_DUP_REGION_INSTS {
                    r_ok = false;
                    break;
                }
            }
            if !r_ok {
                continue;
            }

            if !has_incoming {
                incoming_edges_into(f, &mut incoming);
                has_incoming = true;
            }
            let home_vec = home.get_or_insert_with(|| inst_blocks(f));

            // `rcond` must not be defined inside `R`.
            if f.value_inst(rcond).is_some_and(|i| in_r(home_vec[i.index()]))
                || matches!(f.value_def(rcond), ValueDef::Param(pb, _) if in_r(pb))
            {
                continue;
            }

            // Classify every incoming edge of `join` as `true` or `false` w.r.t. `head`.
            let ht_only = cfg.preds(ht.block) == [head];
            let he_only = cfg.preds(he.block) == [head];
            let mut true_edges: SmallVec<[(Inst, u32); 4]> = SmallVec::new();
            let mut has_false = false;
            let mut edges_ok = !incoming[join.index()].is_empty();
            for &(pt, e) in &incoming[join.index()] {
                if e == 1 && matches!(f.inst(pt), InstData::Invoke { .. }) {
                    edges_ok = false;
                    break;
                }
                let p = home_vec[pt.index()];
                if !dt.is_reachable(p) || in_r(p) {
                    edges_ok = false;
                    break;
                }
                let side = if p == head {
                    Some(e == 0)
                } else if ht_only && dt.dominates(ht.block, p) {
                    Some(true)
                } else if he_only && dt.dominates(he.block, p) {
                    Some(false)
                } else {
                    None
                };
                match side {
                    Some(true) => true_edges.push((pt, e)),
                    Some(false) => has_false = true,
                    None => {
                        edges_ok = false;
                        break;
                    }
                }
            }
            if !edges_ok || true_edges.is_empty() || !has_false {
                continue;
            }

            // Collect all values defined inside `R`.
            let mut def_in_r: SmallVec<[Value; 16]> = SmallVec::new();
            for &p in f.block_params(join) {
                def_in_r.push(p);
            }
            for &rb in &r_blocks {
                for &i in f.block_insts(rb) {
                    for r in f.inst_results(i) {
                        def_in_r.push(r);
                    }
                }
            }

            let (win_t, win_f) = if out_t { (rt, re) } else { (re, rt) };
            let (s_t, s_f) = (win_t.block, win_f.block);
            let s_t_only = cfg.preds(s_t) == [retest];
            let s_f_only = cfg.preds(s_f) == [retest];

            // Verify every external use of values defined in `R` can be repaired cleanly.
            let mut region_t_blocks: SmallVec<[Block; 8]> = SmallVec::new();
            let mut merge_needs: SmallVec<[(Block, SmallVec<[Value; 4]>); 2]> = SmallVec::new();
            let mut merge_users: SmallVec<[(Block, Block); 8]> = SmallVec::new();
            let mut ssa_ok = true;

            'blocks: for &u in &f.layout {
                if in_r(u) {
                    continue;
                }
                let mut used_vals: SmallVec<[Value; 4]> = SmallVec::new();
                for &i in f.block_insts(u) {
                    f.for_each_arg(i, |v| {
                        let v = f.resolve(v);
                        if def_in_r.contains(&v) && !used_vals.contains(&v) {
                            used_vals.push(v);
                        }
                    });
                }
                if used_vals.is_empty() {
                    continue;
                }
                if !dt.is_reachable(u) {
                    ssa_ok = false;
                    break 'blocks;
                }
                if s_t_only && dt.dominates(s_t, u) {
                    region_t_blocks.push(u);
                } else if s_f_only && dt.dominates(s_f, u) {
                    // Uses on the false side keep original definitions in `R`.
                } else if s_t_only && s_f_only && dt.dominates(join, u) {
                    // Find the post-reconvergence merge block `m` directly under `R`.
                    let mut m = u;
                    while let Some(id) = dt.idom(m) {
                        if in_r(id) {
                            break;
                        }
                        m = id;
                    }
                    if in_r(m) || m == s_t || m == s_f || incoming[m.index()].is_empty() {
                        ssa_ok = false;
                        break 'blocks;
                    }
                    // Every incoming edge to `m` must come strictly from `s_t` or `s_f`.
                    let valid_m = incoming[m.index()].iter().all(|&(qt, qe)| {
                        if qe == 1 && matches!(f.inst(qt), InstData::Invoke { .. }) {
                            return false;
                        }
                        let q = home_vec[qt.index()];
                        dt.is_reachable(q) && (dt.dominates(s_t, q) || dt.dominates(s_f, q))
                    });
                    if !valid_m {
                        ssa_ok = false;
                        break 'blocks;
                    }
                    merge_users.push((u, m));
                    match merge_needs.iter_mut().find(|(mb, _)| *mb == m) {
                        Some((_, vals)) => {
                            for v in used_vals {
                                if !vals.contains(&v) {
                                    vals.push(v);
                                }
                            }
                        }
                        None => merge_needs.push((m, used_vals)),
                    }
                } else {
                    ssa_ok = false;
                    break 'blocks;
                }
            }
            if !ssa_ok {
                continue;
            }

            plan = Some(Plan {
                join,
                detour,
                retest,
                win_t,
                win_f,
                true_edges,
                def_in_r,
                region_t_blocks,
                merge_needs,
                merge_users,
            });
            break 'retest;
        }
    }

    let Some(p) = plan else {
        if incoming.capacity() <= 1 << 16 {
            let _ = THREAD_SCRATCH.try_with(|s| s.borrow_mut().incoming = incoming);
        }
        return false;
    };

    let home_vec = home.unwrap();
    let s_t = p.win_t.block;

    // 1. Create cloned blocks for the `true` path.
    let join_t = f.create_block();
    f.blocks[join_t.index()].cold = f.blocks[p.join.index()].cold;
    let detour_t = p.detour.map(|d| {
        let nb = f.create_block();
        f.blocks[nb.index()].cold = f.blocks[d.index()].cold;
        nb
    });
    let retest_t = if p.retest == p.join {
        join_t
    } else {
        let nb = f.create_block();
        f.blocks[nb.index()].cold = f.blocks[p.retest.index()].cold;
        nb
    };

    let remap_blk = |blk: Block| -> Block {
        if blk == p.join {
            join_t
        } else if Some(blk) == p.detour {
            detour_t.unwrap()
        } else if blk == p.retest {
            retest_t
        } else {
            blk
        }
    };

    let mut val_map: SmallVec<[(Value, Value); 16]> = SmallVec::new();
    let orig_params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(p.join));
    for &op in &orig_params {
        let np = f.append_block_param(join_t, f.value_type(op));
        val_map.push((op, np));
    }

    let map_val = |val_map: &[(Value, Value)], v: Value| -> Value {
        val_map.iter().find(|&&(o, _)| o == v).map_or(v, |&(_, n)| n)
    };

    // 2. Clone instructions in `join`, optional `detour`, and `retest`.
    let mut pairs: SmallVec<[(Block, Block); 3]> = SmallVec::new();
    pairs.push((p.join, join_t));
    if let (Some(d), Some(dt_blk)) = (p.detour, detour_t) {
        pairs.push((d, dt_blk));
    }
    if p.retest != p.join {
        pairs.push((p.retest, retest_t));
    }
    let rterm = f.terminator(p.retest).unwrap();
    for &(orig_b, clone_b) in &pairs {
        let insts: SmallVec<[Inst; 16]> = SmallVec::from_slice(f.block_insts(orig_b));
        for old_i in insts {
            if old_i == rterm {
                let win_t_args: SmallVec<[Value; 4]> =
                    f.list(p.win_t.args).iter().map(|&v| map_val(&val_map, f.resolve(v))).collect();
                let dest = f.block_call(p.win_t.block, &win_t_args);
                let j = f.make_inst(InstData::Jump { dest }, &[]);
                f.copy_loc(old_i, j);
                f.append_inst(clone_b, j);
                continue;
            }
            let data = clone_inst_with_fresh_lists(f, old_i, remap_blk);
            let res_tys: SmallVec<[Type; 2]> = f.inst_results(old_i).map(|v| f.value_type(v)).collect();
            let new_i = f.make_inst(data, &res_tys);
            f.copy_loc(old_i, new_i);
            resolve_args(f, new_i);
            f.map_args(new_i, |v| map_val(&val_map, v));
            f.append_inst(clone_b, new_i);
            let old_res: SmallVec<[Value; 2]> = f.inst_results(old_i).collect();
            let new_res: SmallVec<[Value; 2]> = f.inst_results(new_i).collect();
            for (ov, nv) in old_res.into_iter().zip(new_res) {
                val_map.push((ov, nv));
            }
        }
    }

    // 3. Fold the original `retest`'s terminator to jump unconditionally to `win_f`.
    let win_f_args: SmallVec<[Value; 4]> = f.list(p.win_f.args).iter().map(|&v| f.resolve(v)).collect();
    let win_f_dest = f.block_call(p.win_f.block, &win_f_args);
    f.insts[rterm.index()] = InstData::Jump { dest: win_f_dest };

    // 4. Redirect `true_edges` to `join_t`.
    for &(pt, e) in &p.true_edges {
        edge_mut(f, pt, e as usize).block = join_t;
    }

    // 5. Insert cloned blocks into `f.layout` right after `retest`.
    let mut new_blocks: SmallVec<[Block; 3]> = SmallVec::new();
    new_blocks.push(join_t);
    if let Some(dt_blk) = detour_t {
        new_blocks.push(dt_blk);
    }
    if retest_t != join_t {
        new_blocks.push(retest_t);
    }
    let at = f.layout.iter().position(|&b| b == p.retest).map_or(f.layout.len(), |k| k + 1);
    f.layout.splice(at..at, new_blocks);

    // 6. Rewrite uses in `s_t`'s dominator subtree to the cloned values.
    for &u in &p.region_t_blocks {
        let insts: SmallVec<[Inst; 16]> = SmallVec::from_slice(f.block_insts(u));
        for i in insts {
            let mut hit = false;
            f.for_each_arg(i, |v| hit |= p.def_in_r.contains(&f.resolve(v)));
            if hit {
                if f.inst(i).is_terminator()
                    || f.inst(i).is_call()
                    || matches!(f.inst(i), InstData::Return { .. })
                {
                    clone_lists(f, i);
                }
                resolve_args(f, i);
                f.map_args(i, |v| map_val(&val_map, v));
            }
        }
    }

    // 7. Repair post-reconvergence merge blocks with new block parameters.
    for (m, vals) in &p.merge_needs {
        let mut m_map: SmallVec<[(Value, Value); 4]> = SmallVec::new();
        for &v in vals {
            let np = f.append_block_param(*m, f.value_type(v));
            m_map.push((v, np));
        }
        for &(u, um) in &p.merge_users {
            if um != *m {
                continue;
            }
            let insts: SmallVec<[Inst; 16]> = SmallVec::from_slice(f.block_insts(u));
            for i in insts {
                let mut hit = false;
                f.for_each_arg(i, |v| hit |= vals.contains(&f.resolve(v)));
                if hit {
                    if f.inst(i).is_terminator()
                        || f.inst(i).is_call()
                        || matches!(f.inst(i), InstData::Return { .. })
                    {
                        clone_lists(f, i);
                    }
                    resolve_args(f, i);
                    f.map_args(i, |v| map_val(&m_map, v));
                }
            }
        }
        let t_args: SmallVec<[Value; 4]> = vals.iter().map(|&v| map_val(&val_map, v)).collect();
        for &(qt, qe) in &incoming[m.index()] {
            let q = home_vec[qt.index()];
            let extra = if dt.dominates(s_t, q) { t_args.as_slice() } else { vals.as_slice() };
            append_edge_args(f, qt, qe as usize, extra);
        }
    }

    if incoming.capacity() <= 1 << 16 {
        let _ = THREAD_SCRATCH.try_with(|s| s.borrow_mut().incoming = incoming);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{body, count_ops, interp_check, parse, run_pass_fn, text};
    use forge_interp::Val;
    use forge_ir::verify::verify_module;

    fn run_on_f(src: &str, pass: impl FnOnce(&mut Function) -> bool) -> (Module, Module, bool) {
        let orig = parse(src);
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let changed = pass(m.bodies[id.index()].as_mut().unwrap());
        verify_module(&m).unwrap();
        (orig, m, changed)
    }

    fn run_hot_mask(src: &str, counts: [u64; 4], do_layout: bool) -> (Module, Module, bool, Vec<Block>, Vec<Block>) {
        let orig = parse(src);
        let mut m = orig.clone();
        m.decls.x86_64 = true;
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O3, attrs: None };
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        f.pgo_entry_count = Some(counts[0]);
        f.pgo_block_counts = vec![0; f.blocks.len()];
        for (&blk, c) in f.layout.iter().zip(counts) {
            f.pgo_block_counts[blk.index()] = c;
        }
        if do_layout {
            crate::layout::layout(f, Some(&decls));
        }
        let old_layout = f.layout.clone();
        let old_order = f.emit_order.clone();
        let changed = hot_mask_pairs(f, &cx);
        verify_module(&m).unwrap();
        (orig, m, changed, old_layout, old_order)
    }

    fn check_late_path(src: &str, folds: bool) {
        let orig = parse(src);
        let mut m = orig.clone();
        m.decls.x86_64 = true;
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O3, attrs: None };
        let id = m.decls.func_by_name("f").unwrap();
        let changed = late_path_tests(m.bodies[id.index()].as_mut().unwrap(), &cx);
        assert_eq!(changed, folds, "{}", text(&m, "f"));
        verify_module(&m).unwrap();
        let cases: Vec<Vec<Val>> = (0..=255u8).map(|x| vec![Val::i8(x as i8), Val::i8(49), Val::i8(-19)]).collect();
        interp_check(&orig, &m, "f", &cases);
    }

    fn verify_guards(before: &Module, after: &Module) {
        let mut cases = Vec::new();
        for i in [0, 1, 3, 4, 127, -128, -1] {
            for len in [0, 1, 3, 4, 127, -128, -1] {
                for other in [0, 1, -1] {
                    cases.push(vec![Val::i8(i), Val::i8(len), Val::i8(other)]);
                }
            }
        }
        interp_check(before, after, "f", &cases);
    }

    #[test]
    fn hot_mask_pairs_profile_abi_and_skipped_block_safety() {
        let unk = crate::pgo::PGO_COUNT_UNKNOWN;
        let all_i8: Vec<Vec<Val>> = (0..=255u8).map(|x| vec![Val::i8(x as i8)]).collect();
        for (m1, m2, w1, w2, reach, hit, folds) in [
            (64, 1, true, false, 500, 250, true),
            (64, 3, true, false, 250, 63, true),
            (3, 64, false, true, 750, 562, true),
            (3, 64, true, false, 500, 250, false),
            (64, 65, true, false, 500, 250, false),
            (64, 1, true, false, 249, 125, false),
            (64, 1, true, false, 751, 376, false),
            (64, 1, true, false, 500, 124, false),
            (64, 1, true, false, 500, 376, false),
            (64, 1, true, false, 950, 475, false),
            (64, 1, true, false, unk, 250, false),
            (64, 1, true, false, 500, unk, false),
            (64, 1, false, false, 500, 250, false),
        ] {
            let (a, b) = if w1 { ("block1", "block3") } else { ("block3", "block1") };
            let (c, d) = if w2 { ("block2", "block3") } else { ("block3", "block2") };
            let src = format!(
                "func @f(i8) -> i8 export {{\nblock0(x: i8):\n  m0 = iconst.i8 {m1}\n  flag0 = band x, m0\n  brif flag0, {a}, {b}\n\
block1:\n  m1 = iconst.i8 {m2}\n  flag1 = band x, m1\n  brif flag1, {c}, {d}\nblock2:\n  yes = iconst.i8 7\n  return yes\nblock3:\n  no = iconst.i8 3\n  return no\n}}\n"
            );
            let do_layout = reach != unk && hit != unk;
            let (orig, m, changed, _, old_order) = run_hot_mask(&src, [1000, reach, hit, 1000u64.saturating_sub(hit)], do_layout);
            assert_eq!(changed, folds, "{}", text(&m, "f"));
            if folds {
                let f = body(&m, "f");
                assert_eq!(f.emit_order, old_order.into_iter().filter(|blk| f.layout.contains(blk)).collect::<Vec<_>>());
            }
            interp_check(&orig, &m, "f", &all_i8);
        }

        // Reject memory-fed, still-live, or stack-passed flag predicates.
        let tail = "\n  k0 = iconst.i8 64\n  q0 = band x, k0\n  brif q0, block1, block3\nblock1:\n  k1 = iconst.i8 1\n  q1 = band x, k1\n  brif q1, block3, block2\nblock2:\n  HIT\nblock3:\n  no = iconst.i8 3\n  return no\n}\n";
        for (sig, entry, hit) in [
            ("i64", "block0(p: i64):\n  x = load.i8 notrap p", "yes = iconst.i8 7\n  return yes"),
            ("i8", "block0(x: i8):", "return x"),
            ("i64, i64, i64, i64, i8", "block0(a: i64, b: i64, c: i64, d: i64, x: i8):", "yes = iconst.i8 7\n  return yes"),
        ] {
            let src = format!("func @f({sig}) -> i8 export {{\n{entry}{}", tail.replace("HIT", hit));
            let (_, m, changed, _, _) = run_hot_mask(&src, [1000, 500, 250, 750], true);
            assert!(!changed, "{}", text(&m, "f"));
        }

        // Skipped-block safety: control fuses; side effect, mismatching miss arg, live-out, local hit arg reject.
        let base = "func @f(i8, i8, i8, i64) -> i8 export {\nblock0(x: i8, yes: i8, no: i8, p: i64):\n  k0 = iconst.i8 64\n  q0 = band x, k0\n  brif q0, block1, block3(no)\nblock1:\n  k1 = iconst.i8 1\n  q1 = band x, k1\n  brif q1, block3(no), block2(yes)\nblock2(result: i8):\n  return result\nblock3(miss: i8):\n  return miss\n}\n";
        for (from, to, folds) in [
            ("", "", true),
            ("  brif q1,", "  store volatile q1, p\n  brif q1,", false),
            ("block3(no), block2(yes)", "block3(yes), block2(yes)", false),
            ("return result", "return q1", false),
            ("block2(yes)", "block2(k1)", false),
        ] {
            let src = if from.is_empty() { base.to_string() } else { base.replace(from, to) };
            let (_, m, changed, old_layout, _) = run_hot_mask(&src, [1000, 500, 250, 750], false);
            assert_eq!(changed, folds, "{from} -> {to}\n{}", text(&m, "f"));
            if !folds {
                assert_eq!(body(&m, "f").layout, old_layout);
            }
        }
    }

    #[test]
    fn late_path_tests_masks_select_and_switches() {
        for (gm, qm, inv, folds) in [(7, 3, false, true), (3, 7, true, true), (3, 4, false, false), (3, 7, false, false)] {
            let (yes, no) = if inv { ("block1", "block4") } else { ("block4", "block1") };
            let src = format!(
                "func @f(i8, i8, i8) -> i8 export {{\nblock0(x: i8, y: i8, z: i8):\n  gk = iconst.i8 {gm}\n  g = band x, gk\n  brif g, {yes}, {no}\n\
block1:\n  sum = iadd y, z\n  qk = iconst.i8 {qm}\n  q = band x, qk\n  brif q, block2(sum), block3(sum)\n\
block2(n: i8):\n  k = iconst.i8 5\n  r = iadd n, k\n  return r\nblock3(n3: i8):\n  return n3\nblock4:\n  return x\n}}\n"
            );
            check_late_path(&src, folds);
        }
        check_late_path(
            "func @f(i8, i8, i8) -> i8 export {\nblock0(x: i8, y: i8, z: i8):\n  m = iconst.i8 3\n  g = band x, m\n  brif g, block1, block2\n\
block1:\n  m2 = iconst.i8 7\n  q = band x, m2\n  a = iadd y, z\n  b = isub y, z\n  r = select q, a, b\n  return r\nblock2:\n  return x\n}\n",
            true,
        );
        for (cc, k, folded) in [("ult", 10, true), ("eq", 3, false), ("eq", 11, true)] {
            let src = format!(
                "func @f(i8, i8, i8) -> i8 export {{\nblock0(x: i8, y: i8, z: i8):\n  switch x, block4 [3: block1, 7: block1, 260: block1]\n\
block1:\n  sum = iadd y, z\n  k = iconst.i8 {k}\n  q = icmp {cc} x, k\n  brif q, block2(sum), block3(sum)\n\
block2(n: i8):\n  return n\nblock3(n3: i8):\n  k3 = iconst.i8 5\n  r = iadd n3, k3\n  return r\nblock4:\n  return x\n}}\n"
            );
            check_late_path(&src, folded);
        }
    }

    #[test]
    fn readonly_bounds_on_all_join_edges_eliminate_widened_recheck() {
        let src = r#"
data @bounds local rodata align 4 = "\08\00\00\00\0d\00\00\00"
func @f(i64, i8, i32, i64) -> i64 export {
block0(ptr: i64, route: i8, a: i32, b: i64):
  brif route, block1, block2
block1:
  len1 = load.i32 readonly notrap ptr
  g1 = icmp ult a, len1
  aw = uext.i64 a
  brif g1, block3(aw), block5
block2:
  len2 = load.i32 readonly notrap ptr
  lw2 = uext.i64 len2
  g2 = icmp ule lw2, b
  brif g2, block5, block3(b)
block3(idx: i64):
  len3 = load.i32 readonly notrap ptr
  lw3 = uext.i64 len3
  g3 = icmp ult idx, lw3
  brif g3, block4, block5
block4:
  return idx
block5:
  fail = iconst.i64 100
  return fail
}
"#;
        for (first, rep, expected) in [
            ("len3 = load.i32 readonly notrap ptr", "len3 = load.i32 readonly notrap ptr", true),
            ("len3 = load.i32 readonly notrap ptr", "len3 = load.i32 readonly notrap ptr+4", false),
            ("len3 = load.i32 readonly notrap ptr", "len3 = load.i32 notrap ptr", false),
            ("len3 = load.i32 readonly notrap ptr", "len3 = load.i32 readonly ptr", false),
            ("len3 = load.i32 readonly notrap ptr", "len3 = load.i32 readonly notrap volatile ptr", false),
            ("g2 = icmp ule lw2, b", "g2 = icmp ult lw2, b", false),
            ("g1 = icmp ult a, len1", "g1 = icmp slt a, len1", false),
            ("brif g1, block3(aw), block5", "brif g1, block3(aw), block3(aw)", false),
            ("brif g1, block3(aw), block5", "brif g1, block6, block5\nblock6:\n  jump block3(aw)", true),
            ("brif g2, block5, block3(b)", "brif g2, block5, block7\nblock7:\n  jump block3(b)", true),
        ] {
            let (before, m, changed) = run_on_f(&src.replace(first, rep), redundant_join_bounds);
            assert_eq!(changed, expected, "{rep}");
            let id = before.decls.func_by_name("f").unwrap();
            let data = before.decls.data_by_name("bounds").unwrap();
            for route in [0, 1] {
                for idx in [0, 7, 8, 12, 13, u32::MAX] {
                    let (mut a, mut b) = (forge_interp::Interpreter::new(&before), forge_interp::Interpreter::new(&m));
                    let ia = [Val::u64(a.symbol_addr(Symbol::Data(data))), Val::i8(route), Val::i32(idx as i32), Val::u64(idx.into())];
                    let ib = [Val::u64(b.symbol_addr(Symbol::Data(data))), Val::i8(route), Val::i32(idx as i32), Val::u64(idx.into())];
                    assert_eq!(a.call(id, &ia).unwrap(), b.call(id, &ib).unwrap());
                }
            }
        }
    }

    #[test]
    fn parameter_guard_dominating_length_and_join_rejection() {
        for (guard, target) in [("ugt len, i", Some(0)), ("ule len, i", Some(1)), ("sgt len, i", None)] {
            let src = format!(
                "func @f(i8, i8, i8) -> i8 export {{\nblock0(i: i8, len: i8, other: i8):\n  guard = icmp {guard}\n  brif guard, block1(i, len), block1(other, len)\n\
block1(index: i8, length: i8):\n  in_bounds = icmp ult index, length\n  brif in_bounds, block2(index), block3\nblock2(value: i8):\n  return value\nblock3:\n  result = iconst.i8 42\n  return result\n}}\n"
            );
            let (before, m, changed) = run_on_f(&src, jump_thread);
            let &[entry, merge, ok, fail] = body(&before, "f").layout.as_slice() else { panic!() };
            let f = body(&m, "f");
            assert_eq!(changed, target.is_some(), "{}", text(&m, "f"));
            let term = f.terminator(entry).unwrap();
            assert_eq!(edge(f, term, 0).block, target.map_or(merge, |t| [ok, fail][t]));
            assert_eq!(edge(f, term, 1).block, merge);
            verify_guards(&before, &m);
        }

        for (guard, index, thread) in [
            ("brif len, block1, block2", 0, true),
            ("brif len, block1, block2", 1, false),
            ("brif sufficient, block1, block2", 3, true),
            ("brif sufficient, block1, block2", 4, false),
        ] {
            let src = format!(
                "func @f(i8, i8, i8) -> i8 export {{\nblock0(i: i8, len: i8, other: i8):\n  fixed = iconst.i8 {index}\n  four = iconst.i8 4\n  sufficient = icmp uge len, four\n  {guard}\n\
block1:\n  jump block3(fixed, len)\nblock2:\n  jump block3(i, other)\nblock3(index: i8, length: i8):\n  in_bounds = icmp ult index, length\n  brif in_bounds, block4(index), block5\nblock4(value: i8):\n  return value\nblock5:\n  result = iconst.i8 42\n  return result\n}}\n"
            );
            let (before, m, changed) = run_on_f(&src, jump_thread);
            let ol = &body(&before, "f").layout;
            let (nonempty, merge, ok) = (ol[1], ol[3], ol[4]);
            let f = body(&m, "f");
            assert_eq!(changed, thread, "{}", text(&m, "f"));
            assert_eq!(edge(f, f.terminator(nonempty).unwrap(), 0).block, if thread { ok } else { merge });
            verify_guards(&before, &m);
        }

        // Guard proven on only one side of a join must not thread the join.
        let (before, m, changed) = run_on_f(
            "func @f(i8, i8, i8) -> i8 export {\nblock0(i: i8, len: i8, other: i8):\n  brif other, block1, block2\nblock1:\n  guard = icmp ult i, len\n  brif guard, block3, block4\nblock2:\n  jump block3\nblock3:\n  jump block5(i, len)\nblock4:\n  jump block5(other, len)\nblock5(index: i8, length: i8):\n  in_bounds = icmp ult index, length\n  brif in_bounds, block6(index), block7\nblock6(value: i8):\n  return value\nblock7:\n  result = iconst.i8 42\n  return result\n}\n",
            jump_thread,
        );
        assert!(!changed);
        verify_guards(&before, &m);
    }

    #[test]
    fn known_tag_bits_invoke_constants_and_cloned_body_params() {
        let mut tag_cases = Vec::new();
        for raw in 0..=255u128 {
            for path in [0, 1] {
                tag_cases.push(vec![Val::i8(path), Val::new(Type::I8, raw)]);
            }
        }
        for (op, mask, test, target) in [
            ("bor", 1, "brif tag, block2(tag), block3", Some(2)),
            ("band", 254, "brif tag, block2(tag), block3", None),
            ("bor", 1, "switch tag, block2(tag) [0: block3, 2: block3]", Some(2)),
            ("bor", 1, "switch tag, block2(tag) [0: block3, 3: block3]", None),
        ] {
            let src = format!(
                "func @f(i8, i8) -> i8 export {{\nblock0(path: i8, raw: i8):\n  mask = iconst.i8 {mask}\n  bits = {op} raw, mask\n  brif path, block1(bits), block1(raw)\n\
block1(tag: i8):\n  doubled = iadd tag, tag\n  {test}\nblock2(result: i8):\n  return result\nblock3: cold\n  return doubled\n}}\n"
            );
            let (orig, m, changed) = run_on_f(&src, jump_thread);
            assert_eq!(changed, target.is_some(), "{src}");
            let f = body(&m, "f");
            let head = f.terminator(f.layout[0]).unwrap();
            assert_eq!(edge(f, head, 0).block, Block::new(target.unwrap_or(1)));
            assert_eq!(edge(f, head, 1).block, Block::new(1));
            assert_eq!(f.block_insts(Block::new(3)).len(), 1);
            assert!(f.block_params(Block::new(3)).is_empty());
            interp_check(&orig, &m, "f", &tag_cases);
        }

        // Threaded constants precede an invoke so unwind pads stay valid and still catch.
        let (orig, m, changed) = run_on_f(
            "unwind\ndecl @__forge_test_throw(i64) import\n\
func @maybe(i64) local {\nblock0(ex: i64):\n  brif ex, block1, block2\nblock1:\n  call @__forge_test_throw(ex)\n  trap 1\nblock2:\n  return\n}\n\
func @f(i64, i64) -> i64 export {\nblock0(ex: i64, raw: i64):\n  one = iconst.i64 1\n  tagged = bor raw, one\n  call @maybe(ex)\n  invoke block1(tagged), unwind block4\n\
block1(tag: i64):\n  k = iconst.i64 93\n  brif tag, block2(k), block3\nblock2(v: i64):\n  return v\nblock3:\n  return raw\nblock4: cold\n  exception = landingpad\n  return exception\n}\n",
            jump_thread,
        );
        let of = body(&orig, "f");
        let invoke = of.terminator(of.layout[0]).unwrap();
        let pad = edge(of, invoke, 1);
        let taken = edge(of, of.terminator(edge(of, invoke, 0).block).unwrap(), 0).block;
        let f = body(&m, "f");
        assert!(changed && edge(f, invoke, 0).block == taken && edge(f, invoke, 1) == pad && !forge_ir::unwind::has_invoke_tail(f));
        interp_check(&orig, &m, "f", &[vec![Val::i64(0), Val::i64(2)], vec![Val::i64(71), Val::i64(2)]]);

        // Cloned body value introduces first param use in successor block2.
        let (orig, m, changed) = run_on_f(
            "func @f(i8, i64) -> i64 export {\nblock0(v0: i8, v1: i64):\n  v2 = iconst.i8 1\n  brif v0, block1(v2, v1), block1(v0, v1)\n\
block1(v3: i8, v4: i64):\n  v5 = iadd v4, v4\n  brif v3, block2, block4\nblock2:\n  jump block3\nblock3:\n  return v5\nblock4:\n  return v1\n}\n",
            jump_thread,
        );
        assert!(changed && body(&m, "f").block_params(Block::new(2)).len() == 1);
        interp_check(&orig, &m, "f", &[vec![Val::new(Type::I8, 0), Val::i64(13)], vec![Val::new(Type::I8, 1), Val::i64(13)]]);
    }

    #[test]
    fn dup_correlated_join_fast_path_and_rejects() {
        let fast = "\
decl @do_reserve(i64, i64, i64) import\n\
func @f(i32, i64, i64) -> i64 export {\n\
block0(ch: i32, len: i64, cap: i64):\n  k128 = iconst.i32 128\n  is_ascii = icmp ult ch, k128\n  k1 = iconst.i64 1\n  brif is_ascii, block2(k1), block1\n\
block1:\n  k2 = iconst.i64 2\n  jump block2(k2)\n\
block2(utf8_len: i64):\n  avail = isub cap, len\n  need = icmp ugt utf8_len, avail\n  brif need, block3, block4\n\
block3: cold\n  call @do_reserve(len, cap, utf8_len)\n  jump block4\n\
block4:\n  brif is_ascii, block5, block6\n\
block5:\n  k10 = iconst.i64 10\n  jump block7(k10)\nblock6:\n  k20 = iconst.i64 20\n  jump block7(k20)\n\
block7(tag: i64):\n  new_len = iadd len, utf8_len\n  res = iadd new_len, tag\n  return res\n}\n";
        let (orig, mut m, changed) = run_pass_fn(fast, "f", "jump_thread", crate::OptLevel::O2);
        assert!(changed);
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O2, attrs: None };
        let id = m.decls.func_by_name("f").unwrap();
        crate::run_passes(&["cfg_simplify", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = text(&m, "f");
        assert!(count_ops(&ir, "brif ") == 3 && ir.contains("icmp eq"), "{ir}");
        let mut cases = Vec::new();
        for ch in [0i32, 65, 127, 128, 200] {
            for len in [0i64, 5, 10] {
                for cap in [len + 2, len + 5, 0] {
                    if !(cap >= len && cap - len < if ch < 128 { 1 } else { 2 }) {
                        cases.push(vec![Val::i32(ch), Val::i64(len), Val::i64(cap)]);
                    }
                }
            }
        }
        interp_check(&orig, &m, "f", &cases);

        // Reject loop-header join and hot side-effecting call directly inside join.
        for neg in [
            "func @f(i8, i64) -> i64 export {\nblock0(c: i8, n: i64):\n  k1 = iconst.i64 1\n  brif c, block1(n), block2\nblock2:\n  n2 = iadd n, k1\n  jump block1(n2)\nblock1(i: i64):\n  j = isub i, k1\n  brif j, block1(j), block3\nblock3:\n  brif c, block4, block5\nblock4:\n  return i\nblock5:\n  return j\n}\n",
            "decl @effect(i64) import\nfunc @f(i8, i64) -> i64 export {\nblock0(c: i8, x: i64):\n  k1 = iconst.i64 1\n  k2 = iconst.i64 2\n  brif c, block1(k1), block1(k2)\nblock1(v: i64):\n  call @effect(v)\n  brif c, block2, block3\nblock2:\n  r1 = iadd x, v\n  return r1\nblock3:\n  r2 = isub x, v\n  return r2\n}\n",
        ] {
            assert!(!run_on_f(neg, dup_correlated_join).2);
        }
    }

    #[test]
    fn correlated_eq_uext_and_fold_param_compares() {
        let (orig, m, changed) = run_on_f(
            "func @f(i32, i64, i64) -> i64 export {\nblock0(c: i32, d: i64, max: i64):\n  lt = iconst.i32 60\n  is_lt = icmp eq c, lt\n  brif is_lt, block1, block3(d)\n\
block1:\n  ok = icmp ult d, max\n  brif ok, block2, block3(d)\nblock2:\n  one = iconst.i64 1\n  d1 = iadd d, one\n  jump block3(d1)\n\
block3(d_cur: i64):\n  brif is_lt, block4, block5\nblock4:\n  ten = iconst.i64 10\n  r1 = iadd d_cur, ten\n  return r1\nblock5:\n  return d_cur\n}\n",
            jump_thread,
        );
        assert!(changed && body(&m, "f").layout.len() == 5, "{}", text(&m, "f"));
        let mut eq_cases = Vec::new();
        for c in [59i32, 60, 62] {
            for d in [0i64, 1, 5] {
                for max in [0i64, 2, 5] {
                    eq_cases.push(vec![Val::i32(c), Val::i64(d), Val::i64(max)]);
                }
            }
        }
        interp_check(&orig, &m, "f", &eq_cases);

        // Unsigned guard carries through `uext`; signed `slt` must not.
        let mut ucases = Vec::new();
        for b in [0u128, 1, 127, 128, 255] {
            for o in [0u128, 127, 128, u32::MAX as u128] {
                ucases.push(vec![Val::new(Type::I8, b), Val::new(Type::I32, o)]);
            }
        }
        for (gcc, qcc, bound, should) in [("ult", "ult", 128u32, true), ("ult", "ne", u32::MAX, true), ("slt", "slt", 0u32, false)] {
            let gk = if gcc == "slt" { 0 } else { 128 };
            let src = format!(
                "func @f(i8, i32) -> i32 export {{\nblock0(b: i8, other: i32):\n  k = iconst.i8 {gk}\n  g = icmp {gcc} b, k\n  brif g, block1, block2\n\
block1:\n  ext = uext.i32 b\n  jump block3(ext)\nblock2:\n  jump block3(other)\nblock3(v: i32):\n  lim = iconst.i32 {bound}\n  q = icmp {qcc} v, lim\n  brif q, block4, block5\nblock4:\n  return v\nblock5:\n  z = iconst.i32 0\n  return z\n}}\n"
            );
            let (uo, um, ch) = run_on_f(&src, jump_thread);
            assert_eq!(ch, should, "{src}");
            interp_check(&uo, &um, "f", &ucases);
        }

        // `fold_param_compares`: dominated `Option<char>` None check folds only when no edge passes None.
        let base = "func @f(i8, i8, i8) -> i32 export {\nblock0(sel: i8, a: i8, b: i8):\n  brif sel, block1, block2\nblock1:\n  ea = uext.i32 a\n  jump block3(ea)\nblock2:\n  EDGE2\nblock3(ch: i32):\n  jump block4(sel)\nblock4(s2: i8):\n  none = iconst.i32 4294967295\n  is_some = icmp ne ch, none\n  brif is_some, block5, block6\nblock5:\n  return ch\nblock6:\n  z = iconst.i32 0\n  return z\n}\n";
        let mut fcases = Vec::new();
        for sel in [0i8, 1] {
            for a in [0u128, 65, 255] {
                for b in [0u128, 128, 255] {
                    fcases.push(vec![Val::i8(sel), Val::new(Type::I8, a), Val::new(Type::I8, b)]);
                }
            }
        }
        for (edge2, folds) in [("eb = uext.i32 b\n  jump block3(eb)", true), ("n = iconst.i32 4294967295\n  jump block3(n)", false)] {
            let (fo, fm, ch) = run_on_f(&base.replace("EDGE2", edge2), fold_param_compares);
            assert_eq!(ch, folds);
            interp_check(&fo, &fm, "f", &fcases);
        }
    }

    #[test]
    fn merge_range_checks_folds_signed_branch_chain_with_nonneg_bound() {
        let pos1 = "func @f(i64, i32) -> i64 export {\nblock0(x: i64, w32: i32):\n  n = uext.i64 w32\n  z = iconst.i64 0\n  c1 = icmp sge x, z\n  brif c1, block1, block3\nblock1:\n  c2 = icmp slt x, n\n  brif c2, block2, block3\nblock2:\n  k1 = iconst.i64 1\n  return k1\nblock3:\n  k0 = iconst.i64 0\n  return k0\n}\n";
        let neg = pos1.replace("(i64, i32)", "(i64, i64)").replace("w32: i32):\n  n = uext.i64 w32\n", "n: i64):\n");
        let pos2 = "func @f(i64, i64) -> i64 export {\nblock0(x: i64, n: i64):\n  z = iconst.i64 0\n  cn = icmp sge n, z\n  brif cn, block1, block4\nblock1:\n  c1 = icmp slt x, z\n  brif c1, block4, block2\nblock2:\n  c2 = icmp sge x, n\n  brif c2, block4, block3\nblock3:\n  k1 = iconst.i64 1\n  return k1\nblock4:\n  k0 = iconst.i64 0\n  return k0\n}\n";
        let pos_sext = "func @f(i32, i32) -> i64 export {\nblock0(nr: i32, w32: i32):\n  w64 = uext.i64 w32\n  z = iconst.i32 0\n  c1 = icmp sge nr, z\n  brif c1, block1, block3\nblock1:\n  nr64 = sext.i64 nr\n  c2 = icmp ult nr64, w64\n  brif c2, block2, block3\nblock2:\n  k1 = iconst.i64 1\n  r = iadd nr64, k1\n  return r\nblock3:\n  k0 = iconst.i64 0\n  return k0\n}\n";

        let c1: Vec<Vec<Val>> = [i64::MIN, -1, 0, 1, 4, 5, i64::MAX].into_iter().flat_map(|x| [0u32, 1, 5].into_iter().map(move |w| vec![Val::i64(x), Val::new(Type::I32, w as u128)])).collect();
        let c2: Vec<Vec<Val>> = [-2i64, -1, 0, 1, 5].into_iter().flat_map(|x| [-2i64, -1, 0, 1, 5].into_iter().map(move |n| vec![Val::i64(x), Val::i64(n)])).collect();
        let c4: Vec<Vec<Val>> = [i32::MIN, -1, 0, 1, 5, i32::MAX].into_iter().flat_map(|nr| [0u32, 1, 5, i32::MAX as u32, u32::MAX].into_iter().map(move |w| vec![Val::new(Type::I32, nr as u32 as u128), Val::new(Type::I32, w as u128)])).collect();

        for (src, brifs, cases) in [(pos1, Some(1), &c1[..]), (pos2, Some(2), &c2[..]), (neg.as_str(), None, &c2[..]), (pos_sext, Some(1), &c4[..])] {
            let (orig, m, changed) = run_on_f(src, merge_range_checks);
            assert_eq!(changed, brifs.is_some(), "{}", text(&m, "f"));
            if let Some(n) = brifs {
                let ir = text(&m, "f");
                assert!(count_ops(&ir, "brif ") == n && ir.contains("icmp ult"), "{ir}");
            }
            interp_check(&orig, &m, "f", cases);
        }
    }
}
