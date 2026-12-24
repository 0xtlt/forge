//! Loop rotation for loops whose entry test is decided on entry.
//!
//! ```text
//! p: jump h(0)                         p: jump h(0)
//! h(i): c = icmp slt i, 50             h(i): jump b
//!       brif c, b, exit(i)      =>     b: ...body...
//! b: ...body...                           i2 = i + 1
//!    i2 = i + 1                           c' = icmp slt i2, 50
//!    jump h(i2)                           brif c', h(i2), exit(i2)
//! ```
//!
//! When a chain of small pure header tests folds to "stay" on entry (or is
//! implied by an entry guard), the test chain moves to the end of the single
//! jump latch on next-iteration values. Requires exits only from the chain,
//! one jump latch, and no body uses of chain instructions; post-loop uses of
//! chain values are rewritten to the latch copy.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::fold;
use crate::util::*;

/// Test blocks rotated at once.
const MAX_CHAIN: usize = 3;
/// Instructions in the test chain.
const MAX_CHAIN_INSTS: usize = 12;
const MAX_ROUNDS: usize = 8;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let mut changed = false;
    let mut skip: Vec<Block> = Vec::new();
    for _ in 0..MAX_ROUNDS {
        if !rotate_one(f, &mut skip) {
            break;
        }
        changed = true;
    }
    for _ in 0..MAX_ROUNDS {
        if !simplify_inclusive_range_loop(f) {
            break;
        }
        changed = true;
    }
    for _ in 0..MAX_ROUNDS {
        if !rotate_trivial_nested_brif(f) {
            break;
        }
        changed = true;
    }
    // Remove redundant latch tests after unrolling without duplicating loops.
    if cx.level == crate::OptLevel::O3 && cx.decls.x86_64 && f.opt_size == OptSize::None {
        for _ in 0..MAX_ROUNDS {
            if !fuse_final_update_guard(f) {
                break;
            }
            changed = true;
        }
    }
    changed
}

/// Fuses a counted loop's `i < N-1` update guard with its `i + 1 < N` latch
/// test: header entry establishes `i < N` and the latch preserves it, so on
/// the false guard edge `i == N - 1` and `i + 1 < N` is guaranteed false.
///
/// ```text
/// body:   brif i < N-1, update, latch(old)
/// update: ...; jump latch(new)
/// latch(k): next = i + 1; brif next < N, header(next, k), exit
/// ```
///
/// Branches straight to `exit` on the false guard edge and turns the latch
/// into an unconditional jump. Requires a pure latch with no values escaping
/// or feeding `exit`.
fn fuse_final_update_guard(f: &mut Function) -> bool {
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    for l in &li.loops {
        let h = l.header;
        let preds = cfg.preds(h);
        if preds.len() != 2 {
            continue;
        }
        let Some(&latch) = preds.iter().find(|&&b| dt.dominates(h, b)) else { continue };
        let Some(&pre) = preds.iter().find(|&&b| !dt.dominates(h, b)) else { continue };
        if latch == h {
            continue;
        }
        let Some(lt) = f.terminator(latch) else { continue };
        let InstData::Brif { cond, then_dest: stay, else_dest: exit } = *f.inst(lt) else { continue };
        if stay.block != h || l.blocks.contains(&exit.block) {
            continue;
        }
        let Some(&InstData::Icmp { cc: cc @ (IntCC::Slt | IntCC::Ult), args: [next, bound] }) = f.value_inst_data(cond) else { continue };
        let next = f.resolve(next);
        let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [iv, one] }) = f.value_inst_data(next) else { continue };
        let iv = f.resolve(iv);
        let ValueDef::Param(ih, idx) = f.value_def(iv) else { continue };
        if ih != h || f.resolve(f.list(stay.args)[idx as usize]) != next {
            continue;
        }
        let ty = f.value_type(iv);
        let Some((bt, n)) = iconst_of(f, bound) else { continue };
        if bt != ty || iconst_of(f, one) != Some((ty, 1)) || n == 0 {
            continue;
        }
        // Require positive signed bounds (or nonzero unsigned) so N - 1 cannot wrap.
        if cc == IntCC::Slt && !fold::icmp(IntCC::Sgt, ty, n, 0) {
            continue;
        }
        let Some(pt) = f.terminator(pre) else { continue };
        let InstData::Jump { dest: entry } = *f.inst(pt) else { continue };
        if entry.block != h {
            continue;
        }
        let Some((it, start)) = iconst_of(f, f.list(entry.args)[idx as usize]) else { continue };
        if it != ty || !fold::icmp(cc, ty, start, n) {
            continue;
        }

        let jp = cfg.preds(latch);
        if jp.len() != 2 || f.block_params(latch).is_empty() {
            continue;
        }
        let mut plan = None;
        for &body in jp {
            let update = jp.iter().copied().find(|&b| b != body).unwrap();
            if body == latch || update == latch || body == update || !dt.dominates(h, body) || cfg.preds(update) != [body] {
                continue;
            }
            let (Some(t), Some(u)) = (f.terminator(body), f.terminator(update)) else { continue };
            let InstData::Brif { cond: guard, then_dest: yes, else_dest: no } = *f.inst(t) else { continue };
            if yes.block != update || no.block != latch {
                continue;
            }
            if !matches!(*f.inst(u), InstData::Jump { dest } if dest.block == latch) {
                continue;
            }
            if !matches!(f.value_inst_data(guard), Some(&InstData::Icmp { cc: gc, args: [v, b] }) if gc == cc && f.resolve(v) == iv && iconst_of(f,b) == Some((ty,n-1))) {
                continue;
            }
            plan = Some((t, guard, yes, update));
            break;
        }
        let Some((t, guard, yes, update)) = plan else { continue };
        // Latch must be pure with no params/results escaping or feeding exit.
        let mut locals: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(latch));
        let mut pure = true;
        for &i in f.block_insts(latch) {
            if i != lt && !matches!(*f.inst(i), InstData::Iconst { .. } | InstData::Icmp { .. } | InstData::Binary { op: BinaryOp::Iadd, .. }) {
                pure = false;
                break;
            }
            locals.extend(f.inst_results(i));
        }
        if !pure || f.list(exit.args).iter().any(|&v| locals.contains(&f.resolve(v))) {
            continue;
        }
        let mut escaped = false;
        for &b in &f.layout {
            if b == latch {
                continue;
            }
            for &i in f.block_insts(b) {
                f.for_each_arg(i, |v| escaped |= locals.contains(&f.resolve(v)));
            }
        }
        if escaped {
            continue;
        }
        f.insts[t.index()] = InstData::Brif { cond: guard, then_dest: yes, else_dest: exit };
        f.insts[lt.index()] = InstData::Jump { dest: stay };
        // Latch's sole predecessor is now `update`; propagate its exact PGO count.
        if !f.pgo_block_counts.is_empty() {
            f.pgo_block_counts.resize(f.blocks.len(), crate::pgo::PGO_COUNT_UNKNOWN);
            f.pgo_block_counts[latch.index()] = f.pgo_block_counts[update.index()];
        }
        return true;
    }
    false
}

type Known = SmallVec<[(Value, Type, u128); 12]>;

/// Constant value of `v` on entry (resolving `h`'s params and `known`).
fn entry_const(f: &Function, h: Block, entry_args: &[Value], known: &Known, v: Value) -> Option<(Type, u128)> {
    let v = f.resolve(v);
    if let Some(&(_, t, c)) = known.iter().find(|&&(k, _, _)| k == v) {
        return Some((t, c));
    }
    match f.values[v.index()].def {
        ValueDef::Param(pb, i) if pb == h => const_of(f, f.resolve(*entry_args.get(i as usize)?)),
        ValueDef::Param(..) => None,
        _ => const_of(f, v),
    }
}

fn fold_inst(f: &Function, i: Inst, get: &dyn Fn(Value) -> Option<(Type, u128)>) -> Option<(Type, u128)> {
    let rty = f.value_type(f.first_result(i));
    match *f.inst(i) {
        InstData::Iconst { .. } | InstData::Fconst { .. } => const_of(f, f.first_result(i)),
        InstData::Unary { op, ty, arg } => {
            let (at, x) = get(arg)?;
            Some((ty, fold::unary(op, at, ty, x)?))
        }
        InstData::Binary { op, args: [x, y] } => {
            let (_, a) = get(x)?;
            let (_, b) = get(y)?;
            Some((rty, fold::binary(op, rty, a, b)?))
        }
        InstData::Icmp { cc, args: [x, y] } => {
            let (t, a) = get(x)?;
            let (_, b) = get(y)?;
            Some((rty, fold::icmp(cc, t, a, b) as u128))
        }
        InstData::Fcmp { cc, args: [x, y] } => {
            let (t, a) = get(x)?;
            let (_, b) = get(y)?;
            Some((rty, fold::fcmp(cc, t, a, b) as u128))
        }
        InstData::Select { cond, args: [x, y] } => {
            let (_, c) = get(cond)?;
            get(if c != 0 { x } else { y })
        }
        _ => None,
    }
}

/// Pure header test chain decided to stay on entry, with `then_stays` flags.
fn decided_chain(
    f: &Function,
    cfg: &forge_ir::analysis::Cfg,
    in_loop: &BitSet,
    h: Block,
    entry_args: &[Value],
    guards: [Option<(Value, bool)>; 2],
) -> SmallVec<[(Block, bool); 3]> {
    let mut chain: SmallVec<[(Block, bool); 3]> = SmallVec::new();
    let mut known: Known = SmallVec::new();
    let mut ninsts = 0;
    let mut cur = h;
    loop {
        let insts = f.block_insts(cur);
        let Some((&term, body)) = insts.split_last() else { break };
        ninsts += body.len();
        if ninsts > MAX_CHAIN_INSTS || !body.iter().all(|&i| f.inst(i).is_pure() && f.num_results(i) == 1) {
            break;
        }
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { break };
        let (tin, ein) = (in_loop.contains(then_dest.block.index()), in_loop.contains(else_dest.block.index()));
        if tin == ein {
            break;
        }
        for &i in body {
            let c = fold_inst(f, i, &|v| entry_const(f, h, entry_args, &known, v));
            if let Some((t, c)) = c {
                known.push((f.first_result(i), t, c));
            }
        }
        let c = entry_const(f, h, entry_args, &known, cond).map(|(_, c)| c != 0);
        let Some(c) = c.or_else(|| {
            if cur == h {
                guards.into_iter().flatten().find_map(|g| guarded(f, h, entry_args, cond, g))
            } else {
                None
            }
        }) else {
            break;
        };
        if c != tin {
            break;
        }
        let stay = if tin { then_dest } else { else_dest };
        let s = stay.block;
        if s == h || s == cur || chain.iter().any(|&(x, _)| x == s) || cfg.preds(s) != [cur] {
            break;
        }
        chain.push((cur, tin));
        if chain.len() < MAX_CHAIN && stay.args.is_empty() && f.block_params(s).is_empty() {
            cur = s;
        } else {
            break;
        }
    }
    chain
}

/// Evaluates header `icmp` `cond` on entry when implied or refuted by `guard`.
fn guarded(f: &Function, h: Block, entry_args: &[Value], cond: Value, (g, side): (Value, bool)) -> Option<bool> {
    let ValueDef::Result(i, 0) = f.values[f.resolve(cond).index()].def else { return None };
    let ValueDef::Result(gi, 0) = f.values[f.resolve(g).index()].def else { return None };
    let (&InstData::Icmp { cc, args }, &InstData::Icmp { cc: gcc, args: gargs }) = (f.inst(i), f.inst(gi)) else { return None };
    if !f.block_insts(h).contains(&i) {
        return None;
    }
    let on_entry = |v: Value| match f.values[f.resolve(v).index()].def {
        ValueDef::Param(pb, k) if pb == h => entry_args.get(k as usize).map(|&a| f.resolve(a)),
        ValueDef::Result(d, _) if f.block_insts(h).contains(&d) => None,
        _ => Some(f.resolve(v)),
    };
    let same = |a: Value, ga: Value| {
        let ga = f.resolve(ga);
        let ae = on_entry(a);
        if ae == Some(ga) {
            return true;
        }
        let cmp_a = ae.unwrap_or(a);
        let Some(c) = iconst_of(f, cmp_a) else { return false };
        iconst_of(f, ga) == Some(c) && f.value_type(cmp_a) == f.value_type(ga)
    };
    if same(args[0], gargs[0]) && same(args[1], gargs[1]) {
        if cc == gcc {
            return Some(side);
        }
        if cc == gcc.inverse() {
            return Some(!side);
        }
    }
    if same(args[0], gargs[1]) && same(args[1], gargs[0]) {
        let scc = gcc.swap();
        if cc == scc {
            return Some(side);
        }
        if cc == scc.inverse() {
            return Some(!side);
        }
    }
    None
}

/// Single-predecessor branch condition guarding `p` and whether `p` is the true edge.
fn guard_of(f: &Function, cfg: &forge_ir::analysis::Cfg, p: Block) -> Option<(Value, bool)> {
    let &[g] = cfg.preds(p) else { return None };
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(f.terminator(g)?) else { return None };
    match (then_dest.block == p, else_dest.block == p) {
        (true, false) => Some((cond, true)),
        (false, true) => Some((cond, false)),
        _ => None,
    }
}

fn rotate_one(f: &mut Function, skip: &mut Vec<Block>) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let ana = crate::util::analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    for l in &li.loops {
        let h = l.header;
        if h == entry || skip.contains(&h) {
            continue;
        }
        skip.push(h);
        // One latch ending in a jump, one block entering.
        let mut latches = cfg.preds(h).iter().copied().filter(|&p| dt.dominates(h, p));
        let (Some(latch), None) = (latches.next(), latches.next()) else { continue };
        let mut outside = cfg.preds(h).iter().copied().filter(|&p| !dt.dominates(h, p));
        let (Some(p), None) = (outside.next(), outside.next()) else { continue };
        if !dt.is_reachable(p) || latch == h {
            continue;
        }
        let Some(lterm) = f.terminator(latch) else { continue };
        let InstData::Jump { dest: latch_call } = *f.inst(lterm) else { continue };
        let Some(pterm) = f.terminator(p) else { continue };
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        // The chain decided on every entry edge.
        let mut chain: Option<SmallVec<[(Block, bool); 3]>> = None;
        let pred_guard = guard_of(f, cfg, p);
        for e in 0..num_edges(f, pterm) {
            let bc = edge(f, pterm, e);
            if bc.block != h {
                continue;
            }
            let args: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(bc.args));
            let edge_guard = match *f.inst(pterm) {
                InstData::Brif { cond, then_dest, else_dest } if then_dest.block != else_dest.block => Some((cond, e == 0)),
                _ => None,
            };
            let c = decided_chain(f, cfg, &in_loop, h, &args, [edge_guard, pred_guard]);
            chain = Some(match chain {
                Some(prev) if prev.len() <= c.len() => prev,
                _ => c,
            });
        }
        let Some(chain) = chain else { continue };
        let Some(&(hk, hk_then)) = chain.last() else { continue };
        let in_chain = |b: Block| chain.iter().any(|&(x, _)| x == b);
        let rinsts: SmallVec<[Inst; 12]> = chain
            .iter()
            .flat_map(|&(x, _)| {
                let insts = f.block_insts(x);
                insts[..insts.len() - 1].iter().copied()
            })
            .collect();
        let body_call = edge(f, f.terminator(hk).unwrap(), if hk_then { 0 } else { 1 });
        let b = body_call.block;
        if in_chain(latch) || in_chain(b) {
            continue;
        }
        // The loop is left only from the chain.
        if l.blocks.iter().any(|&x| !in_chain(x) && f.successors(x).iter().any(|s| !in_loop.contains(s.index()))) {
            continue;
        }
        let is_param = |f: &Function, v: Value| matches!(f.values[v.index()].def, ValueDef::Param(pb, _) if pb == h);
        let is_chain_inst = |f: &Function, v: Value| matches!(f.values[v.index()].def, ValueDef::Result(d, _) if rinsts.contains(&d));
        // No chain instruction is used in the body (or on the edge into it).
        let mut bad = f.list(body_call.args).iter().any(|&v| is_chain_inst(f, f.resolve(v)));
        // Blocks past the loop using chain values.
        let mut past: SmallVec<[Block; 4]> = SmallVec::new();
        for &x in &f.layout {
            if in_chain(x) || !dt.is_reachable(x) {
                continue;
            }
            let inside = in_loop.contains(x.index());
            for &i in f.block_insts(x) {
                f.for_each_arg(i, |v| {
                    let v = f.resolve(v);
                    if inside {
                        bad |= is_chain_inst(f, v);
                    } else if (is_param(f, v) || is_chain_inst(f, v)) && !past.contains(&x) {
                        past.push(x);
                    }
                });
            }
            if bad {
                break;
            }
        }
        if bad {
            continue;
        }

        // Copy the chain to the end of the latch, on the latch's values.
        let params: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(h));
        let latch_args: SmallVec<[Value; 8]> = f.list(latch_call.args).iter().map(|&v| f.resolve(v)).collect();
        let mut sub: SmallVec<[(Value, Value); 16]> = params.iter().copied().zip(latch_args.iter().copied()).collect();
        let lookup = |sub: &[(Value, Value)], v: Value| sub.iter().find(|&&(o, _)| o == v).map_or(v, |&(_, n)| n);
        f.blocks[latch.index()].insts.pop();
        let mut at = latch;
        for (k, &(x, then_stays)) in chain.iter().enumerate() {
            let insts: SmallVec<[Inst; 12]> = SmallVec::from_slice(f.block_insts(x));
            let (&term, body) = insts.split_last().unwrap();
            for &i in body {
                let data = *f.inst(i);
                let r = f.first_result(i);
                let (ni, nv) = make1(f, data, f.value_type(r));
                resolve_args(f, ni);
                f.map_args(ni, |a| lookup(&sub, a));
                f.blocks[at.index()].insts.push(ni);
                sub.push((r, nv));
            }
            let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { unreachable!() };
            let (stay, exit) = if then_stays { (then_dest, else_dest) } else { (else_dest, then_dest) };
            let next = if k + 1 < chain.len() {
                let nb = f.create_block();
                let pos = f.layout.iter().position(|&y| y == at).unwrap();
                f.layout.insert(pos + 1, nb);
                f.blocks[nb.index()].cold = f.blocks[stay.block.index()].cold;
                Some(nb)
            } else {
                None
            };
            let stay_call = match next {
                Some(nb) => BlockCall { block: nb, args: ValueList::default() },
                None => {
                    let args = f.make_list(&latch_args);
                    BlockCall { block: h, args }
                }
            };
            let exit_args: SmallVec<[Value; 8]> = f.list(exit.args).iter().map(|&v| lookup(&sub, f.resolve(v))).collect();
            let exit_call = f.block_call(exit.block, &exit_args);
            let cond = lookup(&sub, f.resolve(cond));
            let (then_dest, else_dest) = if then_stays { (stay_call, exit_call) } else { (exit_call, stay_call) };
            let br = f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]);
            f.blocks[at.index()].insts.push(br);
            if let Some(nb) = next {
                at = nb;
            }
        }
        // The header goes straight to the body.
        let body_args: SmallVec<[Value; 8]> = f.list(body_call.args).iter().map(|&v| f.resolve(v)).collect();
        let dest = f.block_call(b, &body_args);
        let j = f.make_inst(InstData::Jump { dest }, &[]);
        f.blocks[h.index()].insts = vec![j];
        // Past the loop, the chain's values are those of the copy.
        for &x in &past {
            for k in 0..f.blocks[x.index()].insts.len() {
                let i = f.blocks[x.index()].insts[k];
                let mut hit = false;
                f.for_each_arg(i, |v| hit |= sub.iter().any(|&(o, _)| o == f.resolve(v)));
                if hit {
                    if f.inst(i).is_terminator() || f.inst(i).is_call() {
                        crate::thread::clone_lists(f, i);
                    }
                    resolve_args(f, i);
                    f.map_args(i, |v| lookup(&sub, v));
                }
            }
        }
        // The other chain blocks are dead now.
        remove_unreachable_blocks(f);
        return true;
    }
    false
}

/// Rotates a nested loop (`depth >= 2`) whose header is a bare `brif` by
/// duplicating the branch into its unconditional-jump predecessors, eliminating
/// the jump over the inner latch on zero-trip iterations.
fn rotate_trivial_nested_brif(f: &mut Function) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    for l in &li.loops {
        if l.depth < 2 {
            continue;
        }
        let h = l.header;
        if h == entry {
            continue;
        }
        let &[term] = f.block_insts(h) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { continue };
        if then_dest.block == else_dest.block {
            continue;
        }
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        let then_in = in_loop.contains(then_dest.block.index());
        let else_in = in_loop.contains(else_dest.block.index());
        if then_in == else_in {
            continue;
        }
        let (stay, exit, then_stays) = if then_in { (then_dest, else_dest, true) } else { (else_dest, then_dest, false) };
        if stay.block == h {
            continue;
        }
        let preds: SmallVec<[Block; 4]> = cfg.preds(h).iter().copied().collect();
        if preds.len() < 2 || preds.len() > 4 {
            continue;
        }
        // Every predecessor must end in a plain jump to `h` (with entry and latch).
        let mut has_entry = false;
        let mut has_latch = false;
        let mut all_jumps = true;
        for &p in &preds {
            if in_loop.contains(p.index()) {
                has_latch = true;
            } else {
                has_entry = true;
            }
            if !matches!(f.terminator(p).map(|t| f.inst(t)), Some(InstData::Jump { dest }) if dest.block == h) {
                all_jumps = false;
                break;
            }
        }
        if !all_jumps || !has_entry || !has_latch {
            continue;
        }
        // Reject if any `h` param escapes outside `l` (`h` will no longer dominate `exit`).
        let params: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(h));
        if !params.is_empty() {
            let mut escapes = false;
            for &b in &f.layout {
                if in_loop.contains(b.index()) || !dt.is_reachable(b) {
                    continue;
                }
                for &i in f.block_insts(b) {
                    f.for_each_arg(i, |v| {
                        let v = f.resolve(v);
                        if params.contains(&v) {
                            escapes = true;
                        }
                    });
                    if escapes {
                        break;
                    }
                }
                if escapes {
                    break;
                }
            }
            if escapes {
                continue;
            }
        }
        let cond = f.resolve(cond);
        let exit_args: SmallVec<[Value; 8]> = f.list(exit.args).iter().map(|&v| f.resolve(v)).collect();
        let exit_block = exit.block;
        let stay_args: SmallVec<[Value; 8]> = f.list(stay.args).iter().map(|&v| f.resolve(v)).collect();
        let stay_block = stay.block;
        let subst_val = |v: Value, pargs: &[Value]| -> Value {
            params.iter().position(|&p| p == v).map_or(v, |idx| pargs[idx])
        };
        for &p in &preds {
            let pt = f.terminator(p).unwrap();
            let InstData::Jump { dest } = *f.inst(pt) else { unreachable!() };
            let pargs: SmallVec<[Value; 8]> = f.list(dest.args).iter().map(|&v| f.resolve(v)).collect();
            let pcond = subst_val(cond, &pargs);
            let pexit_args: SmallVec<[Value; 8]> = exit_args.iter().map(|&v| subst_val(v, &pargs)).collect();
            let stay_call = f.block_call(h, &pargs);
            let exit_call = f.block_call(exit_block, &pexit_args);
            let (td, ed) = if then_stays { (stay_call, exit_call) } else { (exit_call, stay_call) };
            f.insts[pt.index()] = InstData::Brif { cond: pcond, then_dest: td, else_dest: ed };
        }
        let stay_call = f.block_call(stay_block, &stay_args);
        f.insts[term.index()] = InstData::Jump { dest: stay_call };
        return true;
    }
    false
}


/// Simplifies an inclusive-range loop (`start..=end`) from two per-iteration
/// checks (`exhausted`/overflow + `x > end`) into a pre-loop `start > end`
/// guard and a single `x == end` latch test with wrapping `x + 1` (handles
/// unrotated and rotated shapes for signed and unsigned overflow ops).
fn simplify_inclusive_range_loop(f: &mut Function) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());

    // Parse `cmp_b` as a pure `v_cur > end` exit test.
    type CmpBlockInfo = (usize, Value, bool, BlockCall, BlockCall, SmallVec<[Inst; 4]>);
    let parse_cmp_block = |f: &Function,
                           cmp_b: Block,
                           h: Block,
                           in_loop: &BitSet,
                           h_params: &[Value],
                           exh_idx: Option<usize>|
     -> Option<CmpBlockInfo> {
        let insts = f.block_insts(cmp_b);
        let (&term, body) = insts.split_last()?;
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { return None };
        if then_dest.block == else_dest.block {
            return None;
        }
        let then_in = in_loop.contains(then_dest.block.index());
        let else_in = in_loop.contains(else_dest.block.index());
        if then_in == else_in {
            return None;
        }
        let (stay_call, exit_call, exit_is_then) = if then_in {
            (then_dest, else_dest, false)
        } else {
            (else_dest, then_dest, true)
        };
        if stay_call.block == h || stay_call.block == cmp_b || !f.list(stay_call.args).is_empty() {
            return None;
        }
        if !f.block_params(stay_call.block).is_empty() || cfg.preds(stay_call.block) != [cmp_b] {
            return None;
        }
        let cond = f.resolve(cond);
        let ValueDef::Result(cmp_inst, 0) = f.values[cond.index()].def else { return None };
        if !body.contains(&cmp_inst) {
            return None;
        }
        // Only allow the icmp and any pure iconsts in `cmp_b`.
        let mut local_insts: SmallVec<[Inst; 4]> = SmallVec::new();
        for &bi in body {
            if bi == cmp_inst || matches!(f.inst(bi), InstData::Iconst { .. }) {
                local_insts.push(bi);
            } else {
                return None;
            }
        }
        let InstData::Icmp { cc, args: [a0, a1] } = *f.inst(cmp_inst) else { return None };
        let a0 = f.resolve(a0);
        let a1 = f.resolve(a1);
        let ty = f.value_type(a0);
        if !matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64) {
            return None;
        }
        // Exit condition must be strictly `v_cur > end` (unsigned or signed).
        let (v_cur, end, signed) = match (cc, exit_is_then) {
            (IntCC::Ult, true) | (IntCC::Uge, false) => (a1, a0, false),
            (IntCC::Ugt, true) | (IntCC::Ule, false) => (a0, a1, false),
            (IntCC::Slt, true) | (IntCC::Sge, false) => (a1, a0, true),
            (IntCC::Sgt, true) | (IntCC::Sle, false) => (a0, a1, true),
            _ => return None,
        };
        let cur_idx = h_params.iter().position(|&p| p == v_cur)?;
        if exh_idx == Some(cur_idx) {
            return None;
        }
        // `end` must be loop-invariant (either a constant or defined outside `in_loop`).
        let end_inv = match f.values[end.index()].def {
            ValueDef::Param(pb, _) => !in_loop.contains(pb.index()),
            ValueDef::Result(di, _) => {
                matches!(f.inst(di), InstData::Iconst { .. })
                    || f.layout.iter().any(|&b| !in_loop.contains(b.index()) && f.block_insts(b).contains(&di))
            }
            ValueDef::Alias(_) => false,
        };
        if !end_inv {
            return None;
        }
        Some((cur_idx, end, signed, stay_call, exit_call, local_insts))
    };

    for l in &li.loops {
        let h = l.header;
        if h == entry {
            continue;
        }
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        // No block other than `h` may be entered from outside the loop.
        if l.blocks.iter().any(|&b| b != h && cfg.preds(b).iter().any(|p| !in_loop.contains(p.index()))) {
            continue;
        }
        let mut entries: SmallVec<[Block; 2]> = SmallVec::new();
        let mut latches: SmallVec<[Block; 2]> = SmallVec::new();
        for &p in cfg.preds(h) {
            if in_loop.contains(p.index()) {
                latches.push(p);
            } else {
                entries.push(p);
            }
        }
        if entries.is_empty() || latches.len() != 1 {
            continue;
        }
        let latch_pred = latches[0];
        let h_params: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(h));
        if h_params.is_empty() {
            continue;
        }

        // Match Shape A (unrotated: `h` tests `v_exh`, then `cmp_b`) or Shape B (rotated).
        let (exh_idx, cmp_b, cur_idx, end, signed, body_b, exit_h, cmp_local_insts, latch_b, ov_inst, ov_block, back_args, exit_l_opt, skip_bridge) = {
            let h_insts = f.block_insts(h);
            // Try Shape A first: `h` has only `brif v_exh, exit_h, cmp_b`.
            let shape_a = (|| {
                let &[h_term] = h_insts else { return None };
                let InstData::Brif { cond, then_dest, else_dest } = *f.inst(h_term) else { return None };
                let v_exh = f.resolve(cond);
                let exh_idx = h_params.iter().position(|&p| p == v_exh)?;
                if f.value_type(v_exh) != Type::I8 {
                    return None;
                }
                if in_loop.contains(then_dest.block.index()) || !in_loop.contains(else_dest.block.index()) {
                    return None;
                }
                let cmp_b = else_dest.block;
                if cmp_b == h || !f.list(else_dest.args).is_empty() || !f.block_params(cmp_b).is_empty() || cfg.preds(cmp_b) != [h] {
                    return None;
                }
                // Every outside entry must pass 0 for `v_exh` (directly or via non-loop param).
                let is_zero_i8 = |val: Value| -> bool {
                    let v = f.resolve(val);
                    if iconst_of(f, v) == Some((Type::I8, 0)) {
                        return true;
                    }
                    if let ValueDef::Param(pb, pk) = f.values[v.index()].def
                        && !in_loop.contains(pb.index())
                        && !cfg.preds(pb).is_empty()
                    {
                        return cfg.preds(pb).iter().all(|&pp| {
                            let Some(pt) = f.terminator(pp) else { return false };
                            let mut any = false;
                            for pe in 0..num_edges(f, pt) {
                                let pbc = edge(f, pt, pe);
                                if pbc.block == pb {
                                    any = true;
                                    let Some(&pa) = f.list(pbc.args).get(pk as usize) else { return false };
                                    if iconst_of(f, f.resolve(pa)) != Some((Type::I8, 0)) {
                                        return false;
                                    }
                                }
                            }
                            any
                        });
                    }
                    false
                };
                for &ep in &entries {
                    let et = f.terminator(ep)?;
                    let mut saw = false;
                    for e in 0..num_edges(f, et) {
                        let bc = edge(f, et, e);
                        if bc.block == h {
                            saw = true;
                            let arg = f.resolve(*f.list(bc.args).get(exh_idx)?);
                            if !is_zero_i8(arg) {
                                return None;
                            }
                        }
                    }
                    if !saw {
                        return None;
                    }
                }
                let (cur_idx, end, signed, stay_call, exit_c, local_insts) =
                    parse_cmp_block(f, cmp_b, h, &in_loop, &h_params, Some(exh_idx))?;
                if exit_c.block != then_dest.block {
                    return None;
                }
                let ea_h: SmallVec<[Value; 8]> = f.list(then_dest.args).iter().map(|&v| f.resolve(v)).collect();
                let ea_c: SmallVec<[Value; 8]> = f.list(exit_c.args).iter().map(|&v| f.resolve(v)).collect();
                if ea_h != ea_c {
                    return None;
                }
                if latch_pred == h || latch_pred == cmp_b {
                    return None;
                }
                let lt = f.terminator(latch_pred)?;
                let InstData::Jump { dest } = *f.inst(lt) else { return None };
                if dest.block != h {
                    return None;
                }
                let back_args: SmallVec<[Value; 8]> = f.list(dest.args).iter().map(|&v| f.resolve(v)).collect();
                if back_args.len() != h_params.len() {
                    return None;
                }
                let v_next = back_args[cur_idx];
                let v_ov = back_args[exh_idx];
                let ValueDef::Result(ov_inst, 0) = f.values[v_next.index()].def else { return None };
                if !matches!(f.values[v_ov.index()].def, ValueDef::Result(i, 1) if i == ov_inst) {
                    return None;
                }
                let ov_block = l.blocks.iter().copied().find(|&b| f.block_insts(b).contains(&ov_inst))?;
                if !dt.dominates(ov_block, latch_pred) {
                    return None;
                }
                Some((Some(exh_idx), cmp_b, cur_idx, end, signed, stay_call.block, then_dest, local_insts, latch_pred, ov_inst, ov_block, back_args, None, None))
            })();

            if let Some(res) = shape_a {
                res
            } else {
                // Try Shape B: `h` is the `cmp` block and latch branches on `v_ov`.
                let Some((cur_idx, end, signed, stay_call, exit_h, local_insts)) =
                    parse_cmp_block(f, h, h, &in_loop, &h_params, None)
                else {
                    continue;
                };
                // Match latch `brif v_ov, exit_l, h(...)` directly or via single-pred jump bridge.
                let Some((latch_b, exit_l, back_args, skip_bridge, v_ov)) = (|| {
                    let lt = f.terminator(latch_pred)?;
                    match *f.inst(lt) {
                        InstData::Brif { cond, then_dest, else_dest } => {
                            if else_dest.block == h && !in_loop.contains(then_dest.block.index()) {
                                let ba: SmallVec<[Value; 8]> = f.list(else_dest.args).iter().map(|&v| f.resolve(v)).collect();
                                Some((latch_pred, then_dest, ba, None, f.resolve(cond)))
                            } else {
                                None
                            }
                        }
                        InstData::Jump { dest } if dest.block == h && f.block_insts(latch_pred).len() == 1 && f.block_params(latch_pred).is_empty() && cfg.preds(latch_pred).len() == 1 => {
                            let bp = cfg.preds(latch_pred)[0];
                            if !in_loop.contains(bp.index()) || bp == h {
                                return None;
                            }
                            let bt = f.terminator(bp)?;
                            let InstData::Brif { cond, then_dest, else_dest } = *f.inst(bt) else { return None };
                            if else_dest.block == latch_pred && f.list(else_dest.args).is_empty() && !in_loop.contains(then_dest.block.index()) {
                                let ba: SmallVec<[Value; 8]> = f.list(dest.args).iter().map(|&v| f.resolve(v)).collect();
                                Some((bp, then_dest, ba, Some(latch_pred), f.resolve(cond)))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                })() else {
                    continue;
                };
                if latch_b == h || back_args.len() != h_params.len() {
                    continue;
                }
                let v_next = back_args[cur_idx];
                let ValueDef::Result(ov_inst, 0) = f.values[v_next.index()].def else { continue };
                if !matches!(f.values[v_ov.index()].def, ValueDef::Result(i, 1) if i == ov_inst) {
                    continue;
                }
                let Some(ov_block) = l.blocks.iter().copied().find(|&b| f.block_insts(b).contains(&ov_inst)) else {
                    continue;
                };
                if !dt.dominates(ov_block, latch_b) {
                    continue;
                }
                // `exit_l` must match `exit_h` with `h_params` substituted by `back_args`.
                if exit_l.block != exit_h.block {
                    continue;
                }
                let eh_args = f.list(exit_h.args);
                let el_args = f.list(exit_l.args);
                if eh_args.len() != el_args.len() {
                    continue;
                }
                let sub_match = eh_args.iter().zip(el_args.iter()).all(|(&a, &b)| {
                    let a = f.resolve(a);
                    let b = f.resolve(b);
                    let expected = h_params.iter().position(|&p| p == a).map_or(a, |k| back_args[k]);
                    expected == b
                });
                if !sub_match {
                    continue;
                }
                (None, h, cur_idx, end, signed, stay_call.block, exit_h, local_insts, latch_b, ov_inst, ov_block, back_args, Some(exit_l), skip_bridge)
            }
        };

        // Check `ov_inst` is `uadd_overflow(v_cur, 1)` (unsigned) or `sadd_overflow(v_cur, 1)` (signed).
        let v_cur = h_params[cur_idx];
        let v_ty = f.value_type(v_cur);
        let want_op = if signed { OverflowOp::Sadd } else { OverflowOp::Uadd };
        let InstData::Overflow { op, args: [oa0, oa1] } = *f.inst(ov_inst) else { continue };
        if op != want_op {
            continue;
        }
        let oa0 = f.resolve(oa0);
        let oa1 = f.resolve(oa1);
        let one_val = if oa0 == v_cur && iconst_of(f, oa1) == Some((v_ty, 1)) {
            oa1
        } else if oa1 == v_cur && iconst_of(f, oa0) == Some((v_ty, 1)) {
            oa0
        } else {
            continue;
        };
        let (v_next, v_ov) = {
            let mut ov_res = f.inst_results(ov_inst);
            (ov_res.next().unwrap(), ov_res.next().unwrap())
        };

        // `exit_h.args` must not reference `v_cur` or `v_exh`.
        let v_exh_opt = exh_idx.map(|k| h_params[k]);
        if f.list(exit_h.args).iter().any(|&a| {
            let a = f.resolve(a);
            a == v_cur || v_exh_opt == Some(a)
        }) {
            continue;
        }

        // Verify uses: no external use of `h_params` or `cmp_local_insts`; `v_exh`/`v_ov`
        // only feed their terminators; track whether `v_next` is used outside backedge.
        let h_term = f.terminator(h).unwrap();
        let latch_term = f.terminator(latch_b).unwrap();
        let bridge_term = skip_bridge.and_then(|b| f.terminator(b));
        let mut bad = false;
        let mut next_used_in_body = false;
        for &b in &f.layout {
            if !dt.is_reachable(b) {
                continue;
            }
            let inside = in_loop.contains(b.index());
            for &i in f.block_insts(b) {
                f.for_each_arg(i, |raw| {
                    let v = f.resolve(raw);
                    if !inside {
                        if h_params.contains(&v) {
                            bad = true;
                        }
                        if cmp_local_insts.iter().any(|&ci| f.inst_results(ci).any(|r| r == v)) {
                            bad = true;
                        }
                    } else if b != cmp_b && cmp_local_insts.iter().any(|&ci| f.inst_results(ci).any(|r| r == v)) {
                        bad = true;
                    }
                    if v_exh_opt == Some(v) && i != h_term {
                        bad = true;
                    }
                    if v == v_ov && i != latch_term {
                        bad = true;
                    }
                    if v == v_next {
                        let is_back_only = match skip_bridge {
                            Some(_) => Some(i) == bridge_term,
                            None => i == latch_term,
                        };
                        if !is_back_only {
                            next_used_in_body = true;
                        }
                    }
                });
            }
            if bad {
                break;
            }
        }
        if bad {
            continue;
        }
        // Ensure `v_ov` is not forwarded in `back_args` or `exit_l`.
        if let Some(ei) = exh_idx {
            if back_args.iter().enumerate().any(|(k, &v)| k != ei && v == v_ov) {
                continue;
            }
        } else {
            if back_args.contains(&v_ov) || exit_l_opt.is_some_and(|el| f.list(el.args).iter().any(|&a| f.resolve(a) == v_ov)) {
                continue;
            }
        }

        // Rewrite: drop `exh_idx`, move header params to `body_b`, turn `h` into entry guard.
        let kept_idx: SmallVec<[usize; 8]> = (0..h_params.len()).filter(|&k| Some(k) != exh_idx).collect();
        let kept_h_params: SmallVec<[Value; 8]> = kept_idx.iter().map(|&k| h_params[k]).collect();

        // 1. Add mirroring block params to `body_b` (the new loop header).
        let mut body_params: SmallVec<[Value; 8]> = SmallVec::with_capacity(kept_h_params.len());
        for &hp in &kept_h_params {
            let bp = f.append_block_param(body_b, f.value_type(hp));
            body_params.push(bp);
        }
        let body_cur = body_params[kept_idx.iter().position(|&k| k == cur_idx).unwrap()];
        let map_h_to_body = |v: Value| -> Value {
            kept_h_params.iter().position(|&hp| hp == v).map_or(v, |k| body_params[k])
        };

        // 2. Rewrite all uses of `kept_h_params` inside `in_loop \ {h, cmp_b}` to `body_params`.
        for &b in &l.blocks {
            if b == h || b == cmp_b {
                continue;
            }
            for k in 0..f.blocks[b.index()].insts.len() {
                let i = f.blocks[b.index()].insts[k];
                let mut hit = false;
                f.for_each_arg(i, |a| hit |= kept_h_params.contains(&f.resolve(a)));
                if hit {
                    if f.inst(i).is_terminator() || f.inst(i).is_call() {
                        crate::thread::clone_lists(f, i);
                    }
                    resolve_args(f, i);
                    f.map_args(i, &map_h_to_body);
                }
            }
        }

        // 3. Rewrite outside entry edges to `h`: drop `exh_idx` if Shape A.
        if let Some(ei) = exh_idx {
            for &ep in &entries {
                let et = f.terminator(ep).unwrap();
                crate::thread::clone_lists(f, et);
                for e in 0..num_edges(f, et) {
                    let bc = edge(f, et, e);
                    if bc.block == h {
                        let new_args: SmallVec<[Value; 8]> = f
                            .list(bc.args)
                            .iter()
                            .enumerate()
                            .filter(|&(k, _)| k != ei)
                            .map(|(_, &v)| f.resolve(v))
                            .collect();
                        let new_bc = f.block_call(h, &new_args);
                        *edge_mut(f, et, e) = new_bc;
                    }
                }
            }
            f.blocks[h.index()].params.remove(ei);
            for (k, &pv) in f.blocks[h.index()].params.iter().enumerate().skip(ei) {
                f.values[pv.index()].def = ValueDef::Param(h, k as u16);
            }
        }

        // 4. Rebuild `h` as pre-loop guard to `exit_h` or `body_b(kept_h_params)`.
        let exit_h_args: SmallVec<[Value; 8]> = f.list(exit_h.args).iter().map(|&v| f.resolve(v)).collect();
        let exit_h_call = f.block_call(exit_h.block, &exit_h_args);
        let body_entry_call = f.block_call(body_b, &kept_h_params);
        if cmp_b != h {
            // Move pure `cmp_local_insts` from `cmp_b` to `h`, and rewrite `brif`.
            let cmp_term = f.terminator(cmp_b).unwrap();
            let InstData::Brif { cond, then_dest, .. } = *f.inst(cmp_term) else { unreachable!() };
            let exit_is_then = !in_loop.contains(then_dest.block.index());
            let (then_d, else_d) = if exit_is_then { (exit_h_call, body_entry_call) } else { (body_entry_call, exit_h_call) };
            let new_br = f.make_inst(InstData::Brif { cond: f.resolve(cond), then_dest: then_d, else_dest: else_d }, &[]);
            let mut new_h_insts: Vec<Inst> = cmp_local_insts.into_iter().collect();
            new_h_insts.push(new_br);
            f.blocks[h.index()].insts = new_h_insts;
            f.blocks[cmp_b.index()].insts.clear();
        } else {
            let h_term = f.terminator(h).unwrap();
            crate::thread::clone_lists(f, h_term);
            let InstData::Brif { then_dest, .. } = *f.inst(h_term) else { unreachable!() };
            let stay_edge = if in_loop.contains(then_dest.block.index()) { 0 } else { 1 };
            *edge_mut(f, h_term, stay_edge) = body_entry_call;
        }

        // 5. Replace `ov_inst` with `iadd(body_cur, 1)` (in place if used in body, else sunk).
        let (new_next, sunk_add_inst) = if next_used_in_body {
            let (add_i, add_v) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [body_cur, one_val] }, v_ty);
            let pos = f.blocks[ov_block.index()].insts.iter().position(|&i| i == ov_inst).unwrap();
            f.blocks[ov_block.index()].insts[pos] = add_i;
            // Alias `v_next` -> `add_v` everywhere.
            f.values[v_next.index()].def = ValueDef::Alias(add_v);
            (add_v, None)
        } else {
            let pos = f.blocks[ov_block.index()].insts.iter().position(|&i| i == ov_inst).unwrap();
            f.blocks[ov_block.index()].insts.remove(pos);
            let (one_i, one_v) = make1(f, InstData::Iconst { ty: v_ty, imm: 1 }, v_ty);
            let (add_i, add_v) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [body_cur, one_v] }, v_ty);
            f.values[v_next.index()].def = ValueDef::Alias(add_v);
            (add_v, Some((one_i, add_i)))
        };

        // 6. Rewrite `latch_b` to exit on `body_cur == end` and otherwise loop to `body_b`.
        let new_back_args: SmallVec<[Value; 8]> = kept_idx
            .iter()
            .map(|&k| {
                if k == cur_idx {
                    new_next
                } else {
                    map_h_to_body(f.resolve(back_args[k]))
                }
            })
            .collect();
        let exit_l_args: SmallVec<[Value; 8]> = if let Some(el) = exit_l_opt {
            f.list(el.args).iter().map(|&v| map_h_to_body(f.resolve(v))).collect()
        } else {
            exit_h_args
                .iter()
                .map(|&a| {
                    h_params
                        .iter()
                        .position(|&p| p == a)
                        .map_or(a, |k| map_h_to_body(f.resolve(back_args[k])))
                })
                .collect()
        };
        let exit_l_call = f.block_call(exit_h.block, &exit_l_args);
        let body_back_call = f.block_call(body_b, &new_back_args);
        let (cmp_i, cmp_v) = make1(f, InstData::Icmp { cc: IntCC::Eq, args: [body_cur, end] }, Type::I8);
        let new_latch_br = f.make_inst(InstData::Brif { cond: cmp_v, then_dest: exit_l_call, else_dest: body_back_call }, &[]);
        f.blocks[latch_b.index()].insts.pop();
        if let Some((one_i, add_i)) = sunk_add_inst {
            f.blocks[latch_b.index()].insts.push(one_i);
            f.blocks[latch_b.index()].insts.push(add_i);
        }
        f.blocks[latch_b.index()].insts.push(cmp_i);
        f.blocks[latch_b.index()].insts.push(new_latch_br);

        remove_unreachable_blocks(f);
        // Resolve `v_next -> add_v` aliases left for body uses before later passes (`compact`).
        resolve_aliases(f);
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptLevel;
    use crate::test_util::{body, count_ops, interp_check, parse, run_pass_fn, run_passes_fn, text};
    use forge_interp::Val;

    fn fuse(m: &mut Module) -> bool {
        let id = m.decls.func_by_name("rounds").unwrap();
        let changed = fuse_final_update_guard(m.bodies[id.index()].as_mut().unwrap());
        forge_ir::verify::verify_module(m).unwrap();
        changed
    }

    #[test]
    fn final_update_guard_fuses_only_when_latch_is_unobservable() {
        let src = "\
func @rounds(i32) -> i32 export {\n\
block0(seed: i32):\n  z = iconst.i32 0\n  jump block1(z, seed)\n\
block1(i: i32, key: i32):\n  result = bxor key, i\n  nine = iconst.i32 9\n  g = icmp slt i, nine\n  brif g, block2, block3(key)\n\
block2:\n  bump = iconst.i32 13\n  updated = iadd key, bump\n  jump block3(updated)\n\
block3(k: i32):\n  one = iconst.i32 1\n  next = iadd i, one\n  ten = iconst.i32 10\n  more = icmp slt next, ten\n  brif more, block1(next, k), block4(result)\n\
block4(out: i32):\n  return out\n}";
        let orig = parse(src);
        let mut m = orig.clone();
        assert!(fuse(&mut m) && !fuse(&mut m));
        assert_eq!(count_ops(&text(&m, "rounds"), "brif "), 1);
        let cases = |xs: &[i32]| xs.iter().map(|&x| vec![Val::i32(x)]).collect::<Vec<_>>();
        interp_check(&orig, &m, "rounds", &cases(&[0, 1, -1, i32::MIN, i32::MAX, 0x1357_2468]));

        // Signed and unsigned near-boundary bounds without speculating wrap.
        for variant in [
            src.replace("icmp slt", "icmp ult"),
            src.replace("z = iconst.i32 0", "z = iconst.i32 2147483645")
                .replace("nine = iconst.i32 9", "nine = iconst.i32 2147483646")
                .replace("ten = iconst.i32 10", "ten = iconst.i32 2147483647"),
            src.replace("icmp slt", "icmp ult")
                .replace("z = iconst.i32 0", "z = iconst.i32 4294967293")
                .replace("nine = iconst.i32 9", "nine = iconst.i32 4294967294")
                .replace("ten = iconst.i32 10", "ten = iconst.i32 4294967295"),
        ] {
            let before = parse(&variant);
            let mut after = before.clone();
            assert!(fuse(&mut after), "{variant}");
            interp_check(&before, &after, "rounds", &cases(&[0, -1, i32::MIN, i32::MAX]));
        }

        // Profiled latch count inherits only its remaining `update` edge (incl. 0 / UNKNOWN / partial).
        let id = orig.decls.func_by_name("rounds").unwrap();
        let nblocks = body(&orig, "rounds").blocks.len();
        let latch = body(&orig, "rounds").layout[3];
        for (counts, want) in [
            (vec![1, 10, 9, 10, 1], 9),
            (vec![1, 10, 0, 10, 1], 0),
            (vec![1, 10, crate::pgo::PGO_COUNT_UNKNOWN, 10, 1], crate::pgo::PGO_COUNT_UNKNOWN),
            (vec![1, 10], crate::pgo::PGO_COUNT_UNKNOWN),
        ] {
            let mut profiled = orig.clone();
            let f = profiled.bodies[id.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(1);
            f.pgo_block_counts = counts.clone();
            assert!(fuse(&mut profiled));
            let mut expected = counts;
            expected.resize(nblocks, crate::pgo::PGO_COUNT_UNKNOWN);
            expected[latch.index()] = want;
            assert_eq!(body(&profiled, "rounds").pgo_block_counts, expected);
        }

        // Reject escaping latch values, mismatched bounds/steps, multi-entry headers, and effects.
        for bad in [
            src.replace("block4(result)", "block4(k)"),
            src.replace("block4(result)", "block4(next)"),
            src.replace("nine = iconst.i32 9", "nine = iconst.i32 8"),
            src.replace("z = iconst.i32 0", "z = iconst.i32 2147483647"),
            src.replace("one = iconst.i32 1", "one = iconst.i32 2"),
            src.replace("ten = iconst.i32 10", "ten = iconst.i32 0"),
            src.replace("jump block1(z, seed)", "brif seed, block1(z, seed), block5")
                .replace("return out", "return out\nblock5:\n  jump block1(z, seed)"),
            src.replace("func @rounds(i32)", "func @rounds(i32, i64)")
                .replace("block0(seed: i32):", "block0(seed: i32, ptr: i64):")
                .replace("one = iconst.i32 1", "store k, ptr\n  one = iconst.i32 1"),
        ] {
            let mut m = parse(&bad);
            assert!(!fuse(&mut m), "{bad}");
        }
    }

    #[test]
    fn rotates_trivial_nested_brif_header() {
        let src = "\
func @scan_bits(i64, i32) -> i64 export {\n\
block0(n: i64, seed: i32):\n  z = iconst.i64 0\n  jump block1(z, z)\n\
block1(i: i64, acc: i64):\n  done = icmp uge i, n\n  brif done, block6(acc), block2\n\
block2:\n  i32v = trunc.i32 i\n  mask0 = bxor i32v, seed\n  jump block3(mask0, acc)\n\
block3(mask: i32, a: i64):\n  brif mask, block4, block5(a)\n\
block4:\n  one64 = iconst.i64 1\n  a1 = iadd a, one64\n  m1 = iconst.i32 -1\n  pm = iadd mask, m1\n  next_mask = band mask, pm\n  jump block3(next_mask, a1)\n\
block5(a_out: i64):\n  one = iconst.i64 1\n  i1 = iadd i, one\n  jump block1(i1, a_out)\n\
block6(res: i64):\n  return res\n}";
        let (orig, _, changed) = run_pass_fn(src, "scan_bits", "rotate", OptLevel::O3);
        assert!(changed);
        let (_, m) = run_passes_fn(src, "scan_bits", &["rotate", "cfg_simplify"], OptLevel::O3);
        assert!(text(&m, "scan_bits").contains("brif "));
        let cases: Vec<Vec<Val>> = [(0u64, 0u32), (1, 0), (5, 0b10101), (8, 0)]
            .into_iter()
            .map(|(n, s)| vec![Val::u64(n), Val::i32(s as i32)])
            .collect();
        interp_check(&orig, &m, "scan_bits", &cases);
    }

    #[test]
    fn simplifies_inclusive_range_loops_without_aliases() {
        let incl = |name: &str, sig: &str, params: &str, ty: &str, body_ir: &str| {
            format!(
                "func @{name}(i8, i8{sig}) -> {ty} export {{\n\
                 block0(start: i8, end: i8{params}):\n  z8 = iconst.i8 0\n  z = iconst.{ty} 0\n  jump block1(start, z8, z)\n\
                 block1(x: i8, exh: i8, acc: {ty}):\n  brif exh, block6(acc), block2\n\
                 block2:\n  gt = icmp ugt x, end\n  brif gt, block6(acc), block3\n\
                 block3:\n  one = iconst.i8 1\n  nx, ov = uadd_overflow x, one\n{body_ir}\n\
                 block6(res: {ty}):\n  return res\n}}"
            )
        };
        let pairs: Vec<Vec<Val>> = [(0u8, 0u8), (0, 5), (5, 3), (253, 255), (255, 255), (255, 0)]
            .into_iter()
            .map(|(s, e)| vec![Val::i8(s as i8), Val::i8(e as i8)])
            .collect();
        let triples: Vec<Vec<Val>> = [(0u8, 0u8, 0u8), (0, 5, 3), (5, 3, 4), (253, 255, 254), (255, 255, 255), (255, 0, 255), (250, 255, 7)]
            .into_iter()
            .map(|(s, e, k)| vec![Val::i8(s as i8), Val::i8(e as i8), Val::i8(k as i8)])
            .collect();
        let cases: [(&str, String, &[Vec<Val>]); 3] = [
            ("sum_incl", incl("sum_incl", "", "", "i64", "  x64 = uext.i64 x\n  acc1 = iadd acc, x64\n  jump block1(nx, ov, acc1)"), &pairs),
            ("last_next", incl("last_next", "", "", "i8", "  jump block1(nx, ov, nx)"), &pairs),
            // Body use of `nx` off backedge must be resolved (no dangling alias for `compact`).
            ("sum_next", incl("sum_next", ", i8", ", k: i8", "i64",
                "  hit = icmp eq x, k\n  brif hit, block4, block5(acc)\n\
                 block4:\n  nx64 = uext.i64 nx\n  acc2 = iadd acc, nx64\n  jump block5(acc2)\n\
                 block5(acc1: i64):\n  jump block1(nx, ov, acc1)"), &triples),
        ];
        for (name, src, inputs) in cases {
            let (orig, m, changed) = run_pass_fn(&src, name, "rotate", OptLevel::O3);
            assert!(changed, "@{name}");
            let ir = text(&m, name);
            assert!(!ir.contains("uadd_overflow"), "@{name} kept overflow:\n{ir}");
            assert_eq!(find_aliased_operand(body(&m, name)), None, "@{name} left alias:\n{ir}");
            interp_check(&orig, &m, name, inputs);
        }
    }
}
