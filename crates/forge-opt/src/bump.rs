//! What follows a pointer's increment in a loop reads through the
//! incremented value.
//!
//! ```text
//! h(p):  ...                             h(p):  ...
//! b:     n = iadd p, 64                  b:     n = iadd p, 64
//!        c = load.i32 p+60                      c = load.i32 n-4
//!        brif c, found, h(n)       =>           brif c, found, h(n)
//! found: call @visit(p)                  found: q = iadd n, -64
//!        jump h(n)                              call @visit(q)
//!                                               jump h(n)
//! ```
//! `slice::Iter::next` advances the pointer and then hands out the element
//! it pointed at: in every `for x in &v`, the old pointer is still used
//! after the new one exists. Both live at once, in two registers, and each
//! turn of the loop copies the new one into the register the header
//! expects (a `mov` on the back edge; with a third value the loop needs, a
//! store to the frame). Once the uses of `p` after `n` are expressed from
//! `n`, `p` ends where `n` begins: the increment is done in place and the
//! back edge moves nothing.
//!
//! `n` is the value an edge back to the header `h` passes for its param
//! `p` (through `nonnull`, which the frontend puts on every reference),
//! `p + c` with `c` constant. The uses of `p` that `n` dominates are
//! rewritten: the address of a load or a store takes `n` and the offset
//! less `c`; any other use takes `q = n - c`, computed once after `n` and
//! only when [`sink`](crate::sink) will move it out of the block (every
//! such use is behind one successor that only this block enters: the
//! element that was found, not the ones skipped). A use `n` does not
//! dominate that could run after it keeps `p` alive, and nothing is done.
//!
//! A counter is the same (`for (i, x) in v.iter().enumerate()`), and its
//! old value is what the loop leaves with: `return i` passes it on an
//! edge out of a `brif` or a `switch`. Such an edge gets a block of its
//! own that computes `q` on the way out, so that the turns that stay pay
//! nothing (a B-tree's search of a node: the key's index when it is
//! found or passed). Uses of the old value in several blocks, all out of
//! the loop (`return base + i` where the key is found, `base * 3 + i`
//! where it is passed), each get their `q` where they are.

pub(crate) mod field;

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;

/// `v` without the `nonnull` marks.
fn root(f: &Function, v: Value) -> Value {
    let mut v = f.resolve(v);
    while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
        v = f.resolve(arg);
    }
    v
}

/// `n = p + c`: `(p, c)`, `c` read as a signed value of the type (with
/// 32-bit addresses, `p + 0xffff_fffc` steps back by 4: the sums wrap
/// modulo 2^32, and so does a memory access offset).
fn increment(f: &Function, n: Value) -> Option<(Value, i64)> {
    let InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } = *f.value_inst_data(n)? else { return None };
    match (crate::util::iconst_sext(f, a), crate::util::iconst_sext(f, b)) {
        (None, Some(c)) => Some((f.resolve(a), c)),
        (Some(c), None) => Some((f.resolve(b), c)),
        _ => None,
    }
}

fn has_tail_call(f: &Function) -> bool {
    f.layout.iter().any(|&b| {
        let insts = f.block_insts(b);
        if insts.len() < 2 || !matches!(f.inst(*insts.last().unwrap()), InstData::Return { .. }) {
            return false;
        }
        insts[..insts.len() - 1].iter().rev().any(|&i| matches!(f.inst(i), InstData::Call { .. } | InstData::CallIndirect { .. }))
    })
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // Entry-block tail-call pointer bumping targets x86-64 (two-address ISA
    // without `ldp` or pre-indexed loads). On AArch64, rebasing `load p+c`
    // through `n = iadd(p, c)` breaks `[p, #8]`/`[p, #16]` `ldp` pairing and
    // serializes loads behind `add` with negative offsets.
    if !crate::util::may_have_loops(f) && !(cx.decls.x86_64 && has_tail_call(f)) {
        return false;
    }
    // A round ends at the first candidate that splits an edge: the
    // analyses are computed again for the next ones.
    let mut seen: Vec<Value> = Vec::new();
    let mut changed = false;
    loop {
        let (c, again) = round(f, cx, &mut seen);
        changed |= c;
        if !again {
            return changed;
        }
    }
}

/// The edges of terminator `t` that pass a value of `family`: their
/// positions among its destinations.
fn family_edges(f: &Function, t: Inst, family: &[Value]) -> SmallVec<[usize; 2]> {
    let mut out = SmallVec::new();
    let mut k = 0;
    f.for_each_dest(t, |bc| {
        if f.list(bc.args).iter().any(|&a| family.contains(&f.resolve(a))) {
            out.push(k);
        }
        k += 1;
    });
    out
}

fn round(f: &mut Function, cx: &PassCtx, seen: &mut Vec<Value>) -> (bool, bool) {
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    // The increments passed back to a loop header for the param they are
    // an increment of: `(n, param)`.
    let mut cands: SmallVec<[(Value, Value); 4]> = SmallVec::new();
    for &h in &dt.rpo {
        if f.block_params(h).is_empty() {
            continue;
        }
        for &p in cfg.preds(h) {
            if !dt.is_reachable(p) || !dt.dominates(h, p) {
                continue;
            }
            let Some(t) = f.terminator(p) else { continue };
            f.for_each_dest(t, |bc| {
                if bc.block != h {
                    return;
                }
                for (k, &a) in f.list(bc.args).iter().enumerate() {
                    let n = f.resolve(a);
                    let Some(&param) = f.block_params(h).get(k) else { continue };
                    if f.value_type(n) == f.ptr_ty()
                        && increment(f, n).is_some_and(|(x, c)| c != 0 && root(f, x) == param)
                        && !cands.iter().any(|c| c.0 == n)
                        && !seen.contains(&n)
                    {
                        cands.push((n, param));
                    }
                }
            });
        }
    }
    // Also collect sibling tail-call increments on x86-64: an entry parameter
    // `p` passed as `p + c` in the same argument position of a tail call
    // (`call`/`call_indirect` immediately followed by `return`). Rewriting
    // dominated loads/stores after `n = p + c` lets `p` die at the increment
    // and update in place. Kept x86-64-only because on AArch64 rewriting
    // `load p+c` to `load n` breaks `[p, #k]`/`[p, #k+8]` `ldp` pairing and
    // hoisting `n` above earlier loads serializes them behind `add`.
    if cx.decls.x86_64
        && let Some(entry) = f.entry_block()
    {
        let entry_params = f.block_params(entry);
        if !entry_params.is_empty() {
        for &b in &dt.rpo {
            let insts = f.block_insts(b);
            let Some(&term) = insts.last() else { continue };
            let InstData::Return { args: ret_args } = *f.inst(term) else { continue };
            let ret_vals = f.list(ret_args);
            // Find the call feeding this return (skipping pure NonNull/Noop wrappers).
            let call_inst = insts[..insts.len() - 1].iter().rev().find_map(|&i| match *f.inst(i) {
                InstData::Call { args, .. } | InstData::CallIndirect { args, .. } => {
                    let nres = f.inst_results(i).count();
                    let ok = if ret_vals.is_empty() {
                        nres == 0
                    } else if ret_vals.len() == 1 {
                        nres == 1 && root(f, ret_vals[0]) == f.first_result(i)
                    } else {
                        false
                    };
                    ok.then_some(args)
                }
                InstData::Unary { op: UnaryOp::NonNull, .. } => None,
                _ => None,
            });
            let Some(call_args) = call_inst else { continue };
            for (k, &a) in f.list(call_args).iter().enumerate() {
                let n = f.resolve(a);
                let Some(&param) = entry_params.get(k) else { continue };
                if f.value_type(n) == f.ptr_ty()
                    && increment(f, n).is_some_and(|(x, c)| c != 0 && root(f, x) == param)
                    && !cands.iter().any(|c| c.0 == n)
                    && !seen.contains(&n)
                {
                    cands.push((n, param));
                }
            }
        }
        }
    }
    if cands.is_empty() {
        return (false, false);
    }
    let mut inst_block = vec![Block::INVALID; f.insts.len()];
    let mut users: Vec<SmallVec<[Inst; 2]>> = vec![SmallVec::new(); f.values.len()];
    for &b in &dt.rpo {
        for &i in f.block_insts(b) {
            inst_block[i.index()] = b;
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                if !users[v.index()].contains(&i) {
                    users[v.index()].push(i);
                }
            });
        }
    }
    let mut changed = false;
    for &(n, param) in &cands {
        seen.push(n);
        let Some(ni) = f.value_inst(n) else { continue };
        let b = inst_block[ni.index()];
        if !b.is_valid() {
            continue;
        }
        let Some((_, c)) = increment(f, n) else { continue };
        let pty = f.ptr_ty();
        let neg_c = crate::util::const_data(pty, c.wrapping_neg() as u64 as u128).unwrap();
        let pos_of = |f: &Function, i: Inst| f.block_insts(b).iter().position(|&x| x == i);
        let Some(mut npos) = pos_of(f, ni) else { continue };
        // `param` and its `nonnull` copies: the same address.
        let mut family: SmallVec<[Value; 4]> = SmallVec::new();
        family.push(param);
        let mut k = 0;
        while k < family.len() {
            for &u in &users[family[k].index()] {
                if matches!(f.inst(u), InstData::Unary { op: UnaryOp::NonNull, .. }) {
                    let r = f.first_result(u);
                    if !family.contains(&r) {
                        family.push(r);
                    }
                }
            }
            k += 1;
        }
        let in_family = |f: &Function, v: Value| family.contains(&f.resolve(v));
        // For a pure `n = iadd(param, c)` in the entry block (e.g. a tail-call
        // pointer bump `pc.add(1)` after loading an operand from `pc`), hoisting
        // `n` above earlier rebasable load/store uses in the same block lets all
        // of them use `n - c` and kills the old pointer completely.
        //
        // Restrict this hoisting to x86-64 (two-address ISA without pre-indexed
        // loads or `ldp`): on AArch64, hoisting `add x0, x0, #c` above earlier
        // loads serializes them behind the add with negative offsets (`ldur` /
        // `ldp [x0, #-c]`) and breaks pre-indexed `ldr [x0, #c]!` folding.
        if cx.decls.x86_64
            && f.entry_block() == Some(b)
            && matches!(f.values[param.index()].def, ValueDef::Param(pb, _) if pb == b)
            && let InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, args: [a, b_arg] } = *f.inst(ni)
        {
                let (base_v, imm_v) = if root(f, a) == param { (a, b_arg) } else { (b_arg, a) };
                let base_r = f.resolve(base_v);
                let imm_r = f.resolve(imm_v);
                if base_r == param && crate::util::iconst_of(f, imm_r).is_some() {
                    let fits = |offset: i32| (offset as i64).checked_sub(c).is_some_and(|o| i32::try_from(o).is_ok());
                    let mut earliest: Option<usize> = None;
                    let mut all_earlier_rebasable = true;
                    for &v in &family {
                        for &u in &users[v.index()] {
                            if u == ni || matches!(f.inst(u), InstData::Unary { op: UnaryOp::NonNull, .. }) {
                                continue;
                            }
                            if inst_block[u.index()] == b
                                && let Some(up) = pos_of(f, u)
                                && up < npos
                            {
                                let rebasable = match *f.inst(u) {
                                    InstData::Load { addr, offset, .. } => in_family(f, addr) && fits(offset),
                                    InstData::Store { value, addr, offset, .. } => !in_family(f, value) && in_family(f, addr) && fits(offset),
                                    _ => false,
                                };
                                if rebasable {
                                    earliest = Some(earliest.map_or(up, |e| e.min(up)));
                                } else {
                                    all_earlier_rebasable = false;
                                }
                            }
                        }
                    }
                    if all_earlier_rebasable && let Some(first_use) = earliest {
                        let min_pos = usize::from(f.block_insts(b).first().is_some_and(|&x| matches!(f.inst(x), InstData::LandingPad)));
                        let dst = first_use.max(min_pos);
                        if dst < npos {
                            // Also move `imm_r`'s defining `iconst` if it lies in `b` after `dst`.
                            let imm_inst = f.value_inst(imm_r).filter(|&ii| inst_block[ii.index()] == b && pos_of(f, ii).is_some_and(|p| p >= dst));
                            let insts_vec = &mut f.blocks[b.index()].insts;
                            insts_vec.retain(|&x| x != ni && Some(x) != imm_inst);
                            if let Some(ii) = imm_inst {
                                insts_vec.splice(dst..dst, [ii, ni]);
                            } else {
                                insts_vec.insert(dst, ni);
                            }
                            npos = pos_of(f, ni).unwrap();
                        }
                    }
                }
        }
        // The uses `n` dominates: `(use, needs the address itself)`.
        let mut after: SmallVec<[(Inst, bool); 8]> = SmallVec::new();
        // The branches that only pass it on, on some of their edges.
        let mut passing: SmallVec<[Inst; 2]> = SmallVec::new();
        let mut ok = true;
        'uses: for &v in &family {
            for &u in &users[v.index()] {
                // (Not its definition; not a use an earlier candidate
                // of the same param already rewrote.)
                if u == ni || !f.inst_args(u).iter().any(|&a| in_family(f, a)) {
                    continue;
                }
                // (A `nonnull` copy is a member, its users are looked at;
                // left without one, it is dead.)
                if matches!(f.inst(u), InstData::Unary { op: UnaryOp::NonNull, .. }) {
                    continue;
                }
                let ub = inst_block[u.index()];
                let later = if ub == b {
                    pos_of(f, u).is_some_and(|p| p > npos)
                } else if dt.dominates(b, ub) {
                    true
                } else if dt.dominates(ub, b) {
                    // Runs before `n` (in a block every path to it crosses).
                    false
                } else {
                    // Reached from `n` or not: `p` may have to stay.
                    ok = false;
                    break 'uses;
                };
                if !later {
                    continue;
                }
                if matches!(f.inst(u), InstData::Brif { .. } | InstData::Switch { .. }) {
                    let on_edges: usize = family_edges(f, u, &family).len();
                    let mut elsewhere = false;
                    match *f.inst(u) {
                        InstData::Brif { cond, .. } => elsewhere = in_family(f, cond),
                        InstData::Switch { arg, .. } => elsewhere = in_family(f, arg),
                        _ => {}
                    }
                    if on_edges != 0 && !elsewhere {
                        if !passing.contains(&u) {
                            passing.push(u);
                        }
                        continue;
                    }
                }
                let fits = |offset: i32| (offset as i64).checked_sub(c).is_some_and(|o| i32::try_from(o).is_ok());
                let whole = match *f.inst(u) {
                    InstData::Load { addr, offset, .. } => !(in_family(f, addr) && fits(offset)),
                    InstData::Store { value, addr, offset, .. } => in_family(f, value) || !(in_family(f, addr) && fits(offset)),
                    _ => true,
                };
                if !after.iter().any(|a| a.0 == u) {
                    after.push((u, whole));
                }
            }
        }
        if !ok || (after.is_empty() && passing.is_empty()) {
            continue;
        }
        // `q` is worth its instruction only out of this block: behind one
        // successor, where `sink` takes it, or, when the uses are behind
        // several (the key that was found, and the one that was passed),
        // in each of their blocks once they are all out of the loop: the
        // turns that stay still pay nothing.
        let wholes: SmallVec<[Inst; 4]> = after.iter().filter(|a| a.1).map(|a| a.0).collect();
        let mut out_of_loop = false;
        if !wholes.is_empty() {
            let behind = |s: Block| s != b && cfg.preds(s) == [b] && wholes.iter().all(|&u| inst_block[u.index()] != b && dt.dominates(s, inst_block[u.index()]));
            if !cfg.succs(b).iter().any(|&s| behind(s)) {
                let ValueDef::Param(h, _) = f.values[param.index()].def else { continue };
                let back_preds: SmallVec<[Block; 8]> = cfg.preds(h).iter().copied().filter(|&p| dt.is_reachable(p) && dt.dominates(h, p)).collect();
                if back_preds.is_empty() {
                    continue;
                }
                // The loop: what reaches a jump back to `h` without leaving it.
                let mut in_loop = BitSet::new(f.blocks.len());
                in_loop.insert(h.index());
                let mut work = back_preds;
                while let Some(x) = work.pop() {
                    if !in_loop.contains(x.index()) {
                        in_loop.insert(x.index());
                        work.extend(cfg.preds(x).iter().copied().filter(|&p| dt.is_reachable(p)));
                    }
                }
                if wholes.iter().any(|&u| in_loop.contains(inst_block[u.index()].index())) {
                    continue;
                }
                out_of_loop = true;
            }
        }
        // `q` per block of uses, for uses out of the loop.
        let mut qs: SmallVec<[(Block, Value); 4]> = SmallVec::new();
        if out_of_loop {
            for &u in &wholes {
                let ub = inst_block[u.index()];
                if qs.iter().any(|x| x.0 == ub) {
                    continue;
                }
                // An invoke uses its cleanup arguments at the call, not at
                // the terminator: reconstruct the old counter before that call.
                let at = f.block_insts(ub).iter().position(|i| wholes.contains(i)).unwrap().min(f.end_insert_pos(ub));
                let ki = f.make_inst(neg_c, &[pty]);
                let kv = f.first_result(ki);
                let qi = f.make_inst(InstData::Binary { op: BinaryOp::Iadd, args: [n, kv] }, &[pty]);
                f.blocks[ub.index()].insts.splice(at..at, [ki, qi]);
                inst_block.resize(f.insts.len(), ub);
                qs.push((ub, f.first_result(qi)));
            }
        }
        let q = if wholes.is_empty() || out_of_loop {
            None
        } else {
            let ki = f.make_inst(neg_c, &[pty]);
            let kv = f.first_result(ki);
            let qi = f.make_inst(InstData::Binary { op: BinaryOp::Iadd, args: [n, kv] }, &[pty]);
            f.blocks[b.index()].insts.splice(npos + 1..npos + 1, [ki, qi]);
            inst_block.resize(f.insts.len(), b);
            Some(f.first_result(qi))
        };
        for &(u, whole) in &after {
            match &mut f.insts[u.index()] {
                InstData::Load { addr, offset, .. } | InstData::Store { addr, offset, .. } if !whole => {
                    *addr = n;
                    *offset = (*offset as i64 - c) as i32;
                }
                _ => {
                    let q = match q {
                        Some(q) => q,
                        None => qs.iter().find(|x| x.0 == inst_block[u.index()]).unwrap().1,
                    };
                    let fam = &family;
                    let values = &f.values;
                    let res = |mut v: Value| {
                        while let ValueDef::Alias(t) = values[v.index()].def {
                            v = t;
                        }
                        v
                    };
                    let map: SmallVec<[(Value, Value); 4]> = f.inst_args(u).iter().filter(|&&v| fam.contains(&res(v))).map(|&v| (v, q)).collect();
                    f.map_args(u, |v| map.iter().find(|m| m.0 == v).map_or(v, |m| m.1));
                }
            }
        }
        changed = true;
        if passing.is_empty() {
            continue;
        }
        for &t in &passing {
            let tb = inst_block[t.index()];
            let ks = family_edges(f, t, &family);
            // One block per edge: `q`, then the jump with the edge's
            // arguments.
            let mut new_blocks: SmallVec<[(usize, Block); 2]> = SmallVec::new();
            for &k in &ks {
                let mut dest = None;
                let mut j = 0;
                f.for_each_dest(t, |bc| {
                    if j == k {
                        dest = Some(*bc);
                    }
                    j += 1;
                });
                let dest = dest.unwrap();
                let e = f.create_block();
                f.blocks[e.index()].cold = f.blocks[dest.block.index()].cold;
                let ki = f.make_inst(neg_c, &[pty]);
                let kv = f.first_result(ki);
                let qi = f.make_inst(InstData::Binary { op: BinaryOp::Iadd, args: [n, kv] }, &[pty]);
                let q = f.first_result(qi);
                let args: SmallVec<[Value; 8]> = f.list(dest.args).iter().map(|&a| if family.contains(&f.resolve(a)) { q } else { a }).collect();
                let bc = f.block_call(dest.block, &args);
                let ji = f.make_inst(InstData::Jump { dest: bc }, &[]);
                f.append_inst(e, ki);
                f.append_inst(e, qi);
                f.append_inst(e, ji);
                new_blocks.push((k, e));
            }
            let mut j = 0;
            f.for_each_dest_mut(t, |bc| {
                if let Some(&(_, e)) = new_blocks.iter().find(|x| x.0 == j) {
                    *bc = BlockCall { block: e, args: ValueList::EMPTY };
                }
                j += 1;
            });
            let at = f.layout.iter().position(|&x| x == tb).map_or(f.layout.len(), |p| p + 1);
            f.layout.splice(at..at, new_blocks.iter().map(|x| x.1));
        }
        // The graph changed.
        return (true, true);
    }
    (changed, false)
}
