//! Sinks a pure computation (or nonvolatile `readonly notrap` load across a
//! pure suffix) into the single-predecessor branch target that dominates all
//! its uses.
//!
//! Because any cycle through the target must pass through its sole predecessor,
//! sinking never moves work into a deeper loop, and the other paths out of the
//! block neither execute the instruction nor keep its result live.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::{iconst_of, make1, resolve_args};

/// Max distinct branch/switch arms an `iconst` may be cloned into.
const MAX_CONST_CLONE_ARMS: usize = 3;

fn sinkable(d: &InstData, loads_ok: bool) -> bool {
    if let InstData::Load { flags, .. } = *d {
        return loads_ok && flags.contains(MemFlags::READONLY);
    }
    // Floating/vector constants and addresses are placed by `fsched` and the
    // backend; integer constants sink into dominated cold/switch arms so hot
    // loops with calls do not materialize dead immediates every iteration.
    d.is_pure()
        && !matches!(
            d,
            InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::StackAddr { .. }
                | InstData::SymbolAddr { .. }
        )
}

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    let ana = crate::util::analyses(f);
    let cfg = &ana.cfg;
    let target_of = |b: Block, t: Block| t != b && cfg.preds(t).len() == 1;
    let has_target = |b: Block| {
        let s = cfg.succs(b);
        s.len() >= 2 && s.iter().any(|&t| target_of(b, t))
    };
    if !f.layout.iter().any(|&b| has_target(b)) {
        return false;
    }
    let ana = crate::util::analyses_dom(f);
    let dt = ana.dt();
    let may_loop = f.opt_size == OptSize::None && crate::util::may_have_loops(f);
    let mut loops_ana: Option<std::rc::Rc<crate::util::Analyses>> = None;
    let mut inst_block = vec![Block::INVALID; f.insts.len()];
    let mut users: Vec<SmallVec<[Inst; 2]>> = vec![SmallVec::new(); f.values.len()];
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            inst_block[i.index()] = b;
            f.for_each_arg(i, |v| users[f.resolve(v).index()].push(i));
        }
    }
    let mut changed = false;
    let mut moved: Vec<(Inst, Block)> = Vec::new();
    // Reverse post-order: a computation keeps sinking through a chain of
    // branches. Within a block, users sink before their operands.
    for bi in 0..dt.rpo.len() {
        let b = dt.rpo[bi];
        if !has_target(b) {
            continue;
        }
        let succ_count = cfg.succs(b).len();
        let targets: SmallVec<[Block; 2]> = cfg.succs(b).iter().copied().filter(|&t| target_of(b, t)).collect();
        let b_term = f.terminator(b);
        let is_two_way_brif = targets.len() == 2
            && b_term.is_some_and(|t| matches!(*f.inst(t), InstData::Brif { then_dest, else_dest, .. } if then_dest.block != else_dest.block));
        moved.clear();
        let n = f.block_insts(b).len();
        // A call (including the call of an invoke), store, atomic access,
        // fence or volatile load can change what a later read observes.
        let mut loads_ok = b_term.is_some_and(|t| matches!(f.inst(t), InstData::Brif { .. } | InstData::Switch { .. }));
        for k in (0..n.saturating_sub(1)).rev() {
            let i = f.block_insts(b)[k];
            let d = *f.inst(i);
            loads_ok &= d.is_pure()
                || matches!(d, InstData::Load { flags, .. } if flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE));
            if !sinkable(&d, loads_ok) {
                continue;
            }
            let is_iconst = matches!(d, InstData::Iconst { .. });
            // Cheap integer step `iv +/- const` across a 2-way `brif` whose
            // two targets both have `b` as their sole predecessor.
            let iv_step_base: Option<Value> = if f.opt_size == OptSize::None
                && is_two_way_brif
                && f.num_results(i) == 1
                && let InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, args: [x, y] } = d
            {
                let (rx, ry) = (f.resolve(x), f.resolve(y));
                let base = match (d, iconst_of(f, rx).is_some(), iconst_of(f, ry).is_some()) {
                    (InstData::Binary { op: BinaryOp::Iadd, .. }, true, false) => Some(ry),
                    (InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. }, false, true) => Some(rx),
                    _ => None,
                };
                base.filter(|&v| f.value_type(v).is_int() && f.value_type(v).bits() <= 64)
            } else {
                None
            };
            let mut used_targets: SmallVec<[Block; 4]> = SmallVec::new();
            let mut ok = true;
            let mut has_in_b_use = false;
            let mut in_b_addr_only = true;
            'uses: for r in f.inst_results(i) {
                for &u in &users[r.index()] {
                    let ub = inst_block[u.index()];
                    if !ub.is_valid() || !dt.is_reachable(ub) {
                        ok = false;
                        in_b_addr_only = false;
                        break 'uses;
                    }
                    if ub == b {
                        has_in_b_use = true;
                        let is_mem_addr = match *f.inst(u) {
                            InstData::Load { addr, .. } => f.resolve(addr) == r,
                            InstData::Store { addr, value, .. } => f.resolve(addr) == r && f.resolve(value) != r,
                            _ => false,
                        };
                        in_b_addr_only &= is_mem_addr;
                        ok = false;
                        continue;
                    }
                    let Some(&t) = targets.iter().find(|&&t| dt.dominates(t, ub)) else {
                        ok = false;
                        in_b_addr_only = false;
                        break 'uses;
                    };
                    if !used_targets.contains(&t) {
                        if !is_iconst && iv_step_base.is_none() && !used_targets.is_empty() {
                            ok = false;
                            in_b_addr_only = false;
                            break 'uses;
                        }
                        used_targets.push(t);
                        if used_targets.len() > MAX_CONST_CLONE_ARMS {
                            ok = false;
                            in_b_addr_only = false;
                            break 'uses;
                        }
                    }
                }
            }
            // Case C2: `base +/- idx` used only as Load/Store address(es) in loop block `b`
            // plus one exit/cold/call single-pred target `t`: clone into `t` so `[base + idx]` folds.
            if !ok
                && may_loop
                && has_in_b_use
                && in_b_addr_only
                && used_targets.len() == 1
                && f.num_results(i) == 1
                && let InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, args: [x, y] } = d
                && f.value_type(f.first_result(i)) == Type::I64
            {
                let t = used_targets[0];
                let (rx, ry) = (f.resolve(x), f.resolve(y));
                let live_past_b = |v: Value| {
                    iconst_of(f, v).is_some()
                        || users[v.index()].iter().any(|&u| {
                            let ub = inst_block[u.index()];
                            ub.is_valid() && (ub != b || Some(u) == b_term)
                        })
                };
                // If `v` died in `b` only via `step = iadd(v, c)` (live past `b`), recover
                // `v` in `t` as `step + (-c)` without extending `v`'s live range in `b`.
                let find_live_or_step = |v: Value| -> Option<(Value, Option<(Value, i64)>)> {
                    if live_past_b(v) {
                        return Some((v, None));
                    }
                    if f.value_type(v) != Type::I64 {
                        return None;
                    }
                    for &u in &users[v.index()] {
                        if u == i || inst_block[u.index()] != b || f.num_results(u) != 1 {
                            continue;
                        }
                        if let InstData::Binary { op: BinaryOp::Iadd, args: [a, b2] } = *f.inst(u) {
                            let (ra, rb) = (f.resolve(a), f.resolve(b2));
                            let delta = if ra == v {
                                iconst_of(f, rb).map(|(_, c)| c as i64)
                            } else if rb == v {
                                iconst_of(f, ra).map(|(_, c)| c as i64)
                            } else {
                                None
                            };
                            if let Some(c) = delta {
                                let step = f.first_result(u);
                                if live_past_b(step) {
                                    return Some((v, Some((step, c))));
                                }
                            }
                        }
                    }
                    None
                };
                if let (Some((_, x_step)), Some((_, y_step))) = (find_live_or_step(rx), find_live_or_step(ry)) {
                    let li = loops_ana.get_or_insert_with(|| crate::util::analyses_loops(f)).li();
                    if let Some(bl) = li.block_loop[b.index()] {
                        let in_loop_bl = |blk: Block| -> bool {
                            let mut cur = li.block_loop[blk.index()];
                            while let Some(l) = cur {
                                if l == bl {
                                    return true;
                                }
                                cur = li.loops[l as usize].parent;
                            }
                            false
                        };
                        let t_exits = !in_loop_bl(t);
                        let t_cold = f.blocks[t.index()].cold;
                        let blk_has_call = |blk: Block| {
                            f.block_insts(blk).iter().any(|&bi| {
                                matches!(*f.inst(bi), InstData::Call { .. } | InstData::CallIndirect { .. })
                            })
                        };
                        let t_call_side = !t_exits
                            && !t_cold
                            && li.loops[bl as usize]
                                .blocks
                                .iter()
                                .any(|&blk| dt.dominates(t, blk) && blk_has_call(blk))
                            && cfg.succs(b).iter().any(|&s| {
                                s != t && in_loop_bl(s) && !f.blocks[s.index()].cold && !blk_has_call(s)
                            });
                        if t_exits || t_cold || t_call_side {
                            let r = f.first_result(i);
                            let mut emitted_for_t: SmallVec<[Inst; 5]> = SmallVec::new();
                            let mut resolve_op = |f: &mut Function,
                                                  orig: Value,
                                                  step: Option<(Value, i64)>,
                                                  inst_block: &mut Vec<Block>,
                                                  users: &mut Vec<SmallVec<[Inst; 2]>>|
                             -> Value {
                                if let Some((sv, c)) = step {
                                    let (ki, kv) = make1(
                                        f,
                                        InstData::Iconst { ty: Type::I64, imm: c.wrapping_neg() },
                                        Type::I64,
                                    );
                                    f.copy_loc(i, ki);
                                    let (si, rv) = make1(
                                        f,
                                        InstData::Binary { op: BinaryOp::Iadd, args: [sv, kv] },
                                        Type::I64,
                                    );
                                    f.copy_loc(i, si);
                                    let max_i = ki.index().max(si.index());
                                    if inst_block.len() <= max_i {
                                        inst_block.resize(max_i + 1, Block::INVALID);
                                    }
                                    let max_v = kv.index().max(rv.index());
                                    if users.len() <= max_v {
                                        users.resize_with(max_v + 1, SmallVec::new);
                                    }
                                    inst_block[ki.index()] = t;
                                    inst_block[si.index()] = t;
                                    users[sv.index()].push(si);
                                    users[kv.index()].push(si);
                                    emitted_for_t.push(ki);
                                    emitted_for_t.push(si);
                                    rv
                                } else {
                                    orig
                                }
                            };
                            let tx = resolve_op(f, rx, x_step, &mut inst_block, &mut users);
                            let ty_v = resolve_op(f, ry, y_step, &mut inst_block, &mut users);
                            let InstData::Binary { op, .. } = d else { unreachable!() };
                            let (ci, cv) = make1(f, InstData::Binary { op, args: [tx, ty_v] }, Type::I64);
                            f.copy_loc(i, ci);
                            if inst_block.len() <= ci.index() {
                                inst_block.resize(ci.index() + 1, Block::INVALID);
                            }
                            if users.len() <= cv.index() {
                                users.resize_with(cv.index() + 1, SmallVec::new);
                            }
                            inst_block[ci.index()] = t;
                            users[tx.index()].push(ci);
                            if ty_v != tx {
                                users[ty_v.index()].push(ci);
                            }
                            emitted_for_t.push(ci);
                            // Push in reverse execution order so `moved.iter().rev()`
                            // emits `[ki, si, ..., ci]` in valid SSA order at top of `t`.
                            for &ei in emitted_for_t.iter().rev() {
                                moved.push((ei, t));
                            }
                            let orig_users = users[r.index()].clone();
                            let mut kept_users: SmallVec<[Inst; 2]> = SmallVec::new();
                            let mut rewritten: SmallVec<[Inst; 4]> = SmallVec::new();
                            for u in orig_users {
                                let ub = inst_block[u.index()];
                                if ub == b {
                                    kept_users.push(u);
                                    continue;
                                }
                                if rewritten.contains(&u) {
                                    continue;
                                }
                                rewritten.push(u);
                                if f.inst(u).is_terminator()
                                    || f.inst(u).is_call()
                                    || matches!(f.inst(u), InstData::Return { .. })
                                {
                                    crate::thread::clone_lists(f, u);
                                }
                                resolve_args(f, u);
                                f.map_args(u, |v| if v == r { cv } else { v });
                                users[cv.index()].push(u);
                            }
                            users[r.index()] = kept_users;
                        }
                    }
                }
                continue;
            }
            // An unused instruction is left to dce.
            if !ok || used_targets.is_empty() {
                continue;
            }
            if used_targets.len() == 1 {
                let t = used_targets[0];
                inst_block[i.index()] = t;
                moved.push((i, t));
            } else if is_iconst && used_targets.len() < succ_count {
                // Clone `iconst` into the strict subset of single-pred arms that use it.
                let r = f.first_result(i);
                let ty = f.value_type(r);
                let orig_users = users[r.index()].clone();
                let mut clones: SmallVec<[(Block, Value); 4]> = SmallVec::new();
                for &t in &used_targets {
                    let (ci, cv) = make1(f, d, ty);
                    f.copy_loc(i, ci);
                    if inst_block.len() <= ci.index() {
                        inst_block.resize(ci.index() + 1, Block::INVALID);
                    }
                    if users.len() <= cv.index() {
                        users.resize_with(cv.index() + 1, SmallVec::new);
                    }
                    inst_block[ci.index()] = t;
                    moved.push((ci, t));
                    clones.push((t, cv));
                }
                let mut rewritten: SmallVec<[Inst; 4]> = SmallVec::new();
                for u in orig_users {
                    if rewritten.contains(&u) {
                        continue;
                    }
                    rewritten.push(u);
                    let ub = inst_block[u.index()];
                    let &(_, cv) = clones.iter().find(|&&(t, _)| dt.dominates(t, ub)).unwrap();
                    if f.inst(u).is_terminator()
                        || f.inst(u).is_call()
                        || matches!(f.inst(u), InstData::Return { .. })
                    {
                        crate::thread::clone_lists(f, u);
                    }
                    resolve_args(f, u);
                    f.map_args(u, |v| if v == r { cv } else { v });
                    users[cv.index()].push(u);
                }
                inst_block[i.index()] = Block::INVALID;
            } else if let Some(iv) = iv_step_base
                && used_targets.len() == 2
            {
                // Case C1: `iv +/- const` used in both arms of a 2-way `brif`, with `iv` live
                // in only one arm: cloning lets the arm where `iv` dies update `iv` in place.
                let mut iv_in_0 = false;
                let mut iv_in_1 = false;
                let mut iv_in_merge = false;
                for &u in &users[iv.index()] {
                    if u == i {
                        continue;
                    }
                    let ub = inst_block[u.index()];
                    if ub.is_valid() && dt.is_reachable(ub) {
                        if dt.dominates(targets[0], ub) {
                            iv_in_0 = true;
                        } else if dt.dominates(targets[1], ub) {
                            iv_in_1 = true;
                        } else if ub != b && dt.dominates(b, ub) {
                            // `iv` is live past a post-diamond merge, so neither arm updates in place.
                            iv_in_merge = true;
                            break;
                        }
                    }
                }
                if !iv_in_merge && iv_in_0 != iv_in_1 {
                    let r = f.first_result(i);
                    let ty = f.value_type(r);
                    let InstData::Binary { args: [x, y], .. } = d else { unreachable!() };
                    let (rx, ry) = (f.resolve(x), f.resolve(y));
                    let orig_users = users[r.index()].clone();
                    let mut clones: SmallVec<[(Block, Value); 2]> = SmallVec::new();
                    users[rx.index()].retain(|u| *u != i);
                    if ry != rx {
                        users[ry.index()].retain(|u| *u != i);
                    }
                    for &t in &used_targets {
                        let (ci, cv) = make1(f, d, ty);
                        f.copy_loc(i, ci);
                        if inst_block.len() <= ci.index() {
                            inst_block.resize(ci.index() + 1, Block::INVALID);
                        }
                        if users.len() <= cv.index() {
                            users.resize_with(cv.index() + 1, SmallVec::new);
                        }
                        inst_block[ci.index()] = t;
                        moved.push((ci, t));
                        users[rx.index()].push(ci);
                        if ry != rx {
                            users[ry.index()].push(ci);
                        }
                        clones.push((t, cv));
                    }
                    let mut rewritten: SmallVec<[Inst; 4]> = SmallVec::new();
                    for u in orig_users {
                        if rewritten.contains(&u) {
                            continue;
                        }
                        rewritten.push(u);
                        let ub = inst_block[u.index()];
                        let &(_, cv) = clones.iter().find(|&&(t, _)| dt.dominates(t, ub)).unwrap();
                        if f.inst(u).is_terminator()
                            || f.inst(u).is_call()
                            || matches!(f.inst(u), InstData::Return { .. })
                        {
                            crate::thread::clone_lists(f, u);
                        }
                        resolve_args(f, u);
                        f.map_args(u, |v| if v == r { cv } else { v });
                        users[cv.index()].push(u);
                    }
                    inst_block[i.index()] = Block::INVALID;
                }
            }
        }
        if moved.is_empty() {
            continue;
        }
        changed = true;
        f.blocks[b.index()].insts.retain(|i| inst_block[i.index()] == b);
        for &t in &targets {
            // `moved` is in reverse block order.
            let new: SmallVec<[Inst; 8]> = moved.iter().rev().filter(|m| m.1 == t).map(|m| m.0).collect();
            if !new.is_empty() {
                // Capture the exception register before any sunk code.
                let at = usize::from(f.block_insts(t).first().is_some_and(|&i| matches!(f.inst(i), InstData::LandingPad)));
                f.blocks[t.index()].insts.splice(at..at, new);
            }
        }
    }
    changed
}

/// Sink a single-use readonly scalar bound to a nested probe's comparison,
/// where x86 can consume it as a memory operand instead of keeping a GPR
/// live throughout the outer loop. This deliberately runs after LICM.
pub(crate) fn sink_probe_bounds(f: &mut Function, cx: &PassCtx) -> bool {
    if !cx.decls.x86_64 || cx.level != crate::OptLevel::O3 || f.opt_size != OptSize::None {
        return false;
    }
    let Some(entry) = f.entry_block() else { return false };
    let ana = crate::util::analyses_loops(f);
    let li = ana.li();
    if !li.loops.iter().any(|l| l.parent.is_some()) {
        return false;
    }
    let mut users = vec![SmallVec::<[(Block, Inst); 2]>::new(); f.values.len()];
    for (b, i) in f.layout_insts() {
        f.for_each_arg(i, |v| users[f.resolve(v).index()].push((b, i)));
    }
    let mut moves = Vec::new();
    for (b, i) in f.layout_insts() {
        let InstData::Load { ty: Type::I32, flags, addr, .. } = *f.inst(i) else { continue };
        if !flags.contains(MemFlags::READONLY) || !flags.contains(MemFlags::NOTRAP)
            || flags.contains(MemFlags::VOLATILE) || li.block_loop[b.index()].is_some()
            || !f.block_params(entry).contains(&f.resolve(addr))
        {
            continue;
        }
        let bound_users = &users[f.first_result(i).index()];
        let Some(&(t, u)) = bound_users.iter().find(|&&(_, u)| matches!(f.inst(u), InstData::Icmp { .. })) else { continue };
        let mut cold = None;
        if bound_users.len() != 1 {
            // Bounds diagnostics may widen the length for panic_bounds_check.
            // Reload only on the cold edge so the hot compare can still fold.
            let [(_, a), (_, b2)] = bound_users.as_slice() else { continue };
            let ext = if *a == u { *b2 } else { *a };
            if !matches!(f.inst(ext), InstData::Unary { op: UnaryOp::Uext, .. }) { continue; }
            let [(cb, cu)] = users[f.first_result(ext).index()].as_slice() else { continue };
            if !f.blocks[cb.index()].cold || !ana.dt().dominates(t, *cb)
                || *cb == t || !matches!(f.inst(*cu), InstData::Jump { .. } | InstData::Call { .. })
                || !f.block_insts(b).contains(&ext)
            {
                continue;
            }
            cold = Some((ext, *cb, *cu));
        }
        let Some(inner) = li.block_loop[t.index()] else { continue };
        let Some(outer) = li.loops[inner as usize].parent else { continue };
        let InstData::Icmp { args, .. } = *f.inst(u) else { continue };
        let other = if f.resolve(args[0]) == f.first_result(i) { args[1] } else { args[0] };
        let Some(other_def) = f.value_inst(f.resolve(other)) else { continue };
        if !f.block_insts(t).contains(&other_def) || !matches!(f.inst(other_def), InstData::Load { .. }) {
            continue;
        }
        let [(cb, branch)] = users[f.first_result(u).index()].as_slice() else { continue };
        if *cb != t || !matches!(f.inst(*branch), InstData::Brif { .. }) {
            continue;
        }
        if !li.loops[outer as usize].blocks.iter().any(|&lb| f.block_insts(lb).iter().any(|&inst| {
            matches!(f.inst(inst), InstData::Load { ty, .. } if ty.is_vector())
        })) {
            continue;
        }
        moves.push((b, i, t, u, cold));
    }
    for &(b, i, t, u, cold) in &moves {
        if let Some((ext, cb, cu)) = cold {
            let (reload, v) = make1(f, *f.inst(i), Type::I32);
            f.copy_loc(i, reload);
            f.map_args(ext, |_| v);
            f.blocks[b.index()].insts.retain(|&j| j != ext);
            let at = f.block_insts(cb).iter().position(|&j| j == cu).unwrap();
            f.blocks[cb.index()].insts.splice(at..at, [reload, ext]);
        }
        f.blocks[b.index()].insts.retain(|&j| j != i);
        let at = f.block_insts(t).iter().position(|&j| j == u).unwrap();
        f.blocks[t.index()].insts.insert(at, i);
    }
    !moves.is_empty()
}

/// Rematerializes an immediate-only hot-compare constant in cold blocks
/// (post-layout) so cold diagnostics do not force a hot-path GPR copy.
pub(crate) fn clone_cold_cmp_constants(f: &mut Function, cx: &PassCtx) -> bool {
    if cx.level != crate::OptLevel::O3 || !cx.decls.x86_64 || f.opt_size.level() != 0
        || !f.layout.iter().any(|&b| f.blocks[b.index()].cold)
    {
        return false;
    }
    let mut candidates = Vec::new();
    for (b, i) in f.layout_insts() {
        if f.blocks[b.index()].cold { continue; }
        let InstData::Iconst { ty, imm } = *f.inst(i) else { continue; };
        if !matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64) || (ty == Type::I64 && imm != imm as i32 as i64) {
            continue;
        }
        candidates.push((b,i,f.first_result(i)));
    }
    if candidates.is_empty() { return false; }
    let mut uses = vec![SmallVec::<[(Block,Inst);2]>::new(); f.values.len()];
    for (b,i) in f.layout_insts() {
        f.for_each_arg(i, |v| uses[f.resolve(v).index()].push((b,i)));
    }
    let mut plans = Vec::new();
    for (b,i,v) in candidates {
        let mut has_cmp=false;
        let mut cold=SmallVec::<[Block;4]>::new();
        let mut ok=true;
        for &(ub,u) in &uses[v.index()] {
            if f.blocks[ub.index()].cold {
                if !cold.contains(&ub) {
                    if cold.len()==4 {ok=false;break;}
                    cold.push(ub);
                }
            } else if ub==b && matches!(f.inst(u), InstData::Icmp { .. }) {
                has_cmp=true;
            } else {ok=false;break;}
        }
        if ok && has_cmp && !cold.is_empty() {plans.push((i,v,cold));}
    }
    for (i,v,cold) in &plans {
        for &b in cold {
            let (ci,cv)=make1(f,*f.inst(*i),f.value_type(*v));
            f.copy_loc(*i,ci);
            let mut changed=SmallVec::<[Inst;4]>::new();
            for &(ub,u) in &uses[v.index()] {
                if ub!=b || changed.contains(&u) {continue;}
                changed.push(u);
                if f.inst(u).is_terminator() || f.inst(u).is_call() {
                    crate::thread::clone_lists(f,u);
                }
                resolve_args(f,u);
                f.map_args(u, |old| if old==*v {cv} else {old});
            }
            let at=f.block_insts(b).iter().position(|i|changed.contains(i)).unwrap();
            let at = at.min(f.end_insert_pos(b));
            f.blocks[b.index()].insts.insert(at,ci);
        }
    }
    !plans.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptLevel;
    use crate::test_util::{body, interp_check, interp_check_i64, opt, parse, run_pass_fn, text};
    use forge_interp::{Interpreter, Val};

    fn sink_fn(src: &str) -> (Module, Module, bool) {
        run_pass_fn(src, "f", "sink", OptLevel::O2)
    }

    fn run_x86_o3(src: &str, pass: impl FnOnce(&mut Function, &PassCtx) -> bool) -> (Module, Module, bool) {
        let orig = parse(src);
        let mut m = orig.clone();
        m.decls.x86_64 = true;
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        let changed = pass(m.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        (orig, m, changed)
    }

    fn has_iadd(f: &Function, b: Block) -> bool {
        f.block_insts(b).iter().any(|&i| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Iadd, .. }))
    }

    #[test]
    fn nested_probe_bound_sinks_to_compare_and_cold_diagnostic() {
        let ir = concat!(
            "func @f(i64, i64, i64) -> i64 export {\n",
            "block0(v0: i64, v1: i64, v2: i64):\n  v3 = load.i32 readonly notrap scoped v0+8\n  v4 = uext.i64 v3\n  v5 = iconst.i16 1\n  jump block1\n",
            "block1:\n  v6 = load.v128 notrap v1\n  v7 = vbitmask.i8x16 v6\n  v8 = trunc.i16 v7\n  brif v8, block2(v8), block6\n",
            "block2(v9: i16):\n  v10 = load.i32 notrap v2\n  v11 = icmp ult v10, v3\n  brif v11, block3, block5\n",
            "block3:\n  v12 = isub v9, v5\n  brif v12, block2(v12), block4\n",
            "block4:\n  jump block1\n",
            "block5: cold\n  jump block7(v4)\n",
            "block7(v13: i64): cold\n  return v13\n",
            "block6:\n  return v0\n}\n",
        );
        for (flags, expected) in [
            ("readonly notrap scoped", true),
            ("readonly scoped", false),
            ("notrap", false),
            ("readonly notrap volatile", false),
        ] {
            let (_, m, changed) = run_x86_o3(&ir.replace("readonly notrap scoped", flags), sink_probe_bounds);
            assert_eq!(changed, expected, "{flags}");
            if expected {
                let f = body(&m, "f");
                let loads: Vec<_> = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { offset: 8, .. })).collect();
                assert_eq!(loads.len(), 2);
                assert!(loads.iter().all(|&(b, _)| Some(b) != f.entry_block()));
                assert!(loads.iter().any(|&(b, _)| f.blocks[b.index()].cold));
            }
        }
    }

    #[test]
    fn cold_diagnostic_constant_cloning_and_invoke_unwind_edge() {
        let src = concat!(
            "func @f(i64, i8) -> i64 export {\n",
            "block0(x: i64, rare: i8):\n  k = iconst.i64 278\n  eq = icmp eq x, k\n  brif eq, block1, block2\n",
            "block1:\n  brif rare, block3, block2\n",
            "block2:\n  return x\n",
            "block3: cold\n  jump block4(k)\n",
            "block4(c: i64): cold\n  return c\n}\n",
        );
        let cases: Vec<Vec<Val>> = [0u64, 277, 278, 279, 4294967296]
            .into_iter()
            .flat_map(|x| [0i8, 1].map(move |rare| vec![Val::u64(x), Val::i8(rare)]))
            .collect();
        for (from, to, expected) in [
            ("k = iconst.i64 278", "k = iconst.i64 278", true),
            ("k = iconst.i64 278", "k = iconst.i64 4294967296", false),
            ("block3: cold", "block3:", false),
            ("return x", "return k", false),
        ] {
            let (before, m, changed) = run_x86_o3(&src.replace(from, to), clone_cold_cmp_constants);
            assert_eq!(changed, expected, "{to}");
            let f = body(&m, "f");
            let n = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Iconst { .. })).count();
            assert_eq!(n, if expected { 2 } else { 1 });
            interp_check(&before, &m, "f", &cases);
        }

        // Two calls share the pad so its arg survives -O3; `k` must clone into the calling block.
        let (_, m, changed) = run_x86_o3(concat!(
            "unwind\ndecl @thrower(i64) -> i64 import\nfunc @f(i64, i64) -> i64 export {\n",
            "block0(x: i64, rare: i64):\n  k = iconst.i64 278\n  eq = icmp eq x, k\n  brif eq, block3, block1\n",
            "block1:\n  brif rare, block6, block2\nblock2:\n  return x\n",
            "block3: cold\n  t = call @thrower(rare)\n  invoke block4, catch block5(k)\nblock4:\n  return t\n",
            "block5(c: i64): cold\n  p = landingpad\n  r = iadd p, c\n  return r\n",
            "block6: cold\n  u = call @thrower(x)\n  invoke block7, catch block5(rare)\nblock7:\n  return u\n}\n",
        ), |f, cx| crate::run_pass("layout", f, cx));
        assert!(changed);
        let f = body(&m, "f");
        assert!(f.layout_insts().any(|(b, i)| {
            let InstData::Invoke { unwind, .. } = *f.inst(i) else { return false };
            let [arg] = f.list(unwind.args) else { return false };
            f.value_inst(*arg).is_some_and(|def| f.block_insts(b).contains(&def))
        }), "{f}");
    }

    #[test]
    fn readonly_load_sinks_to_cold_arm_and_respects_effects_and_landingpad() {
        let (orig, m, changed) = sink_fn(concat!(
            r#"data @byte local rodata align 1 = "\0d""#, "\n",
            "func @f(i8, i64) -> i64 export {\n",
            "block0(v0: i8, v1: i64):\n  v2 = load.i8 readonly notrap v1\n  v3 = uext.i64 v2\n  brif v0, block1, block2\n",
            "block1: cold\n  return v3\nblock2:\n  v4 = iconst.i64 0\n  return v4\n}\n",
        ));
        assert!(changed);
        let id = m.decls.func_by_name("f").unwrap();
        let f = body(&m, "f");
        assert_eq!(f.block_insts(f.entry_block().unwrap()).len(), 1);
        let cold = f.block_insts(f.layout[1]);
        assert!(matches!(f.inst(cold[0]), InstData::Load { .. }));
        assert!(matches!(f.inst(cold[1]), InstData::Unary { op: UnaryOp::Uext, .. }));
        let byte = orig.decls.data_by_name("byte").unwrap();
        for (selector, expected, saved) in [(0, 0, 2), (1, 13, 0)] {
            let mut before = Interpreter::new(&orig);
            let mut after = Interpreter::new(&m);
            let args = [Val::i8(selector), Val::u64(before.symbol_addr(Symbol::Data(byte)))];
            let result = before.call(id, &args).unwrap();
            assert_eq!(result, [Val::u64(expected)]);
            assert_eq!(after.call(id, &args).unwrap(), result);
            assert_eq!(before.steps - after.steps, saved);
        }

        for (flags, effect) in [
            ("readonly", ""),
            ("notrap", ""),
            ("readonly notrap volatile", ""),
            ("readonly notrap", "call @opaque(v2)"),
            ("readonly notrap", "store v0, v2"),
            ("readonly notrap", "v4 = atomic_load.i64 acquire v2"),
            ("readonly notrap", "v4 = load.i64 notrap volatile v2"),
        ] {
            let src = format!(
                "decl @opaque(i64) import\nfunc @f(i8, i64, i64) -> i8 export {{\nblock0(v0: i8, v1: i64, v2: i64):\n  v3 = load.i8 {flags} v1\n  {effect}\n  brif v0, block1, block2\nblock1: cold\n  return v3\nblock2:\n  return v0\n}}\n"
            );
            assert!(!sink_fn(&src).2, "{flags} across {effect}");
        }

        // Across invoke: load stays before call; pure `imul` sinks after `landingpad`.
        let (_, m, changed) = sink_fn(concat!(
            "unwind\ndecl @opaque(i64) import\nfunc @f(i64, i64) -> i64 export {\n",
            "block0(v0: i64, v1: i64):\n  v2 = load.i64 readonly notrap v1\n  v3 = imul v0, v0\n  call @opaque(v0)\n  invoke block1, catch block2\n",
            "block1:\n  return v2\nblock2: cold\n  v4 = landingpad\n  v5 = iadd v3, v4\n  return v5\n}\n",
        ));
        assert!(changed);
        let f = body(&m, "f");
        assert!(matches!(f.inst(f.block_insts(f.layout[0])[0]), InstData::Load { .. }));
        let pad = f.block_insts(f.layout[2]);
        assert!(matches!(f.inst(pad[0]), InstData::LandingPad));
        assert!(matches!(f.inst(pad[1]), InstData::Binary { op: BinaryOp::Imul, .. }));
    }

    #[test]
    fn sinks_and_clones_iconsts_and_rejects_unsafe_cases() {
        let (orig, m, changed) = sink_fn(concat!(
            "func @f(i32, i32) -> i32 export {\n",
            "block0(c: i32, next: i32):\n  k0 = iconst.i32 0\n  jump block1(k0, c)\n",
            "block1(acc: i32, cur: i32):\n  c0 = iconst.i32 47\n  c1 = iconst.i32 64\n  c2 = iconst.i32 96\n  c3 = iconst.i32 126\n  c4 = iconst.i32 36\n  switch cur, block3 [92: block2]\n",
            "block2: cold\n  q0 = icmp eq next, c0\n  q1 = icmp eq next, c1\n  q2 = icmp eq next, c2\n  q3 = icmp eq next, c3\n  q4 = icmp eq next, c4\n",
            "  o1 = bor q0, q1\n  o2 = bor q2, q3\n  o3 = bor o1, o2\n  o4 = bor o3, q4\n  ext = uext.i32 o4\n  jump block4(ext)\n",
            "block3:\n  one = iconst.i32 1\n  acc1 = iadd acc, one\n  next_cur = isub cur, one\n  brif next_cur, block1(acc1, next_cur), block4(acc1)\n",
            "block4(res: i32):\n  return res\n}\n",
        ));
        assert!(changed);
        let f = body(&m, "f");
        assert!(!f.block_insts(f.layout[1]).iter().any(|&i| matches!(f.inst(i), InstData::Iconst { .. })), "{}", text(&m, "f"));
        assert_eq!(f.block_insts(f.layout[2]).iter().filter(|&&i| matches!(f.inst(i), InstData::Iconst { .. })).count(), 5);
        let cases: Vec<Vec<Val>> = [1i32, 3, 92].into_iter()
            .flat_map(|c| [47i32, 64, 96, 126, 36, 65].map(move |next| vec![Val::i32(c), Val::i32(next)]))
            .collect();
        interp_check(&orig, &m, "f", &cases);

        // Strict subset (2 of 3 switch arms): clones iconst out of block0.
        let (orig, m, changed) = sink_fn(
            "func @f(i32, i32) -> i32 export {\nblock0(tag: i32, x: i32):\n  k = iconst.i32 42\n  switch tag, block3 [1: block1, 2: block2]\nblock1:\n  r1 = iadd x, k\n  return r1\nblock2:\n  r2 = isub x, k\n  return r2\nblock3:\n  return x\n}\n",
        );
        assert!(changed);
        assert_eq!(body(&m, "f").block_insts(body(&m, "f").layout[0]).len(), 1);
        let cases: Vec<Vec<Val>> = [0i32, 1, 2, 99].into_iter()
            .flat_map(|tag| [-10i32, 0, 50].map(move |x| vec![Val::i32(tag), Val::i32(x)]))
            .collect();
        interp_check(&orig, &m, "f", &cases);

        // Negatives: load/iconst before loop, iconst in all arms, iv-step base live in both arms.
        for (name, src) in [
            ("load_before_loop", "func @f(i64, i64) -> i8 export {\nblock0(v0: i64, v1: i64):\n  v2 = load.i8 readonly notrap v1\n  brif v0, block1(v0), block2\nblock1(v3: i64):\n  v4 = iconst.i64 1\n  v5 = isub v3, v4\n  brif v5, block1(v5), block3\nblock2:\n  v6 = iconst.i8 0\n  return v6\nblock3:\n  return v2\n}\n"),
            ("iconst_all_arms", "func @f(i8, i32) -> i32 export {\nblock0(cond: i8, x: i32):\n  k = iconst.i32 42\n  brif cond, block1, block2\nblock1:\n  r1 = iadd x, k\n  return r1\nblock2:\n  r2 = isub x, k\n  return r2\n}\n"),
            ("iconst_before_loop", "func @f(i32) -> i32 export {\nblock0(n: i32):\n  step = iconst.i32 1\n  brif n, block1(n), block2\nblock1(i: i32):\n  j = isub i, step\n  brif j, block1(j), block2\nblock2:\n  return n\n}\n"),
            ("iv_base_both_arms", "func @f(i64, i64) -> i64 export {\nblock0(i: i64, cond: i64):\n  one = iconst.i64 1\n  i1 = iadd i, one\n  brif cond, block1, block2\nblock1:\n  a = iadd i, i1\n  return a\nblock2:\n  b = isub i1, i\n  return b\n}\n"),
        ] {
            assert!(!sink_fn(src).2, "{name}");
        }
    }

    #[test]
    fn case_c1_clones_iv_step_unless_base_is_live_at_merge() {
        let (orig, m, changed) = sink_fn(concat!(
            "func @f(i64, i64, i64) -> i64 export {\n",
            "block0(n: i64, k: i64, acc0: i64):\n  z = iconst.i64 0\n  c0 = icmp ult z, n\n  brif c0, block1(z, acc0), block4(acc0)\n",
            "block1(i: i64, acc: i64):\n  one = iconst.i64 1\n  i1 = iadd i, one\n  hit = icmp eq i, k\n  brif hit, block2, block3\n",
            "block2:\n  s = iadd i, i1\n  res = iadd acc, s\n  jump block4(res)\n",
            "block3:\n  more = icmp ult i1, n\n  brif more, block1(i1, acc), block4(acc)\n",
            "block4(out: i64):\n  return out\n}\n",
        ));
        assert!(changed);
        let f = body(&m, "f");
        assert!(!has_iadd(f, f.layout[1]), "expected i+1 cloned out of block1:\n{}", text(&m, "f"));
        interp_check_i64(&orig, &m, "f", &[&[0, 0, 7], &[1, 0, 7], &[5, 2, 7], &[5, 9, 7]]);

        // `p` is still used at merge `block3`, so `p1 = iadd p, 1` must not clone into `block2`.
        let (_, m, _) = sink_fn(concat!(
            "func @f(i64) -> i64 export {\n",
            "block0(p: i64):\n  b = load.i8 notrap p\n  one = iconst.i64 1\n  p1 = iadd p, one\n  lim = iconst.i8 128\n  non_ascii = icmp uge b, lim\n  brif non_ascii, block1, block2\n",
            "block1:\n  b2 = load.i8 notrap p1\n  two = iconst.i64 2\n  p2 = iadd p, two\n  u2 = uext.i64 b2\n  jump block3(p2, u2)\n",
            "block2:\n  u1 = uext.i64 b\n  jump block3(p1, u1)\n",
            "block3(next_p: i64, ch: i64):\n  diff = isub next_p, p\n  res = iadd diff, ch\n  return res\n}\n",
        ));
        let f = body(&m, "f");
        assert!(!has_iadd(f, f.layout[2]), "cloned across live merge base:\n{}", text(&m, "f"));
    }

    #[test]
    fn case_c2_rematerializes_loop_exit_addr_and_handles_edge_cases() {
        let c2_loop = |data: &str, body_ir: &str, exit_var: &str| {
            format!(
                "{data}\nfunc @f(i64, i64) -> i64 export {{\nblock0(base: i64, len: i64):\n  z = iconst.i64 0\n  c0 = icmp ult z, len\n  brif c0, block1(z), block4(z)\nblock1(i: i64):\n{body_ir}\n  one = iconst.i64 1\n  i1 = iadd i, one\n  brif b, block2, block3\nblock2:\n  res = isub {exit_var}, base\n  jump block4(res)\nblock3:\n  more = icmp ult i1, len\n  brif more, block1(i1), block4(len)\nblock4(out: i64):\n  return out\n}}\n"
            )
        };
        let check_buf = |orig: &Module, m: &Module| {
            let buf = orig.decls.data_by_name("buf").unwrap();
            let base = Interpreter::new(orig).symbol_addr(Symbol::Data(buf));
            let cases: Vec<Vec<Val>> = (0..=4u64).map(|len| vec![Val::u64(base), Val::u64(len)]).collect();
            interp_check(orig, m, "f", &cases);
        };

        // Positive: `addr = iadd base, i` rematerializes in exit `block2` via `i1 + (-1)`.
        let pos = c2_loop(r#"data @buf local rodata align 1 = "\00\00\07\00""#, "  addr = iadd base, i\n  b = load.i8 notrap addr", "addr");
        let (orig, m, changed) = sink_fn(&pos);
        assert!(changed);
        let f = body(&m, "f");
        assert!(has_iadd(f, f.layout[2]), "expected rematerialized addr in block2:\n{}", text(&m, "f"));
        check_buf(&orig, &m);

        // Regression: `q = iadd p, off` must not pick self as step; verify O2/O3 with large 64-bit offsets.
        let self_step = c2_loop(
            r#"data @buf local rodata align 1 = "\00\00\07\00\00\00\00\00\00\00\00\00\00\00\00\00""#,
            "  p = iadd base, i\n  off = iconst.i64 8\n  q = iadd p, off\n  b = load.i8 notrap q",
            "q",
        );
        let (orig, m, _) = sink_fn(&self_step);
        check_buf(&orig, &m);
        let large_off = self_step.replace("iconst.i64 8", "iconst.i64 4294967296");
        let ptr_walk = concat!(
            "func @f(i64, i64) -> i64 export {\nblock0(base: i64, end: i64):\n  jump block1(base)\n",
            "block1(p: i64):\n  off = iconst.i64 4294967296\n  q = iadd p, off\n  b = load.i8 notrap q\n  one = iconst.i64 1\n  p1 = iadd p, one\n  brif b, block2, block3\n",
            "block2:\n  res = isub q, base\n  return res\nblock3:\n  more = icmp ult p1, end\n  brif more, block1(p1), block4\nblock4:\n  z = iconst.i64 0\n  return z\n}\n",
        );
        for psrc in [large_off.as_str(), ptr_walk] {
            for level in [OptLevel::O2, OptLevel::O3] {
                let _ = opt(psrc, level);
            }
        }

        // Soundness: abort when user list hits unreachable `block5` and non-dominated `block4`.
        let (_, m, _) = sink_fn(concat!(
            "func @f(i64, i64) -> i64 export {\nblock0(base: i64, len: i64):\n  z = iconst.i64 0\n  jump block1(z)\n",
            "block1(i: i64):\n  addr = iadd base, i\n  b = load.i8 notrap addr\n  one = iconst.i64 1\n  i1 = iadd i, one\n  brif b, block2, block3\n",
            "block2:\n  r = isub addr, base\n  return r\nblock5:\n  q = iadd addr, addr\n  return q\n",
            "block3:\n  more = icmp ult i1, len\n  brif more, block1(i1), block4\nblock4:\n  x = iadd addr, base\n  return x\n}\n",
        ));
        let f = body(&m, "f");
        assert!(!has_iadd(f, f.layout[2]), "must not clone addr with unreachable user:\n{}", text(&m, "f"));
    }
}
