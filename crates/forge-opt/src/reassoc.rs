//! Reassociation of integer chains (`reassoc`).
//!
//! Per block, flattens single-use trees of one associative, commutative integer
//! op (`iadd`, `band`, `bor`, `bxor`, `umin`, `umax`, `smin`, `smax`), sorts
//! leaves by estimated arrival depth, and rebuilds only when critical-path depth
//! strictly improves. Late-arriving operands join last; already-optimal and
//! balanced trees keep their shape.
//!
//! Loop-carried reductions (`s' = ((s + a) + b) + c`, or a single leaf derived
//! from `s`) place the carried leaf last so trip-to-trip dependency is one op.
//! Operations with constants are excluded to preserve immediate/address forms.
//! Wrapping integer arithmetic keeps every regrouping bit-exact.
//!
//! Cross-trip invariant step chains `(x + k1) + k2` collapse via [`loop_steps`]
//! into `x + (k1 + k2)` with steps summed in the preheader.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;

/// Trees with more leaves are left alone.
const MAX_LEAVES: usize = 64;

fn chain_op(f: &Function, i: Inst) -> Option<(BinaryOp, [Value; 2])> {
    match *f.inst(i) {
        InstData::Binary {
            op:
                op @ (BinaryOp::Iadd
                | BinaryOp::Band
                | BinaryOp::Bor
                | BinaryOp::Bxor
                | BinaryOp::Umin
                | BinaryOp::Umax
                | BinaryOp::Smin
                | BinaryOp::Smax),
            args,
        }
            if f.value_type(f.first_result(i)).is_int() && args.iter().all(|&a| f.iconst_value(a).is_none()) =>
        {
            Some((op, args))
        }
        _ => None,
    }
}

/// Approximate instruction latency; only relative arrival order matters.
fn latency(f: &Function, i: Inst) -> u32 {
    match f.inst(i) {
        InstData::Iconst { .. } | InstData::Fconst { .. } => 0,
        InstData::Binary { op, .. } | InstData::VBinary { op, .. } => match op {
            BinaryOp::Imul | BinaryOp::Smulhi | BinaryOp::Umulhi | BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul => 3,
            BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem | BinaryOp::Fdiv => 12,
            _ => 1,
        },
        InstData::Load { .. } => 4,
        InstData::Call { .. } | InstData::CallIndirect { .. } => 12,
        _ => 1,
    }
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let stepped = loop_steps(f, two_operand_lanes(cx, f));
    stepped | trees(f)
}

/// True on x86-64 without AVX, where SSE lane ops overwrite their first operand.
fn two_operand_lanes(cx: &PassCtx, f: &Function) -> bool {
    cx.decls.x86_64
        && !cx.decls.func_by_name(&f.name).is_some_and(|id| {
            cx.decls.func(id).target_features().iter().any(|t| matches!(t.as_str(), "avx" | "avx2" | "fma") || t.starts_with("avx512"))
        })
}

/// The most invariant steps [`loop_steps`] follows back from a back edge.
const MAX_STEPS: usize = 8;

/// Loop-carried integer `iadd` or integer-lane `viadd`.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Add {
    Int,
    Lanes(VecShape),
}

fn add_of(f: &Function, i: Inst) -> Option<(Add, [Value; 2])> {
    match *f.inst(i) {
        InstData::Binary { op: BinaryOp::Iadd, args } if f.value_type(f.first_result(i)).is_int() => Some((Add::Int, args)),
        InstData::VBinary { op: BinaryOp::Iadd, shape, args } if !shape.is_float() => Some((Add::Lanes(shape), args)),
        _ => None,
    }
}

/// Back-edge value `z` equal to header param `x` plus invariant steps.
struct Steps {
    z: Inst,
    x: Value,
    add: Add,
    /// Steps from `z` back to `x`, with whether each is an in-loop constant to clone.
    steps: SmallVec<[(Value, bool); MAX_STEPS]>,
    /// Additions from `z` back to `x` (`chain[0] == z`).
    chain: SmallVec<[Inst; MAX_STEPS]>,
    preheader: Block,
}

/// Rewrites loop-carried `z = ((x + k1) + k2) + ...` to `x + (k1 + k2 + ...)`
/// with invariant steps summed in the preheader. Under `two_operand_lanes`,
/// lane chains are rewritten only when all intermediate adds become dead so no
/// extra copy of `x` is introduced.
fn loop_steps(f: &mut Function, two_operand_lanes: bool) -> bool {
    if !crate::util::may_have_loops(f) {
        return false;
    }
    let ana = crate::util::analyses_loops(f);
    let (cfg, li) = (&ana.cfg, ana.li());
    let iblock = crate::util::inst_blocks(f);
    let uses = f.use_counts();
    let mut in_loop = BitSet::new(f.blocks.len());
    let mut plans: Vec<Steps> = Vec::new();
    for l in &li.loops {
        in_loop.clear();
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        let h = l.header;
        let outside: SmallVec<[Block; 2]> = cfg.preds(h).iter().copied().filter(|p| !in_loop.contains(p.index())).collect();
        let [ph] = outside[..] else { continue };
        if !matches!(f.terminator(ph).map(|t| *f.inst(t)), Some(InstData::Jump { dest }) if dest.block == h) {
            continue;
        }
        let params = f.block_params(h);
        // Defined outside loop (`Some(false)`), or an in-loop constant (`Some(true)`).
        let invariant = |v: Value| match f.value_def(f.resolve(v)) {
            ValueDef::Param(b, _) => (!in_loop.contains(b.index())).then_some(false),
            ValueDef::Result(i, _) => {
                let b = iblock[i.index()];
                if b.is_valid() && !in_loop.contains(b.index()) {
                    Some(false)
                } else {
                    matches!(f.inst(i), InstData::Iconst { .. } | InstData::Vconst { .. }).then_some(true)
                }
            }
            ValueDef::Alias(_) => None,
        };
        for &latch in cfg.preds(h) {
            if !in_loop.contains(latch.index()) {
                continue;
            }
            let Some(t) = f.terminator(latch) else { continue };
            for e in 0..crate::util::num_edges(f, t) {
                let dest = crate::util::edge(f, t, e);
                if dest.block != h {
                    continue;
                }
                for (&x, &z) in params.iter().zip(f.list(dest.args)) {
                    let (mut cur, mut add) = (f.resolve(z), None);
                    let mut steps = SmallVec::new();
                    let mut chain = SmallVec::new();
                    while cur != x && chain.len() < MAX_STEPS {
                        let Some(i) = f.value_inst(cur).filter(|i| iblock[i.index()].is_valid() && in_loop.contains(iblock[i.index()].index())) else {
                            break;
                        };
                        let Some((a, [l, r])) = add_of(f, i).filter(|&(a, _)| add.is_none_or(|b| a == b)) else { break };
                        let next = match (invariant(l), invariant(r)) {
                            (None, Some(copy)) => {
                                steps.push((f.resolve(r), copy));
                                l
                            }
                            (Some(copy), None) => {
                                steps.push((f.resolve(l), copy));
                                r
                            }
                            _ => break,
                        };
                        add = Some(a);
                        chain.push(i);
                        cur = f.resolve(next);
                    }
                    let stays = |&i: &Inst| uses[f.first_result(i).index()] > 1;
                    if two_operand_lanes && matches!(add, Some(Add::Lanes(_))) && chain[1..].iter().any(stays) {
                        continue;
                    }
                    if cur == x && chain.len() >= 2 && !plans.iter().any(|p| p.z == chain[0]) {
                        plans.push(Steps { z: chain[0], x, add: add.unwrap(), steps, chain, preheader: ph });
                    }
                }
            }
        }
    }
    drop(ana);
    if plans.is_empty() {
        return false;
    }
    for p in &plans {
        let ty = f.value_type(f.first_result(p.z));
        let make = |f: &mut Function, args: [Value; 2]| -> Inst {
            let d = match p.add {
                Add::Int => InstData::Binary { op: BinaryOp::Iadd, args },
                Add::Lanes(shape) => InstData::VBinary { op: BinaryOp::Iadd, shape, args },
            };
            crate::util::make1(f, d, ty).0
        };
        let mut new: SmallVec<[Inst; MAX_STEPS]> = SmallVec::new();
        let mut sum: Option<Value> = None;
        // From `x` up, as the loop adds them.
        for &(k, copy) in p.steps.iter().rev() {
            let k = match f.value_inst(k) {
                Some(i) if copy => {
                    let (c, v) = crate::util::make1(f, *f.inst(i), f.value_type(k));
                    new.push(c);
                    v
                }
                _ => k,
            };
            sum = Some(match sum {
                None => k,
                Some(s) => {
                    let i = make(f, [s, k]);
                    new.push(i);
                    f.first_result(i)
                }
            });
        }
        let pos = f.blocks[p.preheader.index()].insts.len() - 1;
        f.blocks[p.preheader.index()].insts.splice(pos..pos, new);
        f.insts[p.z.index()] = match p.add {
            Add::Int => InstData::Binary { op: BinaryOp::Iadd, args: [p.x, sum.unwrap()] },
            Add::Lanes(shape) => InstData::VBinary { op: BinaryOp::Iadd, shape, args: [p.x, sum.unwrap()] },
        };
    }
    // The additions in between that nothing uses any more.
    let mut uses = f.use_counts();
    let mut dead: Vec<Inst> = Vec::new();
    for p in &plans {
        for &i in &p.chain[1..] {
            let r = f.first_result(i);
            if uses[r.index()] == 0 && !dead.contains(&i) {
                dead.push(i);
                f.for_each_arg(i, |a| uses[f.resolve(a).index()] -= 1);
            }
        }
    }
    if !dead.is_empty() {
        for &b in &f.layout {
            f.blocks[b.index()].insts.retain(|i| !dead.contains(i));
        }
    }
    true
}

/// Regroups single-use integer adds/shifts in loops before [`crate::licm`]:
/// * `(var + inv) << c` -> `(var << c) + (inv << c)` so LICM hoists `inv << c`.
/// * `(x + k1) + k2` with invariants `k1`, `k2` -> `x + (k1 + k2)` for LICM.
/// * `(x + y) + c` when `x + c` exists in the block -> `y + (x + c)`.
///
/// Only single-use inner adds are regrouped so the loop never does more work;
/// wrapping arithmetic keeps every grouping bit-exact.
pub(crate) fn loop_operands(f: &mut Function, x86_64: bool) -> bool {
    if !crate::util::may_have_loops(f) {
        return false;
    }
    let ana = crate::util::analyses_loops(f);
    let li = ana.li();
    if li.loops.is_empty() {
        return false;
    }
    let resolved = crate::util::pipe_operands_resolved(f);
    let is_iadd = |v: Value| {
        let v = if resolved { v } else { f.resolve(v) };
        matches!(f.value_inst_data(v), Some(InstData::Binary { op: BinaryOp::Iadd, .. }))
    };
    let has_candidate = li.loops.iter().any(|l| {
        l.blocks.iter().any(|&b| {
            f.block_insts(b).iter().any(|&i| match *f.inst(i) {
                InstData::Binary { op: BinaryOp::Iadd, args: [a0, a1] } => is_iadd(a0) || is_iadd(a1),
                InstData::Binary { op: BinaryOp::Ishl, args: [sum, sh] } => {
                    let sh = if resolved { sh } else { f.resolve(sh) };
                    f.iconst_value(sh).is_some() && is_iadd(sum)
                }
                _ => false,
            })
        })
    });
    if !has_candidate {
        return false;
    }
    let block_loop = li.block_loop.clone();
    let loop_blocks: Vec<Vec<Block>> = li.loops.iter().map(|l| l.blocks.clone()).collect();
    drop(ana);
    if !resolved {
        f.resolve_all_aliases();
    }
    let mut iblock = crate::util::inst_blocks(f);
    let mut uses = f.use_counts();
    // Invariant sums created here (tagged `loop_idx + 1`) until LICM hoists them.
    let mut made: Vec<u32> = vec![0; f.values.len()];
    let mut in_loop = BitSet::new(f.blocks.len());
    let mut cur_loop = usize::MAX;
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let Some(l) = block_loop.get(b.index()).copied().flatten() else { continue };
        let l = l as usize;
        if l != cur_loop {
            in_loop.clear();
            for &x in &loop_blocks[l] {
                in_loop.insert(x.index());
            }
            cur_loop = l;
        }
        let mut k = 0;
        while k < f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            k += 1;
            let tag = l as u32 + 1;
            let inv = |f: &Function, iblock: &[Block], made: &[u32], v: Value| -> bool {
                match f.value_def(v) {
                    ValueDef::Param(pb, _) => !in_loop.contains(pb.index()),
                    ValueDef::Result(d, _) => {
                        let db = iblock.get(d.index()).copied().unwrap_or(Block::INVALID);
                        !db.is_valid()
                            || !in_loop.contains(db.index())
                            || made.get(v.index()).copied() == Some(tag)
                            || matches!(f.inst(d), InstData::Iconst { .. })
                    }
                    ValueDef::Alias(_) => false,
                }
            };
            // Distribute `(var + inv) << c` -> `(var << c) + (inv << c)` for LICM/CSE.
            if let InstData::Binary { op: BinaryOp::Ishl, args: [sum, sh] } = *f.inst(i)
                && let Some(c) = f.iconst_value(sh)
            {
                let ty = f.value_type(f.first_result(i));
                if ty.is_int()
                    && (1..u64::from(ty.bits())).contains(&(c as u64))
                    && uses[sum.index()] == 1
                    && let Some(si) = f.value_inst(sum)
                    && iblock[si.index()] == b
                    && let InstData::Binary { op: BinaryOp::Iadd, args: [x0, x1] } = *f.inst(si)
                    && f.value_type(sum) == ty
                {
                    let i0 = inv(f, &iblock, &made, x0);
                    let i1 = inv(f, &iblock, &made, x1);
                    if i0 != i1 {
                        let (v_arg, inv_arg) = if i1 { (x0, x1) } else { (x1, x0) };
                        if f.iconst_value(inv_arg).is_none() {
                            let sh_for_si = match f.value_inst(sh) {
                                Some(shi) if iblock[shi.index()] == b => {
                                    let insts = &f.blocks[b.index()].insts;
                                    let sp = insts.iter().position(|&z| z == shi).unwrap();
                                    let sip = insts.iter().position(|&z| z == si).unwrap();
                                    if sp > sip {
                                        let (ni, nv) = crate::util::make1(f, *f.inst(shi), ty);
                                        f.blocks[b.index()].insts.insert(sip, ni);
                                        k += 1;
                                        iblock.push(b);
                                        uses.push(1);
                                        made.push(tag);
                                        nv
                                    } else {
                                        uses[sh.index()] += 1;
                                        sh
                                    }
                                }
                                _ => {
                                    uses[sh.index()] += 1;
                                    sh
                                }
                            };
                            *f.inst_mut(si) = InstData::Binary { op: BinaryOp::Ishl, args: [inv_arg, sh_for_si] };
                            made[sum.index()] = tag;
                            let (vi, vv) = crate::util::make1(f, InstData::Binary { op: BinaryOp::Ishl, args: [v_arg, sh] }, ty);
                            let ipos = f.blocks[b.index()].insts.iter().position(|&z| z == i).unwrap();
                            f.blocks[b.index()].insts.insert(ipos, vi);
                            k += 1;
                            iblock.push(b);
                            uses.push(1);
                            made.push(0);
                            *f.inst_mut(i) = InstData::Binary { op: BinaryOp::Iadd, args: [vv, sum] };
                            changed = true;
                            continue;
                        }
                    }
                }
            }
            let InstData::Binary { op: BinaryOp::Iadd, args: [a0, a1] } = *f.inst(i) else { continue };
            let ty = f.value_type(f.first_result(i));
            if !ty.is_int() {
                continue;
            }
            let (p, c) = match (inv(f, &iblock, &made, a0), inv(f, &iblock, &made, a1)) {
                (false, true) => (a0, a1),
                (true, false) => (a1, a0),
                _ => continue,
            };
            let Some(pi) = f.value_inst(p) else { continue };
            let InstData::Binary { op: BinaryOp::Iadd, args: [x0, x1] } = *f.inst(pi) else { continue };
            if uses[p.index()] != 1 || f.value_type(p) != ty || !iblock[pi.index()].is_valid() {
                continue;
            }
            let pb = iblock[pi.index()];
            match (inv(f, &iblock, &made, x0), inv(f, &iblock, &made, x1)) {
                (false, true) | (true, false) => {
                    let (x, k1) = if inv(f, &iblock, &made, x1) { (x0, x1) } else { (x1, x0) };
                    // Two constants are instcombine's to fold.
                    if f.iconst_value(k1).is_some() && f.iconst_value(c).is_some() {
                        continue;
                    }
                    // Ensure `c` dominates `pi`; clone in-loop constants and check same-block order.
                    if made.get(c.index()).copied() == Some(tag) && f.iconst_value(c).is_none() {
                        let Some(ci) = f.value_inst(c) else { continue };
                        let insts = &f.blocks[pb.index()].insts;
                        let (Some(cp), Some(pp)) = (insts.iter().position(|&z| z == ci), insts.iter().position(|&z| z == pi)) else { continue };
                        if cp > pp {
                            continue;
                        }
                    }
                    let c = match f.value_inst(c) {
                        Some(ci) if iblock[ci.index()].is_valid() && in_loop.contains(iblock[ci.index()].index()) => {
                            let (ni, nv) = crate::util::make1(f, *f.inst(ci), ty);
                            let at = f.blocks[pb.index()].insts.iter().position(|&x| x == pi).unwrap();
                            f.blocks[pb.index()].insts.insert(at, ni);
                            if pb == b {
                                k += 1;
                            }
                            iblock.push(pb);
                            uses.push(1);
                            made.push(tag);
                            uses[c.index()] -= 1;
                            nv
                        }
                        _ => c,
                    };
                    *f.inst_mut(pi) = InstData::Binary { op: BinaryOp::Iadd, args: [k1, c] };
                    *f.inst_mut(i) = InstData::Binary { op: BinaryOp::Iadd, args: [x, p] };
                    made[p.index()] = tag;
                    changed = true;
                }
                (false, false) => {
                    // `x + c` in this block, for `x` either operand of `p`.
                    let insts = &f.blocks[b.index()].insts;
                    let at = k - 1;
                    let same = |v: Value| v == c || (f.iconst_value(v).is_some() && f.iconst_value(v) == f.iconst_value(c));
                    let found = insts.iter().enumerate().find_map(|(n, &e)| {
                        if e == i || e == pi {
                            return None;
                        }
                        let InstData::Binary { op: BinaryOp::Iadd, args: [e0, e1] } = *f.inst(e) else { return None };
                        if f.value_type(f.first_result(e)) != ty {
                            return None;
                        }
                        [(x0, x1), (x1, x0)].into_iter().find_map(|(x, y)| {
                            ((e0 == x && same(e1)) || (e1 == x && same(e0))).then_some((n, e, x, y))
                        })
                    });
                    let Some((n, e, x, y)) = found else { continue };
                    if n > at {
                        // On x86-64, `(x + y) + imm32` already lowers to one `lea`, so hoisting
                        // `x + imm32` extends its live range for no gain. On any target, never
                        // hoist `x + c` across a remaining direct use of `x`.
                        if x86_64 && f.iconst_value(c).is_some_and(|v| i32::try_from(v).is_ok()) {
                            continue;
                        }
                        let x_used_between = insts[at + 1..n].iter().any(|&mid| {
                            let mut used = false;
                            f.for_each_arg(mid, |a| {
                                if f.resolve(a) == x {
                                    used = true;
                                }
                            });
                            used
                        });
                        if x_used_between {
                            continue;
                        }
                        // Up to the outer addition, from what is there.
                        let e = f.blocks[b.index()].insts.remove(n);
                        f.blocks[b.index()].insts.insert(at, e);
                        let InstData::Binary { args: [e0, e1], .. } = *f.inst(e) else { unreachable!() };
                        let old_c = if e0 == x { e1 } else { e0 };
                        uses[old_c.index()] -= 1;
                        uses[c.index()] += 1;
                        *f.inst_mut(e) = InstData::Binary { op: BinaryOp::Iadd, args: [x, c] };
                        k += 1;
                    }
                    let ev = f.first_result(e);
                    uses[ev.index()] += 1;
                    uses[c.index()] -= 1;
                    *f.inst_mut(i) = InstData::Binary { op: BinaryOp::Iadd, args: [y, ev] };
                    // `p` has no use left.
                    uses[x.index()] -= 1;
                    let pos = f.blocks[pb.index()].insts.iter().position(|&z| z == pi).unwrap();
                    f.blocks[pb.index()].insts.remove(pos);
                    iblock[pi.index()] = Block::INVALID;
                    if pb == b && pos < k {
                        k -= 1;
                    }
                    changed = true;
                }
                _ => {}
            }
        }
    }
    changed
}

/// Instructions [`computed_from`] looks through.
const MAX_FROM: u32 = 16;

/// Whether `v` is computed from the block parameter `p` by instructions
/// (looked through up to [`MAX_FROM`] of them; `false` past that).
fn computed_from(f: &Function, v: Value, p: Value) -> bool {
    let mut stack: SmallVec<[Value; 8]> = SmallVec::new();
    stack.push(v);
    let mut budget = MAX_FROM;
    while let Some(v) = stack.pop() {
        let v = f.resolve(v);
        if v == p {
            return true;
        }
        let Some(i) = f.value_inst(v) else { continue };
        if budget == 0 {
            return false;
        }
        budget -= 1;
        f.for_each_arg(i, |a| stack.push(a));
    }
    false
}

fn trees(f: &mut Function) -> bool {
    // Three leaves take two nodes of one operation in one block.
    let mut any = false;
    'scan: for &b in &f.layout {
        let mut seen = [false; 8];
        for &i in f.block_insts(b) {
            if let Some((op, _)) = chain_op(f, i) {
                let k = match op {
                    BinaryOp::Iadd => 0,
                    BinaryOp::Band => 1,
                    BinaryOp::Bor => 2,
                    BinaryOp::Bxor => 3,
                    BinaryOp::Umin => 4,
                    BinaryOp::Umax => 5,
                    BinaryOp::Smin => 6,
                    _ => 7,
                };
                if seen[k] {
                    any = true;
                    break 'scan;
                }
                seen[k] = true;
            }
        }
    }
    if !any {
        return false;
    }
    f.resolve_all_aliases();
    let mut uses = f.use_counts();
    // Depth of the values of the block being looked at (0 elsewhere).
    let mut depth = vec![0u32; f.values.len()];
    // Transitive carried-parameter dependency bitmask for the current block
    // (0 elsewhere); lazily allocated once per function and cleared per block.
    let mut dep_mask: Vec<u64> = Vec::new();
    // Instructions of that block (by the index of the block, plus one).
    let mut home = vec![0u32; f.insts.len()];
    // Nodes whose only use is a node of the same operation in their block.
    let mut inner = vec![false; f.insts.len()];
    let mut dead = vec![false; f.insts.len()];
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let tag = bi as u32 + 1;
        let insts: Vec<Inst> = f.block_insts(b).to_vec();
        let mut trees = false;
        for &i in &insts {
            home[i.index()] = tag;
            let Some((op, args)) = chain_op(f, i) else { continue };
            for a in args {
                if uses[a.index()] == 1
                    && let Some(d) = f.value_inst(a)
                    && home[d.index()] == tag
                    && chain_op(f, d).is_some_and(|(o, _)| o == op)
                    && f.value_type(a) == f.value_type(f.first_result(i))
                {
                    inner[d.index()] = true;
                    trees = true;
                }
            }
        }
        if !trees {
            continue;
        }
        // Values the block passes to a block parameter: a tree that becomes
        // the parameter it adds to is a sum carried from trip to trip.
        let mut carried: SmallVec<[(Value, Value); 8]> = SmallVec::new();
        if let Some(t) = f.terminator(b) {
            for e in 0..crate::util::num_edges(f, t) {
                let dest = crate::util::edge(f, t, e);
                for (&a, &p) in f.list(dest.args).iter().zip(f.block_params(dest.block)) {
                    carried.push((f.resolve(a), p));
                }
            }
        }
        // Track transitive carried-param dependencies so a carried param `p` is not
        // forced last when another leaf in the same tree already depends on `p`.
        let has_carried = !carried.is_empty();
        if has_carried {
            if dep_mask.len() < f.values.len() {
                dep_mask.resize(f.values.len(), 0);
            }
            for (ci, &(_, p)) in carried.iter().enumerate().take(64) {
                dep_mask[p.index()] |= 1u64 << ci;
            }
        }
        let mut out: Vec<Inst> = Vec::with_capacity(insts.len());
        let mut removed = false;
        for &i in &insts {
            let own = latency(f, i);
            let mut d = 0;
            let mut dm_val = 0u64;
            f.for_each_arg(i, |a| {
                d = d.max(depth[a.index()]);
                if has_carried {
                    dm_val |= dep_mask[a.index()];
                }
            });
            for r in f.inst_results(i) {
                depth[r.index()] = d + own;
                if has_carried {
                    dep_mask[r.index()] = dm_val;
                }
            }
            let Some((op, args)) = chain_op(f, i).filter(|_| !inner[i.index()]) else {
                out.push(i);
                continue;
            };
            // The leaves of the tree below `i`, and its inner nodes.
            let mut leaves: SmallVec<[(u32, Value); 8]> = SmallVec::new();
            let mut nodes: SmallVec<[Inst; 8]> = SmallVec::new();
            let mut stack: SmallVec<[Value; 8]> = SmallVec::from_slice(&[args[1], args[0]]);
            while let Some(v) = stack.pop() {
                match f.value_inst(v).filter(|d| inner[d.index()] && home[d.index()] == tag && uses[v.index()] == 1 && chain_op(f, *d).is_some_and(|(o, _)| o == op)) {
                    Some(n) => {
                        let (_, a) = chain_op(f, n).unwrap();
                        nodes.push(n);
                        stack.push(a[1]);
                        stack.push(a[0]);
                    }
                    None => leaves.push((depth[v.index()], v)),
                }
            }
            if leaves.len() < 3 || leaves.len() > MAX_LEAVES {
                out.push(i);
                continue;
            }
            // In order of depth (and of the source, for equal depths), each
            // leaf added to the sum of those before it.
            leaves.sort_by_key(|l| l.0);
            let sum = |d: u32, l: u32| d.max(l) + 1;
            let best = leaves[1..].iter().fold(leaves[0].0, |d, l| sum(d, l.0));
            let root = f.first_result(i);
            // A loop-carried reduction (`s' = s + ...`, or the sole leaf derived
            // from `s`) joins last so trip-to-trip dependency is one op.
            let back = carried.iter().enumerate().filter(|(_, c)| c.0 == root).find_map(|(ci, &(_, p))| {
                if leaves.iter().any(|l| l.1 == p) {
                    if leaves.iter().filter(|l| l.1 == p).count() != 1 {
                        return None;
                    }
                    // Do not force `p` last when another leaf in this tree already depends on `p`.
                    if ci < 64 && leaves.iter().any(|l| l.1 != p && (dep_mask[l.1.index()] & (1u64 << ci)) != 0) {
                        return None;
                    }
                    return Some(p);
                }
                let mut from = leaves.iter().filter(|l| computed_from(f, l.1, p));
                match (from.next(), from.next()) {
                    (Some(l), None) => Some(l.1),
                    _ => None,
                }
            });
            if let Some(p) = back {
                let k = leaves.iter().position(|l| l.1 == p).unwrap();
                let last = leaves.remove(k);
                if args.contains(&p) {
                    let other = if args[0] == p { args[1] } else { args[0] };
                    let rest_best = leaves[1..].iter().fold(leaves[0].0, |d, l| sum(d, l.0));
                    if rest_best >= depth[other.index()] {
                        out.push(i);
                        continue;
                    }
                }
                leaves.push(last);
            } else if best >= depth[root.index()] {
                out.push(i);
                continue;
            }
            let ty = f.value_type(root);
            let min_pos = usize::from(out.first().is_some_and(|&x| matches!(f.inst(x), InstData::LandingPad)));
            let mut emit_pair = |lhs: (u32, Value), rhs: (u32, Value)| -> (u32, Value) {
                let n = f.make_inst(InstData::Binary { op, args: [lhs.1, rhs.1] }, &[ty]);
                f.copy_loc(i, n);
                let nd = sum(lhs.0, rhs.0);
                let nv = f.first_result(n);
                depth.push(nd);
                if has_carried {
                    let m = dep_mask[lhs.1.index()] | dep_mask[rhs.1.index()];
                    dep_mask.push(m);
                }
                uses.push(1);
                home.push(tag);
                inner.push(false);
                dead.push(false);
                let pos_of = |v: Value| -> usize {
                    f.value_inst(v)
                        .filter(|inst| home[inst.index()] == tag)
                        .and_then(|inst| out.iter().rposition(|&x| x == inst))
                        .map_or(0, |p| p + 1)
                };
                let ins_pos = pos_of(lhs.1).max(pos_of(rhs.1)).max(min_pos);
                out.insert(ins_pos, n);
                (nd, nv)
            };
            let prefix = &leaves[..leaves.len() - 1];
            let acc_pair = if prefix.len() == 4
                && sum(sum(prefix[0].0, prefix[1].0), sum(prefix[2].0, prefix[3].0))
                    < sum(sum(sum(prefix[0].0, prefix[1].0), prefix[2].0), prefix[3].0)
            {
                let p0 = emit_pair(prefix[0], prefix[1]);
                let p1 = emit_pair(prefix[2], prefix[3]);
                emit_pair(p0, p1)
            } else {
                let mut cur = prefix[0];
                for &leaf in &prefix[1..] {
                    cur = emit_pair(cur, leaf);
                }
                cur
            };
            let rest = [acc_pair, leaves[leaves.len() - 1]];
            *f.inst_mut(i) = InstData::Binary { op, args: [rest[0].1, rest[1].1] };
            depth[root.index()] = rest[0].0.max(rest[1].0) + 1;
            out.push(i);
            for n in nodes {
                dead[n.index()] = true;
                removed = true;
            }
            changed = true;
        }
        if removed {
            out.retain(|i| !dead[i.index()]);
        }
        for &i in &insts {
            for r in f.inst_results(i) {
                depth[r.index()] = 0;
                if has_carried {
                    dep_mask[r.index()] = 0;
                }
            }
        }
        for &i in &out {
            for r in f.inst_results(i) {
                depth[r.index()] = 0;
                if has_carried {
                    dep_mask[r.index()] = 0;
                }
            }
        }
        if has_carried {
            for &(_, p) in carried.iter().take(64) {
                dep_mask[p.index()] = 0;
            }
        }
        f.blocks[b.index()].insts = out;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptLevel;
    use crate::test_util::{body, count_ops, interp_check, parse, run_pass_all, run_pass_fn, run_passes_fn, text};
    use forge_interp::Val;

    const WRAPPING: [u64; 5] = [0, 1, 3, 1 << 63, u64::MAX];

    fn reassoc_all(src: &str) -> (Module, Module, bool) {
        run_pass_all(src, "reassoc", OptLevel::O3)
    }

    fn u64_cases(rows: &[&[u64]]) -> Vec<Vec<Val>> {
        rows.iter().map(|r| r.iter().map(|&x| Val::u64(x)).collect()).collect()
    }

    /// Runs LICM (invoking `loop_operands`) on `name` and returns before/after `iadd` counts in the `bxor` block.
    fn regrouped(src: &str, name: &str) -> (usize, usize) {
        let (orig, m, _) = run_pass_fn(src, name, "licm", OptLevel::O3);
        let (block, _) = body(&orig, name)
            .layout_insts()
            .find(|&(_, i)| matches!(*body(&orig, name).inst(i), InstData::Binary { op: BinaryOp::Bxor, .. }))
            .unwrap();
        let adds = |m: &Module| {
            let f = body(m, name);
            f.block_insts(block).iter().filter(|&&i| matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Iadd, .. })).count()
        };
        let cases: Vec<Vec<Val>> = WRAPPING.iter().flat_map(|&a| {
            WRAPPING.iter().flat_map(move |&b| [0u64, 1, 2, 5].map(move |n| vec![Val::u64(a), Val::u64(b), Val::u64(n)]))
        }).collect();
        interp_check(&orig, &m, name, &cases);
        (adds(&orig), adds(&m))
    }

    #[test]
    fn late_operand_and_loop_carried_sum_join_last() {
        let (orig, m, changed) = reassoc_all(concat!(
            "func @round(i64, i64, i64, i64) -> i64 export {\n",
            "block0(e: i64, a: i64, f: i64, w: i64):\n  five = iconst.i64 5\n  r = rotl a, five\n  t0 = iadd e, r\n  t1 = iadd t0, f\n  t2 = iadd t1, w\n",
            "  r2 = rotl t2, five\n  u0 = iadd a, r2\n  u1 = iadd u0, f\n  u2 = iadd u1, w\n  return u2\n}\n",
        ));
        assert!(changed);
        let f = body(&m, "round");
        let b = f.entry_block().unwrap();
        let mut ends = 0;
        for &i in f.block_insts(b) {
            if let InstData::Binary { op: BinaryOp::Iadd, args } = *f.inst(i) {
                let rot = |v: Value| matches!(f.value_inst_data(v), Some(InstData::Binary { op: BinaryOp::Rotl, .. }));
                assert!(!(rot(args[0]) && rot(args[1])));
                if rot(args[0]) || rot(args[1]) {
                    ends += 1;
                    let other = if rot(args[0]) { args[1] } else { args[0] };
                    assert!(matches!(f.value_inst_data(other), Some(InstData::Binary { op: BinaryOp::Iadd, .. })), "{m}");
                }
            }
        }
        assert_eq!(ends, 2, "{m}");
        assert_eq!(f.block_insts(b).len(), body(&orig, "round").block_insts(b).len());
        interp_check(&orig, &m, "round", &u64_cases(&[&[1, 2, 3, 4], &[u64::MAX, 1 << 63, 0x1234_5678_9abc_def0, 7], &[0, 0, 0, 0]]));

        // `s` is rewritten to join last; `u` already joins last and keeps block length.
        let (orig, m, changed) = reassoc_all(concat!(
            "func @carry(i64, i64) -> i64 export {\n",
            "block0(n: i64, x: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(zero, zero, zero)\n",
            "block1(i: i64, s: i64, u: i64):\n  a = imul i, x\n  b = bxor i, x\n  t0 = iadd s, a\n  t1 = iadd t0, b\n  t2 = iadd t1, i\n",
            "  p = iadd a, b\n  q = iadd i, x\n  r = iadd p, q\n  v = iadd u, r\n  next = iadd i, one\n  more = icmp ne next, n\n  brif more, block1(next, t2, v), block2(t2, v)\n",
            "block2(rs: i64, ru: i64):\n  out = bxor rs, ru\n  return out\n}\n",
        ));
        assert!(changed);
        let f = body(&m, "carry");
        let h = f.layout[1];
        let InstData::Brif { then_dest, .. } = *f.inst(f.terminator(h).unwrap()) else { panic!("{m}") };
        let args = f.list(then_dest.args).to_vec();
        for (k, kept) in [(1, false), (2, true)] {
            let param = f.block_params(h)[k];
            let Some(InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) = f.value_inst_data(args[k]) else { panic!("{m}") };
            assert!(*x == param || *y == param, "param {k} added last:\n{m}");
            if kept {
                let ov = body(&orig, "carry");
                assert_eq!(f.block_insts(h).len(), ov.block_insts(ov.layout[1]).len());
            }
        }
        interp_check(&orig, &m, "carry", &u64_cases(&[&[1, 5], &[3, 7], &[17, u64::MAX], &[9, 0x1234_5678_9abc_def0]]));
    }

    #[test]
    fn unchanged_shapes_shared_nodes_and_cross_block_defs_stay_intact() {
        let (orig, m, changed) = reassoc_all(concat!(
            "func @flat(i64, i64, i64, i64) -> i64 export {\nblock0(a: i64, b: i64, c: i64, d: i64):\n  t0 = iadd a, b\n  t1 = iadd t0, c\n  t2 = iadd t1, d\n  return t2\n}\n",
            "func @addr(i64, i64) -> i64 export {\nblock0(p: i64, i: i64):\n  three = iconst.i64 3\n  s = ishl i, three\n  a = iadd p, s\n  k = iconst.i64 16\n  q = iadd a, k\n  v = load.i64 q\n  return v\n}\n",
            "func @pair(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  m = imul a, b\n  t = iadd m, a\n  return t\n}\n",
            "func @shared(i64, i64, i64, i64) -> i64 export {\nblock0(a: i64, b: i64, c: i64, p: i64):\n  m = imul a, b\n  n = imul m, b\n  t0 = iadd n, a\n  t1 = iadd t0, c\n  store t0, p\n  return t1\n}\n",
        ));
        assert!(!changed, "{m}");
        assert_eq!(orig.to_string(), m.to_string());

        // Pre-loop `t0 = iadd a, b` must not be pulled across block boundaries.
        let (orig, m, _) = reassoc_all(concat!(
            "func @loop(i64, i64, i64) -> i64 export {\n",
            "block0(a: i64, b: i64, n: i64):\n  t0 = iadd a, b\n  zero = iconst.i64 0\n  jump block1(zero, zero)\n",
            "block1(i: i64, s: i64):\n  m = imul s, a\n  k = imul m, b\n  t1 = iadd k, t0\n  t2 = iadd t1, i\n  one = iconst.i64 1\n  j = iadd i, one\n  more = icmp ult j, n\n  brif more, block1(j, t2), block2\n",
            "block2:\n  return t2\n}\n",
        ));
        let f = body(&m, "loop");
        assert!(f.block_insts(f.entry_block().unwrap()).iter().any(|&i| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Iadd, .. })));
        interp_check(&orig, &m, "loop", &u64_cases(&[&[1, 2, 5], &[7, 9, 0], &[u64::MAX, 3, 4]]));
    }

    #[test]
    fn every_chain_operation_and_width_computes_the_same_value() {
        for op in ["iadd", "band", "bor", "bxor"] {
            for ty in ["i8", "i16", "i32", "i64"] {
                let src = format!(
                    "func @f(i64, i64, i64, i64) -> i64 export {{\nblock0(a0: i64, b0: i64, c0: i64, d0: i64):\n  a = trunc.{ty} a0\n  b = trunc.{ty} b0\n  c = trunc.{ty} c0\n  d = trunc.{ty} d0\n  m = imul a, b\n  n = imul m, c\n  t0 = {op} n, a\n  t1 = {op} t0, b\n  t2 = {op} d, t1\n  t3 = {op} t2, c\n  x = isub t3, m\n  u0 = {op} x, a\n  u1 = {op} u0, t3\n  u2 = {op} u1, d\n  r = uext.i64 u2\n  return r\n}}\n"
                );
                let src = if ty == "i64" {
                    src.replace("trunc.i64 ", "iadd zero, ")
                        .replace("  a = ", "  zero = iconst.i64 0\n  a = ")
                        .replace("  r = uext.i64 u2\n  return r", "  return u2")
                } else {
                    src
                };
                let (orig, m, changed) = reassoc_all(&src);
                assert!(changed, "{op} {ty}:\n{m}");
                let pat = format!(" = {op} ");
                assert_eq!(count_ops(&text(&m, "f"), &pat), count_ops(&text(&orig, "f"), &pat));
                let mut x = 0x9E37_79B9_7F4A_7C15u64;
                let mut next = || {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    Val::u64(x)
                };
                let cases: Vec<Vec<Val>> = (0..64).map(|_| vec![next(), next(), next(), next()]).collect();
                interp_check(&orig, &m, "f", &cases);
            }
        }
    }

    #[test]
    fn loop_operands_regroups_invariants_shares_step_and_respects_hoist_guards() {
        let nest = concat!(
            "func @nest(i64, i64, i64) -> i64 export {\n",
            "block0(a: i64, b: i64, n: i64):\n  zero = iconst.i64 0\n  jump block1(zero, b)\n",
            "block1(i: i64, acc: i64):\n  go = icmp ult i, n\n  brif go, block2(zero, acc), block5\n",
            "block2(j: i64, s: i64):\n  inner = icmp ult j, n\n  brif inner, block3, block4\n",
            "block3:\n  t = iadd j, i\n  ta = iadd t, a\n  one = iconst.i64 1\n  u = iadd ta, one\n  s2 = bxor s, u\n  j2 = iadd j, one\n  jump block2(j2, s2)\n",
            "block4:\n  o = iconst.i64 1\n  i2 = iadd i, o\n  jump block1(i2, s)\n",
            "block5:\n  return acc\n}\n",
        );
        assert_eq!(regrouped(nest, "nest"), (4, 2));
        assert_eq!(regrouped(&nest.replace("s2 = bxor s, u", "s1 = bxor s, u\n  s2 = bxor s1, t"), "nest"), (4, 3));

        let pair = concat!(
            "func @pair(i64, i64, i64) -> i64 export {\n",
            "block0(a: i64, b: i64, n: i64):\n  zero = iconst.i64 0\n  jump block1(zero, b, zero)\n",
            "block1(x: i64, y: i64, acc: i64):\n  go = icmp ult x, n\n  brif go, block2, block3\n",
            "block2:\n  t = iadd x, y\n  c = iconst.i64 3\n  u = iadd t, c\n  acc2 = bxor acc, u\n  d = iconst.i64 3\n  x3 = iadd x, d\n  y2 = iadd y, a\n  jump block1(x3, y2, acc2)\n",
            "block3:\n  return acc\n}\n",
        );
        assert_eq!(regrouped(pair, "pair"), (4, 3));
        assert_eq!(regrouped(&pair.replace("d = iconst.i64 3", "d = iconst.i64 4"), "pair"), (4, 4));

        // On x86-64, `(x + y) + imm32` folds into `lea`; on any target, never hoist across a direct use of `x`.
        for (src, x86) in [
            (pair.replace("iconst.i64 3", "iconst.i64 1"), true),
            (pair.replace("iconst.i64 3", "iconst.i64 1").replace("acc2 = bxor acc, u", "acc1 = bxor acc, u\n  acc2 = bxor acc1, x"), false),
        ] {
            let mut m = parse(&src);
            m.decls.x86_64 = x86;
            let id = m.decls.func_by_name("pair").unwrap();
            assert!(!loop_operands(m.bodies[id.index()].as_mut().unwrap(), x86));
        }
    }

    #[test]
    fn loop_invariant_add_distributes_across_shift_left() {
        let src = concat!(
            "func @dist(i64, i64, i64) -> i64 export {\n",
            "block0(base: i64, inv: i64, n: i64):\n  zero = iconst.i64 0\n  jump block1(zero, zero)\n",
            "block1(j: i64, acc: i64):\n  go = icmp ult j, n\n  brif go, block2, block3\n",
            "block2:\n  sum = iadd j, inv\n  c4 = iconst.i64 4\n  off = ishl sum, c4\n  p = iadd base, off\n  acc2 = bxor acc, p\n  one = iconst.i64 1\n  j2 = iadd j, one\n  jump block1(j2, acc2)\n",
            "block3:\n  return acc\n}\n",
        );
        let (orig, m) = run_passes_fn(src, "dist", &["reassoc", "licm", "dce"], OptLevel::O3);
        let f = body(&m, "dist");
        assert_eq!(f.block_insts(f.layout[2]).iter().filter(|&&i| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Ishl, .. })).count(), 1);
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Ishl, .. })).count(), 2);
        let cases: Vec<Vec<Val>> = WRAPPING.iter().flat_map(|&a| {
            [0u64, 1, 7, u64::MAX - 3].into_iter().flat_map(move |b| [0u64, 1, 5].map(move |n| vec![Val::u64(a), Val::u64(b), Val::u64(n)]))
        }).collect();
        interp_check(&orig, &m, "dist", &cases);

        let shared = src.replace("acc2 = bxor acc, p", "t1 = bxor acc, p\n  acc2 = bxor t1, sum");
        let (_, m2, _) = run_pass_fn(&shared, "dist", "reassoc", OptLevel::O3);
        assert_eq!(body(&m2, "dist").layout_insts().filter(|&(_, i)| matches!(body(&m2, "dist").inst(i), InstData::Binary { op: BinaryOp::Ishl, .. })).count(), 1);
    }

    #[test]
    fn carried_param_inner_subtree_dependent_leaf_and_four_way_pairs() {
        let is_mul = |f: &Function, v: Value| f.value_inst_data(v).is_some_and(|d| matches!(d, InstData::Binary { op: BinaryOp::Imul, .. }));

        // Outermost carried `s`: reassociate inner `a3` so deep `imul` joins last inside `a3`.
        let (orig, m, changed) = run_pass_fn(concat!(
            "func @f(i32, i32, i32, i32) -> i32 export {\n",
            "block0(x: i32, y: i32, z: i32, n: i32):\n  zero = iconst.i32 0\n  jump block1(zero, zero)\n",
            "block1(i: i32, s: i32):\n  go = icmp ult i, n\n  brif go, block2, block3\n",
            "block2:\n  t1 = imul x, y\n  t2 = imul t1, z\n  a1 = iadd t2, x\n  a2 = iadd a1, y\n  a3 = iadd a2, z\n  s2 = iadd s, a3\n  one = iconst.i32 1\n  i2 = iadd i, one\n  jump block1(i2, s2)\n",
            "block3:\n  return s\n}\n",
        ), "f", "reassoc", OptLevel::O3);
        assert!(changed);
        let f = body(&m, "f");
        let s2 = f.list(crate::util::edge(f, f.terminator(f.layout[2]).unwrap(), 0).args)[1];
        let s_param = f.block_params(f.layout[1])[1];
        let InstData::Binary { op: BinaryOp::Iadd, args } = *f.inst(f.value_inst(s2).unwrap()) else { panic!("{f}") };
        assert!(args.contains(&s_param));
        let other = if args[0] == s_param { args[1] } else { args[0] };
        let InstData::Binary { op: BinaryOp::Iadd, args: oargs } = *f.inst(f.value_inst(other).unwrap()) else { panic!("{f}") };
        assert!(is_mul(f, oargs[0]) || is_mul(f, oargs[1]), "{f}");
        let cases: Vec<Vec<Val>> = [0u128, 1, 5].map(|n| [7, 13, 29, n].map(|v| Val::new(Type::I32, v)).to_vec()).to_vec();
        interp_check(&orig, &m, "f", &cases);

        // Dependent leaf `late` arrives after `s`, so `late` must stay outermost.
        let (orig, m, _) = run_pass_fn(concat!(
            "func @f(i32, i32, i32) -> i32 export {\n",
            "block0(x: i32, y: i32, n: i32):\n  zero = iconst.i32 0\n  jump block1(zero, x)\n",
            "block1(i: i32, s: i32):\n  go = icmp ult i, n\n  brif go, block2, block3\n",
            "block2:\n  k = iconst.i32 7\n  m1 = imul s, x\n  late = imul m1, y\n  t1 = iadd s, k\n  t2 = iadd t1, y\n  s2 = iadd t2, late\n  one = iconst.i32 1\n  i2 = iadd i, one\n  jump block1(i2, s2)\n",
            "block3:\n  return s\n}\n",
        ), "f", "reassoc", OptLevel::O3);
        let f = body(&m, "f");
        let s2 = f.list(crate::util::edge(f, f.terminator(f.layout[2]).unwrap(), 0).args)[1];
        let InstData::Binary { op: BinaryOp::Iadd, args } = *f.inst(f.value_inst(s2).unwrap()) else { panic!("{f}") };
        assert!(is_mul(f, args[0]) || is_mul(f, args[1]), "{f}");
        let cases: Vec<Vec<Val>> = [0u128, 1, 5].map(|n| [11, 19, n].map(|v| Val::new(Type::I32, v)).to_vec()).to_vec();
        interp_check(&orig, &m, "f", &cases);

        // 4-way reduction builds balanced pairs placed right after `a1`, before `a2`.
        let (_, m, changed) = run_pass_fn(concat!(
            "func @f(i64, i64) -> i64 local {\n",
            "block0(p: i64, n: i64):\n  z = iconst.i64 0\n  jump block1(z, z)\n",
            "block1(i: i64, acc: i64):\n  c = icmp ult i, n\n  brif c, block2, block3\n",
            "block2:\n  a0 = load.i64 notrap p\n  a1 = load.i64 notrap p+8\n  a2 = load.i64 notrap p+16\n  a3 = load.i64 notrap p+24\n",
            "  s0 = iadd acc, a0\n  s1 = iadd s0, a1\n  s2 = iadd s1, a2\n  s3 = iadd s2, a3\n  k1 = iconst.i64 1\n  i2 = iadd i, k1\n  jump block1(i2, s3)\n",
            "block3:\n  return acc\n}\n",
        ), "f", "reassoc", OptLevel::O3);
        assert!(changed);
        let f = body(&m, "f");
        let insts = f.block_insts(f.layout[2]);
        let loads: Vec<usize> = insts.iter().enumerate().filter_map(|(pos, &i)| matches!(f.inst(i), InstData::Load { .. }).then_some(pos)).collect();
        let first_add = insts.iter().position(|&i| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Iadd, .. })).unwrap();
        assert!(first_add > loads[1] && first_add < loads[2], "{f}");
    }
}
