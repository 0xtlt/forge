//! Reassociation of integer chains (`reassoc`).
//!
//! `((e + rol(a, 5)) + f) + w` is three additions whichever way it is
//! written, but the order decides how long after its last operand the sum
//! is ready. Written as in the source, with the operand that arrives last
//! (`rol(a, 5)`, computed from the previous round's sum) added first, every
//! addition of the chain waits for it: three additions per round on the
//! path that goes round after round. As `((e + f) + w) + rol(a, 5)` the
//! other operands are summed while it is computed and it joins with one
//! addition. The 80 rounds of a SHA-1 block are one such chain each
//! (M4: 77 ms -> 49 ms for 1000 buffers of 64 KiB, against 48 ms for LLVM).
//!
//! Per block, for each tree of one associative and commutative integer
//! operation (`iadd`, `band`, `bor`, `bxor`, `umin`, `umax`, `smin`,
//! `smax`) whose inner nodes have no other use:
//! * the *depth* of a value is the latency of the longest chain of
//!   instructions of the block that leads to it (0 for what the block
//!   starts with: parameters, constants, values of other blocks);
//! * the tree's leaves are put in order of depth and each is combined with
//!   the result of those before it, so that the last to arrive joins last;
//! * the tree is rewritten only when the root is less deep that way than
//!   it is. Chains whose order is already right keep their shape, and with
//!   it whatever the passes before and the instruction selection after
//!   recognize in it; so do balanced trees, which a chain does not
//!   improve on.
//!
//! A tree whose root the block passes back to one of its leaves, a loop's
//! parameter (`s' = ((s + a) + b) + c`), is a sum carried from trip to
//! trip: that leaf is there when the block starts but only after the
//! previous trip's root, whatever depth it has here. It is added last
//! (`((a + b) + c) + s`), so the trips wait for one addition each instead
//! of one per leaf; the other leaves keep the order above. So is the one
//! leaf computed from that parameter in the trip, when no other is: the
//! Wagner-Fischer step `c' = min(min(up + 1, c + 1), diag + cost)` waits
//! for `c + 1` and two minimums a trip, as `min(min(up + 1, diag + cost),
//! c + 1)` for one (M4, the `bddicken/languages` Levenshtein distance:
//! the trip goes from 3.0 cycles to 2.1). `runroll`'s
//! per-trip sums (`s + ((a0 + a1) + (a2 + a3))`) already add it last and
//! keep their shape.
//!
//! An operation with a constant is no node of a tree: the constant stays
//! the outermost operand, where the passes before put it and where an
//! address or an immediate form takes it (`base + index * 8 + 16`).
//!
//! On x86-64 `(x + y) + k` of `i32` is one `lea k(x, y)`, which on Zen 4 has
//! its result one cycle after the index and two after the base: the operand
//! that arrives last goes second, where the index comes from (MD5 waits for
//! one such sum in each of its 64 steps). A sum of `i64` keeps its order: it
//! may be an address, and a load takes base and index alike.
//!
//! The new nodes take the place of the root: every leaf is computed before
//! it, and the old inner nodes, which only it used, are removed. Integer
//! arithmetic wraps, so the result is the same bit for bit.
//!
//! Across trips of a loop, a value its back edge passes as `(x + k1) + k2`,
//! where `x` is the header's parameter and the `k` are loop invariants,
//! waits for every addition on the path that goes from trip to trip. As
//! `x + (k1 + k2)`, with the steps summed before the loop, it waits for
//! one ([`loop_steps`]).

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

/// Cycles from the operands of `i` to its result, about: what matters is
/// which operand of a chain arrives last, not by how much.
fn latency(f: &Function, i: Inst) -> u32 {
    match f.inst(i) {
        InstData::Iconst { .. } | InstData::Fconst { .. } => 0,
        InstData::Binary { op, .. } | InstData::VBinary { op, .. } => match op {
            BinaryOp::Imul
            | BinaryOp::Smulhi
            | BinaryOp::Umulhi
            | BinaryOp::Fadd
            | BinaryOp::FaddFast
            | BinaryOp::Fsub
            | BinaryOp::FsubFast
            | BinaryOp::Fmul
            | BinaryOp::FmulFast => 3,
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
    stepped | trees(f, cx.decls.x86_64)
}

/// The inner addition of `(x + y) + k`, an `i32` sum for one `lea`.
fn lea_sum(f: &Function, i: Inst) -> Option<(Inst, [Value; 2])> {
    let InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } = *f.inst(i) else { return None };
    // (`cse` puts a constant with more uses first.)
    let sum = match (f.iconst_value(a), f.iconst_value(b)) {
        (None, Some(_)) => a,
        (Some(_), None) => b,
        _ => return None,
    };
    if f.value_type(sum) != Type::I32 {
        return None;
    }
    let inner = f.value_inst(sum)?;
    chain_op(f, inner).filter(|c| c.0 == BinaryOp::Iadd).map(|(_, args)| (inner, args))
}

/// Whether lane operations take SSE's two-operand forms, which overwrite
/// their first operand: an x86-64 function without AVX.
fn two_operand_lanes(cx: &PassCtx, f: &Function) -> bool {
    cx.decls.x86_64
        && !cx.decls.func_by_name(&f.name).is_some_and(|id| {
            cx.decls.func(id).target_features().iter().any(|t| matches!(t.as_str(), "avx" | "avx2" | "fma") || t.starts_with("avx512"))
        })
}

/// The most invariant steps [`loop_steps`] follows back from a back edge.
const MAX_STEPS: usize = 8;

/// An addition of a loop-carried value and an invariant: an integer `iadd`
/// or a `viadd` of integer lanes.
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

/// A back-edge value `z` that is the header parameter `x` plus invariant
/// steps.
struct Steps {
    /// The instruction computing `z`, rewritten to `x + sum`.
    z: Inst,
    x: Value,
    add: Add,
    /// The steps, from `z` back to `x`, each with whether it is a constant
    /// inside the loop (copied before it).
    steps: SmallVec<[(Value, bool); MAX_STEPS]>,
    /// The additions from `z` back to `x` (the first is `z`'s).
    chain: SmallVec<[Inst; MAX_STEPS]>,
    preheader: Block,
}

/// Rewrites a loop-carried `z = ((x + k1) + k2) + ...` to `x + (k1 + k2 + ...)`,
/// summing the invariant steps in the loop's preheader, where `x` is the
/// header parameter the back edge passes `z` to. ahash's 128-bit lane pair
/// steps by the key twice per 32-byte block: two dependent vector additions
/// a trip, the longest path of its loop (M4: 1.054x LLVM, which adds the
/// doubled key once). The additions in between stay for their other uses,
/// or go when they have none. With `two_operand_lanes`, an addition of
/// lanes that stays costs a copy of `x` next to the new one, more than the
/// shorter path saves (ahash on Zen 4: +0.7%): lanes are then summed only
/// when the additions in between go.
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
        // Defined before the loop (`Some(false)`), or a constant inside it
        // (`Some(true)`).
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

/// Integer additions of a loop regrouped around what the loop does not
/// change, before [`crate::licm`] hoists:
/// * `(x + k1) + k2`, with `k1` and `k2` invariant in the innermost loop
///   of the outer addition (defined before it, or constants) and `x` not:
///   `x + (k1 + k2)`, and LICM computes `k1 + k2` before the loop. One
///   addition a trip goes (`a(i, j) = (i + j) * (i + j + 1) / 2 + i + 1`
///   with `j` the counter: `.. + (i + 1)`, the sum the outer loop already
///   makes for its own counter). Chains of such steps collapse one by one.
/// * `(x + y) + c` with `c` invariant and both `x` and `y` changed by the
///   loop, in a block that also computes `x + c` (a counter and its next
///   value): `y + (x + c)`, the addition `x + y` gone. `x + c` moves up to
///   the outer addition when it comes after it in the block.
///
/// Only an inner addition with no other use is regrouped: the loop never
/// computes more than it did. Integer addition wraps, so every grouping
/// gives the same bits.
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
    // Sums this pass made of invariants only (still in the loop until LICM),
    // by the index of that loop, plus one.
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
            // `(var + inv) << c` -> `(var << c) + (inv << c)` inside a loop
            // when `var + inv` has one use: LICM hoists `inv << c` (and any
            // outer invariant base addition), while CSE shares `var << c`.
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
                    // `c` must be there where `p` is: a value defined before
                    // the loop is; a constant of the loop is copied there; a
                    // sum made above must come before `p` in its block.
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
                        // On x86-64, `(x + y) + imm32` already lowers to a single
                        // `lea imm32(%x, %y)`, so hoisting `x + imm32` upward saves
                        // no instruction while extending its live range across the
                        // loop body (and risking backedge interference when loads
                        // using `x` fold past `at`). On any target, never hoist
                        // `x + c` across a remaining direct use of `x`.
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

fn trees(f: &mut Function, x86_64: bool) -> bool {
    // Three leaves take two nodes of one operation in one block.
    let mut any = false;
    'scan: for &b in &f.layout {
        let mut seen = [false; 8];
        for &i in f.block_insts(b) {
            if x86_64 && lea_sum(f, i).is_some() {
                any = true;
                break 'scan;
            }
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
            trees |= x86_64 && lea_sum(f, i).is_some();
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
        // Track which carried parameters each value in this block transitively
        // depends on, so we only force a carried parameter `p` to be added last
        // when no other leaf in the same tree is already computed from `p`.
        // When another leaf depends on `p` (e.g. `state += final_round(state)`),
        // that leaf arrives strictly after `p`, so `p` must be added before it.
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
                if x86_64
                    && let Some((n, [x, y])) = lea_sum(f, i)
                    && home[n.index()] == tag
                    && depth[x.index()] > depth[y.index()]
                {
                    *f.inst_mut(n) = InstData::Binary { op: BinaryOp::Iadd, args: [y, x] };
                    changed = true;
                }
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
            // A sum carried around a loop (`s' = s + ...`, `s` the parameter
            // `s'` goes back to) is there at the start of the block but only
            // after the previous trip's root: added last, the trips wait for
            // one addition each. Left alone when it already is.
            // The leaf it arrives through is the parameter itself, or the
            // one leaf computed from it in the trip (`m' = min(min(a, m + 1), b)`:
            // `m + 1` joins last).
            let back = carried.iter().enumerate().filter(|(_, c)| c.0 == root).find_map(|(ci, &(_, p))| {
                if leaves.iter().any(|l| l.1 == p) {
                    if leaves.iter().filter(|l| l.1 == p).count() != 1 {
                        return None;
                    }
                    // If another leaf in this tree already depends on `p`, that leaf
                    // arrives strictly after `p`: do not force `p` last.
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
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    fn opt(src: &str) -> (Module, Module, bool) {
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let mut changed = false;
        for k in 0..m.bodies.len() {
            let Some(mut f) = m.bodies[k].take() else { continue };
            changed |= run(&mut f, &PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None });
            m.bodies[k] = Some(f);
        }
        verify_module(&m).unwrap();
        (orig, m, changed)
    }

    fn same(orig: &Module, m: &Module, name: &str, args: &[u64]) {
        let id = orig.decls.func_by_name(name).unwrap();
        let vals: Vec<Val> = args.iter().map(|&a| Val::u64(a)).collect();
        let before = run_outcome(orig, id, &vals, 10_000);
        assert!(before.result.is_ok(), "{before:?}");
        check_refines(&before, &run_outcome(m, id, &vals, 10_000)).unwrap_or_else(|e| panic!("{name}{args:?}: {e}\n{m}"));
    }

    /// The operations of `name`'s only block, in order, as `result = op a, b`.
    fn body(m: &Module, name: &str) -> String {
        let text = m.to_string();
        let at = text.find(&format!("func @{name}(")).unwrap();
        let end = text[at..].find("\n}").unwrap();
        text[at..at + end].to_string()
    }

    const ROUND: &str = r#"
func @round(i64, i64, i64, i64) -> i64 export {
block0(e: i64, a: i64, f: i64, w: i64):
  five = iconst.i64 5
  r = rotl a, five
  t0 = iadd e, r
  t1 = iadd t0, f
  t2 = iadd t1, w
  r2 = rotl t2, five
  u0 = iadd a, r2
  u1 = iadd u0, f
  u2 = iadd u1, w
  return u2
}
"#;

    /// The step of MD5: the sum of the logic, the word and the constant is
    /// one `lea`, with the logic (which arrives last) as the index.
    #[test]
    fn the_operand_that_arrives_last_is_the_index_of_a_lea() {
        for ty in ["i32", "i64"] {
            for (swapped, first) in [(false, false), (true, false), (false, true)] {
                let sum = if swapped { "w, l2" } else { "l2, w" };
                let with_k = if first { "k, t0" } else { "t0, k" };
                let src = format!(
                    r#"
func @step({ty}, {ty}, {ty}, {ty}, {ty}) -> {ty} export {{
block0(a: {ty}, b: {ty}, c: {ty}, d: {ty}, w: {ty}):
  l0 = bxor c, d
  l1 = band l0, b
  l2 = bxor l1, d
  t0 = iadd {sum}
  k = iconst.{ty} 1163531501
  t1 = iadd {with_k}
  t2 = iadd a, t1
  seven = iconst.{ty} 7
  r = rotl t2, seven
  n = iadd r, b
  return n
}}
"#
                );
                for x86_64 in [true, false] {
                    let orig = parse_module(&src).unwrap();
                    let mut m = orig.clone();
                    m.decls.x86_64 = x86_64;
                    let mut f = m.bodies[0].take().unwrap();
                    run(&mut f, &PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None });
                    let index = f.layout_insts().find_map(|(_, i)| lea_sum(&f, i)).map(|(_, args)| f.value_inst(args[1]).is_some());
                    m.bodies[0] = Some(f);
                    verify_module(&m).unwrap();
                    if ty == "i32" {
                        assert_eq!(index, Some(x86_64 || swapped), "x86_64 {x86_64}\n{m}");
                    } else {
                        assert!(body(&m, "step").contains("iadd") && index.is_none(), "{m}");
                    }
                    let id = orig.decls.func_by_name("step").unwrap();
                    let vals: Vec<Val> = [3u128, 0x8000_0001, 77, 0xffff_fffe, 12345].iter().map(|&v| Val::new(if ty == "i32" { Type::I32 } else { Type::I64 }, v)).collect();
                    check_refines(&run_outcome(&orig, id, &vals, 1000), &run_outcome(&m, id, &vals, 1000)).unwrap();
                    if ty == "i64" {
                        assert_eq!(m.to_string(), orig.to_string());
                    }
                }
            }
        }
    }

    #[test]
    fn the_operand_that_arrives_last_is_added_last() {
        let (orig, m, changed) = opt(ROUND);
        assert!(changed);
        let f = m.body(m.decls.func_by_name("round").unwrap()).unwrap();
        let b = f.entry_block().unwrap();
        // Each sum ends with the addition of its rotation.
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
        assert_eq!(f.block_insts(b).len(), orig.body(orig.decls.func_by_name("round").unwrap()).unwrap().block_insts(b).len(), "as many instructions:\n{m}");
        for args in [[1, 2, 3, 4], [u64::MAX, 1 << 63, 0x1234_5678_9abc_def0, 7], [0, 0, 0, 0]] {
            same(&orig, &m, "round", &args);
        }
    }

    #[test]
    fn a_sum_carried_around_a_loop_is_added_last() {
        // `s` comes back as `t2`: in source order it waits for three
        // additions a trip (and depth alone would put it first, as the value
        // there earliest); added last, for one. `u` already is.
        let src = r#"
func @carry(i64, i64) -> i64 export {
block0(n: i64, x: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero, zero, zero)
block1(i: i64, s: i64, u: i64):
  a = imul i, x
  b = bxor i, x
  t0 = iadd s, a
  t1 = iadd t0, b
  t2 = iadd t1, i
  p = iadd a, b
  q = iadd i, x
  r = iadd p, q
  v = iadd u, r
  next = iadd i, one
  more = icmp ne next, n
  brif more, block1(next, t2, v), block2(t2, v)
block2(rs: i64, ru: i64):
  out = bxor rs, ru
  return out
}
"#;
        let (orig, m, changed) = opt(src);
        assert!(changed);
        let f = m.body(m.decls.func_by_name("carry").unwrap()).unwrap();
        let h = f.layout[1];
        let back = f.inst(f.terminator(h).unwrap());
        let InstData::Brif { then_dest, .. } = *back else { panic!("{m}") };
        let args = f.list(then_dest.args).to_vec();
        for (k, kept) in [(1, false), (2, true)] {
            let param = f.block_params(h)[k];
            let Some(InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) = f.value_inst_data(args[k]) else { panic!("{m}") };
            assert!(*x == param || *y == param, "param {k} added last:\n{m}");
            if kept {
                let ov = orig.body(orig.decls.func_by_name("carry").unwrap()).unwrap();
                assert_eq!(f.block_insts(h).len(), ov.block_insts(ov.layout[1]).len(), "{m}");
            }
        }
        for args in [[1, 5], [3, 7], [17, u64::MAX], [9, 0x1234_5678_9abc_def0]] {
            same(&orig, &m, "carry", &args);
        }
    }

    #[test]
    fn chains_that_cannot_be_shorter_keep_their_shape() {
        // Operands that arrive together; an address with its index and
        // offset; two operands only.
        let src = r#"
func @flat(i64, i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, c: i64, d: i64):
  t0 = iadd a, b
  t1 = iadd t0, c
  t2 = iadd t1, d
  return t2
}
func @addr(i64, i64) -> i64 export {
block0(p: i64, i: i64):
  three = iconst.i64 3
  s = ishl i, three
  a = iadd p, s
  k = iconst.i64 16
  q = iadd a, k
  v = load.i64 q
  return v
}
func @pair(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  m = imul a, b
  t = iadd m, a
  return t
}
"#;
        let (orig, m, changed) = opt(src);
        assert!(!changed, "{m}");
        assert_eq!(orig.to_string(), m.to_string());
    }

    #[test]
    fn a_node_with_another_use_is_a_leaf() {
        // `t0` is returned through `s` too: it stays, and the tree above it
        // has two leaves.
        let src = r#"
func @shared(i64, i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, c: i64, p: i64):
  m = imul a, b
  n = imul m, b
  t0 = iadd n, a
  t1 = iadd t0, c
  store t0, p
  return t1
}
"#;
        let (orig, m, changed) = opt(src);
        assert!(!changed, "{m}");
        assert_eq!(orig.to_string(), m.to_string());
    }

    #[test]
    fn every_chain_operation_and_width_computes_the_same_value() {
        for op in ["iadd", "band", "bor", "bxor"] {
            for ty in ["i8", "i16", "i32", "i64"] {
                let src = format!(
                    r#"
func @f(i64, i64, i64, i64) -> i64 export {{
block0(a0: i64, b0: i64, c0: i64, d0: i64):
  a = trunc.{ty} a0
  b = trunc.{ty} b0
  c = trunc.{ty} c0
  d = trunc.{ty} d0
  m = imul a, b
  n = imul m, c
  t0 = {op} n, a
  t1 = {op} t0, b
  t2 = {op} d, t1
  t3 = {op} t2, c
  x = isub t3, m
  u0 = {op} x, a
  u1 = {op} u0, t3
  u2 = {op} u1, d
  r = uext.i64 u2
  return r
}}
"#
                );
                let src = if ty == "i64" { src.replace("trunc.i64 ", "iadd zero, ").replace("  a = ", "  zero = iconst.i64 0\n  a = ").replace("  r = uext.i64 u2\n  return r", "  return u2") } else { src };
                let (orig, m, changed) = opt(&src);
                assert!(changed, "{op} {ty}:\n{m}");
                let text = body(&m, "f");
                assert_eq!(text.matches(&format!(" = {op} ")).count(), body(&orig, "f").matches(&format!(" = {op} ")).count(), "{text}");
                let mut x = 0x9E37_79B9_7F4A_7C15u64;
                for _ in 0..64 {
                    let mut next = || {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        x
                    };
                    let args = [next(), next(), next(), next()];
                    same(&orig, &m, "f", &args);
                }
            }
        }
    }

    #[test]
    fn a_tree_is_not_taken_across_blocks() {
        // `t0` is computed before the loop: adding it there once is not the
        // same work as adding it in every iteration.
        let src = r#"
func @loop(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, n: i64):
  t0 = iadd a, b
  zero = iconst.i64 0
  jump block1(zero, zero)
block1(i: i64, s: i64):
  m = imul s, a
  k = imul m, b
  t1 = iadd k, t0
  t2 = iadd t1, i
  one = iconst.i64 1
  j = iadd i, one
  more = icmp ult j, n
  brif more, block1(j, t2), block2
block2:
  return t2
}
"#;
        let (orig, m, _) = opt(src);
        let f = m.body(m.decls.func_by_name("loop").unwrap()).unwrap();
        let entry = f.entry_block().unwrap();
        assert!(f.block_insts(entry).iter().any(|&i| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Iadd, .. })), "{m}");
        for args in [[1, 2, 5], [7, 9, 0], [u64::MAX, 3, 4]] {
            same(&orig, &m, "loop", &args);
        }
    }

    /// `src` after [`loop_operands`] and LICM: the additions in the block of
    /// the first `bxor`, before and after, checked against the original on
    /// every triple of `args`.
    fn regrouped(src: &str, name: &str, args: &[u64]) -> (usize, usize) {
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name(name).unwrap();
        let mut f = m.bodies[id.index()].take().unwrap();
        let (block, _) = f.layout_insts().find(|&(_, i)| matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Bxor, .. })).unwrap();
        let adds = |f: &Function| f.block_insts(block).iter().filter(|&&i| matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Iadd, .. })).count();
        let before = adds(&f);
        crate::licm::run(&mut f, &PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None });
        let after = adds(&f);
        m.bodies[id.index()] = Some(f);
        verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
        for &a in args {
            for &b in args {
                for n in [0, 1, 2, 5] {
                    same(&orig, &m, name, &[a, b, n]);
                }
            }
        }
        (before, after)
    }

    const WRAPPING: [u64; 5] = [0, 1, 3, 1 << 63, u64::MAX];

    #[test]
    fn additions_of_an_inner_loop_regroup_around_its_invariants() {
        // `((j + i) + a) + 1` in the inner loop: `j + ((i + a) + 1)`, the
        // sum in parentheses computed once per outer trip; in the outer loop
        // `i` changes, so nothing of it moves out of both.
        let src = r#"
func @nest(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, n: i64):
  zero = iconst.i64 0
  jump block1(zero, b)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2(zero, acc), block5
block2(j: i64, s: i64):
  inner = icmp ult j, n
  brif inner, block3, block4
block3:
  t = iadd j, i
  ta = iadd t, a
  one = iconst.i64 1
  u = iadd ta, one
  s2 = bxor s, u
  j2 = iadd j, one
  jump block2(j2, s2)
block4:
  o = iconst.i64 1
  i2 = iadd i, o
  jump block1(i2, s)
block5:
  return acc
}
"#;
        assert_eq!(regrouped(src, "nest", &WRAPPING), (4, 2));
        // An inner sum the loop uses elsewhere stays.
        let shared = src.replace("s2 = bxor s, u", "s1 = bxor s, u\n  s2 = bxor s1, t");
        assert_eq!(regrouped(&shared, "nest", &WRAPPING), (4, 3));
    }

    #[test]
    fn a_sum_with_a_counter_takes_the_counters_next_value() {
        // `(x + y) + 3` beside `x + 3`, the next `x`: `y + (x + 3)`, one
        // addition a trip less.
        let src = r#"
func @pair(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, n: i64):
  zero = iconst.i64 0
  jump block1(zero, b, zero)
block1(x: i64, y: i64, acc: i64):
  go = icmp ult x, n
  brif go, block2, block3
block2:
  t = iadd x, y
  c = iconst.i64 3
  u = iadd t, c
  acc2 = bxor acc, u
  d = iconst.i64 3
  x3 = iadd x, d
  y2 = iadd y, a
  jump block1(x3, y2, acc2)
block3:
  return acc
}
"#;
        assert_eq!(regrouped(src, "pair", &WRAPPING), (4, 3));
        // Another constant: no `x + c` to share.
        let other = src.replace("d = iconst.i64 3", "d = iconst.i64 4");
        assert_eq!(regrouped(&other, "pair", &WRAPPING), (4, 4));
    }

    #[test]
    fn loop_invariant_add_distributes_across_shift_left() {
        use forge_interp::{Val, check_refines, run_outcome};

        let src = r#"
func @dist(i64, i64, i64) -> i64 export {
block0(base: i64, inv: i64, n: i64):
  zero = iconst.i64 0
  jump block1(zero, zero)
block1(j: i64, acc: i64):
  go = icmp ult j, n
  brif go, block2, block3
block2:
  sum = iadd j, inv
  c4 = iconst.i64 4
  off = ishl sum, c4
  p = iadd base, off
  acc2 = bxor acc, p
  one = iconst.i64 1
  j2 = iadd j, one
  jump block1(j2, acc2)
block3:
  return acc
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("dist").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_passes(&["reassoc", "licm", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        let b2 = f.layout[2];
        // `inv << 4` is hoisted out of the loop body (`block2`), leaving only `j << 4` inside.
        let shifts_in_loop = f.block_insts(b2).iter().filter(|&&i| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Ishl, .. })).count();
        assert_eq!(shifts_in_loop, 1, "{f}");
        let total_shifts = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Ishl, .. })).count();
        assert_eq!(total_shifts, 2, "expected hoisted inv<<4 and in-loop j<<4:\n{f}");
        for &a in &WRAPPING {
            for &b in &[0u64, 1, 7, u64::MAX - 3] {
                for n in [0u64, 1, 5] {
                    let args = [Val::u64(a), Val::u64(b), Val::u64(n)];
                    check_refines(&run_outcome(&orig, id, &args, 5000), &run_outcome(&m, id, &args, 5000)).unwrap();
                }
            }
        }
        // Multi-use `sum = j + inv` must not distribute.
        let shared_src = src.replace("acc2 = bxor acc, p", "t1 = bxor acc, p\n  acc2 = bxor t1, sum");
        let mut m2 = forge_ir::parse::parse_module(&shared_src).unwrap();
        let id2 = m2.decls.func_by_name("dist").unwrap();
        let cx2 = PassCtx { decls: &m2.decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_passes(&["reassoc"], m2.bodies[id2.index()].as_mut().unwrap(), &cx2);
        let f2 = m2.body(id2).unwrap();
        let total2 = f2.layout_insts().filter(|&(_, i)| matches!(f2.inst(i), InstData::Binary { op: BinaryOp::Ishl, .. })).count();
        assert_eq!(total2, 1, "multi-use sum must not distribute:\n{f2}");
    }

    #[test]
    fn reassociates_inner_subtree_when_carried_param_is_outermost() {
        use forge_interp::{Val, check_refines, run_outcome};

        // `s` is already the outermost operand of `s2 = iadd s, inner`, where
        // `inner = (((late + e1) + e2) + e3)` has depth 6 instead of 4.
        // Reassociating `inner` cuts the inner critical path while keeping `s` last.
        let src = r#"
func @f(i32, i32, i32, i32) -> i32 export {
block0(x: i32, y: i32, z: i32, n: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, s: i32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  t1 = imul x, y
  t2 = imul t1, z
  a1 = iadd t2, x
  a2 = iadd a1, y
  a3 = iadd a2, z
  s2 = iadd s, a3
  one = iconst.i32 1
  i2 = iadd i, one
  jump block1(i2, s2)
block3:
  return s
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let changed = run(m.bodies[id.index()].as_mut().unwrap(), &cx);
        assert!(changed, "expected inner tree reassociation:\n{}", m.body(id).unwrap());
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        // `s` must still be an operand of `s2` (the outermost add passed back to block1).
        let b2 = f.layout[2];
        let term = f.terminator(b2).unwrap();
        let s2 = f.list(crate::util::edge(f, term, 0).args)[1];
        let s_param = f.block_params(f.layout[1])[1];
        let InstData::Binary { op: BinaryOp::Iadd, args } = *f.inst(f.value_inst(s2).unwrap()) else {
            panic!("expected iadd root:\n{f}");
        };
        assert!(args.contains(&s_param), "carried param must remain outermost:\n{f}");
        // The other operand of `s2` must add `t2` (the deep multiply) last, not first.
        let other = if args[0] == s_param { args[1] } else { args[0] };
        let InstData::Binary { op: BinaryOp::Iadd, args: oargs } = *f.inst(f.value_inst(other).unwrap()) else {
            panic!("expected iadd inner root:\n{f}");
        };
        let has_mul = |v: Value| f.value_inst_data(v).is_some_and(|d| matches!(d, InstData::Binary { op: BinaryOp::Imul, .. }));
        assert!(has_mul(oargs[0]) || has_mul(oargs[1]), "expected late multiply at inner root:\n{f}");
        for n in [0u32, 1, 5] {
            let args = [
                Val::new(Type::I32, 7),
                Val::new(Type::I32, 13),
                Val::new(Type::I32, 29),
                Val::new(Type::I32, n as u128),
            ];
            check_refines(&run_outcome(&orig, id, &args, 10_000), &run_outcome(&m, id, &args, 10_000)).unwrap();
        }
    }

    #[test]
    fn does_not_force_carried_param_last_when_another_leaf_depends_on_it() {
        use forge_interp::{Val, check_refines, run_outcome};

        // `s2 = (((s + k) + e) + late)` where `late` transitively depends on `s`
        // (via `m1 = imul s, x; late = imul m1, y`). `late` arrives strictly after `s`,
        // so `reassoc` must NOT pull `s` after `late`.
        let src = r#"
func @f(i32, i32, i32) -> i32 export {
block0(x: i32, y: i32, n: i32):
  zero = iconst.i32 0
  jump block1(zero, x)
block1(i: i32, s: i32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  k = iconst.i32 7
  m1 = imul s, x
  late = imul m1, y
  t1 = iadd s, k
  t2 = iadd t1, y
  s2 = iadd t2, late
  one = iconst.i32 1
  i2 = iadd i, one
  jump block1(i2, s2)
block3:
  return s
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let _ = run(m.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        let b2 = f.layout[2];
        let term = f.terminator(b2).unwrap();
        let s2 = f.list(crate::util::edge(f, term, 0).args)[1];
        let InstData::Binary { op: BinaryOp::Iadd, args } = *f.inst(f.value_inst(s2).unwrap()) else {
            panic!("expected iadd root:\n{f}");
        };
        let is_mul = |v: Value| f.value_inst_data(v).is_some_and(|d| matches!(d, InstData::Binary { op: BinaryOp::Imul, .. }));
        assert!(is_mul(args[0]) || is_mul(args[1]), "dependent late leaf must stay last, not carried param:\n{f}");
        for n in [0u32, 1, 5] {
            let args = [
                Val::new(Type::I32, 11),
                Val::new(Type::I32, 19),
                Val::new(Type::I32, n as u128),
            ];
            check_refines(&run_outcome(&orig, id, &args, 10_000), &run_outcome(&m, id, &args, 10_000)).unwrap();
        }
    }

    #[test]
    fn four_way_reduction_builds_balanced_pairs_placed_early() {
        let src = r#"
func @f(i64, i64) -> i64 local {
block0(p: i64, n: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  a0 = load.i64 notrap p
  a1 = load.i64 notrap p+8
  a2 = load.i64 notrap p+16
  a3 = load.i64 notrap p+24
  s0 = iadd acc, a0
  s1 = iadd s0, a1
  s2 = iadd s1, a2
  s3 = iadd s2, a3
  k1 = iconst.i64 1
  i2 = iadd i, k1
  jump block1(i2, s3)
block3:
  return acc
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        let b2 = f.layout[2];
        let insts = f.block_insts(b2);
        // The first pair `a0 + a1` should appear immediately after `a1`, before `a2`/`a3`.
        let load_positions: Vec<usize> = insts
            .iter()
            .enumerate()
            .filter_map(|(pos, &i)| matches!(f.inst(i), InstData::Load { .. }).then_some(pos))
            .collect();
        let first_add = insts
            .iter()
            .position(|&i| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Iadd, .. }))
            .unwrap();
        assert!(first_add > load_positions[1] && first_add < load_positions[2], "pair add should be placed right after a1, before a2:
{f}");
    }

    #[test]
    fn loop_operands_does_not_hoist_imm32_step_on_x86_64_or_across_use() {
        let src = r#"
func @pair(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, n: i64):
  zero = iconst.i64 0
  jump block1(zero, b, zero)
block1(x: i64, y: i64, acc: i64):
  go = icmp ult x, n
  brif go, block2, block3
block2:
  t = iadd x, y
  c = iconst.i64 1
  u = iadd t, c
  acc2 = bxor acc, u
  d = iconst.i64 1
  x3 = iadd x, d
  y2 = iadd y, a
  jump block1(x3, y2, acc2)
block3:
  return acc
}
"#;
        // On x86-64, `(x + y) + 1` lowers to a single `lea`, so `x + 1` must
        // not be hoisted above `acc2`.
        let mut m = parse_module(src).unwrap();
        m.decls.x86_64 = true;
        let id = m.decls.func_by_name("pair").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(!loop_operands(f, true), "unexpected x86-64 hoist:\n{f}");

        // On any target, never hoist `x + c` across a remaining direct use of `x`.
        let with_use = src.replace("acc2 = bxor acc, u", "acc1 = bxor acc, u\n  acc2 = bxor acc1, x");
        let mut m2 = parse_module(&with_use).unwrap();
        let id2 = m2.decls.func_by_name("pair").unwrap();
        let f2 = m2.bodies[id2.index()].as_mut().unwrap();
        assert!(!loop_operands(f2, false), "hoisted across direct use of x:\n{f2}");
    }
}
