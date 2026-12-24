//! Unrolling of loops with a runtime trip count.
//!
//! ```text
//!                                    D(p, s): r = end - p
//!                                             brif r uge 4*k, U, H(p, s)
//! H(p, s): brif p != end, B, E   =>   U:      (H + B) x 4, chained, no tests
//! B:       ...; jump H(p + k, s')             jump D(p + 4k, s'''')
//!                                    H(p, s): brif p != end, B, E   (rest)
//!                                    B:       ...; jump H(p + k, s')
//! ```
//! Handles 1- or 2-block loops exiting on `p != end` / `p == end` with a
//! constant step `k` (countdown when signed-negative) whose `4 * |k|` fits the
//! type. When unsigned `end - p >= 4k`, none of the next four iterations can
//! exit, so the unrolled copies skip 3 of 4 tests and fold pointer increments
//! into load/store offsets while the original loop runs the tail.
//!
//! On x86-64, positive unsigned range loops (`p < end`) with a pure x86-64
//! backend intrinsic are also unrolled; their guard checks `p < end` alongside
//! the distance/limit so `start >= end` and wrapped ranges fall through to the
//! original loop. Vector tails ([`crate::vectorize::is_vector_tail`]) are skipped.
//!
//! Carried integer add reductions (`s' = s + x`) split into `FACTOR` partial
//! sums when registers fit ([`partials_fit`]); otherwise each trip sums its
//! four addends pairwise and adds that total once to the single accumulator.

use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::unroll::remap_inst;
use crate::util::*;

const FACTOR: usize = 4;
const MAX_BODY: usize = 24;

/// Allocatable GPRs: x86-64 = 13 (excl. rsp/rbp/r11), AArch64 = 26, Wasm = unbounded.
fn int_regs(cx: &PassCtx) -> usize {
    if cx.decls.x86_64 {
        13
    } else if cx.decls.ptr_32 {
        usize::MAX
    } else {
        26
    }
}

/// Whether `FACTOR` partial sums per reduction fit the GPR budget alongside
/// loop-carried integers, live-in non-constants, and one in-flight value per copy.
fn partials_fit(f: &Function, p: &Plan, body: &[Inst], nred: usize, regs: usize) -> bool {
    let in_loop = |v: Value| match f.value_def(f.resolve(v)) {
        ValueDef::Param(blk, _) => blk == p.h || blk == p.b,
        ValueDef::Result(i, _) => body.contains(&i),
        ValueDef::Alias(_) => unreachable!(),
    };
    let carried = f.block_params(p.h).iter().filter(|&&v| f.value_type(v).is_int()).count() - nred;
    let mut outside: SmallVec<[Value; 8]> = SmallVec::new();
    for &i in body {
        f.for_each_arg(i, |a| {
            let a = f.resolve(a);
            if f.value_type(a).is_int() && !in_loop(a) && f.iconst_value(a).is_none() && !outside.contains(&a) {
                outside.push(a);
            }
        });
    }
    carried + outside.len() + FACTOR * (nred + 1) <= regs
}

/// Direction and guard distance of a step: (counts down, `FACTOR * |step|`),
/// or `None` if that distance does not fit `ty` or its IR immediate.
fn guard_distance(ty: Type, step: u128) -> Option<(bool, u128)> {
    let step = mask(ty, step);
    let down = sext(ty, step) < 0;
    let mag = if down { mask(ty, step.wrapping_neg()) } else { step };
    let dist = mag.checked_mul(FACTOR as u128)?;
    (mag != 0 && mask(ty, dist) == dist && const_data(ty, dist).is_some()).then_some((down, dist))
}

/// True if `f` has a small 1- or 2-block candidate loop containing a `select`.
fn has_small_loop_with_select(f: &Function) -> bool {
    if !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Select { .. })) {
        return false;
    }
    let ana = crate::util::analyses_loops(f);
    ana.li().loops.iter().any(|l| {
        (l.blocks.len() == 1 || l.blocks.len() == 2)
            && l.blocks.iter().map(|&b| f.block_insts(b).len()).sum::<usize>() <= MAX_BODY + 8
            && l.blocks.iter().any(|&b| {
                f.block_insts(b).iter().any(|&i| matches!(f.inst(i), InstData::Select { .. }))
            })
    })
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    if cx.decls.func_by_name(&f.name).is_some_and(|id| {
        let d = cx.decls.func(id);
        d.cold || d.drop_glue
    }) {
        return false;
    }
    let mut changed = false;
    let mut done: Vec<Block> = Vec::new();
    let mut ran_canon = false;
    for _ in 0..8 {
        let Some(plan) = find(f, &done, cx.decls) else {
            // Canonical reductions (`c ? a + x : a` -> `a + (c ? x : 0)`) only
            // matter when a small candidate loop actually has a `select`.
            if !ran_canon && has_small_loop_with_select(f) {
                ran_canon = true;
                let c = crate::run_pass("instcombine", f, cx);
                let d = crate::run_pass("dce", f, cx);
                if c || d {
                    continue;
                }
            }
            break;
        };
        if !ran_canon && has_small_loop_with_select(f) {
            ran_canon = true;
            crate::run_pass("instcombine", f, cx);
            crate::run_pass("dce", f, cx);
            let Some(plan) = find(f, &done, cx.decls) else { break };
            done.push(plan.h);
            apply(f, &plan, int_regs(cx));
            changed = true;
            continue;
        }
        done.push(plan.h);
        apply(f, &plan, int_regs(cx));
        changed = true;
    }
    if changed {
        crate::run_pass("instcombine", f, cx);
        crate::run_pass("dce", f, cx);
    }
    changed
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Exit {
    /// Stay while `iv != end`.
    NotEqual,
    /// Stay while `iv < end` (unsigned, positive step only).
    Less,
}

struct Plan {
    h: Block,
    /// The body block, or `h` itself for a bottom-tested single-block loop
    /// (`H: ...; brif p' != end, H(..), E`).
    b: Block,
    /// Index of the induction param in H.
    iv: usize,
    step: u128,
    end: Value,
    exit: Exit,
}

fn is_pure_x86_intrinsic_call(decls: &ModuleDecls, d: &InstData) -> bool {
    matches!(*d, InstData::Call { callee, .. }
        if decls
            .funcs
            .get(callee.index())
            .is_some_and(|decl| decl.linkage == Linkage::Import && forge_ir::x86_intrinsic::is_pure_x86_intrinsic(&decl.name)))
}

/// Skip AArch64 vector loops with multiple constant-step pointer IVs
/// (left to the vectorizer's unroll factor and emitter writeback fusion).
fn multi_pointer_vector_loop(f: &Function, decls: &ModuleDecls, h: Block, b: Block, back: &[Value]) -> bool {
    if !decls.aarch64 {
        return false;
    }
    let has_vector = [h, b].iter().any(|&blk| {
        f.block_insts(blk).iter().any(|&i| {
            f.inst_args(i).iter().any(|&v| f.value_type(v).is_vector())
                || f.inst_results(i).any(|v| f.value_type(v).is_vector())
        })
    });
    if !has_vector {
        return false;
    }
    let mut pointers = 0usize;
    for (k, &p) in f.block_params(h).iter().enumerate() {
        if !f.value_type(p).is_int() {
            continue;
        }
        let Some(&next) = back.get(k) else { continue };
        let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) = f.value_inst_data(next) else { continue };
        let (x, y) = (f.resolve(x), f.resolve(y));
        if (x == p && iconst_of(f, y).is_some()) || (y == p && iconst_of(f, x).is_some()) {
            pointers += 1;
        }
    }
    pointers > 1
}

fn find(f: &Function, done: &[Block], decls: &ModuleDecls) -> Option<Plan> {
    let ana = crate::util::analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    'l: for l in li.loops.iter().rev() {
        if !(l.blocks.len() == 2 || l.blocks.len() == 1) || done.contains(&l.header) {
            continue;
        }
        let h = l.header;
        if l.blocks.len() == 1 {
            if let Some(p) = find_self_loop(f, cfg, decls, h) {
                return Some(p);
            }
            continue;
        }
        let b = *l.blocks.iter().find(|&&x| x != h)?;
        if f.blocks[h.index()].cold || f.blocks[b.index()].cold {
            continue;
        }
        // H: ...; brif c, B, E (either order). B: ...; jump H(args).
        let ht = f.terminator(h)?;
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { continue };
        let stay_then = then_dest.block == b;
        if !(stay_then ^ (else_dest.block == b)) || !(if stay_then { else_dest.block != h } else { then_dest.block != h }) {
            continue;
        }
        if !(if stay_then { then_dest.args.is_empty() } else { else_dest.args.is_empty() }) {
            continue;
        }
        let bt = f.terminator(b)?;
        let InstData::Jump { dest } = *f.inst(bt) else { continue };
        if dest.block != h || cfg.preds(b).len() != 1 {
            continue;
        }
        let size = f.block_insts(h).len() + f.block_insts(b).len();
        if size > MAX_BODY {
            continue;
        }
        // Reject volatile ops, fdiv/sqrt, and calls other than pure x86-64 intrinsics
        // (which lower in place without side effects or call-clobber overhead).
        let mut has_intrinsic = false;
        for &x in [h, b].iter() {
            for &i in f.block_insts(x) {
                let d = f.inst(i);
                if decls.x86_64 && is_pure_x86_intrinsic_call(decls, d) {
                    has_intrinsic = true;
                } else if d.is_call()
                    || matches!(d, InstData::Load { flags, .. } | InstData::Store { flags, .. } if flags.contains(MemFlags::VOLATILE))
                    || matches!(d, InstData::Binary { op: BinaryOp::Fdiv, .. } | InstData::Unary { op: UnaryOp::Sqrt, .. })
                {
                    continue 'l;
                }
            }
        }
        // Exit test: normalize to a stay condition on the IV.
        let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(cond) else { continue };
        let stay_cc = if stay_then { cc } else { cc.inverse() };
        let params = f.block_params(h);
        let (xs, ys) = (strip_nonnull(f, x), strip_nonnull(f, y));
        let (iv, end, cc) = if let Some(k) = params.iter().position(|&p| p == xs) {
            (k, f.resolve(y), stay_cc)
        } else if let Some(k) = params.iter().position(|&p| p == ys) {
            (k, f.resolve(x), stay_cc.swap())
        } else {
            continue;
        };
        // `end` from outside the loop.
        if let Some(ei) = f.value_inst(end)
            && [h, b].iter().any(|&blk| f.block_insts(blk).contains(&ei))
        {
            continue;
        }
        if [h, b].iter().any(|&blk| f.block_params(blk).contains(&end)) {
            continue;
        }
        // Back edge: iv + step.
        let a = strip_nonnull(f, f.list(dest.args)[iv]);
        let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [p, q] }) = f.value_inst_data(a) else { continue };
        let pv = params[iv];
        let step = if strip_nonnull(f, p) == pv {
            iconst_of(f, q)
        } else if strip_nonnull(f, q) == pv {
            iconst_of(f, p)
        } else {
            None
        };
        let Some((ty, step)) = step else { continue };
        if step == 0 || ty != f.value_type(pv) || !f.value_type(pv).is_int() {
            continue;
        }
        let Some((down, _)) = guard_distance(ty, step) else { continue };
        let exit = match cc {
            IntCC::Ne => Exit::NotEqual,
            IntCC::Ult if !down => {
                // Range loops: keep to x86-64 loops with a pure intrinsic body,
                // so scalar range loops do not grow broadly.
                if !decls.x86_64 || !has_intrinsic {
                    continue;
                }
                Exit::Less
            }
            _ => continue,
        };
        let _ = &dt;
        if crate::vectorize::is_vector_tail(f, cfg, h, iv) {
            continue;
        }
        if multi_pointer_vector_loop(f, decls, h, b, f.list(dest.args)) {
            continue;
        }
        return Some(Plan { h, b, iv, step, end, exit });
    }
    None
}

/// `H(..): ...; brif c, H(back..), E(..)` with `c` = `p' != end` (or the
/// `==` form exiting), `p'` = `p + k` the back-edge value of param `p`.
fn find_self_loop(f: &Function, cfg: &forge_ir::analysis::Cfg, decls: &ModuleDecls, h: Block) -> Option<Plan> {
    if f.blocks[h.index()].cold || f.block_insts(h).len() > MAX_BODY {
        return None;
    }
    for &i in f.block_insts(h) {
        let d = f.inst(i);
        if decls.x86_64 && is_pure_x86_intrinsic_call(decls, d) {
            continue;
        }
        if d.is_call() || matches!(d, InstData::Load { flags, .. } | InstData::Store { flags, .. } if flags.contains(MemFlags::VOLATILE)) || matches!(d, InstData::Binary { op: BinaryOp::Fdiv, .. } | InstData::Unary { op: UnaryOp::Sqrt, .. }) {
            return None;
        }
    }
    let ht = f.terminator(h)?;
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { return None };
    let (back, stay_then) = if then_dest.block == h && else_dest.block != h {
        (then_dest, true)
    } else if else_dest.block == h && then_dest.block != h {
        (else_dest, false)
    } else {
        return None;
    };
    let &InstData::Icmp { cc, args: [x, y] } = f.value_inst_data(cond)? else { return None };
    let stay_cc = if stay_then { cc } else { cc.inverse() };
    if stay_cc != IntCC::Ne {
        return None;
    }
    let params = f.block_params(h);
    let args: SmallVec<[Value; 8]> = f.list(back.args).iter().map(|&v| strip_nonnull(f, v)).collect();
    // The tested value is the back-edge value of some param: p' = p + k.
    let (xs, ys) = (strip_nonnull(f, x), strip_nonnull(f, y));
    let (iv, end) = if let Some(k) = args.iter().position(|&a| a == xs) {
        (k, f.resolve(y))
    } else {
        let k = args.iter().position(|&a| a == ys)?;
        (k, f.resolve(x))
    };
    if f.value_inst(end).is_some_and(|ei| f.block_insts(h).contains(&ei)) || params.contains(&end) {
        return None;
    }
    let pv = params[iv];
    let &InstData::Binary { op: BinaryOp::Iadd, args: [a, c] } = f.value_inst_data(args[iv])? else { return None };
    let step = if strip_nonnull(f, a) == pv { iconst_of(f, c) } else if strip_nonnull(f, c) == pv { iconst_of(f, a) } else { None };
    let (ty, step) = step?;
    if step == 0 || ty != f.value_type(pv) || guard_distance(ty, step).is_none() || crate::vectorize::is_vector_tail(f, cfg, h, iv) {
        return None;
    }
    if multi_pointer_vector_loop(f, decls, h, h, &args) {
        return None;
    }
    // H's values reach the outside only through the exit edge's arguments.
    let mut in_loop = BitSet::new(f.blocks.len());
    in_loop.insert(h.index());
    if crate::unroll::loop_values_used_outside(f, &[h], &in_loop) {
        return None;
    }
    Some(Plan { h, b: h, iv, step, end, exit: Exit::NotEqual })
}

/// Params that are integer add reductions (`acc' = acc + x`, `acc` used
/// only by that add, `acc'` only on the back edge and, for a bottom-tested
/// loop, as an exit argument): they get one partial sum per copy.
fn reductions(f: &Function, p: &Plan, body: &[Inst], back: &[Value], exit_args: &[Value]) -> Vec<(usize, Value)> {
    let hparams = f.block_params(p.h);
    let mut uses: FxHashMap<Value, usize> = FxHashMap::default();
    let count = |v: Value, uses: &mut FxHashMap<Value, usize>| *uses.entry(f.resolve(v)).or_default() += 1;
    for &i in body {
        f.for_each_arg(i, |v| count(v, &mut uses));
    }
    for &blk in [p.h, p.b].iter() {
        if let Some(t) = f.terminator(blk)
            && let InstData::Brif { cond, .. } = *f.inst(t)
        {
            count(cond, &mut uses);
        }
    }
    let mut out = Vec::new();
    for (r, &pr) in hparams.iter().enumerate() {
        if r == p.iv || !f.value_type(pr).is_int() || f.value_type(pr) == Type::I128 {
            continue;
        }
        let nv = f.resolve(back[r]);
        let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) = f.value_inst_data(nv) else { continue };
        let (a, b) = (f.resolve(a), f.resolve(b));
        if !(a == pr) ^ (b == pr) {
            continue;
        }
        // acc used once (the add); acc' not used in the loop body.
        if uses.get(&pr).copied().unwrap_or(0) != 1 || uses.get(&nv).copied().unwrap_or(0) != 0 {
            continue;
        }
        // Another IV carrying either value needs the full sum for that
        // iteration. A single lane's partial would be observable there.
        if back.iter().enumerate().any(|(k, &v)| k != r && [pr, nv].contains(&f.resolve(v))) {
            continue;
        }
        if exit_args.iter().any(|&v| f.resolve(v) == pr) {
            continue;
        }
        out.push((r, nv));
    }
    out
}

/// For any power-of-two group `span`, `(end - iv) mod 2^w < span` is
/// equivalent to `iv == limit` where `limit = start + ((end - start) & !(span - 1))`
/// (reducing to `end & !(span - 1)` when `start` is a constant multiple of
/// `span`). Computing `limit` once before the loop replaces the per-trip
/// subtraction and `>= span` compare with a single `!= limit`.
fn aligned_limit(f: &mut Function, p: &Plan, ty: Type, span: u128, range: bool) -> Option<Value> {
    if !span.is_power_of_two() || ty.bits() > 64 {
        return None;
    }
    let ana = analyses(f);
    let mut entries = ana.cfg.preds(p.h).iter().copied().filter(|&pred| pred != p.b);
    let pre = entries.next()?;
    if entries.next().is_some() {
        return None;
    }
    let InstData::Jump { dest } = *f.inst(f.terminator(pre)?) else { return None };
    let start_val = f.resolve(f.list(dest.args)[p.iv]);
    if let Some((_, start)) = iconst_of(f, start_val)
        && start & (span - 1) == 0
    {
        let at = f.end_insert_pos(pre);
        let (ki, kv) = make_const(f, ty, mask(ty, !(span - 1)))?;
        let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [p.end, kv] }, ty);
        f.blocks[pre.index()].insts.splice(at..at, [ki, ai]);
        return Some(av);
    }
    // For `iv < end`, wrapping `start + ((end - start) & !(span - 1))` is unsafe if
    // `start >= end`; fall back to `iv < end && end - iv >= dist` in `apply`.
    if range {
        return None;
    }
    let at = f.end_insert_pos(pre);
    let (di, dv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [p.end, start_val] }, ty);
    let (ki, kv) = make_const(f, ty, mask(ty, !(span - 1)))?;
    let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [dv, kv] }, ty);
    let (li, lv) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [start_val, av] }, ty);
    f.blocks[pre.index()].insts.splice(at..at, [di, ki, ai, li]);
    Some(lv)
}

fn apply(f: &mut Function, p: &Plan, regs: usize) {
    let (h, b) = (p.h, p.b);
    let ty = f.value_type(f.block_params(h)[p.iv]);
    let (down, dist) = guard_distance(ty, p.step).expect("checked by find");
    let range = p.exit == Exit::Less;
    let limit = if down { None } else { aligned_limit(f, p, ty, dist, range) };
    let hparams: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(h));
    let single = h == b;
    let body: Vec<Inst> = if single {
        f.block_insts(h).iter().copied().filter(|&i| !f.inst(i).is_terminator()).collect()
    } else {
        f.block_insts(h).iter().chain(f.block_insts(b)).copied().filter(|&i| !f.inst(i).is_terminator()).collect()
    };
    let bt = f.terminator(b).unwrap();
    let (back, exit_args): (SmallVec<[Value; 8]>, SmallVec<[Value; 8]>) = match *f.inst(bt) {
        InstData::Jump { dest } => (f.list(dest.args).iter().copied().collect(), SmallVec::new()),
        InstData::Brif { then_dest, else_dest, .. } => {
            let (bc, ec) = if then_dest.block == h { (then_dest, else_dest) } else { (else_dest, then_dest) };
            (f.list(bc.args).iter().copied().collect(), f.list(ec.args).iter().copied().collect())
        }
        _ => unreachable!(),
    };
    let red = reductions(f, p, &body, &back, &exit_args);
    let nr = red.len();
    let split = nr > 0 && partials_fit(f, p, &body, nr, regs);
    // D: new loop entry (H's params + (FACTOR-1) partials per split reduction).
    let d = f.create_block();
    let dparams: SmallVec<[Value; 8]> = hparams.iter().map(|&v| f.append_block_param(d, f.value_type(v))).collect();
    let mut extra: Vec<SmallVec<[Value; 4]>> = Vec::new(); // per reduction: partials 1..FACTOR
    if split {
        for &(r, _) in &red {
            let t = f.value_type(hparams[r]);
            extra.push((1..FACTOR).map(|_| f.append_block_param(d, t)).collect());
        }
    }
    let u = f.create_block();
    let div = dparams[p.iv];
    // Distance left to `end`, in the direction the induction value moves.
    let cv = if range && limit.is_none() {
        // `iv < end` makes `end - iv` wrap-free and rejects `start >= end` or
        // wrapped ranges before entering the unrolled body.
        let (ci1, cv1) = make1(f, InstData::Icmp { cc: IntCC::Ult, args: [div, p.end] }, Type::I8);
        f.append_inst(d, ci1);
        let (ri, rv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [p.end, div] }, ty);
        let (ki, kv) = make_const(f, ty, dist).unwrap();
        f.append_inst(d, ri);
        f.append_inst(d, ki);
        let (ci2, cv2) = make1(f, InstData::Icmp { cc: IntCC::Uge, args: [rv, kv] }, Type::I8);
        f.append_inst(d, ci2);
        let (bi, bv) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [cv1, cv2] }, Type::I8);
        f.append_inst(d, bi);
        bv
    } else {
        let cmp = if let Some(end) = limit {
            InstData::Icmp {
                cc: if range { IntCC::Ult } else { IntCC::Ne },
                args: [div, end],
            }
        } else {
            let left = if down { [div, p.end] } else { [p.end, div] };
            let (ri, rv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: left }, ty);
            let (ki, kv) = make_const(f, ty, dist).unwrap();
            f.append_inst(d, ri);
            f.append_inst(d, ki);
            InstData::Icmp { cc: IntCC::Uge, args: [rv, kv] }
        };
        let (ci, cv) = make1(f, cmp, Type::I8);
        f.append_inst(d, ci);
        cv
    };
    // Combines partial sums `parts[k]` of reduction k into one value each,
    // appended to block `blk`.
    let combine = |f: &mut Function, blk: Block, parts: &[SmallVec<[Value; 4]>]| -> Vec<Value> {
        let mut out = Vec::new();
        for ps in parts {
            let mut acc = ps[0];
            for &q in &ps[1..] {
                let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [acc, q] }, f.value_type(acc));
                f.append_inst(blk, ai);
                acc = av;
            }
            out.push(acc);
        }
        out
    };
    // D -> H (the rest): combine the partials first.
    let mut d2_block: Option<Block> = None;
    let to_h = if !split {
        f.block_call(h, &dparams)
    } else {
        let d2 = f.create_block();
        let parts: Vec<SmallVec<[Value; 4]>> = red
            .iter()
            .zip(&extra)
            .map(|(&(r, _), ex)| std::iter::once(dparams[r]).chain(ex.iter().copied()).collect())
            .collect();
        let sums = combine(f, d2, &parts);
        let mut args: SmallVec<[Value; 8]> = dparams.clone();
        for (k, &(r, _)) in red.iter().enumerate() {
            args[r] = sums[k];
        }
        let jc = f.block_call(h, &args);
        let j = f.make_inst(InstData::Jump { dest: jc }, &[]);
        f.append_inst(d2, j);
        let pos = f.layout.iter().position(|&x| x == h).unwrap();
        f.layout.insert(pos, d2);
        d2_block = Some(d2);
        f.block_call(d2, &[])
    };
    let to_u = f.block_call(u, &[]);
    let br = f.make_inst(InstData::Brif { cond: cv, then_dest: to_u, else_dest: to_h }, &[]);
    f.append_inst(d, br);
    // U: FACTOR copies; reduction k of copy j adds to partial j, or to zero
    // when the trip's sum joins the accumulator after the copies.
    let mut cur: SmallVec<[Value; 8]> = dparams.clone();
    let mut partial: Vec<SmallVec<[Value; 4]>> = if split {
        red.iter().zip(&extra).map(|(&(r, _), ex)| std::iter::once(dparams[r]).chain(ex.iter().copied()).collect()).collect()
    } else {
        red.iter()
            .map(|&(r, _)| {
                let (zi, zv) = make_const(f, f.value_type(hparams[r]), 0).unwrap();
                f.append_inst(u, zi);
                SmallVec::from_elem(zv, FACTOR)
            })
            .collect()
    };
    let mut last_map: FxHashMap<Value, Value> = FxHashMap::default();
    // Unsplit: per reduction, the sums of the addends so far (a binary
    // counter: value and how many levels of pairs it adds up).
    let mut pending: Vec<SmallVec<[(Value, u32); 4]>> = vec![SmallVec::new(); nr];
    for j in 0..FACTOR {
        let mut vmap: FxHashMap<Value, Value> = FxHashMap::default();
        for (&hp, &c) in hparams.iter().zip(&cur) {
            vmap.insert(hp, c);
        }
        for (k, &(r, _)) in red.iter().enumerate() {
            vmap.insert(hparams[r], partial[k][j]);
        }
        for &i in &body {
            let dd = *f.inst(i);
            let tys: SmallVec<[Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
            let ni = f.make_inst(dd, &tys);
            f.copy_loc(i, ni);
            let olds: SmallVec<[Value; 2]> = f.inst_results(i).collect();
            for (k, o) in olds.iter().enumerate() {
                let nr_ = f.result(ni, k);
                vmap.insert(*o, nr_);
            }
            remap_inst(f, ni, &vmap);
            f.append_inst(u, ni);
        }
        cur = back.iter().map(|&v| crate::unroll::map_v(f, &vmap, v)).collect();
        for (k, &(_, nv)) in red.iter().enumerate() {
            partial[k][j] = crate::unroll::map_v(f, &vmap, nv);
            if !split {
                // Pairwise-reduce immediately so no copy's addend sits live in a register.
                pending[k].push((partial[k][j], 0));
                while let [.., (x, lx), (y, ly)] = pending[k][..]
                    && lx == ly
                {
                    let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }, f.value_type(x));
                    f.append_inst(u, ai);
                    let ps = &mut pending[k];
                    ps.truncate(ps.len() - 2);
                    ps.push((av, lx + 1));
                }
            }
        }
        last_map = vmap;
    }
    // Back-edge args to D: H's params (reductions: partial 0) + partials,
    // or each accumulator plus the sum of its trip's addends.
    let mut dargs: SmallVec<[Value; 8]> = cur.clone();
    let mut totals: Vec<Value> = Vec::new();
    for (k, &(r, _)) in red.iter().enumerate() {
        if split {
            dargs[r] = partial[k][0];
            continue;
        }
        let mut sum = pending[k].pop().unwrap().0;
        while let Some((x, _)) = pending[k].pop() {
            let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [x, sum] }, f.value_type(x));
            f.append_inst(u, ai);
            sum = av;
        }
        let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [dparams[r], sum] }, f.value_type(sum));
        f.append_inst(u, ai);
        dargs[r] = av;
        totals.push(av);
    }
    if split {
        for ps in &partial {
            dargs.extend(ps[1..].iter().copied());
        }
    }
    if single {
        // The last copy keeps the exit test; its back edge goes to D, its
        // exit goes through a block that combines the partials.
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(bt) else { unreachable!() };
        let c2 = crate::unroll::map_v(f, &last_map, cond);
        let back_call = f.block_call(d, &dargs);
        let (exit_bc, back_then) = if then_dest.block == h { (else_dest, true) } else { (then_dest, false) };
        let mut eargs: SmallVec<[Value; 8]> = f.list(exit_bc.args).iter().map(|&v| crate::unroll::map_v(f, &last_map, v)).collect();
        let exit_call = if !split {
            for a in eargs.iter_mut() {
                for (k, &(_, nv)) in red.iter().enumerate() {
                    if *a == crate::unroll::map_v(f, &last_map, nv) {
                        *a = totals[k];
                    }
                }
            }
            f.block_call(exit_bc.block, &eargs)
        } else {
            let x = f.create_block();
            let sums = combine(f, x, &partial);
            for a in eargs.iter_mut() {
                for (k, &(_, nv)) in red.iter().enumerate() {
                    if *a == crate::unroll::map_v(f, &last_map, nv) || *a == partial[k][FACTOR - 1] {
                        *a = sums[k];
                    }
                }
            }
            let jc = f.block_call(exit_bc.block, &eargs);
            let j = f.make_inst(InstData::Jump { dest: jc }, &[]);
            f.append_inst(x, j);
            f.layout.push(x);
            f.block_call(x, &[])
        };
        let (td, ed) = if back_then { (back_call, exit_call) } else { (exit_call, back_call) };
        let nt = f.make_inst(InstData::Brif { cond: c2, then_dest: td, else_dest: ed }, &[]);
        f.append_inst(u, nt);
    } else {
        let to_d = f.block_call(d, &dargs);
        let j = f.make_inst(InstData::Jump { dest: to_d }, &[]);
        f.append_inst(u, j);
    }
    // Entry edges of H (from outside the loop) now enter D (partials 0).
    let zeros: Vec<Value> = if !split {
        Vec::new()
    } else {
        let entry = f.entry_block().unwrap();
        red.iter()
            .map(|&(r, _)| {
                let t = f.value_type(hparams[r]);
                let (zi, zv) = make_const(f, t, 0).unwrap();
                f.blocks[entry.index()].insts.insert(0, zi);
                zv
            })
            .collect()
    };
    for &blk in &f.layout.clone() {
        if blk == b || blk == h || blk == u || blk == d || Some(blk) == d2_block {
            continue;
        }
        let Some(t) = f.terminator(blk) else { continue };
        for e in 0..num_edges(f, t) {
            let bc = edge(f, t, e);
            if bc.block == h {
                let mut args: SmallVec<[Value; 8]> = f.list(bc.args).iter().copied().collect();
                for &z in &zeros {
                    for _ in 1..FACTOR {
                        args.push(z);
                    }
                }
                let nb = f.block_call(d, &args);
                *edge_mut(f, t, e) = nb;
            }
        }
    }
    // Layout: D and U right before H.
    let pos = f.layout.iter().position(|&x| x == h).unwrap();
    f.layout.insert(pos, u);
    f.layout.insert(pos, d);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptLevel;
    use crate::test_util::{body, interp_check, parse, text};
    use forge_interp::Val;
    use forge_ir::verify::verify_module;

    fn unroll_for(orig: &Module, name: &str, x86_64: bool, aarch64: bool) -> (Module, bool) {
        let mut m = orig.clone();
        m.decls.x86_64 = x86_64;
        m.decls.aarch64 = aarch64;
        let id = m.decls.func_by_name(name).unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        let changed = crate::run_pass("runroll", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        (m, changed)
    }

    fn unroll(orig: &Module) -> (Module, bool) {
        unroll_for(orig, "sum", false, false)
    }

    fn count_calls(f: &Function) -> usize {
        f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Call { .. })).count()
    }

    fn u64_pairs(starts: impl IntoIterator<Item = u64>, ends: impl IntoIterator<Item = u64> + Clone) -> Vec<Vec<Val>> {
        starts.into_iter().flat_map(|s| ends.clone().into_iter().map(move |e| vec![Val::u64(s), Val::u64(e)])).collect()
    }

    fn range_ir(ty: &str, step: u64) -> String {
        let ret = if ty == "i64" { "return acc" } else { "out = uext.i64 acc\n  return out" };
        format!(
            r#"
decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import
func @range({ty}, {ty}) -> i64 export target_features "avx2" {{
block0(start: {ty}, end: {ty}):
  zero = iconst.{ty} 0
  step = iconst.{ty} {step}
  x = fconst.f64 0x3ff0000000000000
  vx = splat.f64x2 x
  jump block1(start, zero)
block1(i: {ty}, acc: {ty}):
  more = icmp ult i, end
  brif more, block2, block3
block2:
  r = call @__forge_x86_vpmovzxbd_256(vx)
  i1 = iadd i, step
  acc2 = iadd acc, i
  jump block1(i1, acc2)
block3:
  {ret}
}}"#
        )
    }

    #[test]
    fn multi_pointer_vector_loops_stay_for_the_vectorizer_on_aarch64() {
        let vbody = "  x = load.v128 notrap pa\n  y = load.v128 notrap pb\n  z = viadd.i32x4 x, y\n  store notrap z, pa\n  one = iconst.i64 1\n  npa = iadd pa, one\n  npb = iadd pb, one";
        let src = format!(
            r#"
func @vloop(i64, i64, i64) export {{
block0(pa0: i64, pb0: i64, end: i64):
  jump block1(pa0, pb0)
block1(pa: i64, pb: i64):
  more = icmp ne pa, end
  brif more, block2, block3
block2:
{vbody}
  jump block1(npa, npb)
block3:
  return
}}
func @self_vloop(i64, i64, i64) export {{
block0(pa0: i64, pb0: i64, end: i64):
  jump block1(pa0, pb0)
block1(pa: i64, pb: i64):
{vbody}
  more = icmp ne npa, end
  brif more, block1(npa, npb), block2
block2:
  return
}}
func @one_ptr(i64, i64) export {{
block0(pa0: i64, end: i64):
  jump block1(pa0)
block1(pa: i64):
  x = load.v128 notrap pa
  one = iconst.i64 1
  npa = iadd pa, one
  more = icmp ne npa, end
  brif more, block1(npa), block2
block2:
  return
}}
func @scalar_two_iv(i64, i64) -> i64 export {{
block0(end: i64, jend: i64):
  zero = iconst.i64 0
  jump block1(zero, zero)
block1(i: i64, j: i64):
  more = icmp ne i, end
  brif more, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  nj = iadd j, one
  jump block1(ni, nj)
block3:
  return j
}}"#
        );
        let m = parse(&src);
        for (name, arm_ok, x86_ok) in [
            ("vloop", false, true),
            ("self_vloop", false, true),
            ("one_ptr", true, true),
            ("scalar_two_iv", true, true),
        ] {
            assert_eq!(unroll_for(&m, name, false, true).1, arm_ok, "aarch64 {name}");
            assert_eq!(unroll_for(&m, name, true, false).1, x86_ok, "x86_64 {name}");
        }
    }

    #[test]
    fn aligned_ascending_loops_test_a_limit_computed_on_entry() {
        let prefix = "func @sum(i8) -> i64 export {\nblock0(end: i8):\n  start = iconst.i8 248\n  step = iconst.i8 2\n  zero = iconst.i64 0\n  jump block1(start, zero)\nblock1(i: i8, acc: i64):\n";
        let body_ir = "  word = uext.i64 i\n  sum = iadd acc, word\n  next = iadd i, step\n";
        let exit = "block3(out: i64):\n  return out\n}";
        let top = format!("{prefix}  more = icmp ne i, end\n  brif more, block2, block3(acc)\nblock2:\n{body_ir}  jump block1(next, sum)\n{exit}");
        let bottom = format!("{prefix}{body_ir}  more = icmp ne next, end\n  brif more, block1(next, sum), block3(sum)\n{exit}");
        for src in [top, bottom] {
            for (start, step, align) in [(248i32, 2, true), (250, 2, true), (240, 3, false)] {
                let s = src
                    .replace("iconst.i8 248", &format!("iconst.i8 {start}"))
                    .replace("step = iconst.i8 2", &format!("step = iconst.i8 {step}"));
                let orig = parse(&s);
                let (m, changed) = unroll(&orig);
                assert!(changed);
                let f = body(&m, "sum");
                let entry = f.entry_block().unwrap();
                assert_eq!(f.block_insts(entry).iter().any(|&i| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Band, .. })), align);
                assert_eq!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Icmp { cc: IntCC::Uge, .. })), !align);
                let cases: Vec<Vec<Val>> = (0..=32).map(|t| vec![Val::i8((start + t * step) as i8)]).collect();
                interp_check(&orig, &m, "sum", &cases);
            }
            let cold = src.replace("block1(i: i8, acc: i64):", "block1(i: i8, acc: i64): cold");
            assert!(!unroll(&parse(&cold)).1);
        }
    }

    #[test]
    fn sums_beyond_the_registers_join_one_accumulator_each() {
        let prefix = "func @sum(i64) -> i64 export {\nblock0(end: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(zero, zero, zero)\nblock1(i: i64, c: i64, t: i64):\n";
        let body_ir = "  odd = band i, one\n  c2 = iadd c, odd\n  bit = icmp ne odd, zero\n  sel = select bit, i, zero\n  t2 = iadd t, sel\n  next = iadd i, one\n";
        let exit = "block3(a: i64, b: i64):\n  k = iconst.i64 32\n  hi = ishl a, k\n  out = bxor hi, b\n  return out\n}";
        let top = format!("{prefix}  more = icmp ne i, end\n  brif more, block2, block3(c, t)\nblock2:\n{body_ir}  jump block1(next, c2, t2)\n{exit}");
        let bottom = format!("{prefix}{body_ir}  more = icmp ne next, end\n  brif more, block1(next, c2, t2), block3(c2, t2)\n{exit}");
        for (src, first) in [(top, 0i64), (bottom, 1)] {
            let orig = parse(&src);
            for x86_64 in [true, false] {
                let (m, changed) = unroll_for(&orig, "sum", x86_64, false);
                assert!(changed);
                let f = body(&m, "sum");
                let most = f.layout.iter().map(|&b| f.block_params(b).len()).max().unwrap();
                assert_eq!(most, if x86_64 { 3 } else { 3 + 2 * (FACTOR - 1) }, "{f}");
                let cases: Vec<Vec<Val>> = (first..=20).map(|t| vec![Val::i64(t)]).collect();
                interp_check(&orig, &m, "sum", &cases);
            }
        }
    }

    #[test]
    fn lagging_sum_guard_bounds_and_runtime_start_aligned_limit() {
        let lagging = parse(
            "func @sum(i64) -> i64 export {\nblock0(end: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(zero, zero, zero)\nblock1(i: i64, sum: i64, previous: i64):\n  more = icmp ne i, end\n  brif more, block2, block3\nblock2:\n  next = iadd i, one\n  total = iadd sum, i\n  jump block1(next, total, sum)\nblock3:\n  return previous\n}",
        );
        let (m, changed) = unroll(&lagging);
        assert!(changed);
        interp_check(&lagging, &m, "sum", &(0..20).map(|n| vec![Val::i64(n)]).collect::<Vec<_>>());

        assert_eq!(guard_distance(Type::I64, i64::MIN as u128), None);
        assert_eq!(guard_distance(Type::I128, 1 << 61), None);
        assert_eq!(guard_distance(Type::I128, (-(1i128 << 61)) as u128), None);
        assert_eq!(guard_distance(Type::I128, 1 << 60), Some((false, 1 << 62)));

        let ptr_orig = parse(
            "func @sum(i64, i64) -> i64 export {\nblock0(start: i64, end: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(start, zero)\nblock1(p: i64, acc: i64):\n  more = icmp ne p, end\n  brif more, block2, block3\nblock2:\n  next = iadd p, one\n  acc2 = iadd acc, p\n  jump block1(next, acc2)\nblock3:\n  return acc\n}",
        );
        let (ptr_m, changed) = unroll(&ptr_orig);
        assert!(changed);
        let ir = text(&ptr_m, "sum");
        assert!(ir.contains("band") && !ir.contains("icmp uge"), "{ir}");
        let cases: Vec<Vec<Val>> = [0u64, 1, 7, 1003, u64::MAX - 9]
            .into_iter()
            .flat_map(|s| (0u64..=18).map(move |l| vec![Val::u64(s), Val::u64(s.wrapping_add(l))]))
            .collect();
        interp_check(&ptr_orig, &ptr_m, "sum", &cases);
    }

    #[test]
    fn ult_range_loop_unrolls_and_refines_across_shapes() {
        let base = range_ir("i64", 1);
        let varying = base
            .replace("decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import", "decl @__forge_x86_bextr_64(i64, i64) -> i64 import")
            .replace("r = call @__forge_x86_vpmovzxbd_256(vx)", "r = call @__forge_x86_bextr_64(i, step)")
            .replace("acc2 = iadd acc, i", "acc2 = iadd acc, r");
        let variants = [
            (base.clone(), true),
            (base.replace("more = icmp ult i, end", "more = icmp ugt end, i"), false),
            (base.replace("more = icmp ult i, end\n  brif more, block2, block3", "exit = icmp uge i, end\n  brif exit, block3, block2"), false),
            (varying, false),
        ];
        for (src, check_wrap) in variants {
            let orig = parse(&src);
            let (m, changed) = unroll_for(&orig, "range", true, false);
            assert!(changed, "{src}");
            assert!(count_calls(body(&m, "range")) >= 4);
            let mut cases = u64_pairs(0..7, 0..13);
            if check_wrap {
                assert!(text(&m, "range").contains("icmp ult"));
                cases.extend([u64::MAX - 10, u64::MAX - 3, u64::MAX - 1].into_iter().flat_map(|s| {
                    (0u64..8).map(move |l| vec![Val::u64(s), Val::u64(s.wrapping_add(l))])
                }));
            }
            interp_check(&orig, &m, "range", &cases);
        }

        // Constant aligned start (0) uses `band` limit guard with no fallback subtract.
        let aligned = base
            .replace("@range(i64, i64) -> i64", "@range(i64) -> i64")
            .replace("block0(start: i64, end: i64):", "block0(end: i64):")
            .replace("jump block1(start, zero)", "jump block1(zero, zero)");
        let orig = parse(&aligned);
        let (m, changed) = unroll_for(&orig, "range", true, false);
        assert!(changed);
        let ir = text(&m, "range");
        assert!(ir.contains("band") && !ir.contains("isub") && !ir.contains("icmp uge"), "{ir}");
        let cases: Vec<Vec<Val>> = [0u64, 1, 2, 3, 4, 5, 7, 8, 9, 31, 32].into_iter().map(|e| vec![Val::u64(e)]).collect();
        interp_check(&orig, &m, "range", &cases);
    }

    #[test]
    fn ult_range_loop_gates_and_rejects_invalid_shapes() {
        let base = range_ir("i64", 1);
        let orig = parse(&base);
        assert!(!unroll_for(&orig, "range", false, false).1, "non-x86");

        for (label, src) in [
            ("scalar", base.replace("  r = call @__forge_x86_vpmovzxbd_256(vx)\n", "")),
            ("reverse", base.replace("icmp ult i, end", "icmp ugt i, end")),
            ("descending", base.replace("step = iconst.i64 1", "step = iconst.i64 -1")),
            ("non_pure", base.replace("__forge_x86_vpmovzxbd_256", "foo")),
            ("zero_step", base.replace("step = iconst.i64 1", "step = iconst.i64 0")),
            ("cold", base.replace("block1(i: i64, acc: i64):", "block1(i: i64, acc: i64): cold")),
            ("volatile", base.replace("  r = call @__forge_x86_vpmovzxbd_256(vx)\n", "  r = call @__forge_x86_vpmovzxbd_256(vx)\n  vol = load.i64 volatile acc\n")),
            (
                "ult_self_loop",
                base.replace(
                    "more = icmp ult i, end\n  brif more, block2, block3\nblock2:\n  r = call @__forge_x86_vpmovzxbd_256(vx)\n  i1 = iadd i, step\n  acc2 = iadd acc, i\n  jump block1(i1, acc2)",
                    "r = call @__forge_x86_vpmovzxbd_256(vx)\n  i1 = iadd i, step\n  acc2 = iadd acc, i1\n  more = icmp ult i1, end\n  brif more, block1(i1, acc2), block3",
                ),
            ),
        ] {
            assert!(!unroll_for(&parse(&src), "range", true, false).1, "{label}");
        }

        // Local same-name callee is not an imported pure intrinsic.
        let mut local_named = orig;
        let callee = body(&local_named, "range")
            .layout_insts()
            .find_map(|(_, i)| match *body(&local_named, "range").inst(i) {
                InstData::Call { callee, .. } => Some(callee),
                _ => None,
            })
            .unwrap();
        local_named.decls.funcs[callee.index()].linkage = Linkage::Local;
        assert!(!unroll_for(&local_named, "range", true, false).1, "local callee");
    }

    #[test]
    fn ult_range_unroll_refines_across_widths_and_steps() {
        for ty in ["i8", "i32", "i64"] {
            let t = Type::from_name(ty).unwrap();
            let cases: Vec<Vec<Val>> = [0u64, 1, 2, 5, 11]
                .into_iter()
                .flat_map(|s| [0u64, 1, 2, 3, 4, 5, 7, 8, 12, 17].into_iter().map(move |e| vec![Val::new(t, s as u128), Val::new(t, e as u128)]))
                .collect();
            for step in [1u64, 2, 3, 4] {
                let orig = parse(&range_ir(ty, step));
                let (m, changed) = unroll_for(&orig, "range", true, false);
                assert!(changed, "{ty} step={step}");
                interp_check(&orig, &m, "range", &cases);
            }
        }
    }
}
