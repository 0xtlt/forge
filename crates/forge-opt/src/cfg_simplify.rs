//! CFG simplification: constant/trivial branch and switch folding, dead/duplicate
//! switch-case pruning, unreachable-block removal, forwarder threading, tiny
//! exit duplication, single-predecessor merging, trivial/packed block-parameter
//! cleanup, and unwinding resume chaining.
//!
//! Every step is linear in function size with a bounded outer fixpoint loop.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    simplify_inner(f, Some(cx))
}

/// The blocks that cleanup pads (the pads of `invoke .., unwind`) reach
/// without unwinding.
fn cleanup_code(f: &Function) -> Vec<bool> {
    let mut seen = vec![false; f.blocks.len()];
    let mut stack: Vec<Block> = Vec::new();
    for &b in &f.layout {
        if let Some(&t) = f.blocks[b.index()].insts.last()
            && let InstData::Invoke { unwind, catch: false, .. } = f.insts[t.index()]
        {
            stack.push(unwind.block);
        }
    }
    while let Some(b) = stack.pop() {
        if std::mem::replace(&mut seen[b.index()], true) {
            continue;
        }
        let Some(&t) = f.blocks[b.index()].insts.last() else { continue };
        match f.insts[t.index()] {
            InstData::Invoke { normal, .. } => stack.push(normal.block),
            _ => f.for_each_dest(t, |bc| stack.push(bc.block)),
        }
    }
    seen
}

/// Forwards inlined `_Unwind_Resume(e)` invokes directly into the target
/// landing pad's body, splitting `pad` into `landingpad; jump body(e)` if
/// needed. Also forwards into catch handlers so caught exceptions reach the
/// local handler instead of re-entering cleanup through the unwinder.
///
/// * MSVC C++ EH ([`ModuleDecls::msvc_eh`]): cleanups run as separate funclets
///   and must not jump directly into a catch handler.
/// * WebAssembly EH ([`WasmFeatures::EXCEPTION_HANDLING`]): resumes under a
///   catching call keep their resume so non-C++ embedder exceptions still run
///   the cleanup.
/// * Late pipeline only: keeping `_Unwind_Resume` calls early preserves
///   inlining size estimates.
pub fn chain_resumes(f: &mut Function, cx: &PassCtx) -> bool {
    if !cx.decls.unwind {
        return false;
    }
    // (block, the exception it resumes with, the pad)
    let mut sites: SmallVec<[(Block, Value, BlockCall); 8]> = SmallVec::new();
    let mut cleanup: Option<Vec<bool>> = None;
    for &b in &f.layout {
        let insts = f.block_insts(b);
        let n = insts.len();
        if n < 2 {
            continue;
        }
        let InstData::Invoke { unwind, catch, .. } = f.insts[insts[n - 1].index()] else { continue };
        let InstData::Call { callee, args } = f.insts[insts[n - 2].index()] else { continue };
        if cx.decls.func(callee).name != "_Unwind_Resume" {
            continue;
        }
        if catch && cx.decls.msvc_eh && cleanup.get_or_insert_with(|| cleanup_code(f))[b.index()] {
            continue;
        }
        if catch && cx.decls.wasm_features.contains(WasmFeatures::EXCEPTION_HANDLING) {
            continue;
        }
        let &[e] = f.list(args) else { continue };
        let pad = unwind.block;
        if pad == b {
            continue;
        }
        if !f.block_insts(pad).iter().any(|&i| matches!(f.insts[i.index()], InstData::LandingPad)) {
            continue;
        }
        sites.push((b, e, unwind));
    }
    if sites.is_empty() {
        return false;
    }
    let mut split = false;
    for k in 0..sites.len() {
        let (b, e, unwind) = sites[k];
        let pad = unwind.block;
        let lp = *f.block_insts(pad).iter().find(|&&i| matches!(f.inst(i), InstData::LandingPad)).unwrap();
        // Already `landingpad`, `jump body(..)`, the exception used by
        // that jump only (not by what the pad dominates).
        let shaped = match *f.block_insts(pad) {
            [first, j] => {
                let mut vals = f.block_params(pad).to_vec();
                vals.push(f.first_result(lp));
                first == lp && matches!(f.insts[j.index()], InstData::Jump { .. })
                    && !f.layout_insts().any(|(_, i)| {
                        let mut used = false;
                        if i != j {
                            f.for_each_arg(i, |a| used |= vals.contains(&f.resolve(a)));
                        }
                        used
                    })
            }
            _ => false,
        };
        if !shaped {
            // pad: v = landingpad; rest   =>   pad: v2 = landingpad; jump body(v2)
            //                                  body(p): rest, with p for v
            let v = f.first_result(lp);
            // Scheduling can put instructions before the landingpad.
            // They belong to the shared body too, and its old parameters
            // must remain available when a resume bypasses the pad.
            let rest: Vec<Inst> = f.block_insts(pad).iter().copied().filter(|&i| i != lp).collect();
            let body = f.create_block();
            f.blocks[body.index()].cold = true;
            let params = std::mem::take(&mut f.blocks[pad.index()].params);
            let mut args = SmallVec::<[Value; 8]>::new();
            for (k, &pv) in params.iter().enumerate() {
                f.values[pv.index()].def = ValueDef::Param(body, k as u16);
                args.push(f.append_block_param(pad, f.value_type(pv)));
            }
            f.blocks[body.index()].params = params;
            let ptr_ty = f.ptr_ty();
            let p = f.append_block_param(body, ptr_ty);
            f.blocks[body.index()].insts = rest.into_iter().collect();
            f.replace_uses(v, p);
            let nlp = f.make_inst(InstData::LandingPad, &[ptr_ty]);
            let nv = f.first_result(nlp);
            args.push(nv);
            let dest = f.block_call(body, &args);
            let j = f.make_inst(InstData::Jump { dest }, &[]);
            f.blocks[pad.index()].insts = [nlp, j].into_iter().collect();
            let at = f.layout.iter().position(|&x| x == pad).unwrap();
            f.layout.insert(at + 1, body);
            split = true;
            // A pad that resumes into another one: its resume moved.
            for s in sites[k + 1..].iter_mut().filter(|s| s.0 == pad) {
                s.0 = body;
            }
        }
        let &[lp, j] = f.block_insts(pad) else { unreachable!() };
        let InstData::Jump { dest } = f.insts[j.index()] else { unreachable!() };
        let v = f.first_result(lp);
        let e = f.resolve(e);
        let args: SmallVec<[Value; 8]> = f.list(dest.args).iter().map(|&a| {
            let a = f.resolve(a);
            if a == v {
                e
            } else if let Some(k) = f.block_params(pad).iter().position(|&p| p == a) {
                f.resolve(f.list(unwind.args)[k])
            } else {
                a
            }
        }).collect();
        let dest = f.block_call(dest.block, &args);
        let jump = f.make_inst(InstData::Jump { dest }, &[]);
        let insts = &mut f.blocks[b.index()].insts;
        insts.truncate(insts.len() - 2);
        insts.push(jump);
        // Still cleanup code, as the call of `_Unwind_Resume` (cold) said.
        f.blocks[b.index()].cold = true;
    }
    if split {
        crate::util::resolve_aliases(f);
    }
    true
}

/// An `invoke` whose call cannot unwind is a jump to its normal edge, and
/// so is one whose landing pad only resumes (the cleanup it led to is
/// gone: what it dropped was moved out, forwarded or never built). The
/// unwinder then goes through the frame as it does for a plain call.
pub fn simplify_invokes(f: &mut Function, cx: &PassCtx) -> bool {
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Invoke { normal, unwind, catch } = f.insts[t.index()] else { continue };
        if f.invoking_call(b).is_some_and(|c| !cx.call_may_unwind(f, c)) || (!catch && only_resumes(f, cx.decls, unwind.block)) {
            f.insts[t.index()] = InstData::Jump { dest: normal };
            changed = true;
        }
    }
    changed
}

/// Is `pad` a landing pad that does nothing but resume the unwinding with
/// the exception it got: `landingpad`, `call @_Unwind_Resume(it)`, `trap`,
/// the last two possibly in a block of their own that it jumps to?
fn only_resumes(f: &Function, decls: &ModuleDecls, pad: Block) -> bool {
    let resume_of = |i: Inst| match *f.inst(i) {
        InstData::Call { callee, args } if decls.func(callee).name == "_Unwind_Resume" => match f.list(args) {
            &[e] => Some(f.resolve(e)),
            _ => None,
        },
        _ => None,
    };
    let is_trap = |i: Inst| matches!(f.inst(i), InstData::Trap { .. });
    let insts = f.block_insts(pad);
    let Some(&first) = insts.first() else { return false };
    if !matches!(f.inst(first), InstData::LandingPad) {
        return false;
    }
    let exc = f.resolve(f.first_result(first));
    match *insts {
        [_, call, trap] => resume_of(call) == Some(exc) && is_trap(trap),
        [_, jump] => {
            let InstData::Jump { dest } = *f.inst(jump) else { return false };
            let &[call, trap] = f.block_insts(dest.block) else { return false };
            let Some(e) = resume_of(call) else { return false };
            if !is_trap(trap) {
                return false;
            }
            // The exception of this pad, directly or as the argument of
            // the block's parameter.
            e == exc
                || f.block_params(dest.block).iter().position(|&p| p == e).is_some_and(|k| f.list(dest.args).get(k).is_some_and(|&a| f.resolve(a) == exc))
        }
        _ => false,
    }
}

pub fn simplify(f: &mut Function) -> bool {
    simplify_inner(f, None)
}

fn simplify_inner(f: &mut Function, cx: Option<&PassCtx>) -> bool {
    let mut changed = false;
    let mut alias_bloom = 0u64;
    let mut round_changed = false;
    let traps = cx.is_some_and(|cx| cx.decls.unreachable_traps);
    for round in 0..6 {
        let fb = fold_branches_inner(f, if round == 0 { cx } else { None }, traps);
        round_changed = fb | thread_and_merge(f, &mut alias_bloom);
        if !round_changed {
            break;
        }
        changed = true;
    }
    if remove_trivial_params_bloom(f, &mut alias_bloom) {
        changed = true;
    }
    if split_packed_i64_params(f) {
        changed = true;
        remove_trivial_params_bloom(f, &mut alias_bloom);
    }
    // At the iteration limit the last round may have stranded blocks.
    if round_changed {
        remove_unreachable_blocks(f);
    }
    if alias_bloom != 0 {
        crate::util::resolve_aliases_bloom(f, alias_bloom);
    }
    changed
}

fn same_args(f: &Function, a: &BlockCall, b: &BlockCall) -> bool {
    a.block == b.block && {
        let (x, y) = (f.list(a.args), f.list(b.args));
        x.len() == y.len() && x.iter().zip(y).all(|(&p, &q)| f.resolve(p) == f.resolve(q))
    }
}

/// The outcome of a constant or comparison of two constants (one possibly
/// truncated): combines `iconst_of` and `const_icmp` in one value lookup.
#[inline]
fn const_brif_cond(f: &Function, cond: Value) -> Option<bool> {
    let v = f.resolve(cond);
    let d = f.value_inst_data(v)?;
    match *d {
        InstData::Iconst { ty, imm } => Some(mask(ty, imm as u64 as u128) != 0),
        InstData::Icmp { cc, args } => {
            let int = |v: Value| match *f.value_inst_data(v)? {
                InstData::Unary { op: UnaryOp::Trunc, ty, arg } => iconst_of(f, arg).map(|(_, c)| (ty, mask(ty, c))),
                _ => iconst_of(f, v),
            };
            let (ty, a) = int(args[0])?;
            let (_, b) = int(args[1])?;
            Some(crate::fold::icmp(cc, ty, a, b))
        }
        _ => None,
    }
}

/// Rust's unsigned `div_ceil`: if x % d != 0 { x / d + 1 } else { x / d }.
/// Fold the triangle before strength reduction hides the matching division
/// and remainder. The biased dividend must fit even for the largest input.
fn fold_div_ceil(f: &mut Function, b: Block, cond: Value, inc: BlockCall, join: BlockCall) -> Option<BlockCall> {
    let &[q] = f.list(join.args) else { return None };
    let &InstData::Binary { op: BinaryOp::Udiv, args: [x, divisor] } = f.value_inst_data(q)? else { return None };
    let &InstData::Icmp { cc: IntCC::Ugt | IntCC::Ne, args: [r, zero] } = f.value_inst_data(cond)? else { return None };
    let &InstData::Binary { op: BinaryOp::Urem, args: [y, modulus] } = f.value_inst_data(r)? else { return None };
    let (ty, d) = iconst_of(f, divisor)?;
    if x != y || d <= 1 || ty.bits() > 64 || iconst_of(f, modulus)? != (ty, d) || iconst_of(f, zero)? != (ty, 0) {
        return None;
    }
    // Bypass only a pure increment, never an intervening side effect.
    let &[one, add, jump] = f.block_insts(inc.block) else { return None };
    let InstData::Jump { dest } = *f.inst(jump) else { return None };
    let InstData::Binary { op: BinaryOp::Iadd, args } = *f.inst(add) else { return None };
    if dest.block != join.block || f.list(dest.args) != [f.first_result(add)]
        || !matches!(f.inst(one), InstData::Iconst { imm: 1, .. }) || args != [q, f.first_result(one)]
        || crate::instcombine::umax_of(f, x, 0) > mask(ty, u128::MAX) - (d - 1)
    {
        return None;
    }
    let (imm, bias) = make_const(f, ty, d - 1)?;
    let (plus, biased) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [x, bias] }, ty);
    let (div, result) = make1(f, InstData::Binary { op: BinaryOp::Udiv, args: [biased, divisor] }, ty);
    let insts = &mut f.blocks[b.index()].insts;
    let term = insts.pop().unwrap();
    insts.extend([imm, plus, div, term]);
    Some(f.block_call(join.block, &[result]))
}

/// Test a small set of case labels with one comparison. A consecutive
/// range needs at most a subtraction. Two labels differing in one bit
/// (for example 'A' and 'a') compare equal after clearing that bit.
fn small_switch(f: &mut Function, b: Block, t: Inst, arg: Value, table: SwitchRef) -> bool {
    let sw = &f.switches[table.index()];
    if sw.cases.is_empty() {
        return false;
    }
    let hit = sw.cases[0].1;
    if !sw.cases[1..].iter().all(|(_, bc)| same_args(f, bc, &hit)) {
        return false;
    }
    let default = sw.default;
    let ty = f.value_type(arg);
    let mut keys: SmallVec<[u64; 3]> = sw.cases.iter().map(|&(v, _)| v).collect();
    keys.sort_unstable();
    let lo = keys[0];
    let hi = *keys.last().unwrap();
    let (adjust, cc, limit) = if keys.len() == 1 {
        (None, IntCC::Eq, lo)
    } else if keys.windows(2).all(|w| w[0].checked_add(1) == Some(w[1])) {
        if lo == 0 {
            (None, IntCC::Ule, hi)
        } else if hi == ty.mask() {
            (None, IntCC::Uge, lo)
        } else {
            (Some((BinaryOp::Isub, lo)), IntCC::Ule, hi - lo)
        }
    } else if keys.len() == 2 && (lo ^ hi).is_power_of_two() {
        (Some((BinaryOp::Band, !(lo ^ hi))), IntCC::Eq, lo)
    } else {
        return false;
    };
    range_brif(f, b, t, arg, adjust, cc, limit, hit, default);
    true
}

/// Replaces switch `t` (ending `b`) with `brif (arg op imm) cc limit, hit, miss`.
#[allow(clippy::too_many_arguments)]
fn range_brif(
    f: &mut Function,
    b: Block,
    t: Inst,
    arg: Value,
    adjust: Option<(BinaryOp, u64)>,
    cc: IntCC,
    limit: u64,
    hit: BlockCall,
    default: BlockCall,
) {
    let ty = f.value_type(arg);
    // Switch selectors are at most 64 bits, so every immediate fits.
    let at = f.block_insts(b).len() - 1;
    let x = if let Some((op, imm)) = adjust {
        let (ki, k) = make_const(f, ty, imm as u128).unwrap();
        let (i, x) = make1(f, InstData::Binary { op, args: [arg, k] }, ty);
        f.blocks[b.index()].insts.splice(at..at, [ki, i]);
        x
    } else {
        arg
    };
    let (ki, k) = make_const(f, ty, limit as u128).unwrap();
    let (cmp, cond) = make1(f, InstData::Icmp { cc, args: [x, k] }, Type::I8);
    let at = f.block_insts(b).len() - 1;
    f.blocks[b.index()].insts.splice(at..at, [ki, cmp]);
    f.insts[t.index()] = InstData::Brif { cond, then_dest: hit, else_dest: default };
}

/// Instructions an arm may have for [`equal_arms`] to compare it.
const MAX_ARM_INSTS: usize = 8;

/// True if parameterless blocks `a` and `b` (`<= MAX_ARM_INSTS`) execute the
/// same instructions on the same outside operands and leave identically.
/// Redirecting `b` -> `a` is sound when neither block's defs are used outside
/// it ([`ArmFacts::redirect_ok`]): outside operands dominate both edges and
/// memory reads observe the same state.
fn equal_arms(f: &Function, a: BlockCall, b: BlockCall) -> bool {
    if a.block == b.block {
        return same_args(f, &a, &b);
    }
    if !a.args.is_empty()
        || !b.args.is_empty()
        || !f.block_params(a.block).is_empty()
        || !f.block_params(b.block).is_empty()
    {
        return false;
    }
    let (ia, ib) = (f.block_insts(a.block), f.block_insts(b.block));
    if ia.len() != ib.len() || ia.is_empty() || ia.len() > MAX_ARM_INSTS {
        return false;
    }
    // `b`'s results -> `a`'s.
    let mut map: SmallVec<[(Value, Value); 8]> = SmallVec::new();
    let same = |map: &SmallVec<[(Value, Value); 8]>, x: Value, y: Value| {
        let (x, y) = (f.resolve(x), f.resolve(y));
        x == map.iter().find(|p| p.0 == y).map_or(y, |p| p.1)
    };
    let same_list = |map: &SmallVec<[(Value, Value); 8]>, x: &[Value], y: &[Value]| {
        x.len() == y.len() && x.iter().zip(y).all(|(&u, &w)| same(map, u, w))
    };
    let n = ia.len();
    for (k, (&x, &y)) in ia.iter().zip(ib).enumerate() {
        let (dx, dy) = (*f.inst(x), *f.inst(y));
        if k + 1 == n {
            return match (dx, dy) {
                (InstData::Jump { dest: p }, InstData::Jump { dest: q }) => {
                    p.block == q.block
                        && p.block != a.block
                        && p.block != b.block
                        && same_list(&map, f.list(p.args), f.list(q.args))
                }
                (InstData::Return { args: p }, InstData::Return { args: q }) => same_list(&map, f.list(p), f.list(q)),
                (InstData::Trap { code: p }, InstData::Trap { code: q }) => p == q,
                _ => false,
            };
        }
        if matches!(
            dx,
            InstData::Call { .. }
                | InstData::CallIndirect { .. }
                | InstData::Invoke { .. }
                | InstData::Switch { .. }
                | InstData::Brif { .. }
                | InstData::Jump { .. }
                | InstData::Return { .. }
                | InstData::Trap { .. }
                | InstData::LandingPad
                | InstData::TlsAddr { .. }
                | InstData::VariadicStart
        ) {
            return false;
        }
        let z = Value::new(0);
        let (mut sx, mut sy) = (dx, dy);
        crate::util::remap_fixed(&mut sx, |_| z);
        crate::util::remap_fixed(&mut sy, |_| z);
        if sx != sy || f.num_results(x) != f.num_results(y) || !same_list(&map, &f.inst_args(x), &f.inst_args(y)) {
            return false;
        }
        for (rx, ry) in f.inst_results(x).zip(f.inst_results(y)) {
            if f.value_type(rx) != f.value_type(ry) {
                return false;
            }
            map.push((ry, rx));
        }
    }
    false
}

/// What arm merging needs to know about each block, from one walk over
/// the function: whether it defines a value used in another block, and how
/// many edges enter it.
struct ArmFacts {
    shared: Vec<bool>,
    preds: Vec<u32>,
}

impl ArmFacts {
    fn compute(f: &Function) -> Self {
        let mut home = vec![u32::MAX; f.insts.len()];
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                home[i.index()] = b.index() as u32;
            }
        }
        let mut shared = vec![false; f.blocks.len()];
        let mut preds = vec![0u32; f.blocks.len()];
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                f.for_each_arg(i, |v| {
                    if let ValueDef::Result(d, _) = f.value_def(v) {
                        let h = home[d.index()];
                        if h != u32::MAX && h != b.index() as u32 {
                            shared[h as usize] = true;
                        }
                    }
                });
            }
            if let Some(t) = f.terminator(b) {
                f.for_each_dest(t, |bc| preds[bc.block.index()] += 1);
            }
        }
        ArmFacts { shared, preds }
    }

    /// The `k` edges of one terminator to `b` may go to `a` ([`equal_arms`])
    /// instead: no value of either block is used outside it, both are as
    /// cold, and with a profile the edges are all of `b`'s, so its count
    /// moves to `a` whole.
    fn redirect_ok(&self, f: &Function, a: Block, b: Block, k: u32) -> bool {
        let n = self.preds.len();
        a != b
            && a.index() < n
            && b.index() < n
            && !self.shared[a.index()]
            && !self.shared[b.index()]
            && f.blocks[a.index()].cold == f.blocks[b.index()].cold
            && (f.pgo_block_counts.is_empty() || self.preds[b.index()] == k)
    }

    fn redirect(&mut self, f: &mut Function, a: Block, b: Block, k: u32) {
        self.preds[a.index()] += k;
        self.preds[b.index()] -= k;
        let counts = &mut f.pgo_block_counts;
        if counts.is_empty() {
            return;
        }
        use crate::pgo::{PGO_COUNT_MAX, PGO_COUNT_UNKNOWN};
        let get = |c: &Vec<u64>, x: Block| c.get(x.index()).copied().unwrap_or(PGO_COUNT_UNKNOWN);
        let (ca, cb) = (get(counts, a), get(counts, b));
        let sum = if ca == PGO_COUNT_UNKNOWN || cb == PGO_COUNT_UNKNOWN { PGO_COUNT_UNKNOWN } else { ca.saturating_add(cb).min(PGO_COUNT_MAX) };
        if counts.len() <= a.index().max(b.index()) {
            counts.resize(a.index().max(b.index()) + 1, PGO_COUNT_UNKNOWN);
        }
        counts[a.index()] = sum;
        counts[b.index()] = 0;
    }
}

/// Lazy [`ArmFacts`] cache for one [`fold_branches_inner`] walk; folds that add
/// edges or uses mark it `Stale` so the next round handles remaining merges linearly.
enum Facts {
    Unknown,
    Known(ArmFacts),
    Stale,
}

impl Facts {
    fn invalidate(&mut self) {
        if matches!(self, Facts::Known(_)) {
            *self = Facts::Stale;
        }
    }

    fn get(&mut self, f: &Function) -> Option<&mut ArmFacts> {
        if matches!(self, Facts::Unknown) {
            *self = Facts::Known(ArmFacts::compute(f));
        }
        match self {
            Facts::Known(fa) => Some(fa),
            _ => None,
        }
    }
}

/// Cases of a switch whose arms do the same ([`equal_arms`]) go to one of
/// them: to the default when it is one of them (such cases are then
/// dropped), otherwise to the first.
fn merge_equal_arms(f: &mut Function, table: SwitchRef, facts: &mut Facts) -> bool {
    let sw = &f.switches[table.index()];
    if sw.cases.len() > 256 {
        return false;
    }
    let mut reps: SmallVec<[BlockCall; 8]> = smallvec::smallvec![sw.default];
    let mut cases = sw.cases.clone();
    // Arms sent to a representative.
    let mut moved: SmallVec<[(Block, BlockCall); 8]> = SmallVec::new();
    for ci in 0..cases.len() {
        let c = cases[ci].1;
        if let Some(&(_, r)) = moved.iter().find(|m| m.0 == c.block) {
            cases[ci].1 = r;
            continue;
        }
        if reps.iter().any(|r| same_args(f, r, &c)) {
            continue;
        }
        let k = cases.iter().filter(|x| x.1.block == c.block).count() as u32;
        if let Some(r) = reps.iter().copied().find(|r| reps.len() <= 32 && equal_arms(f, *r, c))
            && let Some(fa) = facts.get(f)
            && fa.redirect_ok(f, r.block, c.block, k)
        {
            fa.redirect(f, r.block, c.block, k);
            moved.push((c.block, r));
            cases[ci].1 = r;
        } else {
            reps.push(c);
        }
    }
    let changed = !moved.is_empty();
    if changed {
        f.switches[table.index()].cases = cases;
    }
    changed
}

/// Lowers a two-target switch with an unreachable (`trap 1`) default to a
/// single range test when either target's keys form a contiguous run.
fn two_way_switch(f: &mut Function, b: Block, t: Inst, arg: Value, table: SwitchRef) -> bool {
    let sw = &f.switches[table.index()];
    let d = sw.default;
    if !(d.args.is_empty()
        && matches!(*f.block_insts(d.block), [i] if matches!(*f.inst(i), InstData::Trap { code } if code.0 == 1)))
    {
        return false;
    }
    let first = sw.cases[0].1;
    let ty_mask = f.value_type(arg).mask();
    let mut other: Option<BlockCall> = None;
    let mut ka: SmallVec<[u64; 16]> = SmallVec::new();
    let mut kb: SmallVec<[u64; 16]> = SmallVec::new();
    for &(k, bc) in &sw.cases {
        // The first case of a key wins; out-of-width keys never match.
        if k > ty_mask || ka.contains(&k) || kb.contains(&k) {
            continue;
        }
        if same_args(f, &bc, &first) {
            ka.push(k);
        } else if other.is_none_or(|o| same_args(f, &bc, &o)) {
            other = Some(bc);
            kb.push(k);
        } else {
            return false;
        }
    }
    let Some(other) = other else {
        f.insts[t.index()] = InstData::Jump { dest: first };
        return true;
    };
    let run = |keys: &mut SmallVec<[u64; 16]>| {
        keys.sort_unstable();
        keys.windows(2).all(|w| w[0] + 1 == w[1]).then(|| (keys[0], *keys.last().unwrap()))
    };
    let (lo, hi, hit, miss) = if let Some((lo, hi)) = run(&mut ka) {
        (lo, hi, first, other)
    } else if let Some((lo, hi)) = run(&mut kb) {
        (lo, hi, other, first)
    } else {
        return false;
    };
    let (adjust, cc, limit) = if lo == 0 {
        (None, IntCC::Ule, hi)
    } else if hi == ty_mask {
        (None, IntCC::Uge, lo)
    } else {
        (Some((BinaryOp::Isub, lo)), IntCC::Ule, hi - lo)
    };
    range_brif(f, b, t, arg, adjust, cc, limit, hit, miss);
    true
}

/// The largest value `v` may hold, from its definition: a mask by a
/// constant, or a zero extension of a narrower value.
fn max_value(f: &Function, v: Value) -> u64 {
    let ty_mask = f.value_type(v).mask();
    match f.value_inst_data(v) {
        Some(&InstData::Binary { op: BinaryOp::Band, args }) => {
            args.iter().filter_map(|&a| iconst_of(f, a)).map(|(_, c)| c as u64 & ty_mask).min().unwrap_or(ty_mask)
        }
        Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) => f.value_type(arg).mask() & ty_mask,
        _ => ty_mask,
    }
}

/// Values a switch covers before its default is known to be dead.
const MAX_COVERED: u64 = 1024;

/// When switch cases cover every value up to `max_value(arg)`, the default is
/// unreachable; promotes the most shared target to default and drops its cases.
fn covered_default(f: &mut Function, arg: Value, table: SwitchRef) -> bool {
    let max = max_value(f, arg);
    let sw = &f.switches[table.index()];
    if max >= MAX_COVERED || (sw.cases.len() as u64) <= max {
        return false;
    }
    let mut seen = vec![false; max as usize + 1];
    for &(k, _) in &sw.cases {
        if let Some(s) = seen.get_mut(k as usize) {
            *s = true;
        }
    }
    if !seen.iter().all(|&s| s) {
        return false;
    }
    // The first case of each key decides; the most shared edge wins.
    let mut firsts: SmallVec<[(u64, BlockCall); 8]> = SmallVec::new();
    for &(k, bc) in &sw.cases {
        if k <= max && !firsts.iter().any(|&(o, _)| o == k) {
            firsts.push((k, bc));
        }
    }
    let count = |bc: &BlockCall| firsts.iter().filter(|(_, o)| same_args(f, o, bc)).count();
    let Some(&(_, new_default)) = firsts.iter().max_by_key(|(k, bc)| (count(bc), *k)) else { return false };
    firsts.retain(|(_, bc)| !same_args(f, bc, &new_default));
    let sw = &mut f.switches[table.index()];
    sw.cases = firsts.into_iter().collect();
    sw.default = new_default;
    true
}

/// Folds terminators whose outcome is known.
pub fn fold_branches(f: &mut Function) -> bool {
    fold_branches_inner(f, None, false)
}

/// `traps`: a `trap 1` marks a point the program never reaches
/// ([`ModuleDecls::unreachable_traps`]).
fn fold_branches_inner(f: &mut Function, cx: Option<&PassCtx>, traps: bool) -> bool {
    let mut facts = Facts::Unknown;
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let Some(t) = f.terminator(b) else { continue };
        match f.insts[t.index()] {
            InstData::Invoke { normal, unwind, catch } => {
                let fold = match f.invoking_call(b) {
                    None => true,
                    Some(c) => cx.is_some_and(|cx| !cx.call_may_unwind(f, c) || (!catch && only_resumes(f, cx.decls, unwind.block))),
                };
                if fold {
                    f.insts[t.index()] = InstData::Jump { dest: normal };
                    changed = true;
                }
            }
            InstData::Brif { cond, then_dest, else_dest } => {
                if let Some(taken) = const_brif_cond(f, cond) {
                    let dest = if taken { then_dest } else { else_dest };
                    f.insts[t.index()] = InstData::Jump { dest };
                    changed = true;
                } else if same_args(f, &then_dest, &else_dest) {
                    f.insts[t.index()] = InstData::Jump { dest: then_dest };
                    changed = true;
                } else if equal_arms(f, then_dest, else_dest)
                    && let Some(fa) = facts.get(f)
                    && fa.redirect_ok(f, then_dest.block, else_dest.block, 1)
                {
                    fa.redirect(f, then_dest.block, else_dest.block, 1);
                    // Both edges are one jump now.
                    fa.preds[then_dest.block.index()] -= 1;
                    f.insts[t.index()] = InstData::Jump { dest: then_dest };
                    changed = true;
                } else if let Some(dest) = fold_div_ceil(f, b, cond, then_dest, else_dest) {
                    f.insts[t.index()] = InstData::Jump { dest };
                    facts.invalidate();
                    changed = true;
                } else if let Some(cx) = cx
                    && let Some((nz, zero)) = implied_zero_test(f, cx.decls, b, cond, then_dest, else_dest)
                    // Last: the first call walks the whole function.
                    && let Some(fa) = facts.get(f)
                    && fa.preds.get(nz.block.index()) == Some(&1)
                {
                    // The zero edge is one of the comparison's now.
                    fa.preds[zero.index()] -= 1;
                    f.insts[t.index()] = InstData::Jump { dest: nz };
                    if let Some(&c) = f.pgo_block_counts.get(b.index())
                        && let Some(n) = f.pgo_block_counts.get_mut(nz.block.index())
                        && c != crate::pgo::PGO_COUNT_UNKNOWN
                    {
                        *n = c;
                    }
                    changed = true;
                }
            }
            InstData::Switch { arg, table } => {
                let ty = f.value_type(arg);
                if let Some((_, c)) = iconst_of(f, arg) {
                    let tb = &f.switches[table.index()];
                    let dest = tb.cases.iter().find(|(v, _)| *v as u128 == c).map_or(tb.default, |(_, bc)| *bc);
                    f.insts[t.index()] = InstData::Jump { dest };
                    changed = true;
                    continue;
                }
                changed |= merge_equal_arms(f, table, &mut facts);
                // Drop cases that can never match or that behave like the default.
                let default = f.switches[table.index()].default;
                let mut cases = std::mem::take(&mut f.switches[table.index()].cases);
                let n0 = cases.len();
                let ty_mask = ty.mask();
                // A switch takes its first matching label. Removing a
                // default-equivalent case also shadows later copies of it.
                let mut to_default: Option<rustc_hash::FxHashSet<u64>> = None;
                cases.retain(|&(v, bc)| {
                    if v > ty_mask {
                        return false;
                    }
                    if same_args(f, &bc, &default) {
                        to_default.get_or_insert_with(Default::default).insert(v);
                        return false;
                    }
                    !to_default.as_ref().is_some_and(|s| s.contains(&v))
                });
                changed |= cases.len() != n0;
                f.switches[table.index()].cases = cases;
                changed |= covered_default(f, arg, table);
                if f.switches[table.index()].cases.is_empty() {
                    // The default may be a case's edge now.
                    let dest = f.switches[table.index()].default;
                    f.insts[t.index()] = InstData::Jump { dest };
                    changed = true;
                } else if traps && two_way_switch(f, b, t, arg, table) {
                    changed = true;
                } else {
                    if absorb_u8_switch_default(f, b, arg, table) {
                        facts.invalidate();
                        changed = true;
                    }
                    changed |= small_switch(f, b, t, arg, table);
                }
            }
            _ => {}
        }
    }
    changed
}

/// Folds `brif x, nz, zero` when single-predecessor `nz` only compares `x`
/// against a value proven [`nonzero_anywhere`] and routes unequal to `zero`
/// (e.g. `Option` niche `opt != 0 && opt == p`). `nz` must contain only the
/// compare and constants, and `y` must be nonzero even when `x == 0` (`nonnull`
/// markers do not prove this because passes can hoist them).
fn implied_zero_test(f: &Function, decls: &ModuleDecls, b: Block, cond: Value, then_dest: BlockCall, else_dest: BlockCall) -> Option<(BlockCall, Block)> {
    let is_zero = |k: Value| iconst_of(f, f.resolve(k)).is_some_and(|(_, c)| c == 0);
    let (x, nz, zero) = match f.value_inst_data(f.resolve(cond)) {
        Some(&InstData::Icmp { cc: IntCC::Eq, args: [a, k] }) if is_zero(k) => (a, else_dest, then_dest),
        Some(&InstData::Icmp { cc: IntCC::Ne, args: [a, k] }) if is_zero(k) => (a, then_dest, else_dest),
        _ => (cond, then_dest, else_dest),
    };
    let x = f.resolve(x);
    if nz.block == zero.block
        || nz.block == b
        || !f.list(nz.args).is_empty()
        || !f.value_type(x).is_int()
        || (f.blocks[nz.block.index()].cold && !f.blocks[b.index()].cold)
    {
        return None;
    }
    let insts = f.block_insts(nz.block);
    let (&t, body) = insts.split_last()?;
    let InstData::Brif { cond: c2, then_dest: t2, else_dest: e2 } = f.insts[t.index()] else { return None };
    let c2 = f.resolve(c2);
    let &InstData::Icmp { cc, args: [p, q] } = f.value_inst_data(c2)? else { return None };
    let unequal = match cc {
        IntCC::Eq => e2,
        IntCC::Ne => t2,
        _ => return None,
    };
    let (p, q) = (f.resolve(p), f.resolve(q));
    let y = if p == x { q } else if q == x { p } else { return None };
    let ok = body.iter().all(|&i| f.inst_results(i).next().is_some_and(|r| f.resolve(r) == c2) || matches!(f.insts[i.index()], InstData::Iconst { .. }))
        && same_args(f, &unequal, &zero)
        && nonzero_anywhere(f, decls, y);
    ok.then_some((nz, zero.block))
}

/// Absorbs a pure single-pred `i8` range `brif` chain on a dense (`>= 8` cases)
/// `i8` switch's default into the switch table (non-size opt) for a single dispatch.
fn absorb_u8_switch_default(f: &mut Function, b: Block, arg: Value, table: SwitchRef) -> bool {
    if f.opt_size != OptSize::None {
        return false;
    }
    let arg = f.resolve(arg);
    if f.value_type(arg) != Type::I8 {
        return false;
    }
    if f.switches[table.index()].cases.len() < 8 {
        return false;
    }
    let mut preds = vec![0u32; f.blocks.len()];
    for &blk in &f.layout {
        let Some(t) = f.terminator(blk) else { continue };
        f.for_each_dest(t, |bc| {
            preds[bc.block.index()] += 1;
        });
    }
    let default_bc = f.switches[table.index()].default;
    if default_bc.block == b || !f.list(default_bc.args).is_empty() || preds[default_bc.block.index()] != 1 {
        return false;
    }
    let is_pure_brif_block = |f: &Function, db: Block, uses: &[u32]| -> Option<(Value, BlockCall, BlockCall)> {
        if db == b || !f.block_params(db).is_empty() || preds[db.index()] != 1 {
            return None;
        }
        let insts = f.block_insts(db);
        if insts.is_empty() || insts.len() > 8 {
            return None;
        }
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(*insts.last().unwrap()) else {
            return None;
        };
        let mut local_uses: SmallVec<[(Value, u32); 8]> = SmallVec::new();
        for &inst in &insts[..insts.len() - 1] {
            let ok = matches!(
                *f.inst(inst),
                InstData::Iconst { .. }
                    | InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc | UnaryOp::Ineg | UnaryOp::Bnot, .. }
                    | InstData::Binary {
                        op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr,
                        ..
                    }
                    | InstData::Icmp { .. }
                    | InstData::Select { .. }
            );
            if !ok {
                return None;
            }
        }
        for &inst in insts {
            f.for_each_arg(inst, |v| {
                let v = f.resolve(v);
                if let Some(e) = local_uses.iter_mut().find(|e| e.0 == v) {
                    e.1 += 1;
                } else {
                    local_uses.push((v, 1));
                }
            });
        }
        for &inst in &insts[..insts.len() - 1] {
            for r in f.inst_results(inst) {
                let total = uses.get(r.index()).copied().unwrap_or(0);
                let in_db = local_uses.iter().find(|e| e.0 == r).map_or(0, |e| e.1);
                if total != in_db {
                    return None;
                }
                if f.list(then_dest.args).iter().chain(f.list(else_dest.args)).any(|&a| f.resolve(a) == r) {
                    return None;
                }
            }
        }
        Some((f.resolve(cond), then_dest, else_dest))
    };

    let eval_brif = |f: &Function, db: Block, cond: Value, x: u8| -> Option<bool> {
        let insts = f.block_insts(db);
        let mut vals: SmallVec<[(Value, (Type, u128)); 8]> = SmallVec::new();
        let lookup = |v: Value, vals: &[(Value, (Type, u128))]| -> Option<(Type, u128)> {
            let v = f.resolve(v);
            if v == arg {
                return Some((Type::I8, u128::from(x)));
            }
            if let Some(&(_, pair)) = vals.iter().find(|&&(k, _)| k == v) {
                return Some(pair);
            }
            iconst_of(f, v)
        };
        for &inst in &insts[..insts.len() - 1] {
            let res = f.first_result(inst);
            let rty = f.value_type(res);
            let val = match *f.inst(inst) {
                InstData::Iconst { ty, imm } => (ty, (imm as i128 as u128) & ty.mask() as u128),
                InstData::Unary { op, ty, arg: a } => {
                    let (aty, av) = lookup(a, &vals)?;
                    (ty, crate::fold::unary(op, aty, ty, av)?)
                }
                InstData::Binary { op, args: [a, b2] } => {
                    let (ty, av) = lookup(a, &vals)?;
                    let (_, bv) = lookup(b2, &vals)?;
                    (ty, crate::fold::binary(op, ty, av, bv)?)
                }
                InstData::Icmp { cc, args: [a, b2] } => {
                    let (ty, av) = lookup(a, &vals)?;
                    let (_, bv) = lookup(b2, &vals)?;
                    (Type::I8, u128::from(crate::fold::icmp(cc, ty, av, bv)))
                }
                InstData::Select { cond: sc, args: [a, b2] } => {
                    let (_, cv) = lookup(sc, &vals)?;
                    let (ty, av) = lookup(a, &vals)?;
                    let (_, bv) = lookup(b2, &vals)?;
                    (ty, if cv != 0 { av } else { bv })
                }
                _ => return None,
            };
            vals.push((res, (rty, val.1)));
        }
        let (_, cv) = lookup(cond, &vals)?;
        Some(cv != 0)
    };

    let uses = f.use_counts();
    if is_pure_brif_block(f, default_bc.block, &uses).is_none() {
        return false;
    }

    let mut map: [BlockCall; 256] = [default_bc; 256];
    for &(v, bc) in &f.switches[table.index()].cases {
        if v < 256 && same_args(f, &map[v as usize], &default_bc) {
            map[v as usize] = bc;
        }
    }

    let mut absorbed = 0usize;
    let mut visited: SmallVec<[Block; 8]> = SmallVec::new();
    while absorbed < 8 {
        let next_db = (0..256).find_map(|x| {
            let bc = map[x];
            if !f.list(bc.args).is_empty() || visited.contains(&bc.block) {
                return None;
            }
            if absorbed == 0 && bc.block != default_bc.block {
                return None;
            }
            is_pure_brif_block(f, bc.block, &uses).map(|info| (bc.block, info))
        });
        let Some((db, (cond, then_dest, else_dest))) = next_db else {
            break;
        };
        visited.push(db);
        let mut updates: SmallVec<[(usize, BlockCall); 64]> = SmallVec::new();
        let mut ok = true;
        for (x, bc) in map.iter().enumerate() {
            if bc.block == db && f.list(bc.args).is_empty() {
                match eval_brif(f, db, cond, x as u8) {
                    Some(true) => updates.push((x, then_dest)),
                    Some(false) => updates.push((x, else_dest)),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
        }
        if !ok || updates.is_empty() {
            continue;
        }
        for (x, dest) in updates {
            map[x] = dest;
        }
        absorbed += 1;
    }
    if absorbed == 0 {
        return false;
    }

    let mut counts: SmallVec<[(BlockCall, usize); 32]> = SmallVec::new();
    for &bc in &map {
        if let Some(entry) = counts.iter_mut().find(|(k, _)| same_args(f, k, &bc)) {
            entry.1 += 1;
        } else {
            counts.push((bc, 1));
        }
    }
    let new_default = counts.iter().max_by_key(|(_, c)| *c).unwrap().0;
    let mut new_cases: Vec<(u64, BlockCall)> = Vec::new();
    for (x, &bc) in map.iter().enumerate() {
        if !same_args(f, &bc, &new_default) {
            new_cases.push((x as u64, bc));
        }
    }
    f.switches[table.index()].default = new_default;
    f.switches[table.index()].cases = new_cases;
    true
}

/// Is `b` a forwarding block: only `jump c(args)` with `c != b`, and its
/// params are used nowhere else?
fn forward_target(f: &Function, b: Block, uses: &mut Vec<u32>, has_uses: &mut bool) -> Option<BlockCall> {
    let insts = f.block_insts(b);
    if insts.len() != 1 {
        return None;
    }
    match f.insts[insts[0].index()] {
        InstData::Jump { dest } if dest.block != b => {
            let args = f.list(dest.args);
            if f.block_params(b).is_empty() {
                return Some(dest);
            }
            if !*has_uses {
                use_counts_into(f, uses);
                *has_uses = true;
            }
            for &p in f.block_params(b) {
                let local = args.iter().filter(|&&a| f.resolve(a) == p).count() as u32;
                if uses[p.index()] != local {
                    return None;
                }
            }
            Some(dest)
        }
        _ => None,
    }
}

/// Substitutes `b`'s params by `args` in `vals`.
fn subst_params(f: &Function, b: Block, args: &[Value], vals: &[Value], out: &mut SmallVec<[Value; 8]>) {
    out.clear();
    let params = f.block_params(b);
    for &v in vals {
        let v = f.resolve(v);
        match f.values[v.index()].def {
            ValueDef::Param(pb, i) if pb == b && params.get(i as usize) == Some(&v) => out.push(args[i as usize]),
            _ => out.push(v),
        }
    }
}

#[derive(Default)]
struct CfgScratch {
    npreds: Vec<u32>,
    incoming: IncomingEdges,
    uses: Vec<u32>,
}

thread_local! {
    static CFG_SCRATCH: std::cell::RefCell<CfgScratch> = std::cell::RefCell::new(CfgScratch::default());
}

/// Count incoming edges while dropping blocks unreachable from the entry.
/// Returns `(has_forwarder, has_jump, has_single_exit)`.
fn reachable_predecessor_counts(f: &mut Function, entry: Block, npreds: &mut Vec<u32>) -> (bool, bool, bool) {
    npreds.clear();
    npreds.resize(f.blocks.len(), 0);
    let mut stack = SmallVec::<[Block; 32]>::new();
    stack.push(entry);
    // An extra predecessor marks the entry as visited, including on backedges.
    npreds[entry.index()] = 1;
    let mut reachable = 0;
    let mut has_forwarder = false;
    let mut has_jump = false;
    let mut has_single_exit = false;
    macro_rules! edge_to {
        ($blk:expr) => {{
            let n = &mut npreds[$blk.index()];
            if *n == 0 {
                stack.push($blk);
            }
            *n += 1;
        }};
    }
    while let Some(b) = stack.pop() {
        reachable += 1;
        let insts = f.block_insts(b);
        if let Some(&t) = insts.last() {
            match *f.inst(t) {
                InstData::Jump { dest } => {
                    has_jump = true;
                    has_forwarder |= insts.len() == 1;
                    edge_to!(dest.block);
                }
                InstData::Brif { then_dest, else_dest, .. } => {
                    edge_to!(then_dest.block);
                    edge_to!(else_dest.block);
                }
                InstData::Invoke { normal, unwind, .. } => {
                    edge_to!(normal.block);
                    edge_to!(unwind.block);
                }
                InstData::Switch { table, .. } => {
                    let sw = &f.switches[table.index()];
                    for &(_, bc) in &sw.cases {
                        edge_to!(bc.block);
                    }
                    edge_to!(sw.default.block);
                }
                InstData::Return { .. } | InstData::Trap { .. } => {
                    has_single_exit |= insts.len() == 1;
                }
                _ => {}
            }
        }
    }
    if reachable != f.layout.len() {
        f.layout.retain(|b| npreds[b.index()] != 0);
    }
    npreds[entry.index()] -= 1;
    (has_forwarder, has_jump, has_single_exit)
}

/// A jumping predecessor whose terminator is replaced by an exit no longer
/// executes that shared exit. Keep the remaining block's profile consistent.
/// A preceding forwarding rewrite makes a positive source count unknown
/// if it bypasses any of its incoming edges.
fn subtract_duplicated_exit_count(f: &mut Function, source: Block, dest: Block) {
    use crate::pgo::PGO_COUNT_UNKNOWN;
    let counts = &mut f.pgo_block_counts;
    if counts.is_empty() {
        return;
    }
    let from = counts.get(source.index()).copied().unwrap_or(PGO_COUNT_UNKNOWN);
    let to = counts.get(dest.index()).copied().unwrap_or(PGO_COUNT_UNKNOWN);
    if dest.index() >= counts.len() {
        counts.resize(dest.index() + 1, PGO_COUNT_UNKNOWN);
    }
    counts[dest.index()] = if from == PGO_COUNT_UNKNOWN || to == PGO_COUNT_UNKNOWN {
        PGO_COUNT_UNKNOWN
    } else {
        to.checked_sub(from).unwrap_or(PGO_COUNT_UNKNOWN)
    };
}

fn thread_and_merge(f: &mut Function, alias_bloom: &mut u64) -> bool {
    let before = f.layout.len();
    if before <= 1 {
        return false;
    }
    let entry = f.layout[0];
    let mut sc = CFG_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    let (has_forwarder, has_jump, has_single_exit) = reachable_predecessor_counts(f, entry, &mut sc.npreds);
    let mut changed = f.layout.len() != before;
    if !has_forwarder && !has_jump {
        if sc.npreds.capacity() <= 1 << 16 && sc.incoming.capacity() <= 1 << 16 && sc.uses.capacity() <= 1 << 16 {
            let _ = CFG_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
        }
        return changed;
    }
    let mut buf: SmallVec<[Value; 8]> = SmallVec::new();
    let mut args_buf: SmallVec<[Value; 8]> = SmallVec::new();
    let mut has_uses = false;

    // 1. Thread edges through forwarding blocks and duplicate return/trap blocks.
    if has_forwarder || (has_jump && has_single_exit) {
        for bi in 0..f.layout.len() {
            let p = f.layout[bi];
            let Some(t) = f.terminator(p) else { continue };
            // Rewriting an edge or duplicating a return/trap cannot create a forwarding block.
            if has_forwarder {
                let n = num_edges(f, t);
                for e in 0..n {
                    let mut hops = 0;
                    loop {
                        let bc = edge(f, t, e);
                        if bc.block == entry || bc.block == p || hops > 8 || f.blocks[bc.block.index()].insts.len() != 1 {
                            break;
                        }
                        let Some(fwd) = forward_target(f, bc.block, &mut sc.uses, &mut has_uses) else { break };
                        if fwd.block == bc.block || fwd.block == entry {
                            break;
                        }
                        hops += 1;
                        args_buf.clear();
                        args_buf.extend(f.list(bc.args).iter().copied());
                        subst_params(f, bc.block, &args_buf, f.list(fwd.args), &mut buf);
                        let l = f.make_list(&buf);
                        // The forwarded block no longer receives this edge.
                        // Its old positive count cannot be used for subsequent
                        // exit duplication, including in a later cleanup round.
                        // A known zero stays zero: removing an incoming edge
                        // cannot make a never-executed block hot.
                        if let Some(count) = f.pgo_block_counts.get_mut(bc.block.index())
                            && *count != 0
                        {
                            *count = crate::pgo::PGO_COUNT_UNKNOWN;
                        }
                        sc.npreds[bc.block.index()] -= 1;
                        sc.npreds[fwd.block.index()] += 1;
                        *edge_mut(f, t, e) = BlockCall { block: fwd.block, args: l };
                        changed = true;
                    }
                }
            }
            // Jump to a block that only returns / traps: duplicate it.
            if has_single_exit
                && let InstData::Jump { dest } = f.insts[t.index()]
            {
                let d = dest.block;
                if d != p && sc.npreds[d.index()] > 1 && f.block_insts(d).len() == 1 {
                    let di = f.block_insts(d)[0];
                    match f.insts[di.index()] {
                        InstData::Return { args } => {
                            // With stack slots a return can expand to several frame
                            // restores. Keep a shared epilogue for multiway exits,
                            // but expose call + return so tail calls still lower.
                            if !f.slots.is_empty() && sc.npreds[d.index()] >= 3 {
                                let ins = f.block_insts(p);
                                let mut k = ins.len() - 1;
                                while k > 0 && matches!(*f.inst(ins[k - 1]), InstData::Unary { op: UnaryOp::NonNull, .. }) {
                                    k -= 1;
                                }
                                if k == 0 || !f.inst(ins[k - 1]).is_call() {
                                    continue;
                                }
                            }
                            args_buf.clear();
                            args_buf.extend(f.list(dest.args).iter().copied());
                            subst_params(f, d, &args_buf, f.list(args), &mut buf);
                            let l = f.make_list(&buf);
                            f.insts[t.index()] = InstData::Return { args: l };
                            if p == entry || sc.npreds[p.index()] > 0 {
                                subtract_duplicated_exit_count(f, p, d);
                            }
                            sc.npreds[d.index()] -= 1;
                            changed = true;
                        }
                        InstData::Trap { code } => {
                            f.insts[t.index()] = InstData::Trap { code };
                            if p == entry || sc.npreds[p.index()] > 0 {
                                subtract_duplicated_exit_count(f, p, d);
                            }
                            sc.npreds[d.index()] -= 1;
                            changed = true;
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    // 2. Merge blocks into their single predecessor.
    if has_jump {
        let mut removed: Option<BitSet> = None;
        for bi in 0..f.layout.len() {
            let p = f.layout[bi];
            if removed.as_ref().is_some_and(|r| r.contains(p.index())) {
                continue;
            }
            while let Some(t) = f.terminator(p) {
                let InstData::Jump { dest } = f.insts[t.index()] else { break };
                let b = dest.block;
                if b == p || b == entry || sc.npreds[b.index()] != 1 || removed.as_ref().is_some_and(|r| r.contains(b.index())) {
                    break;
                }
                // An `invoke` applies to the last call of its block: `b` must
                // bring its own (else a call of `p` would get the unwind edge).
                if matches!(f.terminator(b).map(|t| &f.insts[t.index()]), Some(InstData::Invoke { .. })) && f.invoking_call(b).is_none() {
                    break;
                }
                // Replace b's params by the jump args.
                let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(b));
                let args: SmallVec<[Value; 4]> = SmallVec::from_slice(f.list(dest.args));
                for (&pv, &a) in params.iter().zip(&args) {
                    f.replace_uses(pv, a);
                    *alias_bloom |= 1u64 << (pv.0 & 63);
                }
                f.blocks[b.index()].params.clear();
                let moved = std::mem::take(&mut f.blocks[b.index()].insts);
                let pinsts = &mut f.blocks[p.index()].insts;
                pinsts.pop();
                pinsts.extend(moved);
                removed.get_or_insert_with(|| BitSet::new(f.blocks.len())).insert(b.index());
                changed = true;
            }
        }
        if let Some(removed) = removed {
            f.layout.retain(|b| !removed.contains(b.index()));
        }
    }
    if sc.npreds.capacity() <= 1 << 16 && sc.incoming.capacity() <= 1 << 16 && sc.uses.capacity() <= 1 << 16 {
        let _ = CFG_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
    changed
}

/// Removes block params whose incoming values are all identical (ignoring
/// the param itself), and params that duplicate another param of their
/// block. Iterates to a fixpoint (bounded).
pub fn remove_trivial_params(f: &mut Function) -> bool {
    let mut bloom = 0u64;
    remove_trivial_params_bloom(f, &mut bloom)
}

fn remove_trivial_params_bloom(f: &mut Function, alias_bloom: &mut u64) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    // Nothing to look at without a block param outside the entry.
    if !f.layout.iter().any(|&b| b != entry && !f.blocks[b.index()].params.is_empty()) {
        return false;
    }
    let mut incoming = CFG_SCRATCH.try_with(|s| std::mem::take(&mut s.borrow_mut().incoming)).unwrap_or_default();
    incoming_edges_with_args_into(f, &mut incoming);
    let mut changed = false;
    for _ in 0..8 {
        let mut any = false;
        for bi in 0..f.layout.len() {
            let b = f.layout[bi];
            if b == entry || f.blocks[b.index()].params.is_empty() {
                continue;
            }
            let inc = &incoming[b.index()];
            if inc.is_empty() {
                continue;
            }
            let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(b));
            let mut keep: SmallVec<[bool; 8]> = SmallVec::from_elem(true, params.len());
            for (pi, &p) in params.iter().enumerate() {
                let mut same: Option<Value> = None;
                let mut trivial = true;
                for &(t, e) in inc.iter() {
                    let bc = edge(f, t, e as usize);
                    let a = f.resolve(f.list(bc.args)[pi]);
                    if a == p || Some(a) == same {
                        continue;
                    }
                    if same.is_some() {
                        trivial = false;
                        break;
                    }
                    same = Some(a);
                }
                // Cloning a loop can send distinct copies of one TLS address
                // to its exit. Inline asm needs the literal symbol for @tpoff.
                if !trivial && let Some(&addr @ InstData::TlsAddr { .. }) = same.and_then(|v| f.value_inst_data(v))
                    && inc.iter().all(|&(t, e)| {
                        let a = f.resolve(f.list(edge(f, t, e as usize).args)[pi]);
                        a == p || f.value_inst_data(a) == Some(&addr)
                    })
                {
                    let (i, v) = make1(f, addr, f.value_type(p));
                    let at = usize::from(matches!(f.block_insts(b).first().map(|&i| f.inst(i)), Some(InstData::LandingPad)));
                    f.blocks[b.index()].insts.insert(at, i);
                    same = Some(v);
                    trivial = true;
                }
                if trivial && let Some(s) = same {
                    f.replace_uses(p, s);
                    *alias_bloom |= 1u64 << (p.0 & 63);
                    keep[pi] = false;
                }
            }
            // Two params fed the same value on every edge are one (a slot
            // promoted next to the param that already carried its contents).
            if params.len() >= 2 && params.len() <= 32 {
                for j in 1..params.len() {
                    if !keep[j] {
                        continue;
                    }
                    let tj = f.value_type(params[j]);
                    for i in 0..j {
                        if !keep[i] || f.value_type(params[i]) != tj {
                            continue;
                        }
                        let same = inc.iter().all(|&(t, e)| {
                            let l = f.list(edge(f, t, e as usize).args);
                            let (x, y) = (f.resolve(l[i]), f.resolve(l[j]));
                            x == y || (x == params[i] && y == params[j])
                        });
                        if same {
                            f.replace_uses(params[j], params[i]);
                            *alias_bloom |= 1u64 << (params[j].0 & 63);
                            keep[j] = false;
                            break;
                        }
                    }
                }
            }
            if keep.iter().any(|k| !k) {
                remove_block_params(f, b, &keep, inc);
                any = true;
            }
        }
        changed |= any;
        if !any {
            break;
        }
    }
    if incoming.capacity() <= 1 << 16 {
        let _ = CFG_SCRATCH.try_with(|s| s.borrow_mut().incoming = incoming);
    }
    changed
}

/// The longest block [`merge_ends`] compares.
const MERGE_ENDS_MAX: usize = 12;

/// Deduplicates parameterless failure/exit blocks containing only constants and
/// direct calls ending in identical `trap` or `invoke`-to-`trap` terminators
/// (with identical landing-pad continuations). Unwinding blocks are only merged
/// when no defined value escapes to another block.
pub fn merge_ends(f: &mut Function, _cx: &PassCtx) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    fn only_traps(f: &Function, b: Block) -> Option<&InstData> {
        match f.block_insts(b) {
            &[t] if f.block_params(b).is_empty() && matches!(f.inst(t), InstData::Trap { .. }) => Some(f.inst(t)),
            _ => None,
        }
    }
    fn end_pad(f: &Function, t: Inst) -> Option<Block> {
        match *f.inst(t) {
            InstData::Invoke { normal, unwind, .. }
                if normal.args.len == 0 && unwind.args.len == 0 && normal.block != unwind.block && only_traps(f, normal.block).is_some() =>
            {
                Some(unwind.block)
            }
            _ => None,
        }
    }
    // Where a pad that only jumps goes, and with what (`None`: the
    // exception it landed with).
    fn pad_jump(f: &Function, pad: Block) -> Option<(Block, SmallVec<[Option<Value>; 4]>)> {
        let &[lp, j] = f.block_insts(pad) else { return None };
        let (InstData::LandingPad, InstData::Jump { dest }) = (f.inst(lp), f.inst(j)) else { return None };
        if !f.block_params(pad).is_empty() || dest.block == pad {
            return None;
        }
        let args = f.list(dest.args).iter().map(|&v| f.resolve(v)).map(|v| (!f.inst_results(lp).any(|r| r == v)).then_some(v)).collect();
        Some((dest.block, args))
    }
    fn same_end(f: &Function, a: Inst, b: Inst) -> bool {
        match (*f.inst(a), *f.inst(b)) {
            (InstData::Invoke { normal: n1, unwind: u1, catch: c1 }, InstData::Invoke { normal: n2, unwind: u2, catch: c2 }) => {
                c1 == c2
                    && end_pad(f, a).is_some()
                    && end_pad(f, b).is_some()
                    && only_traps(f, n1.block) == only_traps(f, n2.block)
                    && (u1.block == u2.block || pad_jump(f, u1.block).is_some_and(|x| pad_jump(f, u2.block) == Some(x)))
            }
            (x, y) => x == y,
        }
    }
    fn konst(f: &Function, v: Value) -> Option<InstData> {
        match f.value_inst_data(v) {
            Some(d @ (InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::SymbolAddr { .. })) => Some(*d),
            _ => None,
        }
    }
    fn same_value(f: &Function, a: Value, b: Value) -> bool {
        let (a, b) = (f.resolve(a), f.resolve(b));
        a == b || konst(f, a).is_some_and(|x| konst(f, b) == Some(x))
    }
    fn calls(f: &Function, b: Block) -> impl Iterator<Item = (FuncId, ValueList)> + '_ {
        f.block_insts(b).iter().filter_map(move |&i| match *f.inst(i) {
            InstData::Call { callee, args } => Some((callee, args)),
            _ => None,
        })
    }
    fn same_block(f: &Function, a: Block, b: Block) -> bool {
        let same_call = |(c, p): (FuncId, ValueList), (d, q): (FuncId, ValueList)| {
            let (p, q) = (f.list(p), f.list(q));
            c == d && p.len() == q.len() && p.iter().zip(q).all(|(&u, &v)| same_value(f, u, v))
        };
        f.terminator(a).zip(f.terminator(b)).is_some_and(|(s, t)| same_end(f, s, t)) && calls(f, a).zip(calls(f, b)).all(|(x, y)| same_call(x, y))
    }
    let mut seen: rustc_hash::FxHashMap<(u32, u32), SmallVec<[Block; 2]>> = Default::default();
    let mut to: Vec<(Block, Block)> = Vec::new();
    // Some candidate unwinds.
    let mut unwinds = false;
    for &b in &f.layout {
        let insts = f.block_insts(b);
        if b == entry || insts.len() < 2 || insts.len() > MERGE_ENDS_MAX || !f.block_params(b).is_empty() {
            continue;
        }
        let Some((&t, body)) = insts.split_last() else { continue };
        let mut key = match end_pad(f, t) {
            Some(pad) => {
                unwinds = true;
                // (Pads that go on the same way meet in one list.)
                1 + pad_jump(f, pad).map_or(pad.0, |(to, _)| to.0)
            }
            None if matches!(f.inst(t), InstData::Trap { .. }) => 0,
            None => continue,
        };
        let mut calls = 0u32;
        let ok = body.iter().all(|&i| match f.inst(i) {
            InstData::Call { callee, .. } => {
                key = key.wrapping_mul(31).wrapping_add(callee.index() as u32);
                calls += 1;
                true
            }
            InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::SymbolAddr { .. } => true,
            _ => false,
        });
        if !ok || calls == 0 {
            continue;
        }
        let list = seen.entry((key, calls)).or_default();
        match list.iter().find(|&&a| same_block(f, a, b)) {
            Some(&a) => to.push((b, a)),
            None => list.push(b),
        }
    }
    // A block that unwinds has successors, which may use what it defines
    // (they do not when they are also reached from the block it would
    // merge into, but that is not looked at): it stays if anything does.
    if unwinds && to.iter().any(|&(b, _)| f.terminator(b).is_some_and(|t| end_pad(f, t).is_some())) {
        let mut going = vec![false; f.blocks.len()];
        let mut def_in = vec![u32::MAX; f.values.len()];
        for &(b, _) in &to {
            if f.terminator(b).is_some_and(|t| end_pad(f, t).is_some()) {
                going[b.index()] = true;
                for &i in f.block_insts(b) {
                    for v in f.inst_results(i) {
                        def_in[v.index()] = b.0;
                    }
                }
            }
        }
        let mut stays = vec![false; f.blocks.len()];
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                for v in f.inst_args(i) {
                    let d = def_in[f.resolve(v).index()];
                    if d != u32::MAX && d != b.0 {
                        stays[d as usize] = true;
                    }
                }
            }
        }
        to.retain(|&(b, _)| !(going[b.index()] && stays[b.index()]));
    }
    if to.is_empty() {
        return false;
    }
    let mut map: Vec<Block> = (0..f.blocks.len()).map(Block::new).collect();
    let mut kept: SmallVec<[Block; 8]> = SmallVec::new();
    for &(b, a) in &to {
        map[b.index()] = a;
        if !kept.contains(&a) {
            kept.push(a);
        }
    }
    // The constants of a kept block come with it: the one it used may not
    // be available on the paths that now lead to it.
    for &a in &kept {
        let mut own: SmallVec<[(Value, Value); 4]> = SmallVec::new();
        for k in 0..f.block_insts(a).len() {
            let i = f.block_insts(a)[k];
            if let Some(&InstData::Iconst { .. } | &InstData::Fconst { .. } | &InstData::SymbolAddr { .. }) = f.insts.get(i.index()) {
                let v = f.first_result(i);
                own.push((v, v));
            }
        }
        let mut k = 0;
        while k < f.block_insts(a).len() {
            let i = f.block_insts(a)[k];
            k += 1;
            let InstData::Call { callee, args } = *f.inst(i) else { continue };
            let mut list: SmallVec<[Value; 8]> = f.list(args).iter().map(|&v| f.resolve(v)).collect();
            let mut changed = false;
            for v in list.iter_mut() {
                let Some(d) = konst(f, *v) else { continue };
                let new = match own.iter().find(|&&(o, _)| o == *v) {
                    Some(&(_, n)) => n,
                    None => {
                        let ty = f.value_type(*v);
                        let ni = f.make_inst(d, &[ty]);
                        let n = f.first_result(ni);
                        f.blocks[a.index()].insts.insert(0, ni);
                        k += 1;
                        own.push((*v, n));
                        own.push((n, n));
                        n
                    }
                };
                if new != *v {
                    *v = new;
                    changed = true;
                }
            }
            if changed {
                let args = f.make_list(&list);
                f.insts[i.index()] = InstData::Call { callee, args };
            }
        }
    }
    for bi in 0..f.layout.len() {
        let p = f.layout[bi];
        if let Some(t) = f.terminator(p) {
            f.for_each_dest_mut(t, |bc| bc.block = map[bc.block.index()]);
        }
    }
    f.layout.retain(|b| map[b.index()] == *b);
    if unwinds {
        // The blocks that only trap after the calls that went, and their
        // pads.
        crate::util::remove_unreachable_blocks(f);
    }
    true
}

#[derive(Copy, Clone)]
enum PackedHalf {
    Val(Value),
    Const(u32),
    Trunc(Value),
    HiOf(Value),
}

/// Matches a 64-bit integer built from two 32-bit halves (`(lo & 0xFFFF_FFFF) | (hi << 32)`),
/// including partial half updates like `(x & 0xFFFF_FFFF_0000_0000) | uext(lo)`.
fn unpack_i64_pair(f: &Function, v: Value) -> Option<(PackedHalf, PackedHalf)> {
    let v = f.resolve(v);
    let &InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd, args: [a, b] } =
        f.value_inst_data(v)?
    else {
        return None;
    };
    let lo_half = |x: Value| -> Option<PackedHalf> {
        let x = f.resolve(x);
        match *f.value_inst_data(x)? {
            InstData::Iconst { imm, .. } if (0..=i64::from(u32::MAX)).contains(&imm) => {
                Some(PackedHalf::Const(imm as u32))
            }
            InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg }
                if matches!(f.value_type(f.resolve(arg)), Type::I8 | Type::I16 | Type::I32) =>
            {
                Some(PackedHalf::Val(f.resolve(arg)))
            }
            InstData::Binary { op: BinaryOp::Band, args: [y, z] } => {
                if iconst_of(f, z).is_some_and(|(_, k)| k == 0xFFFF_FFFF) {
                    Some(PackedHalf::Trunc(f.resolve(y)))
                } else if iconst_of(f, y).is_some_and(|(_, k)| k == 0xFFFF_FFFF) {
                    Some(PackedHalf::Trunc(f.resolve(z)))
                } else {
                    None
                }
            }
            _ => None,
        }
    };
    let hi_half = |x: Value| -> Option<PackedHalf> {
        let x = f.resolve(x);
        match *f.value_inst_data(x)? {
            InstData::Iconst { imm, .. } if (imm as u64) & 0xFFFF_FFFF == 0 => {
                Some(PackedHalf::Const(((imm as u64) >> 32) as u32))
            }
            InstData::Binary { op: BinaryOp::Ishl, args: [y, sh] }
                if iconst_of(f, sh).is_some_and(|(_, k)| k == 32) =>
            {
                Some(lo_half(y).unwrap_or_else(|| PackedHalf::Trunc(f.resolve(y))))
            }
            InstData::Binary { op: BinaryOp::Band, args: [y, z] } => {
                if iconst_of(f, z).is_some_and(|(_, k)| k == 0xFFFF_FFFF_0000_0000) {
                    Some(PackedHalf::HiOf(f.resolve(y)))
                } else if iconst_of(f, y).is_some_and(|(_, k)| k == 0xFFFF_FFFF_0000_0000) {
                    Some(PackedHalf::HiOf(f.resolve(z)))
                } else {
                    None
                }
            }
            _ => None,
        }
    };
    match (lo_half(a), hi_half(b)) {
        (Some(lo), Some(hi)) => Some((lo, hi)),
        _ => lo_half(b).zip(hi_half(a)),
    }
}

/// Splits packed `i64` block params (two 32-bit halves) into two `i32` params
/// when all users only read 32-bit halves, avoiding pack/unpack overhead.
const NO_LIST: u32 = u32::MAX;

fn split_packed_i64_params(f: &mut Function) -> bool {
    if f.layout.len() < 2 {
        return false;
    }
    let has_i64_param = f.layout.iter().skip(1).any(|&b| {
        let ps = f.block_params(b);
        !ps.is_empty() && ps.len() < 32 && ps.iter().any(|&p| f.value_type(p) == Type::I64)
    });
    if !has_i64_param {
        return false;
    }
    let entry = f.layout[0];
    let mut any_changed = false;
    let mut list_of: Vec<u32> = Vec::new();
    let mut inc_of: Vec<u32> = Vec::new();
    for _ in 0..8 {
        // A param is split only when an edge passes it a packed pair: the
        // users of those params (and of their shifts) and the edges into
        // their blocks are all that is looked at, and nothing is allocated
        // when there are none (`i64` pointers and sizes passed around).
        let mut cands: SmallVec<[(Block, Value); 8]> = SmallVec::new();
        for &b in &f.layout {
            let Some(t) = f.terminator(b) else { continue };
            if !matches!(f.inst(t), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. }) {
                continue;
            }
            for e in 0..num_edges(f, t) {
                let bc = edge(f, t, e);
                let ps = f.block_params(bc.block);
                if bc.block == entry || ps.len() >= 32 {
                    continue;
                }
                for (&p, &arg) in ps.iter().zip(f.list(bc.args)) {
                    if f.value_type(arg) == Type::I64
                        && unpack_i64_pair(f, arg).is_some()
                        && !cands.iter().any(|&(_, q)| q == p)
                    {
                        cands.push((bc.block, p));
                    }
                }
            }
        }
        if cands.is_empty() {
            break;
        }
        list_of.clear();
        list_of.resize(f.values.len(), NO_LIST);
        inc_of.clear();
        inc_of.resize(f.blocks.len(), NO_LIST);
        let mut lists: Vec<SmallVec<[Inst; 4]>> = Vec::with_capacity(cands.len());
        let mut incs: Vec<SmallVec<[(Block, Inst, usize); 4]>> = Vec::new();
        for &(b, p) in &cands {
            list_of[p.index()] = lists.len() as u32;
            lists.push(SmallVec::new());
            if inc_of[b.index()] == NO_LIST {
                inc_of[b.index()] = incs.len() as u32;
                incs.push(SmallVec::new());
            }
        }
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                if let InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [x, _] } = *f.inst(i)
                    && list_of[f.resolve(x).index()] != NO_LIST
                {
                    list_of[f.first_result(i).index()] = lists.len() as u32;
                    lists.push(SmallVec::new());
                }
            }
        }
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                f.for_each_arg(i, |v| {
                    let k = list_of[f.resolve(v).index()];
                    if k != NO_LIST && !lists[k as usize].contains(&i) {
                        lists[k as usize].push(i);
                    }
                });
            }
            if let Some(t) = f.terminator(b) {
                for e in 0..num_edges(f, t) {
                    let k = inc_of[edge(f, t, e).block.index()];
                    if k != NO_LIST {
                        incs[k as usize].push((b, t, e));
                    }
                }
            }
        }
        let users_of = |v: Value| -> &[Inst] {
            match list_of[v.index()] {
                NO_LIST => &[],
                k => &lists[k as usize],
            }
        };
        let inc_into = |b: Block| -> &[(Block, Inst, usize)] {
            match inc_of[b.index()] {
                NO_LIST => &[],
                k => &incs[k as usize],
            }
        };
        let mut split_one = None;
        'find: for &b in f.layout.iter().skip(1) {
            let nparams = f.block_params(b).len();
            if nparams == 0 || nparams >= 32 || inc_into(b).is_empty() {
                continue;
            }
            if !inc_into(b).iter().all(|&(_, t, _)| {
                matches!(f.inst(t), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. })
            }) {
                continue;
            }
            for k in 0..nparams {
                let p = f.block_params(b)[k];
                if f.value_type(p) != Type::I64 || users_of(p).is_empty() {
                    continue;
                }
                let has_packed = inc_into(b).iter().any(|&(_, t, e)| {
                    let arg = f.list(edge(f, t, e).args)[k];
                    unpack_i64_pair(f, arg).is_some()
                });
                if !has_packed {
                    continue;
                }
                let mut lo_users: SmallVec<[Inst; 4]> = SmallVec::new();
                let mut hi_shifts: SmallVec<[Inst; 4]> = SmallVec::new();
                let mut hi_users: SmallVec<[Inst; 4]> = SmallVec::new();
                let mut lo_masks: SmallVec<[Inst; 4]> = SmallVec::new();
                let mut hi_masks: SmallVec<[Inst; 4]> = SmallVec::new();
                let mut ok = true;
                for &u in users_of(p) {
                    match *f.inst(u) {
                        InstData::Unary { op: UnaryOp::Trunc, ty: Type::I8 | Type::I16 | Type::I32, arg }
                            if f.resolve(arg) == p =>
                        {
                            lo_users.push(u);
                        }
                        InstData::Binary { op: BinaryOp::Band, args: [x, y] }
                            if (f.resolve(x) == p && f.resolve(y) != p && iconst_of(f, y).is_some_and(|(_, c)| c == 0xFFFF_FFFF))
                                || (f.resolve(y) == p && f.resolve(x) != p && iconst_of(f, x).is_some_and(|(_, c)| c == 0xFFFF_FFFF)) =>
                        {
                            lo_masks.push(u);
                        }
                        InstData::Binary { op: BinaryOp::Band, args: [x, y] }
                            if (f.resolve(x) == p && f.resolve(y) != p && iconst_of(f, y).is_some_and(|(_, c)| c == 0xFFFF_FFFF_0000_0000))
                                || (f.resolve(y) == p && f.resolve(x) != p && iconst_of(f, x).is_some_and(|(_, c)| c == 0xFFFF_FFFF_0000_0000)) =>
                        {
                            hi_masks.push(u);
                        }
                        InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [x, sh] }
                            if f.resolve(x) == p
                                && f.resolve(sh) != p
                                && iconst_of(f, sh).is_some_and(|(_, c)| c == 32) =>
                        {
                            let sr = f.first_result(u);
                            if users_of(sr).is_empty() {
                                ok = false;
                                break;
                            }
                            hi_shifts.push(u);
                            for &tu in users_of(sr) {
                                if matches!(
                                    *f.inst(tu),
                                    InstData::Unary { op: UnaryOp::Trunc, ty: Type::I8 | Type::I16 | Type::I32, arg }
                                        if f.resolve(arg) == sr
                                ) {
                                    hi_users.push(tu);
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            if !ok {
                                break;
                            }
                        }
                        InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } => {
                            let cond_uses_p = match *f.inst(u) {
                                InstData::Brif { cond, .. } => f.resolve(cond) == p,
                                InstData::Switch { arg, .. } => f.resolve(arg) == p,
                                _ => false,
                            };
                            if cond_uses_p {
                                ok = false;
                                break;
                            }
                            for e in 0..num_edges(f, u) {
                                let bc = edge(f, u, e);
                                for (ai, &av) in f.list(bc.args).iter().enumerate() {
                                    if f.resolve(av) == p && !(bc.block == b && ai == k) {
                                        ok = false;
                                        break;
                                    }
                                }
                                if !ok {
                                    break;
                                }
                            }
                            if !ok {
                                break;
                            }
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && (!lo_users.is_empty() || !hi_users.is_empty() || !lo_masks.is_empty() || !hi_masks.is_empty()) {
                    split_one = Some((b, k, p, lo_users, hi_shifts, hi_users, lo_masks, hi_masks, SmallVec::<[(Block, Inst, usize); 4]>::from_slice(inc_into(b))));
                    break 'find;
                }
            }
        }
        let Some((b, k, p, lo_users, hi_shifts, hi_users, lo_masks, hi_masks, edges)) = split_one else {
            break;
        };
        let hi_idx = f.blocks[b.index()].params.len();
        let p_lo = f.make_value(Type::I32, ValueDef::Param(b, k as u16));
        let p_hi = f.make_value(Type::I32, ValueDef::Param(b, hi_idx as u16));
        f.blocks[b.index()].params[k] = p_lo;
        f.blocks[b.index()].params.push(p_hi);

        let materialize_half = |f: &mut Function, pb: Block, h: PackedHalf| -> Value {
            let pos = f.blocks[pb.index()].insts.len() - 1;
            match h {
                PackedHalf::Const(c) => {
                    let (ci, cv) = make_const(f, Type::I32, c as u128).unwrap();
                    f.blocks[pb.index()].insts.insert(pos, ci);
                    cv
                }
                PackedHalf::Val(v) => {
                    if f.value_type(v) == Type::I32 {
                        v
                    } else {
                        let (ei, ev) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: Type::I32, arg: v }, Type::I32);
                        f.blocks[pb.index()].insts.insert(pos, ei);
                        ev
                    }
                }
                PackedHalf::Trunc(v) => {
                    if v == p {
                        p_lo
                    } else {
                        let (ti, tv) = make1(f, InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg: v }, Type::I32);
                        f.blocks[pb.index()].insts.insert(pos, ti);
                        tv
                    }
                }
                PackedHalf::HiOf(v) => {
                    if v == p {
                        p_hi
                    } else {
                        let (c32i, c32v) = make_const(f, Type::I64, 32).unwrap();
                        let (shi, shv) = make1(f, InstData::Binary { op: BinaryOp::Ushr, args: [v, c32v] }, Type::I64);
                        let (ti, tv) = make1(f, InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg: shv }, Type::I32);
                        f.blocks[pb.index()].insts.splice(pos..pos, [c32i, shi, ti]);
                        tv
                    }
                }
            }
        };

        for (pb, t, e) in edges {
            let old_args: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(edge(f, t, e).args));
            let arg = f.resolve(old_args[k]);
            let (lo_v, hi_v) = if arg == p {
                (p_lo, p_hi)
            } else if let Some((lo_h, hi_h)) = unpack_i64_pair(f, arg) {
                (materialize_half(f, pb, lo_h), materialize_half(f, pb, hi_h))
            } else if let Some((_, c)) = iconst_of(f, arg) {
                (
                    materialize_half(f, pb, PackedHalf::Const(c as u32)),
                    materialize_half(f, pb, PackedHalf::Const((c >> 32) as u32)),
                )
            } else {
                let pos = f.blocks[pb.index()].insts.len() - 1;
                let (li, lv) = make1(f, InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg }, Type::I32);
                let (c32i, c32v) = make_const(f, Type::I64, 32).unwrap();
                let (shi, shv) = make1(f, InstData::Binary { op: BinaryOp::Ushr, args: [arg, c32v] }, Type::I64);
                let (hi, hv) = make1(f, InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg: shv }, Type::I32);
                f.blocks[pb.index()].insts.splice(pos..pos, [li, c32i, shi, hi]);
                (lv, hv)
            };
            let mut new_args = old_args;
            new_args[k] = lo_v;
            new_args.push(hi_v);
            let bc = f.block_call(b, &new_args);
            *edge_mut(f, t, e) = bc;
        }

        let mut dead_insts: SmallVec<[Inst; 4]> = hi_shifts;
        for u in lo_users {
            if let InstData::Unary { op: UnaryOp::Trunc, ty, arg } = &mut f.insts[u.index()] {
                if *ty == Type::I32 {
                    f.replace_uses(f.first_result(u), p_lo);
                    dead_insts.push(u);
                } else {
                    *arg = p_lo;
                }
            }
        }
        for u in hi_users {
            if let InstData::Unary { op: UnaryOp::Trunc, ty, arg } = &mut f.insts[u.index()] {
                if *ty == Type::I32 {
                    f.replace_uses(f.first_result(u), p_hi);
                    dead_insts.push(u);
                } else {
                    *arg = p_hi;
                }
            }
        }
        for u in lo_masks {
            f.insts[u.index()] = InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg: p_lo };
        }
        for u in hi_masks {
            let (ei, ev) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg: p_hi }, Type::I64);
            let (ci, cv) = make_const(f, Type::I64, 32).unwrap();
            let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Ishl, args: [ev, cv] }, Type::I64);
            'find_u: for &blk in &f.layout {
                if let Some(pos) = f.blocks[blk.index()].insts.iter().position(|&x| x == u) {
                    f.blocks[blk.index()].insts.splice(pos..pos, [ei, ci, si]);
                    break 'find_u;
                }
            }
            f.replace_uses(f.first_result(u), sv);
            dead_insts.push(u);
        }
        if !dead_insts.is_empty() {
            for &blk in &f.layout {
                let insts = &mut f.blocks[blk.index()].insts;
                if insts.iter().any(|i| dead_insts.contains(i)) {
                    insts.retain(|i| !dead_insts.contains(i));
                }
            }
        }
        resolve_aliases(f);
        any_changed = true;
    }
    any_changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{body, interp_check, interp_check_i64, opt, parse, text};
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::verify::verify_module;

    fn set_counts(f: &mut Function, entry: u64, counts: &[u64]) {
        f.pgo_entry_count = Some(entry);
        f.pgo_block_counts = vec![0; f.blocks.len()];
        for (&b, &c) in f.layout.iter().zip(counts) {
            f.pgo_block_counts[b.index()] = c;
        }
    }

    fn run_tm(src: &str, counts: Option<&[u64]>) -> (Module, Vec<Block>) {
        let mut m = parse(src);
        let f = m.bodies[0].as_mut().unwrap();
        let blocks = f.layout.clone();
        if let Some(cs) = counts {
            set_counts(f, cs[0], cs);
        }
        let mut bloom = 0;
        assert!(thread_and_merge(f, &mut bloom));
        verify_module(&m).unwrap();
        (m, blocks)
    }

    fn fold_zero_test(src: &str, licm: bool, b: usize) -> bool {
        let orig = parse(src);
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &orig.decls, level: crate::OptLevel::O3, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        if licm {
            assert!(crate::licm::licm(f, &cx), "{f}");
        }
        fold_branches_inner(f, Some(&cx), false);
        let jumps = matches!(f.insts[f.terminator(f.layout[b]).unwrap().index()], InstData::Jump { .. });
        verify_module(&m).unwrap();
        let ub_h0 = src.contains("deref_args 1 0") || (!licm && src.contains("nonnull.i32 h"));
        let cases: Vec<Vec<Val>> = [(0u128, 0u128), (0, 3), (5, 0), (5, 5), (9, 3)]
            .into_iter()
            .filter(|&(_, h)| !(ub_h0 && h == 0))
            .map(|(x, h)| vec![Val::new(Type::I32, x), Val::new(Type::I32, h)])
            .collect();
        interp_check(&orig, &m, "f", &cases);
        jumps
    }

    fn defined_with_a_zero_handle(src: &str, passes: &[&str], args: &[u128], want: Option<u128>) {
        let orig = parse(src);
        let id = orig.decls.func_by_name("f").unwrap();
        let args: Vec<Val> = args.iter().map(|&a| Val::new(Type::I32, a)).collect();
        let before = run_outcome(&orig, id, &args, 1000);
        assert_eq!(before.result, want.map(|k| vec![Val::new(Type::I32, k)]).ok_or(forge_interp::Trap::User(7)));
        let mut m = orig.clone();
        m.decls.x86_64 = true;
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O3, attrs: None };
        for p in passes {
            crate::run_pass(p, m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
        }
        check_refines(&before, &run_outcome(&m, id, &args, 1000)).unwrap_or_else(|e| panic!("{passes:?}: {e}\n{m}"));
        let m_o3 = opt(src, crate::OptLevel::O3);
        let id_o3 = m_o3.decls.func_by_name("f").unwrap();
        check_refines(&before, &run_outcome(&m_o3, id_o3, &args, 1000)).unwrap_or_else(|e| panic!("O3: {e}\n{m_o3}"));
    }

    #[test]
    fn div_ceil_needs_a_nonwrapping_bias_and_matching_remainder() {
        let all_u8: Vec<Vec<Val>> = (0..=255u128).map(|x| vec![Val::new(Type::I8, x)]).collect();
        for (bound, modulus, folded) in [(249, 7, true), (250, 7, false), (249, 5, false)] {
            let orig = parse(&format!(
                "func @f(i8) -> i8 export {{\n\
block0(a: i8):\n  limit = iconst.i8 {bound}\n  x = umin a, limit\n  d = iconst.i8 7\n  q = udiv x, d\n  m = iconst.i8 {modulus}\n  r = urem x, m\n  zero = iconst.i8 0\n  c = icmp ugt r, zero\n  brif c, block1, block2(q)\n\
block1:\n  one = iconst.i8 1\n  rounded = iadd q, one\n  jump block2(rounded)\n\
block2(result: i8):\n  return result\n}}\n"
            ));
            let mut m = orig.clone();
            let f = m.bodies[0].as_mut().unwrap();
            assert_eq!(fold_branches(f), folded);
            simplify(f);
            verify_module(&m).unwrap();
            interp_check(&orig, &m, "f", &all_u8);
        }
    }

    #[test]
    fn implied_zero_test_conditions_guards_licm_and_pgo() {
        let ne = "brif x, block2, block3";
        let eqz = "t = icmp eq x, z\n  brif t, block3, block2";
        let eq = "c = icmp eq x, y\n  brif c, block4, block3";
        for (pre, at_test, test, cmp, folded) in [
            ("y = nonnull.i32 h", "", ne, eq, true),
            ("y = iconst.i32 5", "", ne, eq, true),
            ("y = iconst.i32 5", "", eqz, eq, true),
            ("y = iconst.i32 5", "", ne, "c = icmp ne y, x\n  brif c, block3, block4", true),
            ("n = nonnull.i32 h\n  y = bor n, h", "", ne, eq, true),
            ("y = iadd h, h", "", ne, eq, false),
            ("y = nonnull.i32 x", "", ne, eq, false),
            ("", "y = nonnull.i32 h", ne, eq, true),
            ("", "n = nonnull.i32 h\n  y = bor n, h", eqz, eq, true),
            ("y = iconst.i32 5", "", ne, "c = icmp eq x, y\n  brif c, block4, block4", false),
            ("y = iconst.i32 5", "", ne, "c = icmp eq x, y\n  brif c, block3, block4", false),
        ] {
            for (facts, sure) in [("  deref_args 1 0", true), ("", false)] {
                let src = format!("func @f(i32, i32) -> i32 export {{\n{facts}\nblock0(x: i32, h: i32):\n  z = iconst.i32 0\n  {pre}\n  jump block1\nblock1:\n  {at_test}\n  {test}\nblock2:\n  {cmp}\nblock3:\n  k = iconst.i32 7\n  return k\nblock4:\n  return x\n}}\n");
                let want = folded && (sure || !(pre.contains("nonnull") || at_test.contains("nonnull")));
                assert_eq!(fold_zero_test(&src, false, 1), want, "{facts} | {pre} | {at_test} | {test} | {cmp}");
            }
        }

        // Side effects, differing zero-edge args, or colder comparison block keep the zero test.
        for (za, extra, cold, folded) in [("h", "", "", true), ("x", "", "", false), ("h", "store y, s", "", false), ("h", "", " cold", false)] {
            let src = format!("func @f(i32, i32) -> i32 export {{\n  ss0 = slot 4 align 4\nblock0(x: i32, h: i32):\n  y = iconst.i32 5\n  s = stack_addr ss0\n  store h, s\n  jump block1\nblock1:\n  brif x, block2, block3({za})\nblock2:{cold}\n  {extra}\n  c = icmp eq x, y\n  brif c, block4, block3(h)\nblock3(r: i32):\n  v = load.i32 s\n  w = iadd r, v\n  return w\nblock4:\n  return x\n}}\n");
            assert_eq!(fold_zero_test(&src, false, 1), folded, "{za} | {extra} | {cold}");
        }

        // LICM-hoisted `nonnull` is not trusted unless `deref_args 1 0` proves h nonzero everywhere.
        let y = "y = nonnull.i32 h";
        for (hdr, at_test, guarded, licm) in [("", "", y, true), (y, "", "", false), ("", y, "", false)] {
            for (facts, want) in [("", false), ("  deref_args 1 0", true)] {
                let src = format!("func @f(i32, i32) -> i32 export {{\n{facts}\nblock0(x: i32, h: i32):\n  zero = iconst.i32 0\n  jump block1(zero)\nblock1(i: i32):\n  {hdr}\n  jump block6\nblock6:\n  {at_test}\n  brif x, block2, block3\nblock2:\n  {guarded}\n  c = icmp eq x, y\n  brif c, block4, block3\nblock3:\n  one = iconst.i32 1\n  i2 = iadd i, one\n  n = iconst.i32 3\n  c2 = icmp ult i2, n\n  brif c2, block1(i2), block5\nblock4:\n  return x\nblock5:\n  k = iconst.i32 7\n  return k\n}}\n");
                assert_eq!(fold_zero_test(&src, licm, 2), want);
            }
        }

        // Dropping the zero test transfers the entry block's PGO count to the comparison block.
        let mut m = parse("func @f(i32) -> i32 export {\nblock0(x: i32):\n  y = iconst.i32 5\n  brif x, block1, block2\nblock1:\n  c = icmp eq x, y\n  brif c, block3, block2\nblock2:\n  k = iconst.i32 7\n  return k\nblock3:\n  return x\n}\n");
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O3, attrs: None };
        let f = m.bodies[0].as_mut().unwrap();
        set_counts(f, 100, &[100, 30, 75, 25]);
        assert!(fold_branches_inner(f, Some(&cx), false));
        assert_eq!(f.pgo_block_counts, vec![100, 100, 75, 25], "{f}");
    }

    #[test]
    fn zero_test_stays_for_moved_nonnull_across_pipeline() {
        const GUARDED_LOOP: &str = "\
func @f(i32, i32, i32, i32) -> i32 export {\n\
block0(x: i32, h: i32, w: i32, t: i32):\n  zero = iconst.i32 0\n  jump block1(zero, zero)\n\
block1(i: i32, n: i32):\n  k = TRIPS\n  c = icmp ult i, k\n  brif c, block2, block7\n\
block2:\n  brif x, block3, block5\n\
block3:\n  y = nonnull.i32 h\n  e = icmp eq x, y\n  brif e, block4, block5\n\
block4:\n  one = iconst.i32 1\n  a = iadd n, one\n  jump block6(a)\n\
block5:\n  ten = iconst.i32 10\n  b = iadd n, ten\n  jump block6(b)\n\
block6(m: i32):\n  s = iconst.i32 1\n  i2 = iadd i, s\n  jump block1(i2, m)\n\
block7:\n  EXIT\n}\n";

        for trips in [1u128, 3] {
            let src = GUARDED_LOOP.replace("TRIPS", &format!("iconst.i32 {trips}")).replace("EXIT", "return n");
            defined_with_a_zero_handle(&src, &["licm", "unroll"], &[0, 0, 0, 0], Some(10 * trips));
        }
        let exit = "brif w, block8, block10\nblock8:\n  y2 = nonnull.i32 h\n  e2 = icmp eq w, y2\n  brif e2, block9, block10\nblock9:\n  k9 = iconst.i32 1000\n  return k9\nblock10:\n  return n";
        defined_with_a_zero_handle(&GUARDED_LOOP.replace("TRIPS", "bor t, zero").replace("EXIT", exit), &["licm", "cse", "cfg_simplify"], &[0, 0, 0, 2], Some(20));

        // Hoisted over a call that may trap.
        let over_call = "\
func @chk(i32) local noinline {\nblock0(v: i32):\n  brif v, block1, block2\nblock1:\n  return\nblock2:\n  trap 7\n}\n\
func @f(i32, i32) -> i32 export {\nblock0(x: i32, h: i32):\n  brif x, block1, block3\n\
block1:\n  y = nonnull.i32 h\n  e = icmp eq x, y\n  brif e, block2, block3\nblock2:\n  k = iconst.i32 1000\n  return k\n\
block3:\n  call @chk(h)\n  y2 = nonnull.i32 h\n  k3 = iconst.i32 3\n  r = imul y2, k3\n  return r\n}\n";
        defined_with_a_zero_handle(over_call, &["hoist", "cfg_simplify"], &[0, 5], Some(15));
        defined_with_a_zero_handle(over_call, &["hoist", "cfg_simplify"], &[0, 0], None);

        // Moved by a range-check merge in `jump_thread` + `cse`.
        let range_merge = "\
decl @tick(i32) import\nfunc @f(i32, i32, i32) -> i32 export {\n\
block0(x: i32, h: i32, w: i32):\n  z = iconst.i32 0\n  a = icmp sge w, z\n  brif a, block1, block3\n\
block1:\n  y = nonnull.i32 h\n  m = iconst.i32 255\n  b = band y, m\n  c = icmp slt w, b\n  brif c, block2, block3\nblock2:\n  k = iconst.i32 500\n  return k\n\
block3:\n  call @tick(x)\n  brif x, block4, block6\n\
block4:\n  y2 = nonnull.i32 h\n  e = icmp eq x, y2\n  brif e, block5, block6\nblock5:\n  k5 = iconst.i32 1000\n  return k5\nblock6:\n  k6 = iconst.i32 6\n  return k6\n}\n";
        defined_with_a_zero_handle(range_merge, &["jump_thread", "cse", "cfg_simplify"], &[0, 0, 0xffff_ffff], Some(6));
    }

    #[test]
    fn shared_return_keeps_frame_teardown_and_exposes_direct_and_indirect_tail_calls() {
        let make_mod = |frame, cases| {
            let (slot, setup, val) = if frame { ("ss0 = slot 8 align 8", "slot = stack_addr ss0\n  store x, slot", "load.i64 slot") } else { ("", "", "imul x, tag") };
            parse(&format!(
                "func @callee(i64) -> i64 local {{\nblock0(x: i64):\n  return x\n}}\n\
func @f(i64, i64) -> i64 export {{\n  {slot}\nblock0(tag: i64, x: i64):\n  {setup}\n  switch tag, block1 [{cases}]\n\
block1:\n  a = {val}\n  jump block5(a)\nblock2:\n  b = iadd x, tag\n  jump block5(b)\n\
block3:\n  c = isub x, tag\n  jump block5(c)\nblock4:\n  d = call @callee(x)\n  jump block5(d)\nblock5(v: i64):\n  return v\n}}\n"
            ))
        };
        let cases = "1: block2, 2: block3, 3: block4";
        let orig = make_mod(true, cases);
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let blocks = f.layout.clone();
        assert!(simplify(f));
        for &b in &blocks[1..4] {
            assert!(matches!(*f.inst(f.terminator(b).unwrap()), InstData::Jump { dest } if dest.block == blocks[5]));
        }
        let &[call, ret] = f.block_insts(blocks[4]) else { panic!("call should return directly") };
        assert!(f.inst(call).is_call() && matches!(f.inst(ret), InstData::Return { args } if f.list(*args) == [f.first_result(call)]));
        verify_module(&m).unwrap();
        interp_check_i64(&orig, &m, "f", &[&[0, 9], &[1, 9], &[2, 9], &[3, 9], &[4, 9]]);

        // Without stack slots or with only 2-way exit, arms still get local returns.
        for (frame, c) in [(false, cases), (true, "1: block2")] {
            let mut m = make_mod(frame, c);
            let f = m.bodies[id.index()].as_mut().unwrap();
            let arm = f.layout[2];
            simplify(f);
            assert!(matches!(f.inst(f.terminator(arm).unwrap()), InstData::Return { .. }));
            verify_module(&m).unwrap();
        }

        // Indirect tail call through `nonnull` still gets a direct return.
        let mut m = parse(
            "func @f(i64, i64, i64) -> i8 export {\n  ss0 = slot 8 align 8\n  sig0 = (i64) -> i8\n\
block0(tag: i64, fp: i64, x: i64):\n  slot = stack_addr ss0\n  store x, slot\n  switch tag, block1 [1: block2, 2: block3, 3: block4]\n\
block1:\n  a = iconst.i8 1\n  jump block5(a)\nblock2:\n  b = iconst.i8 2\n  jump block5(b)\n\
block3:\n  c = iconst.i8 3\n  jump block5(c)\nblock4:\n  d = call_indirect sig0, fp(x)\n  e = nonnull.i8 d\n  jump block5(e)\nblock5(v: i8):\n  return v\n}\n",
        );
        let f = m.bodies[0].as_mut().unwrap();
        let blocks = f.layout.clone();
        assert!(simplify(f));
        let &[call, nn, ret] = f.block_insts(blocks[4]) else { panic!("indirect call + nonnull should return directly") };
        assert!(matches!(f.inst(call), InstData::CallIndirect { .. }) && matches!(f.inst(nn), InstData::Unary { op: UnaryOp::NonNull, .. }));
        assert!(matches!(f.inst(ret), InstData::Return { args } if f.list(*args) == [f.first_result(nn)]));
        verify_module(&m).unwrap();
    }

    #[test]
    fn small_switch_covered_default_and_u8_absorption() {
        let check_switch = |ty: Type, cases: &str, expected: &str, inputs: &[u64]| {
            let orig = parse(&format!("func @f({ty}, i64, i64) -> i64 export {{\nblock0(tag: {ty}, yes: i64, no: i64):\n  switch tag, block1(no) [{cases}]\nblock1(result: i64):\n  return result\n}}\n"));
            let mut m = orig.clone();
            fold_branches(m.bodies[0].as_mut().unwrap());
            let out = text(&m, "f");
            assert!(out.contains(expected) && out.contains("switch ") == (expected == "switch "), "{cases}\n{out}");
            assert!(!fold_branches(m.bodies[0].as_mut().unwrap()), "{out}");
            verify_module(&m).unwrap();
            let vals: Vec<Vec<Val>> = inputs.iter().map(|&n| vec![Val::new(ty, n as u128), Val::i64(37), Val::i64(-5)]).collect();
            interp_check(&orig, &m, "f", &vals);
        };
        let bytes: Vec<u64> = (0..=255).collect();
        for (cases, exp) in [
            ("1: block1(yes), 0: block1(yes)", "icmp ule"),
            ("42: block1(yes), 40: block1(yes), 41: block1(yes)", "isub "),
            ("254: block1(yes), 255: block1(yes)", "icmp uge"),
            ("97: block1(yes), 65: block1(yes)", "band "),
            ("0: block1(yes), 9: block1(yes)", "switch "),
            ("1: block1(yes), 3: block1(yes), 3: block1(yes)", "switch "),
            ("1: block1(no), 1: block1(yes), 2: block1(yes), 3: block1(yes)", "icmp ule"),
        ] {
            check_switch(Type::I8, cases, exp, &bytes);
        }
        check_switch(Type::I64, "0: block1(tag), 1: block1(yes)", "switch ", &[0, 1, 2]);
        check_switch(Type::I64, "9223372036854775809: block1(yes), 1: block1(yes)", "band ", &[0, 1, 2, 1 << 63, (1 << 63) + 1, u64::MAX]);
        check_switch(Type::I64, "18446744073709551615: block1(yes), 18446744073709551614: block1(yes)", "icmp uge", &[0, u64::MAX - 2, u64::MAX - 1, u64::MAX]);

        // Covered selector drops dead default panic.
        let four = "0: block1, 1: block2, 2: block3, 3: block2";
        let eight = format!("{four}, 4: block1, 5: block1, 6: block3, 7: block1");
        let xs: Vec<Vec<Val>> = (0..16i64).map(|x| vec![Val::i64(x)]).collect();
        for (mask, cases, dropped) in [(3, four, true), (7, four, false), (7, eight.as_str(), true), (1, "0: block2, 1: block2", true)] {
            let orig = parse(&format!(
                "decl @panic() import noreturn\nfunc @f(i64) -> i64 export {{\nblock0(x: i64):\n  k = iconst.i64 {mask}\n  m = band x, k\n  switch m, block9 [{cases}]\n\
block1:\n  a = iconst.i64 10\n  return a\nblock2:\n  b = iconst.i64 20\n  return b\nblock3:\n  c = iconst.i64 30\n  return c\nblock9:\n  call @panic()\n  trap 1\n}}\n"
            ));
            let mut m = orig.clone();
            let id = m.decls.func_by_name("f").unwrap();
            simplify(m.bodies[id.index()].as_mut().unwrap());
            let out = text(&m, "f");
            verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{out}"));
            assert_eq!(!out.contains("@panic"), dropped, "mask {mask} [{cases}]\n{out}");
            interp_check(&orig, &m, "f", &xs);
        }

        // Dense i8 switch absorbs a pure range brif chain on its default.
        let orig = parse(
            "func @dispatch(i8) -> i64 export {\nblock0(x: i8):\n  switch x, block_def [0: block1, 1: block2, 2: block1, 3: block2, 4: block1, 5: block2, 6: block1, 7: block2, 8: block1]\n\
block_def:\n  lo = iconst.i8 32\n  d = isub x, lo\n  hi = iconst.i8 10\n  in_r = icmp ule d, hi\n  brif in_r, block3, block4\n\
block1:\n  r1 = iconst.i64 1\n  return r1\nblock2:\n  r2 = iconst.i64 2\n  return r2\nblock3:\n  r3 = iconst.i64 3\n  return r3\nblock4:\n  r4 = iconst.i64 4\n  return r4\n}\n",
        );
        let mut m = orig.clone();
        simplify(m.bodies[0].as_mut().unwrap());
        verify_module(&m).unwrap();
        assert!(body(&m, "dispatch").switches[0].cases.len() >= 20);
        let i8_all: Vec<Vec<Val>> = (0u8..=255).map(|x| vec![Val::i8(x as i8)]).collect();
        interp_check(&orig, &m, "dispatch", &i8_all);
    }

    #[test]
    fn equal_arms_range_fold_escape_guard_and_pgo() {
        const UPCAST: &str = "\
func @f(i8, i64) -> i64 export {\nblock0(tag: i8, idx: i64):\n  switch tag, DEFAULT [0: block4, 1: block4, 2: block1, 3: block2, 4: block3, 5: block4, 6: block4]\n\
block1:\n  k1 = iconst.i64 70373039144984\n  a1 = iadd idx, k1\n  jump block5(a1)\n\
block2:\n  k2 = iconst.i64 70373039144984\n  a2 = iadd idx, k2\n  jump block5(a2)\n\
block3:\n  k3 = iconst.i64 70373039144984\n  a3 = iadd idx, k3\n  jump block5(a3)\n\
block4:\n  z = iconst.i64 0\n  jump block5(z)\nblock5(r: i64):\n  return r\nblock9: cold\n  trap 1\n}\n";

        for (def, traps, max_in) in [("block4", false, 255u64), ("block9", true, 6)] {
            let orig = parse(&UPCAST.replace("DEFAULT", def));
            let mut m = orig.clone();
            let f = m.bodies[0].as_mut().unwrap();
            let mut rounds = 0;
            while fold_branches_inner(f, None, traps) {
                rounds += 1;
                assert!(rounds < 4);
            }
            let out = text(&m, "f");
            assert!(out.contains("icmp ule") && !out.contains("switch "), "{out}");
            verify_module(&m).unwrap();
            let vals: Vec<Vec<Val>> = (0..=max_in).map(|n| vec![Val::new(Type::I8, n as u128), Val::i64(37)]).collect();
            interp_check(&orig, &m, "f", &vals);
        }

        // PGO count transfer, cold-mark separation, and multi-pred preservation.
        let base = UPCAST.replace("DEFAULT", "block4");
        for (src, cold, want, keep_b2) in [
            (base.clone(), &[][..], [100, 60, 0, 0, 40], false),
            (base.clone(), &[2][..], [100, 40, 20, 0, 40], true),
            (base.replace("block9: cold", "block6:\n  jump block2\nblock9: cold"), &[][..], [100, 40, 20, 0, 40], true),
        ] {
            let mut m = parse(&src);
            let f = m.bodies[0].as_mut().unwrap();
            set_counts(f, 100, &[100, 30, 20, 10, 40, 100]);
            for &c in cold {
                f.blocks[f.layout[c].index()].cold = true;
            }
            while fold_branches_inner(f, None, false) {}
            verify_module(&m).unwrap();
            let out = text(&m, "f");
            let f = body(&m, "f");
            let counts: Vec<u64> = f.layout[..5].iter().map(|b| f.pgo_block_counts[b.index()]).collect();
            assert_eq!(counts, want, "{out}");
            assert!(!keep_b2 || out.contains("block2"), "{out}");
        }

        // Arms whose defined value escapes outside the block must stay apart.
        const RESTART: &str = "\
func @f(i64, i64) -> i64 export {\n  ss0 = slot 8 align 8\n\
block0(restart: i64, stop: i64):\n  p = stack_addr ss0\n  one = iconst.i64 1\n  store one, p\n  jump block1\n\
block1:\n  first = load.i64 p\n  jump block3\nblock2:\n  again = load.i64 p\n  jump block3\n\
block3:\n  old = load.i64 p\n  three = iconst.i64 3\n  t = imul old, three\n  store t, p\n  done = icmp uge old, stop\n  brif done, block5, block4\n\
block4:\n  r = icmp eq old, restart\n  brif r, THEN, ELSE\nblock5:\n  return first\n}\n";
        for (then_b, else_b) in [("block1", "block2"), ("block2", "block1")] {
            let orig = parse(&RESTART.replace("THEN", then_b).replace("ELSE", else_b));
            let mut m = orig.clone();
            let f = m.bodies[0].as_mut().unwrap();
            while fold_branches_inner(f, None, false) {}
            assert!(matches!(f.inst(f.terminator(f.layout[4]).unwrap()), InstData::Brif { .. }));
            interp_check_i64(&orig, &m, "f", &[&[3, 27], &[1, 9], &[9, 81], &[0, 5]]);
        }
    }

    #[test]
    fn pgo_thread_and_merge_exit_duplication_and_forwarders() {
        let unk = crate::pgo::PGO_COUNT_UNKNOWN;
        let shared = "func @f(i32, i32, i64) export {\nblock0(c1: i32, c2: i32, p: i64):\n  brif c1, block1, block3\nblock1:\n  brif c2, block2, block4\nblock2:\n  v1 = iconst.i32 7\n  store volatile v1, p\n  jump block3\nblock4:\n  v2 = iconst.i32 8\n  store volatile v2, p\n  jump block3\nblock3:\n  EXIT\n}\n";
        for exit in ["return", "trap 1"] {
            for (init, exp) in [
                ([100, 95, 90, 5, 100], Some(5)),
                ([100, 95, 90, 5, 95], Some(0)),
                ([100, 95, 90, 5, 89], Some(unk)),
                ([100, 95, unk, 5, 100], Some(unk)),
                ([100, 95, 90, 5, unk], Some(unk)),
                ([0; 5], None),
            ] {
                let (m, blocks) = run_tm(&shared.replace("EXIT", exit), exp.map(|_| &init[..]));
                let f = body(&m, "f");
                for idx in [2, 3] {
                    assert!(matches!(f.inst(f.terminator(blocks[idx]).unwrap()), InstData::Return { .. } | InstData::Trap { .. }));
                }
                assert_eq!(f.pgo_block_counts.get(blocks[4].index()).copied(), exp);
            }
        }

        // Bypassed dead forwarder does not subtract profile flow twice.
        let (m, blocks) = run_tm(
            "func @f(i32, i32, i64) export {\nblock0(c1: i32, c2: i32, p: i64):\n  brif c1, block1, block2\nblock1:\n  jump block3\nblock2:\n  brif c2, block3, block4\nblock4:\n  v1 = iconst.i32 7\n  store volatile v1, p\n  jump block3\nblock3:\n  return\n}\n",
            Some(&[100, 60, 40, 5, 100]),
        );
        assert_eq!(body(&m, "f").pgo_block_counts[blocks[4].index()], 95);

        // Bypassed forwarder preserves known 0 count across `repair_block_counts`.
        let mut chain = String::from("func @f(i32, i32) export {\nblock0(c1: i32, c2: i32):\n  brif c1, block1, block12\n");
        for i in 1..=10 {
            chain.push_str(&format!("block{i}:\n  jump block{}\n", i + 1));
        }
        chain.push_str("block12:\n  brif c2, block10, block11\nblock11:\n  return\n}\n");
        for (fc, exp) in [(0, 0), (60, unk), (unk, unk)] {
            let mut m = parse(&chain);
            let f = m.bodies[0].as_mut().unwrap();
            let blocks = f.layout.clone();
            f.pgo_entry_count = Some(100);
            f.pgo_block_counts = vec![fc; f.blocks.len()];
            f.pgo_block_counts[blocks[0].index()] = 100;
            f.pgo_block_counts[blocks[11].index()] = if fc == 60 { 40 } else { 100 };
            f.pgo_block_counts[blocks[12].index()] = 100;
            let rem = blocks[10];
            let mut bloom = 0;
            assert!(thread_and_merge(f, &mut bloom));
            assert!(f.layout.contains(&rem) && forge_ir::analysis::Cfg::compute(f).preds(rem).contains(&blocks[0]));
            assert_eq!(f.pgo_block_counts[rem.index()], exp);
            if fc == 0 {
                assert_eq!(f.pgo_block_counts[blocks[12].index()], 100);
                crate::pgo::repair_block_counts(f);
                assert_eq!((f.pgo_block_counts[rem.index()], f.pgo_block_counts[blocks[12].index()]), (0, 100));
            }
            verify_module(&m).unwrap();
        }

        // Duplicated hot return keeps fallthrough layout order.
        let (mut m, blocks) = run_tm(
            "func @f(i32, i64) export {\nblock0(c: i32, p: i64):\n  brif c, block2, block1\nblock1:\n  v1 = iconst.i32 7\n  store volatile v1, p\n  jump block2\nblock2:\n  return\n}\n",
            Some(&[1000, 999, 1000]),
        );
        let decls = m.decls.clone();
        let f = m.bodies[0].as_mut().unwrap();
        assert_eq!(f.pgo_block_counts[blocks[2].index()], 1);
        crate::layout::layout(f, Some(&decls));
        assert_eq!(f.emit_order, blocks);
    }

    #[test]
    fn splits_packed_i64_params_ptr32_and_64bit() {
        let check = |src: &str, ptr32: bool, forbidden: &[&str], pairs: &[(i32, i32)]| {
            let orig = parse(src);
            let mut m = orig.clone();
            m.decls.ptr_32 = ptr32;
            let f = m.bodies[0].as_mut().unwrap();
            f.ptr_32 = ptr32;
            assert!(simplify(f) && crate::dce::dce(f));
            let out = text(&m, "f");
            verify_module(&m).unwrap();
            for pat in forbidden {
                assert!(!out.contains(pat), "unexpected `{pat}`:\n{out}");
            }
            let vals: Vec<Vec<Val>> = pairs.iter().map(|&(a, b)| vec![Val::i32(a), Val::i32(b)]).collect();
            interp_check(&orig, &m, "f", &vals);
        };
        check(
            "func @f(i32, i32) -> i32 export {\n\
block0(p0: i32, n0: i32):\n  c32 = iconst.i64 32\n  c8 = iconst.i32 8\n  lo0 = uext.i64 p0\n  hi0 = uext.i64 n0\n  sh0 = ishl hi0, c32\n  pk0 = bor lo0, sh0\n  jump block1(pk0)\n\
block1(pk: i64):\n  sh = ushr pk, c32\n  rem = trunc.i32 sh\n  ok = icmp uge rem, c8\n  brif ok, block2, block3\n\
block2:\n  ptr = trunc.i32 pk\n  ptr1 = iadd ptr, c8\n  rem1 = isub rem, c8\n  lo1 = uext.i64 ptr1\n  hi1 = uext.i64 rem1\n  sh1 = ishl hi1, c32\n  pk1 = bor lo1, sh1\n  jump block1(pk1)\n\
block3:\n  res = trunc.i32 pk\n  return res\n}\n",
            true,
            &["ishl", "ushr"],
            &[(100, 0), (100, 7), (100, 8), (100, 25)],
        );
        check(
            "func @f(i32, i32) -> i32 export {\n\
block0(lo0: i32, hi0: i32):\n  c32 = iconst.i64 32\n  c1 = iconst.i32 1\n  himask = iconst.i64 18446744069414584320\n  a0 = uext.i64 lo0\n  b0 = uext.i64 hi0\n  sh0 = ishl b0, c32\n  pk0 = bor a0, sh0\n  jump block1(pk0)\n\
block1(pk: i64):\n  lo = trunc.i32 pk\n  sh = ushr pk, c32\n  hi = trunc.i32 sh\n  go = icmp ult lo, hi\n  brif go, block2, block3\n\
block2:\n  lo1 = iadd lo, c1\n  lo1w = uext.i64 lo1\n  keephi = band pk, himask\n  pk1 = bor keephi, lo1w\n  jump block1(pk1)\n\
block3:\n  res = iadd lo, hi\n  return res\n}\n",
            false,
            &["ishl", "ushr", "band"],
            &[(0, 0), (0, 5), (3, 7), (10, 4)],
        );
    }
}
