//! Equality propagation: below a branch that proves `x == C`, uses of `x`
//! become the constant `C`. Below a branch that proves two non-constant
//! values equal, selected comparisons and switches can use either value.
//!
//! ```text
//! b:  c = icmp ne len, 8              b:  c = icmp ne len, 8
//!     brif c, no, yes                     brif c, no, yes
//! yes: r = call memcmp(p, q, len)    yes: k = iconst 8
//!                                         r = call memcmp(p, q, k)
//! ```
//! This is the shape of slice/str equality (`len` check, then a compare of
//! `size_of_val(self)` bytes): with a constant length, instcombine expands
//! the `memcmp`. Equality facts come from `brif` on `icmp eq/ne x, C`, from
//! `brif` on equality of two non-constant values, and from
//! `switch` cases; the proven edge's target must have that branch as its
//! only predecessor, and only blocks it dominates are rewritten.
//!
//! A bound does a little of the same: below a branch that proves `x` small
//! enough for `x * C` not to wrap around, the product is zero exactly when
//! `x` is, and its tests against zero become tests of `x`. An allocation of
//! `n` elements is checked that way: with one value tested both for the
//! bytes and for the count, `jump_thread` tells the empty case apart once.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let a = niche_eq_run(f) | niche_switch_run(f) | value_eq_run(f) | eq_run(f, cx);
    let b = neq_switch_run(f);
    ult_run(f) | product_run(f) | a | b
}

/// `v` as a product `x * C` or `x << C` with `C` not zero: `x`, and the
/// largest `x` it does not wrap around for.
fn product(f: &Function, v: Value) -> Option<(Value, u128)> {
    let v = f.resolve(v);
    let ValueDef::Result(i, 0) = f.value_def(v) else { return None };
    let all = f.value_type(v).is_int().then(|| mask(f.value_type(v), u128::MAX))?;
    let (x, most) = match *f.inst(i) {
        InstData::Binary { op: BinaryOp::Ishl, args: [x, k] } => {
            let (_, k) = iconst_of(f, k).filter(|&(_, k)| k < f.value_type(v).bits() as u128)?;
            (x, all >> k)
        }
        InstData::Binary { op: BinaryOp::Imul, args: [x, c] } | InstData::Overflow { op: OverflowOp::Umul, args: [x, c] } => {
            let (x, c) = if iconst_of(f, c).is_some() { (x, c) } else { (c, x) };
            (x, all.checked_div(iconst_of(f, c)?.1)?)
        }
        _ => return None,
    };
    iconst_of(f, x).is_none().then(|| (f.resolve(x), most))
}

/// What the edges of a branch on `cond` prove about the largest value of an
/// operand: the edge (0 for true), the operand and the bound.
fn upper_bound(f: &Function, cond: Value) -> Option<(usize, Value, u128)> {
    let cond = f.resolve(cond);
    let ValueDef::Result(i, r) = f.value_def(cond) else { return None };
    // `x >> s == 0`
    let shifted = |v: Value| match *f.value_inst_data(v)? {
        InstData::Binary { op: BinaryOp::Ushr, args: [x, s] } => {
            let (_, s) = iconst_of(f, s).filter(|&(_, s)| s < f.value_type(v).bits() as u128)?;
            Some((f.resolve(x), (1u128 << s) - 1))
        }
        _ => None,
    };
    match *f.inst(i) {
        InstData::Overflow { op: OverflowOp::Umul, .. } if r == 1 => {
            let (x, most) = product(f, f.first_result(i))?;
            Some((1, x, most))
        }
        InstData::Icmp { cc, args: [x, y] } => {
            let (cc, x, k) = match (iconst_of(f, x), iconst_of(f, y)) {
                (None, Some((_, k))) => (cc, f.resolve(x), k),
                (Some((_, k)), None) => (cc.swap(), f.resolve(y), k),
                _ => return None,
            };
            match cc {
                IntCC::Ult => Some((0, x, k.checked_sub(1)?)),
                IntCC::Uge => Some((1, x, k.checked_sub(1)?)),
                IntCC::Ule => Some((0, x, k)),
                IntCC::Ugt => Some((1, x, k)),
                IntCC::Eq | IntCC::Ne if k == 0 => shifted(x).map(|(x, most)| (usize::from(cc == IntCC::Ne), x, most)),
                _ => None,
            }
        }
        _ => shifted(cond).map(|(x, most)| (1, x, most)),
    }
}

/// Tests of `x * C` against zero, where `x` is known to be small enough,
/// become tests of `x` (see the module's comment).
fn product_run(f: &mut Function) -> bool {
    /// A test: where, of which product, the operand and its largest value.
    type Test = (Block, Inst, Value, Value, u128);
    // The product an instruction tests against zero.
    let tested = |f: &Function, i: Inst| match *f.inst(i) {
        InstData::Brif { cond, .. } => Some(f.resolve(cond)),
        InstData::Icmp { cc: IntCC::Eq | IntCC::Ne, args: [x, y] } if iconst_of(f, y).is_some_and(|(_, k)| k == 0) => Some(f.resolve(x)),
        _ => None,
    };
    let mut tests: SmallVec<[Test; 4]> = SmallVec::new();
    for (b, i) in f.layout_insts() {
        if let Some(v) = tested(f, i)
            && let Some((x, most)) = product(f, v)
        {
            tests.push((b, i, v, x, most));
        }
    }
    if tests.is_empty() {
        return false;
    }
    let mut facts: SmallVec<[(Block, Value, u128); 4]> = SmallVec::new();
    for &b in &f.layout {
        let Some(term) = f.terminator(b) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { continue };
        if then_dest.block != else_dest.block
            && let Some((e, x, most)) = upper_bound(f, cond)
            && tests.iter().any(|t| t.3 == x)
        {
            facts.push(([then_dest.block, else_dest.block][e], x, most));
        }
    }
    if facts.is_empty() {
        return false;
    }
    let ana = analyses_dom(f);
    facts.retain(|&mut (b, ..)| ana.cfg.preds(b).len() == 1 && ana.dt().is_reachable(b));
    let mut changed = false;
    for (b, i, v, x, most) in tests {
        if facts.iter().any(|&(t, y, bound)| y == x && bound <= most && ana.dt().dominates(t, b)) {
            resolve_args(f, i);
            match &mut f.insts[i.index()] {
                // (The product may be passed on as well.)
                InstData::Brif { cond, .. } => *cond = x,
                InstData::Icmp { args, .. } => args[0] = x,
                _ => unreachable!("a test of {v:?}"),
            }
            changed = true;
        }
    }
    changed
}

/// `x` as `(n - 1) - i` or `n - (i + 1)`: returns `(n, i)`.
fn rev_index(f: &Function, x: Value) -> Option<(Value, Value)> {
    let &InstData::Binary { op: BinaryOp::Isub, args: [a, b] } = f.value_inst_data(x)? else { return None };
    let (a, b) = (f.resolve(a), f.resolve(b));
    // (n - 1) - i
    let minus_one = |v: Value| -> Option<Value> {
        match *f.value_inst_data(v)? {
            InstData::Binary { op: BinaryOp::Iadd, args: [n, k] } if iconst_of(f, k).is_some_and(|(ty, c)| c == mask(ty, u128::MAX)) => Some(f.resolve(n)),
            InstData::Binary { op: BinaryOp::Isub, args: [n, k] } if iconst_of(f, k).is_some_and(|(_, c)| c == 1) => Some(f.resolve(n)),
            _ => None,
        }
    };
    if let Some(n) = minus_one(a) {
        return Some((n, b));
    }
    // n - (i + 1)
    if let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [i, k] }) = f.value_inst_data(b)
        && iconst_of(f, k).is_some_and(|(_, c)| c == 1)
    {
        return Some((a, f.resolve(i)));
    }
    None
}

mod masks;

fn ult_run(f: &mut Function) -> bool {
    masks::run(f) | reversed_indices(f)
}

/// Order facts: below a branch that proves `i ult n` (single-predecessor
/// target, dominated blocks), a bounds check of the reversed index
/// `(n - 1) - i` against `n` is true (`slice::reverse`, `iter().rev()`
/// indexing): `i < n` means `n >= 1` and `n - 1 - i` in `[0, n - 1]`.
fn reversed_indices(f: &mut Function) -> bool {
    // Check branch terminators first (10x fewer than instructions): only a
    // `brif` on an unsigned comparison can produce an `i < n` fact.
    let mut facts: Vec<(Block, Value, Value)> = Vec::new();
    for &b in &f.layout {
        let Some(term) = f.terminator(b) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { continue };
        if then_dest.block == else_dest.block {
            continue;
        }
        let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(cond) else { continue };
        let (x, y) = (f.resolve(x), f.resolve(y));
        let fact = match cc {
            IntCC::Ult => Some((then_dest.block, x, y)),
            IntCC::Ugt => Some((then_dest.block, y, x)),
            IntCC::Uge => Some((else_dest.block, x, y)),
            IntCC::Ule => Some((else_dest.block, y, x)),
            _ => None,
        };
        if let Some(fa) = fact {
            facts.push(fa);
        }
    }
    if facts.is_empty() {
        return false;
    }
    // Only a compare of `(n - 1) - i` or `n - (i + 1)` against `n` can fold.
    // Most functions have none; avoid allocating/walking the dominator tree.
    let has_rev_cmp = f.layout_insts().any(|(_, ins)| {
        let InstData::Icmp { cc, args: [x, y] } = *f.inst(ins) else { return false };
        let (x, y) = (f.resolve(x), f.resolve(y));
        let (lhs, rhs) = match cc {
            IntCC::Ult | IntCC::Uge => (x, y),
            IntCC::Ugt | IntCC::Ule => (y, x),
            _ => return false,
        };
        rev_index(f, lhs).is_some_and(|(n, _)| n == rhs)
    });
    if !has_rev_cmp {
        return false;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    // Blocks where each fact holds.
    let mut holds: Vec<SmallVec<[(Value, Value); 2]>> = vec![SmallVec::new(); f.blocks.len()];
    let mut budget: usize = 100_000;
    for (t, i, n) in facts {
        if cfg.preds(t).len() != 1 || dt.idom(t).is_none() {
            continue;
        }
        let mut stack = vec![t];
        while let Some(b) = stack.pop() {
            budget = budget.saturating_sub(1);
            if budget == 0 {
                break;
            }
            if holds[b.index()].len() < 8 {
                holds[b.index()].push((i, n));
            }
            stack.extend(dt.children[b.index()].iter().copied());
        }
    }
    let mut changed = false;
    for b in f.layout.clone() {
        if holds[b.index()].is_empty() {
            continue;
        }
        let mut idx = 0;
        while idx < f.blocks[b.index()].insts.len() {
            let ins = f.blocks[b.index()].insts[idx];
            idx += 1;
            let InstData::Icmp { cc, args: [x, y] } = *f.inst(ins) else { continue };
            let (x, y) = (f.resolve(x), f.resolve(y));
            // Normalize to `lhs ult rhs` being the in-bounds outcome.
            let (lhs, rhs, want) = match cc {
                IntCC::Ult => (x, y, true),
                IntCC::Ugt => (y, x, true),
                IntCC::Uge => (x, y, false),
                IntCC::Ule => (y, x, false),
                _ => continue,
            };
            let Some((n, i)) = rev_index(f, lhs) else { continue };
            if n != rhs || !holds[b.index()].iter().any(|&(fi, fn_)| fi == i && fn_ == n) {
                continue;
            }
            let r = f.first_result(ins);
            let Some((ci, cv)) = make_const(f, Type::I8, want as u128) else { continue };
            // Replace the compare in place by the constant.
            f.blocks[b.index()].insts[idx - 1] = ci;
            f.replace_uses(r, cv);
            changed = true;
        }
    }
    if changed {
        // The uses of the folded compares (the `brif`s below them).
        f.resolve_all_aliases();
    }
    changed
}

#[derive(Default)]
struct EqScratch {
    uses: Vec<u32>,
    stack: Vec<Block>,
    memo: rustc_hash::FxHashMap<Value, Option<u128>>,
    replacements: rustc_hash::FxHashMap<Value, Value>,
}

thread_local! {
    static EQ_SCRATCH: std::cell::RefCell<EqScratch> = std::cell::RefCell::new(EqScratch::default());
}

fn recycle_scratch(sc: EqScratch) {
    if sc.uses.capacity() <= 1 << 16 && sc.stack.capacity() <= 1 << 16 {
        let _ = EQ_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
}

fn eq_run(f: &mut Function, _cx: &PassCtx) -> bool {
    let mut counts = Vec::<u8>::new();
    // (target block, value, optional brif cond, type, constant bits)
    let mut facts: Vec<(Block, Value, Option<Value>, Type, u128)> = Vec::new();
    for &b in &f.layout {
        let Some(term) = f.terminator(b) else { continue };
        match *f.inst(term) {
            InstData::Brif { cond, then_dest, else_dest } => {
                let Some(InstData::Icmp { cc: cc @ (IntCC::Eq | IntCC::Ne), args: [x, y] }) = f.value_inst_data(cond).copied() else {
                    continue;
                };
                let (x, k) = match (iconst_of(f, x), iconst_of(f, y)) {
                    (None, Some((_, k))) => (x, k),
                    (Some((_, k)), None) => (y, k),
                    _ => continue,
                };
                let dest = if cc == IntCC::Eq { then_dest } else { else_dest };
                if then_dest.block != else_dest.block {
                    facts.push((dest.block, x, Some(f.resolve(cond)), f.value_type(x), k));
                }
            }
            InstData::Switch { arg, table } => {
                if iconst_of(f, arg).is_some() {
                    continue;
                }
                let sw = &f.switches[table.index()];
                let ty = f.value_type(arg);
                // Count edges, not predecessor blocks. Many keys may
                // select the same block, even with different arguments.
                // Clear only the entries touched by this switch.
                counts.resize(f.blocks.len(), 0);
                for &(_, bc) in &sw.cases {
                    let count = &mut counts[bc.block.index()];
                    *count = count.saturating_add(1);
                }
                for &(k, bc) in &sw.cases {
                    let count = std::mem::take(&mut counts[bc.block.index()]);
                    if count == 1 && bc.block != sw.default.block {
                        facts.push((bc.block, arg, None, ty, mask(ty, k as u128)));
                    }
                }
            }
            _ => {}
        }
    }
    let mut changed = guarded_params(f);
    if facts.is_empty() {
        return changed;
    }
    let mut sc = EQ_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    use_counts_into(f, &mut sc.uses);
    facts.retain(|&(_, x, cond, ..)| {
        let xr = f.resolve(x);
        sc.uses[xr.index()] > 1 || cond.is_some_and(|c| sc.uses[c.index()] > 1)
    });
    if facts.is_empty() {
        recycle_scratch(sc);
        return changed;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let mut budget: usize = 200_000;
    for (target, x, _cond, ty, k) in facts {
        if cfg.preds(target).len() != 1 || dt.idom(target).is_none() {
            continue;
        }
        let x = f.resolve(x);
        if const_data(ty, k).is_none() {
            continue;
        }
        sc.memo.clear();
        sc.memo.insert(x, Some(k));
        let mut base_const: Option<(Inst, Value)> = None;
        let mut constants: SmallVec<[Inst; 4]> = SmallVec::new();
        sc.replacements.clear();
        let mut eval_budget = 4096;
        let mut used = false;
        sc.stack.clear();
        sc.stack.push(target);
        while let Some(b) = sc.stack.pop() {
            for idx in 0..f.blocks[b.index()].insts.len() {
                let i = f.blocks[b.index()].insts[idx];
                budget = budget.saturating_sub(1);
                if matches!(
                    f.inst(i),
                    InstData::Iconst { .. }
                        | InstData::Fconst { .. }
                        | InstData::Vconst { .. }
                        | InstData::StackAddr { .. }
                        | InstData::SymbolAddr { .. }
                        | InstData::TlsAddr { .. }
                        | InstData::Trap { .. }
                        | InstData::LandingPad
                        | InstData::Fence { .. }
                        | InstData::VariadicStart
                        | InstData::ReturnAddress
                ) {
                    continue;
                }
                let mut args: SmallVec<[Value; 4]> = SmallVec::new();
                f.for_each_arg(i, |v| args.push(f.resolve(v)));
                let mut any_match = false;
                for v in args {
                    if v == x {
                        if base_const.is_none() {
                            let (ci, cv) = make_const(f, ty, k).unwrap();
                            constants.push(ci);
                            sc.replacements.insert(x, cv);
                            base_const = Some((ci, cv));
                        }
                        any_match = true;
                        continue;
                    }
                    if !sc.replacements.is_empty() && sc.replacements.contains_key(&v) {
                        any_match = true;
                        continue;
                    }
                    if !f.value_type(v).is_int()
                        || !matches!(
                            f.value_inst_data(v),
                            Some(InstData::Unary { .. } | InstData::Binary { .. } | InstData::Icmp { .. } | InstData::Select { .. })
                        )
                    {
                        continue;
                    }
                    if let Some(bits) = constant_under(f, v, &mut sc.memo, 16, &mut eval_budget)
                        && let Some((inst, value)) = make_const(f, f.value_type(v), bits)
                    {
                        constants.push(inst);
                        sc.replacements.insert(v, value);
                        any_match = true;
                    }
                }
                if any_match {
                    resolve_args(f, i);
                    f.map_args(i, |v| match sc.replacements.get(&v) {
                        Some(&value) => {
                            used = true;
                            value
                        }
                        None => v,
                    });
                }
            }
            sc.stack.extend(dt.children[b.index()].iter().copied());
        }
        if used {
            f.blocks[target.index()].insts.splice(0..0, constants);
            changed = true;
        }
        if budget == 0 {
            break;
        }
    }
    if sc.memo.capacity() > 1024 {
        sc.memo = Default::default();
    }
    if sc.replacements.capacity() > 1024 {
        sc.replacements = Default::default();
    }
    recycle_scratch(sc);
    changed
}

/// A test of a block parameter is redundant if every incoming edge
/// already established that its argument was nonzero. A search loop
/// typically has a guard at entry and one on each child pointer.
fn guarded_params(f: &mut Function) -> bool {
    let mut tests: SmallVec<[_; 4]> = SmallVec::new();
    for &b in &f.layout {
        let Some(i) = f.terminator(b) else { continue };
        if let InstData::Brif { cond, .. } = *f.inst(i)
            && let ValueDef::Param(block, n) = f.value_def(f.resolve(cond))
            && Some(block) != f.entry_block()
        {
            tests.push((i, block, n));
        }
    }
    if tests.is_empty() {
        return false;
    }
    let ana = analyses_dom(f);
    let cfg = &ana.cfg;
    let mut folds: SmallVec<[_; 4]> = SmallVec::new();
    for (i, block, index) in tests {
        let preds = cfg.preds(block);
        if preds.is_empty() || preds.len() > 16 || !ana.dt().is_reachable(block) {
            continue;
        }
        let proven = preds.iter().all(|&p| {
            let Some(t) = f.terminator(p) else {
                return false;
            };
            let argument = |d: BlockCall| f.resolve(f.list(d.args)[usize::from(index)]);
            let constant = |v| iconst_of(f, v).is_some_and(|(_, k)| k != 0);
            match *f.inst(t) {
                InstData::Brif {
                    cond,
                    then_dest,
                    else_dest,
                } => {
                    // Both arms can enter this block with different arguments.
                    [(true, then_dest), (false, else_dest)]
                        .iter()
                        .all(|&(yes, dest)| {
                            if dest.block != block {
                                return true;
                            }
                            let v = argument(dest);
                            constant(v) || guards_nonzero(f, cond, yes, v)
                        })
                }
                InstData::Jump { dest } => {
                    let v = argument(dest);
                    if constant(v) {
                        return true;
                    }
                    // LICM can split the true edge with a preheader.
                    let &[before] = cfg.preds(p) else {
                        return false;
                    };
                    let Some(InstData::Brif {
                        cond,
                        then_dest,
                        else_dest,
                    }) = f.terminator(before).map(|t| f.inst(t))
                    else {
                        return false;
                    };
                    then_dest.block != else_dest.block
                        && ana.dt().idom(p) == Some(before)
                        && guards_nonzero(f, *cond, then_dest.block == p, v)
                }
                _ => false,
            }
        });
        if proven && let InstData::Brif { then_dest, .. } = *f.inst(i) {
            folds.push((i, then_dest));
        }
    }
    if folds.is_empty() {
        return false;
    }
    for (i, dest) in folds {
        f.insts[i.index()] = InstData::Jump { dest };
    }
    pipe_fast_mark_cfg_dirty();
    true
}

fn guards_nonzero(f: &Function, cond: Value, yes: bool, v: Value) -> bool {
    if yes && f.resolve(cond) == v {
        return true;
    }
    let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(f.resolve(cond)) else {
        return false;
    };
    matches!((cc, yes), (IntCC::Ne, true) | (IntCC::Eq, false))
        && ((f.resolve(x) == v && iconst_of(f, y).is_some_and(|(_, k)| k == 0))
            || (f.resolve(y) == v && iconst_of(f, x).is_some_and(|(_, k)| k == 0)))
}

fn value_eq_run(f: &mut Function) -> bool {
    let mut facts = Vec::new();
    for &b in &f.layout {
        let Some(term) = f.terminator(b) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { continue };
        if then_dest.block == else_dest.block { continue; }
        let Some(&InstData::Icmp { cc: cc @ (IntCC::Eq | IntCC::Ne), args: [x, y] }) = f.value_inst_data(cond) else { continue };
        let (x, y) = (f.resolve(x), f.resolve(y));
        if x == y || iconst_of(f, x).is_some() || iconst_of(f, y).is_some() { continue; }
        let target = if cc == IntCC::Eq { then_dest.block } else { else_dest.block };
        let (mut x, mut y) = (x, y);
        loop {
            let (from, to) = if x.index() > y.index() { (x, y) } else { (y, x) };
            if from != to { facts.push((target, from, to)); }
            // Equal injective extensions also prove the narrow operands
            // equal. Match lowering commonly compares extended enum tags
            // but switches on their original byte values.
            match (f.value_inst_data(x), f.value_inst_data(y)) {
                (Some(&InstData::Unary { op: op1 @ (UnaryOp::Uext | UnaryOp::Sext), arg: a, .. }),
                 Some(&InstData::Unary { op: op2, arg: b, .. }))
                    if op1 == op2 && f.value_type(a) == f.value_type(b) => {
                        x = f.resolve(a);
                        y = f.resolve(b);
                    }
                _ => break,
            }
        }
    }
    if facts.is_empty() { return false; }
    let mut sc = EQ_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    use_counts_into(f, &mut sc.uses);
    facts.retain(|&(_, from, _)| sc.uses[from.index()] > 1);
    if facts.is_empty() {
        recycle_scratch(sc);
        return false;
    }
    let ana = analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let mut changed = false;
    let mut budget = 200_000usize;
    'facts: for (target, from, to) in facts {
        if cfg.preds(target).len() != 1 || dt.idom(target).is_none() { continue; }
        sc.stack.clear();
        sc.stack.push(target);
        while let Some(b) = sc.stack.pop() {
            for idx in 0..f.blocks[b.index()].insts.len() {
                if budget == 0 { break 'facts; }
                budget -= 1;
                let i = f.blocks[b.index()].insts[idx];
                let has_from = match *f.inst(i) {
                    InstData::Binary { op: BinaryOp::Bxor | BinaryOp::Isub, args: [a, b] } => {
                        let (ra, rb) = (f.resolve(a), f.resolve(b));
                        (ra == from && rb == to) || (ra == to && rb == from)
                    }
                    InstData::Icmp { args: [a, b], .. } => f.resolve(a) == from || f.resolve(b) == from,
                    InstData::Switch { arg, .. } => f.resolve(arg) == from,
                    _ => false,
                };
                if has_from {
                    resolve_args(f, i);
                    f.map_args(i, |v| if v == from { changed = true; to } else { v });
                }
            }
            sc.stack.extend(dt.children[b.index()].iter().copied());
        }
    }
    recycle_scratch(sc);
    changed
}

fn constant_under(f: &Function, v: Value, memo: &mut rustc_hash::FxHashMap<Value, Option<u128>>, depth: u32, budget: &mut usize) -> Option<u128> {
    let v = f.resolve(v);
    if let Some(&value) = memo.get(&v) { return value; }
    if let Some((_, k)) = iconst_of(f, v) { return Some(k); }
    if depth == 0 || *budget == 0 || !f.value_type(v).is_int() { return None; }
    *budget -= 1;
    let value = (|| {
        let data = *f.value_inst_data(v)?;
        if !data.is_pure() { return None; }
        let mut get = |a| constant_under(f, a, memo, depth - 1, budget);
        match data {
            InstData::Unary { op, ty, arg } => crate::fold::unary(op, f.value_type(arg), ty, get(arg)?),
            InstData::Binary { op, args: [a, b] } => crate::fold::binary(op, f.value_type(v), get(a)?, get(b)?),
            InstData::Icmp { cc, args: [a, b] } => Some(crate::fold::icmp(cc, f.value_type(a), get(a)?, get(b)?) as u128),
            InstData::Select { cond, args: [a, b] } => { let c = get(cond)?; get(if c != 0 { a } else { b }) },
            _ => None,
        }
    })();
    memo.insert(v, value);
    value
}

/// A niche decoder maps one interval injectively and everything else to
/// one tag. If equality of that tag is followed by equality of the raw
/// values on the collapsed arm, comparing the raw values first is enough.
#[derive(Clone, Copy)]
struct NicheTag {
    raw: Value,
    relative: Value,
    guard: Value,
    offset: u128,
    max: u128,
    delta: u128,
    fallback: u128,
}

fn niche_tag(f: &Function, value: Value, distinct: bool) -> Option<NicheTag> {
    let InstData::Select { cond, args: [tagged, other] } = *f.value_inst_data(f.resolve(value))? else { return None };
    let fallback = iconst_of(f, other)?.1;
    let (relative, limit) = match *f.value_inst_data(cond)? {
        InstData::Icmp { cc: IntCC::Ule, args: [v, k] } | InstData::Icmp { cc: IntCC::Uge, args: [k, v] } => (v, k),
        _ => return None,
    };
    let add_const = |a, b| iconst_of(f, b).map(|(_, k)| (a, k)).or_else(|| iconst_of(f, a).map(|(_, k)| (b, k)));
    let max = iconst_of(f, limit)?.1;
    let (tagged, delta) = match *f.value_inst_data(tagged)? {
        InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } => add_const(a, b)?,
        _ => (tagged, 0),
    };
    let tagged = match f.value_inst_data(tagged) {
        Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) => arg,
        _ => tagged,
    };
    if f.resolve(tagged) != f.resolve(relative) { return None; }
    let top = max.checked_add(delta)?;
    if top > f.value_type(value).mask() as u128 || (distinct && (delta..=top).contains(&fallback)) { return None; }
    let (raw, offset) = match f.value_inst_data(relative) {
        Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) => add_const(a, b)?,
        _ => (relative, 0),
    };
    Some(NicheTag { raw: f.resolve(raw), relative: f.resolve(relative), guard: f.resolve(cond), offset, max, delta, fallback })
}

fn niche_eq_run(f: &mut Function) -> bool {
    fn eval(f: &Function, v: Value, known: &[(Value, u128)], raw: [Value; 2], depth: u32) -> Option<u128> {
        if depth == 0 { return None; }
        let v = f.resolve(v);
        if let Some(&(_, k)) = known.iter().find(|&&(x, _)| x == v) { return Some(k); }
        if let Some((_, k)) = iconst_of(f, v) { return Some(k); }
        let get = |x| eval(f, x, known, raw, depth - 1);
        match *f.value_inst_data(v)? {
            InstData::Unary { op, ty, arg } => crate::fold::unary(op, f.value_type(arg), ty, get(arg)?),
            InstData::Binary { op, args: [a, b] } => crate::fold::binary(op, f.value_type(v), get(a)?, get(b)?),
            InstData::Icmp { cc, args: [a, b] } => {
                let strip = |mut x| {
                    while let Some(&InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. }) = f.value_inst_data(f.resolve(x)) { x = arg; }
                    f.resolve(x)
                };
                if matches!(cc, IntCC::Eq | IntCC::Ne) && ((strip(a) == raw[0] && strip(b) == raw[1]) || (strip(a) == raw[1] && strip(b) == raw[0])) {
                    // The two casts must have the same extension semantics.
                    if f.value_type(a) == f.value_type(raw[0]) && f.value_type(b) == f.value_type(raw[1]) {
                        return Some(u128::from(cc == IntCC::Ne));
                    }
                    if let (Some(&InstData::Unary { op: ao, .. }), Some(&InstData::Unary { op: bo, .. })) = (f.value_inst_data(a), f.value_inst_data(b))
                        && ao == bo
                    {
                        return Some(u128::from(cc == IntCC::Ne));
                    }
                }
                Some(crate::fold::icmp(cc, f.value_type(a), get(a)?, get(b)?) as u128)
            }
            InstData::Select { cond, args: [a, b] } => get(if get(cond)? != 0 { a } else { b }),
            _ => None,
        }
    }
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let block = f.layout[bi];
        let Some(term) = f.terminator(block) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { continue };
        let Some(&InstData::Icmp { cc: cc @ (IntCC::Eq | IntCC::Ne), args: [a, b] }) = f.value_inst_data(cond) else { continue };
        let (Some(x), Some(y)) = (niche_tag(f, a, true), niche_tag(f, b, true)) else { continue };
        if x.raw == y.raw || f.value_type(x.raw) != f.value_type(y.raw) || f.value_type(a) != f.value_type(b)
            || (x.offset, x.max, x.delta, x.fallback) != (y.offset, y.max, y.delta, y.fallback)
            || f.value_type(x.relative) != f.value_type(y.relative) { continue; }
        let (equal, unequal) = if cc == IntCC::Eq { (then_dest, else_dest) } else { (else_dest, then_dest) };
        if !equal.args.is_empty() || !unequal.args.is_empty() { continue; }
        let known = [(f.resolve(a), x.fallback), (f.resolve(b), y.fallback), (x.guard, 0), (y.guard, 0)];
        let mut at = equal;
        let mut proven = false;
        for _ in 0..8 {
            if at.block == unequal.block && at.args.is_empty() { proven = true; break; }
            if !at.args.is_empty() { break; }
            let Some((&last, body)) = f.block_insts(at.block).split_last() else { break };
            if !body.iter().all(|&i| f.inst(i).is_pure()) { break; }
            at = match *f.inst(last) {
                InstData::Jump { dest } => dest,
                InstData::Brif { cond, then_dest, else_dest } => {
                    let Some(k) = eval(f, cond, &known, [x.raw, y.raw], 12) else { break };
                    if k != 0 { then_dest } else { else_dest }
                }
                InstData::Switch { arg, table } => {
                    let Some(k) = eval(f, arg, &known, [x.raw, y.raw], 12) else { break };
                    let data = &f.switches[table.index()];
                    data.cases.iter().find(|c| c.0 as u128 == k).map_or(data.default, |c| c.1)
                }
                _ => break,
            };
        }
        if proven {
            let (cmp, value) = make1(f, InstData::Icmp { cc, args: [x.raw, y.raw] }, Type::I8);
            let insts = &mut f.blocks[block.index()].insts;
            insts.insert(insts.len() - 1, cmp);
            f.insts[term.index()] = InstData::Brif { cond: value, then_dest, else_dest };
            crate::util::pipe_fast_mark_cfg_dirty();
            changed = true;
        }
    }
    changed
}

fn niche_switch_run(f: &mut Function) -> bool {
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let block = f.layout[bi];
        let Some(term) = f.terminator(block) else { continue };
        let InstData::Switch { arg, table } = *f.inst(term) else { continue };
        let Some(tag) = niche_tag(f, arg, false) else { continue };
        if tag.max > 32 || f.value_type(tag.raw).bits() > 64 { continue; }
        let old = &f.switches[table.index()];
        let dest = |value: u128| old.cases.iter().find(|c| c.0 as u128 == value).map_or(old.default, |c| c.1);
        let default = dest(tag.fallback);
        let mask = f.value_type(tag.raw).mask() as u128;
        let mut cases = Vec::new();
        for relative in 0..=tag.max {
            let target = dest(relative + tag.delta);
            if target != default {
                cases.push(((relative.wrapping_sub(tag.offset) & mask) as u64, target));
            }
        }
        cases.sort_unstable_by_key(|c| c.0);
        let table = f.create_switch(SwitchData { cases, default });
        f.insts[term.index()] = InstData::Switch { arg: tag.raw, table };
        crate::util::pipe_fast_mark_cfg_dirty();
        changed = true;
    }
    changed
}

/// Negative facts from a `switch` default edge with non-empty cases that
/// all target blocks other than the default (`x != c_i` for every case
/// `c_i`) or a `brif` on `icmp eq/ne x, C` prune impossible cases from any
/// dominated `switch` on `x` (e.g. `serde_json::JsonUnexpected::fmt` handling
/// `Unexpected::Float` before delegating to `Unexpected::fmt`).
fn neq_switch_run(f: &mut Function) -> bool {
    if !f.layout.iter().any(|&b| f.terminator(b).is_some_and(|t| matches!(f.inst(t), InstData::Switch { .. }))) {
        return false;
    }
    let mut facts: Vec<(Block, Value, SmallVec<[u64; 8]>)> = Vec::new();
    for &b in &f.layout {
        let Some(term) = f.terminator(b) else { continue };
        match *f.inst(term) {
            InstData::Switch { arg, table } => {
                let x = f.resolve(arg);
                if iconst_of(f, x).is_some() {
                    continue;
                }
                let sw = &f.switches[table.index()];
                let def_blk = sw.default.block;
                if sw.cases.is_empty() || sw.cases.iter().any(|&(_, bc)| bc.block == def_blk) {
                    continue;
                }
                let ty = f.value_type(x);
                // A case key wider than the selector type can never match:
                // masking it would claim the selector cannot be its low bits.
                let vals: SmallVec<[u64; 8]> = sw.cases.iter().map(|&(k, _)| k).filter(|&k| k <= ty.mask()).collect();
                if !vals.is_empty() {
                    facts.push((def_blk, x, vals));
                }
            }
            InstData::Brif { cond, then_dest, else_dest } => {
                if then_dest.block == else_dest.block {
                    continue;
                }
                let Some(&InstData::Icmp { cc: cc @ (IntCC::Eq | IntCC::Ne), args: [a, b_arg] }) = f.value_inst_data(f.resolve(cond)) else {
                    continue;
                };
                let (x, k) = match (iconst_of(f, a), iconst_of(f, b_arg)) {
                    (None, Some((ty, k))) => (f.resolve(a), mask(ty, k) as u64),
                    (Some((ty, k)), None) => (f.resolve(b_arg), mask(ty, k) as u64),
                    _ => continue,
                };
                let ne_dest = if cc == IntCC::Eq { else_dest.block } else { then_dest.block };
                facts.push((ne_dest, x, smallvec::smallvec![k]));
            }
            _ => {}
        }
    }
    if facts.is_empty() {
        return false;
    }
    let mut sc = EQ_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    use_counts_into(f, &mut sc.uses);
    facts.retain(|&(_, x, _)| sc.uses[x.index()] > 1);
    if facts.is_empty() {
        recycle_scratch(sc);
        return false;
    }
    let ana = analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let mut changed = false;
    let mut budget = 100_000usize;
    for (target, x, excluded) in facts {
        if cfg.preds(target).len() != 1 || dt.idom(target).is_none() {
            continue;
        }
        let ty = f.value_type(x);
        sc.stack.clear();
        sc.stack.push(target);
        while let Some(b) = sc.stack.pop() {
            if budget == 0 {
                break;
            }
            budget -= 1;
            if let Some(term) = f.terminator(b)
                && let InstData::Switch { arg, table } = *f.inst(term)
                && f.resolve(arg) == x
            {
                let sw = &f.switches[table.index()];
                if sw.cases.iter().any(|&(k, _)| excluded.contains(&(mask(ty, k as u128) as u64))) {
                    let cases: Vec<_> = sw
                        .cases
                        .iter()
                        .copied()
                        .filter(|&(k, _)| !excluded.contains(&(mask(ty, k as u128) as u64)))
                        .collect();
                    let default = sw.default;
                    if cases.is_empty() {
                        f.insts[term.index()] = InstData::Jump { dest: default };
                    } else {
                        let new_table = f.create_switch(SwitchData { cases, default });
                        f.insts[term.index()] = InstData::Switch { arg, table: new_table };
                    }
                    crate::util::pipe_fast_mark_cfg_dirty();
                    changed = true;
                }
            }
            sc.stack.extend(dt.children[b.index()].iter().copied());
        }
        if budget == 0 {
            break;
        }
    }
    recycle_scratch(sc);
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptLevel;
    use forge_ir::{parse::parse_module, verify::verify_module};

    #[test]
    fn cse_and_eqprop_prune_impossible_switch_cases_through_wide_load_trunc() {
        let mut m = parse_module(r#"
func @f(i64) -> i32 export {
block0(p: i64):
  tag = load.i8 p
  switch tag, block1 [3: block2, 7: block3]
block1:
  word = load.i64 p
  tag2 = trunc.i8 word
  switch tag2, block4 [0: block5, 3: block6, 7: block7]
block2:
  r2 = iconst.i32 20
  return r2
block3:
  r3 = iconst.i32 30
  return r3
block4:
  r4 = iconst.i32 40
  return r4
block5:
  r5 = iconst.i32 50
  return r5
block6:
  r6 = iconst.i32 60
  return r6
block7:
  r7 = iconst.i32 70
  return r7
}
"#).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(crate::cse::run(f, &cx));
        assert!(run(f, &cx));
        assert!(crate::cfg_simplify::run(f, &cx));
        let text = forge_ir::print::function_to_string(f, None);
        verify_module(&m).unwrap();
        assert!(!text.contains("iconst.i32 60"), "dead case 3 arm survived:\n{text}");
        assert!(!text.contains("iconst.i32 70"), "dead case 7 arm survived:\n{text}");
        assert!(text.contains("iconst.i32 50"), "live case 0 arm missing:\n{text}");
    }

    #[test]
    fn switch_default_fact_skips_case_keys_wider_than_the_selector() {
        // A case key of 257 can never match an i8 selector, so the default
        // edge of the first switch proves nothing about `x`: the dominated
        // switch keeps its case 1.
        let mut m = parse_module(r#"
func @f(i8) -> i32 export {
block0(x: i8):
  switch x, block1 [257: block2]
block1:
  switch x, block3 [1: block4, 2: block5]
block2:
  v0 = iconst.i32 20
  return v0
block3:
  v1 = iconst.i32 30
  return v1
block4:
  v2 = iconst.i32 40
  return v2
block5:
  v3 = iconst.i32 50
  return v3
}
"#).unwrap();
        let orig = m.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
        run(m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let text = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(text.contains("[1: block4"), "case 1 was pruned:\n{text}");
        for x in 0..=255u8 {
            let a = forge_interp::run_outcome(&orig, id, &[forge_interp::Val::i8(x as i8)], 1000);
            let b = forge_interp::run_outcome(&m, id, &[forge_interp::Val::i8(x as i8)], 1000);
            forge_interp::check_refines(&a, &b).unwrap_or_else(|e| panic!("x={x}: {e}\n{text}"));
        }
    }
}
