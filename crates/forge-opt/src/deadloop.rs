//! Removal of loops whose work is never used.
//!
//! ```text
//! h(p): x = load p            (no stores, calls, traps)
//!       brif (x == 5), b, exit(a)
//! b:    q = iadd p, 32
//!       jump h(q)             =>   entry edges jump to exit(a)
//! ```
//! A loop qualifies when it has no side effects (only pure instructions and
//! non-volatile loads), none of its values is used outside it, and all its
//! exit edges go to one block with the same arguments (defined outside the
//! loop). Rust has no forward-progress guarantee, so the loop must also
//! provably terminate. Both accepted proofs require an integer header
//! parameter advanced by the same nonzero constant on every back edge and an
//! acyclic body apart from those back edges. A header load through that
//! parameter proves termination: an endless run would read ever further away
//! from any allocation, which is undefined behavior. Alternatively, a test
//! dominating every latch can compare the parameter (or its next value) with
//! a loop-invariant bound: `!=` requires an odd step, ordered tests require a
//! unit step in the appropriate direction, and inclusive tests also require a
//! non-extreme constant bound. Every defined execution therefore leaves the
//! loop through the one exit with the same arguments. (This is syn's `Cursor`
//! walk over `None` groups whose result
//! `peek_keyword` drops; LLVM keeps it: it cannot assume progress for Rust.)

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let bypass = cx.level >= crate::OptLevel::O3 && f.opt_size == OptSize::None && f.pgo_entry_count.is_none();
    let mut changed = false;
    for _ in 0..8 {
        if !remove_one(f, bypass) {
            break;
        }
        changed = true;
        remove_unreachable_blocks(f);
    }
    changed
}

fn strip(f: &Function, v: Value) -> Value {
    let mut v = f.resolve(v);
    while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
        v = f.resolve(arg);
    }
    v
}

/// A lower bound on the number of trailing zero bits of `v` (`bits`, its
/// width, when `v` is known to be zero).
fn known_tz(f: &Function, v: Value, depth: u32) -> u32 {
    let v = strip(f, v);
    let ty = f.value_type(v);
    if !ty.is_int() || ty.bits() > 64 {
        return 0;
    }
    let bits = ty.bits();
    if let Some((_, c)) = iconst_of(f, v) {
        let c = mask(ty, c);
        return if c == 0 { bits } else { c.trailing_zeros().min(bits) };
    }
    if depth == 0 {
        return 0;
    }
    let tz = |x: Value| known_tz(f, x, depth - 1);
    match f.value_inst_data(v) {
        Some(&InstData::Binary { op: BinaryOp::Ishl, args: [x, y] }) => match iconst_of(f, y) {
            Some((_, k)) if k < u128::from(bits) => (tz(x) + k as u32).min(bits),
            _ => 0,
        },
        Some(&InstData::Binary { op: BinaryOp::Imul, args: [x, y] }) => (tz(x) + tz(y)).min(bits),
        Some(&InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Bor | BinaryOp::Bxor, args: [x, y] }) => {
            tz(x).min(tz(y))
        }
        Some(&InstData::Binary { op: BinaryOp::Band, args: [x, y] }) => tz(x).max(tz(y)),
        Some(&InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. }) => {
            let narrow = f.value_type(f.resolve(arg)).bits();
            let t = tz(arg);
            if t >= narrow { bits } else { t }
        }
        _ => 0,
    }
}

/// Appends the terms of `v` as a sum (`iadd` and `isub` trees flattened a
/// few levels deep), each with its sign (`true`: subtracted).
fn sum_terms(f: &Function, v: Value, neg: bool, depth: u32, out: &mut SmallVec<[(bool, Value); 8]>) {
    let v = strip(f, v);
    if depth > 0 && out.len() < 8 {
        match f.value_inst_data(v) {
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                sum_terms(f, x, neg, depth - 1, out);
                sum_terms(f, y, neg, depth - 1, out);
                return;
            }
            Some(&InstData::Binary { op: BinaryOp::Isub, args: [x, y] }) => {
                sum_terms(f, x, neg, depth - 1, out);
                sum_terms(f, y, !neg, depth - 1, out);
                return;
            }
            _ => {}
        }
    }
    out.push((neg, v));
}

/// A lower bound on the trailing zero bits of `a - b` (wrapping): the terms
/// both sides share cancel, `p + 4 * n` minus `p` leaves `4 * n`.
fn diff_tz(f: &Function, a: Value, b: Value) -> u32 {
    let mut terms: SmallVec<[(bool, Value); 8]> = SmallVec::new();
    sum_terms(f, a, false, 4, &mut terms);
    sum_terms(f, b, true, 4, &mut terms);
    let mut i = 0;
    while i < terms.len() {
        let (neg, v) = terms[i];
        if let Some(j) = (i + 1..terms.len()).find(|&j| terms[j] == (!neg, v)) {
            terms.remove(j);
            terms.remove(i);
        } else {
            i += 1;
        }
    }
    let bits = f.value_type(f.resolve(a)).bits();
    terms.iter().map(|&(_, v)| known_tz(f, v, 6)).min().unwrap_or(bits)
}

fn body_is_acyclic(f: &Function, header: Block, blocks: &[Block], in_loop: &BitSet) -> bool {
    if blocks.len() <= 1 {
        return true;
    }
    // Kahn's algorithm on the subgraph induced by `blocks`, excluding edges back to `header`.
    let mut indeg = vec![0u32; f.blocks.len()];
    for &b in blocks {
        let Some(t) = f.terminator(b) else { continue };
        for e in 0..num_edges(f, t) {
            let s = edge(f, t, e).block;
            if s != header && in_loop.contains(s.index()) {
                indeg[s.index()] += 1;
            }
        }
    }
    let mut ready: SmallVec<[Block; 8]> = blocks.iter().copied().filter(|&b| indeg[b.index()] == 0).collect();
    let mut visited = 0usize;
    while let Some(b) = ready.pop() {
        visited += 1;
        let Some(t) = f.terminator(b) else { continue };
        for e in 0..num_edges(f, t) {
            let s = edge(f, t, e).block;
            if s != header && in_loop.contains(s.index()) {
                indeg[s.index()] -= 1;
                if indeg[s.index()] == 0 {
                    ready.push(s);
                }
            }
        }
    }
    visited == blocks.len()
}

fn used_outside(f: &Function, in_loop: &BitSet, def: &BitSet) -> bool {
    for &b in &f.layout {
        if in_loop.contains(b.index()) {
            continue;
        }
        let mut used = false;
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| used |= def.contains(f.resolve(v).index()));
        }
        if used {
            return true;
        }
    }
    false
}

/// An invariant branch at the start of each trip may skip all the work:
/// while i < end { i += 1; if !enabled { continue } ... }. The skipped
/// path terminates even at the unsigned maximum because it steps by one
/// under a strict bound. Put the branch on the incoming edge, without
/// cloning the working path (which may itself contain loops).
fn bypass_idle_trips(
    f: &mut Function,
    h: Block,
    cfg: &forge_ir::analysis::Cfg,
    in_loop: &BitSet,
    def: &BitSet,
) -> Option<()> {
    let &[iv] = f.block_params(h) else { return None };
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(f.terminator(h)?) else { return None };
    let (body, exit, invert) = match (in_loop.contains(then_dest.block.index()), in_loop.contains(else_dest.block.index())) {
        (true, false) => (then_dest.block, else_dest, false),
        (false, true) => (else_dest.block, then_dest, true),
        _ => return None,
    };
    let &InstData::Icmp { cc, args: [a, b] } = f.value_inst_data(f.resolve(cond))? else { return None };
    let cc = if invert { cc.inverse() } else { cc };
    let bound = match cc {
        IntCC::Ult if f.resolve(a) == iv => b,
        IntCC::Ugt if f.resolve(b) == iv => a,
        _ => return None,
    };
    if def.contains(f.resolve(bound).index()) && iconst_of(f, bound).is_none() {
        return None;
    }
    let test = f.terminator(body)?;
    let InstData::Brif { cond: enabled, then_dest, else_dest } = *f.inst(test) else { return None };
    let enabled = f.resolve(enabled);
    if def.contains(enabled.index()) || iconst_of(f, enabled).is_some() {
        return None;
    }
    let (skip, work) = match (then_dest.block == h, else_dest.block == h) {
        (true, false) => (then_dest, else_dest),
        (false, true) => (else_dest, then_dest),
        _ => return None,
    };
    let &[next] = f.list(skip.args) else { return None };
    let &InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = f.value_inst_data(f.resolve(next))? else { return None };
    if ![(x, y), (y, x)].iter().any(|&(v, step)| f.resolve(v) == iv && iconst_of(f, step).is_some_and(|(_, k)| k == 1)) {
        return None;
    }
    for block in [h, body] {
        let (_, prefix) = f.block_insts(block).split_last()?;
        if prefix.iter().any(|&i| !f.inst(i).is_pure() || matches!(f.inst(i), InstData::TlsAddr { .. })) {
            return None;
        }
    }
    let mut entries = cfg.preds(h).iter().copied().filter(|p| !in_loop.contains(p.index()));
    let start = f.terminator(entries.next()?)?;
    let InstData::Jump { dest } = *f.inst(start) else { return None };
    if entries.next().is_some() || f.list(exit.args).iter().any(|&v| def.contains(f.resolve(v).index())) {
        return None;
    }
    // A new edge to the exit cannot satisfy any use of a loop definition.
    if used_outside(f, in_loop, def) {
        return None;
    }
    let args = SmallVec::<[Value; 4]>::from_slice(f.list(exit.args));
    let exit = f.block_call(exit.block, &args);
    let (then_dest, else_dest) = if then_dest.block == h { (exit, dest) } else { (dest, exit) };
    f.insts[start.index()] = InstData::Brif { cond: enabled, then_dest, else_dest };
    f.insts[test.index()] = InstData::Jump { dest: work };
    pipe_fast_mark_cfg_dirty();
    Some(())
}

fn remove_one(f: &mut Function, bypass: bool) -> bool {
    let ana = crate::util::analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    'loops: for l in li.loops.iter().rev() {
        let h = l.header;
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        // Defined in the loop.
        let mut def = BitSet::new(f.values.len());
        for &b in &l.blocks {
            for &p in f.block_params(b) {
                def.insert(p.index());
            }
            for &i in f.block_insts(b) {
                for r in f.inst_results(i) {
                    def.insert(r.index());
                }
            }
        }
        if bypass && bypass_idle_trips(f, h, cfg, &in_loop, &def).is_some() {
            return true;
        }
        // Side effects and exits.
        let mut exit: Option<(Block, SmallVec<[Value; 4]>)> = None;
        for &b in &l.blocks {
            for &i in f.block_insts(b) {
                let d = f.inst(i);
                let ok = match d {
                    InstData::Load { flags, .. } => !flags.contains(MemFlags::VOLATILE),
                    InstData::Trap { .. } => false,
                    InstData::Binary { op: BinaryOp::Udiv | BinaryOp::Sdiv | BinaryOp::Urem | BinaryOp::Srem, args: [_, y] } => {
                        iconst_of(f, *y).is_some_and(|(_, c)| c != 0)
                    }
                    d if d.is_terminator() => true,
                    d => !d.writes_memory() && !d.is_call() && !d.reads_memory(),
                };
                if !ok {
                    continue 'loops;
                }
            }
            let Some(t) = f.terminator(b) else { continue 'loops };
            for e in 0..num_edges(f, t) {
                let bc = edge(f, t, e);
                if in_loop.contains(bc.block.index()) {
                    continue;
                }
                let args: SmallVec<[Value; 4]> = f.list(bc.args).iter().map(|&v| f.resolve(v)).collect();
                if args.iter().any(|a| def.contains(a.index())) {
                    continue 'loops;
                }
                match &exit {
                    None => exit = Some((bc.block, args)),
                    Some((eb, ea)) if *eb == bc.block && *ea == args => {}
                    _ => continue 'loops,
                }
            }
        }
        let Some((eb, eargs)) = exit else { continue };
        // CSE can reuse the step constant or the fixed bound after
        // the loop. Keep these operand-free definitions when bypassing
        // it, without allowing any computed result to escape.
        let mut keep = SmallVec::<[Inst; 4]>::new();
        for &b in &f.layout {
            if in_loop.contains(b.index()) {
                continue;
            }
            let mut used = false;
            for &i in f.block_insts(b) {
                f.for_each_arg(i, |v| {
                    let v = f.resolve(v);
                    if !def.contains(v.index()) {
                        return;
                    }
                    if let Some(k) = f.value_inst(v)
                        && matches!(f.inst(k), InstData::Iconst { .. } | InstData::StackAddr { .. })
                        && keep.len() < 8
                    {
                        if !keep.contains(&k) {
                            keep.push(k);
                        }
                    } else {
                        used = true;
                    }
                });
            }
            if used {
                continue 'loops;
            }
        }
        // Termination: either (a) a header param advanced by a nonzero constant
        // on every back edge and used as a load address in the header, or (b) a
        // counting loop with no inner cycle whose dominating exit test compares
        // a unit/odd-stepped integer header param (or its next value) against a
        // loop-invariant bound such that the test must eventually become false.
        let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(h));
        let mut latches: SmallVec<[Block; 4]> = SmallVec::new();
        for &b in &l.blocks {
            let Some(t) = f.terminator(b) else { continue };
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == h {
                    if !latches.contains(&b) {
                        latches.push(b);
                    }
                    break;
                }
            }
        }
        let step_of = |f: &Function, v: Value, p: Value| -> Option<u128> {
            let a = strip(f, v);
            let ty = f.value_type(p);
            if !ty.is_int() || ty.bits() > 64 {
                return None;
            }
            match *f.value_inst_data(a)? {
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                    let k = if strip(f, x) == p {
                        y
                    } else if strip(f, y) == p {
                        x
                    } else {
                        return None;
                    };
                    let (_, c) = iconst_of(f, k)?;
                    let c = mask(ty, c);
                    (c != 0).then_some(c)
                }
                InstData::Binary { op: BinaryOp::Isub, args: [x, y] } if strip(f, x) == p => {
                    let (_, c) = iconst_of(f, y)?;
                    let c = mask(ty, 0u128.wrapping_sub(c));
                    (c != 0).then_some(c)
                }
                _ => None,
            }
        };
        let progress = !latches.is_empty() && params.iter().enumerate().any(|(pi, &p)| {
            let mut same_step: Option<u128> = None;
            let mut uniform_step = true;
            for &b in &l.blocks {
                let Some(t) = f.terminator(b) else { return false };
                for e in 0..num_edges(f, t) {
                    let bc = edge(f, t, e);
                    if bc.block != h {
                        continue;
                    }
                    let Some(st) = step_of(f, f.list(bc.args)[pi], p) else { return false };
                    match same_step {
                        None => same_step = Some(st),
                        Some(prev) if prev == st => {}
                        Some(_) => uniform_step = false,
                    }
                }
            }
            let (true, Some(step)) = (uniform_step, same_step) else { return false };
            // Check that the loop body (excluding back edges to `h`) is acyclic,
            // so no inner cycle can prevent reaching the exit test on every turn.
            if !body_is_acyclic(f, h, &l.blocks, &in_loop) {
                return false;
            }
            if f.block_insts(h).iter().any(|&i| matches!(*f.inst(i), InstData::Load { addr, .. } if strip(f, addr) == p)) {
                return true;
            }
            let ty = f.value_type(p);
            let umax = mask(ty, u128::MAX);
            let smax = crate::fold::signed_max_bits(ty) as i128;
            let smin = -(smax + 1);
            // What the parameter starts from on each entry edge.
            let mut inits: SmallVec<[Value; 2]> = SmallVec::new();
            for &pred in cfg.preds(h) {
                if in_loop.contains(pred.index()) {
                    continue;
                }
                let Some(t) = f.terminator(pred) else { return false };
                for e in 0..num_edges(f, t) {
                    let bc = edge(f, t, e);
                    if bc.block == h {
                        inits.push(f.resolve(f.list(bc.args)[pi]));
                    }
                }
            }
            // The tested value walks `init + k * step` (or one step ahead):
            // when `bound - init` is a multiple of the power of two in
            // `step`, some `k` makes it equal `bound` (modulo 2^bits), and
            // a power-of-two step reaches it without wrapping past it.
            let meets = |bound: Value, step: u128| {
                let need = step.trailing_zeros();
                !inits.is_empty() && inits.iter().all(|&init| diff_tz(f, bound, init) >= need)
            };
            let down = mask(ty, 0u128.wrapping_sub(step));
            l.blocks.iter().any(|&b| {
                if !latches.iter().all(|&lt| dt.dominates(b, lt)) {
                    return false;
                }
                let Some(t) = f.terminator(b) else { return false };
                let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { return false };
                let then_in = in_loop.contains(then_dest.block.index());
                let else_in = in_loop.contains(else_dest.block.index());
                if then_in == else_in {
                    return false;
                }
                let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(f.resolve(cond)) else {
                    return false;
                };
                let stay_cc = if then_in { cc } else { cc.inverse() };
                let is_iv = |v: Value| {
                    let v = strip(f, v);
                    v == p || step_of(f, v, p) == Some(step)
                };
                // Constants and fixed frame offsets are invariant even
                // before LICM moves their definitions out of the loop.
                let fixed = |v: Value| {
                    let v = f.resolve(v);
                    !def.contains(v.index())
                        || matches!(f.value_inst_data(v), Some(InstData::Iconst { .. } | InstData::StackAddr { .. }))
                };
                let (stay_cc, bound) = if is_iv(x) && fixed(y) {
                    (stay_cc, f.resolve(y))
                } else if is_iv(y) && fixed(x) {
                    (stay_cc.swap(), f.resolve(x))
                } else {
                    return false;
                };
                if f.value_type(bound) != ty {
                    return false;
                }
                match stay_cc {
                    IntCC::Ne => step & 1 == 1 || meets(bound, step),
                    IntCC::Ult | IntCC::Slt => step == 1 || (step.is_power_of_two() && meets(bound, step)),
                    IntCC::Ugt | IntCC::Sgt => step == umax || (down.is_power_of_two() && meets(bound, down)),
                    IntCC::Ule => step == 1 && iconst_of(f, bound).is_some_and(|(_, c)| mask(ty, c) < umax),
                    IntCC::Sle => step == 1 && iconst_of(f, bound).is_some_and(|(_, c)| sext(ty, c) < smax),
                    IntCC::Uge => step == umax && iconst_of(f, bound).is_some_and(|(_, c)| mask(ty, c) > 0),
                    IntCC::Sge => step == umax && iconst_of(f, bound).is_some_and(|(_, c)| sext(ty, c) > smin),
                    IntCC::Eq => false,
                }
            })
        });
        if !progress {
            continue;
        }
        if !keep.is_empty() {
            let Some(parent) = dt.idom(h) else { continue };
            for &b in &l.blocks {
                f.blocks[b.index()].insts.retain(|i| !keep.contains(i));
            }
            f.blocks[parent.index()].insts.splice(..0, keep);
        }
        // Redirect the entry edges to the exit.
        let preds: SmallVec<[Block; 4]> = cfg.preds(h).iter().copied().filter(|p| !in_loop.contains(p.index())).collect();
        for p in preds {
            let Some(t) = f.terminator(p) else { continue };
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == h {
                    let bc = f.block_call(eb, &eargs);
                    *edge_mut(f, t, e) = bc;
                }
            }
        }
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptLevel;
    use forge_ir::{parse::parse_module, verify::verify_module};

    #[test]
    fn skip_only_a_finite_path_without_effects_or_live_results() {
        let src = "func @f(i8, i8) -> i8 export {
  ss0 = slot 1 align 1
block0(n: i8, run: i8):
  base = stack_addr ss0
  z = iconst.i8 0
  one = iconst.i8 1
  store z, base
  jump block1(z)
block1(i: i8):
  more = icmp ugt n, i
  brif more, block2, block4
block2:
  j = iadd one, i
  brif run, block3, block1(j)
block3:
  store volatile j, base
  jump block1(j)
block4:
  out = load.i8 base
  return out
}";
        for (src, skip) in [
            (src.to_owned(), true),
            (src.replace("brif run, block3, block1(j)", "brif run, block1(j), block3"), true),
            (src.replace("icmp ugt n, i", "icmp ult i, n"), true),
            (src.replace("iconst.i8 1", "iconst.i8 2"), false),
            (src.replace("brif run", "brif i"), false),
            (src.replace("icmp ugt", "icmp uge"), false),
            (src.replace("return out", "return i"), false),
            (src.replace("  j = iadd", "  store volatile one, base\n  j = iadd"), false),
        ] {
            let before = parse_module(&src).unwrap();
            let mut after = before.clone();
            let id = after.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &after.decls, level: OptLevel::O3, attrs: None };
            let f = after.bodies[id.index()].as_mut().unwrap();
            assert_eq!(run(f, &cx), skip, "{src}\n{f}");
            verify_module(&after).unwrap();
            if skip {
                for n in [0, 1, 5, 127, 255] {
                    for flag in [0, 1, 7] {
                        let args = [n, flag].map(|v| forge_interp::Val::new(Type::I8, v));
                        forge_interp::check_refines(
                            &forge_interp::run_outcome(&before, id, &args, 10_000),
                            &forge_interp::run_outcome(&after, id, &args, 10_000),
                        ).unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn address_bound_in_the_loop_has_a_fixed_value() {
        let src = r#"
func @walk(i64) -> i64 export {
  ss0 = slot 24 align 8
block0(n: i64):
  first = stack_addr ss0+17
  jump block1(first)
block1(p: i64):
  one = iconst.i64 1
  next = iadd p, one
  end = stack_addr ss0+24
  done = icmp eq next, end
  brif done, block2, block1(next)
block2:
  return n
}
"#;
        for arm in [true, false] {
            for (s, remove) in [
                (src.to_owned(), true),
                (src.replace("return n", "z = iadd n, one\n  return z"), true),
                (src.replace("return n", "z = isub end, first\n  return z"), true),
                (src.replace("iconst.i64 1", "iconst.i64 2"), false),
                (src.replace("stack_addr ss0+24", "iadd p, n"), false),
                (src.replace("return n", "return next"), false),
            ] {
                let mut m = parse_module(&s).unwrap();
                m.decls.aarch64 = arm;
                m.decls.x86_64 = !arm;
                verify_module(&m).unwrap();
                let id = m.decls.func_by_name("walk").unwrap();
                let cx = PassCtx {
                    decls: &m.decls,
                    level: OptLevel::O2,
                    attrs: None,
                };
                let f = m.bodies[id.index()].as_mut().unwrap();
                assert_eq!(run(f, &cx), remove, "{s}");
                assert_eq!(may_have_loops(f), !remove, "{s}");
                verify_module(&m).unwrap();
            }
        }
    }

    #[test]
    fn eliminates_empty_counting_loop_and_keeps_possibly_infinite_ones() {
        // Post-increment `!=` with step +1 (e.g. `drop_glue<Vec<u8>>`).
        let mut m = parse_module(r#"
func @f(i32) -> i32 export {
block0(n: i32):
  z = iconst.i32 0
  one = iconst.i32 1
  c0 = icmp ne z, n
  brif c0, block1(z), block2
block1(i: i32):
  i1 = iadd i, one
  c1 = icmp ne i1, n
  brif c1, block1(i1), block2
block2:
  return n
}
"#).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(run(f, &cx));
        assert!(!may_have_loops(f));
        verify_module(&m).unwrap();

        // Even step `2` with `!=` can skip an odd bound (infinite loop): must NOT remove.
        let mut even = parse_module(r#"
func @g(i32) -> i32 export {
block0(n: i32):
  z = iconst.i32 0
  two = iconst.i32 2
  jump block1(z)
block1(i: i32):
  i1 = iadd i, two
  c1 = icmp ne i1, n
  brif c1, block1(i1), block2
block2:
  return n
}
"#).unwrap();
        let id = even.decls.func_by_name("g").unwrap();
        let cx = PassCtx { decls: &even.decls, level: OptLevel::O2, attrs: None };
        let f = even.bodies[id.index()].as_mut().unwrap();
        assert!(!run(f, &cx));
        assert!(may_have_loops(f));

        // Dynamic `ule` can be infinite when `n == u32::MAX`: must NOT remove.
        let mut ule = parse_module(r#"
func @h(i32) -> i32 export {
block0(n: i32):
  z = iconst.i32 0
  one = iconst.i32 1
  jump block1(z)
block1(i: i32):
  i1 = iadd i, one
  c1 = icmp ule i1, n
  brif c1, block1(i1), block2
block2:
  return n
}
"#).unwrap();
        let id = ule.decls.func_by_name("h").unwrap();
        let cx = PassCtx { decls: &ule.decls, level: OptLevel::O2, attrs: None };
        let f = ule.bodies[id.index()].as_mut().unwrap();
        assert!(!run(f, &cx));
        assert!(may_have_loops(f));
    }

    #[test]
    fn a_constant_bound_is_invariant_inside_the_loop_too() {
        // What is left of `for i in 0..64 { a[i] = 0 }` once the stores are a
        // `memset`: the bound is an `iconst` of the loop block.
        let src = r#"
func @f(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  one = iconst.i64 1
  last = iconst.i64 63
  done = icmp eq i, last
  i1 = iadd i, one
  brif done, block2, block1(i1)
block2:
  return n
}
"#;
        let pass = |src: &str| {
            let mut m = parse_module(src).unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
            let changed = run(m.bodies[0].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            (changed, may_have_loops(m.bodies[0].as_ref().unwrap()))
        };
        assert_eq!(pass(src), (true, false));
        assert_eq!(pass(&src.replace("icmp eq i, last", "icmp eq last, i")), (true, false));
        // A bound of the loop that moves with the counter is never met.
        assert_eq!(pass(&src.replace("last = iconst.i64 63", "last = bxor i, one")), (false, true));
        // A constant bound an even step jumps over.
        assert_eq!(pass(&src.replace("one = iconst.i64 1", "one = iconst.i64 2")), (false, true));
    }

    /// Runs the pass on the only function of `src`: (changed, loops left).
    fn run_on(src: &str) -> (bool, bool) {
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
        let changed = run(m.bodies[0].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        (changed, may_have_loops(m.bodies[0].as_ref().unwrap()))
    }

    #[test]
    fn removes_strided_pointer_walk_to_a_multiple_of_the_stride() {
        // What `for x in s.iter_mut() { *x = x.to_le() }` leaves of a
        // `&mut [u32]` once the store of the loaded value is gone: the end
        // is the start plus `len << 2`, so a step of 4 meets it.
        let src = r#"
func @f(i64, i64) -> i64 export {
block0(p0: i64, n: i64):
  two = iconst.i64 2
  four = iconst.i64 4
  bytes = ishl n, two
  end = iadd p0, bytes
  jump block1(p0)
block1(p: i64):
  done = icmp eq end, p
  brif done, block2, block3
block2:
  return n
block3:
  p1 = iadd four, p
  jump block1(p1)
}
"#;
        assert_eq!(run_on(src), (true, false));
        // `len * 4` and `len * 12` are multiples of 4 too.
        assert_eq!(run_on(&src.replace("bytes = ishl n, two", "bytes = imul n, four")), (true, false));
        let twelve = src.replace("bytes = ishl n, two", "twelve = iconst.i64 12\n  bytes = imul twelve, n");
        assert_eq!(run_on(&twelve), (true, false));
        // A fixed array: `end = p0 + 256`.
        let fixed = src.replace("bytes = ishl n, two", "bytes = iconst.i64 256");
        assert_eq!(run_on(&fixed), (true, false));
        // The bound is tested against the next value.
        let next = src.replace("done = icmp eq end, p\n  brif done, block2, block3", "q = iadd p, four\n  done = icmp eq q, end\n  brif done, block2, block3");
        assert_eq!(run_on(&next), (true, false));
        // `p0 + n` need not be a multiple of 4 away: an odd `n` never ends.
        assert_eq!(run_on(&src.replace("end = iadd p0, bytes", "end = iadd p0, n")), (false, true));
        // `len << 1` is only even: a step of 4 can jump over it.
        let one = src.replace("two = iconst.i64 2", "two = iconst.i64 1");
        assert_eq!(run_on(&one), (false, true));
        // A start that is not the one the bound was computed from.
        let other = src.replace("func @f(i64, i64) -> i64 export {\nblock0(p0: i64, n: i64):", "func @f(i64, i64, i64) -> i64 export {\nblock0(p0: i64, n: i64, s: i64):").replace("jump block1(p0)", "jump block1(s)");
        assert_eq!(run_on(&other), (false, true));
    }

    #[test]
    fn ordered_tests_take_power_of_two_steps_to_a_multiple() {
        let src = r#"
func @f(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  eight = iconst.i64 8
  three = iconst.i64 3
  end = ishl n, three
  jump block1(z)
block1(i: i64):
  more = icmp ult i, end
  brif more, block3, block2
block2:
  return n
block3:
  i1 = iadd i, eight
  jump block1(i1)
}
"#;
        assert_eq!(run_on(src), (true, false));
        assert_eq!(run_on(&src.replace("icmp ult i, end", "icmp slt i, end")), (true, false));
        // `n * 8` is not known to be a multiple of 16: `i` may jump past
        // a bound near the top of the range and wrap.
        assert_eq!(run_on(&src.replace("eight = iconst.i64 8", "eight = iconst.i64 16")), (false, true));
        // A step that is not a power of two.
        let six = src.replace("eight = iconst.i64 8", "eight = iconst.i64 24");
        assert_eq!(run_on(&six), (false, true));
        // Counting down by 8 to a multiple of 8.
        let down = src
            .replace("jump block1(z)", "jump block1(end)")
            .replace("icmp ult i, end", "icmp ugt i, z")
            .replace("i1 = iadd i, eight", "i1 = isub i, eight");
        assert_eq!(run_on(&down), (true, false));
        // ... but not to `n`, which 8 may step over.
        let down_n = down.replace("icmp ugt i, z", "icmp ugt i, n");
        assert_eq!(run_on(&down_n), (false, true));
    }

    #[test]
    fn strided_removal_refines_the_original() {
        let src = r#"
func @f(i64, i64) -> i64 export {
block0(p0: i64, n: i64):
  two = iconst.i64 2
  four = iconst.i64 4
  bytes = ishl n, two
  end = iadd p0, bytes
  jump block1(p0)
block1(p: i64):
  done = icmp eq end, p
  brif done, block2, block3
block2:
  return n
block3:
  p1 = iadd four, p
  jump block1(p1)
}
"#;
        let before = parse_module(src).unwrap();
        let mut after = before.clone();
        let id = after.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &after.decls, level: OptLevel::O2, attrs: None };
        assert!(run(after.bodies[id.index()].as_mut().unwrap(), &cx));
        for n in [0i64, 1, 5, 64] {
            let args = [forge_interp::Val::i64(0x1000), forge_interp::Val::i64(n)];
            forge_interp::check_refines(
                &forge_interp::run_outcome(&before, id, &args, 10_000),
                &forge_interp::run_outcome(&after, id, &args, 10_000),
            )
            .unwrap();
        }
    }

    #[test]
    fn keeps_pointer_loop_that_oscillates_or_has_inner_cycle() {
        let mut osc = parse_module(r#"
func @osc(i32) -> i64 export {
  ss0 = slot 8 align 8
block0(stop: i32):
  base = stack_addr ss0
  one = iconst.i32 1
  store one, base
  store one, base+4
  four = iconst.i64 4
  jump block1(base)
block1(p: i64):
  v = load.i32 notrap p
  c = icmp eq v, stop
  brif c, block5, block2
block2:
  at_base = icmp eq p, base
  brif at_base, block3, block4
block3:
  p1 = iadd p, four
  jump block1(p1)
block4:
  p2 = isub p, four
  jump block1(p2)
block5:
  z = iconst.i64 7
  return z
}
"#).unwrap();
        verify_module(&osc).unwrap();
        let before_osc = osc.clone();
        let id = osc.decls.func_by_name("osc").unwrap();
        let cx = PassCtx { decls: &osc.decls, level: OptLevel::O2, attrs: None };
        let changed = run(osc.bodies[id.index()].as_mut().unwrap(), &cx);
        assert!(!changed, "oscillating infinite pointer loop was removed");
        forge_interp::check_refines(
            &forge_interp::run_outcome(&before_osc, id, &[forge_interp::Val::i32(0)], 500),
            &forge_interp::run_outcome(&osc, id, &[forge_interp::Val::i32(0)], 500),
        ).unwrap();

        let mut inner = parse_module(r#"
func @inner(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(flag: i64):
  base = stack_addr ss0
  one = iconst.i32 1
  store one, base
  four = iconst.i64 4
  jump block1(base)
block1(p: i64):
  v = load.i32 notrap p
  brif v, block2, block4
block2:
  brif flag, block2, block3
block3:
  p1 = iadd p, four
  jump block1(p1)
block4:
  z = iconst.i64 7
  return z
}
"#).unwrap();
        verify_module(&inner).unwrap();
        let before_inner = inner.clone();
        let id = inner.decls.func_by_name("inner").unwrap();
        let cx = PassCtx { decls: &inner.decls, level: OptLevel::O2, attrs: None };
        let changed = run(inner.bodies[id.index()].as_mut().unwrap(), &cx);
        assert!(!changed, "outer pointer loop with infinite inner cycle was removed");
        forge_interp::check_refines(
            &forge_interp::run_outcome(&before_inner, id, &[forge_interp::Val::i64(1)], 500),
            &forge_interp::run_outcome(&inner, id, &[forge_interp::Val::i64(1)], 500),
        ).unwrap();
    }
}
