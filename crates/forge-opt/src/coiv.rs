//! Block params that stay a constant apart are one param.
//!
//! ```text
//! head(gap, right):                      head(right):
//!   x = load right                         gap = iadd right, -8
//!   store gap, ..                    =>    x = load right
//!   jump head(right, right + 8)            store gap, ..
//!                                          jump head(right + 8)
//! ```
//! The cyclic Lomuto partition of `sort_unstable` carries the gap one
//! element behind the scan pointer. As two params nothing relates them: the
//! store through `gap` may write the element just read through `right`,
//! which is then read again. When on every incoming edge the two arguments
//! are the same value plus constants whose difference is the same `c` (or
//! both params advanced by the same constant), `q == p + c` holds in the
//! block: `q` is computed from `p`, and the addresses are disjoint by
//! their offsets. One register and one move per iteration go away too.
//! A 32-bit counter can also be the low word of a 64-bit counter: if the
//! initial low words agree, matching steps modulo 2^32 preserve them on wrap.

use forge_ir::*;
use smallvec::SmallVec;

use crate::util::{self, incoming_edges, remove_block_params};
use crate::PassCtx;

/// `v` as `base + offset` through adds and subtractions of constants.
fn base_off(f: &Function, mut v: Value) -> (Value, i64) {
    let mut off = 0i64;
    for _ in 0..8 {
        v = f.resolve(v);
        // `nonnull` is its operand (with a fact about it).
        if let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
            v = arg;
            continue;
        }
        let Some(&InstData::Binary { op, args: [a, b] }) = f.value_inst_data(v) else { break };
        let ty = f.value_type(v);
        match op {
            BinaryOp::Iadd => {
                if let Some((_, k)) = util::iconst_of(f, b) {
                    off = off.wrapping_add(util::sext(ty, k) as i64);
                    v = a;
                } else if let Some((_, k)) = util::iconst_of(f, a) {
                    off = off.wrapping_add(util::sext(ty, k) as i64);
                    v = b;
                } else {
                    break;
                }
            }
            BinaryOp::Isub => {
                let Some((_, k)) = util::iconst_of(f, b) else { break };
                off = off.wrapping_sub(util::sext(ty, k) as i64);
                v = a;
            }
            _ => break,
        }
    }
    (f.resolve(v), off)
}

/// Either cast preserves the low word. Equality of the high bits is immaterial.
fn same_low_word(f: &Function, wide: Value, narrow: Value) -> bool {
    matches!(f.value_inst_data(narrow), Some(&InstData::Unary { op: UnaryOp::Trunc, arg, .. }) if f.resolve(arg) == wide)
        || matches!(f.value_inst_data(wide), Some(&InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. }) if f.resolve(arg) == narrow)
}

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    let mut changed = false;
    let mut bi = 0;
    let mut inc = incoming_edges(f);
    while bi < f.layout.len() {
        let b = f.layout[bi];
        let params: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(b));
        let edges: SmallVec<[(Inst, u32); 4]> = SmallVec::from_slice(&inc[b.index()]);
        let n = params.len();
        if !(2..=32).contains(&n) || edges.is_empty() || edges.len() > 16 {
            bi += 1;
            continue;
        }
        // `args[e * n + k]`: the argument of param `k` on edge `e`.
        let mut args: SmallVec<[(Value, i64); 16]> = SmallVec::new();
        for &(t, e) in &edges {
            let bc = util::edge(f, t, e as usize);
            debug_assert_eq!(f.list(bc.args).len(), n);
            for k in 0..n {
                let a = f.list(bc.args)[k];
                args.push(base_off(f, a));
            }
        }
        let mut found: Option<(usize, usize, i64)> = None;
        'pairs: for j in 0..n {
            let ty = f.value_type(params[j]);
            if !ty.is_int() || ty.bits() > 64 {
                continue;
            }
            'pair: for i in 0..n {
                let wide = ty == Type::I32 && f.value_type(params[i]) == Type::I64;
                if i == j || (!wide && f.value_type(params[i]) != ty) {
                    continue;
                }
                let mut c: Option<i64> = None;
                let mut advances = false;
                let mut needs_recurrence = wide;
                let signed_offset = |x: i64| util::sext(ty, x as u128) as i64;
                for e in 0..edges.len() {
                    let (bp, op) = args[e * n + i];
                    let (bq, oq) = args[e * n + j];
                    let mut d = oq.wrapping_sub(op);
                    if bq == params[j] {
                        if bp != params[i] || signed_offset(d) != 0 {
                            continue 'pair;
                        }
                        advances = true;
                        continue;
                    }
                    if bp != bq && !(wide && same_low_word(f, bp, bq)) {
                        let (Some(p), Some(q)) = (f.iconst_value(bp), f.iconst_value(bq)) else { continue 'pair };
                        d = d.wrapping_add(q.wrapping_sub(p));
                        // Recover counters initialized with separate constants.
                        // Leave unrelated constant phis at ordinary joins alone.
                        needs_recurrence = true;
                    }
                    let d = signed_offset(d);
                    if c.is_some_and(|c| c != d) {
                        continue 'pair;
                    }
                    c = Some(d);
                }
                // A plain low-word view costs no arithmetic in the loop.
                if let Some(c) = c && (!needs_recurrence || advances) && (!wide || c == 0) {
                    found = Some((i, j, c));
                    break 'pairs;
                }
            }
        }
        let Some((i, j, c)) = found else {
            bi += 1;
            continue;
        };
        let ty = f.value_type(params[j]);
        let new = if ty != f.value_type(params[i]) {
            let (ti, tv) = util::make1(f, InstData::Unary { op: UnaryOp::Trunc, ty, arg: params[i] }, ty);
            f.blocks[b.index()].insts.insert(0, ti);
            tv
        } else if c == 0 {
            params[i]
        } else {
            let (ki, kv) = util::make_const(f, ty, util::mask(ty, c as i128 as u128)).unwrap();
            let (ai, av) = util::make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [params[i], kv] }, ty);
            f.blocks[b.index()].insts.splice(0..0, [ki, ai]);
            av
        };
        let keep: SmallVec<[bool; 8]> = (0..n).map(|k| k != j).collect();
        remove_block_params(f, b, &keep, &edges);
        f.replace_uses(params[j], new);
        util::resolve_aliases(f);
        inc = incoming_edges(f);
        changed = true;
        // The same block again: another pair may remain.
    }
    changed
}

/// What the branch into `b` says, if `b` has one predecessor that ends in a
/// two-way `brif`: its condition, and whether `b` is on its true side.
fn edge_fact(f: &Function, cfg: &forge_ir::analysis::Cfg, b: Block) -> Option<(Value, bool)> {
    let &[p] = cfg.preds(b) else { return None };
    let t = f.terminator(p)?;
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { return None };
    if then_dest.block == else_dest.block {
        return None;
    }
    Some((f.resolve(cond), then_dest.block == b))
}

/// The conditions known in `b` from the branches into the blocks that
/// dominate it (up to, not past, `stop`).
fn facts(f: &Function, a: &util::Analyses, mut b: Block, stop: Option<Block>, mut each: impl FnMut(Value, bool) -> bool) -> bool {
    for _ in 0..64 {
        if let Some((c, side)) = edge_fact(f, &a.cfg, b)
            && each(c, side)
        {
            return true;
        }
        if Some(b) == stop {
            return false;
        }
        let Some(d) = a.dt().idom(b) else { return false };
        if d == b {
            return false;
        }
        b = d;
    }
    false
}

/// `len != 0` holds in `b`. When `speculative` is true, `b` may run on paths
/// that never reached the original remainder, so values whose nonzero proof
/// only holds at guarded uses (such as `nonnull`) do not count.
fn nonzero_in(f: &Function, a: &util::Analyses, cx: &PassCtx, len: Value, b: Block, speculative: bool) -> bool {
    let by_def = if speculative {
        util::nonzero_anywhere(f, cx.decls, len)
    } else {
        util::known_nonzero(f, cx.decls, len)
    };
    by_def
        || facts(f, a, b, None, |c, side| {
            if c == len {
                return side;
            }
            match f.value_inst_data(c) {
                Some(&InstData::Icmp { cc, args: [x, y] }) => {
                    let (x, y) = (f.resolve(x), f.resolve(y));
                    let zero = |v: Value| util::iconst_of(f, v).is_some_and(|(_, k)| k == 0);
                    match (cc, side) {
                        (IntCC::Ne, true) | (IntCC::Eq, false) => (x == len && zero(y)) || (y == len && zero(x)),
                        // `len > x` or `x < len`.
                        (IntCC::Ugt, true) | (IntCC::Ule, false) => x == len,
                        (IntCC::Ult, true) | (IntCC::Uge, false) => y == len,
                        _ => false,
                    }
                }
                _ => false,
            }
        })
}

/// `iv` is below some bound in `b` (unsigned): `iv + 1` does not wrap.
fn below_in(f: &Function, a: &util::Analyses, iv: Value, b: Block, header: Block) -> bool {
    facts(f, a, b, Some(header), |c, side| match f.value_inst_data(c) {
        Some(&InstData::Icmp { cc, args: [x, y] }) => {
            let (x, y) = (f.resolve(x), f.resolve(y));
            match (cc, side) {
                (IntCC::Ult, true) | (IntCC::Uge, false) => x == iv,
                (IntCC::Ugt, true) | (IntCC::Ule, false) => y == iv,
                _ => false,
            }
        }
        _ => false,
    })
}

/// `i % len` of a counter that steps by one is a second counter.
///
/// ```text
/// head(i):                         head(i, r):
///   ..                               ..
///   k = urem i, len           =>     (k is r)
///   next = iadd i, 1                 next = iadd i, 1
///   jump head(next)                  r1 = iadd r, 1
///                                    r2 = select (r1 == len), 0, r1
///                                    jump head(next, r2)
/// ```
/// `i % shapes.len()` picking the element of a round robin was a `udiv`
/// and an `msub` on every iteration. The counter starts at `i0 % len` (no
/// division for `i0 == 0`) and stays below `len`. It is the remainder where
/// `len` is not zero, which a branch into the remainder's block or the
/// value itself says (the panic of a remainder by zero stays where it is),
/// and as long as `i + 1` does not wrap: every back edge is taken under
/// `i < n` for some `n`. `len` is computed before the loop.
pub fn run_urem(f: &mut Function, cx: &PassCtx) -> bool {
    if !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Urem, .. })) {
        return false;
    }
    let a = util::analyses_dom(f);
    let blocks = util::inst_blocks(f);
    // (header, param index, len) with the remainders to replace.
    let mut found: Vec<(Block, usize, Value, SmallVec<[Value; 2]>)> = Vec::new();
    for (b, i) in f.layout_insts() {
        let InstData::Binary { op: BinaryOp::Urem, args: [x, len] } = *f.inst(i) else { continue };
        let (iv, len) = (f.resolve(x), f.resolve(len));
        let ty = f.value_type(iv);
        if !ty.is_int() || ty.bits() > 64 || f.value_type(len) != ty || util::iconst_of(f, len).is_some() {
            continue;
        }
        let ValueDef::Param(h, k) = f.values[iv.index()].def else { continue };
        if h == f.entry_block().unwrap() || !a.dt().is_reachable(b) {
            continue;
        }
        // `len` is defined before the loop.
        let len_home = match f.values[len.index()].def {
            ValueDef::Param(p, _) => p,
            ValueDef::Result(d, _) => blocks[d.index()],
            ValueDef::Alias(_) => continue,
        };
        if len_home == Block::INVALID || a.dt().dominates(h, len_home) || !nonzero_in(f, &a, cx, len, b, false) {
            continue;
        }
        let r = f.inst_results(i).next().unwrap();
        match found.iter_mut().find(|e| e.0 == h && e.1 == k as usize && e.2 == len) {
            Some(e) => e.3.push(r),
            None => found.push((h, k as usize, len, SmallVec::from_slice(&[r]))),
        }
    }
    if found.is_empty() {
        return false;
    }
    let inc = incoming_edges(f);
    let mut changed = false;
    'cand: for (h, k, len, rems) in found {
        let iv = f.block_params(h)[k];
        let ty = f.value_type(iv);
        let edges: SmallVec<[(Inst, u32); 4]> = SmallVec::from_slice(&inc[h.index()]);
        // Per back edge: `None` hands `iv` on, `Some(next)` hands `iv + 1`.
        let mut back: SmallVec<[(Inst, u32, Option<Value>); 4]> = SmallVec::new();
        let mut entry: SmallVec<[(Inst, u32, Value); 4]> = SmallVec::new();
        for &(t, e) in &edges {
            let src = blocks[t.index()];
            let arg = f.resolve(f.list(util::edge(f, t, e as usize).args)[k]);
            if !a.dt().dominates(h, src) {
                entry.push((t, e, arg));
                continue;
            }
            if arg == iv {
                back.push((t, e, None));
                continue;
            }
            let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [p, q] }) = f.value_inst_data(arg) else { continue 'cand };
            let (p, q) = (f.resolve(p), f.resolve(q));
            let one = |v: Value| util::iconst_of(f, v).is_some_and(|(_, c)| c == 1);
            if !((p == iv && one(q)) || (q == iv && one(p))) || !below_in(f, &a, iv, src, h) {
                continue 'cand;
            }
            back.push((t, e, Some(arg)));
        }
        if entry.is_empty() || back.is_empty() {
            continue;
        }
        // The counter: a param of the header, `iv % len` on the way in.
        let r = f.append_block_param(h, ty);
        for &(t, e, i0) in &entry {
            let src = blocks[t.index()];
            let r0 = if util::iconst_of(f, i0).is_some_and(|(_, c)| c == 0) {
                i0
            } else {
                let mut new: SmallVec<[Inst; 6]> = SmallVec::new();
                // Where `len` may be zero the loop never reaches the
                // remainder: divide by one instead of trapping here.
                let d = if nonzero_in(f, &a, cx, len, src, true) {
                    len
                } else {
                    let (zi, zv) = util::make_const(f, ty, 0).unwrap();
                    let (oi, ov) = util::make_const(f, ty, 1).unwrap();
                    let (ci, cv) = util::make1(f, InstData::Icmp { cc: IntCC::Eq, args: [len, zv] }, Type::I8);
                    let (si, sv) = util::make1(f, InstData::Select { cond: cv, args: [ov, len] }, ty);
                    new.extend([zi, oi, ci, si]);
                    sv
                };
                let (ri, rv) = util::make1(f, InstData::Binary { op: BinaryOp::Urem, args: [i0, d] }, ty);
                new.push(ri);
                let end = f.end_insert_pos(src);
                let tail = &f.blocks[src.index()].insts[end..];
                let after_call = |v: Value| {
                    matches!(f.values[f.resolve(v).index()].def, ValueDef::Result(x, _) if tail.contains(&x))
                };
                let at = if f.invoking_call(src).is_some() && (after_call(i0) || after_call(len)) {
                    f.blocks[src.index()].insts.len() - 1
                } else {
                    end
                };
                f.blocks[src.index()].insts.splice(at..at, new);
                rv
            };
            util::append_edge_args(f, t, e as usize, &[r0]);
        }
        let mut stepped: SmallVec<[(Value, Value); 2]> = SmallVec::new();
        for &(t, e, next) in &back {
            let v = match next {
                None => r,
                Some(next) => match stepped.iter().find(|s| s.0 == next) {
                    Some(s) => s.1,
                    None => {
                        let ValueDef::Result(d, _) = f.values[next.index()].def else { unreachable!() };
                        let home = blocks[d.index()];
                        let (oi, ov) = util::make_const(f, ty, 1).unwrap();
                        let (zi, zv) = util::make_const(f, ty, 0).unwrap();
                        let (ai, av) = util::make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [r, ov] }, ty);
                        let (ci, cv) = util::make1(f, InstData::Icmp { cc: IntCC::Eq, args: [av, len] }, Type::I8);
                        let (si, sv) = util::make1(f, InstData::Select { cond: cv, args: [zv, av] }, ty);
                        let at = f.blocks[home.index()].insts.iter().position(|&x| x == d).unwrap() + 1;
                        f.blocks[home.index()].insts.splice(at..at, [oi, zi, ai, ci, si]);
                        stepped.push((next, sv));
                        sv
                    }
                },
            };
            util::append_edge_args(f, t, e as usize, &[v]);
        }
        for &x in &rems {
            f.replace_uses(x, r);
        }
        changed = true;
    }
    if changed {
        util::resolve_aliases(f);
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};

    fn check_counter(src: &str, expected: &[Type], inputs: &[Val]) {
        let orig = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("counter").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        let changed = crate::run_pass("coiv", f, &cx);
        assert_eq!(changed, expected.len() == 1);
        let types: Vec<_> = f.block_params(f.layout[1]).iter().map(|&v| f.value_type(v)).collect();
        assert_eq!(types, expected);
        forge_ir::verify::verify_module(&m).unwrap();
        for &x in inputs {
            let eval = |m: &Module| Interpreter::new(m).call("counter", &[x]).unwrap();
            assert_eq!(eval(&orig), eval(&m), "input {x:?}");
        }
    }


    const ROUND_ROBIN: &str = r#"
func @rr(i64, i64, i64) -> i64 export {
block0(len: i64, n: i64, i0: i64):
  zero = iconst.i64 0
  jump block1(i0, zero)
block1(i: i64, acc: i64):
  more = icmp ult i, n
  brif more, block2, block4
block2:
  one = iconst.i64 1
  next = iadd i, one
  brif len, block3, block5
block3:
  k = urem i, len
  mul = iconst.i64 31
  scaled = imul acc, mul
  acc2 = iadd scaled, k
  jump block1(next, acc2)
block4:
  return acc
block5: cold
  trap 1
}"#;

    fn urems(f: &Function) -> usize {
        f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Urem, .. })).count()
    }

    /// Runs `modiv`, checks it changed (or not) what was expected, and
    /// that `@rr` computes the same as before on every input (traps too).
    fn check_rr(src: &str, changes: bool, ty: Type) -> Module {
        let orig = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("rr").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        assert_eq!(crate::run_pass("modiv", f, &cx), changes);
        for name in ["dce", "cfg_simplify"] {
            crate::run_pass(name, f, &cx);
        }
        forge_ir::verify::verify_module(&m).unwrap();
        let val = |x: u64| Val::new(ty, x as u128);
        let mut traps = 0;
        let lens = [0, 1, 2, 3, 7, 16, u64::MAX, u64::MAX - 1];
        let ns = [0, 1, 2, 5, 17, 40];
        let starts = [0, 1, 3, 9, 25, 39, u64::MAX - 2, u64::MAX];
        for len in lens {
            for n in ns {
                for i0 in starts {
                    let args = [val(len), val(n), val(i0)];
                    let eval = |m: &Module| Interpreter::new(m).call("rr", &args).map_err(|e| format!("{e:?}"));
                    let want = eval(&orig);
                    traps += usize::from(want.is_err());
                    assert_eq!(want, eval(&m), "len {len} n {n} i0 {i0}");
                }
            }
        }
        // `len == 0` reaches the trap whenever the loop runs.
        assert!(traps > 0);
        m
    }

    fn rr(m: &Module) -> &Function {
        m.bodies[m.decls.func_by_name("rr").unwrap().index()].as_ref().unwrap()
    }

    #[test]
    fn remainder_of_a_counter_is_a_wrapping_counter() {
        // From a constant zero: no division left at all.
        let m = check_rr(&ROUND_ROBIN.replace("jump block1(i0, zero)", "jump block1(zero, zero)"), true, Type::I64);
        assert_eq!(urems(rr(&m)), 0);
        assert_eq!(rr(&m).block_params(rr(&m).layout[1]).len(), 3);
        // From any start (also past `len`): one division on the way in,
        // by one where `len` is zero (the loop's panic is still the trap).
        let m = check_rr(ROUND_ROBIN, true, Type::I64);
        assert_eq!(urems(rr(&m)), 1);
        assert!(rr(&m).block_insts(rr(&m).layout[0]).iter().any(|&i| matches!(rr(&m).inst(i), InstData::Binary { op: BinaryOp::Urem, .. })));
    }

    #[test]
    fn remainder_of_a_32_bit_counter() {
        let src = ROUND_ROBIN.replace("i64", "i32");
        check_rr(&src, true, Type::I32);
        let m = check_rr(&src.replace("jump block1(i0, zero)", "jump block1(zero, zero)"), true, Type::I32);
        assert_eq!(urems(rr(&m)), 0);
    }

    #[test]
    fn remainder_where_len_is_checked_before_the_loop() {
        // The check guards the entry: the start is divided by `len` itself.
        let src = ROUND_ROBIN
            .replace("  jump block1(i0, zero)\n", "  brif len, block6, block5\nblock6:\n  jump block1(i0, zero)\n")
            .replace("brif len, block3, block5", "jump block3");
        let m = check_rr(&src, true, Type::I64);
        let f = rr(&m);
        assert_eq!(urems(f), 1);
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Select { .. })).count(), 1);
    }

    #[test]
    fn speculative_entry_remainder_guards_nonnull_divisor() {
        // A hoisted `nonnull` proves `len != 0` at the guarded in-loop
        // remainder, but the loop entry can still run with `raw == 0` when the
        // guard skips the remainder block.
        let src = r#"
func @rr(i64, i64, i64) -> i64 export {
block0(raw: i64, n: i64, i0: i64):
  zero = iconst.i64 0
  len = nonnull.i64 raw
  jump block1(i0, zero)
block1(i: i64, acc: i64):
  more = icmp ult i, n
  brif more, block2, block4
block2:
  one = iconst.i64 1
  next = iadd i, one
  brif raw, block3, block5
block3:
  k = urem i, len
  mul = iconst.i64 31
  scaled = imul acc, mul
  acc2 = iadd scaled, k
  jump block1(next, acc2)
block4:
  return acc
block5:
  jump block1(next, acc)
}"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("rr").unwrap();
        {
            let f = m.bodies[id.index()].as_mut().unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            assert!(crate::run_pass("modiv", f, &cx));
            for name in ["dce", "cfg_simplify"] {
                crate::run_pass(name, f, &cx);
            }
        }
        forge_ir::verify::verify_module(&m).unwrap();
        for raw in [0u64, 1, 2, 7, 16] {
            for n in [0u64, 1, 5, 17] {
                for i0 in [0u64, 1, 3, 9] {
                    let args = [Val::u64(raw), Val::u64(n), Val::u64(i0)];
                    let eval = |m: &Module| Interpreter::new(m).call("rr", &args).map_err(|e| format!("{e:?}"));
                    assert_eq!(eval(&orig), eval(&m), "raw {raw} n {n} i0 {i0}");
                }
            }
        }
        let f = rr(&m);
        assert_eq!(urems(f), 1);
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Select { .. })).count(), 2);

        // Control: a `nonnull` wrapping a value nonzero anywhere (here `raw | 1`)
        // still skips the entry guard select.
        let always_nz = src.replace("  len = nonnull.i64 raw", "  bit = iconst.i64 1\n  nz = bor raw, bit\n  len = nonnull.i64 nz");
        let orig_nz = forge_ir::parse::parse_module(&always_nz).unwrap();
        let mut m_nz = orig_nz.clone();
        let id_nz = m_nz.decls.func_by_name("rr").unwrap();
        {
            let f = m_nz.bodies[id_nz.index()].as_mut().unwrap();
            let cx = PassCtx { decls: &m_nz.decls, level: crate::OptLevel::O2, attrs: None };
            assert!(crate::run_pass("modiv", f, &cx));
            for name in ["dce", "cfg_simplify"] {
                crate::run_pass(name, f, &cx);
            }
        }
        forge_ir::verify::verify_module(&m_nz).unwrap();
        let f_nz = rr(&m_nz);
        assert_eq!(urems(f_nz), 1);
        assert_eq!(f_nz.layout_insts().filter(|&(_, i)| matches!(f_nz.inst(i), InstData::Select { .. })).count(), 1);
    }

    #[test]
    fn remainder_is_left_alone_without_proof() {
        // `len` may be zero where the remainder is.
        check_rr(&ROUND_ROBIN.replace("brif len, block3, block5", "jump block3"), false, Type::I64);
        // `i + 1` may wrap (from `u64::MAX - 2`, signed -3, up to `n`): the
        // back edge is not under an unsigned `i < n`.
        check_rr(&ROUND_ROBIN.replace("icmp ult i, n", "icmp slt i, n"), false, Type::I64);
        // The step is not one.
        check_rr(&ROUND_ROBIN.replace("one = iconst.i64 1", "one = iconst.i64 2"), false, Type::I64);
        // `len` changes in the loop.
        let varying = ROUND_ROBIN
            .replace("block1(i: i64, acc: i64):", "block1(i: i64, acc: i64, len2: i64):")
            .replace("jump block1(i0, zero)", "jump block1(i0, zero, len)")
            .replace("jump block1(next, acc2)", "jump block1(next, acc2, i)")
            .replace("brif len, block3, block5", "brif len2, block3, block5")
            .replace("k = urem i, len", "k = urem i, len2");
        let orig = forge_ir::parse::parse_module(&varying).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("rr").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(!crate::run_pass("modiv", f, &cx));
    }

    #[test]
    fn wide_cursor_supplies_its_low_word_across_wrap() {
        let src = r#"
func @counter(i64) -> i64 export {
block0(start: i64):
  initial = trunc.i32 start
  step = iconst.i64 4294967320
  four_steps = iconst.i64 17179869280
  end = iadd start, four_steps
  low_step = iconst.i32 24
  jump block1(start, initial)
block1(wide: i64, low: i32):
  a = iadd wide, step
  b = iadd low, low_step
  more = icmp ne a, end
  brif more, block1(a, b), block2
block2:
  word = uext.i64 b
  result = bxor a, word
  return result
}"#;
        let inputs = [0, u32::MAX as u64 - 12, i64::MAX as u64, i64::MIN as u64, u64::MAX].map(Val::u64);
        check_counter(src, &[Type::I64], &inputs);
        check_counter(&src.replace("iconst.i32 24", "iconst.i32 25"), &[Type::I64, Type::I32], &inputs);

        for cast in ["sext", "uext"] {
            let extended = src.replace("counter(i64)", "counter(i32)").replace(
                "block0(start: i64):\n  initial = trunc.i32 start",
                &format!("block0(initial: i32):\n  start = {cast}.i64 initial"),
            );
            let inputs = [0, i32::MIN, i32::MAX, -1].map(Val::i32);
            check_counter(&extended, &[Type::I64], &inputs);
        }
    }

    #[test]
    fn different_constant_seeds_must_agree_on_every_incoming_edge() {
        let src = r#"
func @counter(i8) -> i8 export {
block0(choose: i8):
  a0 = iconst.i8 254
  b0 = iconst.i8 2
  a1 = iconst.i8 3
  b1 = iconst.i8 7
  one = iconst.i8 1
  end = iconst.i8 10
  brif choose, block1(a0, b0), block1(a1, b1)
block1(a: i8, b: i8):
  na = iadd a, one
  nb = iadd b, one
  more = icmp ne na, end
  brif more, block1(na, nb), block2
block2:
  return nb
}"#;
        let inputs = [Val::i8(0), Val::i8(1)];
        check_counter(src, &[Type::I8], &inputs);
        check_counter(&src.replace("iconst.i8 7", "iconst.i8 8"), &[Type::I8, Type::I8], &inputs);
    }

    #[test]
    fn entry_invoke_keeps_invoking_call_before_invoke() {
        let base = format!(
            "unwind\nfunc @noop(i64) local {{\nblock0(x: i64):\n  return\n}}\nfunc @id(i64) -> i64 local {{\nblock0(x: i64):\n  return x\n}}\n{}\n",
            ROUND_ROBIN
                .replace(
                    "  jump block1(i0, zero)",
                    "  call @noop(i0)\n  invoke block1(i0, zero), unwind block6",
                )
                .replace(
                    "block5: cold\n  trap 1\n}",
                    "block5: cold\n  trap 1\nblock6: cold\n  pad = landingpad\n  return zero\n}",
                )
        );
        let check_modiv = |src: &str| {
            let m = check_rr(src, true, Type::I64);
            assert_eq!(urems(rr(&m)), 1);
            m
        };
        let m = check_modiv(&base);
        let f = rr(&m);
        assert!(f.invoking_call(f.entry_block().unwrap()).is_some());

        let from_call = base.replace(
            "  call @noop(i0)\n  invoke block1(i0, zero), unwind block6",
            "  start = call @id(i0)\n  invoke block1(start, zero), unwind block6",
        );
        check_modiv(&from_call);

        let after_call = base.replace(
            "  call @noop(i0)\n  invoke block1(i0, zero), unwind block6",
            "  tmp = call @id(i0)\n  start = iadd tmp, len\n  invoke block1(start, zero), unwind block6",
        );
        let mut m = forge_ir::parse::parse_module(&after_call).unwrap();
        let id = m.decls.func_by_name("rr").unwrap();
        {
            let f = m.bodies[id.index()].as_mut().unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            assert!(crate::run_pass("modiv", f, &cx));
            forge_ir::unwind::split_invoke_tails(f);
            for name in ["dce", "cfg_simplify"] {
                crate::run_pass(name, f, &cx);
            }
        }
        forge_ir::verify::verify_module(&m).unwrap();
        let f = rr(&m);
        assert_eq!(urems(f), 1);
        assert!(f.invoking_call(f.entry_block().unwrap()).is_some());

        let unwind_entry = ROUND_ROBIN
            .replace("func @rr", "unwind\nfunc @noop(i64) local {\nblock0(x: i64):\n  return\n}\nfunc @rr")
            .replace(
                "  jump block1(i0, zero)",
                "  call @noop(i0)\n  invoke block6, unwind block1(i0, zero)",
            )
            .replace(
                "block5: cold\n  trap 1\n}",
                "block5: cold\n  trap 1\nblock6:\n  return zero\n}",
            );
        let orig = forge_ir::parse::parse_module(&unwind_entry).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("rr").unwrap();
        {
            let f = m.bodies[id.index()].as_mut().unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            assert!(crate::run_pass("modiv", f, &cx));
            for name in ["dce", "cfg_simplify"] {
                crate::run_pass(name, f, &cx);
            }
        }
        forge_ir::verify::verify_module(&m).unwrap();
        let f = rr(&m);
        assert_eq!(urems(f), 1);
        assert!(f.invoking_call(f.entry_block().unwrap()).is_some());
    }
}
