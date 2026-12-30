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
//!
//! Of two counters a constant apart, the one the header compares with the
//! bound of the loop stays a param. The loop passes read the number of trips
//! from that test: `n > i` has a trip count, `n > done + 1` is a sum that no
//! longer names a counter, and the loop stays scalar.
//!
//! What is left of the counters after their loops is the subject of
//! [`crate::exit_len`], which runs last.

use forge_ir::*;
use smallvec::SmallVec;

use crate::unroll::strip_nonnull;
use crate::util::{self, remove_block_params};
use crate::PassCtx;

/// `v` as `base + offset` through adds and subtractions of constants.
pub(crate) fn base_off(f: &Function, mut v: Value) -> (Value, i64) {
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

/// The param of loop header `b` that its exit test compares with a bound
/// computed before the loop, as an index into the params of `b`, and the
/// terminators of the ways back: the branches to `b` from inside its loop.
///
/// ```text
/// head(i, ..):
///   more = icmp ugt n, i
///   brif more, body, exit
/// ```
/// Either operand order and either arm may be the loop. `None` where the test
/// names no param, or two.
fn loop_control(f: &Function, b: Block) -> Option<(usize, SmallVec<[Inst; 4]>)> {
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(f.terminator(b)?) else { return None };
    let &InstData::Icmp { cc, args: [x, y] } = f.value_inst_data(cond)? else { return None };
    // Before the operands are followed: all blocks of a loop can be reached,
    // and elsewhere values may be defined by each other.
    let a = util::analyses_loops(f);
    let l = a.li().block_loop[b.index()].map(|l| &a.li().loops[l as usize]).filter(|l| l.header == b)?;
    let param = |v: Value| f.block_params(b).iter().position(|&p| p == strip_nonnull(f, v));
    let (k, bound) = match (param(x), param(y)) {
        (Some(k), None) => (k, f.resolve(y)),
        (None, Some(k)) => (k, f.resolve(x)),
        _ => return None,
    };
    let stays = |d: BlockCall| l.blocks.contains(&d.block);
    let stay_cc = match (stays(then_dest), stays(else_dest)) {
        (true, false) => cc,
        (false, true) => cc.inverse(),
        _ => return None,
    };
    if stay_cc == IntCC::Eq {
        return None;
    }
    if !before_loop(f, b, bound) {
        return None;
    }
    let back = a.cfg.preds(b).iter().filter(|p| l.blocks.contains(p)).filter_map(|&p| f.terminator(p));
    Some((k, back.collect()))
}

/// `v`, which the exit test of loop header `b` reads, is computed before the
/// loop: `b` dominates its loop, so the only other place is `b` itself.
pub(crate) fn before_loop(f: &Function, b: Block, v: Value) -> bool {
    match f.value_def(v) {
        ValueDef::Param(home, _) => home != b,
        ValueDef::Result(i, _) => f.iconst_value(v).is_some() || !f.block_insts(b).contains(&i),
        ValueDef::Alias(_) => false,
    }
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let changed = merge_params(f);
    crate::exit_len::run(f, cx) || changed
}

fn merge_params(f: &mut Function) -> bool {
    if !f.layout.iter().any(|&b| (2..=32).contains(&f.block_params(b).len())) {
        return false;
    }
    let mut changed = false;
    let mut bi = 0;
    let ana = util::analyses_incoming(f);
    let inc = ana.incoming(f);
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
        // Asked for at most once for these params.
        let mut control: Option<Option<(usize, SmallVec<[Inst; 4]>)>> = None;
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
                // An edge hands both params on with one offset added.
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
                    // Counters start from constants; other params may be
                    // addresses, of which the first pair is taken.
                    let counters = || {
                        (0..edges.len()).all(|e| {
                            let (bp, bq) = (args[e * n + i].0, args[e * n + j].0);
                            bq == params[j] || (f.iconst_value(bp).is_some() && f.iconst_value(bq).is_some())
                        })
                    };
                    // The offset is not zero on one of the ways back. Edges
                    // from blocks that cannot be reached are none.
                    let steps = |back: &[Inst]| {
                        edges.iter().enumerate().any(|(e, (t, _))| {
                            let (bq, oq) = args[e * n + j];
                            bq == params[j] && signed_offset(oq) != 0 && back.contains(t)
                        })
                    };
                    // The pair the other way around has its own turn, with its
                    // own proof. (A param equal to the tested one takes its
                    // place in the test. Params that never change count no
                    // trips.)
                    if c != 0
                        && counters()
                        && let Some((tested, back)) = control.get_or_insert_with(|| loop_control(f, b))
                        && *tested == j
                        && steps(back)
                    {
                        continue 'pair;
                    }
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
pub(crate) fn facts(f: &Function, a: &util::Analyses, mut b: Block, stop: Option<Block>, mut each: impl FnMut(Value, bool) -> bool) -> bool {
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

/// Whether `n` is zero (`Some(true)`) or not (`Some(false)`) where condition
/// `c` came out as `side`. `None` if `c` does not tell.
pub(crate) fn zeroness(f: &Function, c: Value, side: bool, n: Value) -> Option<bool> {
    if c == n {
        return Some(!side);
    }
    let &InstData::Icmp { cc, args: [x, y] } = f.value_inst_data(c)? else { return None };
    let (x, y) = (f.resolve(x), f.resolve(y));
    let (cc, other) = if x == n {
        (cc, y)
    } else if y == n {
        (cc.swap(), x)
    } else {
        return None;
    };
    let zero = util::iconst_of(f, other).is_some_and(|(_, k)| k == 0);
    match if side { cc } else { cc.inverse() } {
        IntCC::Eq | IntCC::Ule if zero => Some(true),
        IntCC::Ne if zero => Some(false),
        // Above anything.
        IntCC::Ugt => Some(false),
        _ => None,
    }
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
    by_def || facts(f, a, b, None, |c, side| zeroness(f, c, side, len) == Some(false))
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
    let inc = a.incoming(f);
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
        let before = f.block_params(f.layout[1]).len();
        let changed = crate::run_pass("coiv", f, &cx);
        assert_eq!(changed, expected.len() < before);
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

    /// `vec![val; n]` after inlining: `i` counts from one and is tested,
    /// `done` is the length so far, one behind it.
    const SCATTER: &str = r#"
func @scatter(i64, i64, i64) -> i64 export {
block0(base: i64, n: i64, val: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  step = iconst.i64 8
  last = umax n, one
  jump block1(one, base, zero)
block1(i: i64, p: i64, done: i64):
  more = icmp ugt n, i
  brif more, block2, block3
block2:
  j = iadd i, one
  store notrap val, p
  t = iadd p, step
  d = iadd done, one
  jump block1(j, t, d)
block3:
  brif n, block4, block5
block4:
  store notrap val, p
  out = iadd done, one
  return out
block5:
  return done
}"#;

    /// [`SCATTER`] with both orders of the counters, of the operands of the
    /// test and of the arms of the branch, for an ordered test and for `ne`.
    fn scatters() -> Vec<String> {
        let swapped = SCATTER
            .replace("block1(one, base, zero)", "block1(zero, base, one)")
            .replace("block1(i: i64, p: i64, done: i64)", "block1(done: i64, p: i64, i: i64)")
            .replace("block1(j, t, d)", "block1(d, t, j)");
        assert_ne!(swapped, SCATTER);
        let mut all = Vec::new();
        for src in [SCATTER, &swapped] {
            for (test, inverse) in [("ugt n, i", "ule n, i"), ("ult i, n", "uge i, n"), ("ne i, last", "eq i, last"), ("ne last, i", "eq last, i")] {
                let src = src.replace("ugt n, i", test);
                all.push(src.replace(test, inverse).replace("brif more, block2, block3", "brif more, block3, block2"));
                all.push(src);
            }
        }
        all
    }

    fn body<'m>(m: &'m Module, name: &str) -> &'m Function {
        m.body(m.decls.func_by_name(name).unwrap()).unwrap()
    }

    /// For AArch64 without `x86_64`, and for wasm32 if `src` says `ptr32`.
    fn optimize(src: &str, name: &str, passes: &[&str], level: crate::OptLevel, x86_64: bool) -> Module {
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        if !m.decls.ptr_32 {
            (m.decls.x86_64, m.decls.aarch64) = (x86_64, !x86_64);
        }
        forge_ir::verify::verify_module(&m).unwrap();
        let id = m.decls.func_by_name(name).unwrap();
        let cx = PassCtx { decls: &m.decls, level, attrs: None };
        crate::run_passes(passes, m.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        m
    }

    /// The index of the only param of the first header that its test names.
    fn tested_param(f: &Function) -> Option<usize> {
        let h = f.layout[1];
        let InstData::Brif { cond, .. } = *f.inst(f.terminator(h).unwrap()) else { panic!("{f}") };
        let Some(&InstData::Icmp { args, .. }) = f.value_inst_data(cond) else { panic!("{f}") };
        let mut named = args.iter().filter_map(|&v| f.block_params(h).iter().position(|&p| p == f.resolve(v)));
        let k = named.next();
        assert!(named.next().is_none(), "{f}");
        k
    }

    /// Vector stores inside the loops of `f`.
    fn vector_stores_in_loops(f: &Function) -> usize {
        let a = util::analyses_loops(f);
        let vector = |i: &Inst| matches!(*f.inst(*i), InstData::Store { value, .. } if f.value_type(value).is_vector());
        f.layout.iter().filter(|b| a.li().block_loop[b.index()].is_some()).flat_map(|&b| f.block_insts(b)).filter(|i| vector(i)).count()
    }

    /// What `@scatter` returns, and the buffer with 32 bytes on either side.
    fn run_scatter(m: &Module, n: u64, val: u64) -> (u64, Vec<u8>) {
        let mut vm = Interpreter::new(m);
        let size = n * 8 + 64;
        let base = vm.mem.malloc(size).unwrap();
        vm.mem.slice_mut(base, size).unwrap().fill(0xa5);
        // One word off the alignment of a vector.
        let r = vm.call("scatter", &[Val::u64(base + 24), Val::u64(n), Val::u64(val)]).unwrap();
        (r[0].as_u64(), vm.mem.slice(base, size).unwrap().to_vec())
    }

    fn check_scatter(m: &Module) {
        for n in [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 98, 99, 100, 127, 128, 129] {
            for val in [0, u64::MAX, 0x0102_0304_0506_0708] {
                let mut want = vec![0xa5; n * 8 + 64];
                want[24..24 + n * 8].as_chunks_mut().0.fill(val.to_le_bytes());
                assert_eq!(run_scatter(m, n as u64, val), (n as u64, want), "n {n} val {val:#x}\n{}", body(m, "scatter"));
            }
        }
    }

    #[test]
    fn the_counter_the_header_tests_stays_a_param() {
        for src in scatters() {
            check_scatter(&forge_ir::parse::parse_module(&src).unwrap());
            let m = optimize(&src, "scatter", &["coiv"], crate::OptLevel::O2, true);
            let f = body(&m, "scatter");
            assert_eq!(f.block_params(f.layout[1]).len(), 2, "{f}");
            assert!(tested_param(f).is_some(), "{src}\n{f}");
            check_scatter(&m);
        }
    }

    #[test]
    fn a_fill_with_two_counters_is_vectorized_in_either_order() {
        for src in scatters() {
            for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
                for x86_64 in [true, false] {
                    let m = optimize(&src, "scatter", crate::pipeline_late(level), level, x86_64);
                    let f = body(&m, "scatter");
                    assert!(vector_stores_in_loops(f) >= 2, "{level:?} x86_64 {x86_64}\n{src}\n{f}");
                    check_scatter(&m);
                }
            }
        }
    }

    #[test]
    fn checks_after_a_fill_read_the_length_asked_for() {
        // `val` is also the index of two bounds checks after the fill.
        let checked = |src: &str| {
            src.replace("  return out", "  jump block6(out)").replace(
                "  return done\n}",
                "  jump block6(done)
block6(len: i64):
  first = icmp ult val, len
  brif first, block7, block9(val)
block7:
  half = ushr val, one
  second = icmp ugt len, half
  brif second, block8, block9(half)
block8:
  return len
block9(at: i64): cold
  by = iconst.i64 1000
  x = imul at, by
  r = iadd x, len
  return r
}",
            )
        };
        for src in scatters() {
            let src = checked(&src);
            let before = forge_ir::parse::parse_module(&src).unwrap();
            let same = |m: &Module| {
                for n in [0, 1, 2, 3, 7, 8, 9, 31, 32, 33, 100] {
                    for val in [0, 1, n - n.min(1), n, n + 1, 2 * n, u64::MAX] {
                        assert_eq!(run_scatter(m, n, val), run_scatter(&before, n, val), "n {n} val {val}\n{}", body(m, "scatter"));
                    }
                }
            };
            let m = optimize(&src, "scatter", &["coiv"], crate::OptLevel::O2, true);
            let f = body(&m, "scatter");
            let n = f.block_params(f.layout[0])[1];
            let after = f.layout.iter().position(|&b| f.block_params(b).len() == 1).unwrap();
            let reads_n = |&b: &Block| {
                f.block_insts(b).iter().any(|&i| matches!(f.inst(i), InstData::Icmp { args, .. } if args.iter().any(|&v| f.resolve(v) == n)))
            };
            // `umax n, 1` as the bound of an equality test tells nothing.
            let ordered = !src.contains("more = icmp ne") && !src.contains("more = icmp eq");
            assert_eq!(f.layout[after..].iter().filter(|b| reads_n(b)).count(), if ordered { 2 } else { 0 }, "{src}\n{f}");
            same(&m);
            for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
                let m = optimize(&src, "scatter", crate::pipeline_late(level), level, true);
                assert!(vector_stores_in_loops(body(&m, "scatter")) >= 2, "{level:?}\n{src}");
                same(&m);
            }
        }
    }

    #[test]
    fn a_fill_on_a_32_bit_target_writes_the_same_words() {
        // Pointers, counters and words of 32 bits, as on wasm32.
        let run = |m: &Module, n: u32, val: u32| {
            let mut vm = Interpreter::new(m);
            let size = u64::from(n) * 4 + 32;
            let base = vm.mem.malloc(size).unwrap();
            vm.mem.slice_mut(base, size).unwrap().fill(0xa5);
            let args = [base as u32 + 12, n, val].map(|x| Val::new(Type::I32, x.into()));
            let r = vm.call("scatter", &args).unwrap();
            (r[0].as_u64(), vm.mem.slice(base, size).unwrap().to_vec())
        };
        let check = |m: &Module| {
            for n in [0, 1, 4, 5, 9, 17] {
                for val in [0, u32::MAX, 0x0102_0304] {
                    let mut want = vec![0xa5; n * 4 + 32];
                    want[12..12 + n * 4].as_chunks_mut().0.fill(val.to_le_bytes());
                    assert_eq!(run(m, n as u32, val), (n as u64, want), "n {n} val {val:#x}\n{}", body(m, "scatter"));
                }
            }
        };
        for src in scatters() {
            let src = src.replace("i64", "i32").replace("step = iconst.i32 8", "step = iconst.i32 4");
            for features in ["", "wasm_simd\n"] {
                let src = format!("ptr32\n{features}{}", src.trim_start());
                check(&forge_ir::parse::parse_module(&src).unwrap());
                let m = optimize(&src, "scatter", &["coiv"], crate::OptLevel::O2, false);
                let f = body(&m, "scatter");
                assert!(f.ptr_32);
                assert_eq!(f.block_params(f.layout[1]).len(), 2, "{f}");
                assert!(tested_param(f).is_some(), "{src}\n{f}");
                check(&m);
                for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
                    let passes: Vec<&str> = ["coiv"].iter().chain(crate::pipeline_late(level)).copied().collect();
                    let m = optimize(&src, "scatter", &passes, level, false);
                    let f = body(&m, "scatter");
                    assert_eq!(vector_stores_in_loops(f) > 0, !features.is_empty(), "{level:?}\n{src}\n{f}");
                    check(&m);
                }
            }
        }
    }

    #[test]
    fn markers_defined_by_each_other_in_unreachable_blocks() {
        let src = r#"
func @f() export {
block0:
  return
block1:
  one = iconst.i64 1
  zero = iconst.i64 0
  x = nonnull.i64 y
  jump block2(one, zero)
block2(i: i64, done: i64):
  y = nonnull.i64 x
  more = icmp ult i, y
  j = iadd i, one
  d = iadd done, one
  brif more, block2(j, d), block3
block3:
  return
}"#;
        // A marker on either side of the test, and on both.
        for test in ["ult i, y", "ugt y, i", "ult x, y"] {
            let src = src.replace("ult i, y", test);
            let m = optimize(&src, "f", &["coiv"], crate::OptLevel::O2, true);
            let f = body(&m, "f");
            // Not a loop the pass knows: the first pair is merged.
            assert_eq!(f.block_params(f.layout[2]).len(), 1, "{f}");
            let markers: Vec<Value> = f
                .layout_insts()
                .filter(|&(_, i)| matches!(f.inst(i), InstData::Unary { op: UnaryOp::NonNull, .. }))
                .filter_map(|(_, i)| f.inst_results(i).next())
                .collect();
            assert_eq!(markers.len(), 2, "{f}");
            // The walk itself ends too, on one of the two.
            for &v in &markers {
                assert!(markers.contains(&strip_nonnull(f, v)), "{f}");
            }
        }
    }

    const TWO_COUNTERS: &str = r#"
func @counter(i64) -> i64 export {
block0(n: i64):
  i0 = iconst.i64 1
  d0 = iconst.i64 0
  i1 = iconst.i64 5
  d1 = iconst.i64 4
  one = iconst.i64 1
  two = iconst.i64 2
  four = iconst.i64 4
  odd = band n, one
  brif odd, block1(i0, d0), block1(i1, d1)
block1(i: i64, done: i64):
  more = icmp ugt n, i
  brif more, block2, block3
block2:
  j = iadd i, one
  d = iadd done, one
  jump block1(j, d)
block3:
  seven = iconst.i64 7
  scaled = imul done, seven
  r = bxor scaled, i
  return r
}"#;

    /// Runs `coiv` on `@counter`, where `i` is tested, and checks whether the
    /// params become one, which then is the tested one.
    fn check_two(src: &str, ty: Type, one: bool, inputs: &[u64]) {
        let inputs: Vec<Val> = inputs.iter().map(|&x| Val::new(ty, x.into())).collect();
        let swapped = src.replace("(i0, d0)", "(d0, i0)").replace("(i1, d1)", "(d1, i1)").replace("(j, d)", "(d, j)").replace("(j, done)", "(done, j)");
        let swapped = swapped.replace(&format!("(i: {ty}, done: {ty})"), &format!("(done: {ty}, i: {ty})"));
        assert_ne!(swapped, src);
        for (src, at) in [(src, 0), (&swapped, 1)] {
            check_counter(src, &[ty, ty][usize::from(one)..], &inputs);
            let m = optimize(src, "counter", &["coiv"], crate::OptLevel::O2, true);
            assert_eq!(tested_param(body(&m, "counter")), Some(if one { 0 } else { at }), "{src}");
        }
    }

    #[test]
    fn two_counters_need_one_offset_on_every_edge() {
        let inputs = [0, 1, 2, 3, 5, 6, 8, 33, 34];
        check_two(TWO_COUNTERS, Type::I64, true, &inputs);
        // One way in disagrees.
        check_two(&TWO_COUNTERS.replace("d1 = iconst.i64 4", "d1 = iconst.i64 3"), Type::I64, false, &inputs);
        // Different steps.
        check_two(&TWO_COUNTERS.replace("d = iadd done, one", "d = iadd done, two"), Type::I64, false, &inputs);
        // One of two ways back advances `i` alone.
        let skip = TWO_COUNTERS.replace(
            "  jump block1(j, d)",
            "  skip = band i, four\n  brif skip, block1(j, d), block4\nblock4:\n  jump block1(j, done)",
        );
        check_two(&skip, Type::I64, false, &inputs);
        // Both ways back advance both.
        check_two(&skip.replace("(j, done)", "(j, d)"), Type::I64, true, &inputs);
    }

    #[test]
    fn params_that_never_change_are_no_counters() {
        // `k` counts the trips. `i` and `done` come back as `BACK` says, where
        // `j` and `d` are `STEP` further, added in two halves.
        let src = r#"
func @counter(i64) -> i64 export {
block0(n: i64):
  i0 = iconst.i64 1
  d0 = iconst.i64 0
  one = iconst.i64 1
  four = iconst.i64 4
  half = iconst.i64 HALF
  jump block1(i0, d0, d0)
block1(i: i64, done: i64, k: i64):
  more = icmp ugt n, i
  brif more, block2, block4
block2:
  i2 = iadd i, half
  d2 = iadd done, half
  j = iadd i2, half
  d = iadd d2, half
  next = iadd k, one
  last = icmp ugt next, four
  brif last, block4, block3
block3:
  odd = band k, one
  BACK
block4:
  seven = iconst.i64 7
  sum = iadd done, k
  scaled = imul sum, seven
  r = bxor scaled, i
  return r
}"#;
        let inputs = [0, 1, 2, 3, 5, 9, 1 << 31];
        // `i` is tested. `tested`: what the test names once the pair is one
        // param, with `i` before `done` and after it.
        let check = |ty: Type, half: i64, back: &str, tested: [Option<usize>; 2]| {
            let src = src.replace("HALF", &half.to_string()).replace("BACK", back).replace("i64", &ty.to_string());
            let swapped = src.replace("(i0, d0, d0)", "(d0, i0, d0)").replace(&format!("(i: {ty}, done: {ty}"), &format!("(done: {ty}, i: {ty}"));
            let swapped = swapped.replace("(i, done, next)", "(done, i, next)").replace("(j, d, next)", "(d, j, next)");
            for (src, tested) in [src, swapped].iter().zip(tested) {
                check_counter(src, &[ty; 2], &inputs.map(|x: u64| Val::new(ty, x.into())));
                let m = optimize(src, "counter", &["coiv"], crate::OptLevel::O2, true);
                assert_eq!(tested_param(body(&m, "counter")), tested, "{src}");
            }
        };
        // Without a step the first pair is merged, whichever is tested.
        let first = [None, Some(0)];
        let same = "jump block1(i, done, next)";
        let further = "jump block1(j, d, next)";
        for ty in [Type::I32, Type::I64] {
            check(ty, 1, same, first);
            check(ty, 0, further, first);
            check(ty, 1, further, [Some(0); 2]);
            // One way back of two is further.
            check(ty, 1, "brif odd, block1(j, d, next), block1(i, done, next)", [Some(0); 2]);
            // Only what can be reached is a way back: a step from elsewhere
            // is none, and one on the way back counts whatever else comes in.
            check(ty, 1, "jump block1(i, done, next)\nblock5:\n  jump block1(j, d, next)", first);
            check(ty, 1, "jump block1(i, done, next)\nblock5:\n  brif odd, block1(j, d, next), block3", first);
            check(ty, 1, "jump block1(j, d, next)\nblock5:\n  jump block1(i, done, next)", [Some(0); 2]);
        }
        // Two halves of the range of a counter are no step, in that width.
        check(Type::I32, i32::MIN.into(), further, first);
        check(Type::I64, i64::MIN, further, first);
        check(Type::I64, i32::MIN.into(), further, [Some(0); 2]);
    }

    #[test]
    fn offsets_of_two_counters_wrap() {
        let from = |ty: &str, i0: i64, d0: i64| {
            TWO_COUNTERS
                .replace("brif odd, block1(i0, d0), block1(i1, d1)", "jump block1(i0, d0)")
                .replace("ugt n, i", "ne n, i")
                .replace("i0 = iconst.i64 1", &format!("i0 = iconst.i64 {i0}"))
                .replace("d0 = iconst.i64 0", &format!("d0 = iconst.i64 {d0}"))
                .replace("i64", ty)
        };
        // The smallest signed offset is its own negation; the others leave
        // the range of the type between the two counters.
        for (i0, d0) in [(0, i64::MIN), (i64::MIN, 0), (i64::MIN, i64::MAX), (i64::MAX, i64::MIN), (-2, 3)] {
            let inputs = [0, 1, 2, 9].map(|k| (i0 as u64).wrapping_add(k));
            check_two(&from("i64", i0, d0), Type::I64, true, &inputs);
        }
        for (i0, d0) in [(0, i32::MIN), (i32::MIN, 0), (i32::MIN, i32::MAX), (i32::MAX, i32::MIN), (-2, 3)] {
            let inputs = [0, 1, 2, 9].map(|k| (i0 as u32).wrapping_add(k).into());
            check_two(&from("i32", i0.into(), d0.into()), Type::I32, true, &inputs);
        }
    }

    #[test]
    fn counters_of_two_widths_are_only_one_without_an_offset() {
        // `low` is tested and starts at the low word of `wide`, or off it.
        // Both cross 2^32 on the way.
        let src = r#"
func @counter(i32) -> i64 export {
block0(n: i32):
  w0 = iconst.i64 8589934588
  l0 = iconst.i32 -4
  step = iconst.i64 1
  low_step = iconst.i32 1
  jump block1(w0, l0)
block1(wide: i64, low: i32):
  more = icmp ne n, low
  brif more, block2, block3
block2:
  a = iadd wide, step
  b = iadd low, low_step
  jump block1(a, b)
block3:
  word = uext.i64 low
  three = iconst.i64 3
  scaled = imul wide, three
  r = bxor scaled, word
  return r
}"#;
        let inputs = [-4, -3, -1, 0, 1, 5].map(Val::i32);
        check_counter(src, &[Type::I64], &inputs);
        check_counter(&src.replace("iconst.i32 -4", "iconst.i32 -5"), &[Type::I64, Type::I32], &inputs);
        // The steps agree in the low word only.
        check_counter(&src.replace("step = iconst.i64 1\n", "step = iconst.i64 4294967297\n"), &[Type::I64], &inputs);
    }

    #[test]
    fn counters_that_start_at_an_invoke() {
        let inputs = [0, 1, 2, 3, 8, 33];
        for entry in ["invoke block1(i0, d0), unwind block5", "invoke block4, unwind block1(i0, d0)"] {
            let src = TWO_COUNTERS
                .replace("func @counter", "unwind\nfunc @noop(i64) local {\nblock0(x: i64):\n  return\n}\nfunc @counter")
                .replace("brif odd, block1(i0, d0), block1(i1, d1)", &format!("call @noop(n)\n  {entry}"))
                .replace("  return r\n}", "  return r\nblock4:\n  jump block1(i1, d1)\nblock5: cold\n  pad = landingpad\n  return n\n}");
            let src = if entry.contains("block4") { src.replace("block5: cold\n  pad = landingpad\n  return n\n", "") } else { src.replace("block4:\n  jump block1(i1, d1)\n", "") };
            check_two(&src, Type::I64, true, &inputs);
            let m = optimize(&src, "counter", &["coiv"], crate::OptLevel::O2, true);
            let f = body(&m, "counter");
            assert!(f.invoking_call(f.entry_block().unwrap()).is_some(), "{f}");
        }
    }

    #[test]
    fn the_first_pair_stands_where_no_single_counter_is_tested() {
        let inputs = [0, 1, 2, 3, 8, 33].map(Val::u64);
        let untested = |src: &str, params: usize| {
            check_counter(src, &vec![Type::I64; params], &inputs);
            let m = optimize(src, "counter", &["coiv"], crate::OptLevel::O2, true);
            assert_eq!(tested_param(body(&m, "counter")), None, "{src}");
        };
        // The bound is computed in the loop.
        untested(&TWO_COUNTERS.replace("  more = icmp ugt n, i\n", "  bound = bxor n, one\n  more = icmp ugt bound, i\n"), 1);
        // Both arms stay in the loop, which another test leaves.
        let inner = TWO_COUNTERS
            .replace("brif more, block2, block3", "brif more, block2, block4")
            .replace("block3:\n", "block4:\n  far = icmp ugt i, n\n  brif far, block3, block2\nblock3:\n");
        untested(&inner, 1);
        // Two params are compared.
        for test in ["ugt high, i", "ult i, high"] {
            let closing = TWO_COUNTERS
                .replace("(i0, d0)", "(i0, d0, n)")
                .replace("(i1, d1)", "(i1, d1, n)")
                .replace("done: i64)", "done: i64, high: i64)")
                .replace("ugt n, i", test)
                .replace("  jump block1(j, d)", "  h = isub high, one\n  jump block1(j, d, h)");
            check_counter(&closing, &[Type::I64; 2], &inputs);
            let m = optimize(&closing, "counter", &["coiv"], crate::OptLevel::O2, true);
            // `done` and `high` are left: `i` is a sum in the test.
            assert_eq!(tested_param(body(&m, "counter")), Some(1), "{closing}");
        }
        // No loop at all: constants that meet at a join.
        let join = TWO_COUNTERS.replace("brif more, block2, block3", "brif more, block2(i), block2(done)");
        let join = join.replace("block2:\n  j = iadd i, one\n  d = iadd done, one\n  jump block1(j, d)\nblock3:\n", "block2(x: i64):\n");
        check_counter(&join.replace("bxor scaled, i", "bxor scaled, x"), &[Type::I64, Type::I64], &inputs);
    }

    #[test]
    fn equal_addresses_of_different_origin_stay_two_params() {
        // `p` and `q` are the same number in the loop, which says nothing
        // about the objects they may access.
        let src = r#"
func @copy(i64, i64, i64) -> i64 export {
block0(p0: i64, q0: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  step = iconst.i64 8
  same = icmp eq p0, q0
  brif same, block1(one, p0, q0, zero), block3(zero)
block1(i: i64, p: i64, q: i64, done: i64):
  more = icmp uge n, i
  brif more, block2, block3(done)
block2:
  x = load.i64 notrap p
  y = iadd x, i
  store notrap y, q
  j = iadd i, one
  np = iadd p, step
  nq = iadd q, step
  d = iadd done, one
  jump block1(j, np, nq, d)
block3(r: i64):
  return r
}"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        let run = |m: &Module, apart: u64, n: u64| {
            let mut vm = Interpreter::new(m);
            let base = vm.mem.malloc(512).unwrap();
            for (k, b) in vm.mem.slice_mut(base, 512).unwrap().iter_mut().enumerate() {
                *b = k as u8;
            }
            let r = vm.call("copy", &[Val::u64(base), Val::u64(base + apart), Val::u64(n)]).unwrap();
            (r[0].as_u64(), vm.mem.slice(base, 512).unwrap().to_vec())
        };
        let coiv = optimize(src, "copy", &["coiv"], crate::OptLevel::O2, true);
        let f = body(&coiv, "copy");
        // Only `done` goes.
        let (h, t) = (f.layout[1], f.layout[2]);
        assert_eq!(f.block_params(h).len(), 3, "{f}");
        assert_eq!(tested_param(f), Some(0), "{f}");
        let addrs: Vec<Value> = f.block_insts(t).iter().filter_map(|&i| match *f.inst(i) {
            InstData::Load { addr, .. } | InstData::Store { addr, .. } => Some(f.resolve(addr)),
            _ => None,
        }).collect();
        assert_eq!(addrs, f.block_params(h)[1..], "{f}");
        let mut all = vec![coiv];
        for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
            for x86_64 in [true, false] {
                all.push(optimize(src, "copy", crate::pipeline_late(level), level, x86_64));
            }
        }
        for m in &all {
            for n in [0, 1, 2, 3, 4, 5, 8, 9, 17, 31] {
                for apart in [0, 256] {
                    assert_eq!(run(&orig, apart, n), run(m, apart, n), "n {n} apart {apart}\n{}", body(m, "copy"));
                }
            }
        }
    }

    #[test]
    fn addresses_a_constant_apart_keep_the_first_pair() {
        let src = r#"
func @counter(i64) -> i64 export {
block0(base: i64):
  step = iconst.i64 8
  size = iconst.i64 64
  next = iadd base, step
  end = iadd base, size
  jump block1(next, base)
block1(right: i64, gap: i64):
  more = icmp ne right, end
  brif more, block2, block3
block2:
  a = iadd right, step
  b = iadd gap, step
  jump block1(a, b)
block3:
  r = bxor right, gap
  return r
}"#;
        let inputs = [0, 64, u64::MAX - 11].map(Val::u64);
        check_counter(src, &[Type::I64], &inputs);
        let m = optimize(src, "counter", &["coiv"], crate::OptLevel::O2, true);
        assert_eq!(tested_param(body(&m, "counter")), None);
    }
}
