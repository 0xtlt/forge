//! Narrow loop counters become 64-bit ones (`wide_iv`).
//!
//! ```text
//! p: jump h(0)                       p: top = uext.i64 (smax n, 0)
//!                                       jump h(0)
//! h(i: i32): c = icmp slt i, n       h(w: i64): c = icmp ult w, top
//!            brif c, b, exit    =>              brif c, b, exit
//! b: x = sext.i64 i                  b: addr = iadd a, (ishl w, 2)
//!    addr = iadd a, (ishl x, 2)         ..
//!    i2 = iadd i, 1                     w2 = iadd w, 1
//!    jump h(i2)                         jump h(w2)
//! ```
//! C indexes arrays with `int`, so the address in such a loop is computed
//! from an extension of the counter. Forge's integers wrap, so no pass can
//! tell how the extension moves from one iteration to the next: the loop is
//! neither vectorized nor recognized as a copy or a fill, and x86-64 runs a
//! `movslq` on every trip.
//!
//! The extension of a counter is a counter of its own as long as the narrow
//! addition does not wrap, which the loop's own tests show. Every back edge
//! must add a positive constant `s` to the param `i`, and either
//!
//! * a branch on the way to the back edge says `i < n` (then `i + 1` is at
//!   most `n`, whatever `n` is; a larger step needs a constant `n`), or
//! * every value that reaches the header is small enough: a constant on the
//!   way in, and `i + s < n` on the back edge (a loop tested at the bottom).
//!
//! A signed test shows it for `sext`, an unsigned one for `uext`. Where the
//! signed counter starts at constants of at least zero, it is never negative:
//! the two extensions are then the same value, and the test `i < n` becomes
//! the unsigned `w < max(n, 0)`, the form of a loop over a `size_t`.
//!
//! What still needs the narrow counter reads the low bits of the wide one.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::{self, iconst_of, incoming_edges, make_const, make1};

/// Most counters widened per function.
const MAX_COUNTERS: usize = 64;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if f.ptr_32 || cx.decls.ptr_32 {
        return false;
    }
    // Block params with an extension to 64 bits, in order of appearance.
    let mut found: SmallVec<[Value; 8]> = SmallVec::new();
    for (_, i) in f.layout_insts() {
        if let Some((p, _)) = extension(f, i)
            && matches!(f.value_def(p), ValueDef::Param(b, _) if Some(b) != f.entry_block())
            && !found.contains(&p)
            && found.len() < MAX_COUNTERS
        {
            found.push(p);
        }
    }
    if found.is_empty() {
        return false;
    }
    let mut changed = false;
    for p in found {
        // (Another counter of the same loop may have been replaced.)
        if let Some(c) = plan(f, p) {
            widen(f, &c);
            util::resolve_aliases(f);
            changed = true;
        }
    }
    changed
}

/// The operand of an extension of a narrower integer to 64 bits, and whether
/// it copies the sign.
fn extension(f: &Function, i: Inst) -> Option<(Value, bool)> {
    let InstData::Unary { op: op @ (UnaryOp::Sext | UnaryOp::Uext), ty: Type::I64, arg } = *f.inst(i) else { return None };
    let x = f.resolve(arg);
    matches!(f.value_type(x), Type::I8 | Type::I16 | Type::I32).then_some((x, op == UnaryOp::Sext))
}

/// A counter to widen.
struct Counter {
    header: Block,
    param: Value,
    step: u128,
    /// The wide counter is the sign extension of the narrow one, not its
    /// zero extension.
    signed: bool,
    /// Signed and never negative: both extensions are the same.
    nonneg: bool,
    /// Edges into the loop.
    entries: SmallVec<[(Inst, u32); 4]>,
    /// Back edges, and the next value of the counter on each.
    backs: SmallVec<[(Inst, u32, Value); 4]>,
    tests: SmallVec<[Test; 4]>,
}

/// A comparison to make on the wide counter: the instruction, the next value
/// if it is that one's, the predicate with the counter on its left, the bound.
type Test = (Inst, Option<Value>, IntCC, Value);

/// What `cond` being `side` says about `x`: `x < bound` or `x <= bound`.
fn upper_bound(f: &Function, cond: Value, side: bool, x: Value) -> Option<(IntCC, Value)> {
    let &InstData::Icmp { cc, args: [a, b] } = f.value_inst_data(cond)? else { return None };
    let (a, b) = (f.resolve(a), f.resolve(b));
    let (cc, bound) = if a == x { (cc, b) } else if b == x { (cc.swap(), a) } else { return None };
    let cc = if side { cc } else { cc.inverse() };
    matches!(cc, IntCC::Slt | IntCC::Sle | IntCC::Ult | IntCC::Ule).then_some((cc, bound))
}

/// `x + step` does not wrap, as a signed or an unsigned number, when `x cc bound`.
fn step_fits(f: &Function, (cc, bound): (IntCC, Value), step: u128, signed: bool) -> bool {
    if cc.is_signed() != signed {
        return false;
    }
    let ty = f.value_type(bound);
    let max = largest(ty, signed);
    let below = i128::from(matches!(cc, IntCC::Slt | IntCC::Ult));
    let bound = iconst_of(f, bound).map_or(max, |(_, k)| number(ty, k, signed));
    bound - below + step as i128 <= max
}

/// The largest number of type `ty`.
fn largest(ty: Type, signed: bool) -> i128 {
    (1i128 << (ty.bits() - u32::from(signed))) - 1
}

/// The bits `k` of type `ty` as a number.
fn number(ty: Type, k: u128, signed: bool) -> i128 {
    if signed { util::sext(ty, k) } else { util::mask(ty, k) as i128 }
}

fn plan(f: &Function, param: Value) -> Option<Counter> {
    let ValueDef::Param(header, k) = f.value_def(param) else { return None };
    let ty = f.value_type(param);
    let a = util::analyses_loops(f);
    let l = a.li().loops.iter().find(|l| l.header == header)?;
    let mut in_loop = BitSet::new(f.blocks.len());
    for &b in &l.blocks {
        in_loop.insert(b.index());
    }
    let blocks = util::inst_blocks(f);
    let inside = |i: Inst| blocks[i.index()].is_valid() && in_loop.contains(blocks[i.index()].index());
    // An extension in the loop makes it worthwhile.
    let (mut sexts, mut uexts) = (false, false);
    for &b in &l.blocks {
        for &i in f.block_insts(b) {
            match extension(f, i) {
                Some((x, true)) if x == param => sexts = true,
                Some((x, false)) if x == param => uexts = true,
                _ => {}
            }
        }
    }
    if !sexts && !uexts {
        return None;
    }
    let mut entries: SmallVec<[(Inst, u32); 4]> = SmallVec::new();
    let mut backs: SmallVec<[(Inst, u32, Value); 4]> = SmallVec::new();
    let mut step = None;
    for &(t, e) in &incoming_edges(f)[header.index()] {
        // (Values go in front of the branch. The result of an `invoke` is not there yet.)
        if !matches!(f.inst(t), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. }) {
            return None;
        }
        if !inside(t) {
            entries.push((t, e));
            continue;
        }
        let next = f.resolve(*f.list(util::edge(f, t, e as usize).args).get(k as usize)?);
        let &InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = f.value_inst_data(next)? else { return None };
        let (x, y) = (f.resolve(x), f.resolve(y));
        let by = if x == param { y } else if y == param { x } else { return None };
        let (_, by) = iconst_of(f, by)?;
        if by == 0 || util::sext(ty, by) < 0 || step.is_some_and(|s| s != by) {
            return None;
        }
        step = Some(by);
        backs.push((t, e, next));
    }
    let step = step?;
    if entries.is_empty() {
        return None;
    }
    let start = |&(t, e): &(Inst, u32)| f.list(util::edge(f, t, e as usize).args).get(k as usize).map(|&v| f.resolve(v));
    let starts = |signed: bool, ok: &dyn Fn(i128) -> bool| {
        entries.iter().all(|x| start(x).and_then(|v| iconst_of(f, v)).is_some_and(|(_, c)| ok(number(ty, c, signed))))
    };
    // Whether the counter never wraps on the way round, seen as signed or not.
    let exact = |signed: bool| {
        let known = |from: Block, x: Value| {
            crate::coiv::facts(f, &a, from, Some(header), |c, side| {
                upper_bound(f, c, side, x).is_some_and(|b| step_fits(f, b, step, signed))
            })
        };
        if backs.iter().all(|&(t, _, _)| known(blocks[t.index()], param)) {
            return true;
        }
        starts(signed, &|c| c + step as i128 <= largest(ty, signed))
            && backs.iter().all(|&(t, _, next)| {
                let on_edge = match *f.inst(t) {
                    InstData::Brif { cond, then_dest, else_dest } if then_dest.block != else_dest.block => {
                        upper_bound(f, f.resolve(cond), then_dest.block == header, next).is_some_and(|b| step_fits(f, b, step, signed))
                    }
                    _ => false,
                };
                on_edge || known(blocks[t.index()], next)
            })
    };
    let nonneg = starts(true, &|c| c >= 0);
    let (signed, nonneg) = if (sexts || (uexts && nonneg)) && exact(true) {
        (true, nonneg)
    } else if uexts && exact(false) {
        (false, false)
    } else {
        return None;
    };
    // The loop's tests of the counter against what it does not change.
    let mut tests = SmallVec::new();
    for &b in &l.blocks {
        for &i in f.block_insts(b) {
            let InstData::Icmp { cc, args: [x, y] } = *f.inst(i) else { continue };
            let (x, y) = (f.resolve(x), f.resolve(y));
            // The next value is known not to have wrapped where the back edge leaves.
            let next = |v: Value| backs.iter().any(|&(t, _, n)| n == v && blocks[t.index()] == b);
            let counter = |v: Value| if v == param { Some(None) } else { next(v).then_some(Some(v)) };
            let (of, cc, bound) = match (counter(x), counter(y)) {
                (Some(of), None) => (of, cc, y),
                (None, Some(of)) => (of, cc.swap(), x),
                _ => continue,
            };
            // Signed and unsigned order are the same from zero up.
            let ordered = matches!(cc, IntCC::Eq | IntCC::Ne) || cc.is_signed() == signed || (signed && nonneg);
            let outside = match f.value_def(bound) {
                _ if iconst_of(f, bound).is_some() => true,
                ValueDef::Param(b, _) => !in_loop.contains(b.index()),
                ValueDef::Result(d, _) => blocks[d.index()].is_valid() && !inside(d) && !f.inst(d).is_terminator(),
                ValueDef::Alias(_) => false,
            };
            if ordered && outside {
                tests.push((i, of, cc, bound));
            }
        }
    }
    Some(Counter { header, param, step, signed, nonneg, entries, backs, tests })
}

fn widen(f: &mut Function, c: &Counter) {
    let ty = f.value_type(c.param);
    let k = f.block_params(c.header).iter().position(|&p| p == c.param).expect("a param of the header");
    let wide = f.append_block_param(c.header, Type::I64);
    let wide_const = |f: &mut Function, bits: u128, signed: bool| {
        make_const(f, Type::I64, util::mask(Type::I64, number(ty, bits, signed) as u128)).expect("integer constant")
    };
    let extend = |f: &mut Function, v: Value, signed: bool| {
        let op = if signed { UnaryOp::Sext } else { UnaryOp::Uext };
        make1(f, InstData::Unary { op, ty: Type::I64, arg: v }, Type::I64)
    };
    // The way in.
    for &(t, e) in &c.entries {
        let v = f.resolve(f.list(util::edge(f, t, e as usize).args)[k]);
        let (i, w) = match iconst_of(f, v) {
            Some((_, bits)) => wide_const(f, bits, c.signed),
            None => extend(f, v, c.signed),
        };
        before(f, t, &[i]);
        util::append_edge_args(f, t, e as usize, &[w]);
    }
    // The way round: each next value has a wide one beside it.
    let mut nexts: SmallVec<[(Value, Value); 4]> = SmallVec::new();
    for &(t, e, next) in &c.backs {
        let w = match nexts.iter().find(|n| n.0 == next) {
            Some(n) => n.1,
            None => {
                let (si, s) = make_const(f, Type::I64, c.step).expect("integer constant");
                let (add, w) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [wide, s] }, Type::I64);
                let at = f.value_inst(next).expect("an addition");
                before(f, at, &[si, add]);
                nexts.push((next, w));
                w
            }
        };
        util::append_edge_args(f, t, e as usize, &[w]);
    }
    // The tests.
    let mut bounds: SmallVec<[(Value, bool, bool, Value); 4]> = SmallVec::new();
    for &(i, of, cc, bound) in &c.tests {
        let x = of.map_or(wide, |n| nexts.iter().find(|w| w.0 == n).expect("a next value").1);
        let constant = iconst_of(f, bound).map(|(_, k)| k);
        // `i < n` from zero up is `i < max(n, 0)`, unsigned.
        let clamp = c.signed
            && c.nonneg
            && matches!(cc, IntCC::Slt | IntCC::Sge)
            && constant.map_or(ty == Type::I32, |k| util::sext(ty, k) >= 0);
        let signed = match cc {
            IntCC::Eq | IntCC::Ne => c.signed,
            _ => cc.is_signed(),
        };
        let top = match bounds.iter().find(|b| (b.0, b.1, b.2) == (bound, signed, clamp)) {
            Some(b) => b.3,
            None => {
                let top = match constant {
                    Some(k) => {
                        let (ki, top) = wide_const(f, k, signed);
                        before(f, i, &[ki]);
                        top
                    }
                    None => {
                        let mut new: SmallVec<[Inst; 3]> = SmallVec::new();
                        let v = if clamp {
                            let (zi, z) = make_const(f, ty, 0).expect("integer constant");
                            let (mi, m) = make1(f, InstData::Binary { op: BinaryOp::Smax, args: [bound, z] }, ty);
                            new.extend([zi, mi]);
                            m
                        } else {
                            bound
                        };
                        let (ti, top) = extend(f, v, signed && !clamp);
                        new.push(ti);
                        after_def(f, bound, &new);
                        top
                    }
                };
                // (A constant stands where its test is.)
                if constant.is_none() {
                    bounds.push((bound, signed, clamp, top));
                }
                top
            }
        };
        let cc = match cc {
            IntCC::Slt if clamp => IntCC::Ult,
            IntCC::Sge if clamp => IntCC::Uge,
            _ => cc,
        };
        *f.inst_mut(i) = InstData::Icmp { cc, args: [x, top] };
    }
    // The extensions are the wide counter.
    let exts: SmallVec<[Inst; 8]> = f
        .layout_insts()
        .filter(|&(_, i)| extension(f, i).is_some_and(|(x, signed)| x == c.param && (signed == c.signed || (c.signed && c.nonneg))))
        .map(|(_, i)| i)
        .collect();
    for i in exts {
        let r = f.first_result(i);
        f.replace_uses(r, wide);
    }
    // Everything else reads its low bits.
    let (ti, low) = make1(f, InstData::Unary { op: UnaryOp::Trunc, ty, arg: wide }, ty);
    f.blocks[c.header.index()].insts.insert(0, ti);
    let edges: SmallVec<[(Inst, u32); 8]> = c.entries.iter().copied().chain(c.backs.iter().map(|&(t, e, _)| (t, e))).collect();
    let keep: SmallVec<[bool; 8]> = (0..f.block_params(c.header).len()).map(|n| n != k).collect();
    util::remove_block_params(f, c.header, &keep, &edges);
    f.replace_uses(c.param, low);
}

/// Places `new` in front of instruction `at`.
fn before(f: &mut Function, at: Inst, new: &[Inst]) {
    let (b, n) = position(f, at);
    f.blocks[b.index()].insts.splice(n..n, new.iter().copied());
}

/// Places `new` right after `v` is computed.
fn after_def(f: &mut Function, v: Value, new: &[Inst]) {
    let (b, n) = match f.value_def(v) {
        ValueDef::Param(b, _) => (b, 0),
        ValueDef::Result(i, _) => {
            let (b, n) = position(f, i);
            (b, n + 1)
        }
        ValueDef::Alias(_) => unreachable!("a resolved value"),
    };
    f.blocks[b.index()].insts.splice(n..n, new.iter().copied());
}

fn position(f: &Function, at: Inst) -> (Block, usize) {
    f.layout
        .iter()
        .find_map(|&b| f.block_insts(b).iter().position(|&i| i == at).map(|n| (b, n)))
        .expect("a placed instruction")
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};

    /// Runs the pass on `@f` and compares the results for every `i8`.
    /// Returns whether it did something.
    fn check(src: &str) -> bool {
        let before = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = after.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &after.decls, level: crate::OptLevel::O2, attrs: None };
        let changed = crate::run_pass("wide_iv", after.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&after).unwrap_or_else(|e| panic!("{e}\n{after}"));
        for n in i8::MIN..=i8::MAX {
            let run = |m: &Module| run_outcome(m, id, &[Val::i8(n)], 4000);
            check_refines(&run(&before), &run(&after)).unwrap_or_else(|e| panic!("n = {n}: {e}\n{before}\n{after}"));
        }
        if changed {
            let f = after.body(id).unwrap();
            let narrow = f.layout.iter().skip(1).any(|&b| f.block_params(b).iter().any(|&p| f.value_type(p) == Type::I8));
            assert!(!narrow, "a narrow counter is left\n{f}");
        }
        changed
    }

    /// `for (i = start; i cc n; i += step) s += (i64) i;`, then `s + i`.
    fn top_tested(cc: &str, ext: &str, start: i8, step: i8) -> String {
        format!(
            "func @f(i8) -> i64 local {{\nblock0(n: i8):\n  start = iconst.i8 {start}\n  zero = iconst.i64 0\n  jump block1(start, zero)\n\
             block1(i: i8, s: i64):\n  c = icmp {cc} i, n\n  brif c, block2, block3\n\
             block2:\n  x = {ext}.i64 i\n  seven = iconst.i64 7\n  t = imul s, seven\n  u = iadd t, x\n  by = iconst.i8 {step}\n  j = iadd i, by\n  jump block1(j, u)\n\
             block3:\n  y = {ext}.i64 i\n  r = iadd s, y\n  return r\n}}\n"
        )
    }

    /// `do s += (i64) i; while ((i += step) cc n);`
    fn bottom_tested(cc: &str, ext: &str, start: i8, step: i8) -> String {
        format!(
            "func @f(i8) -> i64 local {{\nblock0(n: i8):\n  start = iconst.i8 {start}\n  zero = iconst.i64 0\n  jump block1(start, zero)\n\
             block1(i: i8, s: i64):\n  x = {ext}.i64 i\n  seven = iconst.i64 7\n  t = imul s, seven\n  u = iadd t, x\n  by = iconst.i8 {step}\n  j = iadd i, by\n  \
             c = icmp {cc} j, n\n  brif c, block1(j, u), block2\n\
             block2:\n  return u\n}}\n"
        )
    }

    #[test]
    fn counters_that_their_test_bounds() {
        for (cc, ext, start, step, want) in [
            ("slt", "sext", 0, 1, true),
            ("slt", "sext", -100, 1, true),
            ("ult", "uext", 0, 1, true),
            ("ult", "uext", -100, 1, true),
            // Never negative: one extension is the other.
            ("slt", "uext", 0, 1, true),
            ("slt", "uext", 100, 1, true),
            ("slt", "uext", -1, 1, false),
            // The test is of another order than the extension.
            ("ult", "sext", 0, 1, false),
            // `n` may be the largest number, or a step away from it.
            ("sle", "sext", 0, 1, false),
            ("ule", "uext", 0, 1, false),
            ("slt", "sext", 0, 2, false),
            ("ult", "uext", 0, 3, false),
            ("ne", "sext", 0, 1, false),
            ("sgt", "sext", 0, 1, false),
            ("slt", "sext", 0, -1, false),
        ] {
            assert_eq!(check(&top_tested(cc, ext, start, step)), want, "{cc} {ext} {start} {step}");
        }
        for (cc, ext, start, step, want) in [
            ("slt", "sext", 0, 1, true),
            ("slt", "sext", 126, 1, true),
            // The first addition wraps.
            ("slt", "sext", 127, 1, false),
            ("ult", "uext", -1, 1, false),
            ("ult", "uext", 127, 1, true),
            ("slt", "uext", 0, 1, true),
            ("sle", "sext", 0, 1, false),
            ("slt", "sext", 0, 2, false),
            ("ne", "uext", 0, 1, false),
        ] {
            assert_eq!(check(&bottom_tested(cc, ext, start, step)), want, "bottom {cc} {ext} {start} {step}");
        }
    }

    #[test]
    fn a_constant_bound_leaves_room_for_the_step() {
        for (bound, step, want) in [(100, 4, true), (124, 4, true), (125, 4, false), (127, 1, true), (-3, 16, true), (127, 2, false)] {
            for form in [top_tested, bottom_tested] {
                let src = form("slt", "sext", -20, step)
                    .replace("  start = ", &format!("  bound = iconst.i8 {bound}\n  start = "))
                    .replace("slt i, n", "slt i, bound")
                    .replace("slt j, n", "slt j, bound");
                assert_eq!(check(&src), want, "{bound} {step}\n{src}");
            }
        }
    }

    #[test]
    fn a_start_that_is_not_known_needs_the_test_in_front() {
        let from_n = |src: String| src.replace("jump block1(start, zero)", "jump block1(n, zero)").replace("slt i, n", "slt i, top").replace("slt j, n", "slt j, top").replace("  start = ", "  top = iconst.i8 90\n  start = ");
        assert!(check(&from_n(top_tested("slt", "sext", 0, 1))));
        // The first addition is made whatever `n` is.
        assert!(!check(&from_n(bottom_tested("slt", "sext", 0, 1))));
        // It may be negative.
        assert!(!check(&from_n(top_tested("slt", "uext", 0, 1))));
    }

    #[test]
    fn a_bound_that_the_loop_changes_is_no_bound_of_the_wide_counter() {
        // `n` is a param of the loop: the comparison stays narrow.
        let src = "func @f(i8) -> i64 local {\nblock0(n: i8):\n  start = iconst.i8 0\n  zero = iconst.i64 0\n  jump block1(start, zero, n)\n\
                   block1(i: i8, s: i64, m: i8):\n  c = icmp slt i, m\n  brif c, block2, block3\n\
                   block2:\n  x = sext.i64 i\n  u = iadd s, x\n  one = iconst.i8 1\n  j = iadd i, one\n  k = isub m, one\n  jump block1(j, u, k)\n\
                   block3:\n  return s\n}\n";
        let before = forge_ir::parse::parse_module(src).unwrap();
        let mut after = before.clone();
        let cx = PassCtx { decls: &after.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(run(after.bodies[0].as_mut().unwrap(), &cx));
        forge_ir::verify::verify_module(&after).unwrap();
        let id = after.decls.func_by_name("f").unwrap();
        for n in i8::MIN..=i8::MAX {
            let run = |m: &Module| run_outcome(m, id, &[Val::i8(n)], 4000);
            check_refines(&run(&before), &run(&after)).unwrap_or_else(|e| panic!("n = {n}: {e}\n{after}"));
        }
    }

    #[test]
    fn thirty_two_bit_pointers_keep_their_counters() {
        let mut m = forge_ir::parse::parse_module(&top_tested("slt", "sext", 0, 1)).unwrap();
        m.decls.ptr_32 = true;
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(!run(m.bodies[0].as_mut().unwrap(), &cx));
    }
}
