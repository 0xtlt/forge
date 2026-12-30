//! A counter that has left its loop is the bound of the loop.
//!
//! ```text
//! head(i):                              (i starts at one)
//!   more = icmp ult i, n
//!   brif more, body, out                body: jump head(i + 1)
//! out:
//!   brif n, last, none
//! last:  jump join(i)
//! none:  jump join(i - 1)
//! join(len):
//!   ok = icmp ult k, len          =>    ok = icmp ult k, n
//! ```
//! The length of a buffer filled by a loop comes out of that loop as the
//! value of its counter, next to the `n` it was asked to have. Every bounds
//! check after the fill reads the former, every loop over the same range the
//! latter, and both stay in registers for it.
//!
//! The header test is the only way out of the loop to `out`, so `i >= n`
//! holds there. On the way to it `i` was the seed, or one more than a value
//! below `n`, which cannot wrap. So `i` is the larger of the seed and `n`:
//! `n` itself from zero, and from one unless `n` is zero, where `i - 1` is.
//! A param of a join below `out` is `n` if each edge into the join says so.
//!
//! Equal numbers are not equal pointers: an i64 may carry the provenance of
//! an allocation, which the alias analysis follows. Only the operands of
//! unsigned and equality comparisons are exchanged, where no address takes
//! part. Every other use (an argument, a stored value, an address, the
//! numbers a failed bounds check reports) keeps the value it had.

use std::cell::OnceCell;

use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::coiv::{before_loop, base_off, facts, zeroness};
use crate::heapfwd::callee_is;
use crate::util::{self, IncomingEdges};
use crate::PassCtx;

/// Blocks looked at below an exit for joins, and edges into one join.
const MAX_REGION: usize = 8;
const MAX_EDGES: usize = 8;

/// Arguments read on all edges into the joins below one exit. A join with
/// more than are left is skipped.
const MAX_ARGS: usize = 4096;

/// Values looked at to tell an address.
const MAX_ADDRESS_WALK: usize = 16;

/// The counter `i` of a loop, which in `exit` and all it dominates is the
/// larger of `seed` and `n` (unsigned).
#[derive(Clone, Copy, Debug)]
struct Counter {
    i: Value,
    n: Value,
    /// Zero or one.
    seed: u128,
    exit: Block,
}

/// The block param and the bound of the exit test of `b`, as `i <u n` where
/// the loop goes on, and the block it leaves to. `goes_on` tells the arms
/// apart.
fn unit_test(f: &Function, b: Block, goes_on: impl Fn(Block) -> bool) -> Option<(usize, Value, Block)> {
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(f.terminator(b)?) else { return None };
    let &InstData::Icmp { cc, args: [x, y] } = f.value_inst_data(cond)? else { return None };
    let (cc, out) = match (goes_on(then_dest.block), goes_on(else_dest.block)) {
        (true, false) => (cc, else_dest.block),
        (false, true) => (cc.inverse(), then_dest.block),
        _ => return None,
    };
    let (i, n) = match cc {
        IntCC::Ult => (f.resolve(x), f.resolve(y)),
        IntCC::Ugt => (f.resolve(y), f.resolve(x)),
        _ => return None,
    };
    let k = f.block_params(b).iter().position(|&p| p == i)?;
    Some((k, n, out))
}

/// Whether `b` may be a header [`counter`] accepts, without any analysis.
pub(crate) fn may_count(f: &Function, b: Block) -> bool {
    if f.block_params(b).is_empty() {
        return false;
    }
    let Some(InstData::Brif { cond, .. }) = f.terminator(b).map(|t| f.inst(t)) else { return false };
    let Some(InstData::Icmp { cc, args }) = f.value_inst_data(*cond) else { return false };
    matches!(cc, IntCC::Ult | IntCC::Ule | IntCC::Ugt | IntCC::Uge)
        && args.iter().any(|&v| matches!(f.value_def(f.resolve(v)), ValueDef::Param(home, _) if home == b))
}

fn counter(f: &Function, decls: &ModuleDecls, a: &util::Analyses, inc: &IncomingEdges, l: &forge_ir::analysis::Loop) -> Option<Counter> {
    let h = l.header;
    let inside = |b: Block| l.blocks.contains(&b);
    let (k, n, exit) = unit_test(f, h, inside)?;
    let i = f.block_params(h)[k];
    let ty = f.value_type(i);
    if !ty.is_int() || ty.bits() > 64 || !before_loop(f, h, n) || is_address(f, decls, n) {
        return None;
    }
    // One way in, one way back, and one into the exit (the header's).
    let (&[p, q], &[e0, e1]) = (a.cfg.preds(h), &inc[h.index()]) else { return None };
    if inside(p) == inside(q) || inc[exit.index()].len() != 1 {
        return None;
    }
    let mut seed = None;
    let mut steps = false;
    for (t, e) in [e0, e1] {
        if !matches!(f.inst(t), InstData::Jump { .. } | InstData::Brif { .. }) {
            return None;
        }
        let back = f.terminator(if inside(p) { p } else { q }) == Some(t);
        let arg = f.list(util::edge(f, t, e as usize).args)[k];
        if back {
            let (base, off) = base_off(f, arg);
            steps = base == i && util::mask(ty, off as i128 as u128) == 1;
        } else {
            seed = util::iconst_of(f, arg).map(|(_, s)| s).filter(|&s| s <= 1);
        }
    }
    steps.then_some(Counter { i, n, seed: seed?, exit })
}

/// `v` is an address as far as a short walk can tell. Any operand of a sum
/// may be the address in it.
fn is_address(f: &Function, decls: &ModuleDecls, v: Value) -> bool {
    let mut todo: SmallVec<[Value; MAX_ADDRESS_WALK]> = SmallVec::from_slice(&[v]);
    for _ in 0..MAX_ADDRESS_WALK {
        let Some(v) = todo.pop() else { return false };
        let v = f.resolve(v);
        if let ValueDef::Param(b, k) = f.value_def(v) {
            let k = u32::from(k);
            if f.entry_block() == Some(b)
                && (f.noalias_args.contains(&k) || f.deref_args.iter().chain(&f.ro_args).any(|a| a.0 == k))
            {
                return true;
            }
            continue;
        }
        match f.value_inst_data(v) {
            Some(
                InstData::StackAddr { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::Unary { op: UnaryOp::NonNull, .. },
            ) => return true,
            Some(&InstData::Call { callee, .. })
                if ["__rust_alloc", "__rust_alloc_zeroed", "__rust_realloc"].iter().any(|name| callee_is(decls, callee, name)) =>
            {
                return true;
            }
            Some(&InstData::Unary { op: UnaryOp::Bitcast, arg, .. }) => todo.push(arg),
            Some(&InstData::Binary { op: BinaryOp::Iadd, args }) => todo.extend(args),
            Some(&InstData::Binary { op: BinaryOp::Isub, args: [x, _] }) => todo.push(x),
            _ => {}
        }
    }
    // Too long to tell.
    !todo.is_empty()
}

/// What a value says of the bound of a counter.
enum Says {
    /// It is the bound.
    Bound,
    /// It is this block param.
    Param(Value),
    Nothing,
}

/// What `v` says of `c.n` where `zero` tells if `c.n` is zero there (`None`
/// if that is not known).
fn says(f: &Function, c: &Counter, v: Value, zero: impl FnOnce() -> Option<bool>) -> Says {
    let bound = |is: bool| if is { Says::Bound } else { Says::Nothing };
    let v = f.resolve(v);
    if v == c.n {
        return Says::Bound;
    }
    let ty = f.value_type(c.n);
    if let Some((_, k)) = util::iconst_of(f, v) {
        return bound(k == 0 && zero() == Some(true));
    }
    let (base, off) = base_off(f, v);
    let off = util::mask(ty, off as i128 as u128);
    if base == c.i {
        return bound(match (c.seed, off) {
            (0, 0) => true,
            (1, 0) => zero() == Some(false),
            (1, off) if off == util::mask(ty, u128::MAX) => zero() == Some(true),
            _ => false,
        });
    }
    match f.value_def(base) {
        _ if off != 0 => Says::Nothing,
        _ if base == c.n => Says::Bound,
        ValueDef::Param(..) => Says::Param(base),
        _ => Says::Nothing,
    }
}

/// Whether `n` is zero in `b`, as far as the branches above say.
fn zero_in(f: &Function, a: &util::Analyses, cx: &PassCtx, n: Value, b: Block) -> Option<bool> {
    if util::known_nonzero(f, cx.decls, n) {
        return Some(false);
    }
    let mut zero = None;
    facts(f, a, b, None, |c, side| {
        zero = zeroness(f, c, side, n);
        zero.is_some()
    });
    zero
}

/// An edge into a join.
struct Way<'f> {
    from: Block,
    args: &'f [Value],
    /// Whether the bound is zero on it, if known: looked up when the first
    /// argument asks.
    zero: OnceCell<Option<bool>>,
}

/// The params of the joins shortly below the exit of `c` that are `c.n` on
/// every edge into them.
///
/// One join may feed another, or itself. Each argument is read once: it is
/// the bound, or is if some other param is, which counts as open until that
/// param is proven. Params that only wait for each other stay open.
fn joins(f: &Function, a: &util::Analyses, cx: &PassCtx, inc: &IncomingEdges, home: &[Block], c: &Counter) -> Vec<Value> {
    let mut region: SmallVec<[Block; MAX_REGION]> = SmallVec::from_slice(&[c.exit]);
    let mut next = 0;
    while let Some(&b) = region.get(next) {
        next += 1;
        for &s in a.cfg.succs(b) {
            if region.len() < MAX_REGION && !region.contains(&s) && a.dt().dominates(c.exit, s) {
                region.push(s);
            }
        }
    }
    let ty = f.value_type(c.n);
    let mut proven: Vec<Value> = Vec::new();
    // Params with open arguments and how many, and by param the ones whose
    // arguments wait for it (once for each).
    let mut open: Vec<(Value, u32)> = Vec::new();
    let mut waiting: FxHashMap<Value, SmallVec<[u32; 2]>> = FxHashMap::default();
    let mut left = MAX_ARGS;
    for &b in &region {
        let (edges, params) = (&inc[b.index()], f.block_params(b));
        let args = edges.len() * params.len();
        if args == 0 || edges.len() > MAX_EDGES || args > left {
            continue;
        }
        left -= args;
        let mut ways: SmallVec<[Way; MAX_EDGES]> = SmallVec::new();
        for &(t, e) in edges {
            let from = home[t.index()];
            if from == Block::INVALID || !a.dt().is_reachable(from) || !a.dt().dominates(c.exit, from) {
                break;
            }
            let own = match *f.inst(t) {
                InstData::Jump { .. } => None,
                InstData::Brif { cond, .. } => zeroness(f, f.resolve(cond), e == 0, c.n),
                _ => break,
            };
            let zero = own.map_or_else(OnceCell::new, |z| OnceCell::from(Some(z)));
            ways.push(Way { from, args: f.list(util::edge(f, t, e as usize).args), zero });
        }
        if ways.len() != edges.len() {
            continue;
        }
        for (k, &p) in params.iter().enumerate() {
            if f.value_type(p) != ty {
                continue;
            }
            let mut on: SmallVec<[Value; MAX_EDGES]> = SmallVec::new();
            let every = ways.iter().all(|w| {
                match says(f, c, w.args[k], || *w.zero.get_or_init(|| zero_in(f, a, cx, c.n, w.from))) {
                    Says::Bound => true,
                    Says::Param(q) => {
                        on.push(q);
                        true
                    }
                    Says::Nothing => false,
                }
            });
            if !every {
                continue;
            }
            if on.is_empty() {
                proven.push(p);
                continue;
            }
            on.iter().for_each(|&q| waiting.entry(q).or_default().push(open.len() as u32));
            open.push((p, on.len() as u32));
        }
    }
    let mut next = 0;
    while let Some(p) = proven.get(next) {
        next += 1;
        for at in waiting.remove(p).unwrap_or_default() {
            let (q, args) = &mut open[at as usize];
            *args -= 1;
            if *args == 0 {
                proven.push(*q);
            }
        }
    }
    proven
}

/// Compares with the bound of a loop in place of the counter that reached it.
pub(crate) fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !f.layout.iter().skip(1).any(|&b| may_count(f, b)) {
        return false;
    }
    let a = util::analyses_loops(f);
    let headers = a.li().loops.iter().filter(|l| may_count(f, l.header));
    let mut has_inc = false;
    let counters: SmallVec<[Counter; 4]> = headers
        .filter_map(|l| {
            has_inc = true;
            counter(f, cx.decls, &a, a.incoming(f), l)
        })
        .collect();
    if !has_inc || counters.is_empty() {
        return false;
    }
    let inc = a.incoming(f);
    let home = util::inst_blocks(f);
    // What each value is known to equal: everywhere for the param of a join,
    // below the exit of its loop for a counter.
    let mut by_param: FxHashMap<Value, usize> = FxHashMap::default();
    let mut by_counter: FxHashMap<Value, usize> = FxHashMap::default();
    for (at, c) in counters.iter().enumerate() {
        by_counter.insert(c.i, at);
        for p in joins(f, &a, cx, inc, &home, c) {
            by_param.insert(p, at);
        }
    }
    let mut changed = false;
    for b in f.layout.clone() {
        if !a.dt().is_reachable(b) {
            continue;
        }
        for at in 0..f.block_insts(b).len() {
            let i = f.block_insts(b)[at];
            let InstData::Icmp { cc, mut args } = *f.inst(i) else { continue };
            if !matches!(cc, IntCC::Eq | IntCC::Ne | IntCC::Ult | IntCC::Ule | IntCC::Ugt | IntCC::Uge) {
                continue;
            }
            let bound = |v: Value| {
                let v = f.resolve(v);
                if let Some(&at) = by_param.get(&v) {
                    return Some(counters[at].n);
                }
                let c = &counters[*by_counter.get(&base_off(f, v).0)?];
                (a.dt().dominates(c.exit, b) && matches!(says(f, c, v, || zero_in(f, &a, cx, c.n, b)), Says::Bound)).then_some(c.n)
            };
            let new = args.map(bound);
            let same = (0..2).all(|k| new[k].is_none_or(|n| n == f.resolve(args[k])));
            if same || args.iter().any(|&v| is_address(f, cx.decls, v)) {
                continue;
            }
            for k in 0..2 {
                args[k] = new[k].unwrap_or(args[k]);
            }
            *f.inst_mut(i) = InstData::Icmp { cc, args };
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};

    /// A loop that counts from one to `n`, the length it leaves behind, and
    /// two bounds checks against that length. A failed check reports the
    /// index and the length.
    const CHECKED: &str = r#"
func @report(i64, i64) -> i64 local {
block0(at: i64, len: i64):
  by = iconst.i64 13
  x = imul at, by
  r = bxor x, len
  return r
}
func @f(i64, i64) -> i64 export {
block0(n: i64, k: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(one)
block1(i: i64):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  j = iadd i, one
  jump block1(j)
block3:
  brif n, block4, block5
block4:
  jump block6(i)
block5:
  done = isub i, one
  jump block6(done)
block6(len: i64):
  first = icmp ult k, len
  brif first, block7, block9(k)
block7:
  half = ushr k, one
  second = icmp ugt len, half
  brif second, block8, block9(half)
block8:
  return len
block9(at: i64): cold
  r = call @report(at, len)
  return r
}"#;

    fn parse(src: &str) -> Module {
        let m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        m
    }

    fn f(m: &Module) -> &Function {
        m.body(m.decls.func_by_name("f").unwrap()).unwrap()
    }

    /// `src` after the pass, and whether it changed.
    fn optimized(src: &str) -> (Module, bool) {
        let mut m = parse(src);
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        let changed = run(m.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        (m, changed)
    }

    /// The comparisons of `@f` that name its first param, but for those of
    /// the block that also branches back (the test of the loop).
    fn checks_of_n(m: &Module) -> usize {
        let f = f(m);
        let n = f.block_params(f.layout[0])[0];
        let a = util::analyses_loops(f);
        let blocks = f.layout.iter().filter(|b| a.li().block_loop[b.index()].is_none());
        let insts = blocks.flat_map(|&b| f.block_insts(b));
        insts.filter(|&&i| matches!(f.inst(i), InstData::Icmp { args, .. } if args.iter().any(|&v| f.resolve(v) == n))).count()
    }

    /// `src` in which nothing but comparisons may differ: same instructions,
    /// same operands everywhere else.
    fn only_compares_differ(before: &Module, after: &Module) {
        let (b, a) = (f(before), f(after));
        assert_eq!(b.layout, a.layout);
        for (x, y) in b.layout_insts().zip(a.layout_insts()) {
            assert_eq!(x, y);
            match (b.inst(x.1), a.inst(y.1)) {
                (InstData::Icmp { cc, .. }, InstData::Icmp { cc: cc2, .. }) => assert_eq!(cc, cc2),
                (p, q) => {
                    assert_eq!(format!("{p:?}"), format!("{q:?}"));
                    let args = |f: &Function, i: Inst| {
                        let mut all = Vec::new();
                        f.for_each_arg(i, |v| all.push(f.resolve(v)));
                        all
                    };
                    assert_eq!(args(b, x.1), args(a, y.1));
                }
            }
        }
    }

    fn same_results(before: &Module, after: &Module, args: &[Val]) {
        let run = |m: &Module| Interpreter::new(m).call("f", args).map_err(|e| format!("{e:?}"));
        assert_eq!(run(before), run(after), "{args:?}\n{}", f(after));
    }

    /// Every bound of eight bits, with indices around it and around the sign.
    fn same_for_all_bounds(src: &str) {
        let src = src.replace("i64", "i8");
        let (after, _) = optimized(&src);
        let before = parse(&src);
        for n in 0..=255u8 {
            for k in [0, 1, 2, n.wrapping_sub(1), n, n.wrapping_add(1), n.wrapping_mul(2), 127, 128, 254, 255] {
                same_results(&before, &after, &[Val::i8(n as i8), Val::i8(k as i8)]);
            }
        }
    }

    /// Both checks, or `checks` of them, read `n`, and nothing else changed.
    #[track_caller]
    fn proven(src: &str, checks: usize) {
        for ty in ["i64", "i32", "i16", "i8"] {
            let src = src.replace("i64", ty);
            let (m, changed) = optimized(&src);
            assert!(changed, "{src}");
            assert_eq!(checks_of_n(&m), checks_of_n(&parse(&src)) + checks, "{}", f(&m));
            only_compares_differ(&parse(&src), &m);
            // Nothing is left to do.
            assert!(!optimized(&format!("{m}")).1, "{m}");
        }
        same_for_all_bounds(src);
        let wide = src.replace("i64", "i16");
        let (before, (after, _)) = (parse(&wide), optimized(&wide));
        for n in [0, 1, 255, 256, 257, 0x7fff, 0x8000, 0xfffe, 0xffff_u16] {
            for k in [0, n.wrapping_sub(1), n, n.wrapping_add(1), 0xffff] {
                same_results(&before, &after, &[Val::i16(n as i16), Val::i16(k as i16)]);
            }
        }
    }

    #[track_caller]
    fn refused(src: &str) {
        let (m, changed) = optimized(src);
        assert!(!changed, "{src}\n{}", f(&m));
        assert_eq!(format!("{m}"), format!("{}", parse(src)));
    }

    /// `src` with `from` replaced, which must be there.
    fn with(src: &str, from: &str, to: &str) -> String {
        assert!(src.contains(from), "{from}\n{src}");
        src.replace(from, to)
    }

    /// `src` where every bound leaves by the arm of the bounds above zero.
    fn one_arm(src: &str) -> String {
        with(&with(src, "brif n, block4, block5", "jump block4"), "block5:\n  done = isub i, one\n  jump block6(done)\n", "")
    }

    fn from_zero() -> String {
        one_arm(&with(CHECKED, "jump block1(one)", "jump block1(zero)"))
    }

    #[test]
    fn checks_after_a_loop_read_its_bound() {
        proven(CHECKED, 2);
        proven(&from_zero(), 2);
        // The other spellings of the test of the loop.
        for src in [CHECKED, &from_zero()] {
            proven(&with(src, "icmp ult i, n", "icmp ugt n, i"), 2);
            for test in ["uge i, n", "ule n, i"] {
                let inverse = with(src, "brif more, block2, block3", "brif more, block3, block2");
                proven(&with(&inverse, "ult i, n", test), 2);
            }
        }
    }

    #[test]
    fn every_unsigned_and_equality_check_is_rewritten() {
        for cc in ["ult", "ule", "ugt", "uge", "eq", "ne"] {
            for args in ["k, len", "len, k"] {
                proven(&with(CHECKED, "icmp ult k, len", &format!("icmp {cc} {args}")), 2);
            }
        }
        // The length on both sides.
        proven(&with(CHECKED, "icmp ult k, len", "icmp ule len, len"), 2);
        // A signed check keeps what it reads.
        for cc in ["slt", "sle", "sgt", "sge"] {
            proven(&with(CHECKED, "icmp ult k, len", &format!("icmp {cc} k, len")), 1);
        }
    }

    #[test]
    fn the_zero_bound_is_known_from_any_branch_above() {
        // The arm of an empty range passes zero itself.
        proven(&with(CHECKED, "jump block6(done)", "jump block6(zero)"), 2);
        // On the edges of one branch.
        let direct = with(CHECKED, "brif n, block4, block5", "done = isub i, one\n  brif n, block6(i), block6(done)");
        proven(&with(&with(&direct, "block4:\n  jump block6(i)\n", ""), "block5:\n  done = isub i, one\n  jump block6(done)\n", ""), 2);
        for (test, arms) in [("ne n, zero", "block4, block5"), ("eq n, zero", "block5, block4"), ("ugt n, zero", "block4, block5"), ("uge zero, n", "block5, block4")] {
            proven(&with(CHECKED, "brif n, block4, block5", &format!("some = icmp {test}\n  brif some, {arms}")), 2);
        }
        // Before the loop.
        let above = with(CHECKED, "jump block1(one)\n", "brif n, block10, block11\nblock10:\n  jump block1(one)\nblock11:\n  return zero\n");
        proven(&one_arm(&above), 2);
        // An arm that says nothing of `n`.
        let any = with(&above, "brif n, block4, block5", "brif k, block4, block5");
        proven(&with(&any, "jump block6(done)", "jump block6(i)"), 2);
        refused(&any);
        // An edge that is never taken is not looked into.
        refused(&with(&above, "brif n, block4, block5", "jump block4"));
    }

    #[test]
    fn a_join_may_feed_another() {
        // Two ways through an earlier join, which its own params cross.
        let src = with(CHECKED, "block4:\n  jump block6(i)", "block4:\n  brif k, block10(i), block11\nblock11:\n  jump block10(n)\nblock10(out: i64):\n  back = isub out, one\n  again = iadd back, one\n  jump block6(again)");
        proven(&src, 2);
        // One arm more that does not know.
        refused(&with(&src, "jump block10(n)", "jump block10(k)"));
    }

    #[test]
    fn the_counter_itself_is_the_bound_below_the_exit() {
        // No join at all: the checks read the counter.
        let src = with(&from_zero(), "jump block6(i)", "jump block6(k)").replace("icmp ult k, len", "icmp ult k, i").replace("icmp ugt len, half", "icmp ugt i, half");
        proven(&src, 2);
        // From one, only where `n` is not zero.
        let one = with(&src, "jump block1(zero)", "jump block1(one)");
        refused(&one);
        let above = with(&one, "jump block1(one)\n", "brif n, block10, block11\nblock10:\n  jump block1(one)\nblock11:\n  return zero\n");
        proven(&above, 2);
        // Inside the loop the counter is below the bound, not equal to it.
        let inside = with(&from_zero(), "j = iadd i, one", "odd = icmp ugt k, i\n  add = uext.i64 odd\n  j2 = iadd i, add\n  j = iadd i, one");
        let inside = inside.replace("i64", "i32");
        let (m, changed) = optimized(&inside);
        assert!(changed);
        assert!(format!("{}", f(&m)).matches("icmp ugt").count() >= 2);
        for n in 0..6 {
            for k in 0..8 {
                same_results(&parse(&inside), &m, &[Val::i32(n), Val::i32(k)]);
            }
        }
    }

    #[test]
    fn two_counters_of_a_fill_leave_one_length() {
        // As `coiv` leaves `vec![x; n]`: the length is the counter less one,
        // plus the last element written after the loop.
        let src = with(CHECKED, "brif n, block4, block5", "done = iadd i, minus\n  brif n, block4, block6(done)");
        let src = with(&src, "one = iconst.i64 1\n  jump", "one = iconst.i64 1\n  minus = iconst.i64 -1\n  jump");
        let src = with(&src, "jump block6(i)", "all = iadd one, done\n  jump block6(all)");
        proven(&with(&src, "block5:\n  done = isub i, one\n  jump block6(done)\n", ""), 2);
    }

    #[test]
    fn other_loops_prove_nothing() {
        // Another seed, step or test.
        refused(&with(CHECKED, "jump block1(one)", "two = iconst.i64 2\n  jump block1(two)"));
        refused(&with(CHECKED, "jump block1(one)", "jump block1(k)"));
        refused(&with(CHECKED, "j = iadd i, one", "two = iconst.i64 2\n  j = iadd i, two"));
        refused(&with(CHECKED, "j = iadd i, one", "j = isub i, one"));
        refused(&with(CHECKED, "j = iadd i, one", "j = iadd i, k"));
        for test in ["ule i, n", "uge n, i", "slt i, n", "sgt n, i", "ne i, n"] {
            refused(&with(CHECKED, "ult i, n", test));
        }
        // The test at the bottom, on the value of the next turn.
        let bottom = with(CHECKED, "  more = icmp ult i, n\n  brif more, block2, block3\nblock2:\n  j = iadd i, one\n  jump block1(j)\n", "  j = iadd i, one\n  more = icmp ult j, n\n  brif more, block1(j), block3\n");
        refused(&bottom);
    }

    #[test]
    fn a_bound_that_changes_is_no_bound() {
        // A param of the header.
        let moving = with(&with(CHECKED, "jump block1(one)", "jump block1(one, n)"), "block1(i: i64)", "block1(i: i64, m: i64)");
        let moving = with(&with(&moving, "ult i, n", "ult i, m"), "jump block1(j)", "less = ushr m, one\n  jump block1(j, less)");
        refused(&moving);
        refused(&with(&moving, "brif n, block4, block5", "brif m, block4, block5"));
        // Read again on every turn, where a store may have changed it.
        let reloaded = with(CHECKED, "more = icmp ult i, n", "m = load.i64 n\n  more = icmp ult i, m");
        refused(&with(&reloaded, "j = iadd i, one", "j = iadd i, one\n  store j, k"));
        refused(&with(&reloaded, "brif n, block4, block5", "brif m, block4, block5"));
    }

    #[test]
    fn every_way_into_the_join_must_agree() {
        // The arms the wrong way around, the same for both, or an unknown.
        refused(&with(CHECKED, "brif n, block4, block5", "brif n, block5, block4"));
        refused(&with(CHECKED, "brif n, block4, block5", "brif k, block4, block5"));
        refused(&with(CHECKED, "jump block6(done)", "jump block6(i)"));
        refused(&with(CHECKED, "jump block6(i)", "jump block6(j2)").replace("block4:", "block4:\n  j2 = iadd i, one"));
        refused(&with(CHECKED, "jump block6(done)", "jump block6(k)"));
        refused(&with(CHECKED, "jump block6(done)", "jump block6(one)"));
        // A way around the loop.
        refused(&with(CHECKED, "jump block1(one)", "brif k, block1(one), block6(k)"));
        refused(&with(CHECKED, "jump block1(one)", "brif k, block1(one), block6(n)"));
        // `break` to the exit and to the join.
        for to in ["block3", "block6(i)"] {
            refused(&with(CHECKED, "jump block1(j)", &format!("stop = icmp eq j, k\n  brif stop, {to}, block1(j)")));
        }
        // Two ways back, and two ways in.
        refused(&with(CHECKED, "jump block1(j)", "brif k, block1(j), block10\nblock10:\n  jump block1(j)"));
        refused(&with(CHECKED, "jump block1(one)", "brif k, block1(one), block1(zero)"));
    }

    #[test]
    fn a_narrow_counter_is_not_the_wide_bound() {
        let src = with(&from_zero(), "jump block1(zero)", "low = trunc.i32 n\n  none = iconst.i32 0\n  step = iconst.i32 1\n  jump block1(none)");
        let src = with(&with(&src, "block1(i: i64)", "block1(i: i32)"), "ult i, n", "ult i, low");
        let src = with(&with(&src, "j = iadd i, one", "j = iadd i, step"), "jump block6(i)", "wide = uext.i64 i\n  jump block6(wide)");
        refused(&src);
        let m = parse(&src);
        // 2^32 + 3 counts to three.
        assert_eq!(Interpreter::new(&m).call("f", &[Val::u64((1 << 32) + 3), Val::u64(2)]).unwrap()[0].as_u64(), 3);
    }

    #[test]
    fn addresses_are_left_alone() {
        // Equal bits may be another allocation.
        let slot = |src: &str| with(src, "func @f(i64, i64) -> i64 export {\n", "func @f(i64, i64) -> i64 export {\n  ss0 = slot 8 align 8\n");
        let bound = |def: &str| {
            let src = with(CHECKED, "jump block1(one)", &format!("{def}\n  jump block1(one)"));
            with(&with(&src, "ult i, n", "ult i, p"), "brif n,", "brif p,")
        };
        refused(&slot(&bound("p = stack_addr ss0")));
        refused(&slot(&bound("q = stack_addr ss0\n  p = iadd q, one")));
        // Either operand of a sum may be the address, at any depth.
        for sum in ["iadd q, k", "iadd k, q", "iadd one, q"] {
            refused(&slot(&bound(&format!("q = stack_addr ss0\n  p = {sum}"))));
            refused(&slot(&bound(&format!("q = stack_addr ss0\n  o = {sum}\n  p = iadd k, o"))));
            refused(&slot(&bound(&format!("q = stack_addr ss0\n  o = {sum}\n  p = isub o, k"))));
        }
        // A sum of numbers is none, unless it is too long to tell.
        let sum = |n: usize| {
            let terms: String = (1..n).map(|t| format!("  p{t} = iadd k, p{}\n", t - 1)).collect();
            bound(&format!("p0 = iadd n, k\n{terms}  p = iadd k, p{}", n - 1))
        };
        assert!(optimized(&sum(4)).1);
        refused(&sum(MAX_ADDRESS_WALK));
        refused(&bound("p = nonnull.i64 n"));
        refused(&with(&bound("p = call @__rust_alloc(one, one)"), "func @report", "decl @__rust_alloc(i64, i64) -> i64 import\nfunc @report"));
        // Checks against an address, of which the second is no such check.
        for cc in ["ult", "eq", "ne"] {
            let src = with(CHECKED, "first = icmp ult k, len", &format!("p = stack_addr ss0\n  first = icmp {cc} p, len"));
            let (m, changed) = optimized(&slot(&src));
            assert!(changed);
            assert_eq!(checks_of_n(&m), 1, "{}", f(&m));
            for sum in ["iadd q, k", "iadd k, q"] {
                let src = with(CHECKED, "first = icmp ult k, len", &format!("q = stack_addr ss0\n  p = {sum}\n  first = icmp {cc} p, len"));
                let (m, changed) = optimized(&slot(&src));
                assert!(changed);
                assert_eq!(checks_of_n(&m), 1, "{}", f(&m));
            }
        }
    }

    /// Below the loop, a loop of one block with `wide` params: the first turn
    /// passes `enter(p)` as param `p`, each later one `again(p)`. The result
    /// tells which of the params `k` is below, up to the 60th.
    fn wide_join(wide: usize, enter: impl Fn(usize) -> String, again: impl Fn(usize) -> String) -> String {
        let list = |each: &dyn Fn(usize) -> String| (0..wide).map(each).collect::<Vec<_>>().join(", ");
        let checks: String = (0..wide)
            .map(|p| {
                let prev = if p == 0 { "zero64".into() } else { format!("r{}", p - 1) };
                format!("  c{p} = icmp ult k, p{p}\n  w{p} = uext.i64 c{p}\n  b{p} = iconst.i64 {}\n  s{p} = imul w{p}, b{p}\n  r{p} = iadd {prev}, s{p}\n", 1u64 << p.min(60))
            })
            .collect();
        format!(
            "func @f(i16, i16) -> i64 export {{
block0(n: i16, k: i16):
  zero = iconst.i16 0
  one = iconst.i16 1
  turns = iconst.i16 {wide}
  zero64 = iconst.i64 0
  jump block1(zero)
block1(i: i16):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  j = iadd i, one
  jump block1(j)
block3:
  jump block4(zero, {})
block4(turn: i16, {}):
{checks}  turn2 = iadd turn, one
  go = icmp ne turn2, turns
  brif go, block4(turn2, {}), block5
block5:
  return r{}
}}",
            list(&enter),
            list(&|p| format!("p{p}: i16")),
            list(&again),
            wide - 1,
        )
    }

    /// The checks of [`wide_join`] that compare with `n` after the pass.
    fn wide_checks_of_n(m: &Module) -> usize {
        let f = f(m);
        let n = f.block_params(f.layout[0])[0];
        let check = |i: &&Inst| matches!(f.inst(**i), InstData::Icmp { cc: IntCC::Ult, args } if f.resolve(args[1]) == n);
        f.block_insts(f.layout[4]).iter().filter(check).count()
    }

    #[test]
    fn a_wide_join_that_feeds_itself_is_proven_in_one_pass() {
        // Each param is the next one of the turn before, the last one the
        // counter: the first param is the bound because all others are.
        let next = |wide: usize| move |p: usize| if p + 1 < wide { format!("p{}", p + 1) } else { "i".into() };
        let results = |src: &str, after: &Module| {
            let before = parse(src);
            for n in [0, 1, 2, 9] {
                for k in [0, 1, 8, 9, 10, -1] {
                    same_results(&before, after, &[Val::i16(n), Val::i16(k)]);
                }
            }
        };
        for wide in [1, 2, 64, 128] {
            let src = wide_join(wide, |_| "i".into(), next(wide));
            let (m, changed) = optimized(&src);
            assert!(changed);
            assert_eq!(wide_checks_of_n(&m), wide);
            only_compares_differ(&parse(&src), &m);
            results(&src, &m);
            // One param starts as something else: it is not the bound, nor
            // is any param it is passed on to. The ones after it are.
            let odd = wide / 2;
            let src = wide_join(wide, |p| if p == odd { "k".into() } else { "i".into() }, next(wide));
            let (m, _) = optimized(&src);
            assert_eq!(wide_checks_of_n(&m), wide - 1 - odd);
            results(&src, &m);
            // All of them only know each other.
            let (m, _) = optimized(&wide_join(wide, |_| "i".into(), |p| format!("p{}", (p + 1) % wide)));
            assert_eq!(wide_checks_of_n(&m), 0);
        }
    }

    #[test]
    fn the_work_on_a_wide_join_is_bounded() {
        let next = |wide: usize| move |p: usize| if p + 1 < wide { format!("p{}", p + 1) } else { "i".into() };
        // Two edges, each with the count of the turns first.
        let most = MAX_ARGS / 2 - 1;
        for (wide, checks) in [(most, most), (most + 1, 0), (8 * most, 0)] {
            let mut m = parse(&wide_join(wide, |_| "i".into(), next(wide)));
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            let start = std::time::Instant::now();
            run(m.bodies[id.index()].as_mut().unwrap(), &cx);
            // Milliseconds. With a scan of all params for each one that gets
            // proven, the last of the three takes minutes.
            assert!(start.elapsed().as_secs() < 5, "{wide}: {:?}", start.elapsed());
            assert_eq!(wide_checks_of_n(&m), checks, "{wide}");
        }
    }

    /// Every bound of eight bits against every index of eight bits, in each
    /// comparison and from both sides, before and after the pass, next to the
    /// comparisons of the numbers. Each pair has a word of its own in memory.
    #[test]
    fn all_pairs_of_a_bound_and_an_index() {
        type Compare = fn(u8, u8) -> bool;
        let all: [(&str, Compare); 6] = [
            ("ult", |x, y| x < y),
            ("ule", |x, y| x <= y),
            ("ugt", |x, y| x > y),
            ("uge", |x, y| x >= y),
            ("eq", |x, y| x == y),
            ("ne", |x, y| x != y),
        ];
        let mut tests = String::new();
        for (at, (cc, _)) in all.iter().enumerate() {
            for (side, args) in ["k, len", "len, k"].iter().enumerate() {
                let t = 2 * at + side;
                tests += &format!("  c{t} = icmp {cc} {args}\n  w{t} = uext.i64 c{t}\n  d{t} = imul h{t}, two\n  h{} = iadd d{t}, w{t}\n", t + 1);
            }
        }
        for seed in [0, 1] {
            // The index goes through all its values below the loop.
            let arms = if seed == 0 { "jump block4(i)" } else { "done = isub i, one\n  brif n, block4(i), block4(done)" };
            let src = format!(
                "func @f(i8, i64) export {{
block0(n: i8, out: i64):
  zero = iconst.i8 0
  one = iconst.i8 1
  seed = iconst.i8 {seed}
  two = iconst.i64 2
  h0 = iconst.i64 0
  jump block1(seed)
block1(i: i8):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  j = iadd i, one
  jump block1(j)
block3:
  {arms}
block4(len: i8):
  jump block5(zero)
block5(k: i8):
{tests}  word = trunc.i16 h12
  wide = uext.i64 k
  by = imul wide, two
  at = iadd out, by
  store word, at
  k2 = iadd k, one
  again = icmp ne k2, zero
  brif again, block5(k2), block6
block6:
  return
}}"
            );
            let (m, changed) = optimized(&src);
            assert!(changed);
            let before = parse(&src);
            only_compares_differ(&before, &m);
            let g = f(&m);
            let n = g.block_params(g.layout[0])[0];
            let reads_n = |i: &&Inst| matches!(g.inst(**i), InstData::Icmp { args, .. } if args.iter().any(|&v| g.resolve(v) == n));
            assert_eq!(g.block_insts(g.layout[5]).iter().filter(reads_n).count(), 12);
            // The twelve results of each index, for one bound.
            let words = |m: &Module, n: u8| -> Vec<u16> {
                let mut vm = Interpreter::new(m);
                let out = vm.mem.malloc(512).unwrap();
                vm.mem.slice_mut(out, 512).unwrap().fill(0xff);
                vm.call("f", &[Val::i8(n as i8), Val::u64(out)]).unwrap();
                vm.mem.slice(out, 512).unwrap().as_chunks().0.iter().map(|&w| u16::from_le_bytes(w)).collect()
            };
            for n in 0..=255u8 {
                let (old, new) = (words(&before, n), words(&m, n));
                for k in 0..=255u8 {
                    let mut want = 0;
                    for (_, test) in all {
                        for holds in [test(k, n), test(n, k)] {
                            want = want << 1 | u16::from(holds);
                        }
                    }
                    let at = usize::from(k);
                    assert_eq!((old[at], new[at]), (want, want), "seed {seed}, bound {n}, index {k}");
                }
            }
        }
    }

    #[test]
    fn exception_edges_prove_nothing() {
        let src = format!("unwind\n{}", with(CHECKED, "func @report", "func @noop() local {\nblock0:\n  return\n}\nfunc @report").trim_start());
        let pad = |src: &str| with(src, "block8:\n", "block10: cold\n  pad = landingpad\n  return zero\nblock8:\n");
        refused(&pad(&with(&src, "jump block1(one)", "call @noop()\n  invoke block1(one), unwind block10")));
        refused(&pad(&with(&src, "jump block1(j)", "call @noop()\n  invoke block1(j), unwind block10")));
        refused(&pad(&with(&src, "jump block6(i)", "call @noop()\n  invoke block6(i), unwind block10")));
    }
}
