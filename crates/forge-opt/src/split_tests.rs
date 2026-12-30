//! Branches on two comparisons become two branches.
//!
//! ```text
//! b:  c = a < x                      b:  c = a < x
//!     d = y + 1 == z                     brif c, n, no
//!     brif (c & d), yes, no     =>   n:  d = y + 1 == z
//!                                        brif d, yes, no
//! ```
//! x86-64 has no comparison that depends on another one: `c & d` in a branch
//! costs two `setcc`, a `test` and the comparisons, where each comparison can
//! feed its own branch. What only the second one needs moves along with it.

use forge_ir::*;
use rustc_hash::FxHashMap;

use crate::util::{analyses_dom, use_counts};
use crate::{OptLevel, PassCtx};

/// Comparisons, `&` and `|` of one branch that is taken apart: each of them
/// goes over the whole block.
const MAX_TESTS: usize = 128;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !cx.decls.x86_64 || f.opt_size != OptSize::None || !matches!(cx.level, OptLevel::O2 | OptLevel::O3) {
        return false;
    }
    let old = f.blocks.len();
    if !f.layout.iter().any(|&b| tests(f, b).is_some()) {
        return false;
    }
    let ana = analyses_dom(f);
    let uses = use_counts(f);
    let mut changed = false;
    let mut at = 0;
    // The block that `f.layout[at]` was part of at first.
    let mut home = f.layout[0];
    while at < f.layout.len() {
        let b = f.layout[at];
        if b.index() < old {
            home = b;
        }
        match split(f, b, &uses, |target| target.index() < old && ana.dt().dominates(target, home)) {
            // The rest of a chain is in either block: look at both.
            Some(n) => {
                insert(f, at, n);
                changed = true;
            }
            None => at += 1,
        }
    }
    changed
}

/// The combined tests of the branch that ends `b`: what combines them,
/// whether both must hold, and the two.
fn tests(f: &Function, b: Block) -> Option<(Value, bool, [Value; 2])> {
    let InstData::Brif { cond, .. } = *f.inst(f.terminator(b)?) else { return None };
    let cond = f.resolve(cond);
    let &InstData::Binary { op: op @ (BinaryOp::Band | BinaryOp::Bor), args } = f.value_inst_data(cond)? else { return None };
    let args = args.map(|a| f.resolve(a));
    let test = |&v: &Value| {
        matches!(
            f.value_inst_data(v),
            Some(InstData::Icmp { .. } | InstData::Fcmp { .. } | InstData::Binary { op: BinaryOp::Band | BinaryOp::Bor, .. })
        )
    };
    args.iter().all(test).then_some((cond, op == BinaryOp::Band, args))
}

struct Split {
    /// What combines the two comparisons.
    cond: Inst,
    first: Value,
    then_dest: BlockCall,
    else_dest: BlockCall,
    second: Value,
    /// Whether both comparisons must hold (`&`) for the branch to be taken.
    both: bool,
    /// Instructions of the block that only `second` needs, in order.
    moved: Vec<Inst>,
}

/// How the branch that ends `b` is taken apart; `back` tells whether an edge
/// from `b` to a block closes a loop.
fn split(f: &Function, b: Block, uses: &[u32], back: impl Fn(Block) -> bool) -> Option<Split> {
    let (cond, both, [x, y]) = tests(f, b)?;
    let t = f.terminator(b)?;
    let InstData::Brif { then_dest, else_dest, .. } = *f.inst(t) else { return None };
    // The target that two edges now reach. A second way back into a loop
    // costs more than the branch saves.
    let shared = if both { else_dest.block } else { then_dest.block };
    if then_dest.block == else_dest.block || x == y || back(shared) {
        return None;
    }
    let insts = f.block_insts(b);
    let here = |v: Value| f.value_inst(v).is_some_and(|i| insts.contains(&i));
    let mut left = MAX_TESTS;
    if !here(cond) || uses[cond.index()] != 1 || !is_test(f, x, uses, &mut left) || !is_test(f, y, uses, &mut left) || !here(x) || !here(y) {
        return None;
    }
    // Backwards: an instruction moves when everything that uses it does.
    // (How many of the uses of each value have moved.)
    let mut taken = FxHashMap::from_iter([(y, 1u32)]);
    let mut moved = Vec::new();
    for &i in insts.iter().rev() {
        if i == t || Some(i) == f.value_inst(cond) || !f.inst(i).is_pure() {
            continue;
        }
        let mut results = f.inst_results(i);
        let (Some(r), None) = (results.next(), results.next()) else { continue };
        if taken.get(&r) != Some(&uses[r.index()]) {
            continue;
        }
        moved.push(i);
        f.for_each_arg(i, |v| *taken.entry(f.resolve(v)).or_default() += 1);
    }
    moved.reverse();
    Some(Split { cond: f.value_inst(cond)?, first: x, then_dest, else_dest, second: y, both, moved })
}

/// A comparison, or `&` and `|` of comparisons, that only one thing reads,
/// `left` of them at most.
fn is_test(f: &Function, v: Value, uses: &[u32], left: &mut usize) -> bool {
    if *left == 0 || uses[v.index()] != 1 {
        return false;
    }
    *left -= 1;
    match f.value_inst_data(v) {
        Some(InstData::Icmp { .. } | InstData::Fcmp { .. }) => true,
        Some(&InstData::Binary { op: BinaryOp::Band | BinaryOp::Bor, args }) => args.iter().all(|&a| is_test(f, f.resolve(a), uses, left)),
        _ => false,
    }
}

fn insert(f: &mut Function, at: usize, s: Split) {
    let b = f.layout[at];
    let n = f.create_block();
    f.blocks[n.index()].cold = f.blocks[b.index()].cold;
    if !f.pgo_block_counts.is_empty() {
        f.pgo_block_counts.resize(f.blocks.len(), crate::pgo::PGO_COUNT_UNKNOWN);
        f.pgo_block_counts[n.index()] = f.pgo_block_counts[b.index()];
    }
    f.layout.insert(at + 1, n);

    let again = if s.both { s.else_dest } else { s.then_dest };
    let args = f.list(again.args).to_vec();
    let again = BlockCall { block: again.block, args: f.make_list(&args) };
    let next = BlockCall { block: n, args: f.make_list(&[]) };
    let (then_dest, else_dest) = if s.both { (next, again) } else { (again, next) };
    let t = f.terminator(b).expect("a branch ends the block");
    f.insts[t.index()] = InstData::Brif { cond: s.first, then_dest, else_dest };

    let mut moved = s.moved.iter().copied().peekable();
    f.blocks[b.index()].insts.retain(|&i| i != s.cond && moved.next_if_eq(&i).is_none());
    let end = f.make_inst(InstData::Brif { cond: s.second, then_dest: s.then_dest, else_dest: s.else_dest }, &[]);
    f.blocks[n.index()].insts = s.moved;
    f.blocks[n.index()].insts.push(end);
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};
    use forge_ir::{parse::parse_module, verify::verify_function};

    fn split_all(src: &str, x86_64: bool, level: OptLevel, size: OptSize) -> Module {
        let mut m = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        m.decls.x86_64 = x86_64;
        let decls = m.decls.clone();
        for f in m.bodies.iter_mut().flatten() {
            f.opt_size = size;
            verify_function(f, Some(&decls)).unwrap();
            let before = f.to_string();
            let changed = run(f, &PassCtx { decls: &decls, level, attrs: None });
            verify_function(f, Some(&decls)).unwrap_or_else(|e| panic!("{e}\n{f}"));
            assert_eq!(changed, f.to_string() != before);
            assert!(!run(f, &PassCtx { decls: &decls, level, attrs: None }), "changed on its second run\n{f}");
        }
        m
    }

    /// The branches of the only function after the pass, checked on `runs`.
    fn branches(src: &str, runs: &[Vec<Val>]) -> usize {
        let m = split_all(src, true, OptLevel::O2, OptSize::None);
        let old = parse_module(src).unwrap();
        for args in runs {
            let (a, b) = (Interpreter::new(&old).call("f", args), Interpreter::new(&m).call("f", args));
            assert_eq!(a.unwrap(), b.unwrap(), "{args:?}\n{m}");
        }
        m.to_string().matches("brif").count()
    }

    /// Every pair or triple of small numbers.
    fn small(args: u32) -> Vec<Vec<Val>> {
        (0..5i64.pow(args)).map(|k| (0..args).map(|a| Val::i64(k / 5i64.pow(a) % 5)).collect()).collect()
    }

    fn two(op: &str) -> String {
        format!(
            "func @f(i64, i64, i64) -> i64 export {{\nblock0(x: i64, y: i64, z: i64):\n  one = iconst.i64 1\n  c = icmp slt x, y\n  u = iadd y, one\n  d = icmp eq u, z\n  \
             e = {op} c, d\n  brif e, block1(x), block3(z)\nblock1(r: i64):\n  jump block2(r)\nblock3(t: i64):\n  v = imul t, y\n  jump block2(v)\nblock2(s: i64):\n  return s\n}}\n"
        )
    }

    #[test]
    fn two_comparisons_become_two_branches() {
        for op in ["band", "bor"] {
            let src = two(op);
            assert_eq!(branches(&src, &small(3)), 2, "{op}");
            // What only the second comparison needs is in the new block.
            let m = split_all(&src, true, OptLevel::O3, OptSize::None);
            let f = m.bodies.iter().flatten().next().unwrap();
            let ops = |b: Block| f.block_insts(b).iter().filter(|&&i| matches!(f.inst(i), InstData::Binary { .. } | InstData::Icmp { .. })).count();
            assert_eq!((ops(f.layout[0]), ops(f.layout[1])), (1, 2), "{f}");
        }
    }

    #[test]
    fn only_for_speed_and_on_x86_64() {
        let src = two("band");
        for (x86_64, level, size) in [
            (false, OptLevel::O2, OptSize::None),
            (true, OptLevel::O1, OptSize::None),
            (true, OptLevel::O2, OptSize::Size),
            (true, OptLevel::O3, OptSize::MinSize),
        ] {
            assert_eq!(split_all(&src, x86_64, level, size).to_string().matches("brif").count(), 1);
        }
    }

    /// `&` and `|` of up to four comparisons, in every shape: the pieces of a
    /// chain go to blocks that the pass adds.
    #[test]
    fn chains_of_comparisons() {
        let shapes = ["((ab)c)", "(a(bc))", "((ab)(cd))", "(((ab)c)d)", "(a(b(cd)))"];
        for shape in shapes {
            let tests = shape.bytes().filter(u8::is_ascii_lowercase).count();
            for ops in 0..1u32 << (tests - 1) {
                let mut body = String::from("  a = icmp slt x, y\n  b = icmp ne y, z\n  c = icmp ult z, x\n  two = iconst.i64 2\n  w = iadd z, two\n  d = icmp sgt w, y\n");
                let (mut stack, mut n) = (Vec::new(), 0);
                for ch in shape.chars() {
                    match ch {
                        '(' => {}
                        ')' => {
                            let (r, l): (String, String) = (stack.pop().unwrap(), stack.pop().unwrap());
                            body += &format!("  t{n} = {} {l}, {r}\n", if ops >> n & 1 == 0 { "band" } else { "bor" });
                            stack.push(format!("t{n}"));
                            n += 1;
                        }
                        name => stack.push(name.to_string()),
                    }
                }
                let src = format!(
                    "func @f(i64, i64, i64) -> i64 export {{\nblock0(x: i64, y: i64, z: i64):\n{body}  brif t{}, block1(y), block2(x, z)\n\
                     block1(p: i64):\n  k = iconst.i64 100\n  q = iadd p, k\n  return q\nblock2(r: i64, s: i64):\n  v = imul r, s\n  return v\n}}\n",
                    n - 1
                );
                assert_eq!(branches(&src, &small(3)), tests, "{shape} {ops:b}");
            }
        }
    }

    /// What the second comparison needs, however long that is, and nothing of
    /// what the first one or both of them need.
    #[test]
    fn long_computations_move_with_the_second_comparison() {
        let steps = 20_000;
        let mut body = String::from("  one = iconst.i64 1\n  s0 = iadd x, y\n  a0 = iadd s0, x\n  b0 = iadd s0, z\n");
        for k in 1..=steps {
            body += &format!("  a{k} = bxor a{}, y\n  b{k} = iadd b{}, one\n", k - 1, k - 1);
        }
        let src = format!(
            "func @f(i64, i64, i64) -> i64 export {{\nblock0(x: i64, y: i64, z: i64):\n{body}  c = icmp slt a{steps}, z\n  d = icmp ne b{steps}, y\n  e = band c, d\n  \
             brif e, block1, block2\nblock1:\n  return x\nblock2:\n  return z\n}}\n"
        );
        assert_eq!(branches(&src, &small(3)[60..70]), 2);
        let m = split_all(&src, true, OptLevel::O2, OptSize::None);
        let f = m.bodies.iter().flatten().next().unwrap();
        // (`s0` stays: both need it.)
        let ops = |b: Block, op: BinaryOp| f.block_insts(b).iter().filter(|&&i| matches!(*f.inst(i), InstData::Binary { op: o, .. } if o == op)).count();
        assert_eq!([BinaryOp::Bxor, BinaryOp::Iadd].map(|op| ops(f.layout[0], op)), [steps, 2]);
        assert_eq!([BinaryOp::Bxor, BinaryOp::Iadd].map(|op| ops(f.layout[1], op)), [0, steps + 1]);
    }

    /// One branch on very many comparisons is left as it is.
    #[test]
    fn branches_on_many_comparisons_stay() {
        let src = |tests: usize| {
            let mut s = String::from("func @f(i64, i64, i64) -> i64 export {\nblock0(x: i64, y: i64, z: i64):\n  t0 = icmp slt x, y\n");
            for k in 1..tests {
                s += &format!("  k{k} = iconst.i64 {}\n  c{k} = icmp ne z, k{k}\n  t{k} = band t{}, c{k}\n", k + 2, k - 1);
            }
            s + &format!("  brif t{}, block1, block2\nblock1:\n  return x\nblock2:\n  return z\n}}\n", tests - 1)
        };
        // (All but the last `&`.)
        let most = MAX_TESTS / 2 + 1;
        assert_eq!(branches(&src(most), &small(3)), most);
        assert_eq!(branches(&src(most + 1), &small(3)), 1);
        assert_eq!(split_all(&src(50_000), true, OptLevel::O2, OptSize::None).to_string().matches("brif").count(), 1);
    }

    /// A comparison that something else reads stays, and so does a block that
    /// would get a second way back to the header of its loop.
    #[test]
    fn shared_comparisons_and_back_edges_stay() {
        let shared = two("band").replace("block3(z)", "block3(w)").replace("  e = band", "  w = uext.i64 d\n  e = band");
        assert_eq!(branches(&shared, &small(3)), 1);
        let whole = two("band").replace("block3(z)", "block3(w)").replace("  brif", "  w = uext.i64 e\n  brif");
        assert_eq!(branches(&whole, &small(3)), 1);

        // Leaves the loop when both hold (the header is what a second edge
        // would reach), or when one does (the way out is).
        let latch = |op: &str, dests: &str| {
            format!(
                "func @f(i64, i64, i64) -> i64 export {{\nblock0(x: i64, y: i64, z: i64):\n  zero = iconst.i64 0\n  jump block1(zero, zero)\n\
                 block1(i: i64, s: i64):\n  one = iconst.i64 1\n  j = iadd i, one\n  m = imul j, x\n  t = iadd s, m\n  c = icmp sge j, y\n  d = icmp sge t, z\n  \
                 e = {op} c, d\n  brif e, {dests}\nblock2:\n  return t\n}}\n"
            )
        };
        let runs: Vec<_> = small(3).into_iter().filter(|a| a[0].as_u64() != 0).collect();
        assert_eq!(branches(&latch("band", "block2, block1(j, t)"), &runs), 1);
        assert_eq!(branches(&latch("bor", "block2, block1(j, t)"), &runs), 2);
    }

    #[test]
    fn a_profile_covers_the_new_blocks() {
        let mut m = parse_module(&two("band")).unwrap();
        m.decls.x86_64 = true;
        let decls = m.decls.clone();
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        f.pgo_block_counts = vec![7; f.blocks.len()];
        assert!(run(f, &PassCtx { decls: &decls, level: OptLevel::O2, attrs: None }));
        assert_eq!(f.pgo_block_counts, vec![7; f.blocks.len()]);
    }
}
