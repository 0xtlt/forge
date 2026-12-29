//! What a loop needs is computed once it is known to run.
//!
//! ```text
//! p: a = ...; b = ...; c = ...        p:  brif (icmp ult 0, n), q, exit
//!    jump h(0)                        q:  a = ...; b = ...; c = ...
//! h(i): brif (icmp ult i, n), t, exit     jump h(0)
//! t: ... a ... b ... c ...        =>  h(i): brif (icmp ult i, n), t, exit
//!    jump h(i + 1)                    t:  ... a ... b ... c ...
//!                                         jump h(i + 1)
//! ```
//! `licm` moves the invariant computations of a loop in front of it. A `while`
//! loop tests before its first turn, and many hardly ever make one: a search
//! goes through the candidates that a filter left over, mostly none. A copy of
//! the test in front of the loop keeps all that for the turns there are. The
//! loop is then decided on entry, and `rotate` moves its own test to the end.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::promote::{guard, preheader, test_of};
use crate::sink::sinkable;
use crate::util::{analyses_loops, append_edge_args, edge, inst_blocks};

/// Loops guarded in one function.
const MAX_GUARDS: usize = 16;
/// Instructions for the body alone, beyond those of the test, that are worth
/// a copy of it.
const MIN_SAVED: usize = 3;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if f.opt_size != OptSize::None || !crate::util::may_have_loops(f) {
        return false;
    }
    let mut seen: SmallVec<[Block; 16]> = SmallVec::new();
    let mut guards = 0;
    while guards < MAX_GUARDS && guard_one(f, &mut seen) {
        guards += 1;
    }
    if guards != 0 {
        crate::run_pass("rotate", f, cx);
    }
    guards != 0
}

/// Guards the first loop not in `seen` that it is worth for.
fn guard_one(f: &mut Function, seen: &mut SmallVec<[Block; 16]>) -> bool {
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    if li.loops.is_empty() {
        return false;
    }
    let homes = inst_blocks(f);
    let mut readers: Vec<SmallVec<[Inst; 2]>> = vec![SmallVec::new(); f.values.len()];
    for (i, home) in homes.iter().enumerate() {
        if home.is_valid() {
            f.for_each_arg(Inst::new(i), |v| readers[f.resolve(v).index()].push(Inst::new(i)));
        }
    }
    for l in &li.loops {
        let h = l.header;
        if seen.contains(&h) {
            continue;
        }
        seen.push(h);
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        let Some(p) = preheader(f, cfg, l, &in_loop) else { continue };
        if f.blocks[p.index()].cold {
            continue;
        }
        let Some((test, body, exit)) = test_of(f, h, &in_loop) else { continue };
        if body == h {
            continue;
        }
        let t = f.terminator(h).expect("a test");
        let entry = f.terminator(p).expect("a jump");
        // Of what enters the loop, the test and the way out need these.
        let mut early: SmallVec<[Value; 8]> = SmallVec::new();
        for &i in test.iter().chain([&t]) {
            let out = (0..crate::util::num_edges(f, t)).map(|k| edge(f, t, k)).filter(|e| e.block == exit);
            if i == t {
                early.extend(out.flat_map(|e| f.list(e.args)).map(|&v| f.resolve(v)));
            } else {
                f.for_each_arg(i, |v| early.push(f.resolve(v)));
            }
        }
        let passed = f.list(edge(f, entry, 0).args);
        let late = |v: Value| {
            passed.iter().zip(f.block_params(h)).all(|(&a, param)| f.resolve(a) != v || !early.contains(param))
        };
        let mut saved: SmallVec<[Inst; 16]> = SmallVec::new();
        for &i in f.block_insts(p).iter().rev().skip(1) {
            let d = f.inst(i);
            let only_there = |v: Value| {
                !readers[v.index()].is_empty()
                    && readers[v.index()].iter().all(|&u| {
                        saved.contains(&u)
                            || if u == entry { late(v) } else { u != t && in_loop.contains(homes[u.index()].index()) && !test.contains(&u) }
                    })
            };
            if sinkable(d, false) && !matches!(d, InstData::Iconst { .. }) && f.inst_results(i).all(only_there) {
                saved.push(i);
            }
        }
        if saved.len() < test.len() + MIN_SAVED {
            continue;
        }
        // Past the loop, the guard's way out does not have what the header
        // computed: the exit takes it as params.
        let mut leaving: SmallVec<[Value; 4]> = SmallVec::new();
        let of_header = f.block_params(h).iter().copied().chain(test.iter().flat_map(|&i| f.inst_results(i)));
        let mut closed = true;
        for v in of_header {
            let mut outside = readers[v.index()].iter().map(|u| homes[u.index()]).filter(|b| !in_loop.contains(b.index())).peekable();
            if outside.peek().is_some() {
                closed &= outside.all(|b| dt.dominates(exit, b));
                leaving.push(v);
            }
        }
        if !closed || (!leaving.is_empty() && cfg.preds(exit) != [h]) {
            continue;
        }
        let k = usize::from(edge(f, t, 0).block != exit);
        for &v in &leaving {
            let ty = f.value_type(v);
            let param = f.append_block_param(exit, ty);
            for &u in readers[v.index()].iter().filter(|u| !in_loop.contains(homes[u.index()].index())) {
                let args = f.inst_args(u);
                let of_v: SmallVec<[Value; 4]> = args.iter().copied().filter(|&a| f.resolve(a) == v).collect();
                f.map_args(u, |a| if of_v.contains(&a) { param } else { a });
            }
        }
        append_edge_args(f, t, k, &leaving);
        guard(f, l, p);
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};
    use forge_ir::{parse::parse_module, verify::verify_module};

    const RUNS: &[[i64; 3]] = &[[0, 5, 7], [0, 0, 0], [1, 5, 7], [2, -3, 9], [7, 1 << 40, 3], [0, -1, -1]];

    /// `passes` on the function `f` of `src`, checked on all of [`RUNS`].
    fn apply(passes: &[&str], src: &str, size: OptSize) -> (Module, bool) {
        let old = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        verify_module(&old).unwrap();
        let mut new = old.clone();
        let decls = old.decls.clone();
        let f = new.bodies.iter_mut().flatten().next().unwrap();
        f.opt_size = size;
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O2, attrs: None };
        let mut changed = false;
        for p in passes {
            changed |= crate::run_pass(p, f, &cx);
        }
        verify_module(&new).unwrap_or_else(|e| panic!("{e}\n{new}"));
        for args in RUNS {
            let args = args.map(Val::i64);
            let (a, b) = (Interpreter::new(&old).call("f", &args), Interpreter::new(&new).call("f", &args));
            assert_eq!(a.unwrap(), b.unwrap(), "{args:?}\n{new}");
        }
        (new, changed)
    }

    /// `n` turns over some invariants of the body. The caller gives the code
    /// in front of the loop, the result past it and the test of the header.
    fn looped(front: &str, test: &str, past: &str) -> String {
        format!(
            "func @f(i64, i64, i64) -> i64 export {{\nblock0(n: i64, x: i64, y: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  k = iconst.i64 12345\n\
             {front}  jump block1(zero, y)\nblock1(i: i64, s: i64):\n{test}  brif c, block2, block3{past}\nblock2:\n  t = iadd s, a\n  u = bxor t, b\n  v = isub u, d\n  \
             j = iadd i, one\n  jump block1(j, v)\n"
        )
    }

    const FRONT: &str = "  a = imul x, y\n  b = iadd x, k\n  e = isub b, y\n  d = bxor e, k\n";
    const TEST: &str = "  c = icmp ult i, n\n";
    const PAST: &str = "(s)\nblock3(r: i64):\n  return r\n}\n";

    fn fix(src: String) -> String {
        // The exit is a block of its own, behind the body in the text.
        let at = src.find("\nblock3(").or_else(|| src.find("\nblock3:")).unwrap();
        let end = src[at..].find("}\n").unwrap() + at + 2;
        let exit = src[at..end].to_string();
        let mut s = src;
        s.replace_range(at..end, "\n");
        s.replace("\n\n", "\n") + exit.trim_start()
    }

    /// Arithmetic that the entry block still computes.
    fn at_entry(m: &Module) -> usize {
        let f = m.bodies.iter().flatten().next().unwrap();
        f.block_insts(f.layout[0]).iter().filter(|&&i| matches!(f.inst(i), InstData::Binary { .. })).count()
    }

    #[test]
    fn what_only_the_body_reads_waits_for_the_first_turn() {
        let src = fix(looped(FRONT, TEST, PAST));
        let (m, changed) = apply(&["loop_guard"], &src, OptSize::None);
        assert!(changed);
        // The test is in front of the loop and at its end.
        assert_eq!(m.to_string().matches("icmp ult").count(), 2, "{m}");
        let (m, _) = apply(&["loop_guard", "sink"], &src, OptSize::None);
        assert_eq!(at_entry(&m), 0, "{m}");
        assert!(!apply(&["loop_guard"], &src, OptSize::Size).1);
        assert!(!apply(&["loop_guard"], &src, OptSize::MinSize).1);
    }

    #[test]
    fn a_little_work_is_not_worth_the_copy() {
        // One of them is read by the test, past the loop or on the way out;
        // or is a constant, or what the test starts with.
        for (front, test, past) in [
            ("  a = imul x, y\n  b = iadd x, k\n  e = isub b, y\n  e2 = imul e, e\n  d = bxor e2, k\n", "  w = iadd a, i\n  c = icmp ult w, n\n", PAST),
            (FRONT, TEST, "(s)\nblock3(r: i64):\n  z = iadd r, d\n  return z\n}\n"),
            (FRONT, TEST, "(d)\nblock3(r: i64):\n  return r\n}\n"),
            ("  a = imul x, y\n  b = iadd x, k\n  d = bxor b, y\n  e = iconst.i64 77\n", TEST, PAST),
            (FRONT, TEST, "(s)\nblock3(r: i64):\n  return r\n  first d\n}\n"),
        ] {
            let mut src = fix(looped(front, test, past));
            if src.contains("  first d\n") {
                src = src.replace("  first d\n", "").replace("jump block1(zero, y)", "jump block1(d, y)");
            }
            let old = parse_module(&src).unwrap();
            let decls = old.decls.clone();
            let mut m = old.clone();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            assert!(!run(f, &PassCtx { decls: &decls, level: crate::OptLevel::O2, attrs: None }), "{m}");
        }
    }

    #[test]
    fn past_the_loop_the_exit_takes_what_the_header_computed() {
        // `s` and `h` of the header are read two blocks past the loop.
        let test = "  h = imul s, x\n  c = icmp ult i, n\n";
        let front = "  a = imul x, y\n  b = iadd x, k\n  d = bxor y, k\n  e = isub b, y\n  d2 = imul e, d\n";
        let past = "\nblock3:\n  brif x, block4, block5\nblock4:\n  p = iadd h, s\n  return p\nblock5:\n  q = isub h, i\n  return q\n}\n";
        let src = fix(looped(front, test, past)).replace("isub u, d\n", "isub u, d2\n");
        let (m, changed) = apply(&["loop_guard"], &src, OptSize::None);
        assert!(changed, "{m}");
        let (m, _) = apply(&["loop_guard", "sink", "cfg_simplify", "dce"], &src, OptSize::None);
        // What is left there is `h` for the way out.
        assert_eq!(at_entry(&m), 1, "{m}");

        // Not with a second way to that code, which has no such values.
        let jumps = src.replace("  jump block1(zero, y)\n", "  o = icmp eq x, y\n  brif o, block9, block8\nblock9:\n  jump block3\nblock8:\n  jump block1(zero, y)\n");
        assert!(parse_module(&jumps).is_ok_and(|m| verify_module(&m).is_err()), "the exit must be dominated by the header");
    }

    #[test]
    fn another_way_out_of_the_loop_has_no_values_for_the_exit() {
        // The body leaves for the same block, which reads `h` of the header.
        let past = |reads: &str| format!("\nblock3:\n  z = iadd {reads}, y\n  return z\n}}\n");
        let broken = |reads: &str| {
            fix(looped(&format!("{FRONT}  e2 = imul e, d\n"), "  h = imul s, x\n  c = icmp ult i, n\n", &past(reads)))
                .replace("isub u, d\n", "isub u, e2\n")
                .replace("  jump block1(j, v)\n", "  o = icmp eq v, y\n  brif o, block3, block4\nblock4:\n  jump block1(j, v)\n")
        };
        assert!(!apply(&["loop_guard"], &broken("h"), OptSize::None).1);
        assert!(apply(&["loop_guard"], &broken("x"), OptSize::None).1);
    }

    #[test]
    fn a_cold_way_in_or_a_test_with_effects_stays() {
        let src = fix(looped(FRONT, TEST, PAST));
        let cold = src.replace("  jump block1(zero, y)\n", "  brif x, block8, block3(x)\nblock8: cold\n  a2 = imul a, y\n  b2 = imul b, y\n  e3 = imul e, y\n  d3 = iadd d, e3\n  jump block1(zero, y)\n");
        let cold = cold.replace("iadd s, a\n", "iadd s, a2\n").replace("bxor t, b\n", "bxor t, b2\n").replace("isub u, d\n", "isub u, d3\n");
        assert!(!apply(&["loop_guard"], &cold, OptSize::None).1);
        assert!(apply(&["loop_guard"], &cold.replace(": cold", ":"), OptSize::None).1);
        let divides = src.replace("  c = icmp ult i, n\n", "  g = udiv k, i\n  c = icmp ult g, n\n");
        let old = parse_module(&divides).unwrap();
        let decls = old.decls.clone();
        let mut m = old.clone();
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        assert!(!run(f, &PassCtx { decls: &decls, level: crate::OptLevel::O2, attrs: None }), "{m}");
    }
}
