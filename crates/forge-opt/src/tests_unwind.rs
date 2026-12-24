//! Unwind edges (`invoke` / `landingpad`) through the passes.
//! The interpreter unwinds on `@__forge_test_throw` / `@_Unwind_Resume`, and
//! `@sink` calls are logged so cleanup order is checked before and after opt.

use forge_ir::InstData;
use forge_ir::parse::parse_module;
use forge_ir::verify::verify_module;

use crate::test_util::{interp_check_i64, parse as parse_raw, run_pass_fn, text};
use crate::*;

const PRELUDE: &str = "\
unwind
decl @__forge_test_throw(i64) import cold
decl @_Unwind_Resume(i64) import cold
decl @sink(i64) import nounwind
decl @opaque(i64) -> i64 import
";

const ALLOC: &str = "\
decl @__rust_alloc(i64, i64) -> i64 import nounwind
decl @__rust_dealloc(i64, i64, i64) import nounwind
decl @memcmp(i64, i64, i64) -> i32 import nounwind
";

/// Throws on odd arg; `guarded` logs and resumes in its cleanup pad.
const THROWER: &str = r#"
func @thrower(i64) -> i64 local {
block0(v0: i64):
  v1 = iconst.i64 1
  v2 = band v0, v1
  brif v2, block1, block2
block1: cold
  call @__forge_test_throw(v0)
  trap 1
block2:
  v3 = iconst.i64 10
  v4 = iadd v0, v3
  return v4
}
func @guarded(i64) -> i64 local {
block0(v0: i64):
  v1 = iconst.i64 100
  v2 = iadd v0, v1
  v3 = call @thrower(v0)
  invoke block1, unwind block2
block1:
  call @sink(v2)
  v4 = iadd v3, v2
  return v4
block2: cold
  v5 = landingpad
  v6 = iconst.i64 7
  call @sink(v6)
  call @sink(v2)
  call @_Unwind_Resume(v5)
  trap 1
}
"#;

fn parse(src: &str) -> Module {
    let m = parse_raw(src);
    assert!(m.decls.unwind, "test module must declare `unwind`");
    m
}

fn whole(m: &Module, name: &str) -> String {
    let slow = format!("{name}.slow");
    let mut t = text(m, name);
    if m.decls.func_by_name(&slow).is_some_and(|id| m.body(id).is_some()) {
        t += &text(m, &slow);
    }
    t
}

fn check(orig: &Module, m: &Module, runs: &[(&str, &[&[i64]])]) {
    verify_module(m).unwrap_or_else(|e| panic!("{e}\n{m}"));
    for &(name, cases) in runs {
        interp_check_i64(orig, m, name, cases);
    }
}

fn opt_all(src: &str, runs: &[(&str, &[&[i64]])]) -> Module {
    let orig = parse(src);
    let mut last = orig.clone();
    for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        let mut m = orig.clone();
        optimize_module(&mut m, level);
        check(&orig, &m, runs);
        last = m;
    }
    last
}

fn rec_glue(name: &str, callee: &str, extra: &str, log_normal: bool) -> String {
    let norm = if log_normal { "  call @sink(v0)\n" } else { "" };
    format!(
        "func @{name}(i64) local noinline {{\n\
         block0(v0: i64): brif v0, block1, block4\n\
         block1:\n  v1 = iconst.i64 1\n  v2 = isub v0, v1\n{extra}  call @{callee}(v2)\n  invoke block2, unwind block3\n\
         block2:\n{norm}  return\n\
         block3: cold\n  v3 = landingpad\n  call @sink(v0)\n  call @_Unwind_Resume(v3)\n  trap 1\n\
         block4: return\n}}\n"
    )
}

#[test]
fn final_nounwind_proofs_stop_at_interposable_definitions() {
    let mut m = parse(
        "unwind\n\
         func @leaf() local {\nblock0: return\n}\n\
         func @private_caller() local {\nblock0:\n  call @leaf()\n  return\n}\n\
         func @replaceable() weak {\nblock0: return\n}\n\
         func @calls_replaceable() local {\nblock0:\n  call @replaceable()\n  return\n}\n",
    );
    fnattr::mark_local_nounwind(&mut m);
    let proven = |n| m.decls.func(m.decls.func_by_name(n).unwrap()).nounwind;
    assert!(proven("leaf") && proven("private_caller"));
    assert!(!proven("replaceable") && !proven("calls_replaceable"));
}

#[test]
fn inlined_calls_and_cleanups_under_catch() {
    let cases: &[&[i64]] = &[&[0], &[1], &[2], &[3], &[4], &[5]];
    // With live caller value in catch pad, and with direct cleanup->catch search stop.
    let mk_outer = |extra_entry: &str, normal: &str, pad_extra: &str| {
        format!(
            "{PRELUDE}{THROWER}\
             func @outer(i64) -> i64 export {{\n\
             block0(v0: i64):\n{extra_entry}  v3 = call @guarded(v0)\n  invoke block1, catch block2\n\
             block1:\n{normal}\n\
             block2: cold\n  v5 = landingpad\n{pad_extra}  call @sink(v5)\n  v6 = iconst.i64 -1\n  return v6\n}}\n"
        )
    };
    let m1 = opt_all(
        &mk_outer("  v1 = iconst.i64 3\n  v2 = imul v0, v1\n", "  v4 = iadd v3, v2\n  return v4", "  call @sink(v2)\n"),
        &[("outer", cases)],
    );
    let t1 = text(&m1, "outer");
    assert!(t1.contains("call @__forge_test_throw") && t1.contains("invoke") && t1.contains("catch"), "{t1}");
    assert!(!t1.contains("call @guarded") && !t1.contains("call @thrower"), "{t1}");

    let m2 = opt_all(&mk_outer("", "  return v3", ""), &[("outer", cases)]);
    let t2 = text(&m2, "outer");
    assert!(!t2.contains("call @guarded") && !t2.contains("call @thrower") && !t2.contains("call @_Unwind_Resume"), "{t2}");
    assert!(t2.contains(", catch ") && !t2.contains(", unwind "), "{t2}");
}

#[test]
fn nounwind_callees_drop_invokes_while_imports_keep_them() {
    let src = format!(
        "{PRELUDE}\
         func @quiet(i64) -> i64 local noinline {{\n\
         block0(v0: i64):\n  call @sink(v0)\n  v1 = iconst.i64 5\n  v2 = iadd v0, v1\n  return v2\n}}\n\
         func @f_quiet(i64) -> i64 export {{\n\
         block0(v0: i64):\n  v1 = call @quiet(v0)\n  invoke block1, unwind block2\n\
         block1: return v1\n\
         block2: cold\n  v2 = landingpad\n  call @sink(v2)\n  call @_Unwind_Resume(v2)\n  trap 1\n}}\n\
         func @f_import(i64) -> i64 export {{\n\
         block0(v0: i64):\n  v1 = call @opaque(v0)\n  invoke block1, unwind block2\n\
         block1: return v1\n\
         block2: cold\n  v2 = landingpad\n  call @sink(v0)\n  call @_Unwind_Resume(v2)\n  trap 1\n}}\n"
    );
    let m = opt_all(&src, &[("f_quiet", &[&[1], &[2]]), ("f_import", &[&[1]])]);
    let tq = text(&m, "f_quiet");
    assert!(!tq.contains("invoke") && !tq.contains("landingpad") && !tq.contains("_Unwind_Resume"), "{tq}");
    let ti = text(&m, "f_import");
    assert!(ti.contains("invoke") && ti.contains("landingpad"), "{ti}");
}

#[test]
fn recursive_drop_glue_nounwind_and_unwinding() {
    let src_nounwind = format!(
        "{PRELUDE}{}{}{}\
         func @f(i64) -> i64 export {{\n\
         block0(v0: i64):\n  call @glue(v0)\n  invoke block1, unwind block3\n\
         block1:\n  call @pair_a(v0)\n  invoke block2, unwind block3\n\
         block2: return v0\n\
         block3: cold\n  v2 = landingpad\n  call @sink(v2)\n  call @_Unwind_Resume(v2)\n  trap 1\n}}\n",
        rec_glue("glue", "glue", "", true),
        rec_glue("pair_a", "pair_b", "", true),
        rec_glue("pair_b", "pair_a", "", false),
    );
    let orig = parse(&src_nounwind);
    for level in [OptLevel::O2, OptLevel::O3] {
        let mut m = orig.clone();
        optimize_module(&mut m, level);
        check(&orig, &m, &[("f", &[&[0], &[3]])]);
        for name in ["f", "glue", "pair_a", "pair_b"] {
            let t = text(&m, name);
            assert!(!t.contains("invoke") && !t.contains("landingpad") && !t.contains("_Unwind_Resume"), "{name} {level:?}:\n{t}");
        }
    }

    let src_unwind = format!(
        "{PRELUDE}{}\
         func @f(i64) -> i64 export {{\n\
         block0(v0: i64):\n  call @glue(v0)\n  invoke block1, unwind block3\n\
         block1: return v0\n\
         block3: cold\n  v2 = landingpad\n  call @sink(v2)\n  call @_Unwind_Resume(v2)\n  trap 1\n}}\n",
        rec_glue("glue", "glue", "  v5 = call @opaque(v0)\n", true),
    );
    let m = opt_all(&src_unwind, &[("f", &[&[0], &[3]])]);
    for name in ["f", "glue"] {
        let t = whole(&m, name);
        assert!(t.contains("invoke") && t.contains("landingpad"), "{name}:\n{t}");
    }
}

#[test]
fn a_local_dropped_past_many_unwinding_calls_stays_in_memory() {
    for (n, exp_stores, exp_loads) in [(8usize, 24usize, 0usize), (9, 3, 1)] {
        let mut src = format!(
            "{PRELUDE}decl @drop3(i64) import nounwind\n\
             func @f(i64, i64, i64) -> i64 export {{\n  ss0 = slot 24 align 8\n\
             block0(v0: i64, v1: i64, v2: i64):\n  v3 = stack_addr ss0\n  store v0, v3\n  store v1, v3+8\n  store v2, v3+16\n  jump block1\n"
        );
        for k in 1..=n {
            src += &format!("block{k}:\n  v{} = call @opaque(v0)\n  invoke block{}, unwind block{}\n", 10 + k, k + 1, 100 + k);
        }
        src += &format!("block{}:\n  v5 = load.i64 v3+8\n  return v5\n", n + 1);
        for k in 1..=n {
            src += &format!("block{}: cold\n  v{} = landingpad\n  jump block99(v{})\n", 100 + k, 200 + k, 200 + k);
        }
        src += "block99(v6: i64): cold\n  call @drop3(v3)\n  call @_Unwind_Resume(v6)\n  trap 1\n}\n";
        let (orig, m, _) = run_pass_fn(&src, "f", "sroa", OptLevel::O2);
        check(&orig, &m, &[("f", &[&[1, 2, 3]])]);
        let _ = opt_all(&src, &[("f", &[&[1, 2, 3]])]);
        let t = text(&m, "f");
        assert_eq!((t.matches("store ").count(), t.matches("load.i64").count()), (exp_stores, exp_loads), "n={n}:\n{t}");
    }
}

#[test]
fn stores_before_unwinding_calls_and_loops_with_unwind_edges() {
    // Stores before invoking or plain unwinding calls survive because pads may observe them.
    let src_stores = format!(
        r#"{PRELUDE}{THROWER}
func @writer(i64, i64) -> i64 local noinline {{
  ss0 = slot 8 align 8
block0(v0: i64, v1: i64):
  v2 = iconst.i64 11
  store v2, v0
  v3 = stack_addr ss0
  v4 = iconst.i64 21
  store v4, v3
  v5 = call @thrower(v1)
  invoke block1, unwind block2
block1:
  v6 = iconst.i64 12
  store v6, v0
  v7 = iconst.i64 22
  store v7, v3
  v8 = load.i64 v3
  v9 = iadd v8, v5
  return v9
block2: cold
  v10 = landingpad
  v11 = load.i64 v3
  call @sink(v11)
  call @_Unwind_Resume(v10)
  trap 1
}}
func @plain(i64, i64) -> i64 local noinline {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 31
  store v2, v0
  v3 = call @thrower(v1)
  v4 = iconst.i64 32
  store v4, v0
  return v3
}}
func @f(i64) -> i64 export {{
  ss0 = slot 8 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = iconst.i64 1
  store v2, v1
  v3 = call @writer(v1, v0)
  invoke block1, unwind block3
block1:
  v4 = call @plain(v1, v0)
  invoke block2, unwind block3
block2:
  v5 = load.i64 v1
  v6 = iadd v5, v3
  v7 = iadd v6, v4
  return v7
block3: cold
  v8 = landingpad
  v9 = load.i64 v1
  call @sink(v9)
  v10 = iconst.i64 -1
  return v10
}}
"#
    );
    let m = opt_all(&src_stores, &[("f", &[&[0], &[1], &[2], &[3]])]);
    assert_eq!(text(&m, "plain").matches("store").count(), 2);

    // Invoke inside a loop with values live across the unwind exit through O1/O2/O3.
    let src_loop = format!(
        r#"{PRELUDE}{THROWER}
func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v2)
block1(v3: i64, v4: i64):
  v5 = icmp ult v3, v0
  brif v5, block2, block4
block2:
  v6 = imul v1, v1
  v7 = iadd v3, v3
  v8 = iadd v7, v1
  v9 = call @thrower(v8)
  invoke block3, unwind block5
block3:
  v10 = iadd v4, v9
  v11 = iadd v10, v6
  v12 = iconst.i64 1
  v13 = iadd v3, v12
  jump block1(v13, v11)
block4: return v4
block5: cold
  v14 = landingpad
  call @sink(v3)
  call @sink(v4)
  call @sink(v6)
  v15 = iadd v14, v4
  return v15
}}
"#
    );
    opt_all(&src_loop, &[("f", &[&[0, 0], &[0, 1], &[1, 0], &[1, 1], &[3, 0], &[3, 1], &[9, 2]])]);
}

#[test]
fn split_unwind_edges_and_text_round_trip() {
    let src = format!(
        r#"{PRELUDE}{THROWER}
func @f(i64) -> i64 export {{
block0(v0: i64):
  v1 = call @thrower(v0)
  invoke block1, unwind block3(v0)
block1:
  v2 = iconst.i64 1
  v3 = iadd v0, v2
  v4 = call @thrower(v3)
  v5 = iadd v4, v1
  invoke block2, unwind block3(v1)
block2: return v5
block3(v6: i64): cold
  v7 = landingpad
  call @sink(v6)
  v8 = iadd v7, v6
  return v8
}}
"#
    );
    let orig = parse_module(&src).unwrap();
    let mut m = orig.clone();
    let id = m.decls.func_by_name("f").unwrap();
    let f = m.bodies[id.index()].as_mut().unwrap();
    assert!(forge_ir::unwind::needs_unwind_split(f));
    assert!(forge_ir::unwind::split_unwind_edges(f));
    assert!(!forge_ir::unwind::needs_unwind_split(f));
    let cases: &[&[i64]] = &[&[0], &[1], &[2], &[3]];
    check(&orig, &m, &[("f", cases)]);
    let t = text(&m, "f");
    assert_eq!(t.matches("landingpad").count(), 2, "{t}");
    assert!(!t.contains("unwind block3"), "{t}");
    let mut o = m.clone();
    optimize_module(&mut o, OptLevel::O3);
    check(&orig, &o, &[("f", cases)]);

    let rt = format!(
        "{PRELUDE}func @f(i64) -> i64 export {{\nblock0(v0: i64):\n  v1 = call @opaque(v0)\n  invoke block1, catch block2\nblock1: return v1\nblock2: cold\n  v2 = landingpad\n  return v2\n}}\n"
    );
    let printed = format!("{}", parse(&rt));
    assert_eq!(printed, format!("{}", parse(&printed)));
    assert!(printed.contains("invoke block1, catch block2") && printed.contains("landingpad") && printed.starts_with("unwind"));
    assert!(printed.contains("decl @sink(i64) import nounwind"));
}

#[test]
fn drop_glue_inlining_and_heap_elision_across_invokes() {
    // 1. Small drop glue inlines into pad -> heapfwd eliminates alloc/dealloc and dead pad.
    let src_small = format!(
        r#"{PRELUDE}{ALLOC}
func @drop_buf(i64) local {{
block0(v0: i64):
  v1 = load.i64 v0
  v2 = load.i64 v0+8
  v3 = iconst.i64 1
  brif v2, block1, block2
block1:
  call @__rust_dealloc(v1, v2, v3)
  return
block2: return
}}
func @f(i64, i64, i64, i64) -> i64 export {{
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64, v2: i64, v3: i64):
  v4 = iconst.i64 1
  v5 = stack_addr ss0
  v6 = call @__rust_alloc(v1, v4)
  brif v6, block1, block5
block1:
  memcpy v6, v0, v1
  store v6, v5
  store v1, v5+8
  brif v3, block3, block2
block2:
  v8 = load.i64 v5
  v9 = call @memcmp(v8, v2, v1)
  v10 = uext.i64 v9
  call @drop_buf(v5)
  return v10
block3: cold
  v7 = call @opaque(v3)
  invoke block6, unwind block4
block6: cold trap 1
block4: cold
  v12 = landingpad
  call @drop_buf(v5)
  call @_Unwind_Resume(v12)
  trap 1
block5: cold trap 1
}}
"#
    );
    let mut m = parse(&src_small);
    optimize_module(&mut m, OptLevel::O2);
    verify_module(&m).unwrap();
    let t = text(&m, "f");
    assert!(!t.contains("__rust_alloc") && !t.contains("__rust_dealloc") && !t.contains("drop_buf"), "{t}");
    assert!(!t.contains("invoke") && !t.contains("_Unwind_Resume"), "{t}");

    // 2. Oversized destructor stays out-of-line in cleanup code.
    let body: String = (0..60).map(|k| format!("  v{} = iconst.i64 {k}\n  call @sink(v{})\n", k + 2, k + 2)).collect();
    let src_big = format!(
        "{PRELUDE}func @drop_big(i64) local {{\nblock0(v0: i64):\n  v1 = load.i64 v0\n{body}  return\n}}\n\
         func @f(i64, i64) -> i64 export {{\n  ss0 = slot 16 align 8\n\
         block0(v0: i64, v1: i64):\n  v5 = stack_addr ss0\n  store v0, v5\n  v7 = call @opaque(v1)\n  invoke block2, unwind block4\n\
         block2:\n  call @drop_big(v5)\n  return v7\n\
         block4: cold\n  v12 = landingpad\n  call @drop_big(v5)\n  call @_Unwind_Resume(v12)\n  trap 1\n}}\n"
    );
    let m = opt_all(&src_big, &[("f", &[&[1, 2]])]);
    assert!(text(&m, "f").contains("call @drop_big"));

    // 3. Unread alloc passed on invoke normal edge & freed in pad is removed.
    let src_pass = format!(
        "{PRELUDE}{ALLOC}func @f(i64, i64) -> i64 export {{\n\
         block0(v0: i64, v1: i64):\n  v2 = iconst.i64 1\n  v3 = iconst.i64 16\n  v4 = call @__rust_alloc(v3, v2)\n  brif v4, block1, block6\n\
         block1:\n  store v0, v4\n  brif v1, block2, block3(v4)\n\
         block2:\n  v5 = call @opaque(v1)\n  invoke block3(v4), unwind block5\n\
         block3(v6: i64):\n  call @__rust_dealloc(v6, v3, v2)\n  return v0\n\
         block5: cold\n  v7 = landingpad\n  call @__rust_dealloc(v4, v3, v2)\n  call @_Unwind_Resume(v7)\n  trap 1\n\
         block6: cold trap 1\n}}\n"
    );
    let mut m = parse(&src_pass);
    optimize_module(&mut m, OptLevel::O2);
    verify_module(&m).unwrap();
    let t = whole(&m, "f");
    assert!(!t.contains("__rust_alloc") && !t.contains("__rust_dealloc") && t.contains("call @opaque"), "{t}");

    // 4. Pointer passed on invoke normal edge and stored globally remains captured on heap.
    let src_cap = format!(
        "{PRELUDE}{ALLOC}data @cell local data align 8 zero 8\n\
         func @keep(i64, i64, i64) local noinline {{\n\
         block0(v0: i64, v1: i64, v6: i64): brif v1, block3, block1(v6)\n\
         block3:\n  v2 = call @opaque(v1)\n  invoke block1(v0), unwind block2\n\
         block1(v3: i64):\n  v4 = symbol_addr @cell\n  store v3, v4\n  return\n\
         block2: cold\n  v5 = landingpad\n  call @_Unwind_Resume(v5)\n  trap 1\n}}\n\
         func @f(i64) -> i64 export {{\n\
         block0(v0: i64):\n  v2 = iconst.i64 8\n  v4 = call @__rust_alloc(v2, v2)\n  brif v4, block1, block6\n\
         block1:\n  store v0, v4\n  v3 = symbol_addr @cell\n  call @keep(v4, v0, v3)\n  v5 = load.i64 v4\n  call @__rust_dealloc(v4, v2, v2)\n  return v5\n\
         block6: cold trap 1\n}}\n"
    );
    let mut m = parse(&src_cap);
    optimize_module(&mut m, OptLevel::O2);
    verify_module(&m).unwrap();
    assert!(text(&m, "f").contains("__rust_alloc"));
}

#[test]
fn cleanup_tagsplit_and_unwind_call_cost() {
    // Cleanup-only tag test does not trigger tagsplit; a second test on the normal path does.
    let src = format!(
        "{PRELUDE}func @f(i64, i64) -> i64 export {{\n\
         block0(v0: i64, v1: i64):\n  v2 = iconst.i64 0\n  brif v0, block1, block2(v2)\n\
         block1:\n  v3 = call @opaque(v0)\n  invoke block2(v3), unwind block6\n\
         block6: cold\n  v20 = landingpad\n  call @_Unwind_Resume(v20)\n  trap 1\n\
         block2(v4: i64):\n  v5 = call @opaque(v1)\n  invoke block3, unwind block4\n\
         block3: brif v4, block7, block8\n\
         block7:\n  call @sink(v4)\n  return v5\n\
         block8: return v5\n\
         block4: cold\n  v6 = landingpad\n  brif v4, block5, block9\n\
         block5: cold\n  call @sink(v4)\n  call @_Unwind_Resume(v6)\n  trap 1\n\
         block9: cold\n  call @_Unwind_Resume(v6)\n  trap 1\n}}\n"
    );
    assert!(!run_pass_fn(&src, "f", "tagsplit", OptLevel::O2).2);
    let src2 = src.replace("block7:\n  call @sink(v4)\n  return v5", "block7:\n  call @sink(v4)\n  brif v4, block8, block8");
    let (orig2, m2, ch2) = run_pass_fn(&src2, "f", "tagsplit", OptLevel::O2);
    assert!(ch2);
    check(&orig2, &m2, &[("f", &[&[0, 1], &[3, 1]])]);

    // Unwind call cost counts warm potentially-unwinding calls only when decls.unwind is true.
    let cost_src = format!(
        "{PRELUDE}func @f(i64) -> i64 export {{\n\
         block0(v0: i64):\n  v1 = call @opaque(v0)\n  call @sink(v1)\n  v2 = call @opaque(v1)\n  brif v2, block1, block2\n\
         block1: cold\n  v3 = call @opaque(v2)\n  call @__forge_test_throw(v3)\n  trap 1\n\
         block2: return v2\n}}\n"
    );
    let m = parse(&cost_src);
    let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
    let base = crate::inline::inline_cost(f);
    assert_eq!(crate::inline::callee_cost(f, &m.decls, 0, &[]), base);
    assert_eq!(crate::inline::callee_cost(f, &m.decls, 10, &[]), base + 20);
    let mut abort = m.decls.clone();
    abort.unwind = false;
    assert_eq!(crate::inline::callee_cost(f, &abort, 10, &[]), base);
}

#[test]
fn resume_only_pads_and_chained_resumes() {
    // Direct resume (f) & shared-block resume (g) become plain calls; catch (h) keeps its pad.
    let src_empty = format!(
        "{PRELUDE}\
         func @f(i64) -> i64 export {{\n\
         block0(v0: i64):\n  v1 = call @opaque(v0)\n  invoke block1, unwind block2\n\
         block1: return v1\n\
         block2: cold\n  v2 = landingpad\n  call @_Unwind_Resume(v2)\n  trap 1\n}}\n\
         func @g(i64) -> i64 export {{\n\
         block0(v0: i64):\n  v1 = call @opaque(v0)\n  invoke block1, unwind block2\n\
         block1:\n  v3 = call @opaque(v1)\n  invoke block4, unwind block5\n\
         block4: return v3\n\
         block2: cold\n  v2 = landingpad\n  jump block3(v2)\n\
         block5: cold\n  v5 = landingpad\n  jump block3(v5)\n\
         block3(v4: i64): cold\n  call @_Unwind_Resume(v4)\n  trap 1\n}}\n\
         func @h(i64) -> i64 export {{\n\
         block0(v0: i64):\n  v1 = call @opaque(v0)\n  invoke block1, catch block2\n\
         block1: return v1\n\
         block2: cold\n  v2 = landingpad\n  call @_Unwind_Resume(v2)\n  trap 1\n}}\n"
    );
    let m = opt_all(&src_empty, &[("f", &[&[1]]), ("g", &[&[2]]), ("h", &[&[3]])]);
    for name in ["f", "g"] {
        let t = text(&m, name);
        assert!(!t.contains("invoke") && !t.contains("landingpad") && !t.contains("_Unwind_Resume"), "{t}");
    }
    assert!(text(&m, "h").contains("invoke") && text(&m, "h").contains("landingpad"));

    // Nested cleanup resumes chain directly to outer pad, leaving one `_Unwind_Resume`.
    let src_chain = format!(
        "{PRELUDE}\
         func @thrower(i64) -> i64 local noinline {{\n\
         block0(v0: i64): brif v0, block1, block2\n\
         block1:\n  call @__forge_test_throw(v0)\n  trap 1\n\
         block2: return v0\n}}\n\
         func @g(i64, i64) -> i64 export {{\n\
         block0(v0: i64, v1: i64):\n  v2 = call @thrower(v0)\n  invoke block1, unwind block2\n\
         block1:\n  v9 = call @thrower(v1)\n  invoke block8, unwind block4\n\
         block8: return v9\n\
         block2: cold\n  v3 = landingpad\n  call @sink(v0)\n  call @_Unwind_Resume(v3)\n  invoke block3, unwind block4\n\
         block3: cold trap 1\n\
         block4: cold\n  v4 = landingpad\n  call @_Unwind_Resume(v4)\n  invoke block5, unwind block6\n\
         block5: cold trap 1\n\
         block6: cold\n  v6 = landingpad\n  call @sink(v6)\n  call @_Unwind_Resume(v6)\n  trap 1\n}}\n\
         func @h(i64, i64) -> i64 export {{\n\
         block0(v0: i64, v1: i64):\n  v2 = call @thrower(v0)\n  invoke block1, unwind block2\n\
         block1:\n  v9 = call @thrower(v1)\n  invoke block8, unwind block6\n\
         block8: return v9\n\
         block2: cold\n  v3 = landingpad\n  call @sink(v0)\n  call @_Unwind_Resume(v3)\n  invoke block3, unwind block6\n\
         block3: cold trap 1\n\
         block6: cold\n  v6 = landingpad\n  jump block7\n\
         block7: cold\n  call @sink(v1)\n  brif v1, block9, block10\n\
         block9: cold\n  call @sink(v6)\n  jump block10\n\
         block10: cold\n  call @_Unwind_Resume(v6)\n  trap 1\n}}\n"
    );
    let m = opt_all(
        &src_chain,
        &[("g", &[&[0, 0], &[7, 0], &[0, 9]]), ("h", &[&[7, 0], &[0, 9], &[7, 9]])],
    );
    for name in ["g", "h"] {
        assert_eq!(text(&m, name).matches("_Unwind_Resume").count(), 1, "{name}:\n{}", text(&m, name));
    }
}

#[test]
fn jump_thread_lifts_constant_before_invoking_call() {
    let src = format!(
        "{PRELUDE}{THROWER}\
         func @f(i64, i64) -> i64 export {{\n\
         block0(v0: i64, v1: i64):\n  v2 = call @thrower(v0)\n  invoke block1, catch block2\n\
         block1:\n  v3 = call @thrower(v1)\n  invoke block3, catch block4\n\
         block3:\n  v20 = iadd v2, v3\n  return v20\n\
         block2: cold\n  v4 = landingpad\n  v5 = iconst.i8 0\n  jump block5(v5)\n\
         block4: cold\n  v6 = landingpad\n  v7 = iconst.i8 1\n  jump block5(v7)\n\
         block5(v9: i8): cold\n  v10 = iconst.i64 1\n  switch v9, block8 [0: block6, 1: block7]\n\
         block6: cold\n  v11 = iadd v1, v10\n  call @sink(v11)\n  jump block8\n\
         block7: cold\n  v12 = isub v1, v10\n  call @sink(v12)\n  jump block8\n\
         block8: cold\n  call @sink(v10)\n  return v10\n}}\n"
    );
    let (orig, m, changed) = run_pass_fn(&src, "f", "jump_thread", OptLevel::O2);
    assert!(changed);
    check(&orig, &m, &[("f", &[&[1, 40], &[0, 41], &[0, 40]])]);
    assert!(!text(&m, "f").contains("switch"));
}

#[test]
fn sroa_storebacks_and_write_once_across_invokes() {
    // Cleanup-only escaping slot: storebacks keep landingpad first at real unwind target.
    let shared = format!(
        "{PRELUDE}{THROWER}decl @sink_mem(i64, i64) import nounwind\n\
         func @f(i64, i64) -> i64 export {{\n  ss0 = slot 8 align 8\n\
         block0(v0: i64, v1: i64):\n  v2 = stack_addr ss0\n  v3 = iconst.i64 8\n  store v0, v2\n  v4 = call @thrower(v0)\n  invoke block1, unwind block3\n\
         block1:\n  store v1, v2\n  v5 = call @thrower(v1)\n  invoke block2, unwind block3\n\
         block2:\n  call @sink_mem(v2, v3)\n  v6 = call @thrower(v1)\n  invoke block4, unwind block3\n\
         block4:\n  v8 = load.i64 v2\n  return v8\n\
         block3: cold\n  v7 = landingpad\n  call @sink_mem(v2, v3)\n  call @_Unwind_Resume(v7)\n  trap 1\n}}\n"
    );
    let private = shared.replace("invoke block1, unwind block3", "invoke block1, unwind block5");
    let private = format!(
        "{}block5: cold\n  v9 = landingpad\n  call @sink_mem(v2, v3)\n  call @_Unwind_Resume(v9)\n  trap 1\n}}\n",
        &private[..private.rfind('}').unwrap()]
    );
    let cases: &[&[i64]] = &[&[13, 2], &[2, 17], &[2, 4]];
    for src in [&shared, &private] {
        let (orig, mut m, changed) = run_pass_fn(src, "f", "sroa", OptLevel::O2);
        assert!(changed);
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                if matches!(f.inst(i), InstData::LandingPad) {
                    assert_eq!(f.block_insts(b)[0], i);
                    assert!(f.layout.iter().any(|&p| matches!(
                        f.terminator(p).map(|t| f.inst(t)),
                        Some(InstData::Invoke { unwind, .. }) if unwind.block == b
                    )));
                }
            }
        }
        forge_ir::unwind::split_unwind_edges(f);
        check(&orig, &m, &[("f", cases)]);
        opt_all(src, &[("f", cases)]);
    }

    // Write-once init stays in memory across invoke; looped write stays promoted in loop header.
    let init_src = "unwind\ndecl @work() import\ndecl @consume(ptr) import nounwind\ndecl @_Unwind_Resume(ptr) import cold\n\
        func @f(i64, i64) export {\n  ss0 = slot 16 align 8\n\
        block0(x: i64, y: i64):\n  p = stack_addr ss0\n  store x, p\n  store y, p+8\n  call @work()\n  invoke block1, unwind block2\n\
        block1:\n  call @consume(p)\n  return\n\
        block2: cold\n  e = landingpad\n  call @consume(p)\n  call @_Unwind_Resume(e)\n  trap 1\n}\n";
    let mut m = parse(init_src);
    let f = m.bodies.iter_mut().flatten().next().unwrap();
    crate::sroa::sroa(f);
    assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Store { .. })).count(), 2);
    verify_module(&m).unwrap();

    let looping = init_src
        .replace("  store x, p", "  jump block3(x)\nblock3(n: i64):\n  store n, p")
        .replace("  call @work()", "  one = iconst.i64 1\n  more = isub n, one\n  brif more, block3(more), block4\nblock4:\n  call @work()");
    let mut m = parse(&looping);
    let f = m.bodies.iter_mut().flatten().next().unwrap();
    let header = f.layout[1];
    crate::sroa::sroa(f);
    assert!(!f.block_insts(header).iter().any(|&i| matches!(f.inst(i), InstData::Store { .. })));
    verify_module(&m).unwrap();
}

#[test]
fn merge_tails_with_invokes_and_trampoline_pads() {
    let invoke_arms = |second_pad: &str, extra_pad: &str| {
        format!(
            "{PRELUDE}{THROWER}\
             func @f(i64, i64) -> i64 export {{\n\
             block0(v0: i64, v1: i64):\n  v2 = iconst.i64 3\n  v3 = icmp ult v1, v2\n  brif v3, block1, block2\n\
             block1:\n  v4 = iconst.i64 5\n  v5 = imul v0, v4\n  call @sink(v5)\n  v6 = call @thrower(v0)\n  invoke block3(v6), unwind block4\n\
             block2:\n  v7 = iconst.i64 9\n  v8 = imul v0, v7\n  call @sink(v8)\n  v9 = call @thrower(v0)\n  invoke block3(v9), unwind {second_pad}\n\
             block3(v10: i64):\n  v11 = iadd v10, v1\n  return v11\n\
             block4: cold\n  v12 = landingpad\n  call @sink(v1)\n  call @_Unwind_Resume(v12)\n  trap 1\n{extra_pad}}}\n"
        )
    };
    let arm_cases: &[&[i64]] = &[&[0, 1], &[2, 7], &[1, 1], &[3, 7], &[4, 2], &[5, 3]];

    let src_same = invoke_arms("block4", "");
    let (orig, m, changed) = run_pass_fn(&src_same, "f", "merge_tails", OptLevel::O2);
    assert!(changed);
    check(&orig, &m, &[("f", arm_cases)]);
    let t = text(&m, "f");
    assert_eq!((t.matches("call @thrower").count(), t.matches("invoke ").count(), t.matches("imul").count()), (1, 1, 1), "{t}");
    let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
    for &b in &f.layout {
        if f.terminator(b).is_some_and(|i| matches!(f.inst(i), InstData::Invoke { .. })) {
            let insts = f.block_insts(b);
            assert!(f.inst(insts[insts.len() - 2]).is_call(), "{t}");
        }
    }
    opt_all(&src_same, &[("f", arm_cases)]);

    let pad5 = "block5: cold\n  v13 = landingpad\n  v14 = iconst.i64 77\n  call @sink(v14)\n  call @_Unwind_Resume(v13)\n  trap 1\n";
    let (orig, m, _) = run_pass_fn(&invoke_arms("block5", pad5), "f", "merge_tails", OptLevel::O2);
    check(&orig, &m, &[("f", arm_cases)]);
    let t = text(&m, "f");
    assert_eq!((t.matches("call @thrower").count(), t.matches("invoke ").count()), (2, 2), "{t}");
    assert!(t.contains("unwind block4") && t.contains("unwind block5"), "{t}");

    let tramp_cases: &[&[i64]] = &[&[4, 0], &[4, 1], &[4, 2], &[4, 3], &[20, 0], &[20, 1], &[20, 2], &[20, 9]];
    for (third_args, exp_invokes, exp_traps) in [("v10, v7, v4", 1, Some(2)), ("v7, v10, v4", 2, None)] {
        let src = format!(
            "{PRELUDE}func @f(i64, i64) -> i64 export {{\n\
             block0(v0: i64, v1: i64):\n  v2 = iconst.i64 5\n  v3 = imul v0, v2\n  v4 = iconst.i64 7\n  v5 = iadd v0, v4\n  v6 = iconst.i64 11\n  v7 = isub v0, v6\n  switch v1, block1 [0: block2, 1: block3, 2: block4]\n\
             block1: return v3\n\
             block2: cold\n  call @__forge_test_throw(v0)\n  invoke block5, unwind block6\n\
             block3: cold\n  call @__forge_test_throw(v0)\n  invoke block7, unwind block8\n\
             block4: cold\n  call @__forge_test_throw(v0)\n  invoke block9, unwind block10\n\
             block5: cold trap 1\n\
             block6: cold\n  v8 = landingpad\n  jump block11(v8, v3, v4)\n\
             block7: cold trap 1\n\
             block8: cold\n  v9 = landingpad\n  jump block11(v9, v5, v4)\n\
             block9: cold trap 1\n\
             block10: cold\n  v10 = landingpad\n  jump block11({third_args})\n\
             block11(v11: i64, v12: i64, v13: i64): cold\n  call @sink(v12)\n  call @sink(v13)\n  call @_Unwind_Resume(v11)\n  trap 1\n}}\n"
        );
        let (orig, m, changed) = run_pass_fn(&src, "f", "merge_tails", OptLevel::O2);
        assert!(changed);
        check(&orig, &m, &[("f", tramp_cases)]);
        let t = text(&m, "f");
        assert_eq!((t.matches("call @__forge_test_throw").count(), t.matches("invoke ").count(), t.matches("landingpad").count()), (exp_invokes, exp_invokes, exp_invokes), "{t}");
        if let Some(traps) = exp_traps {
            assert_eq!(t.matches("trap 1").count(), traps, "{t}");
        }
        assert!(!forge_ir::unwind::needs_unwind_split(m.body(m.decls.func_by_name("f").unwrap()).unwrap()), "{t}");
        opt_all(&src, &[("f", tramp_cases)]);
    }
}

#[test]
fn tail_recursion_keeps_a_cleanup_per_level() {
    let src = format!(
        "{PRELUDE}\
         func @down(i64) -> i64 export {{\n\
         block0(v0: i64):\n  v1 = iconst.i64 0\n  v2 = icmp eq v0, v1\n  brif v2, block1, block2\n\
         block1:\n  v3 = iconst.i64 9\n  call @__forge_test_throw(v3)\n  trap 1\n\
         block2:\n  v4 = iconst.i64 1\n  v5 = isub v0, v4\n  v6 = call @down(v5)\n  invoke block3, unwind block4\n\
         block3:\n  v7 = iadd v6, v0\n  return v7\n\
         block4: cold\n  v8 = landingpad\n  call @sink(v0)\n  call @_Unwind_Resume(v8)\n  trap 1\n}}\n\
         func @count(i64, i64) -> i64 export {{\n\
         block0(v0: i64, v1: i64):\n  v2 = iconst.i64 0\n  v3 = icmp eq v0, v2\n  brif v3, block1, block2\n\
         block1: return v1\n\
         block2:\n  v4 = iconst.i64 1\n  v5 = isub v0, v4\n  v6 = iadd v1, v4\n  v7 = call @count(v5, v6)\n  return v7\n}}\n"
    );
    let m = opt_all(
        &src,
        &[("down", &[&[0], &[1], &[2], &[3], &[4]]), ("count", &[&[0, 3], &[1, 3], &[2, 3], &[3, 3], &[4, 3]])],
    );
    assert!(text(&m, "down").contains("call @down"));
    assert!(!text(&m, "count").contains("call @count"));
}
