//! Cross-pass end-to-end pipeline, ABI/target/unwind/lifetime soundness,
//! pass-coverage (for passes without pass-local unit tests), and differential
//! interpreter tests on Forge IR shaped like rustc's lowering output.

use forge_interp::{Val, check_refines, run_outcome};
use forge_ir::print::function_to_string;
use forge_ir::verify::verify_module;

use crate::test_util::{count_ops as count, interp_check, opt as opt_mod, opt_target, parse};
use crate::*;

fn text(m: &Module, name: &str) -> String {
    let id = m.decls.func_by_name(name).unwrap();
    if m.body(id).is_some() { crate::test_util::text(m, name) } else { String::from("<removed>") }
}

/// [`text`] with the half `fastpath` moved out of the function, if any.
fn whole(m: &Module, name: &str) -> String {
    let slow = format!("{name}.slow");
    let mut t = text(m, name);
    if m.decls.func_by_name(&slow).is_some() {
        t += &text(m, &slow);
    }
    t
}

/// Optimizes a copy at `level` and checks it against the original on `runs`.
fn opt(src: &str, level: OptLevel, runs: &[(&str, Vec<Val>)]) -> Module {
    let m = opt_mod(src, level);
    if !runs.is_empty() {
        check_runs(src, &m, runs);
    }
    m
}

/// Checks a transformed module against the original source on `runs`.
fn check_runs(src: &str, m: &Module, runs: &[(&str, Vec<Val>)]) {
    let orig = parse(src);
    for (name, args) in runs {
        interp_check(&orig, m, name, std::slice::from_ref(args));
    }
}

/// Applies a list of passes to every function, checking verifier + alias invariants.
fn passes(src: &str, list: &[&str]) -> Module {
    passes_at(src, list, OptLevel::O2)
}

fn passes_at(src: &str, list: &[&str], level: OptLevel) -> Module {
    let mut m = parse(src);
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level, attrs: None };
    for b in m.bodies.iter_mut().flatten() {
        for p in list {
            run_pass(p, b, &cx);
            forge_ir::verify::verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("{p}: {e}\n{b}"));
            if let Some((blk, i, v)) = crate::util::find_aliased_operand(b) {
                panic!("{p}: aliased operand {v} in {i} ({blk})\n{b}");
            }
        }
    }
    m
}

#[track_caller]
fn assert_has(t: &str, s: &str) {
    assert!(t.contains(s), "expected `{s}` in:\n{t}");
}

#[track_caller]
fn assert_not(t: &str, s: &str) {
    assert!(!t.contains(s), "unexpected `{s}` in:\n{t}");
}

// --------------------------------------------------------- E2E O1/O2/O3 pipeline

#[test]
fn widened_readonly_loads_respect_each_words_lifetime() {
    let src = r#"
data @pair local data align 16 zero 16
func @read(i64) -> i32 local alwaysinline {
block0(v0: i64):
  v1 = load.i64 notrap readonly v0
  v2 = load.i64 notrap readonly scoped v0+8
  v3 = splat.i64x2 v1
  v4 = insertlane.i64x2 v3, v2, 1
  v5 = vbitmask.i8x16 v4
  return v5
}
func @change(i64) local noinline {
block0(v0: i64):
  v1 = iconst.i64 -1
  store v1, v0+8
  return
}
func @f() -> i32 export {
block0:
  v0 = symbol_addr @pair
  v1 = call @read(v0)
  call @change(v0)
  v2 = call @read(v0)
  v3 = isub v2, v1
  return v3
}
"#;
    // A library may have widened its loads before whole-program inlining.
    let mut m = passes(src, &["instcombine", "dce"]);
    assert_has(&text(&m, "read"), "load.v128");
    optimize_module(&mut m, OptLevel::O3);
    check_runs(src, &m, &[("f", vec![])]);
}

#[test]
fn enum_tag_switch_folds() {
    // let x: Option<u32> = Some(v); match x { Some(y) => y + 1, None => 0 }
    let src = r#"
func @f(i32) -> i32 export {
  ss0 = slot 8 align 4
block0(v0: i32):
  v1 = stack_addr ss0
  v2 = iconst.i32 1
  store v2, v1
  store v0, v1+4
  v3 = load.i32 v1
  switch v3, block2 [0: block1, 1: block3]
block1:
  v4 = iconst.i32 0
  return v4
block2:
  trap 0
block3:
  v5 = load.i32 v1+4
  v6 = iconst.i32 1
  v7 = iadd v5, v6
  return v7
}
"#;
    let m = opt(src, OptLevel::O2, &[("f", vec![Val::i32(41)])]);
    let t = text(&m, "f");
    assert_not(&t, "switch");
    assert_not(&t, "load");
    assert_not(&t, "trap 0");
    assert_eq!(t.lines().filter(|l| l.starts_with("block")).count(), 1, "{t}");
}

#[test]
fn bounds_check_in_counted_loop_is_removed() {
    // Scalar pipeline (the vectorized loop adds guard compares).
    VECTORIZE_OVERRIDE.with(|o| o.set(Some(false)));
    // for i in 0..len { acc += a[i] }   (a: &[i64], len == a.len())
    let src = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @sum(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v2)
block1(v3: i64, v4: i64):
  v5 = icmp ult v3, v1
  brif v5, block2, block4
block2:
  v6 = icmp ult v3, v1
  brif v6, block3, block5
block3:
  v7 = iconst.i64 8
  v8 = imul v3, v7
  v9 = iadd v0, v8
  v10 = load.i64 notrap aligned v9
  v11 = iadd v4, v10
  v12 = iconst.i64 1
  v13 = iadd v3, v12
  jump block1(v13, v11)
block4:
  return v4
block5: cold
  call @panic_bounds(v3, v1)
  trap 1
}
"#;
    let m = opt(src, OptLevel::O2, &[]);
    let t = text(&m, "sum");
    assert_not(&t, "panic_bounds(");
    assert_not(&t, "trap 1");
    assert_eq!(count(&t, "icmp"), 1, "{t}");
    assert_has(&t, "ishl");
}

#[test]
fn reversed_index_bounds_check_is_removed() {
    // for i in 0..n { a[n - 1 - i] }: the check `n - 1 - i < n` follows
    // from `i < n`.
    let src = r#"
decl @panic() import cold noreturn
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v1, v1)
block1(v2: i64, v3: i64):
  v4 = icmp ult v2, v0
  brif v4, block2, block5
block2:
  v5 = iconst.i64 -1
  v6 = iadd v0, v5
  v7 = isub v6, v2
  v8 = icmp ugt v0, v7
  brif v8, block3, block4
block3:
  v9 = iadd v3, v7
  v10 = iconst.i64 1
  v11 = iadd v2, v10
  jump block1(v11, v9)
block4: cold
  call @panic()
  trap 1
block5:
  return v3
}
"#;
    let runs = [("f", vec![Val::u64(0)]), ("f", vec![Val::u64(5)])];
    let m = opt(src, OptLevel::O2, &runs);
    assert_not(&text(&m, "f"), "@panic");
}

#[test]
fn overflow_check_on_loop_counter_is_removed() {
    // debug-style `i += 1` with overflow check inside `while i < n`
    let src = r#"
decl @panic_overflow() import cold noreturn
func @f(i64, i32) -> i64, i32 export {
block0(v0: i64, v1: i32):
  v2 = iconst.i64 0
  v20 = iconst.i32 0
  jump block1(v2, v20)
block1(v3: i64, v21: i32):
  v4 = icmp ult v3, v0
  brif v4, block2, block4
block2:
  v5 = iconst.i64 1
  v6, v7 = uadd_overflow v3, v5
  brif v7, block5, block3
block3:
  v22 = iconst.i32 100
  v23 = icmp slt v21, v22
  v24 = iconst.i32 1
  v25, v26 = sadd_overflow v21, v24
  v27 = select v23, v25, v21
  v28 = select v23, v26, v26
  brif v28, block5, block6
block6:
  jump block1(v6, v27)
block4:
  return v3, v21
block5: cold
  call @panic_overflow()
  trap 1
}
"#;
    let m = opt(src, OptLevel::O2, &[("f", vec![Val::i64(5), Val::i32(0)]), ("f", vec![Val::i64(1000), Val::i32(0)])]);
    let t = text(&m, "f");
    assert_not(&t, "uadd_overflow");
    // The signed counter is not guarded on every path: its check stays.
    assert_has(&t, "sadd_overflow");
}

#[test]
fn overflow_facts_respect_signedness_and_strictness() {
    // x <s 5 says nothing about unsigned overflow of x + 1 (x = -1);
    // x <=u y says nothing about x + 1 (x = y = MAX).
    let src = r#"
decl @sink(i64) import
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 5
  v3 = icmp slt v0, v2
  brif v3, block1, block2
block1:
  v4 = iconst.i64 1
  v5, v6 = uadd_overflow v0, v4
  v7 = uext.i64 v6
  call @sink(v7)
  v8 = icmp ule v0, v1
  brif v8, block3, block2
block3:
  v9, v10 = uadd_overflow v0, v4
  v11 = uext.i64 v10
  call @sink(v11)
  v12, v13 = sadd_overflow v0, v4
  v14 = uext.i64 v13
  call @sink(v14)
  jump block2
block2:
  return v0
}
"#;
    let runs = vec![
        ("f", vec![Val::i64(-1), Val::i64(-1)]),
        ("f", vec![Val::i64(i64::MAX), Val::i64(-1)]),
        ("f", vec![Val::i64(3), Val::i64(4)]),
    ];
    let m = passes(src, &["cse", "dce"]);
    check_runs(src, &m, &runs);
    let _ = opt(src, OptLevel::O2, &runs);
}

#[test]
fn closure_env_slot_disappears_after_inlining() {
    // let k = 3; v.map(|x| x * k) -- the closure takes a pointer to its env.
    let src = r#"
func @closure(i64, i64) -> i64 local {
block0(v0: i64, v1: i64):
  v2 = load.i64 notrap aligned v0
  v3 = imul v1, v2
  return v3
}
func @apply(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = iconst.i64 3
  store v2, v1
  v3 = call @closure(v1, v0)
  return v3
}
"#;
    let m = opt(src, OptLevel::O2, &[("apply", vec![Val::i64(7)])]);
    let t = text(&m, "apply");
    assert_not(&t, "call");
    assert_not(&t, "slot");
    assert_not(&t, "load");
    assert_has(&t, "imul");
}

#[test]
fn division_by_constants_is_strength_reduced() {
    let src = r#"
func @f(i64, i32, i8, i64) -> i64, i32, i8, i64, i64 export {
block0(v0: i64, v1: i32, v2: i8, v3: i64):
  v4 = iconst.i64 10
  v5 = udiv v0, v4
  v6 = iconst.i32 7
  v7 = sdiv v1, v6
  v8 = iconst.i8 3
  v9 = urem v2, v8
  v10 = iconst.i64 16
  v11 = sdiv v3, v10
  v12 = iconst.i64 -1000
  v13 = srem v3, v12
  return v5, v7, v9, v11, v13
}
"#;
    let mut runs = Vec::new();
    for &(a, b, c, d) in &[(0i64, 0i32, 0i8, 0i64), (12345, -7, -1, -17), (i64::MAX, i32::MIN, 127, i64::MIN), (-1, 99, -128, 99999)] {
        runs.push(("f", vec![Val::i64(a), Val::i32(b), Val::i8(c), Val::i64(d)]));
    }
    let m = opt(src, OptLevel::O2, &runs);
    let t = text(&m, "f");
    for op in ["udiv", "sdiv", "urem", "srem"] {
        assert_not(&t, &format!("= {op} "));
    }
    assert_has(&t, "umulhi");
    assert_has(&t, "smulhi");
}

#[test]
fn wide_division_by_constants_is_strength_reduced() {
    let src = r#"
func @f(i128, i128) -> i128, i128 export {
block0(v0: i128, v1: i128):
  v2 = iconst.i128 10
  v3 = udiv v0, v2
  v4 = iconst.i128 7
  v5 = urem v1, v4
  return v3, v5
}
"#;
    let runs = [
        ("f", vec![Val::i128(0), Val::i128(0)]),
        ("f", vec![Val::i128(123456789012345678901234567890), Val::i128(-7)]),
        ("f", vec![Val::i128(-1), Val::i128(i128::MIN)]),
        ("f", vec![Val::i128(i128::MAX), Val::i128(i128::MAX)]),
    ];
    let m = opt(src, OptLevel::O2, &runs);
    let t = text(&m, "f");
    assert_not(&t, "= udiv ");
    assert_not(&t, "= urem ");
    assert_has(&t, "umulhi");
}

#[test]
fn small_helpers_are_inlined_and_removed() {
    let src = r#"
func @add1(i64) -> i64 local {
block0(v0: i64):
  v1 = iconst.i64 1
  v2 = iadd v0, v1
  return v2
}
func @twice(i64) -> i64 local inlinehint {
block0(v0: i64):
  v1 = call @add1(v0)
  v2 = call @add1(v1)
  return v2
}
func @main(i64) -> i64 export {
block0(v0: i64):
  v1 = call @twice(v0)
  v2 = call @twice(v1)
  return v2
}
"#;
    let m = opt(src, OptLevel::O2, &[("main", vec![Val::i64(5)])]);
    let t = text(&m, "main");
    assert_not(&t, "call");
    assert_has(&t, "iconst.i64 4");
    assert_eq!(count(&t, "iadd"), 1, "{t}");
    assert_eq!(text(&m, "add1"), "<removed>");
    assert_eq!(text(&m, "twice"), "<removed>");
}

#[test]
fn inliner_respects_noinline_recursion_and_cold() {
    let src = r#"
func @rec(i64) -> i64 local {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = icmp eq v0, v1
  brif v2, block1, block2
block1:
  return v0
block2:
  v3 = iconst.i64 1
  v4 = isub v0, v3
  v5 = call @rec(v4)
  v6 = isub v0, v5
  return v6
}
func @never(i64) -> i64 local noinline {
block0(v0: i64):
  return v0
}
func @coldfn(i64) -> i64 local cold {
block0(v0: i64):
  return v0
}
func @main(i64) -> i64 export {
block0(v0: i64):
  v1 = call @rec(v0)
  v2 = call @never(v1)
  v3 = call @coldfn(v2)
  return v3
}
"#;
    let m = opt(src, OptLevel::O3, &[("main", vec![Val::i64(5)])]);
    let t = text(&m, "main");
    assert_has(&t, "call @never");
    assert_has(&t, "call @coldfn");
    assert_ne!(text(&m, "rec"), "<removed>");
}

/// Every call of the local `@g` passes 3 for its first parameter: its
/// compare gets the constant; `@h`'s second call passes another value.
#[test]
fn ipcp_propagates_a_constant_every_call_passes() {
    let src = r#"
func @g(i64, i64) -> i64 local {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 3
  v3 = icmp eq v0, v2
  brif v3, block1, block2
block1:
  return v1
block2:
  return v0
}
func @h(i64) -> i64 local {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = icmp eq v0, v1
  brif v2, block1, block2
block1:
  return v0
block2:
  return v1
}
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 3
  v2 = call @g(v1, v0)
  v3 = call @g(v1, v2)
  v4 = call @h(v1)
  v5 = call @h(v0)
  v6 = iadd v3, v4
  v7 = iadd v6, v5
  return v7
}
"#;
    let mut m = parse(src);
    assert_eq!(crate::ipcp::propagate_constant_args(&mut m), 1);
    let g = text(&m, "g");
    assert!(g.contains("icmp eq v4, v2") || !g.contains("icmp eq v0"), "{g}");
    assert!(text(&m, "h").contains("icmp eq v0"));
    let _ = opt(src, OptLevel::O2, &[("f", vec![Val::i64(5)])]);
}

#[test]
fn pipeline_dce_keeps_the_definition_of_an_aliased_operand() {
    let mut m = parse(r#"
func @f() -> i64 export {
block0:
  a = iconst.i64 1
  b = iconst.i64 2
  return b
}
"#);
    let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
    let f = m.bodies.iter_mut().flatten().next().unwrap();
    let entry = f.entry_block().unwrap();
    let &[a_inst, b_inst, ret] = f.block_insts(entry) else { panic!("expected two constants and a return") };
    let a = f.first_result(a_inst);
    let b = f.first_result(b_inst);
    f.replace_uses(b, a);

    run_passes(&["dce"], f, &cx);

    assert_eq!(f.block_insts(entry), &[a_inst, ret]);
    let forge_ir::InstData::Return { args } = *f.inst(ret) else { panic!("expected return") };
    assert_eq!(f.list(args), &[a]);
    forge_ir::verify::verify_function(f, Some(cx.decls)).unwrap();
}

#[test]
fn pipeline_cse_uses_the_cfg_after_layout_reorders_a_diamond() {
    let mut m = parse(r#"
func @f(i8, i64) -> i64 export {
block0(cond: i8, x: i64):
  brif cond, block1, block2
block2:
  jump block3
block1:
  jump block3
block3:
  y = iadd x, x
  return y
}
"#);
    let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
    let f = m.bodies.iter_mut().flatten().next().unwrap();
    let &[entry, else_block, then_block, join] = f.layout.as_slice() else { panic!("expected a diamond") };

    let layout_idx = PASSES.iter().position(|p| p.name == "layout").unwrap();
    assert!(!options().steps[layout_idx].cfg_preserving);

    run_passes(&["layout", "cse"], f, &cx);

    assert_eq!(f.layout, [entry, then_block, else_block, join]);
    forge_ir::verify::verify_function(f, Some(cx.decls)).unwrap();
}

#[test]
fn dead_local_functions_are_removed() {
    let src = r#"
func @unused(i64) -> i64 local {
block0(v0: i64):
  return v0
}
func @used_by_ptr(i64) -> i64 local {
block0(v0: i64):
  return v0
}
func @main(i64) -> i64 export {
block0(v0: i64):
  v1 = symbol_addr @used_by_ptr
  v2 = iadd v1, v0
  return v2
}
"#;
    let m = opt(src, OptLevel::O1, &[]);
    assert_eq!(text(&m, "unused"), "<removed>");
    assert_ne!(text(&m, "used_by_ptr"), "<removed>");
}

#[test]
fn volatile_and_atomics_are_preserved() {
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  store volatile v1, v0
  store volatile v1, v0
  v2 = load.i64 volatile v0
  v3 = load.i64 volatile v0
  v4 = atomic_rmw.i64 add seqcst v0, v1
  v5 = atomic_load.i64 acquire v0
  v6 = iadd v2, v3
  v7 = iadd v6, v5
  return v7
}
"#;
    let m = opt(src, OptLevel::O3, &[]);
    let t = text(&m, "f");
    assert_eq!(count(&t, "store volatile"), 2, "{t}");
    assert_eq!(count(&t, "load.i64 volatile"), 2, "{t}");
    assert_has(&t, "atomic_rmw");
    assert_has(&t, "atomic_load");
}

#[test]
fn o0_is_identity() {
    let src = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = iadd v0, v1
  return v2
}
"#;
    let orig = parse(src);
    let mut m = orig.clone();
    optimize_module(&mut m, OptLevel::O0);
    assert_eq!(format!("{orig}"), format!("{m}"));
}

#[test]
fn jump_threading_through_option_tag() {
    // Scalar pipeline (the vectorized loop adds guard compares).
    VECTORIZE_OVERRIDE.with(|o| o.set(Some(false)));
    // while let Some(x) = it.next() { acc += x }  with Range::next inlined.
    let src = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v1, v1)
block1(v2: i64, v3: i64):
  v4 = icmp ult v2, v0
  brif v4, block2, block3
block2:
  v5 = iconst.i64 1
  v6 = iadd v2, v5
  v7 = iconst.i8 1
  jump block4(v7, v2, v6)
block3:
  v8 = iconst.i8 0
  v9 = iconst.i64 0
  jump block4(v8, v9, v2)
block4(v10: i8, v11: i64, v12: i64):
  switch v10, block7 [0: block5, 1: block6]
block5:
  return v3
block6:
  v13 = iadd v3, v11
  jump block1(v12, v13)
block7:
  trap 0
}
"#;
    let m = opt(src, OptLevel::O2, &[("f", vec![Val::i64(10)]), ("f", vec![Val::i64(0)])]);
    let t = text(&m, "f");
    assert_not(&t, "switch");
    assert_not(&t, "i8");
    assert_eq!(count(&t, "icmp"), 1, "{t}");
    let m = passes(src, &["jump_thread", "cfg_simplify", "dce"]);
    let t = text(&m, "f");
    assert_not(&t, "switch");
}

#[test]
fn loads_from_rodata_fold_and_switch_on_bools() {
    let src = r#"
decl @ext() import
data @layout local rodata align 8 = "\08\00\00\00\00\00\00\00\10\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00" reloc 16 @ext+4
func @f(i64) -> i64, i64, i64 export {
block0(v0: i64):
  v1 = symbol_addr @layout
  v2 = load.i64 notrap v1
  v3 = load.i32 notrap v1+8
  v4 = uext.i64 v3
  v5 = load.i64 notrap v1+16
  v6 = select v0, v2, v4
  v7 = iconst.i64 1
  v8 = iconst.i64 0
  v9 = select v0, v7, v8
  switch v9, block3 [0: block1, 1: block2]
block1:
  return v6, v5, v8
block2:
  return v6, v5, v7
block3:
  trap 0
}
"#;
    let m = opt(src, OptLevel::O2, &[("f", vec![Val::i64(0)]), ("f", vec![Val::i64(5)])]);
    let t = text(&m, "f");
    assert_not(&t, "load");
    assert_not(&t, "switch");
    assert_has(&t, "symbol_addr @ext+4");
}

#[test]
fn vector_constant_folding() {
    // Every vector op on constants folds; the result is a scalar constant.
    let src = r#"
func @v() -> i64, f64, i32, i64, i32 export {
block0:
  v0 = iconst.i64 10
  v1 = fconst.f64 0x4008000000000000
  v2 = splat.i64x2 v0
  v3 = vconst 0x5, 0xfffffffffffffffd
  v4 = viadd.i64x2 v2, v3
  v5 = extractlane.i64x2 v4, 1
  v6 = splat.f64x2 v1
  v7 = vfmul.f64x2 v6, v6
  v8 = insertlane.f64x2 v7, v1, 0
  v9 = vreduce_fadd.f64x2 v8
  v10 = vconst 0x200000001, 0x400000003
  v11 = vicmp.i32x4 ugt v10, v10
  v12 = vbnot.i32x4 v11
  v13 = vselect v12, v10, v11
  v14 = shuffle v13, v13, [12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3]
  v15 = vreduce_umax.i32x4 v14
  v16 = extractlane.i32x4 v14, 0
  v17 = vstof.f64x2 v4
  v18 = vftos_sat.i64x2 v17
  v19 = vreduce_iadd.i64x2 v18
  v20 = vfcmp.f64x2 lt v6, v7
  return v5, v9, v16, v19, v15
}
"#;
    let m = opt(src, OptLevel::O2, &[("v", vec![])]);
    let t = text(&m, "v");
    for op in ["splat", "vconst", "extractlane", "insertlane", "vreduce", "shuffle", "vselect", "vicmp", "vfmul", "viadd"] {
        assert_not(&t, op);
    }
}

#[test]
fn vector_identities() {
    let src = r#"
func @v(i64, f64, v128, v128) -> i64, f64, i64, v128, v128, v128, i64 export {
block0(v0: i64, v1: f64, v2: v128, v3: v128):
  v4 = splat.i64x2 v0
  v5 = extractlane.i64x2 v4, 1
  v6 = insertlane.f64x2 v2, v1, 1
  v7 = extractlane.f64x2 v6, 1
  v8 = extractlane.i64x2 v6, 0
  v9 = vconst 0x0, 0x0
  v10 = viadd.i32x4 v3, v9
  v11 = vbxor.i64x2 v2, v2
  v12 = vconst 0xffffffffffffffff, 0xffffffffffffffff
  v13 = vselect v12, v10, v11
  v14 = shuffle v2, v3, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
  v15 = shuffle v2, v3, [16, 17, 18, 19, 20, 21, 22, 23, 8, 9, 10, 11, 12, 13, 14, 15]
  v16 = extractlane.i64x2 v15, 0
  return v5, v7, v8, v13, v14, v11, v16
}
"#;
    let args = vec![Val::i64(7), Val::f64(2.5), Val::new(forge_ir::Type::V128, 0x1111_2222_3333_4444_5555_6666_7777_8888), Val::new(forge_ir::Type::V128, 0x9999)];
    let m = opt(src, OptLevel::O2, &[("v", args)]);
    let t = text(&m, "v");
    assert_not(&t, "splat");
    assert_not(&t, "insertlane");
    assert_not(&t, "viadd");
    assert_not(&t, "vselect");
    assert_not(&t, "shuffle");
    assert_not(&t, "vbxor");
    // extractlane(v15, 0) reads bytes 16..24 = lane 0 of v3.
    assert_has(&t, "extractlane.i64x2 v3, 0");
}

/// `s == "abstract"` (str equality): a length check, then `memcmp` of
/// `s.len()` bytes. Equality propagation makes the length constant and the
/// memcmp becomes loads.
const STR_EQ: &str = r#"
data @kw local rodata align 1 = "abstract"
data @s1 local rodata align 1 = "abstract"
data @s2 local rodata align 1 = "abstracx"
decl @memcmp(i64, i64, i64) -> i32 import
func @eq(i64, i64) -> i8 export {
block0(v0: i64, v1: i64):
  v10 = symbol_addr @s1
  v11 = symbol_addr @s2
  v12 = iconst.i64 0
  v13 = icmp eq v0, v12
  v14 = select v13, v10, v11
  v2 = iconst.i64 8
  v3 = icmp ne v1, v2
  brif v3, block2, block1
block1:
  v4 = symbol_addr @kw
  v5 = call @memcmp(v14, v4, v1)
  brif v5, block2, block4
block4:
  v7 = iconst.i8 1
  jump block3(v7)
block2:
  v8 = iconst.i8 0
  jump block3(v8)
block3(v9: i8):
  return v9
}
"#;

#[test]
fn str_eq_memcmp_is_expanded() {
    let runs = [
        ("eq", vec![Val::u64(0), Val::u64(8)]),
        ("eq", vec![Val::u64(1), Val::u64(8)]),
        ("eq", vec![Val::u64(0), Val::u64(7)]),
    ];
    let m = opt(STR_EQ, OptLevel::O2, &runs);
    let t = text(&m, "eq");
    assert_not(&t, "memcmp");
    assert_has(&t, "load.i64");
}

/// `memcmp` of a constant length whose sign is used (`[u8; N]: Ord`).
/// Rows of 24 bytes differ in the first byte, middle, and last byte of a
/// 16-byte key, with bytes over 0x7f (unsigned order).
#[test]
fn memcmp_order_of_constant_length_is_expanded() {
    use std::fmt::Write as _;
    let lens = [1usize, 2, 3, 5, 7, 8, 9, 12, 15, 16];
    let mut src = String::from(
        "data @rows local rodata align 1 = \"abcdefghijklmnopqrstuvwxabcdefghijklmnoqqrstuvwxabcdefg\\ffijklmnopqrstuvwx\\80bcdefghijklmnopqrstuvwxabcdefghijkl\\7fnopqrstuvwxabcdefghi\\81klmnopqrstuvwx\"\n\
         decl @memcmp(i64, i64, i64) -> i32 import\n",
    );
    for n in lens {
        writeln!(
            src,
            "func @c{n}(i64, i64) -> i8 export {{\n\
             block0(v0: i64, v1: i64):\n\
               v2 = iconst.i64 24\n  v3 = imul v0, v2\n  v4 = imul v1, v2\n\
               v5 = symbol_addr @rows\n  v6 = iadd v5, v3\n  v7 = iadd v5, v4\n\
               v8 = iconst.i64 {n}\n  v9 = call @memcmp(v6, v7, v8)\n\
               v10 = iconst.i32 0\n  v11 = icmp slt v9, v10\n  v12 = icmp sgt v9, v10\n\
               v13 = iconst.i8 1\n  v14 = ishl v12, v13\n  v15 = bor v14, v11\n  return v15\n}}"
        )
        .unwrap();
    }
    let names: Vec<String> = lens.iter().map(|n| format!("c{n}")).collect();
    let mut runs = Vec::new();
    for f in &names {
        for a in 0..6u64 {
            for b in 0..6u64 {
                runs.push((f.as_str(), vec![Val::u64(a), Val::u64(b)]));
            }
        }
    }
    let m = opt(&src, OptLevel::O2, &runs);
    for f in &names {
        assert_not(&text(&m, f), "memcmp");
    }
    assert_has(&text(&m, "c16"), "bswap");
}

/// `["ab", "xyz", "q"].iter().any(|p| s.starts_with(p))`: a pointer loop
/// over a rodata table with an early exit. Unrolled, every entry's pointer
/// and length are constants and the memcmps become loads.
const STR_TABLE_ANY: &str = r#"
data @a local rodata align 1 = "ab"
data @b local rodata align 1 = "xyz"
data @c local rodata align 1 = "q"
data @tab local rodata align 8 = "\00\00\00\00\00\00\00\00\02\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\03\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00" reloc 0 @a reloc 16 @b reloc 32 @c
data @s1 local rodata align 1 = "xyzw"
data @s2 local rodata align 1 = "xyw!"
decl @memcmp(i64, i64, i64) -> i32 import
func @f(i64, i64) -> i8 export {
block0(v0: i64, v1: i64):
  v20 = symbol_addr @s1
  v21 = symbol_addr @s2
  v22 = iconst.i64 0
  v23 = icmp eq v0, v22
  v2 = select v23, v20, v21
  v3 = symbol_addr @tab
  v4 = iconst.i64 16
  v5 = symbol_addr @tab+48
  jump block1(v3)
block1(v6: i64):
  v7 = nonnull.i64 v6
  v8 = icmp eq v5, v7
  brif v8, block2, block3
block2:
  v9 = iconst.i8 0
  return v9
block3:
  v10 = iadd v4, v7
  v11 = load.i64 notrap v6
  v12 = load.i64 notrap v6+8
  v13 = nonnull.i64 v11
  v14 = icmp uge v1, v12
  brif v14, block4, block1(v10)
block4:
  v15 = call @memcmp(v13, v2, v12)
  brif v15, block1(v10), block5
block5:
  v16 = iconst.i8 1
  return v16
}
"#;

#[test]
fn any_over_constant_str_table_is_unrolled() {
    let src = STR_TABLE_ANY;
    let runs = [
        ("f", vec![Val::u64(0), Val::u64(4)]),
        ("f", vec![Val::u64(1), Val::u64(4)]),
        ("f", vec![Val::u64(0), Val::u64(2)]),
        ("f", vec![Val::u64(1), Val::u64(1)]),
    ];
    let m = opt(src, OptLevel::O3, &runs);
    let t = text(&m, "f");
    assert_not(&t, "memcmp");
    assert_not(&t, "@tab");
    // The early exit uses a loop value directly (the matched length): each
    // copy hands its own to the exit block as an argument of its exit edge.
    let src2 = src.replace("  v16 = iconst.i8 1\n  return v16", "  v16 = trunc.i8 v12\n  return v16");
    let runs2 = [
        ("f", vec![Val::u64(0), Val::u64(4)]),
        ("f", vec![Val::u64(1), Val::u64(4)]),
        ("f", vec![Val::u64(0), Val::u64(2)]),
        ("f", vec![Val::u64(1), Val::u64(1)]),
    ];
    let m = opt(&src2, OptLevel::O3, &runs2);
    let t = text(&m, "f");
    assert_not(&t, "memcmp");
    assert_not(&t, "@tab");
}

/// The table loop of [`STR_TABLE_ANY`] with a body too large for the call
/// budget: its `memcmp` takes a length read from the table, a constant in
/// each copy, so it is not a call the copies repeat, and the loop unrolls.
#[test]
fn long_memcmp_with_ordering_use_is_kept() {
    // `a.cmp(b)` needs memcmp's sign: over 16 bytes, no expansion.
    let src = r#"
data @s1 local rodata align 1 = "abcdefghijklmnopqrstuvwxabc"
data @s2 local rodata align 1 = "abcdefghijklmnopqrstuvwxabd"
decl @memcmp(i64, i64, i64) -> i32 import
func @lt() -> i8 export {
block0:
  v0 = symbol_addr @s1
  v1 = symbol_addr @s2
  v2 = iconst.i64 27
  v3 = call @memcmp(v0, v1, v2)
  v4 = iconst.i32 0
  v5 = icmp slt v3, v4
  return v5
}
"#;
    let m = opt(src, OptLevel::O2, &[("lt", vec![])]);
    assert_has(&text(&m, "lt"), "memcmp");
}

#[test]
fn memcmp_value_use_keeps_the_call() {
    // The three-way expansion of a memcmp computes its sign (-1, 0 or 1);
    // memcmp returns the difference of the first differing bytes. A use
    // that reads the value (an addition here) keeps the call.
    let src = r#"
decl @memcmp(i64, i64, i64) -> i32 import
func @exact(i64, i64) -> i32 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(a: i64, b: i64):
  p = stack_addr ss0
  q = stack_addr ss1
  store a, p
  store b, q
  n = iconst.i64 4
  r = call @memcmp(p, q, n)
  one = iconst.i32 1
  v = iadd r, one
  return v
}
"#;
    let runs = [
        ("exact", vec![Val::u64(2), Val::u64(0)]),
        ("exact", vec![Val::u64(0), Val::u64(2)]),
        ("exact", vec![Val::u64(7), Val::u64(7)]),
    ];
    let m = opt(src, OptLevel::O2, &runs);
    assert_has(&text(&m, "exact"), "call @memcmp");
}

#[test]
fn niche_discriminant_test_folds() {
    // Option-like niche decoding: d = if tag - 2 <= 3 { tag - 1 } else { 0 };
    // `d != 0` is just the range check.
    let src = r#"
func @f(i32) -> i8 export {
block0(v0: i32):
  v1 = iconst.i32 4294967294
  v2 = iadd v0, v1
  v3 = uext.i64 v2
  v4 = iconst.i32 3
  v5 = icmp ule v2, v4
  v6 = iconst.i64 1
  v7 = iadd v3, v6
  v8 = iconst.i64 0
  v9 = select v5, v7, v8
  brif v9, block1, block2
block1:
  v10 = iconst.i8 1
  return v10
block2:
  v11 = iconst.i8 0
  return v11
}
"#;
    let runs: Vec<(&str, Vec<forge_interp::Val>)> = [0u64, 1, 2, 5, 6, 0xffff_ffff].iter().map(|&k| ("f", vec![forge_interp::Val::new(forge_ir::Type::I32, k as u128)])).collect();
    let m = opt(src, OptLevel::O2, &runs);
    let t = text(&m, "f");
    assert_not(&t, "select");
    assert_not(&t, "uext");
}

#[test]
fn niche_discriminant_compare_folds() {
    // d = if tag - 2 <= 3 { (tag - 2) + 1 } else { 0 };  d == 4  <=>  tag == 5
    let src = r#"
func @f(i32) -> i8 export {
block0(v0: i32):
  v1 = iconst.i32 4294967294
  v2 = iadd v0, v1
  v3 = uext.i64 v2
  v4 = iconst.i32 3
  v5 = icmp ule v2, v4
  v6 = iconst.i64 1
  v7 = iadd v3, v6
  v8 = iconst.i64 0
  v9 = select v5, v7, v8
  v10 = iconst.i64 4
  v11 = icmp eq v9, v10
  return v11
}
"#;
    let runs: Vec<(&str, Vec<forge_interp::Val>)> = [0u64, 1, 2, 4, 5, 6, 0xffff_ffff].iter().map(|&k| ("f", vec![forge_interp::Val::new(forge_ir::Type::I32, k as u128)])).collect();
    let m = opt(src, OptLevel::O2, &runs);
    let t = text(&m, "f");
    assert_not(&t, "select");
    assert_eq!(count(&t, "icmp"), 1, "{t}");
    assert_has(&t, "iconst.i32 5");
}

#[test]
fn scoped_readonly_loads_lose_readonly_when_inlined() {
    // `get` reads through a `&T` argument (readonly inside `get` only); the
    // caller writes the memory between two inlined calls.
    let src = r#"
func @get(i64) -> i64 local {
block0(v0: i64):
  v1 = load.i64 notrap readonly scoped v0
  return v1
}
decl @clobber(i64) import
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = call @get(v0)
  call @clobber(v0)
  v2 = call @get(v0)
  v3 = isub v2, v1
  return v3
}
"#;
    let m = opt(src, OptLevel::O3, &[]);
    let t = text(&m, "f");
    assert_eq!(count(&t, "load"), 2, "{t}");
    assert_not(&t, "readonly");
}

#[test]
fn unaligned_overlapping_fields_round_trip() {
    // A packed layout: i32 at 0, i64 at 4, i32 at 12, read back with
    // loads that straddle the stored fields, through a slot (SROA) and
    // through memory the callee writes (`p`).
    let src = r#"
func @slot(i32, i64, i32) -> i64, i64, i32, i64 export {
  ss0 = slot 16 align 8
block0(v0: i32, v1: i64, v2: i32):
  v3 = stack_addr ss0
  store v0, v3
  store v1, v3+4
  store v2, v3+12
  v4 = load.i64 v3
  v5 = load.i64 v3+8
  v6 = load.i32 v3+4
  v7 = load.i64 v3+4
  return v4, v5, v6, v7
}
func @mem(i64, i32, i64, i32) -> i64, i64, i32, i64 export {
  ss0 = slot 16 align 8
block0(v9: i64, v0: i32, v1: i64, v2: i32):
  v3 = stack_addr ss0
  store v0, v3
  store v1, v3+4
  store v2, v3+12
  v8 = iconst.i64 16
  memcpy v9, v3, v8
  v4 = load.i64 v9
  v5 = load.i64 v9+8
  v6 = load.i32 v9+4
  v7 = load.i64 v9+4
  return v4, v5, v6, v7
}
"#;
    let a = [Val::i32(0x11223344), Val::u64(0x5566778899aabbcc), Val::i32(0x5deeff01)];
    let runs = [("slot", a.to_vec())];
    let _ = opt(src, OptLevel::O3, &runs);
    let m = passes(src, &["memcpyopt", "instcombine", "cse", "dse", "sroa", "instcombine", "cse"]);
    let _ = m;
}

#[test]
fn tag_split_keeps_semantics() {
    // An inlined Option<enum>: the tag is constant on two of three edges
    // and tested twice below the merge.
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = icmp eq v0, v2
  brif v3, block1, block2
block1:
  v4 = iconst.i64 255
  jump block4(v4, v1)
block2:
  v5 = iconst.i64 1
  v6 = icmp eq v0, v5
  brif v6, block3, block5
block3:
  v7 = iconst.i64 2
  jump block4(v7, v1)
block5:
  v8 = iconst.i64 1
  v9 = band v1, v8
  jump block4(v9, v0)
block4(v10: i64, v11: i64):
  v12 = iconst.i64 255
  v13 = icmp eq v10, v12
  brif v13, block6, block7
block6:
  return v2
block7:
  v14 = iconst.i64 2
  v15 = icmp eq v10, v14
  brif v15, block8, block9
block8:
  v16 = iadd v11, v11
  return v16
block9:
  v17 = iadd v11, v10
  return v17
}
"#;
    let runs: Vec<(&str, Vec<Val>)> = [(0, 5), (1, 5), (2, 6), (3, 7), (7, 0)].iter().map(|&(a, b)| ("f", vec![Val::u64(a), Val::u64(b)])).collect();
    let m = opt(src, OptLevel::O3, &runs);
    let _ = m;
}

#[test]
fn ordering_compares_fold_to_operand_compares() {
    // (a, b) < (c, d): cmp chains merge their Orderings, then test Less.
    let src = r#"
func @f(i64, i64, i32, i32) -> i8 export {
block0(v0: i64, v1: i64, v2: i32, v3: i32):
  v4 = icmp ugt v0, v1
  v5 = icmp ult v0, v1
  v6 = isub v4, v5
  brif v6, block2(v6), block1
block1:
  v9 = icmp sgt v2, v3
  v10 = icmp slt v2, v3
  v11 = isub v9, v10
  jump block2(v11)
block2(v12: i8):
  v13 = iconst.i8 255
  v14 = icmp eq v12, v13
  v15 = iconst.i8 254
  v16 = icmp eq v12, v15
  v17 = bor v14, v16
  return v17
}
"#;
    let mut runs = Vec::new();
    for (a, b) in [(1u64, 2u64), (2, 1), (5, 5)] {
        for (c, d) in [(-1i32, 3i32), (3, -1), (7, 7)] {
            runs.push(("f", vec![Val::u64(a), Val::u64(b), Val::new(forge_ir::Type::I32, c as u32 as u128), Val::new(forge_ir::Type::I32, d as u32 as u128)]));
        }
    }
    let m = opt(src, OptLevel::O2, &runs);
    let t = text(&m, "f");
    assert_not(&t, "isub");
}

#[test]
fn i128_bitmap_tests_use_one_64_bit_half() {
    // (C & (1 << x)) != 0 on a 128-bit ASCII class bitmap (C = hi << 64 | lo).
    let src = r#"
func @f(i32) -> i8 export {
block0(v0: i32):
  v3 = uext.i128 v0
  v4 = iconst.i128 1
  v5 = ishl v4, v3
  v6 = iconst.i128 287948901175001088
  v7 = iconst.i128 576460745995190270
  v8 = iconst.i128 64
  v9 = ishl v7, v8
  v10 = bor v6, v9
  v11 = band v5, v10
  v12 = iconst.i128 0
  v13 = icmp ne v11, v12
  return v13
}
"#;
    let runs: Vec<(&str, Vec<Val>)> = [0u32, 1, 47, 48, 57, 58, 63, 64, 65, 95, 97, 122, 123, 127, 128, 175, 200, 255]
        .iter()
        .map(|&x| ("f", vec![Val::new(forge_ir::Type::I32, x as u128)]))
        .collect();
    let m = opt(src, OptLevel::O2, &runs);
    assert_not(&text(&m, "f"), "i128");
}

#[test]
fn partial_inlining_keeps_the_slow_side_out_of_line() {
    // g's fast side (x < 128) is inlined; the big side stays a call of g.
    use std::fmt::Write as _;
    let mut body = String::from("  v100 = iconst.i64 3\n  v200 = iconst.i64 5\n");
    for k in 1..=79 {
        writeln!(body, "  v{} = imul v{}, v0\n  v{} = iadd v{}, v{}", 100 + k, 99 + k, 200 + k, 100 + k, 199 + k).unwrap();
    }
    let src = format!(
        "func @g(i64) -> i64 local {{\n\
         block0(v0: i64):\n  v1 = iconst.i64 128\n  v2 = icmp ult v0, v1\n  brif v2, block1, block2\n\
         block1:\n  v3 = iconst.i64 7\n  v4 = iadd v0, v3\n  return v4\n\
         block2:\n{body}  return v279\n}}\n\
         func @f(i64, i64) -> i64 export {{\n\
         block0(v0: i64, v1: i64):\n  v2 = call @g(v0)\n  v3 = call @g(v1)\n  v4 = iadd v2, v3\n  return v4\n}}\n"
    );
    let runs: Vec<(&str, Vec<Val>)> = [(1u64, 2u64), (127, 128), (300, 5), (1000, 2000)]
        .iter()
        .map(|&(a, b)| ("f", vec![Val::u64(a), Val::u64(b)]))
        .collect();
    let m = opt(&src, OptLevel::O2, &runs);
    let t = text(&m, "f");
    assert_has(&t, "call @g");
    assert_has(&t, "icmp ult");
}

#[test]
fn bitfield_words_are_rebuilt_with_one_mask() {
    // Transition::set_state_id: new(self.match_wins(), sid, self.epsilons())
    // keeps bit 42 (through a bool) and the low 42 bits, and replaces the
    // 21 bits above: x & (2^43 - 1) | sid << 43.
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 42
  v3 = ushr v0, v2
  v4 = iconst.i64 1
  v5 = band v3, v4
  v6 = icmp eq v5, v4
  v7 = iconst.i64 4398046511104
  v8 = iconst.i64 0
  v9 = select v6, v7, v8
  v10 = iconst.i64 4398046511103
  v11 = band v0, v10
  v12 = iconst.i64 43
  v13 = ishl v1, v12
  v14 = bor v13, v9
  v15 = bor v11, v14
  return v15
}
"#;
    let mut runs = Vec::new();
    for x in [0i64, -1, 1 << 42, (1 << 42) - 1, 0x1234_5678_9abc_def0, !(1 << 42), 1 << 43] {
        for y in [0i64, 5, 0x1f_ffff] {
            runs.push(("f", vec![Val::i64(x), Val::i64(y)]));
        }
    }
    let m = opt(src, OptLevel::O2, &runs);
    let t = text(&m, "f");
    assert_not(&t, "select");
    assert_not(&t, "ushr");
    assert_eq!(count(&t, "band"), 1, "{t}");
    assert_has(&t, "iconst.i64 8796093022207");
    // Another bit than the one tested, or another word: not a mask.
    for (from, to) in [("v2 = iconst.i64 42", "v2 = iconst.i64 41"), ("v3 = ushr v0, v2", "v3 = ushr v1, v2")] {
        let other = src.replace(from, to);
        assert_ne!(other, src);
        let m = opt(&other, OptLevel::O2, &runs);
        assert_not(&text(&m, "f"), "iconst.i64 8796093022207");
    }
}

/// hashbrown's `find_inner(.., eq: &mut dyn FnMut(usize) -> bool)`: `@inner`
/// calls through a vtable. Inlined into `@find`, the early pipeline reads
/// the function out of the constant vtable; that direct call is inlined
/// after the first round, in `@find` and in `@outer`, which took `@find`'s
/// body, call included (or would have, had `@find` been larger).
const LATE_CALL: &str = r#"
data @vtable local rodata align 8 = "\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00" reloc 8 @eq
data @key local rodata align 8 = "\08\00\00\00\00\00\00\00\18\00\00\00\00\00\00\00"
func @eq(i64, i64) -> i8 local {
block0(v0: i64, v1: i64):
  v2 = load.i64 v0
  v3 = load.i64 v2
  v4 = load.i64 v2+8
  v5 = iconst.i64 3
  v6 = ishl v1, v5
  v7 = iadd v6, v3
  v8 = bxor v7, v4
  v9 = iconst.i64 255
  v10 = band v8, v9
  v11 = iconst.i64 0
  v12 = icmp eq v10, v11
  return v12
}
func @inner(i64, i64, i64) -> i64 local {
  sig0 = (i64, i64) -> i8
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  jump block1(v3, v3)
block1(v4: i64, v5: i64):
  v6 = icmp ult v4, v2
  brif v6, block2, block3
block2:
  v7 = load.i64 v1+8
  v8 = call_indirect sig0, v7(v0, v4)
  v9 = uext.i64 v8
  v10 = iadd v5, v9
  v11 = iconst.i64 1
  v12 = iadd v4, v11
  jump block1(v12, v10)
block3:
  return v5
}
func @find(i64, i64) -> i64 local {
  ss0 = slot 8 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  store v0, v2
  v3 = symbol_addr @vtable
  v4 = call @inner(v2, v3, v1)
  return v4
}
func @outer(i64) -> i64 export {
block0(v1: i64):
  v0 = symbol_addr @key
  v2 = call @find(v0, v1)
  v3 = call @find(v0, v2)
  v4 = iadd v2, v3
  return v4
}
"#;

#[test]
fn call_resolved_by_the_early_pipeline_is_inlined() {
    let runs = [("outer", vec![Val::u64(0)]), ("outer", vec![Val::u64(7)]), ("outer", vec![Val::u64(200)])];
    for level in [OptLevel::O2, OptLevel::O3] {
        let m = opt(LATE_CALL, level, &runs);
        let t = text(&m, "outer");
        assert_not(&t, "call");
    }
}

/// [`LATE_CALL`] with a key comparison of `2 * n` more instructions, and
/// the same lookup without a loop (`@once`: one candidate).
fn late_call_with_eq_of(n: usize) -> String {
    let mut body = String::new();
    for k in 0..n {
        body += &format!("  v{} = iadd v{}, v1\n  v{} = bxor v{}, v3\n", 20 + 2 * k, if k == 0 { 10 } else { 19 + 2 * k }, 21 + 2 * k, 20 + 2 * k);
    }
    let last = 19 + 2 * n;
    let eq = format!("{body}  v11 = iconst.i64 0\n  v12 = icmp eq v{last}, v11\n  return v12\n");
    let src = LATE_CALL.replace("  v11 = iconst.i64 0\n  v12 = icmp eq v10, v11\n  return v12\n", &eq);
    assert_ne!(src, LATE_CALL);
    src + r#"
func @first(i64, i64, i64) -> i64 local {
  sig0 = (i64, i64) -> i8
block0(v0: i64, v1: i64, v2: i64):
  v7 = load.i64 v1+8
  v8 = call_indirect sig0, v7(v0, v2)
  v9 = uext.i64 v8
  return v9
}
func @once(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v1: i64):
  v0 = symbol_addr @key
  v2 = stack_addr ss0
  store v0, v2
  v3 = symbol_addr @vtable
  v4 = call @first(v2, v3, v1)
  v5 = call @first(v2, v3, v4)
  v6 = iadd v4, v5
  return v6
}
"#
}

/// The comparison of a hash table's keys is often larger than what a call
/// resolved late may take (an enum of two indices, a `ContainerID`): it
/// is still inlined where it runs once per candidate bucket, in the probe
/// loop, and stays a call elsewhere.
#[test]
fn call_resolved_late_takes_a_larger_callee_in_a_loop() {
    let runs = [("outer", vec![Val::u64(0)]), ("outer", vec![Val::u64(7)]), ("once", vec![Val::u64(5)]), ("once", vec![Val::u64(200)])];
    // 9 + 2 * 16 instructions: over the limit outside loops, under the one in them.
    let src = late_call_with_eq_of(16);
    for level in [OptLevel::O2, OptLevel::O3] {
        let m = opt(&src, level, &runs);
        assert_not(&text(&m, "outer"), "call");
        let t = text(&m, "once");
        assert_eq!(count(&t, "call @eq"), 2, "{t}");
    }
    // Too large for a loop as well.
    let src = late_call_with_eq_of(30);
    let m = opt(&src, OptLevel::O3, &runs);
    assert_has(&text(&m, "outer"), "call @eq");
}

#[test]
fn devirtualized_call_is_a_call_graph_edge() {
    // The caller comes first in the module. The indirect call becomes a
    // direct one before the call graph is built, so the callee is finished
    // (and inlined) first whatever the order or the thread timing.
    let src = r#"
func @main(i64) -> i64 export {
  sig0 = (i64) -> i64
block0(v0: i64):
  v1 = symbol_addr @callee
  v2 = call_indirect sig0, v1(v0)
  return v2
}
func @callee(i64) -> i64 local {
block0(v0: i64):
  v1 = iconst.i64 2
  v2 = imul v0, v1
  return v2
}
"#;
    let m = opt(src, OptLevel::O2, &[("main", vec![Val::i64(21)])]);
    let t = text(&m, "main");
    assert_not(&t, "call");
    assert_has(&t, "ishl");
}

/// `peek` drops what `make` hands back at once. `make` is far above the
/// inlining threshold and has `callers` other callers; it allocates what
/// `peek` frees itself, or (`own` false) gets it from `fresh`.
fn dropped_result_src(own: bool, callers: usize) -> String {
    let mut chain = String::new();
    for k in 0..500 {
        chain.push_str(&format!("  v{} = imul v{}, v9\n  v{} = iadd v{}, v1\n", 20 + 2 * k, 18 + 2 * k + 1, 21 + 2 * k, 20 + 2 * k));
    }
    let last = 21 + 2 * 499;
    let alloc = if own { "v5 = call @__rust_alloc(v3, v4)" } else { "v5 = call @fresh(v3, v4)" };
    let mut src = format!(
        r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
func @fresh(i64, i64) -> i64 local noinline {{
block0(v0: i64, v1: i64):
  v2 = call @__rust_alloc(v0, v1)
  return v2
}}
func @make(i64, i64) local {{
block0(v0: i64, v1: i64):
  v9 = iconst.i64 31
  v19 = iadd v1, v9
  brif v1, block1, block2
block1:
{chain}  v2 = iconst.i64 0
  store v2, v0
  store v{last}, v0+8
  return
block2:
  v3 = iconst.i64 24
  v4 = iconst.i64 8
  {alloc}
  store v9, v5
  v6 = iconst.i64 1
  store v6, v0
  store v5, v0+8
  return
}}
func @peek(i64) -> i64 export {{
  ss0 = slot 16 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  call @make(v1, v0)
  v2 = load.i64 v1
  brif v2, block1, block2
block1:
  v3 = load.i64 v1+8
  v4 = iconst.i64 24
  v5 = iconst.i64 8
  call @__rust_dealloc(v3, v4, v5)
  v6 = iconst.i64 0
  return v6
block2:
  v7 = load.i64 v1+8
  return v7
}}
"#
    );
    for k in 0..callers {
        src.push_str(&format!("func @keep{k}(i64, i64) export {{\nblock0(v0: i64, v1: i64):\n  call @make(v0, v1)\n  return\n}}\n"));
    }
    src
}

#[test]
fn dropped_result_callee_that_does_not_allocate_stays_a_call() {
    // What `peek` frees was not built by `make` (`map.insert` handing back
    // the old value): no allocation meets its release with `make` inlined.
    let runs = [("peek", vec![Val::u64(0)]), ("peek", vec![Val::u64(5)])];
    let m = opt(&dropped_result_src(false, 1), OptLevel::O3, &runs);
    assert_has(&text(&m, "peek"), "call @make");
    // The same with the allocation in `make`: inlined, and removed.
    let m = opt(&dropped_result_src(true, 1), OptLevel::O3, &runs);
    let t = text(&m, "peek");
    assert_not(&t, "call @make");
    assert_not(&t, "__rust_alloc");
    assert_has(&text(&m, "keep0"), "call @make");
}

#[test]
fn inlining_cost_uses_cleanup_after_equality_propagation() {
    use std::fmt::Write;
    let mut src = String::from("func @helper(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  same = icmp eq a, b\n  brif same, block1, block2\nblock1:\n  x0 = bxor a, b\n");
    for i in 1..100 { writeln!(src, "  x{i} = imul x{}, a", i - 1).unwrap(); }
    src.push_str("  return x99\nblock2:\n  return a\n}\nfunc @caller(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  r = call @helper(a, b)\n  return r\n}\n");
    let runs: Vec<_> = [(0, 0), (1, 1), (255, 255), (3, 7), (u64::MAX, 1)].into_iter()
        .map(|(a,b)| ("caller", vec![Val::u64(a), Val::u64(b)])).collect();
    let m = opt(&src, OptLevel::O2, &runs);
    assert_not(&whole(&m, "caller"), "call @helper");
}

/// `x.overflowing_add(1)` on both sides of `if x < 100` in a loop: on the
/// side that knows the bound, cse makes the flag 0. licm then moves both
/// additions out of the loop, where a second cse finds them equal: the
/// addition of the other side does not take the 0 of the first with it
/// (255 + 1 overflows there).
#[test]
fn flag_folded_under_a_bound_is_not_the_flag_of_the_same_addition_elsewhere() {
    let src = r#"
func @f(i8, i64) -> i64 export {
block0(v0: i8, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v2)
block1(v3: i64, v4: i64):
  v5 = icmp eq v3, v1
  brif v5, block6, block2
block2:
  v6 = iconst.i8 100
  v7 = icmp uge v0, v6
  brif v7, block4, block3
block3:
  v8 = iconst.i8 1
  v9, v10 = uadd_overflow v0, v8
  v11 = select v10, v3, v4
  v12 = uext.i64 v9
  v13 = iadd v11, v12
  jump block5(v13)
block4:
  v14 = iconst.i8 1
  v15, v16 = uadd_overflow v0, v14
  v17 = uext.i64 v16
  v18 = uext.i64 v15
  v19 = iadd v17, v18
  v20 = iconst.i64 1000
  v21 = imul v19, v20
  v22 = iadd v21, v4
  jump block5(v22)
block5(v23: i64):
  v24 = iconst.i64 1
  v25 = iadd v3, v24
  jump block1(v25, v23)
block6:
  return v4
}
"#;
    let runs: Vec<(&str, Vec<Val>)> =
        [(5, 0), (5, 3), (99, 2), (100, 4), (254, 2), (255, 1), (255, 3)].iter().map(|&(x, n)| ("f", vec![Val::i8(x as u8 as i8), Val::i64(n)])).collect();
    for list in [&["cse", "licm", "cse"][..], &["cse", "licm", "cse", "dce", "cse"], &["cse", "hoist", "licm", "cse", "sink", "cse"]] {
        let m = passes(src, list);
        verify_module(&m).unwrap_or_else(|e| panic!("{list:?}: {e}\n{m}"));
        check_runs(src, &m, &runs);
    }
    for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        opt(src, level, &runs);
    }
}

/// `callback` hands `each` the address of its closure's environment, a
/// slot holding `&mut acc`. The environment is the caller's own: `each`'s
/// param becomes `noalias` and dereferenceable (`argfacts`), so the store
/// to `acc` cannot change it; its load leaves the loop, the loop is
/// rotated, and `acc` lives in a register until the loop leaves. O1 too:
/// its late pipeline has the `licm` and `promote` the facts are for.
#[test]
fn a_closure_accumulator_behind_its_private_environment_leaves_the_loop() {
    let src = r#"
func @each(i64, i64) local noinline {
block0(v0: i64, v1: i64):
  v3 = iconst.i64 0
  jump block1(v3)
block1(v4: i64):
  v5 = icmp ugt v0, v4
  brif v5, block2, block3
block2:
  v6 = iconst.i64 1
  v7 = iadd v4, v6
  v8 = load.i64 notrap v1
  v9 = load.i64 notrap v8
  v10 = iconst.i64 3
  v11 = rotl v9, v10
  v12 = iconst.i64 -7046029254386353131
  v13 = imul v4, v12
  v14 = bxor v11, v13
  store notrap v14, v8
  jump block1(v7)
block3:
  return
}
func @callback(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = stack_addr ss0
  store notrap stack v1, v2
  v3 = stack_addr ss1
  store notrap stack v2, v3
  call @each(v0, v3)
  v5 = load.i64 notrap stack v2
  return v5
}
"#;
    for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        let m = opt(src, level, &[("callback", vec![Val::i64(5)]), ("callback", vec![Val::i64(0)]), ("callback", vec![Val::i64(1)])]);
        let t = text(&m, "each");
        assert_has(&t, "noalias_args 1");
        let body = &t[t.find("rotl").unwrap()..];
        let body = &body[..body.find("\nblock").unwrap()];
        assert_not(body, "load");
        assert_not(body, "store");
        assert_eq!(count(&t, "store"), 1, "{t}");
    }
}

/// The same `each` at O1, but another caller hands it a pointer the module
/// does not own: no fact, so the store to `acc` may change the
/// environment, which is loaded again on every turn.
#[test]
fn a_closure_environment_from_an_unknown_caller_stays_in_the_loop_at_o1() {
    let src = r#"
func @each(i64, i64) local noinline {
block0(v0: i64, v1: i64):
  v3 = iconst.i64 0
  jump block1(v3)
block1(v4: i64):
  v5 = icmp ugt v0, v4
  brif v5, block2, block3
block2:
  v6 = iconst.i64 1
  v7 = iadd v4, v6
  v8 = load.i64 notrap v1
  v9 = load.i64 notrap v8
  v10 = iconst.i64 3
  v11 = rotl v9, v10
  store notrap v11, v8
  jump block1(v7)
block3:
  return
}
func @callback(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64):
  v1 = iconst.i64 5
  v2 = stack_addr ss0
  store notrap stack v1, v2
  v3 = stack_addr ss1
  store notrap stack v2, v3
  call @each(v0, v3)
  v5 = load.i64 notrap stack v2
  return v5
}
func @other(i64, i64) export {
block0(v0: i64, v1: i64):
  call @each(v0, v1)
  return
}
"#;
    let m = opt(src, OptLevel::O1, &[("callback", vec![Val::i64(5)]), ("callback", vec![Val::i64(0)]), ("callback", vec![Val::i64(1)])]);
    let t = text(&m, "each");
    assert_not(&t, "noalias_args");
    let body = &t[t.find("rotl").map(|r| t[..r].rfind("\nblock").unwrap()).unwrap()..];
    let body = &body[..body[1..].find("\nblock").map_or(body.len(), |e| e + 1)];
    assert_eq!(count(body, "load"), 2, "{t}");
    assert_has(body, "store");
}

#[test]
fn swar_byte_tests_share_one_not() {
    // serde_json's `skip_to_escape`: `(c - 0x20..) & !c | (q - 0x01..) & !q
    // | (b - 0x01..) & !b`, masked with 0x80.., with `q = c ^ 0x22..` and
    // `b = c ^ 0x5c..`: the tested bytes have no top bit, so `!q` and `!b`
    // are `!c` under the mask, and the three masks become one.
    let src = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 -2314885530818453536
  v2 = iadd v0, v1
  v3 = bnot.i64 v0
  v4 = band v2, v3
  v5 = iconst.i64 2459565876494606882
  v6 = bxor v0, v5
  v7 = iconst.i64 -72340172838076673
  v8 = iadd v6, v7
  v9 = bnot.i64 v6
  v10 = band v8, v9
  v11 = iconst.i64 6655295901103053916
  v12 = bxor v0, v11
  v13 = iadd v12, v7
  v14 = bnot.i64 v12
  v15 = band v13, v14
  v16 = bor v4, v10
  v17 = bor v15, v16
  v18 = iconst.i64 -9187201950435737472
  v19 = band v17, v18
  return v19
}
"#;
    let inputs: Vec<i64> = vec![0, 0x4141_4141_4141_4141, 0x4122_4141_4141_4141, 0x415c_4141_4141_4141, 0x0141_4141_4141_4141, -1, 0x2223_5c5d_1f20_7f80];
    let calls: Vec<(&str, Vec<Val>)> = inputs.iter().map(|&x| ("f", vec![Val::i64(x)])).collect();
    let m = opt(src, OptLevel::O2, &calls);
    let t = text(&m, "f");
    assert_eq!(count(&t, "bnot"), 1, "{t}");
    assert_eq!(count(&t, "band"), 2, "{t}");
}

/// An `alwaysinline` member of a recursive call cycle is not cut as a cycle
/// head; it can still be inlined into the other members while the non-always
/// member keeps the recursion.
#[test]
fn alwaysinline_member_of_cycle_still_inlines() {
    use std::fmt::Write as _;
    let mut src = String::new();
    for (name, callee, hint) in [("a", "b", " alwaysinline"), ("b", "a", "")] {
        writeln!(src, "func @{name}(i64) -> i64 local{hint} {{\nblock0(x: i64):\n  v0 = iadd x, x").unwrap();
        for k in 1..50 {
            writeln!(src, "  v{k} = imul v{}, x", k - 1).unwrap();
        }
        writeln!(src, "  r1 = call @{callee}(v49)\n  r2 = call @{callee}(v49)\n  r = iadd r1, r2\n  return r\n}}").unwrap();
    }
    src += "func @main(i64) -> i64 export {\nblock0(x: i64):\n  r = call @b(x)\n  return r\n}\n";
    let mut m = parse(&src);
    optimize_module_early(&mut m, OptLevel::O3, &mut |_| {});
    verify_module(&m).unwrap();
    let b = text(&m, "b");
    assert_not(&b, "call @a");
    assert_has(&b, "imul");
}

// ------------------------------------------ multi-phase, cross-crate & whole-program

/// A function of `2 * n` instructions that nothing folds.
fn chain(name: &str, n: usize) -> String {
    let mut s = format!("func @{name}(i64) -> i64 hidden {{\nblock0(v0: i64):\n  v1 = iadd v0, v0\n");
    for k in 1..=n {
        s += &format!("  v{} = imul v{}, v{}\n  v{} = iadd v{}, v0\n", 2 * k, 2 * k - 1, 2 * k - 1, 2 * k + 1, 2 * k);
    }
    s + &format!("  return v{}\n}}\n", 2 * n + 1)
}

/// A library without native code stops between the two phases: the module
/// it wrote, read back and optimized, is the module the library would have
/// compiled itself.
#[test]
fn a_module_stopped_between_the_phases_goes_on_to_the_same_code() {
    let src = format!(
        "decl @ext(i64) -> i64 import\n{}{}func @api(i64) -> i64 export {{\nblock0(v0: i64):\n  v1 = call @single(v0)\n  v2 = call @twice(v1)\n  v3 = call @twice(v2)\n  v4 = call @ext(v3)\n  return v4\n}}\n",
        chain("single", 30),
        chain("twice", 16)
    );
    for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        let mut whole = parse(&src);
        crate::optimize_module(&mut whole, level);
        let mut early = parse(&src);
        let mut text = String::new();
        crate::optimize_module_early(&mut early, level, &mut |m: &Module| text = forge_ir::print::module_to_string(m));
        assert!(!text.is_empty(), "the hook saw the module");
        let mut back = parse(&text);
        assert!(back.bodies.iter().flatten().all(|b| b.pre_opt), "{text}");
        crate::optimize_module(&mut back, level);
        // (The mark stays on a body that was read with it.)
        for b in back.bodies.iter_mut().flatten() {
            b.pre_opt = false;
        }
        assert_eq!(forge_ir::print::module_to_string(&back), forge_ir::print::module_to_string(&whole), "{level:?}");
    }
}

/// The whole-program mode: a library writes its module between the two
/// phases; in the executable, such a body takes the callee that became
/// local with one call site, and no other (each crate judged its calls).
#[test]
fn a_pre_optimized_body_only_takes_its_new_single_callee() {
    let between = |src: &str| {
        let mut m = parse(src);
        let mut text = String::new();
        crate::optimize_module_hooked(&mut m, OptLevel::O2, Some(&mut |m: &Module| text = forge_ir::print::module_to_string(m)));
        assert!(m.bodies.iter().flatten().all(|b| !b.pre_opt));
        let back = parse(&text);
        assert!(back.bodies.iter().flatten().all(|b| b.pre_opt), "{text}");
        assert_eq!(forge_ir::print::module_to_string(&back), text);
        back
    };
    let lib1 = format!(
        "decl @shared(i64) -> i64 import\n{}func @api(i64) -> i64 hidden {{\nblock0(v0: i64):\n  v1 = call @single(v0)\n  v2 = call @shared(v1)\n  v3 = call @shared(v2)\n  return v3\n}}\n",
        chain("single", 30)
    );
    let lib2 = chain("shared", 16);
    let exe = "decl @api(i64) -> i64 import\nfunc @main(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = call @api(v0)\n  return v1\n}\n";
    let link = |parts: Vec<Module>| {
        let mut m = forge_ir::merge_modules(parts);
        for d in m.decls.funcs.iter_mut().filter(|d| d.name != "main") {
            d.linkage = forge_ir::Linkage::Local;
        }
        m.decls.whole_program = true;
        m
    };
    let orig = link(vec![parse(exe), parse(&lib1), parse(&lib2)]);
    let run = |m: &Module| run_outcome(m, m.decls.func_by_name("main").unwrap(), &[Val::i64(3)], 1_000_000);
    // Every body from scratch: `shared` is small enough for both calls.
    let mut raw = orig.clone();
    optimize_module(&mut raw, OptLevel::O2);
    check_refines(&run(&orig), &run(&raw)).unwrap();
    assert_not(&text(&raw, "main"), "call");
    // The libraries' own work is kept.
    let mut m = link(vec![parse(exe), between(&lib1), between(&lib2)]);
    optimize_module(&mut m, OptLevel::O2);
    verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
    check_refines(&run(&orig), &run(&m)).unwrap();
    let t = text(&m, "main");
    assert_eq!(count(&t, "call @shared"), 2, "{t}");
    assert_not(&t, "call @single");
    assert_eq!(text(&m, "api"), "<removed>");
    assert_eq!(text(&m, "single"), "<removed>");
}

/// In a whole program, a library's body calls a plain function of another
/// crate: its own crate only had the declaration. A callee no larger than
/// a few instructions moves in; of a check in front of a panic, the check
/// does, and the cold side calls the function, which does not come back.
/// A larger callee stays a call (it is one in every copy of the caller).
#[test]
fn a_pre_optimized_body_takes_what_its_crate_could_not_see() {
    let between = |src: &str| {
        let mut m = parse(src);
        let mut text = String::new();
        crate::optimize_module_hooked(&mut m, OptLevel::O2, Some(&mut |m: &Module| text = forge_ir::print::module_to_string(m)));
        parse(&text)
    };
    let lib1 = "decl @tiny(i64) -> i64 import\ndecl @check(i64) -> i64 import\ndecl @large(i64) -> i64 import\n\
        func @api(i64) -> i64 hidden {\nblock0(v0: i64):\n  v1 = call @tiny(v0)\n  v2 = call @check(v1)\n  v3 = call @large(v2)\n  v4 = call @tiny(v3)\n  v5 = call @check(v4)\n  v6 = call @large(v5)\n  return v6\n}\n\
        func @api2(i64) -> i64 hidden {\nblock0(v0: i64):\n  v1 = call @tiny(v0)\n  v2 = call @check(v1)\n  v3 = call @large(v2)\n  return v3\n}\n";
    let lib2 = format!(
        "decl @boom(i64, i64, i64) import\n{}{}\
         func @check(i64) -> i64 hidden {{\nblock0(v0: i64):\n  v1 = iconst.i64 1000000\n  v2 = icmp ugt v0, v1\n  brif v2, block1, block2\nblock1: cold\n  \
         call @boom(v0, v0, v0)\n  call @boom(v0, v1, v0)\n  call @boom(v1, v0, v0)\n  call @boom(v0, v0, v1)\n  trap 1\nblock2:\n  v3 = iconst.i64 3\n  v4 = bxor v0, v3\n  return v4\n}}\n",
        chain("tiny", 3),
        chain("large", 16)
    );
    // (Two callers each, so that nothing is a single call site.)
    let exe = "decl @api(i64) -> i64 import\ndecl @api2(i64) -> i64 import\nfunc @main(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = call @api(v0)\n  v2 = call @api2(v1)\n  v3 = call @api2(v2)\n  v4 = call @api(v3)\n  return v4\n}\n";
    let link = |parts: Vec<Module>| {
        let mut m = forge_ir::merge_modules(parts);
        for d in m.decls.funcs.iter_mut().filter(|d| d.name != "main" && d.name != "boom") {
            d.linkage = forge_ir::Linkage::Local;
        }
        m.decls.whole_program = true;
        m
    };
    let orig = link(vec![parse(exe), parse(lib1), parse(&lib2)]);
    let run = |m: &Module| run_outcome(m, m.decls.func_by_name("main").unwrap(), &[Val::i64(0)], 1_000_000);
    let mut m = link(vec![parse(exe), between(lib1), between(&lib2)]);
    assert!(m.decls.from_another_module(m.decls.func_by_name("api").unwrap(), m.decls.func_by_name("check").unwrap()));
    assert!(!m.decls.from_another_module(m.decls.func_by_name("check").unwrap(), m.decls.func_by_name("tiny").unwrap()));
    optimize_module(&mut m, OptLevel::O2);
    verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
    check_refines(&run(&orig), &run(&m)).unwrap();
    for name in ["api", "api2"] {
        let t = whole(&m, name);
        if t == "<removed>" {
            continue;
        }
        assert_not(&t, "call @tiny");
        let n = if name == "api" { 2 } else { 1 };
        assert_eq!(count(&t, "call @large"), n, "{t}");
        // The test is in the caller; the call left is followed by a trap.
        assert_eq!(count(&t, "icmp ugt"), n, "{t}");
        assert_eq!(count(&t, "call @check"), count(&t, "trap 1"), "{t}");
        assert_not(&t, "call @boom");
    }
    assert_eq!(text(&m, "tiny"), "<removed>");
    assert_has(&whole(&m, "check"), "call @boom");
}

/// A cycle head is deliberately processed after its caller. Cross-module
/// cost limits must only inspect bodies already accepted for inlining.
#[test]
fn cross_crate_inline_keeps_an_unprocessed_cycle_head() {
    let caller = parse(r#"
decl @recur(i64) -> i64 import
decl @leaf(i64) -> i64 import
func @entry(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  positive = icmp sgt n, z
  brif positive, block1, block2
block1:
  r = call @recur(n)
  return r
block2:
  v = call @leaf(n)
  return v
}
"#);
    // Make recur larger than entry so cycle breaking selects it as the
    // head. The leaf dependency makes entry enter the inlining walk.
    let callees = parse(r#"
decl @entry(i64) -> i64 import
func @recur(i64) -> i64 hidden {
block0(n: i64):
  one = iconst.i64 1
  a = isub n, one
  b = iadd a, one
  c = isub b, one
  d = iadd c, one
  e = isub d, one
  f = iadd e, one
  g = isub f, one
  r = call @entry(g)
  return r
}
func @leaf(i64) -> i64 hidden {
block0(n: i64):
  return n
}
"#);
    let orig = forge_ir::merge_modules(vec![caller, callees]);
    for level in [OptLevel::O2, OptLevel::O3] {
        let mut m = orig.clone();
        for body in m.bodies.iter_mut().flatten() {
            body.pre_opt = true;
        }
        crate::optimize_module_hooked(&mut m, level, Some(&mut |m: &Module| {
            assert_has(&text(m, "entry"), "call @recur");
            assert_not(&text(m, "entry"), "call @leaf");
        }));
        verify_module(&m).unwrap();
        let entry = m.decls.func_by_name("entry").unwrap();
        for n in [0, 1, 3] {
            let args = [Val::i64(n)];
            check_refines(&run_outcome(&orig, entry, &args, 10000), &run_outcome(&m, entry, &args, 10000)).unwrap();
        }
    }
}

/// In a whole program, the calls of functions nothing reaches do not count:
/// the callee has one call site, moves into its caller and disappears.
#[test]
fn a_whole_program_ignores_the_calls_of_unreachable_functions() {
    let src = format!(
        "{}func @dead(i64) -> i64 hidden {{\nblock0(v0: i64):\n  v1 = call @big(v0)\n  return v1\n}}\n\
         func @main(i64) -> i64 export {{\nblock0(v0: i64):\n  v1 = call @big(v0)\n  return v1\n}}\n",
        chain("big", 30)
    );
    let orig = parse(&src);
    let run = |m: &Module| run_outcome(m, m.decls.func_by_name("main").unwrap(), &[Val::i64(3)], 1_000_000);
    // A library: `dead` and `big` may be called from elsewhere.
    let mut lib = orig.clone();
    optimize_module(&mut lib, OptLevel::O2);
    assert_has(&text(&lib, "main"), "call @big");
    // The program: only `main` is.
    let mut m = orig.clone();
    for d in m.decls.funcs.iter_mut().filter(|d| d.name != "main") {
        d.linkage = forge_ir::Linkage::Local;
    }
    m.decls.whole_program = true;
    optimize_module(&mut m, OptLevel::O2);
    verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
    check_refines(&run(&orig), &run(&m)).unwrap();
    assert_not(&text(&m, "main"), "call");
    assert_eq!(text(&m, "big"), "<removed>");
    assert_eq!(text(&m, "dead"), "<removed>");
}

/// One function's text read back against the module's declarations
/// (`FORGE_IR_ROUNDTRIP_MID=1` does that to every body between the phases).
#[test]
fn a_function_reads_back_from_its_text() {
    let src = format!(
        "decl @ext(i64) -> i64 import\n{}func @api(i64) -> i64 hidden inlinehint {{\n  ro_args 0 8\nblock0(v0: i64):\n  v1 = call @single(v0)\n  v2 = call @ext(v1)\n  return v2\n}}\n",
        chain("single", 3)
    );
    let mut m = parse(&src);
    optimize_module(&mut m, OptLevel::O2);
    for (i, f) in m.bodies.iter().enumerate() {
        let Some(f) = f else { continue };
        let mut text = String::new();
        forge_ir::print::write_function(&mut text, f, Some(&m.decls), Some(forge_ir::FuncId::new(i))).unwrap();
        let back = forge_ir::parse::parse_function(&text, &m.decls).unwrap_or_else(|e| panic!("{e}\n{text}"));
        let mut again = String::new();
        forge_ir::print::write_function(&mut again, &back, Some(&m.decls), Some(forge_ir::FuncId::new(i))).unwrap();
        assert_eq!(text, again);
    }
    assert!(forge_ir::parse::parse_function("func @nope() local {\nblock0:\n  return\n}\n", &m.decls).is_err());
}

#[test]
fn merge_funcs_keeps_distinct_function_alignment() {
    let src = r#"
func @a(i64) -> i64 export align 4096 {
block0(v0: i64):
  v1 = iconst.i64 11
  v2 = iadd v0, v1
  v3 = iconst.i64 3
  v4 = imul v2, v3
  v5 = iconst.i64 7
  v6 = bxor v4, v5
  return v6
}
func @b(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 11
  v2 = iadd v0, v1
  v3 = iconst.i64 3
  v4 = imul v2, v3
  v5 = iconst.i64 7
  v6 = bxor v4, v5
  return v6
}
"#;
    let mut m = parse(src);
    crate::optimize_module(&mut m, OptLevel::O2);
    forge_ir::verify::verify_module(&m).unwrap();
    let a = m.decls.func_by_name("a").unwrap();
    let b = m.decls.func_by_name("b").unwrap();
    assert_eq!(m.decls.func(a).align, 4096);
    assert_eq!(m.decls.func(b).align, 0);
}

/// A body shared by an `#[inline(always)]` and an `#[inline(never)]`
/// declaration must not be merged into one function: the call sites of the
/// `never` one would be retargeted to the `always` one and inlined by the
/// late/tiny pass, defeating the hint (and the other way around, an
/// `always` call site could lose its guarantee).
#[test]
fn whole_program_merge_keeps_inline_hints_apart() {
    let mut m = parse(r#"
func @always_callee(i64) -> i64 local alwaysinline {
block0(x: i64):
  y = iadd x, x
  return y
}
func @never_callee(i64) -> i64 local noinline {
block0(x: i64):
  y = iadd x, x
  return y
}
func @hold() -> ptr export {
block0:
  a = symbol_addr @always_callee
  return a
}
func @caller(i64) -> i64 export {
block0(x: i64):
  r = call @never_callee(x)
  return r
}
"#);
    m.decls.whole_program = true;
    let orig = m.clone();
    crate::inline::optimize_module_staged(&mut m, OptLevel::O3, None, false, InlinePolicy::Default);
    verify_module(&m).unwrap();
    let caller = m.body(m.decls.func_by_name("caller").unwrap()).unwrap();
    assert!(
        !caller.insts.iter().any(|i| matches!(i, InstData::Binary { .. })),
        "the #[inline(never)] body was copied into its caller:\n{}",
        function_to_string(caller, Some(&m.decls))
    );
    let id = orig.decls.func_by_name("caller").unwrap();
    let args = [Val::u64(7)];
    let before = run_outcome(&orig, id, &args, 10_000);
    assert!(before.result.is_ok(), "{before:?}");
    check_refines(&before, &run_outcome(&m, id, &args, 10_000)).unwrap();
}

// ------------------------ ABI, alias, lifetime, atomics, unwind & target invariants

#[test]
fn inline_byval_callee_modifies_only_its_copy() {
    let src = "
func @change(i64 byval 24 8, i64) -> i64 local {
block0(copy: i64, original: i64):
  ten = iconst.i64 10
  store ten, copy+16
  observed = load.i64 original+16
  return observed
}
func @test(i64) -> i64 export {
  ss0 = slot 24 align 8
block0(x: i64):
  object = stack_addr ss0
  store x, object+16
  result = call @change(object, object)
  return result
}";
    let m = opt(src, OptLevel::O2, &[("test", vec![Val::i64(37)])]);
    assert_not(&text(&m, "test"), "call @change");
}

fn attr_passes(src: &str, list: &[&str]) -> Module {
    attr_passes_at(src, list, OptLevel::O2)
}

fn attr_passes_at(src: &str, list: &[&str], level: OptLevel) -> Module {
    let mut m = parse(src);
    let decls = m.decls.clone();
    let table = crate::fnattr::solve_module(&m.bodies, &decls).unwrap();
    let cx = PassCtx { decls: &decls, level, attrs: Some(crate::fnattr::AttrView { table: &table, hidden: None }) };
    for b in m.bodies.iter_mut().flatten() {
        for p in list {
            run_pass(p, b, &cx);
            forge_ir::verify::verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("{p}: {e}\n{b}"));
            if let Some((blk, i, v)) = crate::util::find_aliased_operand(b) {
                panic!("{p}: aliased operand {v} in {i} ({blk})\n{b}");
            }
        }
    }
    m
}

#[test]
fn memory_facts_survive_calls_that_do_not_write() {
    let src = r#"
func @peek(i64) -> i64 local noinline {
block0(v0: i64):
  v1 = load.i64 v0+8
  return v1
}
func @poke(i64) -> i64 local noinline {
block0(v0: i64):
  v1 = load.i64 v0+8
  store v1, v0+16
  return v1
}
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = load.i64 v0
  v2 = call @peek(v0)
  v3 = load.i64 v0
  v4 = iadd v1, v3
  v5 = iadd v4, v2
  return v5
}
func @g(i64) -> i64 export {
block0(v0: i64):
  v1 = load.i64 v0
  v2 = call @poke(v0)
  v3 = load.i64 v0
  v4 = iadd v1, v3
  v5 = iadd v4, v2
  return v5
}
"#;
    let m = attr_passes(src, &["cse", "dce"]);
    // `peek` only reads: the second load of `f` is the first one.
    assert_eq!(count(&text(&m, "f"), "load"), 1, "{}", text(&m, "f"));
    assert_has(&text(&m, "f"), "call @peek");
    // `poke` writes: `g` reads again.
    assert_eq!(count(&text(&m, "g"), "load"), 2, "{}", text(&m, "g"));
    // Without module context every call writes.
    let m0 = passes(src, &["cse", "dce"]);
    assert_eq!(count(&text(&m0, "f"), "load"), 2);
    let runs = [("f", vec![Val::i64(0x3_0000_0100)]), ("g", vec![Val::i64(0x3_0000_0100)])];
    check_runs(src, &m, &runs);
    let _ = opt(src, OptLevel::O2, &runs);
    let _ = opt(src, OptLevel::O3, &runs);
}

#[test]
fn abi_return_slot_and_byref_arguments_are_not_captured() {
    let src = r#"
decl @make(i64 sret, i64) import
decl @take(i64 byref) import
decl @ext(i64) import
func @f(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = stack_addr ss1
  call @make(v2, v1)
  store v1, v3
  call @take(v3)
  v4 = load.i64 v2
  v5 = load.i64 v3
  call @ext(v0)
  v6 = load.i64 v2
  v7 = load.i64 v3
  v8 = iadd v4, v5
  v9 = iadd v6, v7
  v10 = iadd v8, v9
  return v10
}
func @g(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  call @ext(v2)
  v3 = load.i64 v2
  call @ext(v0)
  v4 = load.i64 v2
  v5 = iadd v3, v4
  return v5
}
"#;
    let m = attr_passes(src, &["cse", "dce"]);
    // The callees may write the slots they are given, and `take` may have
    // written ss1 (v5 is not the stored v1); `ext` cannot reach either.
    let t = text(&m, "f");
    assert_eq!(count(&t, "load"), 2, "{t}");
    assert_has(&t, "v5 = load");
    // An ordinary pointer argument of an unknown function is kept.
    assert_eq!(count(&text(&m, "g"), "load"), 2, "{}", text(&m, "g"));
}

/// `fn run(w: &mut &mut W, n)` calling `w.touch()` in a loop: the callee is
/// handed `*w`, not `w`, so by `noalias` it cannot write the pointer `w`
/// points to, and the load of `*w` leaves the loop. Not when `w` itself
/// goes to the callee, and not without `noalias`.
#[test]
fn licm_hoists_a_load_through_a_noalias_arg_past_calls_not_given_it() {
    let src = |attrs: &str, arg: &str| {
        format!(
            r#"
func @touch(i64) local noinline {{
block0(v0: i64):
  v1 = load.i64 notrap v0
  v2 = iconst.i64 1
  v3 = iadd v1, v2
  store notrap v3, v0
  return
}}

func @run(i64, i64) -> i64 local noinline {{
{attrs}block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2)
block1(v3: i64):
  v4 = icmp eq v3, v1
  brif v4, block2, block3
block2:
  return v3
block3:
  v5 = load.i64 notrap v0
  call @touch({arg})
  v6 = iconst.i64 1
  v7 = iadd v3, v6
  jump block1(v7)
}}

func @main(i64) -> i64, i64 export {{
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = stack_addr ss1
  v3 = iconst.i64 40
  store v3, v1
  store v1, v2
  v4 = call @run(v2, v0)
  v5 = load.i64 v1
  return v4, v5
}}
"#
        )
    };
    let runs: Vec<(&str, Vec<Val>)> = [0, 1, 5].iter().map(|&n| ("main", vec![Val::i64(n)])).collect();
    let in_loop = |t: &str| t.find("load.i64").unwrap() > t.find("brif").unwrap();
    let hoisted = src("  deref_args 0 8\n  noalias_args 0\n", "v5");
    let m = passes(&hoisted, &["licm"]);
    check_runs(&hoisted, &m, &runs);
    let t = text(&m, "run");
    assert!(!in_loop(&t), "{t}");
    for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        opt(&hoisted, level, &runs);
    }
    // The callee is given the argument itself (and here bumps the pointer).
    let given = src("  deref_args 0 8\n  noalias_args 0\n", "v0");
    let t = text(&passes(&given, &["licm"]), "run");
    assert!(in_loop(&t), "{t}");
    // Without `noalias`, the callee may hold another pointer to it.
    let plain = src("  deref_args 0 8\n", "v5");
    let t = text(&passes(&plain, &["licm"]), "run");
    assert!(in_loop(&t), "{t}");
}

#[test]
fn dse_keeps_local_stores_observed_by_atomic_loads() {
    let src = r#"
func @f(i64, i64) -> i64, i64 export {
  ss0 = slot 16 align 8
block0(x: i64, y: i64):
  p = stack_addr ss0+8
  store x, p
  a = atomic_load.i64 acquire p
  store y, p
  b = atomic_load.i64 relaxed p
  return a, b
}
"#;
    let runs = [("f", vec![Val::i64(17), Val::i64(42)])];
    let m = passes(src, &["dse"]);
    check_runs(src, &m, &runs);
    for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        opt(src, level, &runs);
    }
}

#[test]
fn dse_keeps_store_read_by_overlapping_memmove() {
    // Regression (fuzz seed 609042): the memmove reads the stored bytes
    // before overwriting part of them.
    let src = r#"
decl @sink_mem(i64, i64) import
func @f(i64) -> i64 export {
  ss0 = slot 24 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = iconst.i8 204
  v3 = iconst.i64 24
  memset v1, v2, v3
  store v0, v1+8
  v4 = stack_addr ss0+5
  v5 = stack_addr ss0+10
  v6 = iconst.i64 14
  memmove v4, v5, v6
  call @sink_mem(v1, v3)
  return v0
}
"#;
    let m = passes(src, &["dse"]);
    assert_has(&text(&m, "f"), "store v0");
    let _ = opt(src, OptLevel::O2, &[("f", vec![Val::i64(0x1122334455667788)])]);
}

#[test]
fn large_memmove_becomes_a_copy_only_between_distinct_slots() {
    let src = r#"
func @shift(i8) -> i8 export {
  ss0 = slot 128 align 1
  ss1 = slot 129 align 1
block0(x: i8):
  a = stack_addr ss0
  b = stack_addr ss1
  c = stack_addr ss1+1
  n = iconst.i64 128
  memset a, x, n
  memmove b, a, n
  memmove c, b, n
  v = load.i8 b+128
  return v
}
"#;
    let m = passes(src, &["instcombine"]);
    let t = text(&m, "shift");
    assert_has(&t, "memcpy v2, v1, v4");
    assert_has(&t, "memmove v3, v2, v4");
    let runs = [("shift", vec![Val::i8(42)])];
    check_runs(src, &m, &runs);
    let _ = opt(src, OptLevel::O2, &runs);
}

#[test]
fn build_in_place_reads_a_temporary_past_its_end_and_unscopes_it() {
    // `Some(t)` with `StorageDead(t)` before the wrapper is moved out: the
    // copy of `t` goes straight into the destination, past `t`'s end, and
    // `t` loses its markers.
    let src = r#"
decl @clobber(i64, i64) import
func @wrap(i64, i64) local {
  noalias_args 0
  ss0 = slot 64 align 8
  ss1 = slot 72 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = iconst.i64 64
  lifetime_start ss0
  call @clobber(v2, v3)
  v4 = stack_addr ss1
  store v1, v4
  v5 = iconst.i64 8
  v6 = iadd v4, v5
  memcpy v6, v2, v3
  lifetime_end ss0
  v7 = iconst.i64 72
  memcpy v0, v4, v7
  return
}
func @run(i64) -> i64 export {
  ss0 = slot 72 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  call @wrap(v1, v0)
  v2 = load.i64 v1
  v3 = load.i64 v1+16
  v4 = load.i64 v1+64
  v5 = iadd v2, v3
  v6 = iadd v5, v4
  return v6
}
"#;
    let m = passes(src, &["memcpyopt"]);
    let t = text(&m, "wrap");
    assert_eq!(count(&t, "memcpy"), 1, "{t}");
    assert_not(&t, "lifetime_start ss0");
    assert_not(&t, "lifetime_end ss0");
    check_runs(src, &m, &[("run", vec![Val::i64(5)])]);
}

#[test]
fn inlined_frames_get_scopes_and_merged_slots_lose_theirs() {
    // Each inlined activation's slot lives from the call to its return.
    let src = r#"
decl @sink_mem(i64, i64) import
decl @clobber(i64, i64) import
func @stage(i64) -> i64 local {
  ss0 = slot 64 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  store v0, v1
  v2 = iconst.i64 64
  call @clobber(v1, v2)
  call @sink_mem(v1, v2)
  v3 = load.i64 v1+8
  return v3
}
func @hot(i64) -> i64 export {
block0(v0: i64):
  v1 = call @stage(v0)
  v2 = call @stage(v1)
  v3 = iadd v1, v2
  return v3
}
"#;
    let m = opt(src, OptLevel::O2, &[("hot", vec![Val::i64(3)])]);
    let t = text(&m, "hot");
    assert_not(&t, "call @stage");
    assert_eq!(count(&t, "lifetime_start"), 2, "{t}");
    assert_eq!(count(&t, "lifetime_end"), 2, "{t}");
    // Two arms' slots that `tailmerge` makes one: neither keeps a scope.
    let src = r#"
decl @sink_mem(i64, i64) import
func @f(i64) -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(v0: i64):
  v1 = iconst.i64 16
  brif v0, block1, block2
block1:
  v2 = stack_addr ss0
  lifetime_start ss0
  store v0, v2
  store v0, v2+8
  call @sink_mem(v2, v1)
  lifetime_end ss0
  jump block3
block2:
  v3 = stack_addr ss1
  lifetime_start ss1
  store v0, v3
  store v1, v3+8
  call @sink_mem(v3, v1)
  lifetime_end ss1
  jump block3
block3:
  return v0
}
"#;
    let m = passes(src, &["merge_tails"]);
    let t = text(&m, "f");
    assert_not(&t, "stack_addr ss1");
    assert_not(&t, "lifetime_");
    check_runs(src, &m, &[("f", vec![Val::i64(0)]), ("f", vec![Val::i64(3)])]);
}

/// With unwinding, a `noreturn` callee (a panic) can still hand control
/// back to this function's cleanup code: what it may write or keep counts.
#[test]
fn fnattr_noreturn_calls_count_when_they_may_unwind() {
    let body = r#"
decl @panic(i64) import cold noreturn
func @p(i64, i64) -> i64 local noinline {
block0(v0: i64, v1: i64):
  v3 = load.i64 v0
  brif v3, block1, block2
block1:
  call @panic(v0)
  trap 0
block2:
  return v3
}
"#;
    for unwind in [false, true] {
        let src = if unwind { format!("unwind\n{body}") } else { body.to_string() };
        let m = parse(&src);
        assert_eq!(m.decls.unwind, unwind);
        let t = crate::fnattr::solve_module(&m.bodies, &m.decls).unwrap();
        let s = t.get(m.decls.func_by_name("p").unwrap()).unwrap();
        if unwind {
            assert!(!s.no_write && !s.arg_nocapture(0), "{s:?}");
        } else {
            assert!(s.no_write && s.arg_readonly(0), "{s:?}");
        }
    }
}

#[test]
fn unwinding_panic_names_do_not_imply_readonly_or_nocapture() {
    for name in ["_ZN4demo9panicking4save17h1234567890abcdefE",
        "_ZN4core9panicking9panic_fmt17h1234567890abcdefE"] {
        let m = parse(&format!("unwind\ndecl @{name}(i64) import noreturn\n\
            func @wrapper(i64) export {{\nblock0(v0: i64):\n  call @{name}(v0)\n  trap 0\n}}\n"));
        let table = crate::fnattr::solve_module(&m.bodies, &m.decls).unwrap();
        let summary = table.get(m.decls.func_by_name("wrapper").unwrap()).unwrap();
        assert!(!summary.no_write && !summary.arg_readonly(0) && !summary.arg_nocapture(0), "{name}: {summary:?}");
    }
}

#[test]
fn inlined_resumes_forward_to_handlers_with_prefixes_and_parameters() {
    for catch in [false, true] {
        let edge = if catch { "catch" } else { "unwind" };
        let finish = if catch { "return v3" } else { "call @_Unwind_Resume(v4)\n  trap 1" };
        let src = format!(r#"
unwind
decl @__forge_test_throw(i64) import cold
decl @_Unwind_Resume(ptr) import cold
decl @sink(i64) import nounwind
func @f(i64) -> i64 export {{
block0(v0: i64):
  v10 = iconst.i64 1
  v11 = band v0, v10
  call @__forge_test_throw(v11)
  invoke block1, {edge} block2
block1:
  v12 = iconst.i64 2
  v13 = band v0, v12
  v14 = ushr v13, v10
  call @__forge_test_throw(v14)
  invoke block7, {edge} block6
block6: cold
  v5 = landingpad
  call @_Unwind_Resume(v5)
  invoke block3, {edge} block4(v0)
block7:
  v15 = iconst.i64 4
  v16 = band v0, v15
  v17 = ushr v16, v12
  call @__forge_test_throw(v17)
  invoke block5, {edge} block4(v0)
block5:
  return v0
block2: cold
  v1 = landingpad
  call @_Unwind_Resume(v1)
  invoke block3, {edge} block4(v0)
block3: cold
  trap 1
block4(v2: i64): cold
  v3 = iadd v2, v2
  v4 = landingpad
  call @sink(v3)
  {finish}
}}
"#);
        let m = passes(&src, &["chain_resumes"]);
        let runs: Vec<_> = (0..9).map(|x| ("f", vec![Val::i64(x)])).collect();
        check_runs(&src, &m, &runs);
        assert_eq!(text(&m, "f").matches("call @_Unwind_Resume").count(), usize::from(!catch));
        // Repeating the pass must neither split again nor lose parameters.
        let mut again = m.clone();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
        assert!(!crate::cfg_simplify::chain_resumes(again.bodies.iter_mut().flatten().next().unwrap(), &cx));
    }
}

#[test]
fn bumped_counter_cleanup_argument_precedes_invoking_call() {
    let src = r#"
unwind
decl @__forge_test_throw(i64) import
func @f(i64, i8) -> i64 export {
block0(v0: i64, v1: i8):
  v2 = iconst.i64 0
  v3 = iconst.i64 1
  jump block1(v2)
block1(v4: i64):
  v6 = icmp eq v4, v0
  v5 = iadd v4, v3
  brif v6, block2, block3
block2:
  call @__forge_test_throw(v0)
  invoke block5, unwind block6(v4)
block3:
  brif v1, block4, block1(v5)
block4:
  return v4
block5:
  return v0
block6(v7: i64): cold
  v8 = landingpad
  return v7
}
"#;
    let m = passes(src, &["bump"]);
    assert_has(&text(&m, "f"), "iconst.i64 -1");
    let runs: Vec<_> = (0..8).flat_map(|n| [0, 1].map(move |early| ("f", vec![Val::u64(n), Val::i8(early)]))).collect();
    check_runs(src, &m, &runs);
    for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        opt(src, level, &runs);
    }
}

#[test]
fn msvc_cleanups_resume_into_catch_pads_and_handlers_still_jump() {
    // block2 is a cleanup that resumes into the catch pad block4; block5
    // is a handler (an inlined cleanup under a catching call) resuming
    // into the same pad. With MSVC funclets the cleanup keeps its resume.
    let src = r#"
unwind
decl @__forge_test_throw(i64) import cold
decl @_Unwind_Resume(ptr) import cold
decl @sink(i64) import nounwind
func @f(i64) -> i64 export {
block0(v0: i64):
  v10 = iconst.i64 1
  v11 = band v0, v10
  call @__forge_test_throw(v11)
  invoke block1, unwind block2
block1:
  v12 = iconst.i64 2
  v13 = band v0, v12
  call @__forge_test_throw(v13)
  invoke block6, catch block5
block6:
  return v0
block2: cold
  v1 = landingpad
  call @sink(v0)
  call @_Unwind_Resume(v1)
  invoke block3, catch block4
block5: cold
  v5 = landingpad
  call @sink(v13)
  call @_Unwind_Resume(v5)
  invoke block3, catch block4
block3: cold
  trap 1
block4: cold
  v2 = landingpad
  v3 = iconst.i64 -1
  return v3
}
"#;
    let runs: Vec<_> = (0..4).map(|x| ("f", vec![Val::i64(x)])).collect();
    for msvc in [false, true] {
        let mut m = parse(src);
        m.decls.msvc_eh = msvc;
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        assert!(crate::cfg_simplify::chain_resumes(f, &cx));
        forge_ir::verify::verify_function(f, Some(&decls)).unwrap();
        check_runs(src, &m, &runs);
        let t = text(&m, "f");
        assert_eq!(t.matches("call @_Unwind_Resume").count(), usize::from(msvc), "msvc: {msvc}\n{t}");
    }
}

#[test]
fn wasm_cleanups_resume_into_catch_pads_and_still_jump_into_cleanups() {
    // block2 is a cleanup that resumes into the catch pad block4, and so
    // does block5, the cleanup of a body inlined under the catching call.
    // block7 resumes into the cleanup block9 under a call that does not
    // catch. With WebAssembly exception handling only block7 jumps: a
    // cleanup that continued in the handler would be entered as the
    // handler is, by Rust's exceptions only, and those of the embedder
    // would skip it.
    let src = r#"
unwind
decl @__forge_test_throw(i64) import cold
decl @_Unwind_Resume(ptr) import cold
decl @sink(i64) import nounwind
func @f(i64) -> i64 export {
block0(v0: i64):
  v10 = iconst.i64 1
  v11 = band v0, v10
  call @__forge_test_throw(v11)
  invoke block1, unwind block2
block1:
  v12 = iconst.i64 2
  v13 = band v0, v12
  call @__forge_test_throw(v13)
  invoke block6, catch block5
block6:
  v14 = iconst.i64 4
  v15 = band v0, v14
  call @__forge_test_throw(v15)
  invoke block8, unwind block7
block8:
  return v0
block2: cold
  v1 = landingpad
  call @sink(v0)
  call @_Unwind_Resume(v1)
  invoke block3, catch block4
block5: cold
  v5 = landingpad
  call @sink(v13)
  call @_Unwind_Resume(v5)
  invoke block3, catch block4
block7: cold
  v7 = landingpad
  call @sink(v15)
  call @_Unwind_Resume(v7)
  invoke block3, unwind block9
block3: cold
  trap 1
block4: cold
  v2 = landingpad
  v3 = iconst.i64 -1
  return v3
block9: cold
  v9 = landingpad
  call @sink(v10)
  call @_Unwind_Resume(v9)
  trap 1
}
"#;
    let runs: Vec<_> = (0..8).map(|x| ("f", vec![Val::i64(x)])).collect();
    for wasm_eh in [false, true] {
        let mut m = parse(src);
        m.decls.wasm_features.set(forge_ir::WasmFeatures::EXCEPTION_HANDLING, wasm_eh);
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        assert!(crate::cfg_simplify::chain_resumes(f, &cx));
        forge_ir::verify::verify_function(f, Some(&decls)).unwrap();
        // Repeating the pass leaves the resumes it kept.
        assert!(!crate::cfg_simplify::chain_resumes(f, &cx));
        check_runs(src, &m, &runs);
        let t = text(&m, "f");
        // The resume that ends block9 stays; those into block4 stay with
        // the feature, each still under its catching call, next to the
        // one of block1. The unwind edge of block7 is gone either way.
        let kept = if wasm_eh { 2 } else { 0 };
        assert_eq!(t.matches("call @_Unwind_Resume").count(), 1 + kept, "wasm_eh: {wasm_eh}\n{t}");
        assert_eq!(t.matches(", catch block").count(), 1 + kept, "wasm_eh: {wasm_eh}\n{t}");
        assert_eq!(t.matches(", unwind block").count(), 2, "wasm_eh: {wasm_eh}\n{t}");
    }
}

#[test]
fn msvc_catching_bodies_stay_out_of_cleanup_code() {
    let src = r#"
unwind
decl @__forge_test_throw(i64) import cold
decl @_Unwind_Resume(ptr) import cold
decl @sink(i64) import nounwind
func @guard(i64) -> i64 local alwaysinline {
block0(v0: i64):
  call @__forge_test_throw(v0)
  invoke block1, catch block2
block1:
  return v0
block2: cold
  v1 = landingpad
  v2 = iconst.i64 -1
  return v2
}
func @f(i64) -> i64 export {
block0(v0: i64):
  v10 = iconst.i64 1
  v11 = band v0, v10
  call @__forge_test_throw(v11)
  invoke block1, unwind block2
block1:
  v4 = call @guard(v0)
  return v4
block2: cold
  v1 = landingpad
  v12 = iconst.i64 2
  v13 = band v0, v12
  v3 = call @guard(v13)
  call @sink(v3)
  call @_Unwind_Resume(v1)
  trap 1
}
"#;
    let runs: Vec<_> = (0..4).map(|x| ("f", vec![Val::i64(x)])).collect();
    for (triple, msvc) in [("x86_64-pc-windows-gnu", false), ("x86_64-pc-windows-msvc", true)] {
        let m = opt_target(src, OptLevel::O2, triple);
        assert_eq!(m.decls.msvc_eh, msvc);
        check_runs(src, &m, &runs);
        let t = text(&m, "f");
        // The call in normal code is inlined either way.
        assert_eq!(t.matches("call @guard").count(), usize::from(msvc), "msvc: {msvc}\n{t}");
    }
}

#[test]
fn msvc_cleanup_inside_catch_handler_resumes_into_nested_catch() {
    // block2 is a catch handler whose invoke unwinds to cleanup block4, which
    // resumes into a nested catch pad block6. With MSVC funclets the cleanup
    // keeps its resume through full optimization rather than jumping directly
    // into block6.
    let src = r#"
unwind
decl @__forge_test_throw(i64) import cold
decl @_Unwind_Resume(ptr) import cold
decl @sink(i64) import nounwind
func @f(i64) -> i64 export {
block0(v0: i64):
  v10 = iconst.i64 1
  v11 = band v0, v10
  call @__forge_test_throw(v11)
  invoke block1, catch block2
block1:
  return v0
block2: cold
  v1 = landingpad
  v12 = iconst.i64 2
  v13 = band v0, v12
  call @__forge_test_throw(v13)
  invoke block3, unwind block4
block3: cold
  v2 = iconst.i64 -1
  return v2
block4: cold
  v3 = landingpad
  call @sink(v0)
  call @_Unwind_Resume(v3)
  invoke block5, catch block6
block5: cold
  trap 1
block6: cold
  v4 = landingpad
  v5 = iconst.i64 -2
  return v5
}
"#;
    let runs: Vec<_> = (0..4).map(|x| ("f", vec![Val::i64(x)])).collect();
    for (triple, msvc) in [("x86_64-pc-windows-gnu", false), ("x86_64-pc-windows-msvc", true)] {
        let m = opt_target(src, OptLevel::O2, triple);
        assert_eq!(m.decls.msvc_eh, msvc);
        check_runs(src, &m, &runs);
        let t = text(&m, "f");
        assert_eq!(t.matches("call @_Unwind_Resume").count(), usize::from(msvc), "msvc: {msvc}\n{t}");
    }
}

#[test]
fn msvc_catching_bodies_stay_out_of_transitive_cleanup_code() {
    // @outer's cleanup calls @mid, which calls catching @guard. After @guard
    // inlines into @mid (or if @mid were inlined first), MSVC keeps the
    // catching call out of @outer's cleanup code.
    let src = r#"
unwind
decl @__forge_test_throw(i64) import cold
decl @_Unwind_Resume(ptr) import cold
decl @sink(i64) import nounwind
func @guard(i64) -> i64 local alwaysinline {
block0(v0: i64):
  call @__forge_test_throw(v0)
  invoke block1, catch block2
block1:
  return v0
block2: cold
  v1 = landingpad
  v2 = iconst.i64 -1
  return v2
}
func @mid(i64) -> i64 local alwaysinline {
block0(v0: i64):
  v1 = call @guard(v0)
  v2 = iconst.i64 1
  v3 = iadd v1, v2
  return v3
}
func @outer(i64) -> i64 export {
block0(v0: i64):
  v10 = iconst.i64 1
  v11 = band v0, v10
  call @__forge_test_throw(v11)
  invoke block1, unwind block2
block1:
  v4 = call @mid(v0)
  return v4
block2: cold
  v1 = landingpad
  v12 = iconst.i64 2
  v13 = band v0, v12
  v3 = call @mid(v13)
  call @sink(v3)
  call @_Unwind_Resume(v1)
  trap 1
}
"#;
    let runs: Vec<_> = (0..4).map(|x| ("outer", vec![Val::i64(x)])).collect();
    for (triple, msvc) in [("x86_64-pc-windows-gnu", false), ("x86_64-pc-windows-msvc", true)] {
        let m = opt_target(src, OptLevel::O2, triple);
        assert_eq!(m.decls.msvc_eh, msvc);
        check_runs(src, &m, &runs);
        let f = m.body(m.decls.func_by_name("outer").unwrap()).unwrap();
        let pad = forge_ir::unwind::cleanup_blocks(f);
        let catch_in_cleanup = f.layout.iter().any(|&b| {
            pad.get(b.index()).copied().unwrap_or(false)
                && f.terminator(b).is_some_and(|t| matches!(f.inst(t), InstData::Invoke { catch: true, .. }))
        });
        let t = text(&m, "outer");
        assert_eq!(catch_in_cleanup, !msvc, "msvc: {msvc}\n{t}");
        let kept_calls = t.matches("call @mid").count() + t.matches("call @guard").count();
        assert_eq!(kept_calls, usize::from(msvc), "msvc: {msvc}\n{t}");
    }
}

#[test]
fn fastpath_respects_explicit_win64_off_windows() {
    let src = r#"
decl @work(i64, i64, i64, i64, i64) -> i64 import
func @five_args(i64, i64, i64, i64, i64) -> i64 win64cc export {
block0(v0: i64, v1: i64, v2: i64, v3: i64, v4: i64):
  z = iconst.i64 0
  c = icmp eq v0, z
  brif c, block1, block2
block1:
  return v1
block2:
  r = call @work(v0, v1, v2, v3, v4)
  return r
}
"#;
    // On Linux (`win64 = false`, `shrink_wrap = true`), a 5-arg `win64cc` function
    // cannot tail-call a 5-arg `win64cc` `.slow` helper (Win64 only has 4 arg regs),
    // so fastpath must not split it.
    let mut m = forge_ir::parse::parse_module(src).unwrap();
    assert!(!crate::fastpath::run_with(&mut m, OptLevel::O3, crate::fastpath::Budget { cost: 8, shared: 8 }, false, true));
}

/// Targets and functions where machine-level shrink-wrapping is off (Windows
/// x64/ARM64, stack-protector functions, and `FORGE_NO_SHRINK_WRAP=1`) must
/// retain `.slow` outlining for trivial early-exit guards, while Unix
/// AArch64/x86-64 keep gating them.
#[test]
fn fastpath_trivial_guard_gate_respects_target_and_stack_protector() {
    let void_guard = "\
decl @work(i64) -> i64 import
func @void_guard(i64, i64) export {
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  v2 = call @work(v1)
  v3 = call @work(v2)
  return
block2:
  return
}
";
    for unix_triple in [
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "x86_64-unknown-linux-gnu",
        "x86_64-apple-darwin",
    ] {
        let m = opt_target(void_guard, OptLevel::O2, unix_triple);
        assert!(m.decls.func_by_name("void_guard.slow").is_none(), "{unix_triple}: void_guard must be gated when shrink-wrap is active");
    }
    for win_triple in [
        "x86_64-pc-windows-msvc",
        "x86_64-pc-windows-gnu",
        "aarch64-pc-windows-msvc",
    ] {
        let m = opt_target(void_guard, OptLevel::O2, win_triple);
        assert!(m.decls.func_by_name("void_guard.slow").is_some(), "{win_triple}: void_guard must still split when shrink-wrap is off");
    }

    // Stack-protector functions disable shrink-wrapping, so trivial early-exit
    // guards still split even on Unix targets.
    let protected_all = "\
decl @work(i64) -> i64 import
func @void_guard_ssp_all(i64, i64) export {
  stack_protector all
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  v2 = call @work(v1)
  v3 = call @work(v2)
  return
block2:
  return
}
";
    let m = opt_target(protected_all, OptLevel::O2, "aarch64-apple-darwin");
    assert!(m.decls.func_by_name("void_guard_ssp_all.slow").is_some(), "stack_protector all must still split");

    let protected_strong = "\
decl @work(i64) -> i64 import
func @void_guard_ssp_strong(i64, i64) export {
  stack_protector strong
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  p = stack_addr ss0
  v2 = call @work(p)
  v3 = call @work(v2)
  return
block2:
  return
}
";
    let m = opt_target(protected_strong, OptLevel::O2, "x86_64-unknown-linux-gnu");
    assert!(m.decls.func_by_name("void_guard_ssp_strong.slow").is_some(), "stack_protector strong with slot must still split");
}

#[test]
fn reflected_crc_byte_uses_the_target_crc_or_one_nibble_table() {
    use std::fmt::Write;

    for poly in [0xedb8_8320u32, 0x82f6_3b78] {
        for wrong_bit in [false, true] {
            let mut src = format!("func @update(i32, i8) -> i32 export {{\nblock0(v0: i32, v1: i8):\n  v2 = uext.i32 v1\n  v3 = bxor v0, v2\n  v4 = iconst.i32 1\n  v5 = iconst.i32 {poly}\n");
            let mut state = 3;
            for i in 0..8 {
                let shift = 6 + i * 5;
                let tested = if wrong_bit && i == 3 { 0 } else { state };
                writeln!(src, "  v{shift} = ushr v{state}, v4").unwrap();
                writeln!(src, "  v{} = band v{tested}, v4", shift + 1).unwrap();
                writeln!(src, "  v{} = ineg.i32 v{}", shift + 2, shift + 1).unwrap();
                writeln!(src, "  v{} = band v5, v{}", shift + 3, shift + 2).unwrap();
                state = shift + 4;
                writeln!(src, "  v{state} = bxor v{shift}, v{}", shift + 3).unwrap();
            }
            writeln!(src, "  return v{state}\n}}").unwrap();
            let runs: Vec<_> = (0..=u8::MAX)
                .flat_map(|b| [0, -1, 0x1234_5678, (b as i32).wrapping_mul(0x1020_4081)].map(|state|
                    ("update", vec![Val::i32(state), Val::i8(b as i8)])))
                .collect();
            for target in ["x86_64-pc-windows-gnu", "aarch64-apple-darwin"] {
                let m = opt_target(&src, OptLevel::O3, target);
                assert_eq!(m.decls.datas.len(), usize::from(!wrong_bit && target.starts_with("x86_64")));
                check_runs(&src, &m, &runs);
            }
        }
    }
}

#[test]
fn bump_hoists_and_rebases_entry_tail_call_pointer() {
    let src = r#"
func @op_add(i64, i64, i64) -> i64 export {
  sig0 = (i64, i64, i64) -> i64
block0(pc: i64, acc: i64, k: i64):
  imm = load.i64 notrap pc+8
  step = iconst.i64 16
  next_pc = iadd pc, step
  target = load.i64 notrap next_pc
  nacc = iadd acc, imm
  r = call_indirect sig0, target(next_pc, nacc, k)
  return r
}
"#;
    let run_bump = |src: &str, x86_64: bool| {
        let mut m = parse(src);
        m.decls.x86_64 = x86_64;
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: OptLevel::O3, attrs: None };
        for b in m.bodies.iter_mut().flatten() {
            bump::run(b, &cx);
            forge_ir::verify::verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("{e}\n{b}"));
        }
        text(&m, "op_add")
    };
    // On x86-64, hoisting `next_pc` above `pc+8` lets `add rdi, 16` update in
    // place and rebase the load to `[rdi - 8]`.
    let t_x86 = run_bump(src, true);
    assert!(t_x86.contains("-8"), "x86-64: load at pc+8 should be rebased to next_pc-8:\n{t_x86}");
    assert!(!t_x86.contains("+8"), "x86-64: old pc+8 load must be rewritten:\n{t_x86}");

    // On AArch64 (`x86_64 == false`), keep `next_pc` after `pc+8` and do not
    // rebase `pc+16` onto `next_pc`, so the backend pairs `[x0, #8]`/`[x0, #16]`
    // into `ldp` or folds pre-indexed `ldr [x0, #16]!` without serializing the
    // loads behind `add`.
    let src_arm = r#"
func @op_add(i64, i64, i64) -> i64 export {
  sig0 = (i64, i64, i64) -> i64
block0(pc: i64, acc: i64, k: i64):
  imm = load.i64 notrap pc+8
  step = iconst.i64 16
  next_pc = iadd pc, step
  target = load.i64 notrap pc+16
  nacc = iadd acc, imm
  r = call_indirect sig0, target(next_pc, nacc, k)
  return r
}
"#;
    let t_arm = run_bump(src_arm, false);
    assert!(t_arm.contains("+8"), "aarch64: load at pc+8 should stay unrebased:\n{t_arm}");
    assert!(t_arm.contains("+16"), "aarch64: load at pc+16 should stay unrebased for ldp pairing:\n{t_arm}");
    assert!(!t_arm.contains("-8"), "aarch64: entry-block bump must not hoist above pc+8:\n{t_arm}");
}

#[test]
fn tagphi_reloads_through_a_pointer_of_the_target_width() {
    // On wasm32 a reload at the end of a predecessor takes the slot's
    // address as an `i32`; an `i64` `stack_addr` does not verify there
    // (`FORGE_VERIFY_EACH_PASS=1` on std for wasm32).
    let src = r#"ptr32
func @copied(i32, i32) -> i32 export {
  ss0 = slot 16 align 4
block0(v0: i32, v1: i32):
  v2 = stack_addr ss0
  brif v1, block1, block2
block1:
  v9 = iconst.i32 8
  memcpy v2, v0, v9
  jump block3
block2:
  v3 = iconst.i32 0
  store v3, v2
  jump block3
block3:
  v4 = load.i32 v2
  brif v4, block4, block5
block4:
  v5 = load.i32 v2+4
  return v5
block5:
  v7 = iconst.i32 77
  return v7
}
"#;
    let m = passes(src, &["tagphi"]);
    verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{}", text(&m, "copied")));
    let t = text(&m, "copied");
    // The constant on one edge, a reload after the copy on the other.
    assert_has(&t, "store v4, v2\n  jump block3(v4)");
    assert_eq!(count(&t, "stack_addr ss0"), 2, "{t}");
}

// --------------------------- heap2stack, heapfwd, slice_cmp, tre, loop_loads & co.

const HEAP_TEMPS: &str = r#"
decl @__rust_no_alloc_shim_is_unstable_v2() import
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
decl @__rust_realloc(i64, i64, i64, i64) -> i64 import
decl @handle_alloc_error(i64, i64) import cold noreturn
decl @sink(i64) import
data @msg local rodata align 1 = "expected literal"
data @cell local data align 8 = "\00\00\00\00\00\00\00\00"
func @boxed(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 40
  v2 = iconst.i64 8
  call @__rust_no_alloc_shim_is_unstable_v2()
  v3 = call @__rust_alloc(v1, v2)
  brif v3, block1, block2
block1:
  v4 = nonnull.i64 v3
  store v0, v4+8
  v5 = load.i64 v4+8
  v6 = iconst.i64 1
  v7 = iadd v5, v6
  call @__rust_dealloc(v4, v1, v2)
  return v7
block2: cold
  call @handle_alloc_error(v2, v1)
  trap 1
}
func @message(i64) -> i64 export {
block0(v0: i64):
  v2 = iconst.i64 1
  v9 = symbol_addr @msg
  brif v0, block1, block3
block1:
  call @__rust_no_alloc_shim_is_unstable_v2()
  v3 = call @__rust_alloc(v0, v2)
  brif v3, block2, block4
block2:
  memcpy v3, v9, v0
  call @__rust_dealloc(v3, v0, v2)
  jump block3
block3:
  return v0
block4: cold
  call @handle_alloc_error(v2, v0)
  trap 1
}
func @maybe_empty(i64) -> i64 export {
block0(v0: i64):
  v2 = iconst.i64 1
  v9 = symbol_addr @msg
  brif v0, block1, block2(v2)
block1:
  v3 = call @__rust_alloc(v0, v2)
  brif v3, block2(v3), block4
block2(v4: i64):
  memcpy v4, v9, v0
  brif v0, block5, block3
block5:
  call @__rust_dealloc(v4, v0, v2)
  jump block3
block3:
  return v0
block4: cold
  call @handle_alloc_error(v2, v0)
  trap 1
}
func @in_loop(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = iconst.i64 0
  jump block1(v3, v3)
block1(v4: i64, v5: i64):
  v6 = icmp eq v4, v0
  brif v6, block3, block2
block2:
  v7 = call @__rust_alloc(v1, v2)
  store v4, v7
  store v5, v7+8
  v8 = load.i64 v7
  v9 = load.i64 v7+8
  v10 = iadd v8, v9
  call @__rust_dealloc(v7, v1, v2)
  v11 = iconst.i64 1
  v12 = iadd v4, v11
  jump block1(v12, v10)
block3:
  return v5
}
func @two_paths(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 24
  v3 = iconst.i64 8
  brif v0, block1, block2
block1:
  v4 = call @__rust_alloc(v2, v3)
  store v1, v4+8
  jump block3(v4)
block2:
  v5 = call @__rust_alloc(v2, v3)
  v6 = iconst.i64 7
  store v6, v5+8
  jump block3(v5)
block3(v7: i64):
  v8 = load.i64 v7+8
  call @__rust_dealloc(v7, v2, v3)
  return v8
}
func @two_live(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 24
  v3 = iconst.i64 8
  v4 = call @__rust_alloc(v2, v3)
  store v1, v4+8
  v5 = call @__rust_alloc(v2, v3)
  v6 = iconst.i64 7
  store v6, v5+8
  brif v0, block3(v4), block3(v5)
block3(v7: i64):
  v8 = load.i64 v7+8
  v9 = load.i64 v4+8
  v10 = iadd v8, v9
  return v10
}
func @returned(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = call @__rust_alloc(v1, v2)
  store v0, v3
  return v3
}
func @stored(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = call @__rust_alloc(v1, v2)
  store v0, v3
  v4 = symbol_addr @cell
  store v3, v4
  v5 = load.i64 v3
  return v5
}
func @passed(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = call @__rust_alloc(v1, v2)
  store v0, v3
  call @sink(v3)
  v5 = load.i64 v3
  call @__rust_dealloc(v3, v1, v2)
  return v5
}
func @grown(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = call @__rust_alloc(v1, v2)
  store v0, v3
  v4 = iconst.i64 64
  v5 = call @__rust_realloc(v3, v1, v2, v4)
  v6 = load.i64 v5
  call @__rust_dealloc(v5, v4, v2)
  return v6
}
func @large(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 8192
  v2 = iconst.i64 8
  v3 = call @__rust_alloc(v1, v2)
  store v0, v3+4096
  v5 = load.i64 v3+4096
  call @__rust_dealloc(v3, v1, v2)
  return v5
}
func @merged(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 16
  v3 = iconst.i64 8
  v4 = call @__rust_alloc(v2, v3)
  store v0, v4
  brif v0, block1(v4), block1(v1)
block1(v5: i64):
  v6 = load.i64 v5
  return v6
}
"#;

#[test]
fn private_heap_allocations_leave_the_heap() {
    let m = passes(HEAP_TEMPS, &["heap2stack"]);
    // A box that is written, read and freed: a stack slot, then a scalar.
    let t = text(&m, "boxed");
    assert_not(&t, "__rust_alloc");
    assert_not(&t, "__rust_dealloc");
    assert_not(&t, "handle_alloc_error");
    assert_not(&t, "store");
    // A message copied to the heap and dropped unread, of unknown length.
    let t = text(&m, "message");
    assert_not(&t, "__rust_alloc");
    assert_not(&t, "__rust_dealloc");
    assert_not(&t, "memcpy");
    // ... also when the empty case skips the allocation.
    let t = text(&m, "maybe_empty");
    assert_not(&t, "__rust_alloc");
    assert_not(&t, "__rust_dealloc");
    // One slot serves every iteration.
    let t = text(&m, "in_loop");
    assert_not(&t, "__rust_alloc");
    assert_not(&t, "__rust_dealloc");
    // Two allocations dropped by the same code share the slot...
    let t = text(&m, "two_paths");
    assert_not(&t, "__rust_alloc");
    assert_not(&t, "__rust_dealloc");
    // ... unless both exist at once.
    assert_eq!(count(&text(&m, "two_live"), "call @__rust_alloc"), 2);
    // Returned, stored, handed to an unknown callee, reallocated, too
    // large for the stack, or merged with another pointer: unchanged.
    for name in ["returned", "stored", "passed", "grown", "large", "merged"] {
        assert_has(&text(&m, name), "call @__rust_alloc");
    }
    assert_has(&text(&m, "passed"), "call @__rust_dealloc");
    let runs = [
        ("boxed", vec![Val::u64(41)]),
        ("message", vec![Val::u64(0)]),
        ("message", vec![Val::u64(16)]),
        ("maybe_empty", vec![Val::u64(0)]),
        ("maybe_empty", vec![Val::u64(9)]),
        ("in_loop", vec![Val::u64(0)]),
        ("in_loop", vec![Val::u64(7)]),
        ("large", vec![Val::u64(3)]),
        ("two_paths", vec![Val::u64(0), Val::u64(5)]),
        ("two_paths", vec![Val::u64(1), Val::u64(5)]),
        ("two_live", vec![Val::u64(0), Val::u64(5)]),
        ("two_live", vec![Val::u64(1), Val::u64(5)]),
        ("grown", vec![Val::u64(9)]),
    ];
    check_runs(HEAP_TEMPS, &m, &runs);
    // The pipeline: also through the module driver.
    let m = opt(HEAP_TEMPS, OptLevel::O3, &runs);
    assert_not(&text(&m, "boxed"), "__rust_alloc");
    assert_not(&text(&m, "in_loop"), "__rust_alloc");
}

/// The promotion itself, before the cleanup passes `heap2stack` runs: a
/// block param that carried the allocation is the slot's address now, and
/// is neither left in the param list as an alias (invalid IR, caught by
/// `FORGE_VERIFY_EACH_PASS` in the nested `sroa`) nor passed on the edges.
#[test]
fn heap2stack_removes_the_params_it_replaces() {
    let mut m = parse(HEAP_TEMPS);
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
    for b in m.bodies.iter_mut().flatten() {
        crate::heap2stack::run_once(b, &cx);
        forge_ir::verify::verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("{e}\n{b}"));
        assert!(crate::util::find_aliased_operand(b).is_none(), "{b}");
    }
    let t = text(&m, "two_paths");
    assert_not(&t, "__rust_alloc");
    assert_has(&t, "stack_addr");
    assert_not(&t, "jump block3(");
}

/// The bounds check of a promoted allocation adds a load/store offset to the
/// offset derived for its address. A derived offset near `i64::MAX` plus one
/// must not overflow: the access is outside the allocation, so nothing is
/// promoted.
#[test]
fn heap2stack_huge_derived_offset_does_not_overflow() {
    let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 8
  v2 = iconst.i64 8
  v3 = call @__rust_alloc(v1, v2)
  v4 = iconst.i64 9223372036854775807
  v5 = iadd v3, v4
  v6 = load.i64 v5+1
  call @__rust_dealloc(v3, v1, v2)
  return v6
}
"#;
    let m = passes(src, &["heap2stack"]);
    let t = text(&m, "f");
    assert_has(&t, "__rust_alloc");
}

/// A loop parameter carries `p + 2^31`; the access at `x - (2^31 - 8)` reads
/// `p + 8`, in bounds. Rewriting the parameter as a `stack_addr` must not
/// narrow that offset to `i32` (`2^31` as `i32` is `-2^31`: the load then
/// reads 4 GiB below the slot). The store in the loop keeps `cse` from
/// forwarding the load to the store before the loop.
#[test]
fn heap2stack_keeps_a_param_offset_that_does_not_fit_i32() {
    let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
func @f(i8) -> i64 export {
block0(c: i8):
  sz = iconst.i64 24
  al = iconst.i64 8
  p = call @__rust_alloc(sz, al)
  seven = iconst.i64 7
  store seven, p+8
  big = iconst.i64 2147483648
  z = iconst.i64 0
  brif c, blockA, blockB
blockA:
  qa = iadd p, big
  jump block1(qa, z)
blockB:
  qb = iadd p, big
  jump block1(qb, z)
block1(x: i64, i: i64):
  v = load.i64 x-2147483640
  store i, p+8
  one = iconst.i64 1
  ni = iadd i, one
  cont = icmp ult ni, one
  brif cont, block1(x, ni), block2(v)
block2(r: i64):
  call @__rust_dealloc(p, sz, al)
  return r
}
"#;
    let orig = parse(src);
    let want = vec![7u128];
    assert_eq!(eval_with_alloc(&orig, "f", &[Val::i8(1)]), want);
    let m = passes(src, &["heap2stack"]);
    assert_eq!(eval_with_alloc(&m, "f", &[Val::i8(1)]), want, "heap2stack miscompiles:\n{}", text(&m, "f"));
    for level in [OptLevel::O2, OptLevel::O3] {
        let mut m = orig.clone();
        optimize_module(&mut m, level);
        verify_module(&m).unwrap();
        assert_eq!(eval_with_alloc(&m, "f", &[Val::i8(1)]), want, "{level:?} miscompiles:\n{}", text(&m, "f"));
    }
}

/// A promoted heap allocation is remembered in `heap_promoted`, which the
/// text format now writes even when the body is not `pre_opt`: a body read
/// back must not get a second budget.
#[test]
fn heap_promoted_survives_the_opt_pipeline_text() {
    let m = passes(HEAP_TEMPS, &["heap2stack"]);
    let id = m.decls.func_by_name("boxed").unwrap();
    let f = m.body(id).unwrap();
    assert!(f.heap_promoted > 0, "expected a promotion\n{f}");
    let text = function_to_string(f, Some(&m.decls));
    assert!(text.contains("heap_promoted"), "{text}");
    let back = forge_ir::parse::parse_function(&text, &m.decls).unwrap();
    assert_eq!(back.heap_promoted, f.heap_promoted);
    assert!(!back.pre_opt);
}

#[test]
fn heap2stack_keeps_volatile_accesses() {
    let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
func @volatile_store(i64) export {
block0(v0: i64):
  v1 = iconst.i64 8
  v2 = iconst.i64 8
  v3 = call @__rust_alloc(v1, v2)
  store volatile v0, v3
  call @__rust_dealloc(v3, v1, v2)
  return
}
func @volatile_load(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 8
  v2 = iconst.i64 8
  v3 = call @__rust_alloc(v1, v2)
  store v0, v3
  v4 = load.i64 volatile v3
  call @__rust_dealloc(v3, v1, v2)
  return v4
}
"#;
    let m = passes(src, &["heap2stack"]);
    let t = text(&m, "volatile_store");
    assert_has(&t, "store volatile");
    assert_has(&t, "call @__rust_alloc");
    let t = text(&m, "volatile_load");
    assert_has(&t, "load.i64 volatile");
    assert_has(&t, "call @__rust_alloc");
}

#[test]
fn fresh_allocation_meeting_unknown_pointers_gets_its_own_drop() {
    // m(p, len): frees p. One edge brings a fresh allocation with a
    // constant length, the other a pointer of unknown origin: the region is
    // split, and the fresh copy needs neither allocation nor free.
    let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 16
  v4 = iconst.i64 8
  brif v0, block1, block2
block1:
  v5 = call @__rust_alloc(v3, v4)
  store v2, v5
  v6 = iconst.i64 1
  jump block3(v5, v6)
block2:
  v7 = load.i64 v1
  v8 = load.i64 v1+8
  jump block3(v7, v8)
block3(v9: i64, v10: i64):
  v11 = load.i64 v9
  brif v10, block4, block5
block4:
  call @__rust_dealloc(v9, v3, v4)
  jump block5
block5:
  return v11
}
"#;
    let m = passes(src, &["tagsplit", "heap2stack"]);
    let t = text(&m, "f");
    assert_not(&t, "__rust_alloc");
    assert_eq!(count(&t, "call @__rust_dealloc"), 1, "{t}");
    check_runs(src, &m, &[("f", vec![Val::u64(1), Val::u64(0), Val::u64(42)])]);
}

const CLONE_CMP_DROP: &str = r#"
decl @__rust_no_alloc_shim_is_unstable_v2() import
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
decl @handle_alloc_error(i64, i64) import cold noreturn
decl @memcmp(i64, i64, i64) -> i32 import
data @kw local rodata align 1 = "abc"
data @s1 local rodata align 1 = "abc"
data @s2 local rodata align 1 = "abd"
func @f(i64, i64) -> i8 export {
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = symbol_addr @s1
  v4 = symbol_addr @s2
  v5 = iconst.i64 0
  v6 = icmp eq v0, v5
  v7 = select v6, v3, v4
  store v7, v2
  store v1, v2+8
  v31 = load.i64 notrap v2
  v32 = load.i64 notrap v2+8
  v33 = nonnull.i64 v31
  v12 = iconst.i64 1
  brif v32, block12, block13(v12)
block12:
  call @__rust_no_alloc_shim_is_unstable_v2()
  v34 = call @__rust_alloc(v32, v12)
  brif v34, block13(v34), block43
block13(v35: i64):
  memcpy v35, v33, v32
  brif v35, block14, block43
block14:
  v36 = nonnull.i64 v35
  v40 = iconst.i64 3
  v41 = icmp eq v32, v40
  brif v41, block25, block26
block25:
  v42 = symbol_addr @kw
  v58 = call @memcmp(v36, v42, v32)
  v57 = iconst.i32 0
  v59 = icmp eq v58, v57
  jump block27(v59)
block26:
  v61 = iconst.i8 0
  jump block27(v61)
block27(v62: i8):
  brif v32, block28, block29
block28:
  call @__rust_dealloc(v36, v32, v12)
  return v62
block29:
  return v62
block43: cold
  call @handle_alloc_error(v12, v32)
  trap 1
}
"#;

#[test]
fn heap_clone_compared_then_dropped_is_not_copied() {
    let runs = [
        ("f", vec![Val::u64(0), Val::u64(3)]),
        ("f", vec![Val::u64(1), Val::u64(3)]),
        ("f", vec![Val::u64(0), Val::u64(0)]),
        ("f", vec![Val::u64(0), Val::u64(2)]),
    ];
    let m = passes(CLONE_CMP_DROP, &["heapfwd"]);
    let t = text(&m, "f");
    assert_not(&t, "__rust_alloc");
    assert_not(&t, "__rust_dealloc");
    assert_not(&t, "memcpy");
    check_runs(CLONE_CMP_DROP, &m, &runs);
}

#[test]
fn heap_clone_is_kept_when_the_source_changes_or_a_call_intervenes() {
    // A store into the source between the copy and the compare: the copy
    // holds the old bytes, the source the new ones.
    let store = CLONE_CMP_DROP.replace(
        "  v36 = nonnull.i64 v35\n",
        "  v36 = nonnull.i64 v35\n  v70 = iconst.i8 120\n  store v70, v33\n",
    );
    let t = text(&passes(&store, &["heapfwd"]), "f");
    assert_has(&t, "__rust_alloc");
    // Any call on the way (it could free or change the source).
    let call = CLONE_CMP_DROP
        .replace("decl @memcmp(i64, i64, i64) -> i32 import\n", "decl @memcmp(i64, i64, i64) -> i32 import\ndecl @opaque() import\n")
        .replace("  v36 = nonnull.i64 v35\n", "  v36 = nonnull.i64 v35\n  call @opaque()\n");
    let t = text(&passes(&call, &["heapfwd"]), "f");
    assert_has(&t, "__rust_alloc");
    // A write through the copy.
    let write = CLONE_CMP_DROP.replace("  v36 = nonnull.i64 v35\n", "  v36 = nonnull.i64 v35\n  v71 = iconst.i8 0\n  store v71, v36\n");
    let t = text(&passes(&write, &["heapfwd"]), "f");
    assert_has(&t, "__rust_alloc");
}

#[test]
fn heap_clone_is_kept_across_a_sync_barrier() {
    // An acquire load (or a fence) may make the writes of another thread
    // visible: reads of the copy cannot become reads of the source after it.
    for barrier in ["atomic_load.i64 acquire", "atomic_load.i64 seqcst"] {
        let src = CLONE_CMP_DROP.replace(
            "  v36 = nonnull.i64 v35\n",
            &format!("  v36 = nonnull.i64 v35\n  v70 = {barrier} v33\n"),
        );
        let t = text(&passes(&src, &["heapfwd"]), "f");
        assert_has(&t, "__rust_alloc");
    }
}

fn heapfwd_with_attrs(src: &str) -> Module {
    attr_passes_at(src, &["heapfwd"], OptLevel::O3)
}

fn eval_with_alloc(m: &Module, name: &str, args: &[forge_interp::Val]) -> Vec<u128> {
    let mut it = forge_interp::Interpreter::new(m);
    it.step_limit = 1_000_000;
    it.register_host("__rust_alloc", |mem, a| mem.malloc(a[0].bits as u64).map(|p| vec![forge_interp::Val::u64(p)]));
    it.register_host("__rust_dealloc", |_, _| Ok(vec![]));
    let id = m.decls.func_by_name(name).unwrap();
    it.call(id, args).unwrap_or_else(|e| panic!("eval {name}({args:?}) failed: {e:?}")).iter().map(|x| x.bits).collect()
}

fn check_heapfwd_and_o3(src: &str, expect_forwarded: bool, runs: &[(&str, Vec<forge_interp::Val>)]) {
    let orig = parse(src);
    let m_hf = heapfwd_with_attrs(src);
    let t = text(&m_hf, "f");
    if expect_forwarded {
        assert_not(&t, "__rust_alloc");
        assert_not(&t, "__rust_dealloc");
        assert_not(&t, "memcpy");
    } else {
        assert_has(&t, "__rust_alloc");
    }
    let m_o3 = opt_mod(src, OptLevel::O3);
    for (name, args) in runs {
        let want = eval_with_alloc(&orig, name, args);
        let got_hf = eval_with_alloc(&m_hf, name, args);
        let got_o3 = eval_with_alloc(&m_o3, name, args);
        assert_eq!(got_hf, want, "heapfwd miscompiled {name}({args:?}):\n{t}");
        assert_eq!(got_o3, want, "O3 miscompiled {name}({args:?}):\n{}", text(&m_o3, name));
    }
}

#[test]
fn heap_clone_does_not_merge_null_constant_param() {
    // Option<Box<[u8]>> / Option<Vec<u8>> niche: the None edge passes 0 (null)
    // and the Some edge passes __rust_alloc + memcpy. A later `brif` tests the
    // niche discriminant; replacing the param with the non-null `src` would
    // make the None path branch into Some (expected 448, miscompiled as 97).
    let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
decl @memcmp(i64, i64, i64) -> i32 import
data @src_bytes local rodata align 1 = "abc"
data @kw_bytes local rodata align 1 = "abc"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = symbol_addr @src_bytes
  v3 = iconst.i64 0
  v4 = iconst.i64 1
  brif v0, block1, block2(v3)
block1:
  v5 = call @__rust_alloc(v1, v4)
  brif v5, block1b, block_oom
block1b:
  memcpy v5, v2, v1
  jump block2(v5)
block2(v6: i64):
  brif v6, block_some, block_none
block_some:
  v7 = symbol_addr @kw_bytes
  v8 = call @memcmp(v6, v7, v1)
  v9 = load.i8 notrap v6
  call @__rust_dealloc(v6, v1, v4)
  v10 = uext.i64 v9
  v11 = sext.i64 v8
  v12 = iadd v10, v11
  return v12
block_none:
  v13 = iconst.i64 448
  return v13
block_oom: cold
  trap 1
}
"#;
    check_heapfwd_and_o3(
        src,
        false,
        &[
            ("f", vec![Val::u64(0), Val::u64(3)]),
            ("f", vec![Val::u64(1), Val::u64(3)]),
            ("f", vec![Val::u64(1), Val::u64(2)]),
        ],
    );
}

#[test]
fn heap_clone_forwards_nonzero_dangling_const_param() {
    // Non-zero dangling pointer constant (e.g. align = 1 for an empty slice)
    // is still forwarded, and `brif` on the copy pointer folds to true so even
    // a nullable `src` (0 when len == 0) does not spuriously take the else edge
    // (expected 5, would return 999 without brif folding).
    let src_nullsrc = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
data @s1 local rodata align 1 = "abc"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = symbol_addr @s1
  v3 = iconst.i64 0
  v4 = select v0, v2, v3
  v5 = iconst.i64 1
  brif v1, block1, block2(v5)
block1:
  v6 = call @__rust_alloc(v1, v5)
  memcpy v6, v4, v1
  jump block2(v6)
block2(v7: i64):
  brif v7, block3, block9
block3:
  brif v1, block4, block5
block4:
  v9 = load.i8 notrap v7
  call @__rust_dealloc(v7, v1, v5)
  v10 = uext.i64 v9
  return v10
block5:
  v11 = iconst.i64 5
  return v11
block9:
  v12 = iconst.i64 999
  return v12
}
"#;
    check_heapfwd_and_o3(
        src_nullsrc,
        true,
        &[
            ("f", vec![Val::u64(0), Val::u64(0)]),
            ("f", vec![Val::u64(1), Val::u64(3)]),
            ("f", vec![Val::u64(1), Val::u64(0)]),
        ],
    );

    // `brif` passing `pv` on both edges + `memcmp(p, p, n)` + `ptr32` `brif` folding.
    let src_both = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
decl @memcmp(i64, i64, i64) -> i32 import
data @s local rodata align 1 = "abc"
func @f(i64) -> i64 export {
block0(v1: i64):
  v2 = symbol_addr @s
  v4 = iconst.i64 1
  brif v1, block1, block2(v4)
block1:
  v5 = call @__rust_alloc(v1, v4)
  memcpy v5, v2, v1
  jump block2(v5)
block2(v6: i64):
  brif v6, block3(v6), block4(v6)
block3(v7: i64):
  brif v1, block5, block6
block5:
  v8 = call @memcmp(v7, v7, v1)
  v9 = load.i8 notrap v7
  call @__rust_dealloc(v7, v1, v4)
  v10 = uext.i64 v9
  v11 = sext.i64 v8
  v12 = iadd v10, v11
  return v12
block6:
  v13 = iconst.i64 7
  return v13
block4(v14: i64):
  v15 = iconst.i64 999
  return v15
}
"#;
    check_heapfwd_and_o3(src_both, true, &[("f", vec![Val::u64(3)]), ("f", vec![Val::u64(0)])]);

    let src_ptr32 = r#"
ptr32
decl @__rust_alloc(i32, i32) -> i32 import
decl @__rust_dealloc(i32, i32, i32) import
data @s local rodata align 1 = "abc"
func @f(i32) -> i32 export {
block0(v1: i32):
  v2 = symbol_addr @s
  v4 = iconst.i32 1
  brif v1, block1, block2(v4)
block1:
  v5 = call @__rust_alloc(v1, v4)
  brif v5, block1b, block9
block1b:
  memcpy v5, v2, v1
  jump block2(v5)
block2(v6: i32):
  brif v6, block3, block9
block3:
  brif v1, block5, block6
block5:
  v9 = load.i8 notrap v6
  call @__rust_dealloc(v6, v1, v4)
  v10 = uext.i32 v9
  return v10
block6:
  v13 = iconst.i32 7
  return v13
block9:
  v14 = iconst.i32 999
  return v14
}
"#;
    let m_ptr32 = heapfwd_with_attrs(src_ptr32);
    let t_ptr32 = text(&m_ptr32, "f");
    assert_not(&t_ptr32, "__rust_alloc");
    assert_has(&t_ptr32, "iconst.i32 1");
    check_heapfwd_and_o3(src_ptr32, true, &[("f", vec![Val::i32(0)])]);
}

#[test]
fn heap_clone_is_kept_when_src_redefined_across_loop() {
    // `pv` carries the copy across a loop header that redefines `src` on the
    // backedge (`s0` -> `s1`). Run with real `fnattr` summaries (where
    // `__rust_alloc` is `no_write`) and a real allocator so the loop check
    // itself is exercised (without it, both cases miscompile 97 -> 120).
    let src_param = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
data @s0 local rodata align 1 = "abc"
data @s1 local rodata align 1 = "xyz"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = iconst.i64 1
  v3 = symbol_addr @s0
  v4 = symbol_addr @s1
  jump block1(v1, v2, v3)
block1(v5: i64, v6: i64, v7: i64):
  brif v5, block3, block2
block2:
  v8 = call @__rust_alloc(v0, v2)
  memcpy v8, v7, v0
  jump block1(v2, v8, v4)
block3:
  v9 = load.i8 notrap v6
  call @__rust_dealloc(v6, v0, v2)
  v10 = uext.i64 v9
  return v10
}
"#;
    check_heapfwd_and_o3(src_param, false, &[("f", vec![Val::u64(3)])]);

    // `src` is a result in a body block strictly dominated by the loop header
    // owning `pv`, read via `nonnull(pv)`.
    let src_result = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
data @s0 local rodata align 1 = "abc"
data @s1 local rodata align 1 = "xyz"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = iconst.i64 1
  v3 = symbol_addr @s0
  v4 = symbol_addr @s1
  jump block1(v1, v2)
block1(v5: i64, v6: i64):
  jump block2
block2:
  v12 = select v5, v4, v3
  brif v5, block4, block3
block3:
  v8 = call @__rust_alloc(v0, v2)
  memcpy v8, v12, v0
  jump block1(v2, v8)
block4:
  v15 = nonnull.i64 v6
  v9 = load.i8 notrap v15
  call @__rust_dealloc(v15, v0, v2)
  v14 = uext.i64 v9
  return v14
}
"#;
    check_heapfwd_and_o3(src_result, false, &[("f", vec![Val::u64(3)])]);
}

#[test]
fn heap_clone_clears_aligned_and_readonly_flags_and_keeps_volatile() {
    // Rewriting a load from an aligned heap copy onto an unaligned or later-
    // mutated `src` must drop `aligned` and `readonly` flags; volatile loads
    // must not be forwarded at all.
    let src_flags = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 8
  v2 = call @__rust_alloc(v1, v1)
  memcpy v2, v0, v1
  v3 = load.i64 notrap aligned readonly v2
  call @__rust_dealloc(v2, v1, v1)
  return v3
}
"#;
    let t = text(&heapfwd_with_attrs(src_flags), "f");
    assert_not(&t, "__rust_alloc");
    assert_not(&t, "aligned");
    assert_not(&t, "readonly");
    assert_has(&t, "load.i64 notrap v0");

    let src_vol = src_flags.replace("load.i64 notrap aligned readonly v2", "load.i64 volatile v2");
    let t = text(&heapfwd_with_attrs(&src_vol), "f");
    assert_has(&t, "__rust_alloc");
}

#[test]
fn slice_compare_tests_first_byte_only_for_nonempty_prefix() {
    let src = r#"
decl @memcmp(i64, i64, i64) -> i32 import nounwind
func @compare(i64, i64, i64, i64) -> i32 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64, v1: i64, v2: i64, v3: i64):
  v4 = stack_addr ss0
  v5 = stack_addr ss1
  store v0, v4
  store v1, v5
  v6 = icmp ult v2, v3
  v7 = select v6, v2, v3
  v8 = call @memcmp(v4, v5, v7)
  return v8
}
"#;
    let m = passes(src, &["slice_cmp"]);
    let t = text(&m, "compare");
    assert_has(&t, "brif v7");
    assert_eq!(count(&t, "load.i8"), 2);
    let mut runs = Vec::new();
    for (a, b) in [(0xff, 0), (0, 0xff), (0xff00, 0x0100), (0x1234, 0x1234)] {
        for (n, k) in [(0, 8), (8, 0), (1, 8), (8, 2), (8, 8)] {
            runs.push(("compare", vec![Val::u64(a), Val::u64(b), Val::u64(n), Val::u64(k)]));
        }
    }
    check_runs(src, &m, &runs);
}

#[test]
fn slice_order_uses_the_length_tie_break_only_on_equal_prefixes() {
    let src = r#"
decl @memcmp(i64, i64, i64) -> i32 import nounwind
func @order(i64, i64, i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(a: i64, b: i64, n: i64, k: i64):
  left = stack_addr ss0
  right = stack_addr ss1
  store a, left
  store b, right
  diff = isub n, k
  len = umin n, k
  raw = call @memcmp(left, right, len)
  wide = sext.i64 raw
  order = select wide, wide, diff
  return order
}"#;
    let mut runs = Vec::new();
    for (a, b) in [(0, 255), (255, 0), (0xaa55, 0x1155), (0xcafe, 0xcafe)] {
        for (n, k) in [(0, 0), (0, 8), (8, 0), (1, 8), (8, 2), (8, 8)] {
            runs.push(("order", vec![Val::u64(a), Val::u64(b), Val::u64(n), Val::u64(k)]));
        }
    }
    let live = src.replace("return order", "both = bxor wide, order\n  return both");
    for (source, folded) in [(src, true), (live.as_str(), false)] {
        let m = passes(source, &["slice_cmp"]);
        check_runs(source, &m, &runs);
        let f = m.body(m.decls.func_by_name("order").unwrap()).unwrap();
        let block_with = |op: &str| f.layout_insts().find(|&(_, i)| f.inst(i).opcode_name() == op).unwrap().0;
        assert_eq!(block_with("call") == block_with("select"), folded);
    }
}

#[test]
fn slice_order_compares_short_prefixes_without_memcmp_at_o3() {
    let src = r#"
decl @memcmp(i64, i64, i64) -> i32 import nounwind
func @order(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 export {
  ss0 = slot 24 align 8
  ss1 = slot 24 align 8
block0(a0: i64, a1: i64, a2: i64, b0: i64, b1: i64, b2: i64, n: i64, k: i64):
  left = stack_addr ss0
  right = stack_addr ss1
  store a0, left
  store a1, left+8
  store a2, left+16
  store b0, right
  store b1, right+8
  store b2, right+16
  diff = isub n, k
  len = umin n, k
  raw = call @memcmp(left, right, len)
  wide = sext.i64 raw
  order = select wide, wide, diff
  zero = iconst.i64 0
  neg = icmp slt order, zero
  pos = icmp sgt order, zero
  neg64 = uext.i64 neg
  pos64 = uext.i64 pos
  result = isub pos64, neg64
  return result
}"#;
    let m = passes_at(src, &["slice_cmp"], OptLevel::O3);
    let t = text(&m, "order");
    assert_eq!(count(&t, "call @memcmp"), 1);
    assert_has(&t, "bswap");
    let words = |bytes: &[u8; 24]| [0, 8, 16].map(|o| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap()));
    let base: [u8; 24] = std::array::from_fn(|i| 0x40 + i as u8);
    let mut runs = Vec::new();
    for at in [None, Some(0), Some(2), Some(3), Some(5), Some(7), Some(8), Some(11), Some(15), Some(16), Some(20)] {
        for delta in [1u8, 0xff] {
            let mut other = base;
            if let Some(at) = at {
                other[at] = other[at].wrapping_add(delta);
            }
            let [a, b] = [words(&base), words(&other)];
            for (n, k) in [(0, 0), (1, 1), (3, 3), (4, 4), (5, 9), (7, 7), (8, 8), (9, 8), (12, 12), (15, 16), (16, 16), (17, 17), (24, 20)] {
                let mut args: Vec<Val> = a.iter().chain(&b).map(|&w| Val::u64(w)).collect();
                args.extend([Val::u64(n), Val::u64(k)]);
                runs.push(("order", args));
            }
        }
    }
    check_runs(src, &m, &runs);
    // O2 keeps the call on the fallback path.
    assert_not(&text(&passes(src, &["slice_cmp"]), "order"), "bswap");
}

#[test]
fn slice_compare_keeps_the_call_when_a_use_reads_the_result() {
    // The short-prefix expansion stands for memcmp's sign only: it may
    // replace the call (or the select that consumes it) only where every
    // use reads the result as a sign. An addition reads the value.
    let src = r#"
decl @memcmp(i64, i64, i64) -> i32 import nounwind
func @exact(i64, i64, i64, i64) -> i32 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(a: i64, b: i64, n: i64, k: i64):
  left = stack_addr ss0
  right = stack_addr ss1
  store a, left
  store b, right
  len = umin n, k
  raw = call @memcmp(left, right, len)
  one = iconst.i32 1
  bumped = iadd raw, one
  return bumped
}
func @tie(i64, i64, i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(a: i64, b: i64, n: i64, k: i64):
  left = stack_addr ss0
  right = stack_addr ss1
  store a, left
  store b, right
  len = umin n, k
  raw = call @memcmp(left, right, len)
  wide = sext.i64 raw
  diff = isub n, k
  order = select wide, wide, diff
  one = iconst.i64 1
  bumped = iadd order, one
  return bumped
}
"#;
    let m = passes_at(src, &["slice_cmp"], OptLevel::O3);
    assert_has(&text(&m, "exact"), "call @memcmp");
    assert_has(&text(&m, "tie"), "call @memcmp");
    let mut runs = Vec::new();
    for (a, b) in [(0x0200u64, 0u64), (0u64, 0x0200), (0xff01, 0x01ff), (0x1234, 0x1234)] {
        for (n, k) in [(8, 8), (2, 8), (0, 0)] {
            let args = vec![Val::u64(a), Val::u64(b), Val::u64(n), Val::u64(k)];
            runs.push(("exact", args.clone()));
            runs.push(("tie", args));
        }
    }
    check_runs(src, &m, &runs);
}

#[test]
fn slice_order_branches_directly_on_unequal_unsigned_bytes() {
    let src = r#"
decl @memcmp(i64, i64, i64) -> i32 import nounwind
func @compare(i64, i64, i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(a: i64, b: i64, n: i64, k: i64):
  left = stack_addr ss0
  right = stack_addr ss1
  store a, left
  store b, right
  diff = isub n, k
  len = umin n, k
  zero = iconst.i64 0
  raw = call @memcmp(left, right, len)
  wide = sext.i64 raw
  order = select wide, wide, diff
  pos = icmp slt zero, order
  neg = icmp sgt zero, order
  tag = isub pos, neg
  switch tag, block3 [255: block1(a), 0: block2, 1: block1(b)]
block1(v: i64):
  return v
block2:
  return zero
block3:
  trap 1
}"#;
    let mut runs = Vec::new();
    for (a, b) in [(0, 255), (255, 0), (0xaa55, 0x1155), (0xcafe, 0xcafe)] {
        for (n, k) in [(0, 0), (0, 8), (8, 0), (1, 8), (8, 2), (8, 8)] {
            runs.push(("compare", vec![Val::u64(a), Val::u64(b), Val::u64(n), Val::u64(k)]));
        }
    }
    let live = src.replace("block1(a)", "block1(order)");
    let reversed = src.replace("zero, order", "order, zero");
    for (source, direct) in [(src, true), (reversed.as_str(), true), (live.as_str(), false)] {
        let m = passes(source, &["slice_cmp"]);
        assert_eq!(text(&m, "compare").contains("icmp ult"), direct);
        check_runs(source, &m, &runs);
    }
}

const TRE_FIB: &str = r#"
func @fib(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 2
  v2 = icmp ult v0, v1
  brif v2, block1, block2
block1:
  return v0
block2:
  v3 = iconst.i64 1
  v4 = isub v0, v3
  v5 = call @fib(v4)
  v6 = isub v0, v1
  v7 = call @fib(v6)
  v8 = iadd v5, v7
  return v8
}
"#;

fn tre_runs(name: &'static str, xs: &[i64]) -> Vec<(&'static str, Vec<Val>)> {
    xs.iter().map(|&x| (name, vec![Val::i64(x)])).collect()
}

#[test]
fn tre_turns_the_last_call_of_a_sum_into_a_loop() {
    // `fib(n - 1) + fib(n - 2)`: the second call becomes a jump back with
    // `acc + fib(n - 1)`, the base case returns `acc + n`.
    let m = passes(TRE_FIB, &["tre"]);
    check_runs(TRE_FIB, &m, &tre_runs("fib", &[0, 1, 2, 3, 7, 12, 20]));
    let t = text(&m, "fib");
    assert_eq!(count(&t, "call @fib"), 1, "{t}");
    assert_eq!(count(&t, "iadd"), 2, "{t}");
    assert_has(&t, "iconst.i64 0");
    let m = opt(TRE_FIB, OptLevel::O1, &tre_runs("fib", &[0, 1, 5, 15]));
    assert_eq!(count(&text(&m, "fib"), "call @fib"), 1);
    let m = opt(TRE_FIB, OptLevel::O3, &tre_runs("fib", &[0, 1, 5, 15]));
    assert_eq!(count(&text(&m, "fib"), "call @fib"), 1);
}

#[test]
fn tre_bypasses_only_trivial_recursive_leaves() {
    let runs = tre_runs("fib", &[0, 1, 2, 3, 5, 11, 16]);
    for src in [
        TRE_FIB.to_owned(),
        TRE_FIB.replace("icmp ult", "icmp uge").replace("block1, block2", "block2, block1"),
    ] {
        let m = passes_at(&src, &["tre"], OptLevel::O3);
        check_runs(&src, &m, &runs);
        let t = text(&m, "fib");
        assert_eq!(count(&t, "brif"), 2, "{t}");
        assert_eq!(count(&t, "call @fib"), 1, "{t}");
    }
    // A nontrivial return and a call result also needed by the tail
    // arguments must not be bypassed.
    for src in [
        TRE_FIB.replace("return v0", "r = iadd v0, v1\n  return r"),
        TRE_FIB.replace("v6 = isub v0, v1", "extra = isub v5, v5\n  t = iadd extra, v0\n  v6 = isub t, v1"),
    ] {
        let m = passes_at(&src, &["tre"], OptLevel::O3);
        check_runs(&src, &m, &runs);
        assert_eq!(count(&text(&m, "fib"), "brif"), 1);
    }
}

#[test]
fn tre_loops_a_plain_tail_call_and_a_product() {
    // gcd: the call's result is returned as it is.
    let gcd = r#"
func @gcd(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = icmp eq v1, v2
  brif v3, block1, block2
block1:
  return v0
block2:
  v4 = urem v0, v1
  v5 = call @gcd(v1, v4)
  return v5
}
"#;
    let m = passes(gcd, &["tre"]);
    let runs: Vec<(&str, Vec<Val>)> = [(48, 18), (17, 5), (0, 9), (9, 0), (1071, 462)].iter().map(|&(a, b)| ("gcd", vec![Val::i64(a), Val::i64(b)])).collect();
    check_runs(gcd, &m, &runs);
    assert_not(&text(&m, "gcd"), "call");
    // factorial: `n * fact(n - 1)` (the operand first), one multiply per return.
    let fact = r#"
func @fact(i32) -> i32 export {
block0(v0: i32):
  v1 = iconst.i32 1
  v2 = icmp ule v0, v1
  brif v2, block1, block2
block1:
  return v1
block2:
  v3 = isub v0, v1
  v4 = call @fact(v3)
  v5 = imul v0, v4
  return v5
}
"#;
    let m = passes(fact, &["tre"]);
    check_runs(fact, &m, &[0, 1, 2, 5, 12, 13, 40].iter().map(|&x| ("fact", vec![Val::new(forge_ir::Type::I32, x)])).collect::<Vec<_>>());
    let t = text(&m, "fact");
    assert_not(&t, "call");
    assert_has(&t, "iconst.i32 1");
}

#[test]
fn tre_leaves_what_it_cannot_reorder() {
    let shapes = [
        // Not associative.
        ("isub", "v8 = isub v5, v7"),
        // The result is used twice.
        ("twice", "v8 = iadd v7, v7"),
    ];
    for (what, line) in shapes {
        let src = TRE_FIB.replace("v8 = iadd v5, v7", line);
        let m = passes(&src, &["tre"]);
        assert_eq!(count(&text(&m, "fib"), "call @fib"), 2, "{what}: {}", text(&m, "fib"));
    }
    // A store after the call would run before the recursion's own.
    let store = TRE_FIB.replace("  v8 = iadd v5, v7\n", "  store v0, v0+0\n  v8 = iadd v5, v7\n");
    let m = passes(&store, &["tre"]);
    assert_eq!(count(&text(&m, "fib"), "call @fib"), 2);
    // A stack slot of the frame could be reachable from the callee.
    let slot = TRE_FIB.replace("block0(v0: i64):\n", "  ss0 = slot 8 align 8\nblock0(v0: i64):\n  v10 = stack_addr ss0\n  store v0, v10+0\n");
    let m = passes(&slot, &["tre"]);
    assert_eq!(count(&text(&m, "fib"), "call @fib"), 2);
    // Another definition may replace a weak one, its calls included.
    let weak = TRE_FIB.replace("export {", "weak {");
    let m = passes(&weak, &["tre"]);
    assert_eq!(count(&text(&m, "fib"), "call @fib"), 2);
}

/// `for b in bytes { sum.total += b }` through a pointer: the body loads
/// what the turn before stored. The test moves to the end of the body and
/// the value stays in a block param; a loop that does not run loads nothing.
#[test]
fn value_stored_by_each_turn_of_a_while_loop_stays_out_of_memory() {
    let src = r#"
func @fill(i64, i64, i64) -> i64 local noinline {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iadd v1, v2
  jump block1(v1)
block1(v4: i64):
  v5 = icmp eq v4, v3
  brif v5, block2, block3
block2:
  v20 = isub v4, v1
  return v20
block3:
  v6 = load.i64 notrap v0+16
  v7 = load.i8 notrap v4
  v8 = uext.i64 v7
  v9 = iadd v6, v8
  store notrap v9, v0+16
  v10 = iconst.i64 1
  v11 = iadd v4, v10
  jump block1(v11)
}

func @main(i64) -> i64, i64 export {
  ss0 = slot 24 align 8
  ss1 = slot 16 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = stack_addr ss1
  v3 = iconst.i64 1000
  store v3, v1+16
  v4 = iconst.i64 0x0807060504030201
  store v4, v2
  store v4, v2+8
  v5 = call @fill(v1, v2, v0)
  v6 = load.i64 v1+16
  return v5, v6
}

func @empty() -> i64 export {
block0:
  v0 = iconst.i64 0
  v1 = call @fill(v0, v0, v0)
  return v1
}
"#;
    let mut runs: Vec<(&str, Vec<Val>)> = [0, 1, 2, 7, 16].iter().map(|&n| ("main", vec![Val::i64(n)])).collect();
    runs.push(("empty", vec![]));
    let m = passes(src, &["loop_loads", "cse"]);
    check_runs(src, &m, &runs);
    let t = text(&m, "fill");
    assert_eq!(count(&t, "load.i64 notrap v0+16"), 1, "{t}");
    let (load, store) = (t.find("load.i64 notrap v0+16").unwrap(), t.find("store notrap").unwrap());
    let test = t.find("icmp eq").unwrap();
    assert!(test < load && load < store, "the load is behind the entry test, before the loop:\n{t}");
    for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        opt(src, level, &runs);
    }
}

/// The shapes `loop_loads` rotates or leaves: the test's sense, a body of
/// one block or several, header values used past the exit (directly, or
/// through the params of an exit other blocks reach too) and passed on the
/// edge into the body. Each one computes what the original does.
#[test]
fn rotated_while_loops_compute_the_same_in_every_shape() {
    let mut rotated = 0;
    for exit in 0..3 {
        for (flip, split, stay_arg) in (0..8).map(|k| (k & 1 != 0, k & 2 != 0, k & 4 != 0)) {
            let shared = exit == 2;
            let (exit_call, exit_head, exit_body) = match exit {
                0 => ("block2", "block2:", "  v21 = iconst.i64 5"),
                1 => ("block2", "block2:", "  v20 = isub v4, v1\n  v21 = iadd v20, v31"),
                _ => ("block2(v4, v31)", "block2(v50: i64, v51: i64):", "  v21 = iadd v50, v51"),
            };
            let early = if shared { "  v40 = iconst.i64 77\n  v41 = icmp eq v2, v40\n  brif v41, block2(v40, v40), block9\nblock9:\n" } else { "" };
            let (stay_call, stay_head, extra) = if stay_arg { ("block3(v31)", "block3(v60: i64):", "v60") } else { ("block3", "block3:", "v31") };
            let (cc, then_dest, else_dest) = if flip { ("ne", stay_call, exit_call) } else { ("eq", exit_call, stay_call) };
            let (tail, stored) = if split {
                ("  v70 = iconst.i64 1\n  v71 = band v8, v70\n  brif v71, block5, block6\nblock5:\n  v72 = iadd v9b, v70\n  jump block7(v72)\nblock6:\n  jump block7(v9b)\nblock7(v73: i64):\n", "v73")
            } else {
                ("", "v9b")
            };
            let src = format!(
                r#"
func @f(i64, i64, i64) -> i64 local noinline {{
block0(v0: i64, v1: i64, v2: i64):
  v3 = iadd v1, v2
{early}  jump block1(v1, v2)
block1(v4: i64, v30: i64):
  v5 = icmp {cc} v4, v3
  v31 = iadd v30, v30
  brif v5, {then_dest}, {else_dest}
{exit_head}
{exit_body}
  return v21
{stay_head}
  v6 = load.i64 notrap v0+16
  v7 = load.i8 notrap v4
  v8 = uext.i64 v7
  v9 = iadd v6, v8
  v9b = iadd v9, {extra}
{tail}  store notrap {stored}, v0+16
  v10 = iconst.i64 1
  v11 = iadd v4, v10
  v12 = isub v30, v10
  jump block1(v11, v12)
}}

func @main(i64) -> i64, i64 export {{
  ss0 = slot 24 align 8
  ss1 = slot 16 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = stack_addr ss1
  v3 = iconst.i64 1000
  store v3, v1+16
  v4 = iconst.i64 0x0807060504030201
  store v4, v2
  store v4, v2+8
  v5 = call @f(v1, v2, v0)
  v6 = load.i64 v1+16
  return v5, v6
}}
"#
            );
            let runs: Vec<(&str, Vec<Val>)> = [0, 1, 2, 3, 7, 16, 77].iter().map(|&n| ("main", vec![Val::i64(n)])).collect();
            let m = passes(&src, &["loop_loads"]);
            check_runs(&src, &m, &runs);
            if text(&m, "f") != text(&parse(&src), "f") {
                rotated += 1;
                let m = passes(&src, &["loop_loads", "cse"]);
                check_runs(&src, &m, &runs);
                let t = text(&m, "f");
                assert_eq!(count(&t, "load.i64 notrap v0+16"), 1, "{t}");
            }
            let m = passes(&src, &["loop_loads", "cse", "dce", "cfg_simplify", "instcombine", "cse", "licm", "loop_loads", "cse"]);
            check_runs(&src, &m, &runs);
            for level in [OptLevel::O2, OptLevel::O3] {
                opt(&src, level, &runs);
            }
        }
    }
    assert_eq!(rotated, 24, "every shape is rotated");
}

#[test]
fn a_tag_stored_on_one_edge_is_a_block_param() {
    // `match vec.pop() { Some(x) => .., None => .. }` with a large element:
    // one way in copies the element into the slot, the other stores the
    // `None` tag, and the merge reads the tag back. As a parameter that is
    // a constant on one edge, the tag lets threading take the merge apart.
    // `late`: a write of the slot between the top of the block and the
    // load, which then stays a load. `vol`: so does a volatile load.
    let src = r#"
func @pop(i64, i64) -> i64 export {
  ss0 = slot 32 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  brif v1, block1, block2
block1:
  store v0, v2
  store v1, v2+8
  jump block3
block2:
  v3 = iconst.i64 0
  store v3, v2
  jump block3
block3:
  v4 = load.i64 v2
  brif v4, block4, block5
block4:
  v5 = load.i64 v2+8
  v6 = iadd v4, v5
  return v6
block5:
  v7 = iconst.i64 77
  return v7
}
func @late(i64, i64) -> i64 export {
  ss0 = slot 32 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  brif v1, block1, block2
block1:
  store v0, v2
  jump block3
block2:
  v3 = iconst.i64 0
  store v3, v2
  jump block3
block3:
  store v1, v2
  v4 = load.i64 v2
  return v4
}
func @vol(i64, i64) -> i64 export {
  ss0 = slot 32 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  brif v1, block1, block2
block1:
  store v0, v2
  jump block3
block2:
  v3 = iconst.i64 0
  store v3, v2
  jump block3
block3:
  v4 = load.i64 volatile v2
  return v4
}
func @copied(i64, i64) -> i64 export {
  ss0 = slot 32 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v8 = iconst.i64 9
  store v8, v0
  store v1, v0+8
  brif v1, block1, block2
block1:
  v9 = iconst.i64 16
  memcpy v2, v0, v9
  jump block3
block2:
  v3 = iconst.i64 0
  store v3, v2
  jump block3
block3:
  v4 = load.i64 v2
  brif v4, block4, block5
block4:
  v5 = load.i64 v2+8
  v6 = iadd v4, v5
  return v6
block5:
  v7 = iconst.i64 77
  return v7
}
func @run(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = call @pop(v0, v1)
  v4 = call @late(v0, v1)
  v5 = call @vol(v0, v1)
  v6 = call @copied(v2, v1)
  v7 = iconst.i64 100
  v8 = imul v3, v7
  v9 = iadd v8, v4
  v10 = imul v9, v7
  v11 = iadd v10, v5
  v12 = imul v11, v7
  v13 = iadd v12, v6
  return v13
}
"#;
    let m = passes(src, &["tagphi"]);
    let t = text(&m, "pop");
    // The stored value on one edge, the constant on the other.
    assert_has(&t, "jump block3(v0)");
    assert_has(&t, "jump block3(v3)");
    assert_not(&t, "load.i64 v2\n");
    assert_has(&text(&m, "late"), "= load.i64 v2");
    assert_has(&text(&m, "vol"), "load.i64 volatile v2");
    // After a copy into the slot the tag is reloaded at the end of that
    // block.
    let t = text(&m, "copied");
    assert_eq!(count(&t, "load.i64"), 2, "{t}");
    assert_has(&t, "block3(v");
    for a in [0, 5] {
        for b in [0, 3] {
            check_runs(src, &m, &[("run", vec![Val::i64(a), Val::i64(b)])]);
        }
    }
    let m = passes(src, &["tagphi", "jump_thread", "cfg_simplify", "instcombine", "dce", "cfg_simplify"]);
    for a in [0, 5] {
        for b in [0, 3] {
            check_runs(src, &m, &[("run", vec![Val::i64(a), Val::i64(b)])]);
        }
    }
}

#[test]
fn a_strided_search_carries_the_address_of_its_tested_field() {
    let src = r#"
func @scan(i32) -> i32 export {
  ss0 = slot 192 align 8
block0(v0: i32):
  v1 = stack_addr ss0
  v2 = iconst.i64 192
  v3 = iadd v1, v2
  v4 = iconst.i32 1
  v5 = iconst.i32 2
  v6 = iconst.i32 3
  store v4, v1+56
  store v5, v1+120
  store v6, v1+184
  jump block1(v1)
block1(v7: i64):
  v8 = icmp eq v7, v3
  brif v8, block4, block2
block2:
  v9 = iconst.i64 64
  v10 = iadd v7, v9
  v11 = load.i32 v10-8
  v12 = icmp eq v0, v11
  brif v12, block3, block1(v10)
block3:
  v13 = iconst.i64 -8
  v14 = iadd v10, v13
  v15 = load.i32 v14
  return v15
block4:
  v16 = iconst.i32 0
  return v16
}
"#;
    let m = passes(src, &["field_cursor"]);
    assert_has(&text(&m, "scan"), "v10-64");
    let runs = (0..5).map(|k| ("scan", vec![Val::new(forge_ir::Type::I32, k)])).collect::<Vec<_>>();
    check_runs(src, &m, &runs);
    // An observable cursor value cannot be biased just because its load is.
    let escapes = src.replace("return v15", "store v10, v1\n  return v15");
    assert_not(&text(&passes(&escapes, &["field_cursor"]), "scan"), "v10-64");
    // An inequality does not survive translating both sides modulo 2^64.
    let unsigned = src.replace("icmp eq v7, v3", "icmp uge v7, v3");
    assert_not(&text(&passes(&unsigned, &["field_cursor"]), "scan"), "v10-64");
}

// ----------------------------------- carry_store & generated-IR differential fuzzer

/// `@main(n)` filling a 16-slot `i32` array with distinct values and
/// calling `@{callee}(out, a, n)`, `out` a 17-slot array: the shared
/// harness of the `carry_store` tests.
fn carry_harness(callee: &str) -> String {
    let mut s = String::from("func @main(i64) -> i32 export {\n  ss0 = slot 68 align 4\n  ss1 = slot 64 align 4\nblock0(v0: i64):\n  v1 = stack_addr ss0\n  v2 = stack_addr ss1\n");
    for k in 0..8u64 {
        let lo = 3 * k + 1;
        let hi = 5 * k + 2;
        s += &format!("  v{} = iconst.i64 {}\n  store v{}, v2+{}\n", 10 + k, (hi << 32) | lo, 10 + k, 8 * k);
    }
    s += &format!("  v3 = call @{callee}(v1, v2, v0)\n  return v3\n}}\n");
    s
}

/// `out[i + 1] = out[i] + a[i]` (prefix sums, or the row of a 2-row DP):
/// each trip loads what the one before stored. The value goes round in a
/// header parameter, from `out[0]`'s store before the loop, and the load
/// goes. Not when the loop writes anything else, when nothing before the
/// loop says what `out[0]` holds, when the store is not the next trip's
/// element, nor when it is volatile.
#[test]
fn carry_store_passes_the_stored_element_to_the_next_trip() {
    let scan = r#"
decl @touch() import
func @scan(i64, i64, i64) -> i32 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  v4 = iconst.i32 7
  store notrap v4, v0
  jump block1(v3)
block1(v5: i64):
  v6 = icmp eq v5, v2
  brif v6, block3, block2
block2:
  v7 = iconst.i64 2
  v8 = ishl v5, v7
  v9 = iadd v0, v8
  v10 = load.i32 notrap v9
  v11 = iadd v1, v8
  v12 = load.i32 notrap v11
  v13 = iadd v10, v12
  store notrap v13, v9+4
  v14 = iconst.i64 1
  v15 = iadd v5, v14
  jump block1(v15)
block3:
  v16 = iconst.i64 2
  v17 = ishl v2, v16
  v18 = iadd v0, v17
  v19 = load.i32 notrap v18
  return v19
}
"#;
    let src = format!("{scan}{}", carry_harness("scan"));
    let runs: Vec<(&str, Vec<Val>)> = [0, 1, 2, 5, 16].iter().map(|&n| ("main", vec![Val::i64(n)])).collect();
    let m = passes(&src, &["carry_store"]);
    check_runs(&src, &m, &runs);
    let t = text(&m, "scan");
    // The exit's load of `out[n]` stays; the loop's goes.
    assert_eq!(count(&t, "load.i32"), 2, "{t}");
    assert_has(&t, "jump block1(v3, v4)");
    assert_has(&t, "jump block1(v15, v13)");
    for level in [OptLevel::O2, OptLevel::O3] {
        opt(&src, level, &runs);
    }
    for (what, from, to) in [
        ("another store", "  store notrap v13, v9+4\n", "  store notrap v13, v9+4\n  store notrap v13, v11\n"),
        ("a call", "  store notrap v13, v9+4\n", "  store notrap v13, v9+4\n  call @touch()\n"),
        ("no first value", "  store notrap v4, v0\n", ""),
        ("another element", "  store notrap v13, v9+4\n", "  store notrap v13, v9+8\n"),
        ("a volatile store", "  store notrap v13, v9+4\n", "  store volatile notrap v13, v9+4\n"),
    ] {
        let s = src.replace(from, to);
        assert_ne!(s, src, "{what}");
        let before = text(&parse(&s), "scan");
        let m = passes(&s, &["carry_store"]);
        assert_eq!(text(&m, "scan"), before, "{what}");
    }
}

/// Random loops in the shapes `carry_store` and `range_version` look for,
/// each a few steps from qualifying (offsets, steps, types, the store's
/// block, the check's spelling, wrapping starts): each pass, and `O3`,
/// against the interpreter on random inputs.
#[test]
fn fuzz_carry_store_and_range_version_kernels() {
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = move |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    let n: usize = std::env::var("FORGE_FUZZ_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(300);
    let (mut carried, mut versioned) = (0, 0);
    for seed in 0..n {
        // carry_store: out[i + ls] = op(out[i + ll], a[i]) with a first
        // value stored (or loaded) before the loop, or not.
        let (ty, sz, sh) = [("i8", 1i64, 0), ("i16", 2, 1), ("i32", 4, 2), ("i64", 8, 3)][rnd(4) as usize];
        let step = [1i64, 1, 1, 2][rnd(4) as usize];
        let start = rnd(2) as i64;
        let ll = rnd(4) as i64 - 1;
        let ls = if rnd(3) > 0 { ll + step } else { rnd(5) as i64 - 1 };
        let op = ["iadd", "bxor", "umin", "isub"][rnd(4) as usize];
        let pre_ty = if rnd(5) > 0 { ty } else { ["i8", "i16", "i32", "i64"][rnd(4) as usize] };
        let pre_at = (start + ll + if rnd(5) > 0 { 0 } else { 1 }) * sz;
        let pre = match rnd(6) {
            0 => String::new(),
            1 => format!("  v30 = load.{ty} notrap v0+{pre_at}\n  v31 = bxor v30, v4\n  store notrap v31, v1\n"),
            _ => format!("  v30 = iconst.{pre_ty} {}\n  store notrap v30, v0+{pre_at}\n", rnd(300)),
        };
        // A store after it that may overlap it, from either side.
        let pre = match rnd(3) {
            0 => format!(
                "{pre}  v32 = iconst.{} {}\n  store notrap v32, v0+{}\n",
                ["i8", "i16", "i32", "i64"][rnd(4) as usize],
                rnd(1000),
                pre_at + rnd(17) as i64 - 8
            ),
            _ => pre,
        };
        let exit = if step == 1 && rnd(2) == 0 { "eq" } else { "uge" };
        let (cond_store, extra) = (rnd(5) == 0, rnd(6) == 0);
        let store = format!("  store notrap v13, v9+{}\n", ls * sz);
        let body = if cond_store {
            format!("  v20 = icmp ult v12, v4\n  brif v20, block4, block5\nblock4:\n{store}  jump block5\nblock5:\n")
        } else {
            store
        };
        let kernel = format!(
            "func @k(i64, i64, i64) -> {ty} export {{\nblock0(v0: i64, v1: i64, v2: i64):\n  v3 = iconst.i64 {start}\n  v4 = iconst.{ty} {}\n{pre}  jump block1(v3)\nblock1(v5: i64):\n  v6 = icmp {exit} v5, v2\n  brif v6, block3, block2\nblock2:\n  v7 = iconst.i64 {sh}\n  v8 = ishl v5, v7\n  v9 = iadd v0, v8\n  v10 = load.{ty} notrap v9+{}\n  v11 = iadd v1, v8\n  v12 = load.{ty} notrap v11\n  v13 = {op} v10, v12\n{body}{}  v14 = iconst.i64 {step}\n  v15 = iadd v5, v14\n  jump block1(v15)\nblock3:\n  v16 = load.{ty} notrap v0+{}\n  return v16\n}}\n",
            rnd(200),
            ll * sz,
            if extra { "  store notrap v12, v1+200\n" } else { "" },
            (rnd(6) as i64 - 1) * sz,
        );
        let mut main = format!(
            "func @main(i64) -> i64, {ty} export {{\n  ss0 = slot 256 align 8\n  ss1 = slot 256 align 8\nblock0(v0: i64):\n  v1 = stack_addr ss0\n  v2 = stack_addr ss1\n"
        );
        for k in 0..32u64 {
            let w = rnd(u64::MAX);
            main += &format!("  v{} = iconst.i64 {}\n  store v{}, v1+{}\n  store v{}, v2+{}\n", 100 + k, w as i64, 100 + k, 8 * k, 100 + k, 8 * k);
        }
        main += "  v3 = iconst.i64 64\n  v4 = iadd v1, v3\n  v5 = call @k(v4, v2, v0)\n  v6 = iconst.i64 0\n";
        let mut acc = 6;
        for k in 0..32u64 {
            main += &format!("  v{} = load.i64 v1+{}\n  v{} = iconst.i64 31\n  v{} = imul v{acc}, v{}\n  v{} = iadd v{}, v{}\n", 200 + 4 * k, 8 * k, 201 + 4 * k, 202 + 4 * k, 201 + 4 * k, 203 + 4 * k, 202 + 4 * k, 200 + 4 * k);
            acc = 203 + 4 * k;
        }
        main += &format!("  return v{acc}, v5\n}}\n");
        let src = format!("{kernel}{main}");
        let runs: Vec<(&str, Vec<Val>)> = [0, 1, 2, 3, 7, 10].iter().map(|&n| ("main", vec![Val::i64(n)])).collect();
        let before = text(&parse(&src), "k");
        let m = passes(&src, &["carry_store"]);
        check_runs(&src, &m, &runs);
        carried += usize::from(text(&m, "k") != before);
        if seed % 3 == 0 {
            opt(&src, OptLevel::O3, &runs);
        }

        // range_version: two checked indexes `i + o` against lengths, the
        // exit test in one of its spellings, `i32` starts near the wrap.
        let (ty, bits) = if rnd(2) == 0 { ("i64", 64) } else { ("i32", 32) };
        let (test, on_true, step) = match rnd(6) {
            0 => ("ne v5, v2", true, 1i64),
            1 => ("eq v5, v2", false, 1),
            2 => ("ult v5, v2", true, 1),
            3 => ("uge v5, v2", false, 1),
            4 => ("ne v5, v2", true, -1),
            _ => ("ugt v2, v5", true, if rnd(3) == 0 { 2 } else { 1 }),
        };
        let header = if on_true { "brif v6, block2, block5" } else { "brif v6, block5, block2" };
        let index = |v: &str, off: i64, r: u64| match r {
            0 => format!("  {v} = iadd v5, vo\n").replace("vo", &format!("{v}k")),
            1 => format!("  {v} = isub v5, vo\n").replace("vo", &format!("{v}k")),
            2 => format!("  {v} = iadd vo, v5\n").replace("vo", &format!("{v}k")),
            _ => format!("  {v}s = iadd v5, v5\n  {v} = iadd {v}s, {v}k\n"),
        }
        .replace(&format!("{v}k"), &format!("v{}", 40 + off + 2))
            + "";
        let consts: String = (-2..=2).map(|o| format!("  v{} = iconst.{ty} {o}\n", 40 + o + 2)).collect();
        let check = |x: &str, len: &str, fail: &str, next: &str, r: u64| match r {
            0 => format!("  vc = icmp ult {x}, {len}\n  brif vc, {next}, {fail}\n"),
            1 => format!("  vc = icmp ugt {len}, {x}\n  brif vc, {next}, {fail}\n"),
            2 => format!("  vc = icmp uge {x}, {len}\n  brif vc, {fail}, {next}\n"),
            _ => format!("  vc = icmp ule {len}, {x}\n  brif vc, {fail}, {next}\n"),
        };
        let (o1, o2) = (rnd(5) as i64 - 2, rnd(5) as i64 - 2);
        let r1 = if rnd(8) == 0 { 3 } else { rnd(3) };
        let r2 = if rnd(8) == 0 { 3 } else { rnd(3) };
        let kernel = format!(
            "decl @panic_bounds({ty}, {ty}) import cold noreturn\nfunc @k(i64, {ty}, {ty}, {ty}, {ty}) -> {ty} export {{\nblock0(v0: i64, v1: {ty}, v2: {ty}, v3: {ty}, v4: {ty}):\n{consts}  jump block1(v1)\nblock1(v5: {ty}):\n  v6 = icmp {test}\n  {header}\nblock2:\n{}{}block3:\n{}{}block4:\n  v13 = load.{ty} v0\n  v14 = iadd v13, v8\n  v15 = iadd v14, v11\n  store v15, v0\n  v17 = iconst.{ty} {step}\n  v18 = iadd v5, v17\n  jump block1(v18)\nblock5:\n  v19 = load.{ty} v0\n  return v19\nblock6: cold\n  call @panic_bounds(v8, v3)\n  trap 1\nblock7: cold\n  call @panic_bounds(v11, v4)\n  trap 1\n}}\n",
            index("v8", o1, r1),
            check("v8", "v3", "block6", "block3", rnd(4)).replace("vc", "v9"),
            index("v11", o2, r2),
            check("v11", "v4", "block7", "block4", rnd(4)).replace("vc", "v12"),
        );
        let main = format!(
            "func @main(i64, i64, i64, i64) -> {ty} export {{\n  ss0 = slot 8 align 8\nblock0(v0: i64, v1: i64, v2: i64, v3: i64):\n  v4 = stack_addr ss0\n  v5 = iconst.i64 0\n  store v5, v4\n  v6 = trunc.{ty} v0\n  v7 = trunc.{ty} v1\n  v8 = trunc.{ty} v2\n  v9 = trunc.{ty} v3\n  v10 = call @k(v4, v6, v7, v8, v9)\n  return v10\n}}\n"
        )
        .replace(&format!("trunc.{ty} v0\n"), if ty == "i64" { "iadd v0, v5\n" } else { "trunc.i32 v0\n" })
        .replace(&format!("trunc.{ty} v1\n"), if ty == "i64" { "iadd v1, v5\n" } else { "trunc.i32 v1\n" })
        .replace(&format!("trunc.{ty} v2\n"), if ty == "i64" { "iadd v2, v5\n" } else { "trunc.i32 v2\n" })
        .replace(&format!("trunc.{ty} v3\n"), if ty == "i64" { "iadd v3, v5\n" } else { "trunc.i32 v3\n" });
        let src = format!("{kernel}{main}");
        let wrap = |v: i64| if bits == 32 { v as u32 as u64 } else { v as u64 };
        let runs: Vec<(&str, Vec<Val>)> = (0..10)
            .map(|_| {
                let s = if rnd(4) == 0 { wrap(-(rnd(4) as i64)) } else { rnd(8) };
                let e = if step == -1 { s.wrapping_sub(rnd(8)) & wrap(-1) } else if rnd(6) == 0 { rnd(4) } else { s.wrapping_add(rnd(10)) & wrap(-1) };
                let (a, b) = (rnd(14), rnd(14));
                ("main", vec![Val::i64(s as i64), Val::i64(e as i64), Val::i64(a as i64), Val::i64(b as i64)])
            })
            .collect();
        let before = text(&parse(&src), "k");
        let m = passes_at(&src, &["range_version"], OptLevel::O3);
        check_runs(&src, &m, &runs);
        versioned += usize::from(text(&m, "k") != before);
        if seed % 3 == 0 {
            opt(&src, OptLevel::O3, &runs);
        }
    }
    // The shapes qualify often enough to test something.
    assert!(carried > n / 8, "carry_store changed {carried} of {n}");
    assert!(versioned > n / 5, "range_version changed {versioned} of {n}");
}
