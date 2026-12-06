//! Differential tests: run generated programs through the interpreter before
//! and after optimization and compare everything observable.

use forge_interp::progen::{self, GenConfig};
use forge_interp::{Outcome, check_refines, run_outcome};
use forge_ir::verify::{verify_function, verify_module};
use forge_ir::*;

use crate::*;

const STEPS: u64 = 2_000_000;

pub(crate) fn outcomes(m: &Module, cases: &[(FuncId, Vec<forge_interp::Val>)]) -> Vec<Outcome> {
    cases.iter().map(|(f, a)| run_outcome(m, *f, a, STEPS)).collect()
}

pub(crate) fn compare(
    what: &str,
    seed: u64,
    orig: &Module,
    new: &Module,
    cases: &[(FuncId, Vec<forge_interp::Val>)],
    base: &[Outcome],
) {
    if let Err(e) = verify_module(new) {
        panic!("seed {seed} {what}: verifier: {e}\n--- before:\n{orig}\n--- after:\n{new}");
    }
    for ((f, args), o) in cases.iter().zip(base) {
        if new.body(*f).is_none() {
            continue;
        }
        let n = run_outcome(new, *f, args, STEPS * 4);
        if let Err(e) = check_refines(o, &n) {
            panic!(
                "seed {seed} {what}: miscompile calling {} with {args:?}: {e}\n--- before:\n{orig}\n--- after:\n{new}",
                orig.decls.func(*f).name
            );
        }
    }
}

/// Applies `passes` to every function of a clone of `m`, verifying after each.
pub(crate) fn apply_passes(seed: u64, m: &Module, passes: &[&str], level: OptLevel) -> Module {
    let mut out = m.clone();
    let decls = out.decls.clone();
    let cx = PassCtx { decls: &decls, level, attrs: None };
    for body in out.bodies.iter_mut().flatten() {
        for p in passes {
            run_pass(p, body, &cx);
            if let Some((b, i, v)) = crate::util::find_aliased_operand(body) {
                let (data, to) = (body.inst(i), body.resolve(v));
                panic!("seed {seed}: pass {p} (in {passes:?}) left aliased operand {v} (now {to}) in {i} ({b}): {data:?}\n{body}");
            }
            if let Err(e) = verify_function(body, Some(&decls)) {
                panic!("seed {seed}: pass {p} (in {passes:?}) produced invalid IR: {e}\n{}", print::function_to_string(body, Some(&decls)));
            }
        }
    }
    out
}

fn gen_cfg(seed: u64) -> GenConfig {
    let mut c = GenConfig::default();
    match seed % 4 {
        0 => {}
        1 => {
            c.funcs = 5;
            c.stmts = 16;
        }
        2 => {
            c.floats = false;
            c.wide = false;
            c.stmts = 40;
        }
        _ => {
            c.funcs = 2;
            c.max_nest = 4;
            c.stmts = 30;
        }
    }
    c
}

fn fuzz_passes(seeds: std::ops::Range<u64>, sequences: &[&[&str]]) {
    for seed in seeds {
        let p = progen::generate(seed, &gen_cfg(seed));
        let base = outcomes(&p.module, &p.cases);
        for seq in sequences {
            let new = apply_passes(seed, &p.module, seq, OptLevel::O2);
            compare(&format!("{seq:?}"), seed, &p.module, &new, &p.cases, &base);
        }
    }
}

fn fuzz_levels(seeds: std::ops::Range<u64>) {
    for seed in seeds {
        let p = progen::generate(seed, &gen_cfg(seed));
        let base = outcomes(&p.module, &p.cases);
        for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
            let mut m = p.module.clone();
            optimize_module(&mut m, level);
            compare(&format!("{level:?}"), seed, &p.module, &m, &p.cases, &base);
        }
    }
}

#[test]
fn fuzz_each_pass() {
    let seqs: Vec<Vec<&str>> = PASSES.iter().map(|p| vec![p.name]).collect();
    let seqs: Vec<&[&str]> = seqs.iter().map(|v| v.as_slice()).collect();
    fuzz_passes(0..150, &seqs);
}

#[test]
fn fuzz_pass_pairs() {
    let seqs: &[&[&str]] = &[
        &["sroa", "instcombine", "dce"],
        &["sroa", "cse", "dse", "dce"],
        &["instcombine", "cse", "licm", "dce", "cfg_simplify"],
        &["cfg_simplify", "ifconv", "cfg_simplify"],
        &["sroa", "instcombine", "cse", "unroll", "cfg_simplify", "instcombine", "dce"],
    ];
    fuzz_passes(1000..1100, seqs);
}

#[test]
fn fuzz_pipeline_levels() {
    fuzz_levels(2000..2150);
}

#[test]
#[ignore]
fn fuzz_long() {
    let n: u64 = std::env::var("FORGE_FUZZ_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(5000);
    let start: u64 = std::env::var("FORGE_FUZZ_START").ok().and_then(|s| s.parse().ok()).unwrap_or(100_000);
    let seqs: Vec<Vec<&str>> = PASSES.iter().map(|p| vec![p.name]).collect();
    let seqs: Vec<&[&str]> = seqs.iter().map(|v| v.as_slice()).collect();
    fuzz_passes(start..start + n, &seqs);
    fuzz_levels(start..start + n);
}

/// Random pass sequences: each pass on what other passes leave, in orders
/// the pipelines do not use (`FORGE_FUZZ_SEEDS` programs from
/// `FORGE_FUZZ_START`, four sequences of 3 to 7 passes each; or the one
/// sequence `FORGE_FUZZ_SEQ=cse,licm,cse`, to run a failure again).
#[test]
#[ignore]
fn fuzz_sequences_long() {
    let n: u64 = std::env::var("FORGE_FUZZ_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(5000);
    let start: u64 = std::env::var("FORGE_FUZZ_START").ok().and_then(|s| s.parse().ok()).unwrap_or(100_000);
    for seed in start..start + n {
        let p = progen::generate(seed, &gen_cfg(seed));
        let base = outcomes(&p.module, &p.cases);
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let fixed = std::env::var("FORGE_FUZZ_SEQ").ok();
        for _ in 0..if fixed.is_some() { 1 } else { 4 } {
            let len = 3 + next() % 5;
            let seq: Vec<&str> = match &fixed {
                Some(list) => list.split(',').collect(),
                None => (0..len).map(|_| PASSES[(next() % PASSES.len() as u64) as usize].name).collect(),
            };
            let new = apply_passes(seed, &p.module, &seq, OptLevel::O2);
            compare(&format!("{seq:?}"), seed, &p.module, &new, &p.cases, &base);
        }
    }
}

/// The constant folder leaves the NaNs that depend on the target to run
/// time: an invalid operation's (sign clear on AArch64, set on x86) and the
/// choice between two different NaN operands.
#[test]
fn fold_leaves_target_nans() {
    use crate::fold;
    use forge_ir::{BinaryOp, Type, UnaryOp};
    let b64 = |x: f64| x.to_bits() as u128;
    let b32 = |x: f32| x.to_bits() as u128;
    let (inf, nan1, nan2) = (b64(f64::INFINITY), 0x7ff8_0000_0000_0001u128, 0xfff8_0000_0000_0002u128);
    assert_eq!(fold::binary(BinaryOp::Fdiv, Type::F64, inf, inf), None);
    assert_eq!(fold::binary(BinaryOp::Fsub, Type::F64, inf, inf), None);
    assert_eq!(fold::binary(BinaryOp::Fmul, Type::F32, b32(f32::INFINITY), b32(0.0)), None);
    assert_eq!(fold::binary(BinaryOp::Fadd, Type::F64, inf, b64(f64::NEG_INFINITY)), None);
    assert_eq!(fold::binary(BinaryOp::Fdiv, Type::F32, b32(0.0), b32(0.0)), None);
    assert_eq!(fold::binary(BinaryOp::Fadd, Type::F64, nan1, nan2), None);
    assert_eq!(fold::unary(UnaryOp::Sqrt, Type::F64, Type::F64, b64(-1.0)), None);
    assert_eq!(fold::unary(UnaryOp::Sqrt, Type::F32, Type::F32, b32(-4.0)), None);
    // Everything else still folds: ordinary results, infinities, and a NaN
    // that an operand brought.
    assert_eq!(fold::binary(BinaryOp::Fadd, Type::F64, b64(1.0), b64(2.0)), Some(b64(3.0)));
    assert_eq!(fold::binary(BinaryOp::Fdiv, Type::F64, b64(1.0), b64(0.0)), Some(inf));
    assert_eq!(fold::binary(BinaryOp::Fmul, Type::F64, nan1, b64(2.0)), Some(nan1));
    assert_eq!(fold::binary(BinaryOp::Fsub, Type::F64, b64(2.0), nan2), Some(nan2));
    assert_eq!(fold::binary(BinaryOp::Fadd, Type::F64, nan1, nan1), Some(nan1));
    assert_eq!(fold::unary(UnaryOp::Sqrt, Type::F64, Type::F64, b64(4.0)), Some(b64(2.0)));
    assert_eq!(fold::unary(UnaryOp::Sqrt, Type::F64, Type::F64, nan2), Some(nan2));
    assert_eq!(fold::binary(BinaryOp::Fcopysign, Type::F64, inf, nan2), Some(b64(f64::NEG_INFINITY)));
}

#[test]
fn size_levels_leave_out_the_code_duplicating_passes() {
    for level in [OptLevel::O2, OptLevel::O3] {
        for names in [crate::pipeline_early(level), crate::pipeline_late(level)] {
            assert_eq!(crate::pipeline_sized(names, 0), names);
            let small = crate::pipeline_sized(names, 2);
            assert!(small.iter().all(|n| !crate::SIZE_SKIPPED.contains(n)), "{small:?}");
            assert_eq!(small.len() + names.iter().filter(|n| crate::SIZE_SKIPPED.contains(n)).count(), names.len());
        }
    }
    // Each one is in a pipeline (a renamed pass would silently stay).
    for skipped in crate::SIZE_SKIPPED {
        assert!(crate::pipeline(OptLevel::O2).contains(skipped), "{skipped}");
    }
}

#[test]
fn o1_pipeline_runs_licm_dse_memcpyopt_and_skips_expensive_passes() {
    use forge_ir::parse::parse_module;

    let o1_all = crate::pipeline(OptLevel::O1);
    for required in ["ro_args", "memcpyopt", "dse", "licm", "ifconv", "loop_idiom", "rotate", "promote", "slice_cmp", "small_copy"] {
        assert!(o1_all.contains(&required), "expected `{required}` in O1 pipeline: {o1_all:?}");
    }
    for excluded in ["unroll", "runroll", "loop_vectorize", "slp", "peel", "tagsplit", "branch_dup", "heap2stack", "heapfwd", "fsched"] {
        assert!(!o1_all.contains(&excluded), "expensive pass `{excluded}` must stay out of O1: {o1_all:?}");
    }

    // 1. LICM at O1 hoists a loop-invariant multiplication out of the loop body.
    let licm_src = r#"
func @hoist_mul(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero, n)
block1(acc: i64, i: i64):
  inv = imul a, b
  acc2 = iadd acc, inv
  i2 = isub i, one
  cond = icmp sgt i2, zero
  brif cond, block1(acc2, i2), block2(acc2)
block2(res: i64):
  return res
}
"#;
    let orig = parse_module(licm_src).unwrap();
    let mut opt = orig.clone();
    optimize_module(&mut opt, OptLevel::O1);
    verify_module(&opt).unwrap();
    let f = opt.body(opt.decls.func_by_name("hoist_mul").unwrap()).unwrap();
    let entry = f.entry_block().unwrap();
    let mul_in_entry = f.block_insts(entry).iter().any(|&i| {
        matches!(f.inst(i), InstData::Binary { op: BinaryOp::Imul, .. })
    });
    assert!(mul_in_entry, "expected O1 LICM to hoist imul into entry:\n{}", print::function_to_string(f, Some(&opt.decls)));
    let args = [forge_interp::Val::u64(7), forge_interp::Val::u64(9), forge_interp::Val::u64(5)];
    let before = run_outcome(&orig, orig.decls.func_by_name("hoist_mul").unwrap(), &args, STEPS);
    let after = run_outcome(&opt, opt.decls.func_by_name("hoist_mul").unwrap(), &args, STEPS);
    check_refines(&before, &after).unwrap();

    // 2. DSE at O1 eliminates a dead overwritten store to an out pointer.
    let dse_src = r#"
func @dead_store(i64, i64, i64) export {
block0(p: i64, x: i64, y: i64):
  store x, p
  store y, p
  return
}
"#;
    let orig = parse_module(dse_src).unwrap();
    let mut opt = orig.clone();
    optimize_module(&mut opt, OptLevel::O1);
    verify_module(&opt).unwrap();
    let f = opt.body(opt.decls.func_by_name("dead_store").unwrap()).unwrap();
    let stores = f.layout_insts().filter(|(_, i)| matches!(f.inst(*i), InstData::Store { .. })).count();
    assert_eq!(stores, 1, "expected O1 DSE to remove overwritten store:\n{}", print::function_to_string(f, Some(&opt.decls)));

    // 3. Memcpyopt at O1 eliminates a redundant intermediate stack-slot copy.
    let memcpy_src = r#"
func @redundant_copy(i64, i64) export {
  ss0 = slot 32 align 8
block0(src: i64, dst: i64):
  p = stack_addr ss0
  len = iconst.i64 32
  memcpy p, src, len
  memcpy dst, p, len
  return
}
"#;
    let orig = parse_module(memcpy_src).unwrap();
    let mut opt = orig.clone();
    optimize_module(&mut opt, OptLevel::O1);
    verify_module(&opt).unwrap();
    let f = opt.body(opt.decls.func_by_name("redundant_copy").unwrap()).unwrap();
    let memops = f.layout_insts().filter(|(_, i)| matches!(f.inst(*i), InstData::MemOp { .. })).count();
    let uses_slot = f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::StackAddr { .. }));
    assert!(!uses_slot && memops <= 1, "expected O1 memcpyopt to forward copy past stack slot:\n{}", print::function_to_string(f, Some(&opt.decls)));
}

#[test]
fn o1_inlines_devirtualized_closure_calls_in_loops_and_single_site_helpers() {
    use forge_ir::parse::parse_module;

    // A helper inlined into a caller exposes a closure's function pointer
    // inside a loop; early opt devirtualizes the call_indirect and
    // `inline_late_calls` inlines the closure body at O1 (cost ~26 > TINY_MAX
    // and > O1_THRESHOLD, <= O1_HINT_THRESHOLD in loop).
    let mut step_body = String::new();
    let mut cur = "acc".to_string();
    for k in 1..=12 {
        step_body.push_str(&format!("  t{k} = imul {cur}, x\n  u{k} = bxor t{k}, x\n"));
        cur = format!("u{k}");
    }
    let closure_src = format!(
        r#"
func @closure_step(i64, i64) -> i64 local {{
block0(acc: i64, x: i64):
{step_body}  return {cur}
}}
func @fold_loop(i64, i64, i64) -> i64 local inlinehint {{
  sig0 = (i64, i64) -> i64
block0(init: i64, n: i64, cb: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(init, n)
block1(acc: i64, i: i64):
  acc2 = call_indirect sig0, cb(acc, i)
  i2 = isub i, one
  cond = icmp sgt i2, zero
  brif cond, block1(acc2, i2), block2(acc2)
block2(res: i64):
  return res
}}
func @driver(i64, i64) -> i64 export {{
block0(init: i64, n: i64):
  cb = symbol_addr @closure_step
  r = call @fold_loop(init, n, cb)
  return r
}}
"#
    );
    let orig = parse_module(&closure_src).unwrap();
    let mut opt = orig.clone();
    optimize_module(&mut opt, OptLevel::O1);
    verify_module(&opt).unwrap();
    let driver = opt.body(opt.decls.func_by_name("driver").unwrap()).unwrap();
    let has_any_call = driver.layout_insts().any(|(_, i)| {
        matches!(driver.inst(i), InstData::Call { .. } | InstData::CallIndirect { .. })
    });
    assert!(
        !has_any_call,
        "expected O1 to inline fold_loop, devirtualize, and late-inline @closure_step:\n{}",
        print::function_to_string(driver, Some(&opt.decls))
    );
    let args = [forge_interp::Val::u64(3), forge_interp::Val::u64(6)];
    let before = run_outcome(&orig, orig.decls.func_by_name("driver").unwrap(), &args, STEPS);
    let after = run_outcome(&opt, opt.decls.func_by_name("driver").unwrap(), &args, STEPS);
    check_refines(&before, &after).unwrap();

    // A single-site local helper of medium size (~120 cost, well above the old
    // O1 cap of 40 and below the new cap of 250) is inlined at O1.
    let mut body = String::new();
    let mut prev = "x".to_string();
    for k in 1..=60 {
        body.push_str(&format!("  v{k} = imul {prev}, y\n  w{k} = iadd v{k}, {prev}\n"));
        prev = format!("w{k}");
    }
    let single_site_src = format!(
        r#"
func @single_helper(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{body}  return {prev}
}}
func @entry(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  r = call @single_helper(x, y)
  return r
}}
"#
    );
    let orig = parse_module(&single_site_src).unwrap();
    let mut opt = orig.clone();
    optimize_module(&mut opt, OptLevel::O1);
    verify_module(&opt).unwrap();
    let entry = opt.body(opt.decls.func_by_name("entry").unwrap()).unwrap();
    let still_calls = entry.layout_insts().any(|(_, i)| matches!(entry.inst(i), InstData::Call { .. }));
    assert!(!still_calls, "expected O1 to inline single-site helper (~120 cost <= 250):\n{}", print::function_to_string(entry, Some(&opt.decls)));
    let args = [forge_interp::Val::u64(5), forge_interp::Val::u64(3)];
    let before = run_outcome(&orig, orig.decls.func_by_name("entry").unwrap(), &args, STEPS);
    let after = run_outcome(&opt, opt.decls.func_by_name("entry").unwrap(), &args, STEPS);
    check_refines(&before, &after).unwrap();
}

#[test]
fn o1_late_inlining_respects_caller_size_cap_and_hint_threshold() {
    use forge_ir::parse::parse_module;

    // 1. An `inlinehint` closure of ~90 cost (> 68 = O1_HINT_THRESHOLD * 1.25)
    //    must NOT be late-inlined at O1 (avoiding double-multiplying by `hint`).
    let mut big_body = String::new();
    let mut prev = "x".to_string();
    for k in 1..=45 {
        big_body.push_str(&format!("  a{k} = imul {prev}, y\n  b{k} = iadd a{k}, {prev}\n"));
        prev = format!("b{k}");
    }
    let big_src = format!(
        r#"
func @big_closure(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
{big_body}  return {prev}
}}
func @fold_loop(i64, i64, i64) -> i64 local inlinehint {{
  sig0 = (i64, i64) -> i64
block0(cb: i64, init: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(init, n)
block1(acc: i64, i: i64):
  acc2 = call_indirect sig0, cb(acc, i)
  i2 = isub i, one
  cond = icmp sgt i2, zero
  brif cond, block1(acc2, i2), block2(acc2)
block2(res: i64):
  return res
}}
func @driver(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  fp = symbol_addr @big_closure
  r1 = call @fold_loop(fp, x, n)
  r2 = call @fold_loop(fp, r1, n)
  return r2
}}
"#
    );
    let mut m = parse_module(&big_src).unwrap();
    optimize_module(&mut m, OptLevel::O1);
    verify_module(&m).unwrap();
    let driver = m.body(m.decls.func_by_name("driver").unwrap()).unwrap();
    let calls_big = driver.layout_insts().any(|(_, i)| {
        matches!(driver.inst(i), InstData::Call { callee, .. } if m.decls.func(*callee).name == "big_closure")
    });
    assert!(calls_big, "expected O1 late inliner to keep ~90-cost inlinehint closure out of line");

    // 2. A caller with many devirtualized sites sharing an eligible ~45-cost
    //    `inlinehint` closure must stay bounded by `O1_MAX_CALLER_SIZE` (8_000).
    let mut med_body = String::new();
    let mut mprev = "x".to_string();
    for k in 1..=22 {
        med_body.push_str(&format!("  a{k} = imul {mprev}, y\n  b{k} = iadd a{k}, {mprev}\n"));
        mprev = format!("b{k}");
    }
    let mut calls = String::new();
    let mut acc = "x".to_string();
    for k in 1..=350 {
        calls.push_str(&format!("  r{k} = call @fold_loop(fp, {acc}, n)\n"));
        acc = format!("r{k}");
    }
    let cap_src = format!(
        r#"
func @med_closure(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
{med_body}  return {mprev}
}}
func @fold_loop(i64, i64, i64) -> i64 local inlinehint {{
  sig0 = (i64, i64) -> i64
block0(cb: i64, init: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(init, n)
block1(acc: i64, i: i64):
  acc2 = call_indirect sig0, cb(acc, i)
  i2 = isub i, one
  cond = icmp sgt i2, zero
  brif cond, block1(acc2, i2), block2(acc2)
block2(res: i64):
  return res
}}
func @wide_driver(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  fp = symbol_addr @med_closure
{calls}  return {acc}
}}
"#
    );
    let mut m = parse_module(&cap_src).unwrap();
    optimize_module(&mut m, OptLevel::O1);
    verify_module(&m).unwrap();
    let wide = m.body(m.decls.func_by_name("wide_driver").unwrap()).unwrap();
    let inst_count = wide.layout_insts().count();
    assert!(
        inst_count <= 9_500,
        "expected O1 late inlining to cap wide_driver near O1_MAX_CALLER_SIZE (8_000), got {inst_count} insts"
    );
}
