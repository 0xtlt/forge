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
