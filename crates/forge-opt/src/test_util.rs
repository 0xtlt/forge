//! Shared test helpers for `forge-opt` unit and integration tests.
#![allow(dead_code)]

use forge_interp::{Interpreter, Val, check_refines, run_outcome};
use forge_ir::parse::parse_module;
use forge_ir::print::function_to_string;
use forge_ir::verify::{verify_function, verify_module};
use forge_ir::{FuncId, Function, Module};

use crate::{InlinePolicy, OptLevel, PassCtx, optimize_function, optimize_module, optimize_module_hooked_for_target, run_pass, run_passes};

/// Parses and verifies a Forge IR module.
pub(crate) fn parse(src: &str) -> Module {
    let m = parse_module(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
    verify_module(&m).unwrap_or_else(|e| panic!("input invalid: {e}\n{m}"));
    m
}

/// Parses, runs `optimize_module` at `level`, and verifies.
pub(crate) fn opt(src: &str, level: OptLevel) -> Module {
    let mut m = parse(src);
    optimize_module(&mut m, level);
    verify_module(&m).unwrap_or_else(|e| panic!("opt {level:?} invalid: {e}\n{m}"));
    m
}

/// Parses, runs `optimize_module_hooked_for_target` at `level` for `triple`, and verifies.
pub(crate) fn opt_target(src: &str, level: OptLevel, triple: &str) -> Module {
    let mut m = parse(src);
    optimize_module_hooked_for_target(&mut m, level, None, triple, InlinePolicy::Default);
    verify_module(&m).unwrap_or_else(|e| panic!("opt {level:?} ({triple}) invalid: {e}\n{m}"));
    m
}

/// Parses, runs `optimize_function` on every defined function at `level`, and verifies.
pub(crate) fn opt_funcs(src: &str, level: OptLevel) -> Module {
    let mut m = parse(src);
    let decls = m.decls.clone();
    for b in m.bodies.iter_mut().flatten() {
        optimize_function(b, &decls, level);
        verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("opt_func invalid: {e}\n{b}"));
    }
    m
}

/// Runs a single named pass on every defined function in `src`. Returns `(orig, opt, any_changed)`.
pub(crate) fn run_pass_all(src: &str, pass: &str, level: OptLevel) -> (Module, Module, bool) {
    let orig = parse(src);
    let mut m = orig.clone();
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level, attrs: None };
    let mut changed = false;
    for b in m.bodies.iter_mut().flatten() {
        changed |= run_pass(pass, b, &cx);
    }
    verify_module(&m).unwrap_or_else(|e| panic!("{pass} invalid: {e}\n{m}"));
    (orig, m, changed)
}

/// Runs a single named pass on function `name` in `src`. Returns `(orig, opt, changed)`.
pub(crate) fn run_pass_fn(src: &str, name: &str, pass: &str, level: OptLevel) -> (Module, Module, bool) {
    let orig = parse(src);
    let mut m = orig.clone();
    let id = m.decls.func_by_name(name).unwrap_or_else(|| panic!("no func @{name}"));
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level, attrs: None };
    let changed = run_pass(pass, m.bodies[id.index()].as_mut().unwrap(), &cx);
    verify_module(&m).unwrap_or_else(|e| panic!("{pass} on @{name} invalid: {e}\n{m}"));
    (orig, m, changed)
}

/// Runs a sequence of named passes on function `name` in `src`.
pub(crate) fn run_passes_fn(src: &str, name: &str, passes: &[&str], level: OptLevel) -> (Module, Module) {
    let orig = parse(src);
    let mut m = orig.clone();
    let id = m.decls.func_by_name(name).unwrap_or_else(|| panic!("no func @{name}"));
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level, attrs: None };
    run_passes(passes, m.bodies[id.index()].as_mut().unwrap(), &cx);
    verify_module(&m).unwrap_or_else(|e| panic!("{passes:?} on @{name} invalid: {e}\n{m}"));
    (orig, m)
}

/// Printed IR of function `name` in `m`.
pub(crate) fn text(m: &Module, name: &str) -> String {
    let id = m.decls.func_by_name(name).unwrap_or_else(|| panic!("no func @{name}"));
    function_to_string(m.body(id).unwrap(), Some(&m.decls))
}

/// Borrows the body of function `name` in `m`.
pub(crate) fn body<'a>(m: &'a Module, name: &str) -> &'a Function {
    let id = m.decls.func_by_name(name).unwrap_or_else(|| panic!("no func @{name}"));
    m.body(id).unwrap()
}

/// Counts occurrences of substring `pat` in `ir`.
pub(crate) fn count_ops(ir: &str, pat: &str) -> usize {
    ir.matches(pat).count()
}

/// Differential interpreter check of `func` on `before` vs `after` across `cases`.
pub(crate) fn interp_check(before: &Module, after: &Module, func: &str, cases: &[Vec<Val>]) {
    let f1 = before.decls.func_by_name(func).unwrap_or_else(|| panic!("no func @{func}"));
    let f2 = after.decls.func_by_name(func).unwrap_or_else(|| panic!("no func @{func}"));
    for args in cases {
        let a = run_outcome(before, f1, args, 500_000);
        let b = run_outcome(after, f2, args, 500_000);
        check_refines(&a, &b).unwrap_or_else(|e| panic!("@{func}({args:?}): {e}\n--- after ---\n{}", text(after, func)));
    }
}

/// Shorthand for `interp_check` with `i64` arguments.
pub(crate) fn interp_check_i64(before: &Module, after: &Module, func: &str, cases: &[&[i64]]) {
    let vals: Vec<Vec<Val>> = cases.iter().map(|c| c.iter().map(|&x| Val::i64(x)).collect()).collect();
    interp_check(before, after, func, &vals);
}

/// Deterministic pseudo-random byte buffer (covering 0, 0x7f, 0x80, 0xff and varied patterns).
pub(crate) fn fill_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let b = match i % 19 {
            0 => 0x00,
            1 => 0xff,
            2 => 0x80,
            3 => 0x7f,
            _ => (s >> 24) as u8,
        };
        out.push(b);
    }
    out
}

/// Runs a memory kernel `@func` directly in `forge_interp` without a hand-written IR `@drive` loop.
///
/// Allocates one heap buffer per entry in `bufs` (each initialized to the given byte slice),
/// builds arguments via `make_args(&ptrs)`, executes `before` and `after`, and asserts that
/// return values, call logs, and final buffer contents match bit-for-bit.
pub(crate) fn check_buf_kernel(
    before: &Module,
    after: &Module,
    func: &str,
    bufs: &[&[u8]],
    make_args: impl Fn(&[u64]) -> Vec<Val>,
) {
    let run_one = |m: &Module| -> (Result<Vec<Val>, forge_interp::Trap>, Vec<forge_interp::LogEntry>, Vec<Vec<u8>>) {
        let mut it = Interpreter::new(m);
        it.step_limit = 500_000;
        let mut ptrs = Vec::with_capacity(bufs.len());
        for &init in bufs {
            let p = it.mem.malloc(init.len().max(1) as u64).unwrap();
            if !init.is_empty() {
                it.mem.slice_mut(p, init.len() as u64).unwrap().copy_from_slice(init);
            }
            ptrs.push(p);
        }
        let args = make_args(&ptrs);
        let fid: FuncId = m.decls.func_by_name(func).unwrap_or_else(|| panic!("no func @{func}"));
        let res = it.call(fid, &args);
        let finals = ptrs
            .iter()
            .zip(bufs)
            .map(|(&p, init)| if init.is_empty() { Vec::new() } else { it.mem.slice(p, init.len() as u64).unwrap().to_vec() })
            .collect();
        (res, it.log, finals)
    };
    let (r0, l0, m0) = run_one(before);
    if let Err(t) = &r0
        && (t.is_ub() || matches!(t, forge_interp::Trap::StepLimit | forge_interp::Trap::StackOverflow))
    {
        return;
    }
    let (r1, l1, m1) = run_one(after);
    assert_eq!(r0, r1, "@{func}: return value differs\n{}", text(after, func));
    assert_eq!(l0, l1, "@{func}: call log differs\n{}", text(after, func));
    assert_eq!(m0, m1, "@{func}: buffer memory differs\n{}", text(after, func));
}

/// Runs a kernel operating on slices inside one shared buffer (for overlapping-pointer tests).
pub(crate) fn check_shared_buf_kernel(
    before: &Module,
    after: &Module,
    func: &str,
    init: &[u8],
    make_args: impl Fn(u64) -> Vec<Val>,
) {
    check_buf_kernel(before, after, func, &[init], |ptrs| make_args(ptrs[0]));
}
