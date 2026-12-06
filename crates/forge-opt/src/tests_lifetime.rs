//! Passes that forward memory or drop stores keep the lifetime-marker contract: a slot's contents do not survive its markers.

use forge_interp::{Interpreter, Val};
use forge_ir::parse::parse_module;
use forge_ir::verify::verify_module;

use crate::*;

fn parse(src: &str) -> Module {
    let m = parse_module(src).unwrap_or_else(|e| panic!("parse: {e}\n{src}"));
    verify_module(&m).unwrap_or_else(|e| panic!("input does not verify: {e}"));
    m
}

/// `list` on every function of `src`, then `@f()`'s result.
fn after_passes(src: &str, list: &[&str]) -> (Module, Vec<Val>) {
    let mut m = parse(src);
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level: OptLevel::O3, attrs: None };
    for b in m.bodies.iter_mut().flatten() {
        for p in list {
            run_pass(p, b, &cx);
            forge_ir::verify::verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("{p}: {e}\n{b}"));
        }
    }
    let out = result(&m);
    (m, out)
}

fn after_o3(src: &str) -> (Module, Vec<Val>) {
    let mut m = parse(src);
    optimize_module(&mut m, OptLevel::O3);
    verify_module(&m).unwrap_or_else(|e| panic!("O3 output does not verify: {e}\n{m}"));
    let out = result(&m);
    (m, out)
}

fn result(m: &Module) -> Vec<Val> {
    let id = m.decls.func_by_name("f").unwrap();
    let mut it = Interpreter::new(m);
    it.step_limit = 1_000_000;
    it.register_host("__rust_alloc", |mem, args| Ok(vec![Val::u64(mem.malloc(args[0].as_u64())?)]));
    it.register_host("__rust_dealloc", |_, _| Ok(vec![]));
    it.call(id, &[]).unwrap_or_else(|e| panic!("{e:?}\n{m}"))
}

fn check(src: &str, list: &[&str], want: i64) {
    assert_eq!(result(&parse(src)), vec![Val::i64(want)], "unoptimized");
    let (m, got) = after_passes(src, list);
    assert_eq!(got, vec![Val::i64(want)], "after {list:?}:\n{m}");
}

/// `ss2` lives only in the gap of `ss0`'s lifetimes, so coloring may give it `ss0`'s storage.
const GAP: &str = r#"
  lifetime_start ss2
  c = stack_addr ss2
  thirty = iconst.i64 30
  store thirty, c
  store thirty, c+8
  w = load.i64 c
  lifetime_end ss2"#;

/// [`GAP`] through `@clobber`, which writes 30 through its argument: no pass sees through it.
const GAP_CALL: &str = r#"
  lifetime_start ss2
  c = stack_addr ss2
  thirty = iconst.i64 30
  call @clobber(c, thirty)
  lifetime_end ss2"#;

const CLOBBER: &str = r#"
func @clobber(ptr, i64) local noinline {
block0(p: ptr, v: i64):
  store v, p
  store v, p+8
  return
}"#;

/// `memcpy b, a` then `load b`, with `a`'s lifetime ended and restarted in between.
fn copy_forward_src(gap: &str) -> String {
    // 4 KiB: no pass expands the copies into loads and stores.
    format!(
        r#"{CLOBBER}
data @out local data align 8 zero 4096
func @put(ptr, i64) local noinline {{
block0(p: ptr, v: i64):
  zero = iconst.i8 0
  len = iconst.i64 4096
  memset p, zero, len
  store v, p
  return
}}
func @f() -> i64 export {{
  ss0 = slot 4096 align 8
  ss1 = slot 4096 align 8
  ss2 = slot 4096 align 8
block0:
  lifetime_start ss0
  a = stack_addr ss0
  k = iconst.i64 24
  call @put(a, k)
  lifetime_start ss1
  b = stack_addr ss1
  n = iconst.i64 4096
  memcpy b, a, n
  lifetime_end ss0
{gap}
  lifetime_start ss0
  d = symbol_addr @out
  memcpy d, b, n
  lifetime_end ss1
  lifetime_end ss0
  v = load.i64 d
  return v
}}
"#
    )
}

#[test]
fn memcpyopt_does_not_forward_a_copy_across_its_source_markers() {
    check(&copy_forward_src(GAP), &["memcpyopt", "stack_color"], 24);
}

#[test]
fn o3_does_not_forward_a_copy_across_its_source_markers() {
    let src = copy_forward_src(GAP_CALL);
    assert_eq!(result(&parse(&src)), vec![Val::i64(24)]);
    let (m, got) = after_o3(&src);
    assert_eq!(got, vec![Val::i64(24)], "{m}");
}

#[test]
fn memcpyopt_does_not_forward_an_unknown_source_past_its_slot_end() {
    let src = format!(
        r#"{CLOBBER}
func @ident(ptr) -> ptr local noinline {{
block0(p: ptr):
  return p
}}
func @f() -> i64 export {{
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
  ss2 = slot 16 align 8
block0:
  lifetime_start ss0
  x = stack_addr ss0
  k = iconst.i64 24
  store k, x
  store k, x+8
  p = call @ident(x)
  lifetime_start ss1
  b = stack_addr ss1
  n = iconst.i64 16
  memcpy b, p, n
  lifetime_end ss0
{GAP}
  v = load.i64 b
  lifetime_end ss1
  return v
}}
"#
    );
    check(&src, &["memcpyopt", "stack_color"], 24);
}

#[test]
fn memcpyopt_does_not_build_in_place_from_a_source_past_its_markers() {
    // The copy into temporary ss1 would move down to the copy out of it, past ss0's end and restart.
    let src = format!(
        r#"{CLOBBER}
data @out local data align 8 zero 16
func @f() -> i64 export {{
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
  ss2 = slot 16 align 8
block0:
  lifetime_start ss0
  y = stack_addr ss0
  k = iconst.i64 24
  store k, y
  store k, y+8
  lifetime_start ss1
  s = stack_addr ss1
  n = iconst.i64 16
  memcpy s, y, n
  u = load.i64 y+8
  lifetime_end ss0
{GAP}
  lifetime_start ss0
  d = symbol_addr @out
  memcpy d, s, n
  lifetime_end ss1
  lifetime_end ss0
  v = load.i64 d
  return v
}}
"#
    );
    check(&src, &["memcpyopt", "stack_color"], 24);
}

#[test]
fn heapfwd_does_not_read_a_source_slot_past_its_markers() {
    let src = format!(
        r#"{CLOBBER}
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
func @f() -> i64 export {{
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
  ss2 = slot 16 align 8
block0:
  lifetime_start ss0
  y = stack_addr ss0
  k = iconst.i64 24
  store k, y
  store k, y+8
  n = iconst.i64 16
  one = iconst.i64 1
  h = call @__rust_alloc(n, one)
  brif h, block1, block2
block1:
  memcpy h, y, n
  lifetime_end ss0
{GAP}
  lifetime_start ss0
  v = load.i64 h
  lifetime_end ss0
  call @__rust_dealloc(h, n, one)
  return v
block2:
  trap 1
}}
"#
    );
    let (m, _) = after_passes(&src, &["heapfwd"]);
    assert!(m.to_string().contains("__rust_alloc"), "heapfwd forwarded the copy across ss0's markers:\n{m}");
    check(&src, &["heapfwd", "stack_color"], 24);
}

#[test]
fn dse_keeps_a_store_back_into_a_restarted_slot() {
    let src = format!(
        r#"{CLOBBER}
func @f() -> i64 export {{
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
  ss2 = slot 16 align 8
block0:
  lifetime_start ss0
  y = stack_addr ss0
  k = iconst.i64 24
  store k, y
  x = load.i64 y
  lifetime_end ss0
{GAP}
  lifetime_start ss0
  store x, y
  v = load.i64 y
  lifetime_end ss0
  return v
}}
"#
    );
    check(&src, &["dse", "stack_color"], 24);
}

#[test]
fn join_words_does_not_read_across_a_marker() {
    let src = r#"
func @f() -> i64 export {
  ss0 = slot 8 align 8
block0:
  lifetime_start ss0
  y = stack_addr ss0
  k = iconst.i64 24
  store k, y
  lo = load.i32 y
  hi = load.i32 y+4
  lifetime_end ss0
  a = uext.i64 lo
  b = uext.i64 hi
  sh = iconst.i64 32
  c = ishl b, sh
  v = bor a, c
  return v
}
"#;
    let mut m = parse(src);
    let id = m.decls.func_by_name("f").unwrap();
    assert!(!crate::vecload::join_words(m.bodies[id.index()].as_mut().unwrap()), "{m}");
    let unmarked = src.replace("  lifetime_end ss0\n", "");
    let mut m = parse(&unmarked);
    assert!(crate::vecload::join_words(m.bodies[id.index()].as_mut().unwrap()), "{m}");
}
