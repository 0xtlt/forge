//! Unwind tables: C++ exceptions through Forge frames, Itanium & MSVC landing
//! pads (cleanups, catch handlers, inlined cleanups, shared panic paths),
//! shrink-wrapped frames, off-Windows Win64 unwinding, and weak linking.

mod common;

use forge::OptLevel::{O0, O1, O2, O3};
use object::{Object as _, ObjectSymbol as _};
use std::fmt::Write as _;

fn landing_pads(t: &str) -> bool {
    (t.starts_with("aarch64") || t.starts_with("arm64") || t.starts_with("x86_64"))
        && (!t.contains("windows") || t == "x86_64-pc-windows-gnu" || t == "x86_64-pc-windows-msvc")
}

fn msvc() -> bool { common::test_triple() == "x86_64-pc-windows-msvc" }

fn for_target(ir: &str) -> String {
    if !msvc() { return ir.to_string(); }
    ir.lines().filter(|l| !l.contains("__cxa_begin_catch") && !l.contains("__cxa_end_catch")).map(|l| format!("{l}\n")).collect()
}

const MSVC_RUST_PANIC_TYPEINFO: &str = "data @??_7type_info@@6B@ import rodata align 8 = \"\"\ndata @__forge_eh_catch_typeinfo weak rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00.?AUrust_panic@@\\00\" reloc 0 @??_7type_info@@6B@\n";

#[test]
fn exceptions_unwind_through_forge_frames() {
    require_cc!();
    let (n, nf) = (14, 10);
    let mut ir = String::from("decl @thrower(i64) -> i64 import\nfunc @middle(i64) -> i64 export {\n  ss0 = slot 5000 align 16\nblock0(a: i64):\n  p = stack_addr ss0\n  store a, p+4992\n  r = call @thrower(a)\n  l = load.i64 p+4992\n  s = iadd r, l\n  return s\n}\nfunc @outer(i64, f64) -> i64 export {\nblock0(a: i64, fa: f64):\n");
    for k in 0..n { writeln!(ir, "  k{k} = iconst.i64 {}\n  x{k} = imul a, k{k}", k + 3).unwrap(); }
    for k in 0..nf { writeln!(ir, "  fk{k} = fconst.f64 {:#x}\n  f{k} = fmul fa, fk{k}", (k as f64 + 0.5).to_bits()).unwrap(); }
    ir += "  r = call @middle(a)\n";
    let (mut prev, mut fp) = ("r".to_string(), "fa".to_string());
    for k in 0..n { writeln!(ir, "  s{k} = iadd {prev}, x{k}").unwrap(); prev = format!("s{k}"); }
    for k in 0..nf { writeln!(ir, "  g{k} = fadd {fp}, f{k}").unwrap(); fp = format!("g{k}"); }
    writeln!(ir, "  gi = ftos_sat.i64 {fp}\n  res = iadd {prev}, gi\n  return res\n}}").unwrap();
    let cpp = r#"
#include <cstdio>
#include <cstdint>
#include <stdexcept>
extern "C" int64_t outer(int64_t, double);
extern "C" int64_t thrower(int64_t a) { if (a == 13) throw std::runtime_error("boom"); return a * 2; }
__attribute__((noinline)) static int64_t work(int64_t a) {
  volatile int64_t v1 = a * 3, v2 = a * 5; double d1 = a * 0.5, d2 = a * 0.25; int64_t r1 = v1 + 7, r2 = v2 + 11;
  try { return outer(a, 2.0); }
  catch (const std::exception &e) { std::printf("caught %s %lld %lld %.2f %.2f\n", e.what(), (long long)(r1 + v1), (long long)(r2 + v2), d1 + 1, d2 + 1); return -1; }
}
int main() { std::printf("%lld\n", (long long)work(5)); work(13); std::printf("%lld\n", (long long)work(6)); }
"#;
    let g: f64 = (0..nf).fold(2.0, |acc, k| acc + 2.0 * (k as f64 + 0.5));
    let calc = |a: i64| a * 3 + (0..n).map(|k| a * (k as i64 + 3)).sum::<i64>() + g as i64;
    assert_eq!(common::run_cpp("unwind", &ir, cpp), format!("{}\ncaught boom 85 141 7.50 4.25\n{}\n", calc(5), calc(6)));
}

#[test]
fn landing_pads_clean_up_and_catch() {
    require_cc!();
    if !landing_pads(&common::test_triple()) { return; }
    let ir = for_target(r#"
unwind
decl @thrower(i64) -> i64 import
decl @note(i64) import nounwind
decl @_Unwind_Resume(ptr) import cold
decl @__cxa_begin_catch(ptr) -> ptr import nounwind
decl @__cxa_end_catch() import nounwind
func @cleanup(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 100
  v2 = iadd v0, v1
  v3 = call @thrower(v0)
  invoke block1, unwind block2
block1:
  v4 = iadd v3, v2
  return v4
block2: cold
  v5 = landingpad
  call @note(v2)
  call @_Unwind_Resume(v5)
  trap 1
}
func @catcher(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 1000
  v2 = iadd v0, v1
  v3 = call @cleanup(v0)
  invoke block1, catch block2
block1:
  return v3
block2: cold
  v5 = landingpad
  v6 = call @__cxa_begin_catch(v5)
  call @__cxa_end_catch()
  call @note(v2)
  v7 = iconst.i64 -1
  return v7
}
"#);
    let cpp = r#"
#include <cstdio>
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include "forge-test-personality.h"
extern "C" int64_t cleanup(int64_t), catcher(int64_t);
extern "C" void note(int64_t v) { static int calls = 0; assert(++calls <= 3); std::printf("note %lld\n", (long long)v); }
extern "C" int64_t thrower(int64_t a) { if (a == 13) throw std::runtime_error("boom"); return a * 2; }
int main() {
  std::printf("%lld\n", (long long)catcher(5));
  std::printf("%lld\n", (long long)catcher(13));
  try { cleanup(13); } catch (const std::exception &e) { std::printf("caught %s\n", e.what()); }
  std::printf("%lld\n", (long long)catcher(6));
}
"#;
    let want = "115\nnote 113\nnote 1013\n-1\nnote 113\ncaught boom\n118\n";
    assert_eq!(common::run_cpp("landingpad", &ir, cpp), want);
    assert_eq!(common::run_lang("landingpad2", &ir.replace("-> i64 export {", "-> i64 export noinline {"), cpp, O2, "cpp"), want);
    common::run_opts_lang("landinginline", &ir.replace("-> i64 export {", "-> i64 export alwaysinline {"), cpp, &[O1, O2, O3], "cpp", want);
}

#[test]
fn unwind_edge_cases_noreturn_shared_pads_outlined_cold_and_gaps() {
    require_cc!();
    if !landing_pads(&common::test_triple()) { return; }

    // 1. no_trap_after_noreturn + unreachable_traps on unwinding-only calls.
    let nr_ir = r#"
unwind
no_trap_after_noreturn
unreachable_traps
decl @thrower(i64) import
decl @note(i64) import nounwind
decl @_Unwind_Resume(ptr) import cold
func @plain(i64) -> i64 export {
block0(v0: i64):
  brif v0, block2, block1
block1:
  v1 = iconst.i64 7
  return v1
block2: cold
  call @thrower(v0)
  trap 1
}
func @padded(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 100
  v2 = iadd v0, v1
  brif v0, block1, block4
block4:
  return v2
block1: cold
  call @thrower(v0)
  invoke block2, unwind block3
block2: cold
  trap 1
block3: cold
  v5 = landingpad
  call @note(v2)
  call @_Unwind_Resume(v5)
  trap 1
}
"#;
    let nr_cpp = r#"
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include "forge-test-personality.h"
extern "C" int64_t plain(int64_t), padded(int64_t);
extern "C" void note(int64_t v) { std::printf("note %lld\n", (long long)v); }
extern "C" void thrower(int64_t a) { throw std::runtime_error(a == 13 ? "boom" : "bang"); }
int main() {
  std::printf("%lld %lld\n", (long long)plain(0), (long long)padded(0));
  for (int64_t a : {13LL, 5LL}) {
    try { plain(a); } catch (const std::exception &e) { std::printf("plain: caught %s\n", e.what()); }
    try { padded(a); } catch (const std::exception &e) { std::printf("padded: caught %s\n", e.what()); }
  }
}
"#;
    common::run_opts_lang("onlyunwinds", nr_ir, nr_cpp, &[O0, O2], "cpp", "7 100\nplain: caught boom\nnote 113\npadded: caught boom\nplain: caught bang\nnote 105\npadded: caught bang\n");
    let dis = common::disasm_ir(nr_ir);
    if !dis.is_empty() {
        assert!(dis.matches("brk").count() <= 1 && dis.matches("\tb\t").count() == 0, "{dis}");
    }

    // 2. Promoted stack fields on shared cleanup edges, outlined cold calls, and unprotected call gap.
    let mut ir = String::from(r#"
unwind
decl @thrower(i64) -> i64 import
decl @step(i64, i64) import
decl @fail_mem(ptr) import cold
decl @note() import nounwind
decl @note_mem(ptr) import nounwind
decl @_Unwind_Resume(ptr) import cold
func @shared(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  store v0, v2
  v3 = call @thrower(v0)
  invoke block1, unwind block3
block1:
  store v1, v2
  v4 = call @thrower(v1)
  invoke block2, unwind block3
block2:
  call @note_mem(v2)
  v5 = call @thrower(v1)
  invoke block4, unwind block3
block4:
  v6 = load.i64 v2
  return v6
block3: cold
  v7 = landingpad
  call @note_mem(v2)
  call @_Unwind_Resume(v7)
  trap 1
}
func @three(i64) export {
block0(v0: i64):
  v1 = iconst.i64 1
  call @step(v0, v1)
  invoke block1, unwind block3
block1:
  v2 = iconst.i64 2
  call @step(v0, v2)
  v3 = iconst.i64 3
  call @step(v0, v3)
  invoke block2, unwind block3
block2:
  return
block3: cold
  e = landingpad
  call @note()
  call @_Unwind_Resume(e)
  trap 1
}
"#);
    for n in 0..3 {
        writeln!(ir, "func @cold{n}(i64, i64, i64) -> i64 export {{\n  ss0 = slot 32 align 8\nblock0(v0: i64, v1: i64, v2: i64):\n  brif v0, block1, block2\nblock1:\n  return v1\nblock2: cold\n  v3 = stack_addr ss0\n  v4 = iconst.i64 11\n  v5 = iadd v1, v4\n  v6 = imul v1, v2\n  v7 = isub v2, v4\n  v8 = bxor v1, v2\n  store v5, v3\n  store v6, v3+8\n  store v7, v3+16\n  store v8, v3+24\n  call @fail_mem(v3)\n  invoke block3, unwind block4\nblock3:\n  trap 1\nblock4: cold\n  v9 = landingpad\n  call @note_mem(v3)\n  call @_Unwind_Resume(v9)\n  trap 1\n}}").unwrap();
    }
    let cpp = r#"
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include "forge-test-personality.h"
extern "C" int64_t shared(int64_t, int64_t), cold0(int64_t, int64_t, int64_t), cold1(int64_t, int64_t, int64_t), cold2(int64_t, int64_t, int64_t);
extern "C" void three(int64_t);
extern "C" int64_t thrower(int64_t a) { if (a & 1) throw std::runtime_error("boom"); return a; }
extern "C" void step(int64_t chosen, int64_t s) { if (s == chosen) throw 1; }
extern "C" void note() { std::printf("cleanup "); }
extern "C" void note_mem(const int64_t *p) { std::printf("m %lld\n", (long long)*p); }
extern "C" void fail_mem(const int64_t *p) { std::printf("f %lld %lld %lld %lld\n", (long long)p[0], (long long)p[1], (long long)p[2], (long long)p[3]); throw std::runtime_error("out"); }
int main() {
  for (auto &a : std::initializer_list<std::pair<int64_t,int64_t>>{{13,2},{2,17},{2,4}}) {
    try { std::printf("r %lld\n", (long long)shared(a.first, a.second)); }
    catch (const std::exception &e) { std::printf("c %s\n", e.what()); }
  }
  for (auto f : {cold0, cold1, cold2}) {
    std::printf("h %lld\n", (long long)f(1, 5, 7));
    try { f(0, 5, 7); } catch (const std::exception &e) { std::printf("c %s\n", e.what()); }
  }
  for (int i = 1; i <= 3; ++i) { try { three(i); } catch (int) { std::printf("g %d\n", i); } }
}
"#;
    let want = format!(
        "m 13\nc boom\nm 17\nc boom\nm 4\nr 4\n{}cleanup g 1\ng 2\ncleanup g 3\n",
        "h 5\nf 16 35 -4 2\nm 16\nc out\n".repeat(3)
    );
    common::run_opts_lang("unwind_edges", &ir, cpp, &[O0, O1, O2, O3], "cpp", &want);
}

#[test]
fn shrink_wrapped_and_off_windows_win64_unwind() {
    require_cc!();
    let sw_ir = r#"
decl @thrower(i64, i64) -> i64 import
func @guarded(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, bloom: i64):
  brif bloom, block_body, block_ret
block_ret:
  z = iconst.i64 0
  return z
block_body:
  r1 = call @thrower(a, b)
  r2 = call @thrower(r1, a)
  s = iadd r2, b
  return s
}
func @loop_guarded(i64, i64) -> i64 export {
block0(n: i64, acc: i64):
  z = iconst.i64 0
  brif n, block_loop(z, acc), block_early
block_early:
  return acc
block_loop(i: i64, sum: i64):
  v = call @thrower(i, sum)
  ns = iadd sum, v
  one = iconst.i64 1
  ni = iadd i, one
  more = icmp ult ni, n
  brif more, block_loop(ni, ns), block_exit
block_exit:
  return ns
}
"#;
    let sw_cpp = r#"
#include <cstdio>
#include <cstdint>
#include <stdexcept>
extern "C" int64_t guarded(int64_t, int64_t, int64_t), loop_guarded(int64_t, int64_t);
extern "C" int64_t thrower(int64_t a, int64_t b) { if (a == 13) throw std::runtime_error("sw-boom"); return a + b + 1; }
__attribute__((noinline)) static int64_t driver(int64_t a, int64_t b, int64_t bloom) {
  volatile int64_t k1 = a * 7 + 3, k2 = b * 11 + 5;
  try { return guarded(a, b, bloom) + k1 - (a * 7 + 3) + k2 - (b * 11 + 5); }
  catch (const std::exception &e) { std::printf("caught %s %lld %lld\n", e.what(), (long long)k1, (long long)k2); return -1; }
}
int main() {
  std::printf("%lld %lld\n", (long long)driver(13, 4, 0), (long long)driver(5, 4, 1));
  driver(13, 4, 1);
  std::printf("%lld %lld\n", (long long)loop_guarded(0, 77), (long long)loop_guarded(3, 10));
}
"#;
    assert_eq!(common::run_cpp("shrink_wrap_unwind", sw_ir, sw_cpp), "0 20\ncaught sw-boom 94 49\n77 91\n");

    let triple = forge::Triple::parse(&common::test_triple()).unwrap();
    if triple.arch != forge_codegen::Arch::X86_64 || triple.format == forge_codegen::BinaryFormat::Coff { return; }
    let w_ir = r#"
unwind
decl @thrower(i64) -> i64 import
decl @note(i64) import nounwind
decl @_Unwind_Resume(ptr) import cold
decl @__cxa_begin_catch(ptr) -> ptr import nounwind
decl @__cxa_end_catch() import nounwind
func @win_bridge(i64, i64, i64, i64, i64) -> i64 win64cc export {
block0(a: i64, b: i64, c: i64, d: i64, e: i64):
  k1 = iconst.i64 3
  k2 = iconst.i64 5
  k3 = iconst.i64 7
  k4 = iconst.i64 11
  k5 = iconst.i64 13
  k6 = iconst.i64 17
  k7 = iconst.i64 19
  x1 = imul a, k1
  x2 = imul b, k2
  x3 = imul c, k3
  x4 = imul d, k4
  x5 = imul e, k5
  x6 = iadd a, k6
  x7 = iadd b, k7
  r = call @thrower(a)
  s0 = iadd r, x1
  s1 = iadd s0, x2
  s2 = iadd s1, x3
  s3 = iadd s2, x4
  s4 = iadd s3, x5
  s5 = iadd s4, x6
  s6 = iadd s5, x7
  return s6
}
func @win_cleanup(i64) -> i64 win64cc export {
block0(v0: i64):
  k = iconst.i64 100
  v1 = iadd v0, k
  v2 = call @thrower(v0)
  invoke block1, unwind block2
block1:
  v3 = iadd v2, v1
  return v3
block2: cold
  exc = landingpad
  call @note(v1)
  call @_Unwind_Resume(exc)
  trap 1
}
func @win_catcher(i64, i64, i64, i64, i64) -> i64 win64cc export {
block0(a: i64, b: i64, c: i64, d: i64, e: i64):
  k1 = iconst.i64 10
  k2 = iconst.i64 20
  k3 = iconst.i64 30
  k4 = iconst.i64 40
  k5 = iconst.i64 50
  k6 = iconst.i64 60
  k7 = iconst.i64 70
  p1 = iadd a, k1
  p2 = iadd b, k2
  p3 = iadd c, k3
  p4 = iadd d, k4
  p5 = iadd e, k5
  p6 = iadd p1, k6
  p7 = iadd p2, k7
  r = call @win_bridge(a, b, c, d, e)
  invoke block1, catch block2
block1:
  return r
block2: cold
  exc = landingpad
  _c = call @__cxa_begin_catch(exc)
  call @__cxa_end_catch()
  s1 = iadd p1, p2
  s2 = iadd s1, p3
  s3 = iadd s2, p4
  s4 = iadd s3, p5
  s5 = iadd s4, p6
  s6 = iadd s5, p7
  return s6
}
"#;
    let w_cpp = r#"
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include "forge-test-personality.h"
extern "C" int64_t __attribute__((ms_abi)) win_bridge(int64_t, int64_t, int64_t, int64_t, int64_t), win_cleanup(int64_t), win_catcher(int64_t, int64_t, int64_t, int64_t, int64_t);
extern "C" void note(int64_t v) { std::printf("cleanup %lld\n", (long long)v); }
extern "C" int64_t thrower(int64_t a) {
  __asm__ volatile("xor %%esi,%%esi;xor %%edi,%%edi;pxor %%xmm6,%%xmm6;pxor %%xmm15,%%xmm15" ::: "rsi","rdi","xmm6","xmm15");
  if (a == 13) throw std::runtime_error("win64-boom");
  return a * 2;
}
__attribute__((noinline)) static int64_t call_bridge(int64_t a) {
  volatile int64_t k1 = a * 7 + 3, k2 = a * 11 + 5;
  try { return win_bridge(a, 2, 3, 4, 5); }
  catch (const std::exception &e) { std::printf("bridge %s %lld %lld\n", e.what(), (long long)k1, (long long)k2); return -1; }
}
__attribute__((noinline)) static int64_t call_cleanup(int64_t a) {
  try { return win_cleanup(a); }
  catch (const std::exception &e) { std::printf("caught %s\n", e.what()); return -2; }
}
int main() {
  std::printf("%lld\n", (long long)call_bridge(5)); call_bridge(13);
  std::printf("%lld\n", (long long)call_cleanup(5)); call_cleanup(13);
  std::printf("win_catcher %lld\n", (long long)win_catcher(13, 2, 3, 4, 5));
}
"#;
    assert_eq!(common::run_cpp("off_win64_unwind", w_ir, w_cpp), "208\nbridge win64-boom 94 148\n115\ncleanup 113\ncaught win64-boom\nwin_catcher 352\n");
}

#[test]
fn msvc_funclets_catch_cleanups_and_slots() {
    require_cc!();
    if !msvc() { return; }
    let ir = format!(
        "unwind\ndecl @thrower(i64) -> i64 import\ndecl @throw_slot(ptr, i64) import\ndecl @note(i64) import nounwind\ndecl @_Unwind_Resume(ptr) import cold\n{MSVC_RUST_PANIC_TYPEINFO}{}",
        r#"
func @catcher(i64) -> i64 export {
block0(v0: i64):
  v1 = call @thrower(v0)
  invoke block1, catch block2
block1:
  jump block3(v1)
block2: cold
  v2 = landingpad
  v3 = iconst.i64 0
  v4 = icmp eq v2, v3
  brif v4, block4, block5
block4: cold
  v5 = iconst.i64 -100
  jump block3(v5)
block5: cold
  v6 = load.i64 v2+8
  jump block3(v6)
block3(v7: i64):
  v8 = iadd v7, v0
  return v8
}
func @chain(i64) -> i64 export noinline {
block0(v0: i64):
  v1 = iconst.i64 100
  v2 = iadd v0, v1
  v3 = call @thrower(v0)
  invoke block1, unwind block3
block1:
  v4 = call @thrower(v2)
  invoke block2, catch block4
block2:
  v5 = iadd v3, v4
  return v5
block3: cold
  v6 = landingpad
  call @note(v2)
  call @_Unwind_Resume(v6)
  invoke block5, catch block4
block5: cold
  trap 1
block4: cold
  v7 = landingpad
  call @note(v0)
  v8 = iadd v0, v2
  return v8
}
func @nested(i64, i64) -> i64 export noinline {
block0(v0: i64, v1: i64):
  v2 = call @thrower(v0)
  invoke block1, catch block2
block1:
  return v2
block2: cold
  v3 = landingpad
  v4 = call @thrower(v1)
  invoke block3, catch block4
block3: cold
  v5 = iadd v4, v0
  return v5
block4: cold
  v6 = landingpad
  call @note(v1)
  v7 = iconst.i64 -2
  return v7
}
func @keep(i64) -> i64 export noinline {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  store v0, v1
  v2 = stack_addr ss1
  call @throw_slot(v2, v0)
  invoke block1, catch block2
block1:
  v3 = load.i64 v2
  return v3
block2: cold
  v4 = landingpad
  v5 = load.i64 v1
  return v5
}
"#
    );
    let cpp = r#"
#include <cstdio>
#include <cstdint>
#include <stdexcept>
struct rust_panic { int64_t pad, v; };
extern "C" int64_t catcher(int64_t), chain(int64_t), nested(int64_t, int64_t), keep(int64_t);
extern "C" void note(int64_t v) { std::printf("note %lld\n", (long long)v); }
extern "C" int64_t thrower(int64_t a) {
  if (a == 1) throw rust_panic{0, 42};
  if (a == 2 || a == 13 || a == 120) throw std::runtime_error("boom");
  return a * 2;
}
extern "C" void throw_slot(int64_t *out, int64_t a) { *out = -7; if (a & 1) throw 1; }
int main() {
  for (int64_t a : {5LL, 1LL, 2LL, 1LL, 6LL}) std::printf("%lld\n", (long long)catcher(a));
  for (int64_t a : {5LL, 13LL, 20LL, 13LL}) std::printf("chain %lld\n", (long long)chain(a));
  for (auto &b : std::initializer_list<std::pair<int64_t,int64_t>>{{4,5},{13,5},{13,13},{13,6}}) std::printf("nested %lld\n", (long long)nested(b.first, b.second));
  for (int64_t a : {4LL, 5LL, 11LL}) std::printf("keep %lld\n", (long long)keep(a));
}
"#;
    let want = "15\n43\n-98\n43\n18\nchain 220\nnote 113\nnote 13\nchain 126\nnote 20\nchain 140\nnote 113\nnote 13\nchain 126\nnested 8\nnested 23\nnote 13\nnested -2\nnested 25\nkeep -7\nkeep 5\nkeep 11\n";
    common::run_opts_lang("msvc_funclets", &ir, cpp, &[O0, O2], "cpp", want);
}

fn teardown_ir(merged: bool) -> String {
    let cleanup_panic = if merged { "block2" } else { "block8" };
    let extra = if merged { "" } else { "block8: cold\n  v11 = iconst.i64 7\n  call @fail(v11)\n  invoke block9, unwind block10\nblock9: cold\n  trap 1\nblock10: cold\n  v12 = landingpad\n  jump block11(v12)\n" };
    format!(
        "unwind\ndecl @thrower(i64) -> i64 import\ndecl @note(i64) import nounwind\ndecl @fail(i64) import cold\ndecl @_Unwind_Resume(ptr) import cold\n\
         func @teardown(i64, i64) -> i64 export noinline {{\nblock0(v0: i64, v1: i64):\n  v2 = call @thrower(v0)\n  invoke block1, unwind block4\n\
         block1:\n  brif v1, block2, block3\nblock2: cold\n  v10 = iconst.i64 7\n  call @fail(v10)\n  invoke block6, unwind block7\n\
         block3:\n  return v2\nblock4: cold\n  v3 = landingpad\n  call @note(v0)\n  brif v1, {cleanup_panic}, block5(v3)\n\
         block5(v4: ptr): cold\n  call @_Unwind_Resume(v4)\n  trap 1\nblock6: cold\n  trap 1\nblock7: cold\n  v5 = landingpad\n  jump block11(v5)\n\
         block11(v13: ptr): cold\n  call @note(v1)\n  jump block5(v13)\n{extra}}}\n"
    )
}

#[test]
fn a_cleanup_runs_the_panic_path_it_shares_with_normal_code() {
    require_cc!();
    if !landing_pads(&common::test_triple()) { return; }
    let cpp = r#"
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include "forge-test-personality.h"
extern "C" int64_t teardown(int64_t, int64_t);
static bool exit_in_fail;
extern "C" void note(int64_t v) { std::printf("note %lld\n", (long long)v); }
extern "C" int64_t thrower(int64_t a) { if (a == 13) throw std::runtime_error("boom"); return a * 2; }
extern "C" void fail(int64_t v) { std::printf("fail %lld\n", (long long)v); if (exit_in_fail) { std::fflush(stdout); std::exit(0); } throw std::runtime_error("fail"); }
int main(int argc, char **) {
  if (argc > 1) { exit_in_fail = true; try { teardown(13, 1); } catch (...) {} return 1; }
  for (auto &c : std::initializer_list<std::pair<int64_t,int64_t>>{{5,0},{13,0},{5,1}}) {
    try { std::printf("%lld\n", (long long)teardown(c.first, c.second)); }
    catch (const std::exception &e) { std::printf("caught %s\n", e.what()); }
  }
}
"#;
    for merged in [true, false] {
        let ir = teardown_ir(merged);
        for opt in [O0, O1, O2, O3] {
            let drv = common::build_driver("teardown", &ir, cpp, opt, "cpp");
            assert_eq!(drv.run(&[]), "10\nnote 13\ncaught boom\nfail 7\nnote 1\ncaught fail\n", "merged={merged} {opt:?}");
            assert_eq!(drv.run(&["cleanup"]), "note 13\nfail 7\n", "merged={merged} {opt:?}");
        }
    }
}

#[test]
fn msvc_eh_codegen_and_inlining_invariants() {
    common::with_experimental_windows("msvc_eh_codegen_and_inlining_invariants", || {
        let compile_msvc = |ir: &str, opt: forge::OptLevel| {
            let opts = forge::CompileOptions { triple: "x86_64-pc-windows-msvc".into(), opt_level: opt, verify: true, threads: 1, ..Default::default() };
            common::compile_ir_with(ir, &opts)
        };
        // 1. Cleanup funclets copy the shared panic path (#1199).
        for merged in [true, false] {
            let ir = teardown_ir(merged);
            for opt in [O0, O1, O2, O3] {
                let bytes = compile_msvc(&ir, opt);
                let file = object::File::parse(&*bytes).unwrap();
                assert_eq!((common::count_relocs(&file, ".text", "fail"), common::count_relocs(&file, ".xdata", "__CxxFrameHandler3")), (2, 1), "merged={merged} {opt:?}");
            }
        }
        // 2. Parent and catch handler share a cleanup resuming into a terminate pad (#1705).
        let shared_resume = "unwind\npersonality @rust_eh_personality\ndecl @rust_eh_personality() import\ndecl @work() import\ndecl @recover() import\ndecl @fail() import\ndecl @guard() import nounwind\ndecl @stop() import nounwind\ndecl @_Unwind_Resume(i64) import cold\nfunc @execute(i64) export nounwind {\nblock0(v0: i64):\n  brif v0, block1, block4\nblock1:\n  call @work()\n  invoke block3, catch block2\nblock2: cold\n  v1 = landingpad\n  call @recover()\n  invoke block3, unwind block5\nblock3:\n  return\nblock4: cold\n  call @fail()\n  invoke block8, unwind block6\nblock5: cold\n  v2 = landingpad\n  jump block7(v2)\nblock6: cold\n  v3 = landingpad\n  jump block7(v3)\nblock7(v5: i64): cold\n  call @guard()\n  call @_Unwind_Resume(v5)\n  invoke block8, catch block9\nblock8: cold\n  trap 1\nblock9: cold\n  v4 = landingpad\n  call @stop()\n  trap 1\n}\n";
        let resume_cpp = "#include <cstdio>\n#include <cstdlib>\n#include <cstdint>\nextern \"C\" void execute(int64_t);\nextern \"C\" void work(){throw 1;} extern \"C\" void recover(){std::puts(\"recover\");throw 2;} extern \"C\" void fail(){std::puts(\"fail\");throw 3;} extern \"C\" void guard(){std::puts(\"guard\");} extern \"C\" void stop(){std::puts(\"stop\");std::exit(0);}\nint main(int argc,char**){execute(argc-1);return 1;}\n";
        for opt in [O0, O1, O2, O3] {
            let bytes = compile_msvc(shared_resume, opt);
            let file = object::File::parse(&*bytes).unwrap();
            assert!(common::count_relocs(&file, ".xdata", "__CxxFrameHandler3") >= 1 && !file.symbols().any(|s| s.name() == Ok("_Unwind_Resume")), "{opt:?}");
            if msvc() && common::have_cc() {
                let drv = common::link_objects("msvc_shared_resume", vec![bytes], resume_cpp, "cpp");
                assert_eq!(drv.run(&[]), "fail\nguard\nstop\n", "{opt:?}");
                assert_eq!(drv.run(&["catch"]), "recover\nguard\nstop\n", "{opt:?}");
            }
        }
        // 3. Inlined cleanups under terminate/swallow/invoke catch pads + committed terminate pad.
        let guarded = "unwind\ndecl @work(i64) import\ndecl @log() import\ndecl @note(i64) import nounwind\ndecl @drop_it(i64) import\ndecl @cannot_unwind() import cold noreturn\ndecl @_Unwind_Resume(ptr) import cold\nfunc @guarded(i64) local alwaysinline {\nblock0(v0: i64):\n  call @work(v0)\n  invoke block1, unwind block2\nblock1:\n  call @note(v0)\n  return\nblock2: cold\n  v1 = landingpad\n  call @drop_it(v0)\n  call @_Unwind_Resume(v1)\n  trap 1\n}\n";
        let cases: &[(&str, &str, bool)] = &[
            ("term_pad", "func @hook(i64) export noinline {\nblock0(v0: i64):\n  call @guarded(v0)\n  invoke block1, catch block2\nblock1:\n  return\nblock2: cold\n  v1 = landingpad\n  call @cannot_unwind()\n  trap 1\n}\n", false),
            ("swallow", "func @hook(i64) export noinline {\nblock0(v0: i64):\n  call @guarded(v0)\n  invoke block1, catch block2\nblock1:\n  return\nblock2: cold\n  v1 = landingpad\n  jump block1\n}\n", false),
            ("invoke_in_pad", "func @hook(i64) export noinline {\nblock0(v0: i64):\n  call @guarded(v0)\n  invoke block1, catch block2\nblock1:\n  return\nblock2: cold\n  v1 = landingpad\n  call @log()\n  invoke block3, catch block4\nblock3: cold\n  call @cannot_unwind()\n  trap 1\nblock4: cold\n  v2 = landingpad\n  jump block3\n}\n", false),
            ("committed_term", "func @helper(i64) local alwaysinline {\nblock0(v0: i64):\n  call @work(v0)\n  invoke block1, unwind block2\nblock1:\n  call @note(v0)\n  return\nblock2: cold\n  v1 = landingpad\n  call @drop_it(v0)\n  call @_Unwind_Resume(v1)\n  trap 1\n}\nfunc @hook(i64) export noinline {\nblock0(v0: i64):\n  call @guarded(v0)\n  invoke block1, catch block2\nblock1:\n  call @guarded(v0)\n  invoke block3, catch block2\nblock3:\n  return\nblock2: cold\n  v1 = landingpad\n  call @helper(v0)\n  call @cannot_unwind()\n  trap 1\n}\n", true),
        ];
        for &(tag, hook, check_helper) in cases {
            let ir = format!("{guarded}{hook}");
            for opt in [O0, O1, O2, O3] {
                let bytes = compile_msvc(&ir, opt);
                let file = object::File::parse(&*bytes).unwrap();
                assert_eq!(common::count_relocs(&file, ".text", "guarded"), 0, "{tag} {opt:?}");
                assert!(!file.symbols().any(|s| s.name() == Ok("guarded")), "{tag} {opt:?}");
                assert!(common::count_relocs(&file, ".xdata", "__CxxFrameHandler3") >= 1, "{tag} {opt:?}");
                if check_helper {
                    assert!(common::count_relocs(&file, ".text", "helper") >= 1, "{tag} {opt:?}");
                } else {
                    assert!(common::count_relocs(&file, ".text", "work") == 1 && common::count_relocs(&file, ".text", "drop_it") >= 1, "{tag} {opt:?}");
                }
            }
        }
    });
}

#[test]
fn weak_functions_link_across_objects() {
    require_cc!();
    let module = |ret: i64, caller: &str| format!("func @wf() -> i64 weak {{\nblock0:\n  v = iconst.i64 {ret}\n  return v\n}}\nfunc @{caller}() -> i64 export {{\nblock0:\n  r = call @wf()\n  return r\n}}\n");
    let objs = || vec![common::compile_ir(&module(1, "call_a"), O0), common::compile_ir(&module(3, "call_b"), O0)];
    let drv = |s: &str| format!("#include <stdio.h>\n#include <stdint.h>\nint64_t call_a(void), call_b(void);\n{s}\nint main(void){{printf(\"%lld %lld\\n\",(long long)call_a(),(long long)call_b());}}\n");
    let out = common::link_objects("weak-weak", objs(), &drv(""), "c").run(&[]);
    assert!(out == "1 1\n" || out == "3 3\n", "{out}");
    if common::test_triple() != "x86_64-pc-windows-gnu" {
        assert_eq!(common::link_objects("strong-weak", objs(), &drv("int64_t wf(void){return 2;}"), "c").run(&[]), "2 2\n");
    }
}
