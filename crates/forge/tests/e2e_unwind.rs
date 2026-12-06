//! Unwind tables: C++ exceptions thrown through Forge-compiled frames must
//! unwind correctly and restore callee-saved registers, and landing pads
//! (`invoke` / `landingpad`) must run as cleanups and as catch handlers.

mod common;

/// Targets whose landing pads these tests run: Itanium LSDAs (the GNU x64
/// Windows unwinder reads them through its SEH personality), and MSVC C++
/// EH funclets.
fn landing_pads(t: &str) -> bool {
    (t.starts_with("aarch64") || t.starts_with("arm64") || t.starts_with("x86_64"))
        && (!t.contains("windows") || t == "x86_64-pc-windows-gnu" || t == "x86_64-pc-windows-msvc")
}

fn msvc() -> bool {
    common::test_triple() == "x86_64-pc-windows-msvc"
}

/// `ir` for the test target. On MSVC, `__CxxFrameHandler3` enters a catch
/// funclet with the exception already caught and ends the catch when the
/// funclet returns: the Itanium catch protocol (`__cxa_begin_catch` /
/// `__cxa_end_catch`) is not called.
fn for_target(ir: &str) -> String {
    if !msvc() {
        return ir.to_string();
    }
    ir.lines().filter(|l| !l.contains("__cxa_begin_catch") && !l.contains("__cxa_end_catch")).map(|l| format!("{l}\n")).collect()
}

#[test]
fn exceptions_unwind_through_forge_frames() {
    require_cc!();
    // @outer keeps many values live across the call (callee-saved x19-x28 and
    // d8-d15), has a large frame, and calls @middle, which calls the C++
    // thrower. The C++ caller checks that its own callee-saved state survives.
    let n = 14;
    let nf = 10;
    let mut ir = String::from("decl @thrower(i64) -> i64 import\n");
    ir += "func @middle(i64) -> i64 export {\n  ss0 = slot 5000 align 16\nblock0(a: i64):\n  p = stack_addr ss0\n  store a, p+4992\n  r = call @thrower(a)\n  l = load.i64 p+4992\n  s = iadd r, l\n  return s\n}\n";
    ir += "func @outer(i64, f64) -> i64 export {\nblock0(a: i64, fa: f64):\n";
    for k in 0..n {
        ir += &format!("  k{k} = iconst.i64 {}\n  x{k} = imul a, k{k}\n", k + 3);
    }
    for k in 0..nf {
        ir += &format!("  fk{k} = fconst.f64 {:#x}\n  f{k} = fmul fa, fk{k}\n", (k as f64 + 0.5).to_bits());
    }
    ir += "  r = call @middle(a)\n";
    let mut prev = "r".to_string();
    for k in 0..n {
        ir += &format!("  s{k} = iadd {prev}, x{k}\n");
        prev = format!("s{k}");
    }
    let mut fp = "fa".to_string();
    for k in 0..nf {
        ir += &format!("  g{k} = fadd {fp}, f{k}\n");
        fp = format!("g{k}");
    }
    ir += &format!("  gi = ftos_sat.i64 {fp}\n  res = iadd {prev}, gi\n  return res\n}}\n");
    let cpp = r#"
#include <cstdio>
#include <cstdint>
#include <stdexcept>
extern "C" int64_t outer(int64_t, double);
extern "C" int64_t thrower(int64_t a) {
  if (a == 13) throw std::runtime_error("boom");
  return a * 2;
}
__attribute__((noinline)) static int64_t work(int64_t a) {
  // Values live across the call in callee-saved registers of this frame.
  volatile int64_t v1 = a * 3, v2 = a * 5;
  double d1 = a * 0.5, d2 = a * 0.25;
  int64_t r1 = v1 + 7, r2 = v2 + 11;
  try {
    int64_t r = outer(a, 2.0);
    return r;
  } catch (const std::exception &e) {
    std::printf("caught %s %lld %lld %.2f %.2f\n", e.what(), (long long)(r1 + v1), (long long)(r2 + v2), d1 + 1, d2 + 1);
    return -1;
  }
}
int main() {
  int64_t ok = work(5);
  std::printf("%lld\n", (long long)ok);
  work(13);
  std::printf("%lld\n", (long long)work(6));
  return 0;
}
"#;
    let out = common::run_cpp("unwind", &ir, cpp);
    // outer(5, 2.0): r = middle(5) = thrower(5) + 5 = 15; + sum x_k (5*(k+3))
    let sx: i64 = (0..n).map(|k| 5 * (k as i64 + 3)).sum();
    let g: f64 = (0..nf).fold(2.0, |acc, k| acc + 2.0 * (k as f64 + 0.5));
    let want5 = 15 + sx + g as i64;
    let sx6: i64 = (0..n).map(|k| 6 * (k as i64 + 3)).sum();
    let want6 = 18 + sx6 + g as i64;
    assert_eq!(out, format!("{want5}\ncaught boom 85 141 7.50 4.25\n{want6}\n"));
}

#[test]
fn landing_pads_clean_up_and_catch() {
    require_cc!();
    let t = common::test_triple();
    if !landing_pads(&t) {
        eprintln!("skipping: no landing pads on {t}");
        return;
    }
    // @cleanup has a cleanup pad (notes a value that lives across the call,
    // then resumes); @catcher catches what comes out of @cleanup. Without a
    // declared personality the object names `rust_eh_personality`, which
    // the driver forwards to the C++ personality: the LSDA is the common
    // Itanium format (cleanup = action 0, catch-all = a null type entry).
    let ir = r#"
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
"#;
    let cpp = r#"
#include <cstdio>
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include "forge-test-personality.h"
extern "C" int64_t cleanup(int64_t);
extern "C" int64_t catcher(int64_t);
extern "C" void note(int64_t v) {
  // Bound cleanup activity so a repeated unwind cannot hang the test.
  static int calls = 0;
  assert(++calls <= 3);
  std::printf("note %lld\n", (long long)v);
}
extern "C" int64_t thrower(int64_t a) {
  if (a == 13) throw std::runtime_error("boom");
  return a * 2;
}
int main() {
  std::printf("%lld\n", (long long)catcher(5));
  std::printf("%lld\n", (long long)catcher(13));
  try {
    cleanup(13);
  } catch (const std::exception &e) {
    std::printf("caught %s\n", e.what());
  }
  std::printf("%lld\n", (long long)catcher(6));
  return 0;
}
"#;
    let ir = for_target(ir);
    let ir = ir.as_str();
    let want = "115\nnote 113\nnote 1013\n-1\nnote 113\ncaught boom\n118\n";
    assert_eq!(common::run_cpp("landingpad", ir, cpp), want);
    // Exercise scheduling across invokes without also inlining a cleanup
    // into a catch handler (a separate inlining transform).
    let noinline = ir.replace("-> i64 export {", "-> i64 export noinline {");
    assert_eq!(common::run_lang("landingpad2", &noinline, cpp, forge::OptLevel::O2, "cpp"), want, "O2");
    // Inlined cleanups must forward their exception to the local catcher
    // instead of asking the unwinder to resume this frame again.
    let inlined = ir.replace("-> i64 export {", "-> i64 export alwaysinline {");
    for (tag, opt) in [
        ("landinginline1", forge::OptLevel::O1),
        ("landinginline2", forge::OptLevel::O2),
        ("landinginline3", forge::OptLevel::O3),
    ] {
        assert_eq!(common::run_lang(tag, &inlined, cpp, opt, "cpp"), want, "{tag}");
    }
}

/// With unwinding, a function that never returns may still unwind into its
/// caller's landing pads: its declaration is not `noreturn`. What tells
/// that nothing runs after its call is the `trap 1` that follows
/// (`unreachable_traps`): neither that trap nor a jump to it takes code
/// (`no_trap_after_noreturn`), and the unwinder still finds the frame and
/// its landing pad from a return address that is the next block's, or
/// the end of the function.
#[test]
fn no_code_after_a_call_that_only_unwinds() {
    require_cc!();
    let t = common::test_triple();
    if !landing_pads(&t) {
        eprintln!("skipping: no landing pads on {t}");
        return;
    }
    // @plain: the call is the last instruction of the function. @padded:
    // the call has a cleanup pad, and its normal edge leads to the trap.
    let ir = r#"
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
    let cpp = r#"
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include "forge-test-personality.h"
extern "C" int64_t plain(int64_t);
extern "C" int64_t padded(int64_t);
extern "C" void note(int64_t v) { std::printf("note %lld\n", (long long)v); }
extern "C" void thrower(int64_t a) { throw std::runtime_error(a == 13 ? "boom" : "bang"); }
int main() {
  std::printf("%lld %lld\n", (long long)plain(0), (long long)padded(0));
  const int64_t as[] = {13, 5};
  for (int64_t a : as) {
    try { plain(a); } catch (const std::exception &e) { std::printf("plain: caught %s\n", e.what()); }
    try { padded(a); } catch (const std::exception &e) { std::printf("padded: caught %s\n", e.what()); }
  }
  return 0;
}
"#;
    let want = "7 100\nplain: caught boom\nnote 113\npadded: caught boom\nplain: caught bang\nnote 105\npadded: caught bang\n";
    assert_eq!(common::run_cpp("onlyunwinds", ir, cpp), want);
    assert_eq!(common::run_lang("onlyunwinds2", ir, cpp, forge::OptLevel::O2, "cpp"), want, "O2");
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        // @padded keeps the one trap block its normal edge names; no
        // other call is followed by a trap, and none by a jump.
        assert!(dis.matches("brk").count() <= 1, "no trap after the calls:\n{dis}");
        assert_eq!(dis.matches("\tb\t").count(), 0, "no jump after the calls:\n{dis}");
    }
}

#[test]
fn promoted_stack_fields_keep_the_exception_on_shared_cleanup_edges() {
    require_cc!();
    let t = common::test_triple();
    if !landing_pads(&t) {
        return;
    }
    // The first two calls need field store-backs on their unwind edges;
    // the third follows an escape and enters the same pad directly.
    let ir = r#"
unwind
decl @thrower(i64) -> i64 import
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
"#;
    let cpp = r#"
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include "forge-test-personality.h"
extern "C" int64_t shared(int64_t, int64_t);
extern "C" int64_t thrower(int64_t a) {
  if (a & 1) throw std::runtime_error("boom");
  return a;
}
extern "C" void note_mem(const int64_t *p) { std::printf("field %lld\n", (long long)*p); }
int main() {
  const int64_t args[][2] = {{13, 2}, {2, 17}, {2, 4}};
  for (auto &a : args) {
    try { std::printf("result %lld\n", (long long)shared(a[0], a[1])); }
    catch (const std::exception &e) { std::printf("caught %s\n", e.what()); }
  }
}
"#;
    let want = "field 13\ncaught boom\nfield 17\ncaught boom\nfield 4\nresult 4\n";
    for (tag, opt) in [("sharedpad0", forge::OptLevel::O0), ("sharedpad1", forge::OptLevel::O1),
                       ("sharedpad2", forge::OptLevel::O2), ("sharedpad3", forge::OptLevel::O3)] {
        assert_eq!(common::run_lang(tag, ir, cpp, opt, "cpp"), want, "{tag}");
    }
}

#[test]
fn outlined_cold_calls_unwind_with_the_callers_stack_storage() {
    require_cc!();
    let t = common::test_triple();
    if !landing_pads(&t) {
        return;
    }
    let mut ir = String::from("unwind\ndecl @fail_mem(ptr) import cold\ndecl @note_mem(ptr) import nounwind\ndecl @_Unwind_Resume(ptr) import cold\n");
    for n in 0..3 {
        ir += &format!(r#"
func @cold{n}(i64, i64, i64) -> i64 export {{
  ss0 = slot 32 align 8
block0(v0: i64, v1: i64, v2: i64):
  brif v0, block1, block2
block1:
  return v1
block2: cold
  v3 = stack_addr ss0
  v4 = iconst.i64 11
  v5 = iadd v1, v4
  v6 = imul v1, v2
  v7 = isub v2, v4
  v8 = bxor v1, v2
  store v5, v3
  store v6, v3+8
  store v7, v3+16
  store v8, v3+24
  call @fail_mem(v3)
  invoke block3, unwind block4
block3:
  trap 1
block4: cold
  v9 = landingpad
  call @note_mem(v3)
  call @_Unwind_Resume(v9)
  trap 1
}}
"#);
    }
    let cpp = r#"
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include "forge-test-personality.h"
extern "C" int64_t cold0(int64_t, int64_t, int64_t), cold1(int64_t, int64_t, int64_t), cold2(int64_t, int64_t, int64_t);
extern "C" void note_mem(const int64_t *p) {
  std::printf("fields %lld %lld %lld %lld\n", (long long)p[0], (long long)p[1], (long long)p[2], (long long)p[3]);
}
extern "C" void fail_mem(const int64_t *p) { note_mem(p); throw std::runtime_error("outlined"); }
int main() {
  int64_t (*fs[])(int64_t, int64_t, int64_t) = {cold0, cold1, cold2};
  for (auto f : fs) {
    std::printf("hot %lld\n", (long long)f(1, 5, 7));
    try { f(0, 5, 7); }
    catch (const std::exception &e) { std::printf("caught %s\n", e.what()); }
  }
}
"#;
    let want = "hot 5\nfields 16 35 -4 2\nfields 16 35 -4 2\ncaught outlined\n".repeat(3);
    for (tag, opt) in [("coldoutline2", forge::OptLevel::O2), ("coldoutline3", forge::OptLevel::O3)] {
        assert_eq!(common::run_lang(tag, &ir, cpp, opt, "cpp"), want, "{tag}");
    }
}

#[test]
fn a_call_between_protected_calls_still_unwinds_to_its_caller() {
    require_cc!();
    let t = common::test_triple();
    if !landing_pads(&t) { return; }
    let ir = r#"
unwind
decl @step(i64, i64) import
decl @note() import nounwind
decl @_Unwind_Resume(ptr) import cold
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
"#;
    let cpp = r#"
#include <cstdio>
#include <cstdint>
#include "forge-test-personality.h"
extern "C" void three(int64_t);
extern "C" void step(int64_t chosen, int64_t step) { if (step == chosen) throw 1; }
extern "C" void note() { std::printf("cleanup "); }
int main() {
    for (int i = 1; i <= 3; ++i) {
        try { three(i); } catch (int) { std::printf("caught %d\n", i); }
    }
}
"#;
    assert_eq!(common::run_cpp("unprotected_gap", ir, cpp), "cleanup caught 1\ncaught 2\ncleanup caught 3\n");
}

/// The `TypeDescriptor` that a `catch (rust_panic&)` handler names: the
/// `type_info` vtable, a spare word and the decorated name, here the one
/// MSVC gives the C++ driver's `struct rust_panic`, so that the driver can
/// throw what the handler catches.
const MSVC_RUST_PANIC_TYPEINFO: &str = r#"
data @??_7type_info@@6B@ import rodata align 8 = ""
data @__forge_eh_catch_typeinfo weak rodata align 8 = "\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00.?AUrust_panic@@\00" reloc 0 @??_7type_info@@6B@
"#;

/// MSVC C++ EH: a handler that uses its exception catches `rust_panic&`
/// (the exception object's address) and anything else with a null
/// exception, as rustc's `catch_unwind` does. The handler continues in the
/// parent with a value.
#[test]
fn msvc_catch_rust_panics_by_reference() {
    require_cc!();
    if !msvc() {
        eprintln!("skipping: MSVC funclets only");
        return;
    }
    let ir = format!(
        "unwind\ndecl @thrower(i64) -> i64 import\n{MSVC_RUST_PANIC_TYPEINFO}{}",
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
"#
    );
    let cpp = r#"
#include <cstdio>
#include <cstdint>
#include <stdexcept>
struct rust_panic { int64_t pad, v; };
extern "C" int64_t catcher(int64_t);
extern "C" int64_t thrower(int64_t a) {
  if (a == 1) throw rust_panic{0, 42};
  if (a == 2) throw std::runtime_error("foreign");
  return a * 2;
}
int main() {
  const int64_t as[] = {5, 1, 2, 1, 6};
  for (int64_t a : as) std::printf("%lld\n", (long long)catcher(a));
  return 0;
}
"#;
    let want = "15\n43\n-98\n43\n18\n";
    for (tag, opt) in [("msvc_rust0", forge::OptLevel::O0), ("msvc_rust2", forge::OptLevel::O2)] {
        assert_eq!(common::run_lang(tag, &ir, cpp, opt, "cpp"), want, "{tag}");
    }
}

/// MSVC C++ EH: a catch pad that a call reaches directly and another one
/// through a cleanup (the cleanup resumes into it), so the catch funclet
/// returns to a landing that both calls share; and a try inside a catch
/// handler.
#[test]
fn msvc_catch_through_cleanups_and_inside_handlers() {
    require_cc!();
    if !msvc() {
        eprintln!("skipping: MSVC funclets only");
        return;
    }
    let ir = r#"
unwind
decl @thrower(i64) -> i64 import
decl @note(i64) import nounwind
decl @_Unwind_Resume(ptr) import cold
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
"#;
    let cpp = r#"
#include <cstdio>
#include <cstdint>
#include <stdexcept>
extern "C" int64_t chain(int64_t);
extern "C" int64_t nested(int64_t, int64_t);
extern "C" void note(int64_t v) { std::printf("note %lld\n", (long long)v); }
extern "C" int64_t thrower(int64_t a) {
  if (a == 13 || a == 120) throw std::runtime_error("boom");
  return a * 2;
}
int main() {
  const int64_t as[] = {5, 13, 20, 13};
  for (int64_t a : as) std::printf("chain %lld\n", (long long)chain(a));
  const int64_t bs[][2] = {{4, 5}, {13, 5}, {13, 13}, {13, 6}};
  for (auto &b : bs) std::printf("nested %lld\n", (long long)nested(b[0], b[1]));
  return 0;
}
"#;
    let want = "chain 220\nnote 113\nnote 13\nchain 126\nnote 20\nchain 140\nnote 113\nnote 13\nchain 126\n\
                nested 8\nnested 23\nnote 13\nnested -2\nnested 25\n";
    for (tag, opt) in [("msvc_chain0", forge::OptLevel::O0), ("msvc_chain2", forge::OptLevel::O2)] {
        assert_eq!(common::run_lang(tag, ir, cpp, opt, "cpp"), want, "{tag}");
    }
}
