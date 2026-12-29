//! C++ exception handling in Forge IR (`personality cxx`): functions whose
//! landing pads catch by type, compiled by Forge and linked with C++ code
//! that throws, against the system's `__gxx_personality_v0`.

mod common;

use std::time::Duration;

/// Itanium unwinding with `__gxx_personality_v0` (not Windows).
fn itanium(t: &str) -> bool {
    (t.starts_with("aarch64") || t.starts_with("arm64") || t.starts_with("x86_64")) && !t.contains("windows")
}

const IR: &str = r#"
unwind
data @_ZTIi import data align 8 zero 8
data @_ZTI4Base import data align 8 zero 8
data @_ZTI7Derived import data align 8 zero 8
decl @cxx_throw(i64) import
decl @note(i64) import nounwind
decl @__cxa_begin_catch(ptr) -> ptr import nounwind
decl @__cxa_end_catch() import nounwind
decl @__cxa_call_unexpected(ptr) import noreturn
decl @__forge_eh_resume(ptr, i32) import cold
decl @_Unwind_Resume(ptr) import cold

; catch (int), catch (Derived), catch (Base&), catch (...)
func @typed(i64) -> i64 export {
  personality cxx
  eh_type @_ZTIi
  eh_type @_ZTI7Derived
  eh_type @_ZTI4Base
  eh_action catch 0 catch 1 catch 2 catch_all
block0(a: i64):
  call @cxx_throw(a)
  invoke block1, action 2 block2
block1:
  z = iconst.i64 0
  return z
block2: cold
  e, s = landingpad
  p = call @__cxa_begin_catch(e)
  t0 = eh_typeid 0
  c0 = icmp eq s, t0
  brif c0, block3, block4
block3:
  x = load.i32 p
  xx = sext.i64 x
  k1 = iconst.i64 100
  r1 = iadd xx, k1
  call @__cxa_end_catch()
  return r1
block4:
  t1 = eh_typeid 1
  c1 = icmp eq s, t1
  brif c1, block5, block6
block5:
  y = load.i32 p+12
  yy = sext.i64 y
  k2 = iconst.i64 200
  r2 = iadd yy, k2
  call @__cxa_end_catch()
  return r2
block6:
  t2 = eh_typeid 2
  c2 = icmp eq s, t2
  brif c2, block7, block8
block7:
  w = load.i32 p+8
  ww = sext.i64 w
  k3 = iconst.i64 300
  r3 = iadd ww, k3
  call @__cxa_end_catch()
  return r3
block8:
  call @__cxa_end_catch()
  r4 = iconst.i64 400
  return r4
}

; catch (Base&) alone: a Derived converts, an int goes on.
func @base_only(i64) -> i64 export {
  personality cxx
  eh_type @_ZTI4Base
  eh_action catch 0
block0(a: i64):
  call @cxx_throw(a)
  invoke block1, action 2 block2
block1:
  z = iconst.i64 0
  return z
block2: cold
  e, s = landingpad
  p = call @__cxa_begin_catch(e)
  w = load.i32 p+8
  ww = sext.i64 w
  k = iconst.i64 300
  r = iadd ww, k
  call @__cxa_end_catch()
  return r
}

; A cleanup inlined under catch (int): its resume must reach the catch in
; this frame, not the unwinder (which would enter the cleanup again).
func @with_cleanup(i64) local alwaysinline {
  personality cxx
block0(a: i64):
  call @cxx_throw(a)
  invoke block1, unwind block2
block1:
  return
block2: cold
  e, s = landingpad
  call @note(a)
  call @__forge_eh_resume(e, s)
  trap 1
}
func @inlined(i64) -> i64 export {
  personality cxx
  eh_type @_ZTIi
  eh_action catch 0
block0(a: i64):
  call @with_cleanup(a)
  invoke block1, action 2 block2
block1:
  z = iconst.i64 0
  return z
block2: cold
  e, s = landingpad
  t = eh_typeid 0
  c = icmp eq s, t
  brif c, block3, block4
block3:
  p = call @__cxa_begin_catch(e)
  x = load.i32 p
  call @__cxa_end_catch()
  xx = sext.i64 x
  k = iconst.i64 500
  r = iadd xx, k
  return r
block4:
  call @__forge_eh_resume(e, s)
  trap 1
}

; Rust's personality routine, in the same object.
func @mixed(i64) -> i64 export {
block0(a: i64):
  call @cxx_throw(a)
  invoke block1, unwind block2
block1:
  z = iconst.i64 0
  return z
block2: cold
  e = landingpad
  call @note(a)
  call @_Unwind_Resume(e)
  trap 1
}

; throw(): what reaches it is unexpected.
func @nothrow(i64) -> i64 export {
  personality cxx
  eh_action filter()
block0(a: i64):
  call @cxx_throw(a)
  invoke block1, action 2 block2
block1:
  z = iconst.i64 0
  return z
block2: cold
  e, s = landingpad
  call @note(a)
  call @__cxa_call_unexpected(e)
  trap 1
}
"#;

const CPP: &str = r#"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include "forge-test-personality.h"
struct Base {
  virtual ~Base();
  int b = 30;
};
Base::~Base() {}
struct Derived : Base {
  ~Derived() override;
  int d = 20;
};
Derived::~Derived() {}
extern "C" int64_t typed(int64_t);
extern "C" int64_t base_only(int64_t);
extern "C" int64_t inlined(int64_t);
extern "C" int64_t mixed(int64_t);
extern "C" int64_t nothrow(int64_t);
extern "C" void note(int64_t v) {
  // A cleanup entered again and again: stop rather than hang.
  static int calls = 0;
  if (++calls > 20) {
    std::printf("cleanup loops\n");
    std::fflush(stdout);
    std::abort();
  }
  std::printf("note %lld\n", (long long)v);
  std::fflush(stdout);
}
extern "C" void cxx_throw(int64_t kind) {
  switch (kind) {
  case 1: throw 7;
  case 2: throw Derived();
  case 3: throw Base();
  case 4: throw std::runtime_error("boom");
  default: return;
  }
}
int main(int argc, char **argv) {
  if (argc > 1 && std::strcmp(argv[1], "nothrow") == 0) {
    std::printf("before\n");
    std::fflush(stdout);
    nothrow(1);
    std::printf("after\n");
    return 0;
  }
  for (int k = 0; k <= 4; k++) std::printf("typed %d %lld\n", k, (long long)typed(k));
  std::printf("base_only %lld\n", (long long)base_only(2));
  std::printf("base_only %lld\n", (long long)base_only(3));
  try {
    base_only(1);
  } catch (int x) {
    std::printf("propagated %d\n", x);
  }
  for (int k = 0; k <= 1; k++) std::printf("inlined %d %lld\n", k, (long long)inlined(k));
  try {
    inlined(4);
  } catch (const std::exception &e) {
    std::printf("inlined 4 %s\n", e.what());
  }
  try {
    mixed(4);
  } catch (const std::exception &e) {
    std::printf("mixed %s\n", e.what());
  }
  std::printf("nothrow %lld\n", (long long)nothrow(0));
  return 0;
}
"#;

const WANT: &str = "typed 0 0
typed 1 107
typed 2 220
typed 3 330
typed 4 400
base_only 330
base_only 330
propagated 7
inlined 0 0
note 1
inlined 1 507
note 4
inlined 4 boom
note 4
mixed boom
nothrow 0
";

#[test]
fn cxx_catch_clauses_run_with_the_cxx_personality() {
    require_cc!();
    let t = common::test_triple();
    if !itanium(&t) {
        eprintln!("skipping: no Itanium C++ unwinding on {t}");
        return;
    }
    for (tag, opt) in [
        ("cxx_eh0", forge::OptLevel::O0),
        ("cxx_eh1", forge::OptLevel::O1),
        ("cxx_eh2", forge::OptLevel::O2),
        ("cxx_eh3", forge::OptLevel::O3),
    ] {
        let driver = common::build_driver(tag, IR, CPP, opt, "cpp");
        let out = driver.output_within(&[], Duration::from_secs(60));
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "{tag}: {:?}\n{stdout}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
        assert_eq!(stdout, WANT, "{tag}");
        // `throw()`: the personality hands the exception to the pad (which
        // notes it) with the filter's selector; the pad ends the program.
        // A table it cannot read would end it before the pad.
        let out = driver.output_within(&["nothrow"], Duration::from_secs(60));
        assert!(!out.status.success(), "{tag}: an exception got through throw()");
        assert_eq!(String::from_utf8_lossy(&out.stdout), "before\nnote 1\n", "{tag}");
    }
}

/// The same module for every Itanium target, x86-64 and ELF included (not
/// run here): the type table refers to each `typeinfo`, and both
/// personality routines stay in the unwind tables.
#[test]
fn cxx_tables_on_every_itanium_target() {
    use object::{Object, ObjectSection, ObjectSymbol, RelocationTarget};
    for triple in ["aarch64-apple-darwin", "x86_64-apple-darwin", "aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"] {
        let opts = forge::CompileOptions {
            triple: triple.into(),
            opt_level: forge::OptLevel::O2,
            verify: true,
            threads: 1,
            ..forge::CompileOptions::default()
        };
        let bytes = common::compile_ir_with(IR, &opts);
        let file = object::File::parse(&*bytes).unwrap();
        let mut targets = std::collections::BTreeSet::new();
        for section in file.sections() {
            for (_, r) in section.relocations() {
                if let RelocationTarget::Symbol(i) = r.target() {
                    targets.insert(file.symbol_by_index(i).unwrap().name().unwrap().to_string());
                }
            }
        }
        for want in ["__gxx_personality_v0", "rust_eh_personality", "_ZTIi", "_ZTI4Base", "_ZTI7Derived"] {
            assert!(targets.iter().any(|t| t.ends_with(want)), "{triple}: nothing refers to {want}: {targets:?}");
        }
        // ELF has a section per function's table.
        let data: Vec<u8> = file
            .sections()
            .filter(|s| s.name().is_ok_and(|n| n.starts_with(".gcc_except_table") || n == "__gcc_except_tab"))
            .flat_map(|s| s.data().unwrap().to_vec())
            .collect();
        // Tables with typed entries (indirect, pc-relative, 4 bytes), and
        // Rust's cleanup table, without a type table.
        assert!(data.windows(2).any(|w| w == [0xff, 0x9b]), "{triple}: no typed table");
        assert!(data.windows(3).any(|w| w == [0xff, 0xff, 0x01]), "{triple}: no cleanup table");
        if triple.ends_with("linux-gnu") {
            // One CIE per personality routine.
            let eh_frame = file.section_by_name(".eh_frame").unwrap().data().unwrap();
            assert!(eh_frame.windows(5).filter(|w| *w == b"zPLR\0").count() >= 2, "{triple}");
        }
    }
}
