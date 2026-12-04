//! Stack protector, executed: a protected function returns normally, and a
//! stack buffer overflow that reaches the canary ends in
//! `__stack_chk_fail` (SIGABRT) before the function returns through its
//! smashed frame. Runs for the test target and, on Apple silicon, also for
//! x86-64 under Rosetta 2.

mod common;

use std::path::PathBuf;
use std::process::{Command, Output};

const IR: &str = r#"
func @copy_in(i64, i64) -> i64 export {
  stack_protector strong
  ss0 = slot 16 align 1
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  memcpy v2, v0, v1
  v3 = load.i64 v2
  return v3
}
func @pick(i64) -> i64 export {
  stack_protector all
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = icmp slt v0, v1
  brif v2, block1, block2
block1:
  v3 = iconst.i64 1
  return v3
block2:
  return v0
}
func @nested(i64, i64) -> i64 export {
  stack_protector strong
  ss0 = slot 32 align 1
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = iconst.i8 66
  v4 = iconst.i64 32
  memset v2, v3, v4
  v5 = call @copy_in(v0, v1)
  v6 = load.i64 v2+24
  v7 = iadd v5, v6
  return v7
}
"#;

const C: &str = r#"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
int64_t copy_in(const char *src, int64_t len);
int64_t pick(int64_t);
int64_t nested(const char *src, int64_t len);
int main(int argc, char **argv) {
  long n = argc > 1 ? atol(argv[1]) : 16;
  char src[256];
  memset(src, 'A', sizeof src);
  if (argc > 2) {
    printf("nested %llx\n", (unsigned long long)nested(src, n));
  } else {
    int64_t r = copy_in(src, n);
    printf("ok %llx %lld %lld\n", (unsigned long long)r, (long long)pick(-5), (long long)pick(7));
  }
  return 0;
}
"#;

/// Triples to run, with the extra C compiler arguments for each.
fn targets() -> Vec<(String, Vec<String>)> {
    let mut out = vec![(common::test_triple(), common::cc_target_args())];
    let host = forge::Triple::host().text;
    if common::test_triple_override().is_none()
        && host.starts_with("aarch64-apple")
        && Command::new("arch").args(["-x86_64", "/usr/bin/true"]).status().is_ok_and(|s| s.success())
    {
        out.push(("x86_64-apple-darwin".into(), vec!["-arch".into(), "x86_64".into()]));
    }
    out
}

fn build(triple: &str, cc_args: &[String], opt: forge::OptLevel) -> PathBuf {
    let m = forge::ir::parse::parse_module(IR).unwrap();
    forge::ir::verify::verify_module(&m).unwrap();
    let opts = forge::CompileOptions { opt_level: opt, verify: true, threads: 1, triple: triple.to_string(), ..common::options() };
    let obj = forge::compile_module(m, &opts).unwrap();
    let dir = common::tmpdir();
    let tag = format!("stack-protector-{triple}-{opt:?}-{}", std::process::id());
    let (o, c, exe) = (dir.join(format!("{tag}.o")), dir.join(format!("{tag}.c")), dir.join(format!("{tag}.exe")));
    std::fs::write(&o, obj).unwrap();
    std::fs::write(&c, C).unwrap();
    let cc = std::env::var("FORGE_TEST_CC").unwrap_or_else(|_| "cc".into());
    let mut words = cc.split_whitespace();
    let out = Command::new(words.next().unwrap()).args(words).args(cc_args).args(["-O1", "-w", "-o"]).arg(&exe).arg(&c).arg(&o).output().unwrap();
    assert!(out.status.success(), "link failed: {}", String::from_utf8_lossy(&out.stderr));
    let _ = std::fs::remove_file(&o);
    let _ = std::fs::remove_file(&c);
    exe
}

fn run(exe: &PathBuf, args: &[&str]) -> Output {
    if std::env::var_os("FORGE_TEST_RUNNER").is_some() {
        let r = std::env::var("FORGE_TEST_RUNNER").unwrap();
        let mut words = r.split_whitespace();
        Command::new(words.next().unwrap()).args(words).arg(exe).args(args).output().unwrap()
    } else {
        Command::new(exe).args(args).output().unwrap()
    }
}

fn assert_aborted(out: &Output, what: &str) {
    assert!(!out.status.success(), "{what}: the overflow went unnoticed: {}", String::from_utf8_lossy(&out.stdout));
    assert!(out.stdout.is_empty(), "{what}: returned through a smashed frame: {}", String::from_utf8_lossy(&out.stdout));
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        // `__stack_chk_fail` reports and calls `abort()`.
        assert_eq!(out.status.signal(), Some(6), "{what}: expected SIGABRT from __stack_chk_fail, got {:?}", out.status);
    }
}

#[test]
fn canary_overwrite_calls_stack_chk_fail() {
    require_cc!();
    if common::test_triple().contains("windows") {
        // Windows has `__security_check_cookie` and its own failure path.
        return;
    }
    for (triple, cc_args) in targets() {
        for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
            let exe = build(&triple, &cc_args, opt);
            let what = format!("{triple} {opt:?}");
            eprintln!("stack protector: running {what}");
            // In bounds: every protected function returns normally.
            let ok = run(&exe, &["16"]);
            assert!(ok.status.success(), "{what}: {:?} {}", ok.status, String::from_utf8_lossy(&ok.stderr));
            assert_eq!(String::from_utf8_lossy(&ok.stdout), "ok 4141414141414141 1 7\n", "{what}");
            let ok = run(&exe, &["16", "nested"]);
            assert!(ok.status.success(), "{what} nested: {:?}", ok.status);
            assert_eq!(String::from_utf8_lossy(&ok.stdout), format!("nested {:x}\n", 0x4141414141414141u64.wrapping_add(0x4242424242424242)));
            // Past the 16-byte buffer: the canary right above it is
            // overwritten (24 bytes), or the whole frame record too (64).
            for n in ["24", "64"] {
                assert_aborted(&run(&exe, &[n]), &format!("{what} copy_in({n})"));
                assert_aborted(&run(&exe, &[n, "nested"]), &format!("{what} nested({n})"));
            }
            let _ = std::fs::remove_file(&exe);
        }
    }
}
