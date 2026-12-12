//! Bounds-checked slice loops (0xtlt/forge#191): packed float ops on x86-64 and AArch64, and panics after the same stores.

mod common;

use std::process::Command;

/// `for i in 0..buf.len() { buf[i] = first[i] + s * (second[i] - first[i]) }` as rustc lowers it, `s` = `buf[i]` (`alpha`) or 0.375.
fn kernel(ty: &str, alpha: bool) -> String {
    let (sh, d) = match ty {
        "f64" => (3, "fconst.f64 0x3fd8000000000000"),
        _ => (2, "fconst.f32 0x3ec00000"),
    };
    let scale = if alpha { format!("load.{ty} notrap pd") } else { d.to_string() };
    format!(
        r#"
decl @panic_bounds(i64, i64) import
func @kernel(i64, i64, i64, i64, i64, i64) export {{
  noalias_args 0 2 4
block0(buf: i64, nbuf: i64, a: i64, na: i64, b: i64, nb: i64):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ugt nbuf, i
  brif go, block4, block5
block2:
  sh = iconst.i64 {sh}
  off = ishl i, sh
  pa = iadd a, off
  x = load.{ty} notrap pa
  okb = icmp ugt nb, i
  brif okb, block3, block6
block3:
  pb = iadd b, off
  y = load.{ty} notrap pb
  pd = iadd buf, off
  diff = fsub y, x
  s = {scale}
  m = fmul s, diff
  r = fadd x, m
  store notrap r, pd
  jump block1(next)
block4:
  one = iconst.i64 1
  next = iadd i, one
  oka = icmp ugt na, i
  brif oka, block2, block7
block5:
  return
block6: cold
  call @panic_bounds(i, nb)
  trap 1
block7: cold
  call @panic_bounds(i, na)
  trap 1
}}
"#
    )
}

fn llvm_objdump() -> Option<String> {
    let ok = |p: &str| Command::new(p).arg("--version").output().is_ok_and(|o| o.status.success());
    if ok("llvm-objdump") {
        return Some("llvm-objdump".into());
    }
    let sysroot = Command::new("rustc").args(["--print", "sysroot"]).output().ok()?;
    let p = format!("{}/lib/rustlib/{}/bin/llvm-objdump", String::from_utf8(sysroot.stdout).ok()?.trim(), forge::Triple::host().text);
    ok(&p).then_some(p)
}

/// The disassembly of `ir` compiled at O3 for `triple` (empty without `llvm-objdump`).
fn disassemble(ir: &str, triple: &str) -> String {
    let m = forge::ir::parse::parse_module(ir).unwrap();
    let opts =
        forge::CompileOptions { triple: triple.into(), opt_level: forge::OptLevel::O3, verify: true, threads: 1, ..Default::default() };
    let obj = forge::compile_module(m, &opts).unwrap_or_else(|e| panic!("{triple}: {e}"));
    let Some(od) = llvm_objdump() else {
        eprintln!("skipping the disassembly checks: no llvm-objdump");
        return String::new();
    };
    let path = common::tmpdir().join(format!("vec-guard-{}-{triple}.o", std::process::id()));
    std::fs::write(&path, obj).unwrap();
    let out = Command::new(od).args(["-d", "--no-show-raw-insn"]).arg(&path).output().unwrap();
    let _ = std::fs::remove_file(&path);
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn bounds_checked_lerp_emits_packed_float_ops_on_x86_64_and_aarch64() {
    for (ty, x86, arm) in [("f64", ["subpd", "mulpd", "addpd"], ".2d"), ("f32", ["subps", "mulps", "addps"], ".4s")] {
        for alpha in [false, true] {
            let ir = kernel(ty, alpha);
            let dis = disassemble(&ir, "x86_64-unknown-linux-gnu");
            if !dis.is_empty() {
                for op in x86 {
                    let packed = |l: &str| l.split_whitespace().nth(1).is_some_and(|m| m == op || m == format!("v{op}"));
                    assert!(dis.lines().any(packed), "{ty} {op}:\n{dis}");
                }
            }
            let dis = disassemble(&ir, "aarch64-unknown-linux-gnu");
            if !dis.is_empty() {
                for op in ["fsub", "fmul", "fadd"] {
                    assert!(dis.lines().any(|l| l.contains(op) && l.contains(arm)), "{ty} {op}{arm}:\n{dis}");
                }
            }
        }
    }
}

const DRIVER: &str = r#"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
// `long long`, not `long`: the kernel takes i64s, and `long` is 32 bits on Windows.
void kernel(double *buf, long long nbuf, const double *a, long long na, const double *b, long long nb);
static double buf[64], a[64], b[64];
static long long cur;
static void dump(void) {
  for (long long k = 0; k < cur; k++) { unsigned long long u; memcpy(&u, &buf[k], 8); printf(" %016llx", u); }
  printf("\n");
}
void panic_bounds(long long i, long long n) { printf("panic %lld %lld:", i, n); dump(); exit(0); }
int main(int argc, char **argv) {
  long long n = atoll(argv[1]), na = atoll(argv[2]), nb = atoll(argv[3]);
  for (long long k = 0; k < 64; k++) { buf[k] = (k % 3) * 0.5; a[k] = 2.0 + k * 0.25; b[k] = 4.0 - k; }
  if (argc > 4) { buf[0] = 0.0; buf[1] = 0.5; buf[2] = 1.0; a[0] = a[1] = a[2] = 2.0; b[0] = b[1] = 4.0; }
  cur = n;
  kernel(buf, n, a, na, b, nb);
  printf("ok:"); dump();
  return 0;
}
"#;

/// What the scalar loop prints for `(n, na, nb)`: the buffer when it returns or when the first failing check panics.
fn expected(n: usize, na: usize, nb: usize, medic: bool) -> String {
    let mut buf: Vec<f64> = (0..64).map(|k| (k % 3) as f64 * 0.5).collect();
    let mut a: Vec<f64> = (0..64).map(|k| 2.0 + k as f64 * 0.25).collect();
    let mut b: Vec<f64> = (0..64).map(|k| 4.0 - k as f64).collect();
    if medic {
        buf[..3].copy_from_slice(&[0.0, 0.5, 1.0]);
        a[..3].copy_from_slice(&[2.0; 3]);
        b[..2].copy_from_slice(&[4.0; 2]);
    }
    let dump = |buf: &[f64]| buf[..n].iter().map(|x| format!(" {:016x}", x.to_bits())).collect::<String>();
    for i in 0..n {
        if i >= na || i >= nb {
            return format!("panic {i} {}:{}\n", if i >= na { na } else { nb }, dump(&buf));
        }
        buf[i] = a[i] + buf[i] * (b[i] - a[i]);
    }
    format!("ok:{}\n", dump(&buf))
}

#[test]
fn a_failing_bounds_check_panics_after_the_same_stores() {
    require_cc!();
    if !common::native() {
        return;
    }
    let driver = common::build_driver("vec_guard", &kernel("f64", true), DRIVER, forge::OptLevel::O3, "c");
    // buffer = [0.0, 0.5, 1.0], first = [2.0; 3], second = [4.0; 2]: the panic at 2 leaves [2.0, 3.0, 1.0].
    let out = driver.run(&["3", "3", "2", "medic"]);
    assert_eq!(out, format!("panic 2 2: {:016x} {:016x} {:016x}\n", 2.0f64.to_bits(), 3.0f64.to_bits(), 1.0f64.to_bits()));
    assert_eq!(out, expected(3, 3, 2, true));
    for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 33, 63] {
        let short = n.saturating_sub(1);
        for (na, nb) in [(n, n), (64, 64), (n, short), (short, n), (0, n), (n, 0), (64, n / 2), (n / 2 + 1, 64)] {
            let args = [n.to_string(), na.to_string(), nb.to_string()];
            let args: Vec<&str> = args.iter().map(String::as_str).collect();
            assert_eq!(driver.run(&args), expected(n, na, nb, false), "{args:?}");
        }
    }
}
