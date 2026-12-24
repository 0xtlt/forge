//! Calling-convention, tail-call, variadic, Win64/SysV interop, verbatim `\x01`
//! C++ symbol, and ABI-level codegen pattern tests against C/C++.

mod common;

use forge::OptLevel::{O0, O2, O3};
use std::fmt::Write as _;

const SIG: &str = "(i64, i32, i8 sext, i16 zext, f64, f32, i64, i8 zext, i64, i64, f64, i32, i16 sext, f32, i8 sext, i64, f64, f64, f64, f64, f64, f64, f64, f32, i32) -> i64";
const TYS: &[(&str, &str, &str)] = &[
    ("i64", "s", "int64_t"), ("i32", "s", "int32_t"), ("i8", "s", "int8_t"), ("i16", "u", "uint16_t"), ("f64", "f", "double"),
    ("f32", "f", "float"), ("i64", "s", "int64_t"), ("i8", "u", "uint8_t"), ("i64", "s", "int64_t"), ("i64", "s", "int64_t"),
    ("f64", "f", "double"), ("i32", "s", "int32_t"), ("i16", "s", "int16_t"), ("f32", "f", "float"), ("i8", "s", "int8_t"),
    ("i64", "s", "int64_t"), ("f64", "f", "double"), ("f64", "f", "double"), ("f64", "f", "double"), ("f64", "f", "double"),
    ("f64", "f", "double"), ("f64", "f", "double"), ("f64", "f", "double"), ("f32", "f", "float"), ("i32", "s", "int32_t"),
];
const C_ARGS: &str = "-5, -100000, -7, 60000, 2.75, -3.5f, 1234567890123, 250, -1, 42, 1e6, 77, -30000, 9.25f, 100, -99, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.5, -8.25f, -123456";

#[test]
fn many_mixed_args_and_narrow_stack_packing() {
    require_cc!();
    let params: Vec<String> = (0..TYS.len()).map(|k| format!("p{k}")).collect();
    let pdecl = params.iter().zip(TYS).map(|(p, (t, _, _))| format!("{p}: {t}")).collect::<Vec<_>>().join(", ");
    let mut ir = format!("decl @c_weighted{SIG} import\nfunc @ir_weighted{SIG} export {{\nblock0({pdecl}):\n  acc0 = iconst.i64 0\n");
    for (k, ((ty, kind, _), p)) in TYS.iter().zip(&params).enumerate() {
        let x = match (*ty, *kind) {
            ("i64", _) => p.clone(),
            (_, "s") => { writeln!(ir, "  e{k} = sext.i64 {p}").unwrap(); format!("e{k}") }
            (_, "u") => { writeln!(ir, "  e{k} = uext.i64 {p}").unwrap(); format!("e{k}") }
            _ => { writeln!(ir, "  e{k} = ftos_sat.i64 {p}").unwrap(); format!("e{k}") }
        };
        writeln!(ir, "  w{k} = iconst.i64 {}\n  m{k} = imul {x}, w{k}\n  acc{} = iadd acc{k}, m{k}", k + 1, k + 1).unwrap();
    }
    writeln!(ir, "  return acc{}\n}}\nfunc @ir_forward{SIG} export {{\nblock0({pdecl}):\n  r = call @c_weighted({})\n  one = iconst.i64 1\n  r2 = iadd r, one\n  return r2\n}}", TYS.len(), params.join(", ")).unwrap();
    ir += r#"
decl @c_narrow(i64, i64, i64, i64, i64, i64, i64, i64, i8 sext, i16 sext, i8 zext, i32) -> i64 import
func @ir_narrow(i64, i64, i64, i64, i64, i64, i64, i64, i8 sext, i16 sext, i8 zext, i32) -> i64 export {
block0(v0: i64, v1: i64, v2: i64, v3: i64, v4: i64, v5: i64, v6: i64, v7: i64, v8: i8, v9: i16, v10: i8, v11: i32):
  v12 = sext.i64 v8
  v13 = sext.i64 v9
  v14 = uext.i64 v10
  v15 = sext.i64 v11
  k = iconst.i64 1000
  a = imul v12, k
  b = iadd a, v13
  c = imul b, k
  d = iadd c, v14
  e = imul d, k
  f = iadd e, v15
  g = iadd f, v7
  return g
}
func @ir_call_narrow() -> i64 export {
block0:
  z = iconst.i64 0
  v1 = iconst.i8 -3
  v2 = iconst.i16 -300
  v3 = iconst.i8 200
  v4 = iconst.i32 -77
  v5 = iconst.i64 9
  r = call @c_narrow(z, z, z, z, z, z, z, v5, v1, v2, v3, v4)
  return r
}
"#;
    let cparams = TYS.iter().enumerate().map(|(k, (_, _, ct))| format!("{ct} a{k}")).collect::<Vec<_>>().join(", ");
    let cproto = TYS.iter().map(|(_, _, ct)| *ct).collect::<Vec<_>>().join(", ");
    let mut c = format!("#include <stdio.h>\n#include <stdint.h>\nint64_t c_weighted({cparams}) {{\n  int64_t acc = 0;\n");
    for k in 0..TYS.len() { writeln!(c, "  acc += (int64_t)a{k} * {};", k + 1).unwrap(); }
    write!(
        c,
        "  return acc;\n}}\nint64_t ir_weighted({cproto}), ir_forward({cproto});\n\
         int64_t c_narrow(int64_t a0,int64_t a1,int64_t a2,int64_t a3,int64_t a4,int64_t a5,int64_t a6,int64_t a7,int8_t b,int16_t c,uint8_t d,int32_t e){{return (((int64_t)b*1000+c)*1000+d)*1000+e+a7;}}\n\
         int64_t ir_narrow(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int8_t,int16_t,uint8_t,int32_t), ir_call_narrow(void);\n\
         int main(void) {{\n  int64_t a = c_weighted({C_ARGS}), n0 = c_narrow(0,0,0,0,0,0,0,9,-3,-300,200,-77);\n\
           printf(\"%d %d %d %d\\n\", a==ir_weighted({C_ARGS}), a==ir_forward({C_ARGS})-1, n0==ir_narrow(0,0,0,0,0,0,0,9,-3,-300,200,-77), n0==ir_call_narrow());\n}}\n"
    )
    .unwrap();
    assert_eq!(common::run("many_args", &ir, &c), "1 1 1 1\n");
}

#[test]
fn narrow_returns_sret_multi_indirect_recursion_and_variadics() {
    require_cc!();
    let ir = r#"
decl @c_pair() -> i64, i64 import
decl @c_fpair() -> f64, f64 import
decl @c_add3(i64, i64, i64) -> i64 import
decl @snprintf(i64, i64, i64, ... i64, f64, i32, i64) -> i32 import
decl @strlen(i64) -> i64 import
decl @puts(i64) -> i32 import
data @fmt local rodata align 1 = "%lld|%.3f|%d|%s\00"
data @hello local rodata align 1 = "hello from forge\00"
data @environ import data align 8 zero 8
func @ret_s8(i64) -> i8 sext export {
block0(v0: i64):
  v1 = trunc.i8 v0
  return v1
}
func @ret_u16(i64) -> i16 zext export {
block0(v0: i64):
  v1 = trunc.i16 v0
  return v1
}
func @sret(i64 sret, i64) export {
block0(v0: i64, v1: i64):
  store v1, v0
  v2 = iconst.i64 1
  v3 = iadd v1, v2
  store v3, v0+8
  v4 = iadd v3, v2
  store v4, v0+16
  return
}
func @pair(i64) -> i64, i64 export {
block0(v0: i64):
  v1 = iconst.i64 3
  v2 = imul v0, v1
  return v0, v2
}
func @mixed(i64, f64) -> i64, f64 export {
block0(v0: i64, v1: f64):
  v2 = fadd v1, v1
  return v0, v2
}
func @use_mixed() -> i64 export {
block0:
  v0 = iconst.i64 -3
  v1 = fconst.f64 0x3ff4000000000000
  v2, v3 = call @mixed(v0, v1)
  v4 = fconst.f64 0x4059000000000000
  v5 = fmul v3, v4
  v6 = ftos_sat.i64 v5
  v7 = iadd v2, v6
  return v7
}
func @use_pairs() -> i64 export {
block0:
  v0, v1 = call @c_pair()
  v2, v3 = call @c_fpair()
  v4 = isub v0, v1
  v5 = fsub v2, v3
  v6 = ftos_sat.i64 v5
  v7 = iadd v4, v6
  return v7
}
func @indirect(i64, i64) -> i64 export {
  sig0 = (i64, i64, i64) -> i64
block0(v0: i64, v1: i64):
  v2 = symbol_addr @c_add3
  v3 = iconst.i64 100
  v4 = call_indirect sig0, v2(v0, v1, v3)
  return v4
}
func @call_ptr(i64, i64) -> i64 export {
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  v2 = call_indirect sig0, v0(v1)
  return v2
}
func @fib(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 2
  v2 = icmp slt v0, v1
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
func @fptr_self() -> i64 export {
block0:
  v0 = symbol_addr @fib
  v1 = iconst.i64 20
  v2 = call @call_ptr(v0, v1)
  return v2
}
func @fmt_it(i64, i64) -> i64 export {
  ss0 = slot 128 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = iconst.i64 128
  v4 = symbol_addr @fmt
  v5 = fconst.f64 0x400921f9f01b866e
  v6 = iconst.i32 -17
  v7 = symbol_addr @hello
  v8 = call @snprintf(v2, v3, v4, v0, v5, v6, v7)
  v9 = call @puts(v2)
  v10 = call @strlen(v2)
  return v10
}
func @env_nonnull() -> i64 export {
block0:
  v0 = symbol_addr @environ
  v1 = load.i64 v0
  v2 = iconst.i64 0
  v3 = icmp ne v1, v2
  v4 = uext.i64 v3
  return v4
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#ifdef _WIN32
#include <stdlib.h>
#ifdef _MSC_VER
#pragma comment(lib, "legacy_stdio_definitions.lib")
#endif
char **test_environment;
#endif
typedef struct { int64_t a, b, c; } S3;
typedef struct { int64_t a, b; } P2;
typedef struct { double a, b; } F2;
int8_t ret_s8(int64_t); uint16_t ret_u16(int64_t); S3 sret(int64_t); P2 pair(int64_t);
int64_t use_mixed(void), use_pairs(void), indirect(int64_t, int64_t), fib(int64_t), fptr_self(void), fmt_it(int64_t, int64_t), env_nonnull(void);
P2 c_pair(void) { return (P2){1000, 1}; }
F2 c_fpair(void) { return (F2){10.5, 0.25}; }
int64_t c_add3(int64_t a, int64_t b, int64_t c) { return a * 10000 + b * 100 + c; }
int main(void) {
#ifdef _WIN32
  test_environment = _environ;
#endif
  S3 s = sret(7); P2 p = pair(14);
  int64_t n = fmt_it(-42, 0); fflush(stdout);
  printf("%d %d %u %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld\n",
         ret_s8(300), ret_s8(200), ret_u16(0x12345678), (long long)s.a, (long long)s.b, (long long)s.c,
         (long long)p.a, (long long)p.b, (long long)use_mixed(), (long long)use_pairs(), (long long)indirect(5, 6),
         (long long)fib(25), (long long)fptr_self(), (long long)n, (long long)env_nonnull());
}
"#;
    let ir = if common::test_triple().contains("-windows-") { ir.replace("@environ", "@test_environment") } else { ir.into() };
    assert_eq!(common::run("abi2", &common::win64::c_fixture(&ir), c), "-42|3.142|-17|hello from forge\n44 -56 22136 7 8 9 14 42 247 1009 50700 75025 6765 30 1\n");
}

#[test]
fn direct_tail_calls() {
    require_cc!();
    let ir = r#"
decl @c_sum8(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 import
decl @c_sum9(i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 import
decl @c_read(i64) -> i64 import
decl @c_low(i64) -> i8 zext import
func @count(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = icmp eq v0, v2
  brif v3, block1, block2
block1:
  return v1
block2:
  v4 = iconst.i64 1
  v5 = isub v0, v4
  v6 = iadd v1, v0
  v7 = call @count(v5, v6)
  return v7
}
func @keep(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = call @c_read(v0)
  v3 = call @c_read(v1)
  v4 = iadd v2, v0
  v5 = iadd v3, v1
  v6 = imul v4, v5
  v7 = call @c_sum8(v0, v1, v2, v3, v4, v5, v6, v0)
  return v7
}
func @nine(i64) -> i64 export {
block0(v0: i64):
  v1 = call @c_sum9(v0, v0, v0, v0, v0, v0, v0, v0, v0)
  return v1
}
func @slot(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  store v0, v1
  v2 = call @c_read(v1)
  return v2
}
func @low(i64) -> i8 zext export {
block0(v0: i64):
  v1 = call @c_low(v0)
  return v1
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t count(int64_t, int64_t), keep(int64_t, int64_t), nine(int64_t), slot(int64_t); uint8_t low(int64_t);
int64_t c_sum8(int64_t a,int64_t b,int64_t c,int64_t d,int64_t e,int64_t f,int64_t g,int64_t h){return a+10*b+100*c+1000*d+10000*e+100000*f+1000000*g+10000000*h;}
int64_t c_sum9(int64_t a,int64_t b,int64_t c,int64_t d,int64_t e,int64_t f,int64_t g,int64_t h,int64_t i){return a+b+c+d+e+f+g+h+2*i;}
int64_t c_read(int64_t x){return x>1000?*(int64_t*)x+1:x+1;}
uint8_t c_low(int64_t x){return (uint8_t)x;}
int main(void){printf("%lld %lld %lld %lld %u\n",(long long)count(10000000,0),(long long)keep(1,2),(long long)nine(3),(long long)slot(41),low(0x1ff));}
"#;
    common::run_opts("tail", ir, c, &[O0, O2], "50000005000000 25533221 30 42 255\n");
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        for f in ["keep", "low"] { assert!(common::func_body(&dis, f).unwrap().contains("\tb\t"), "{f}:\n{dis}"); }
        assert!(!common::func_body(&dis, "count").unwrap().contains("\tbl\t"), "{dis}");
        for f in ["nine", "slot"] { assert!(!common::func_body(&dis, f).unwrap().contains("\tb\t"), "{f}:\n{dis}"); }
    }
}

/// Direct-threaded indirect sibling tail-call interpreter: 4-arg form (all ABIs
/// incl. Win64) + 7-arg `wasmi`-shaped `(i64*6, f64)` form (SysV & AArch64).
#[test]
fn indirect_tail_calls_narrow_and_wide() {
    require_cc!();
    let mut exp_acc = 0i64;
    for _ in 0..=100_000 { exp_acc = (exp_acc + 5) ^ 3; }
    let exp_self: i64 = 300_000 * 300_001 / 2;
    let is_win = cfg!(target_os = "windows") || common::test_triple().contains("windows");

    for wide in [false, true] {
        if wide && is_win { continue; }
        let (sig, extra_p, extra_a, use_slot_ir, halt_extra) = if wide {
            ("(i64, i64, i64, i64, i64, i64, f64) -> i8 zext", ", a0: i64, a1: i64, f0: f64", ", a0, a1, f0", "  use_slot = icmp ne a0, z", "  store f0, st+8\n  store a1, st+16")
        } else {
            ("(i64, i64, i64, i64) -> i8 zext", "", "", "  f = load.i64 st+8\n  use_slot = icmp ne f, z", "")
        };
        let extra_fns = if wide {
            ""
        } else {
            "decl @c_bump(i64) -> i64 import\n\
             func @self_pass(i64, i64, i64) -> i64 export {\n  sig0 = (i64, i64, i64) -> i64\nblock0(fp: i64, n: i64, acc: i64):\n  z = iconst.i64 0\n  done = icmp eq n, z\n  brif done, block1, block2\nblock1:\n  return acc\nblock2:\n  k1 = iconst.i64 1\n  n2 = isub n, k1\n  acc2 = iadd acc, n\n  r = call_indirect sig0, fp(fp, n2, acc2)\n  return r\n}\n\
             func @saved_callee_large_frame(i64, i64, i64) -> i64 export {\n  ss0 = slot 8192 align 16\n  sig0 = (i64, i64, i64) -> i64\nblock0(fp: i64, a: i64, b: i64):\n  z = iconst.i64 0\n  bad = icmp slt a, z\n  brif bad, block_err, block_go\nblock_err:\n  p = stack_addr ss0\n  store b, p\n  v = call @c_read_ptr(p)\n  return v\nblock_go:\n  a2 = call @c_bump(a)\n  b2 = call @c_bump(b)\n  r = call_indirect sig0, fp(fp, a2, b2)\n  return r\n}\n\
             func @escaping_ind(i64, i64) -> i64 export {\n  ss0 = slot 8 align 8\n  sig0 = (i64) -> i64\nblock0(fp: i64, x: i64):\n  p = stack_addr ss0\n  store x, p\n  r = call_indirect sig0, fp(p)\n  return r\n}\n"
        };
        let ir = format!(
            "decl @c_read_ptr(i64) -> i64 import\ndecl @c_sret_add(i64 sret, i64, i64) import\n{extra_fns}\
             func @local_nocap(i64, i64) -> i64 local {{\nblock0(p: i64, k: i64):\n  v = load.i64 p\n  s = iadd v, k\n  return s\n}}\n\
             func @op_add{sig} export {{\n  sig0 = {sig}\nblock0(ip: i64, st: i64, acc: i64, left: i64{extra_p}):\n  imm = load.i64 ip+8\n  acc2 = iadd acc, imm\n  k16 = iconst.i64 16\n  ip2 = iadd ip, k16\n  next = load.i64 ip2\n  r = call_indirect sig0, next(ip2, st, acc2, left{extra_a})\n  nn = nonnull.i8 r\n  return nn\n}}\n\
             func @op_xor{sig} export {{\n  sig0 = {sig}\nblock0(ip: i64, st: i64, acc: i64, left: i64{extra_p}):\n  imm = load.i64 ip+8\n  acc2 = bxor acc, imm\n  k16 = iconst.i64 16\n  ip2 = iadd ip, k16\n  next = load.i64 ip2\n  r = call_indirect sig0, next(ip2, st, acc2, left{extra_a})\n  nn = nonnull.i8 r\n  return nn\n}}\n\
             func @op_branch_checked{sig} export {{\n  ss0 = slot 4096 align 16\n  ss1 = slot 24 align 8\n  sig0 = {sig}\nblock0(ip: i64, st: i64, acc: i64, left: i64{extra_p}):\n  z = iconst.i64 0\n  bad = icmp slt left, z\n  brif bad, block_err, block_ok\nblock_err:\n  ep = stack_addr ss0\n  store left, ep\n  _e = call @c_read_ptr(ep)\n  ce = iconst.i8 2\n  return ce\nblock_ok:\n  done = icmp eq left, z\n  brif done, block_next, block_loop\nblock_next:\n  k16 = iconst.i64 16\n  ip_out = iadd ip, k16\n  next_out = load.i64 ip_out\n  r_out = call_indirect sig0, next_out(ip_out, st, acc, left{extra_a})\n  nn_out = nonnull.i8 r_out\n  return nn_out\nblock_loop:\n  disp = load.i64 ip+8\n  ip_back = iadd ip, disp\n  next_back = load.i64 ip_back\n  k1 = iconst.i64 1\n  left2 = isub left, k1\n{use_slot_ir}\n  brif use_slot, block_slot, block_go(acc)\nblock_slot:\n  sp1 = stack_addr ss1\n  call @c_sret_add(sp1, acc, z)\n  acc_s = call @local_nocap(sp1, z)\n  jump block_go(acc_s)\nblock_go(acc_final: i64):\n  r_back = call_indirect sig0, next_back(ip_back, st, acc_final, left2{extra_a})\n  nn_back = nonnull.i8 r_back\n  return nn_back\n}}\n\
             func @op_halt{sig} export {{\nblock0(ip: i64, st: i64, acc: i64, left: i64{extra_p}):\n  store acc, st\n{halt_extra}\n  ok = iconst.i8 1\n  return ok\n}}\n"
        );
        let c = if wide {
            r#"
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <pthread.h>
uint8_t op_add(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,double), op_xor(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,double),
        op_branch_checked(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,double), op_halt(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,double);
struct big_ret { int64_t a, b, c; };
int64_t c_read_ptr(int64_t p) { return *(int64_t *)p + 7; }
struct big_ret c_sret_add(int64_t a, int64_t b) { return (struct big_ret){a + b, a, b}; }
struct st { int64_t acc; double f0; int64_t a1; };
struct res { uint8_t sf, ss; int64_t af, as, a1; double f; };
static void *run(void *arg) {
  struct res *o = arg;
  int64_t code[8] = {(int64_t)(uintptr_t)op_add,5,(int64_t)(uintptr_t)op_xor,3,(int64_t)(uintptr_t)op_branch_checked,-32,(int64_t)(uintptr_t)op_halt,0};
  struct st s1 = {0}, s2 = {0};
  o->sf = op_add((int64_t)(uintptr_t)code,(int64_t)(uintptr_t)&s1,0,100000,0,11,3.5); o->af = s1.acc; o->a1 = s1.a1; o->f = s1.f0;
  o->ss = op_add((int64_t)(uintptr_t)code,(int64_t)(uintptr_t)&s2,0,100000,1,11,3.5); o->as = s2.acc;
  return 0;
}
int main(void) {
  struct res r = {0}; pthread_attr_t a; pthread_t t; pthread_attr_init(&a);
  if (pthread_attr_setstacksize(&a, 256*1024) || pthread_create(&t, &a, run, &r)) abort();
  pthread_join(t, 0); pthread_attr_destroy(&a);
  printf("%u %u %lld %lld %lld %.1f\n", r.sf, r.ss, (long long)r.af, (long long)r.as, (long long)r.a1, r.f);
}
"#
        } else {
            r#"
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#ifndef _WIN32
#include <pthread.h>
#endif
uint8_t op_add(int64_t,int64_t,int64_t,int64_t), op_xor(int64_t,int64_t,int64_t,int64_t),
        op_branch_checked(int64_t,int64_t,int64_t,int64_t), op_halt(int64_t,int64_t,int64_t,int64_t);
int64_t self_pass(int64_t,int64_t,int64_t), saved_callee_large_frame(int64_t,int64_t,int64_t), escaping_ind(int64_t,int64_t);
struct big_ret { int64_t a, b, c; };
int64_t c_bump(int64_t x) { return x + 3; }
int64_t c_read_ptr(int64_t p) { return *(int64_t *)p + 7; }
struct big_ret c_sret_add(int64_t a, int64_t b) { return (struct big_ret){a + b, a, b}; }
static int64_t target_sum(int64_t fp, int64_t a, int64_t b) { (void)fp; return a * 10 + b; }
struct st { int64_t acc, use_slot; };
struct res { uint8_t sf, ss; int64_t af, as, self; };
static void *run(void *arg) {
  struct res *o = arg;
  int64_t code[8] = {(int64_t)(uintptr_t)op_add,5,(int64_t)(uintptr_t)op_xor,3,(int64_t)(uintptr_t)op_branch_checked,-32,(int64_t)(uintptr_t)op_halt,0};
  struct st s1 = {0,0}, s2 = {0,1};
  o->sf = op_add((int64_t)(uintptr_t)code,(int64_t)(uintptr_t)&s1,0,100000); o->af = s1.acc;
  o->ss = op_add((int64_t)(uintptr_t)code,(int64_t)(uintptr_t)&s2,0,100000); o->as = s2.acc;
  o->self = self_pass((int64_t)(uintptr_t)self_pass, 300000, 0);
  return 0;
}
int main(void) {
  struct res r = {0};
#ifndef _WIN32
  pthread_attr_t a; pthread_t t; pthread_attr_init(&a);
  if (pthread_attr_setstacksize(&a, 256*1024) || pthread_create(&t, &a, run, &r)) abort();
  pthread_join(t, 0); pthread_attr_destroy(&a);
#else
  run(&r);
#endif
  printf("%u %u %lld %lld %lld %lld %lld\n", r.sf, r.ss, (long long)r.af, (long long)r.as, (long long)r.self,
         (long long)saved_callee_large_frame((int64_t)(uintptr_t)target_sum, 4, 5), (long long)escaping_ind((int64_t)(uintptr_t)c_read_ptr, 35));
}
"#
        };
        let want = if wide { format!("1 1 {exp_acc} {exp_acc} 11 3.5\n") } else { format!("1 1 {exp_acc} {exp_acc} {exp_self} 78 42\n") };
        common::run_opts(if wide { "ind_tail_wide" } else { "ind_tail" }, &ir, c, &[O2, O3], &want);
        let dis = common::disasm_ir(&ir);
        if !dis.is_empty() {
            let has_tail = |s: &str| if common::aarch64() { s.contains("\tbr\t") } else { s.contains("jmpq\t*") || s.contains("jmp\t*") };
            let has_call = |s: &str| if common::aarch64() { s.contains("\tblr\t") } else { s.contains("callq\t*") || s.contains("call\t*") };
            let fns: &[&str] = if wide { &["op_add", "op_xor"] } else { &["op_add", "op_xor", "self_pass", "saved_callee_large_frame"] };
            for f in fns { let b = common::func_body(&dis, f).unwrap(); assert!(has_tail(b) && !has_call(b), "{f}:\n{b}"); }
            if !wide {
                let b = common::func_body(&dis, "escaping_ind").unwrap();
                assert!(has_call(b) && !has_tail(b), "escaping_ind:\n{b}");
            }
        }
    }
}

/// Batched ABI/codegen-pattern suite: known zero-extensions, sign-extending
/// byte/half loads, float bitcasts from memory, narrow range compares, 3-way
/// comparisons (including mask constants & constant-left), neighbouring-constant
/// selects, variable bit tests, and fastpath splitting.
#[test]
fn abi_codegen_patterns_extensions_compares_and_fastpath() {
    require_cc!();
    let cmp3k = |name: &str, ty: &str, k: u64| {
        format!(
            "func @{name}({ty}) -> i64 export {{\nblock0(a: {ty}):\n  k = iconst.{ty} {k}\n  g = icmp ugt a, k\n  l = icmp ult a, k\n  ge = uext.{ty} g\n  le = uext.{ty} l\n  d = isub ge, le\n{}}}\n",
            if ty == "i64" { "  return d\n" } else { "  r = sext.i64 d\n  return r\n" }
        )
    };
    let ir = format!(
        r#"
decl @c_flag(i64) -> i8 zext import
decl @c_kind(i64) -> i8 zext import
func @zx_sub(i32, i32) -> i64 export {{
block0(a: i32, b: i32):
  d = isub a, b
  e = uext.i64 d
  k = iconst.i64 1
  r = iadd e, k
  return r
}}
func @zx_call(i64) -> i64 export {{
block0(x: i64):
  f = call @c_flag(x)
  brif f, block1, block2
block1:
  v1 = iconst.i64 10
  return v1
block2:
  v2 = iconst.i64 20
  return v2
}}
func @zx_param(i8 zext, i64) -> i64 export {{
block0(f: i8, x: i64):
  z = iconst.i8 0
  c = icmp eq f, z
  brif c, block1, block2
block1:
  return x
block2:
  k = iconst.i64 7
  r = iadd x, k
  return r
}}
func @zx_not_or(i8 zext, i8 zext, i64) -> i64 export {{
block0(a: i8, b: i8, x: i64):
  o = iconst.i8 1
  na = bxor a, o
  e = bor na, b
  brif e, block1, block2
block1:
  return x
block2:
  k = iconst.i64 7
  r = iadd x, k
  return r
}}
func @cont_byte(i64) -> i64 export {{
block0(p: i64):
  b = load.i8 p
  k = iconst.i8 192
  c = icmp slt b, k
  brif c, block1, block2
block1:
  v1 = iconst.i64 1
  return v1
block2:
  v2 = iconst.i64 2
  return v2
}}
func @neg_half(i64) -> i64 export {{
block0(p: i64):
  h = load.i16 p+2
  k = iconst.i16 65236
  c = icmp sge h, k
  brif c, block1, block2
block1:
  v1 = iconst.i64 1
  return v1
block2:
  v2 = iconst.i64 2
  return v2
}}
func @stored_between_b(i64) -> i64 export {{
block0(p: i64):
  b = load.i8 p
  z = iconst.i8 0
  k = iconst.i8 192
  c = icmp slt b, k
  store z, p
  brif c, block1, block2
block1:
  v1 = iconst.i64 1
  return v1
block2:
  v2 = iconst.i64 2
  return v2
}}
func @fbits(i64) -> i64 export {{
block0(p: i64):
  x = load.f64 p+8
  b = bitcast.i64 x
  return b
}}
func @fbits32(i64) -> i32 export {{
block0(p: i64):
  x = load.f32 p
  b = bitcast.i32 x
  return b
}}
func @from_bits(i64) -> f64 export {{
block0(p: i64):
  x = load.i64 p
  b = bitcast.f64 x
  return b
}}
func @stored_between_f(i64) -> i64 export {{
block0(p: i64):
  x = load.f64 p
  z = iconst.i64 0
  store z, p
  b = bitcast.i64 x
  return b
}}
func @is_digit(i64) -> i64 export {{
block0(p: i64):
  b = load.i8 p
  k48 = iconst.i8 48
  d = isub b, k48
  k10 = iconst.i8 10
  c = icmp ult d, k10
  brif c, block1, block2
block1:
  v1 = iconst.i64 1
  return v1
block2:
  v2 = iconst.i64 0
  return v2
}}
func @not_upper(i64) -> i64 export {{
block0(p: i64):
  b = load.i8 p
  km = iconst.i8 191
  d = iadd b, km
  k25 = iconst.i8 25
  c = icmp ugt d, k25
  brif c, block1, block2
block1:
  v1 = iconst.i64 1
  return v1
block2:
  v2 = iconst.i64 0
  return v2
}}
func @hi_nibble(i64) -> i64 export {{
block0(p: i64):
  b = load.i8 p
  k4 = iconst.i8 4
  h = ushr b, k4
  k3 = iconst.i8 3
  c = icmp eq h, k3
  brif c, block1, block2
block1:
  v1 = iconst.i64 1
  return v1
block2:
  v2 = iconst.i64 0
  return v2
}}
func @wrap_range(i64) -> i64 export {{
block0(p: i64):
  b = load.i8 p
  k250 = iconst.i8 250
  d = isub b, k250
  k10 = iconst.i8 10
  c = icmp ult d, k10
  brif c, block1, block2
block1:
  v1 = iconst.i64 1
  return v1
block2:
  v2 = iconst.i64 0
  return v2
}}
func @sw_call(i64) -> i64 export {{
block0(x: i64):
  k = call @c_kind(x)
  switch k, block3 [0: block1, 7: block2]
block1:
  v1 = iconst.i64 10
  return v1
block2:
  v2 = iconst.i64 20
  return v2
block3:
  v3 = iconst.i64 30
  return v3
}}
func @sw_word(i32) -> i64 export {{
block0(x: i32):
  switch x, block3 [0: block1, 4294967295: block2]
block1:
  v1 = iconst.i64 10
  return v1
block2:
  v2 = iconst.i64 20
  return v2
block3:
  v3 = iconst.i64 30
  return v3
}}
func @cmp3(i64, i64) -> i64 export {{
block0(a: i64, b: i64):
  g = icmp sgt a, b
  l = icmp slt a, b
  d = isub g, l
  r = sext.i64 d
  return r
}}
func @ucmp3(i32, i32) -> i64 export {{
block0(a: i32, b: i32):
  l = icmp ult b, a
  g = icmp ult a, b
  le = uext.i32 l
  ge = uext.i32 g
  d = isub le, ge
  r = sext.i64 d
  return r
}}
func @neg_br(i64) -> i64 export {{
block0(x: i64):
  k = iconst.i64 9223372036854775807
  c = icmp ugt x, k
  brif c, block1, block2
block1:
  v1 = iconst.i64 1
  return v1
block2:
  v2 = iconst.i64 0
  return v2
}}
func @nonneg_val(i32) -> i64 export {{
block0(x: i32):
  k = iconst.i32 2147483647
  c = icmp uge k, x
  r = uext.i64 c
  return r
}}
func @sel_inc(i64, i64) -> i64 export {{
block0(a: i64, b: i64):
  c = icmp ult a, b
  x = iconst.i64 1
  y = iconst.i64 2
  r = select c, x, y
  return r
}}
func @sel_dec(i32, i32) -> i32 export {{
block0(a: i32, b: i32):
  c = icmp ult a, b
  x = iconst.i32 41
  y = iconst.i32 40
  r = select c, x, y
  return r
}}
func @sel_byte(i64, i64) -> i64 export {{
block0(a: i64, b: i64):
  c = icmp eq a, b
  x = iconst.i8 254
  y = iconst.i8 255
  r = select c, x, y
  z = uext.i64 r
  return z
}}
func @sel_inv(i64, i64) -> i64 export {{
block0(a: i64, b: i64):
  c = icmp slt a, b
  x = iconst.i64 12345
  y = iconst.i64 -12346
  r = select c, x, y
  return r
}}
func @sel_neg(i32, i32) -> i32 export {{
block0(a: i32, b: i32):
  c = icmp sgt a, b
  x = iconst.i32 7
  y = iconst.i32 -7
  r = select c, x, y
  return r
}}
func @sel_one(i64, i64) -> i64 export {{
block0(a: i64, b: i64):
  c = icmp ult a, b
  x = iconst.i64 1
  r = select c, a, x
  s = select c, x, b
  t = iadd r, s
  return t
}}
func @sel_ones(i64, i64) -> i64 export {{
block0(a: i64, b: i64):
  c = icmp ult a, b
  x = iconst.i64 -1
  r = select c, x, b
  return r
}}
func @var_bit(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  one = iconst.i64 1
  m = ishl one, n
  t = band x, m
  brif t, block1, block2
block1:
  a = iconst.i64 10
  return a
block2:
  b = iconst.i64 20
  return b
}}
func @var_bit32(i32, i32) -> i32 export {{
block0(x: i32, n: i32):
  one = iconst.i32 1
  m = ishl one, n
  t = band m, x
  z = iconst.i32 0
  c = icmp eq t, z
  brif c, block1, block2
block1:
  a = iconst.i32 7
  return a
block2:
  b = iconst.i32 9
  return b
}}
func @digit_cmp3(i64) -> i64 export {{
block0(p: i64):
  b = load.i8 p
  z = iconst.i8 48
  d = isub b, z
  k = iconst.i8 208
  g = icmp ugt k, d
  l = icmp ult k, d
  ge = uext.i64 g
  le = uext.i64 l
  r = isub ge, le
  return r
}}
{}{}{}{}
"#,
        cmp3k("c16", "i64", 0xffff),
        cmp3k("cmax", "i64", i64::MAX as u64),
        cmp3k("w31", "i32", 0x7fff_ffff),
        cmp3k("w16", "i32", 0x1_0000),
    );
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <inttypes.h>
int64_t zx_sub(int32_t,int32_t), zx_call(int64_t), zx_param(uint8_t,int64_t), zx_not_or(uint8_t,uint8_t,int64_t);
int64_t cont_byte(int8_t*), neg_half(int16_t*), stored_between_b(int8_t*), fbits(double*), stored_between_f(double*);
int32_t fbits32(float*), sel_dec(int32_t,int32_t), sel_neg(int32_t,int32_t), var_bit32(uint32_t,uint32_t);
double from_bits(int64_t*);
int64_t is_digit(uint8_t*), not_upper(uint8_t*), hi_nibble(uint8_t*), wrap_range(uint8_t*), sw_call(int64_t), sw_word(int64_t);
int64_t cmp3(int64_t,int64_t), ucmp3(uint32_t,uint32_t), neg_br(int64_t), nonneg_val(int32_t), digit_cmp3(const uint8_t*);
int64_t sel_inc(int64_t,int64_t), sel_byte(int64_t,int64_t), sel_inv(int64_t,int64_t), sel_one(int64_t,int64_t), sel_ones(int64_t,int64_t), var_bit(uint64_t,uint64_t);
int64_t c16(uint64_t), cmax(uint64_t), w31(uint32_t), w16(uint32_t);
uint8_t c_flag(int64_t x) { return x > 5; }
unsigned c_kind(int64_t x) { return (uint8_t)x; }
#define L(x) (long long)(x)
int main(void) {
  printf("%lld %lld %lld %lld %lld %lld %lld %lld %lld %lld\n", L(zx_sub(1,2)), L(zx_sub(7,2)), L(zx_call(9)), L(zx_call(1)), L(zx_param(0,100)), L(zx_param(1,100)), L(zx_not_or(0,0,100)), L(zx_not_or(1,0,100)), L(zx_not_or(1,1,100)), L(zx_not_or(0,1,100)));
  int8_t sb[]={-100,5,-64,-65,127}, st[]={-100,5}; int16_t sh[]={0,-300,0,-301,0,7};
  for(int i=0;i<5;i++) printf("%lld ",L(cont_byte(&sb[i])));
  for(int i=0;i<6;i+=2) printf("%lld ",L(neg_half(&sh[i])));
  long long r0=stored_between_b(&st[0]), r1=stored_between_b(&st[1]);
  printf("%lld %lld %d %d\n", r0, r1, st[0], st[1]);
  double d[]={1.0,-2.5}, s=4.0; float f=0.5f; int64_t iv=0x4008000000000000LL; long long rf=stored_between_f(&s);
  printf("%llx %x %g %llx %g\n", L(fbits(d)), fbits32(&f), from_bits(&iv), rf, s);
  uint8_t b[]={'5','/',':',0,255,'0','9','A','Z','@','[',0x30,0x3f,0x40,3,250,5,249};
  for(int i=0;i<7;i++) printf("%lld",L(is_digit(&b[i]))); printf(" ");
  for(int i=3;i<11;i++) printf("%lld",L(not_upper(&b[i]))); printf(" ");
  for(int i=11;i<14;i++) printf("%lld",L(hi_nibble(&b[i]))); printf(" ");
  for(int i=14;i<18;i++) printf("%lld",L(wrap_range(&b[i])));
  printf(" %lld %lld %lld %lld %lld %lld %lld %lld\n", L(sw_call(0)),L(sw_call(7)),L(sw_call(8)),L(sw_call(256)),L(sw_word(0)),L(sw_word(-1)),L(sw_word(5)),L(sw_word(0x7fffffff00000000ll)));
  printf("%lld %lld %lld %lld %lld %lld %lld %lld | %lld %lld %lld %lld %lld %lld %lld %lld\n", L(cmp3(1,2)),L(cmp3(2,2)),L(cmp3(3,2)),L(cmp3(-5,2)),L(ucmp3(1,2)),L(ucmp3(2,2)),L(ucmp3(0xffffffffu,2)),L(ucmp3(0,0xffffffffu)), L(neg_br(-1)),L(neg_br(5)),L(neg_br(INT64_MIN)),L(neg_br(INT64_MAX)),L(nonneg_val(-1)),L(nonneg_val(5)),L(nonneg_val(INT32_MAX)),L(nonneg_val(INT32_MIN)));
  printf("%lld %lld %d %d %lld %lld %lld %lld %d %d %lld %lld %lld %lld\n", L(sel_inc(1,2)),L(sel_inc(2,1)),sel_dec(1,2),sel_dec(2,1),L(sel_byte(3,3)),L(sel_byte(3,4)),L(sel_inv(1,2)),L(sel_inv(2,1)),sel_neg(2,1),sel_neg(1,2),L(sel_one(5,9)),L(sel_one(9,5)),L(sel_ones(1,2)),L(sel_ones(77,2)));
  printf("%lld %lld %lld %lld %lld %lld | %d %d %d %d\n", L(var_bit(5,0)),L(var_bit(5,1)),L(var_bit(5,2)),L(var_bit(1ull<<63,63)),L(var_bit(5,64)),L(var_bit(5,65)),var_bit32(0x80000000u,31),var_bit32(1,32),var_bit32(2,0),var_bit32(2,33));
  uint64_t xs[]={0,1,0xfffe,0xffff,0x10000,0x7ffffffe,0x7fffffff,0x80000000,0x7ffffffffffffffe,0x7fffffffffffffff,0x8000000000000000,~0ull};
  for(int i=0;i<12;i++) printf("%" PRId64 "%" PRId64 "%" PRId64 "%" PRId64 " ", c16(xs[i]), cmax(xs[i]), w31((uint32_t)xs[i]), w16((uint32_t)xs[i]));
  uint8_t ds[]={0,47,48,57,255};
  printf("|"); for(int i=0;i<5;i++) printf(" %" PRId64, digit_cmp3(&ds[i])); printf("\n");
}
"#;
    let want = "4294967296 6 10 20 100 107 100 107 100 100\n\
                1 2 2 1 2 1 2 1 1 2 0 0\n\
                c004000000000000 3f000000 3 4010000000000000 0\n\
                1000011 11110011 110 1100 10 20 30 10 10 20 30 10\n\
                -1 0 1 -1 -1 0 1 -1 | 1 0 1 0 0 1 1 0\n\
                1 2 41 40 254 255 12345 -12346 7 -7 6 6 -1 2\n\
                10 20 10 10 10 20 | 9 9 7 9\n\
                -1-1-1-1 -1-1-1-1 -1-1-1-1 0-1-1-1 1-1-10 1-1-11 1-101 1-111 1-111 1011 11-1-1 1111 | 0 -1 1 1 1\n";
    common::run_opts("abi_patterns", &ir, c, &[O0, O2], want);
    let dis = common::disasm_ir(&ir);
    if !dis.is_empty() {
        let fb = |n: &str| common::func_body(&dis, n).unwrap();
        for f in ["zx_sub", "zx_call", "zx_param", "zx_not_or"] {
            for bad in ["tst\t", "uxtb", "uxtw", "mov\tw", "and\tw"] { assert!(!fb(f).contains(bad), "{f} `{bad}`:\n{}", fb(f)); }
        }
        assert!(fb("cont_byte").contains("ldrsb\t") && fb("neg_half").contains("ldrsh\t") && fb("stored_between_b").contains("sxtb"));
        assert!(!fb("fbits").contains("fmov") && !fb("fbits32").contains("fmov") && !fb("from_bits").contains("fmov") && fb("stored_between_f").contains("fmov"));
        for f in ["is_digit", "not_upper", "hi_nibble", "sw_call", "sw_word"] {
            for bad in ["uxtb", "and\tw", "tst\t", "cmp\tx", "cbz\tx"] { assert!(!fb(f).contains(bad), "{f} `{bad}`:\n{}", fb(f)); }
            assert!(!fb(f).lines().any(|l| l.contains("mov\tw") && !l.contains('#')), "{f}:\n{}", fb(f));
        }
        assert!(fb("wrap_range").contains("uxtb") || fb("wrap_range").contains("and\tw"));
        for f in ["cmp3", "ucmp3"] { assert!(fb(f).contains("csinv") && !fb(f).contains("sub\tw"), "{f}"); }
        assert!((fb("neg_br").contains("#63") || fb("neg_br").contains("#0x3f")) && !fb("neg_br").contains("0x7fff") && !fb("nonneg_val").contains("0x7fff"));
        let sel_dis: String = ["sel_inc", "sel_dec", "sel_byte", "sel_inv", "sel_neg", "sel_one", "sel_ones"].into_iter().map(fb).collect();
        let cnt = |a: &str, b: &str| sel_dis.matches(a).count() + sel_dis.matches(b).count();
        assert_eq!((cnt("csinc", "cinc"), cnt("csinv", "cinv"), cnt("csneg", "cneg")), (5, 2, 1));
        assert!(!sel_dis.contains("csel"));
        for f in ["var_bit", "var_bit32"] {
            let b = fb(f);
            assert!(b.contains("lsr\t") && !b.contains("lsl\t") && !b.contains("and\t") && (b.contains("tbz\t") || b.contains("tbnz\t")), "{f}:\n{b}");
        }
    }

    if common::test_triple().contains("windows") { return; }
    let fp_ir = r#"
decl @c_slow(i64) -> i64 import
func @lookup(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 8
  v3 = icmp ult v1, v2
  brif v3, block1, block2
block1:
  v4 = iadd v0, v1
  return v4
block2:
  v5 = call @c_slow(v1)
  v6 = iadd v5, v0
  v7 = call @c_slow(v6)
  return v7
}
func @fill(i64 sret, i64, i64) export {
block0(v0: i64, v1: i64, v2: i64):
  store v1, v0
  brif v2, block2, block1
block1:
  store v2, v0+8
  store v1, v0+16
  return
block2:
  v3 = call @c_slow(v2)
  store v3, v0+8
  v4 = call @c_slow(v3)
  store v4, v0+16
  return
}
"#;
    let fp_c = r#"
#include <stdio.h>
#include <stdint.h>
typedef struct { int64_t a, b, c; } S3;
int64_t lookup(int64_t, int64_t);
int64_t c_slow(int64_t x) { return x * 3 + 1; }
#if defined(__x86_64__)
S3 *fill(S3 *, int64_t, int64_t);
#define FILL(s, a, b) do { if (fill(&s, a, b) != &s) printf("lost sret\n"); } while (0)
#else
S3 fill(int64_t, int64_t);
#define FILL(s, a, b) s = fill(a, b)
#endif
int main(void) {
  S3 s, t; FILL(s, 5, 0); FILL(t, 5, 7);
  printf("%lld %lld | %lld %lld %lld | %lld %lld %lld\n", (long long)lookup(100,3), (long long)lookup(100,30),
         (long long)s.a,(long long)s.b,(long long)s.c,(long long)t.a,(long long)t.b,(long long)t.c);
}
"#;
    common::run_opts("fastpath", fp_ir, fp_c, &[O0, O2, O3], "103 574 | 5 0 5 | 5 22 67\n");
    let dis = common::disasm_opt(fp_ir, O2);
    if !dis.is_empty() {
        assert!(dis.contains("lookup.slow>:") && dis.contains("fill.slow>:"), "{dis}");
        for name in ["lookup", "fill"] {
            let b = common::func_body(&dis, name).unwrap();
            assert!(!b.contains("bl\t") && !b.contains("[sp") && b.contains("\tb\t"), "{name}:\n{b}");
        }
    }
}

#[test]
fn platform_abi_win64_sysv_va_and_verbatim_x01() {
    require_cc!();
    let triple_str = common::test_triple();
    let triple = forge::Triple::parse(&triple_str).unwrap();

    // 1. MinGW Win64 preserves nonvolatile regs across sysv64 calls.
    if triple_str == "x86_64-pc-windows-gnu" {
        let ir = "decl @clobber() sysv64 import\nfunc @bridge() export {\nblock0:\n  call @clobber()\n  return\n}\n";
        let c = "#include <stdio.h>\n#include <stdint.h>\n#include <emmintrin.h>\nextern void bridge(void);\n__attribute__((sysv_abi,noinline)) void clobber(void){__asm__ volatile(\"xor %%esi,%%esi;xor %%edi,%%edi;pxor %%xmm6,%%xmm6;pxor %%xmm15,%%xmm15\":::\"rsi\",\"rdi\",\"xmm6\",\"xmm15\");}\nint main(void){register uint64_t a __asm__(\"rsi\")=41,b __asm__(\"rdi\")=42;register __m128i x __asm__(\"xmm6\")=_mm_set1_epi32(43),y __asm__(\"xmm15\")=_mm_set1_epi32(44);__asm__ volatile(\"\":\"+r\"(a),\"+r\"(b),\"+x\"(x),\"+x\"(y));bridge();__asm__ volatile(\"\":\"+r\"(a),\"+r\"(b),\"+x\"(x),\"+x\"(y));printf(\"%d\\n\",a==41&&b==42&&_mm_cvtsi128_si32(x)==43&&_mm_cvtsi128_si32(y)==44);}\n";
        assert_eq!(common::run("mixed_sysv_clobbers", ir, c).trim(), "1");
    }

    // 2. Non-COFF: verbatim \x01 C++ mangled symbols.
    if triple.format != forge_codegen::BinaryFormat::Coff {
        let pfx = if triple.format == forge_codegen::BinaryFormat::MachO { "_" } else { "" };
        let (sfn, sdata) = (format!("\x01{pfx}_ZN10ForgePaint8setColorEj"), format!("\x01{pfx}_ZN10ForgePaint10kInitColorE"));
        let ir = format!("decl @{sfn}(i64, i32) import\ndata @{sdata} import rodata align 4 = \"\"\nfunc @call_cpp_paint(i64) -> i32 export {{\nblock0(p: i64):\n  gp = symbol_addr @{sdata}\n  c0 = load.i32 gp\n  one = iconst.i32 1\n  c1 = iadd c0, one\n  call @{sfn}(p, c1)\n  return c1\n}}\n");
        let cxx = "#include <cstdio>\n#include <cstdint>\nstruct ForgePaint{uint32_t color;static const uint32_t kInitColor;void setColor(uint32_t c);};\nconst uint32_t ForgePaint::kInitColor=0x12345670u;void ForgePaint::setColor(uint32_t c){color=c;}\nextern \"C\" uint32_t call_cpp_paint(ForgePaint *p);\nint main(){ForgePaint p{0};uint32_t r=call_cpp_paint(&p);std::printf(\"%x %x\\n\",r,p.color);}\n";
        assert_eq!(common::run_cpp("verbatim_cpp_x01", &ir, cxx), "12345671 12345671\n");
    }

    // 3. Off-Windows x86-64: win64cc preservation, win64 va_start with i128, and SysV variadic defs.
    if triple.arch != forge_codegen::Arch::X86_64 || triple.format == forge_codegen::BinaryFormat::Coff {
        return;
    }
    let w_ir = r#"
decl @sysv_clobber(i64, i64) -> i64 import
func @win_bridge(i64, f64, i64, f64, i64) -> i64 win64cc export {
block0(a: i64, b: f64, c: i64, d: f64, e: i64):
  k1 = iconst.i64 3
  k2 = iconst.i64 5
  k3 = iconst.i64 7
  k4 = iconst.i64 11
  k5 = iconst.i64 13
  k6 = iconst.i64 17
  k7 = iconst.i64 19
  x1 = imul a, k1
  x2 = imul c, k2
  x3 = imul e, k3
  x4 = iadd a, k4
  x5 = iadd c, k5
  x6 = iadd e, k6
  x7 = iadd x1, k7
  r = call @sysv_clobber(a, e)
  fb = ftos_sat.i64 b
  fd = ftos_sat.i64 d
  s0 = iadd r, fb
  s1 = iadd s0, fd
  s2 = iadd s1, x1
  s3 = iadd s2, x2
  s4 = iadd s3, x3
  s5 = iadd s4, x4
  s6 = iadd s5, x5
  s7 = iadd s6, x6
  s8 = iadd s7, x7
  return s8
}
func @win_float_pressure(f64, f64, f64, f64) -> f64 win64cc export {
block0(a: f64, b: f64, c: f64, d: f64):
  e = fadd a, b
  f = fadd c, d
  g = fmul a, c
  h = fmul b, d
  m1 = fmin e, f
  m2 = fmin g, h
  s1 = fadd e, f
  s2 = fadd g, h
  s3 = fadd s1, s2
  s4 = fadd s3, m1
  s5 = fadd s4, m2
  return s5
}
func @win_overaligned(i64) -> i64 win64cc export {
  ss0 = slot 32 align 32
block0(a: i64):
  p = stack_addr ss0
  store a, p
  r = call @sysv_clobber(a, a)
  v = load.i64 p
  m = iconst.i64 31
  al = band p, m
  s = iadd r, v
  t = iadd s, al
  return t
}
func @va_first(i128, ...) -> i64 win64cc local {
block0(x: i128):
  p = variadic_start
  a = load.i64 p
  return a
}
func @t0(i128) -> i64, i64 export {
  sig0 = (i128, ... i64) -> i64 win64cc
block0(x: i128):
  y = iconst.i64 0x55aa
  fp = symbol_addr @va_first
  r = call_indirect sig0, fp(x, y)
  return r, y
}
"#;
    let next_va = |name: &str, ty: &str, field: u32, step: u32, lim: u32| format!("func @{name}(i64) -> {ty} local {{\nblock0(l: i64):\n  off = load.i32 l+{field}\n  lim = iconst.i32 {lim}\n  fits = icmp ule off, lim\n  brif fits, block1, block2\nblock1:\n  area = load.i64 l+16\n  wide = uext.i64 off\n  reg = iadd area, wide\n  step = iconst.i32 {step}\n  after = iadd off, step\n  store after, l+{field}\n  jump block3(reg)\nblock2:\n  mem = load.i64 l+8\n  eight = iconst.i64 8\n  rest = iadd mem, eight\n  store rest, l+8\n  jump block3(mem)\nblock3(p: i64):\n  x = load.{ty} p\n  return x\n}}\n");
    let va_ints = |name: &str, params: &str, names: &str, start: &str, count: usize| {
        let entry = if names.is_empty() { "block0".into() } else { format!("block0({names})") };
        let mut s = format!("func @{name}({params}...) -> i64 export {{\n{entry}:\n  l = variadic_start\n  three = iconst.i64 3\n");
        let mut acc = start.to_string();
        for k in 0..count { writeln!(s, "  x{k} = call @next_int(l)\n  m{k} = imul {acc}, three\n  a{k} = iadd m{k}, x{k}").unwrap(); acc = format!("a{k}"); }
        s + &format!("  return {acc}\n}}\n")
    };
    let mut doubles = String::from("func @ir_doubles(f64, ...) -> f64 export {\nblock0(first: f64):\n  l = variadic_start\n  half = fconst.f64 0x3fe0000000000000\n");
    let mut acc = String::from("first");
    for k in 0..10 {
        if k == 4 { writeln!(doubles, "  i = call @next_int(l)\n  fi = stof.f64 i\n  ai = fadd {acc}, fi").unwrap(); acc = "ai".into(); }
        writeln!(doubles, "  x{k} = call @next_f64(l)\n  m{k} = fmul {acc}, half\n  a{k} = fadd m{k}, x{k}").unwrap();
        acc = format!("a{k}");
    }
    writeln!(doubles, "  return {acc}\n}}").unwrap();
    let full_ir = [
        w_ir.to_string(), next_va("next_int", "i64", 0, 8, 40), next_va("next_f64", "f64", 4, 16, 160),
        va_ints("ir_ints", "i64, ", "first: i64", "first", 8),
        va_ints("ir_seven", "i64, i64, i64, i64, i64, i64, i64, ", "a: i64, b: i64, c: i64, d: i64, e: i64, f: i64, g: i64", "g", 3),
        va_ints("ir_none", "", "", "three", 7), doubles,
    ].concat();

    let m = forge::ir::parse::parse_module(&full_ir).unwrap();
    let t0_vals = forge_interp::run_outcome(&m, m.decls.func_by_name("t0").unwrap(), &[forge_interp::Val::new(forge::ir::Type::I128, 0x1234_5678_90ab_cdef_1122_3344_5566_7788u128)], 100_000).result.unwrap();
    let fold = |s: i64, xs: &[i64]| xs.iter().fold(s, |a, x| a * 3 + x);
    let d_exp = [6.0, 7.0, 8.0, 9.0, 10.0, 11.0].into_iter().fold([2.0, 3.0, 4.0, 5.0].into_iter().fold(1.0, |a, x| a * 0.5 + x) + 100.0, |a, x| a * 0.5 + x);
    let want = format!(
        "1 {} {} {} {} {} {d_exp:.6}\n",
        t0_vals[0].bits as i64, t0_vals[1].bits as i64,
        fold(1, &[2, 3, 4, 5, 6, 7, 8, 9]), fold(7, &[8, 9, 10]), fold(3, &[11, 12, 13, 14, 15, 16, 17])
    );
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <emmintrin.h>
typedef int64_t (__attribute__((ms_abi)) *bf_t)(int64_t,double,int64_t,double,int64_t);
typedef double (__attribute__((ms_abi)) *ff_t)(double,double,double,double);
typedef int64_t (__attribute__((ms_abi)) *af_t)(int64_t);
typedef struct { int64_t a, b; } R2;
extern int64_t __attribute__((ms_abi)) win_bridge(int64_t,double,int64_t,double,int64_t), win_overaligned(int64_t);
extern double __attribute__((ms_abi)) win_float_pressure(double,double,double,double);
R2 t0(__int128);
int64_t ir_ints(int64_t,...), ir_seven(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,...), ir_none(int,...);
double ir_doubles(double,...);
__attribute__((noinline)) int64_t sysv_clobber(int64_t a, int64_t e) {
  __asm__ volatile("xor %%esi,%%esi;xor %%edi,%%edi;pxor %%xmm6,%%xmm6;pxor %%xmm7,%%xmm7;pxor %%xmm8,%%xmm8;pxor %%xmm9,%%xmm9;pxor %%xmm10,%%xmm10;pxor %%xmm11,%%xmm11;pxor %%xmm12,%%xmm12;pxor %%xmm13,%%xmm13;pxor %%xmm14,%%xmm14;pxor %%xmm15,%%xmm15" ::: "rsi","rdi","xmm6","xmm7","xmm8","xmm9","xmm10","xmm11","xmm12","xmm13","xmm14","xmm15");
  return a * 100 + e;
}
__attribute__((ms_abi, noinline)) static int check_win(bf_t bf, ff_t ff, af_t af) {
  register uint64_t sr __asm__("rsi") = 0x1111222233334444ULL, sd __asm__("rdi") = 0x5555666677778888ULL;
  register __m128i x6 __asm__("xmm6") = _mm_set_epi64x(0x0606060606060606LL,0x6060606060606060LL),
                   x7 __asm__("xmm7") = _mm_set_epi64x(0x0707070707070707LL,0x7070707070707070LL),
                   x15 __asm__("xmm15") = _mm_set_epi64x(0x1515151515151515LL,0x5151515151515151LL);
  __asm__ volatile("" : "+r"(sr), "+r"(sd), "+x"(x6), "+x"(x7), "+x"(x15));
  int64_t r1 = bf(2,10.0,3,20.0,4); double r2 = ff(1.0,2.0,3.0,4.0); int64_t r3 = af(9);
  __asm__ volatile("" : "+r"(sr), "+r"(sd), "+x"(x6), "+x"(x7), "+x"(x15));
  return sr==0x1111222233334444ULL && sd==0x5555666677778888ULL
      && _mm_cvtsi128_si64(x6)==0x6060606060606060LL && _mm_cvtsi128_si64(_mm_srli_si128(x6,8))==0x0606060606060606LL
      && _mm_cvtsi128_si64(x7)==0x7070707070707070LL && _mm_cvtsi128_si64(x15)==0x5151515151515151LL
      && _mm_cvtsi128_si64(_mm_srli_si128(x15,8))==0x1515151515151515LL && r1==358 && r2==27.0 && r3==918;
}
int main(void) {
  R2 r = t0((__int128)(((unsigned __int128)0x1234567890abcdefULL << 64) | 0x1122334455667788ULL));
  printf("%d %lld %lld %lld %lld %lld %.6f\n", check_win(win_bridge, win_float_pressure, win_overaligned),
         (long long)r.a, (long long)r.b, (long long)ir_ints(1,2LL,3LL,4LL,5LL,6LL,7LL,8LL,9LL),
         (long long)ir_seven(1,2,3,4,5,6,7,8LL,9LL,10LL), (long long)ir_none(11,12LL,13LL,14LL,15LL,16LL,17LL),
         ir_doubles(1.0,2.0,3.0,4.0,5.0,100LL,6.0,7.0,8.0,9.0,10.0,11.0));
}
"#;
    common::run_opts("x64_sysv_win64_va", &full_ir, c, &[O0, O2], &want);
}
