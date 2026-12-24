//! Differential fuzzing against `forge_interp::progen`, plus bit-exact NaN
//! propagation and invalid-op sign tests across scalar, vector, and reductions.

mod common;

use forge::ir::*;
use forge_interp::{Val, progen};
use std::fmt::Write as _;

fn val_ir(name: &str, v: &Val, out: &mut String) {
    let (lo, hi) = (v.bits as u64, (v.bits >> 64) as u64);
    match v.ty {
        Type::F32 => writeln!(out, "  {name} = fconst.f32 {:#x}", lo as u32).unwrap(),
        Type::F64 => writeln!(out, "  {name} = fconst.f64 {lo:#x}").unwrap(),
        Type::I128 => writeln!(
            out,
            "  {name}l = iconst.i64 {}\n  {name}h = iconst.i64 {}\n  {name}a = uext.i128 {name}l\n  {name}b = uext.i128 {name}h\n  {name}s = iconst.i128 64\n  {name}c = ishl {name}b, {name}s\n  {name} = bor {name}a, {name}c",
            lo as i64, hi as i64
        )
        .unwrap(),
        t => writeln!(out, "  {name} = iconst.{t} {}", lo as i64).unwrap(),
    }
}

fn report_ir(v: &str, ty: Type, k: usize, out: &mut String) {
    let (kind, lo, hi) = match ty {
        Type::I64 => (0, v.to_string(), format!("z{k}")),
        Type::I8 | Type::I16 | Type::I32 => { writeln!(out, "  e{k} = uext.i64 {v}").unwrap(); (0, format!("e{k}"), format!("z{k}")) }
        Type::I128 => {
            writeln!(out, "  l{k} = trunc.i64 {v}\n  s{k} = iconst.i128 64\n  t{k} = ushr {v}, s{k}\n  h{k} = trunc.i64 t{k}").unwrap();
            (1, format!("l{k}"), format!("h{k}"))
        }
        Type::F32 => { writeln!(out, "  b{k} = bitcast.i32 {v}\n  e{k} = uext.i64 b{k}").unwrap(); (2, format!("e{k}"), format!("z{k}")) }
        Type::F64 => { writeln!(out, "  e{k} = bitcast.i64 {v}").unwrap(); (3, format!("e{k}"), format!("z{k}")) }
        _ => unreachable!("progen does not generate f16 or vector values"),
    };
    writeln!(out, "  z{k} = iconst.i64 0\n  kk{k} = iconst.i64 {kind}\n  call @rep(kk{k}, {lo}, {hi})").unwrap();
}

fn expected(o: &forge_interp::Outcome) -> Option<String> {
    let mut s = String::new();
    for e in &o.log {
        match e.name.as_str() {
            "sink_mem" => {
                write!(s, "L sink_mem {:x}", e.args[0].bits as u64).unwrap();
                for b in &e.mem { write!(s, " {b:02x}").unwrap(); }
                s.push('\n');
            }
            "clobber" => writeln!(s, "L clobber {:x}", e.args[0].bits as u64).unwrap(),
            name => {
                write!(s, "L {name}").unwrap();
                for a in &e.args { write!(s, " {:x}", a.bits as u64).unwrap(); }
                s.push('\n');
            }
        }
    }
    match &o.result {
        Ok(vals) => for v in vals {
            let kind = match v.ty { Type::I128 => 1, Type::F32 => 2, Type::F64 => 3, _ => 0 };
            writeln!(s, "R {kind} {:x} {:x}", v.bits as u64, (v.bits >> 64) as u64).unwrap();
        },
        Err(forge_interp::Trap::User(_)) | Err(forge_interp::Trap::Abort) => s.push_str("T\n"),
        Err(_) => return None,
    }
    Some(s)
}

const DRIVER_HEAD: &str = r#"
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
static uint64_t counter;
static uint64_t next_val(void) { counter++; uint64_t x = counter * 0x9E3779B97F4A7C15ull; return (x << 17) | (x >> 47); }
void sink(int64_t v) { printf("L sink %llx\n", (unsigned long long)v); }
void sink_mem(uint8_t *p, int64_t n) { printf("L sink_mem %llx", (unsigned long long)n); for (int64_t i = 0; i < n; i++) printf(" %02x", p[i]); printf("\n"); }
void clobber(uint8_t *p, int64_t n) { counter++; for (int64_t i = 0; i < n; i++) p[i] = (uint8_t)(counter * 31 + (uint64_t)i * 7); printf("L clobber %llx\n", (unsigned long long)n); }
void panic_bounds(int64_t a, int64_t b) { printf("L panic_bounds %llx %llx\n", (unsigned long long)a, (unsigned long long)b); }
int64_t ext_val(int64_t a) { printf("L ext_val %llx\n", (unsigned long long)a); return (int64_t)next_val(); }
void rep(int64_t kind, int64_t lo, int64_t hi) { printf("R %lld %llx %llx\n", (long long)kind, (unsigned long long)lo, (unsigned long long)hi); }
"#;

fn same_output(exp: &str, got: &str) -> bool {
    let (e, g): (Vec<&str>, Vec<&str>) = (exp.lines().collect(), got.lines().collect());
    e.len() == g.len() && e.iter().zip(&g).all(|(a, b)| {
        if a == b { return true; }
        let (pa, pb): (Vec<&str>, Vec<&str>) = (a.split(' ').collect(), b.split(' ').collect());
        if pa.len() == 4 && pb.len() == 4 && pa[0] == "R" && pa[1] == pb[1] {
            let (x, y) = (u64::from_str_radix(pa[2], 16).unwrap_or(0), u64::from_str_radix(pb[2], 16).unwrap_or(1));
            return match pa[1] {
                "2" => f32::from_bits(x as u32).is_nan() && f32::from_bits(y as u32).is_nan(),
                "3" => f64::from_bits(x).is_nan() && f64::from_bits(y).is_nan(),
                _ => false,
            };
        }
        false
    })
}

fn run_seed(seed: u64, opt: forge::OptLevel, scopes: bool) -> usize {
    let mut cfg = progen::GenConfig { scopes, ..Default::default() };
    if std::env::var_os("FORGE_PROGEN_BIG").is_some() || seed % 10 == 9 {
        (cfg.funcs, cfg.stmts, cfg.max_nest) = (5, 90, 4);
    }
    let tp = progen::generate(seed, &cfg);
    let mut ir = forge::ir::print::module_to_string(&tp.module) + "decl @rep(i64, i64, i64) import\n";
    forge_interp::eval::set_x86_nans(common::test_triple().starts_with("x86_64"));
    let mut cases = Vec::new();
    for (ci, (fid, args)) in tp.cases.iter().enumerate() {
        let Some(exp) = expected(&forge_interp::run_outcome(&tp.module, *fid, args, 2_000_000)) else { continue };
        let decl = tp.module.decls.func(*fid);
        writeln!(ir, "func @case{ci}() export {{\nblock0:").unwrap();
        let names: Vec<String> = args.iter().enumerate().map(|(k, a)| { let n = format!("a{k}"); val_ir(&n, a, &mut ir); n }).collect();
        let rets: Vec<String> = (0..decl.sig.returns.len()).map(|k| format!("r{k}")).collect();
        if rets.is_empty() { writeln!(ir, "  call @{}({})", decl.name, names.join(", ")).unwrap(); }
        else { writeln!(ir, "  {} = call @{}({})", rets.join(", "), decl.name, names.join(", ")).unwrap(); }
        for (k, r) in decl.sig.returns.iter().enumerate() { report_ir(&rets[k], r.ty, k, &mut ir); }
        ir += "  return\n}\n";
        cases.push((ci, exp));
    }
    if cases.is_empty() { return 0; }
    if std::env::var_os("FORGE_PROGEN_TRACE").is_some() { eprintln!("progen seed {seed} {opt:?}"); }
    if let Some(dir) = std::env::var_os("FORGE_PROGEN_DUMP") {
        std::fs::write(std::path::Path::new(&dir).join(format!("progen{seed}.fir")), &ir).unwrap();
    }
    let mut c = String::from(DRIVER_HEAD);
    for (ci, _) in &cases { writeln!(c, "void case{ci}(void);").unwrap(); }
    if common::test_triple().contains("-windows-") || std::env::var_os("FORGE_PROGEN_NO_FORK").is_some() {
        c += "#ifdef _WIN32\n#include <windows.h>\nstatic LONG WINAPI trap(EXCEPTION_POINTERS *e){DWORD k=e->ExceptionRecord->ExceptionCode;if(k!=EXCEPTION_BREAKPOINT&&k!=EXCEPTION_ILLEGAL_INSTRUCTION)return EXCEPTION_CONTINUE_SEARCH;puts(\"T\");ExitProcess(0);}\n#else\n#include <signal.h>\n#include <unistd.h>\nstatic void trap(int s){(void)s;write(1,\"T\\n\",2);_exit(0);}\n#endif\nint main(int argc,char **argv){if(argc!=2)return 2;setvbuf(stdout,NULL,_IONBF,0);\n#ifdef _WIN32\nif(!AddVectoredExceptionHandler(1,trap))return 3;\n#else\nsignal(SIGILL,trap);signal(SIGTRAP,trap);\n#endif\nswitch(atoi(argv[1])){\n";
        for (ci, _) in &cases { writeln!(c, "case {ci}: case{ci}(); return 0;").unwrap(); }
        c += "default: return 2;}}\n";
        let drv = common::build_driver(&format!("progen{seed}"), &ir, &c, opt, "c");
        for (ci, exp) in &cases {
            let got = drv.run(&[&ci.to_string()]);
            assert!(same_output(exp, &got), "seed {seed} {opt:?} case {ci}: exp {exp:?} got {got:?}");
        }
        return cases.len();
    }
    c += "#include <unistd.h>\n#include <sys/wait.h>\n#include <signal.h>\nint main(void){\n  setvbuf(stdout,NULL,_IONBF,0);\n";
    for (ci, _) in &cases {
        writeln!(c, "  printf(\"C {ci}\\n\");{{pid_t p=fork();if(p==0){{counter=0;case{ci}();fflush(stdout);_exit(0);}}int st;waitpid(p,&st,0);if(WIFSIGNALED(st))printf(WTERMSIG(st)==SIGTRAP||WTERMSIG(st)==SIGILL?\"T\\n\":\"CRASH %d\\n\",WTERMSIG(st));}}").unwrap();
    }
    c += "  return 0;\n}\n";
    let out = common::run_opt(&format!("progen{seed}"), &ir, &c, opt);
    let mut got: std::collections::HashMap<usize, String> = Default::default();
    let mut cur = None;
    for line in out.lines() {
        if let Some(n) = line.strip_prefix("C ") { cur = Some(n.parse().unwrap()); got.insert(cur.unwrap(), String::new()); }
        else if let Some(k) = cur { let e = got.get_mut(&k).unwrap(); e.push_str(line); e.push('\n'); }
    }
    for (ci, exp) in &cases {
        let g = got.get(ci).cloned().unwrap_or_default();
        if !same_output(exp, &g) {
            let (fid, args) = &tp.cases[*ci];
            panic!("seed {seed} {opt:?} case {ci} (@{} {args:?}):\nexpected:\n{exp}got:\n{g}\nmodule:\n{}", tp.module.decls.func(*fid).name, forge::ir::print::module_to_string(&tp.module));
        }
    }
    cases.len()
}

fn env_u64(k: &str, default: u64) -> u64 { std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(default) }

#[test]
fn progen_differential_o0() {
    require_cc!();
    let (s, n) = (env_u64("FORGE_PROGEN_START", 0), env_u64("FORGE_PROGEN_SEEDS", 40));
    let total: usize = (s..s + n).map(|seed| run_seed(seed, forge::OptLevel::O0, false)).sum();
    eprintln!("{total} cases matched");
}

#[test]
fn progen_differential_o2() {
    require_cc!();
    let (s, n) = (1000 + env_u64("FORGE_PROGEN_START", 0), env_u64("FORGE_PROGEN_SEEDS", 20));
    let total: usize = (s..s + n).map(|seed| run_seed(seed, forge::OptLevel::O2, false)).sum();
    eprintln!("{total} cases matched");
}

#[test]
fn progen_differential_scoped() {
    require_cc!();
    let (s, n) = (3000 + env_u64("FORGE_PROGEN_START", 0), env_u64("FORGE_PROGEN_SEEDS", 20));
    let total: usize = (s..s + n).flat_map(|seed| [forge::OptLevel::O1, forge::OptLevel::O3].map(move |l| run_seed(seed, l, true))).sum();
    eprintln!("{total} cases matched");
}

#[test]
fn progen_differential_o1_o3() {
    require_cc!();
    let (s, n) = (2000 + env_u64("FORGE_PROGEN_START", 0), env_u64("FORGE_PROGEN_SEEDS", 10));
    let total: usize = (s..s + n).map(|seed| run_seed(seed, if seed - s < n / 2 { forge::OptLevel::O1 } else { forge::OptLevel::O3 }, false)).sum();
    eprintln!("{total} cases matched");
}

/// Invalid-op NaN sign (target-specific), fmin/fmax quiet/signaling NaN
/// selection, and non-commuting float add/mul NaN propagation (two-address x86).
#[test]
fn nan_propagation_and_invalid_op_sign() {
    require_cc!();
    let mut ir = String::from(r#"
func @inv(f64, f64) -> i64 export {
block0(v0: f64, v1: f64):
  v2 = fdiv v0, v1
  v3 = fcopysign v0, v2
  v4 = bitcast.i64 v3
  v5 = fsub v0, v0
  v6 = fmul v5, v1
  v7 = bitcast.i64 v6
  v8 = iconst.i64 63
  v9 = ushr v7, v8
  v10 = iadd v4, v9
  return v10
}
func @invf(f32) -> i32 export {
block0(v0: f32):
  v1 = sqrt.f32 v0
  v2 = fconst.f32 0x3f800000
  v3 = fcopysign v2, v1
  v4 = bitcast.i32 v3
  return v4
}
func @folded() -> i64 export {
block0:
  v0 = fconst.f64 0x7ff0000000000000
  v1 = fdiv v0, v0
  v2 = fcopysign v0, v1
  v3 = bitcast.i64 v2
  v4 = fconst.f64 0xbff0000000000000
  v5 = sqrt.f64 v4
  v6 = fconst.f64 0x0
  v7 = fmul v0, v6
  v8 = fadd v5, v7
  v9 = bitcast.i64 v8
  v10 = iconst.i64 63
  v11 = ushr v9, v10
  v12 = iadd v3, v11
  return v12
}
func @min2(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  a = bitcast.f64 v0
  b = bitcast.f64 v1
  r = fmin a, b
  o = bitcast.i64 r
  return o
}
func @max2f(i32, i32) -> i32 export {
block0(v0: i32, v1: i32):
  a = bitcast.f32 v0
  b = bitcast.f32 v1
  r = fmax a, b
  o = bitcast.i32 r
  return o
}
func @vmin(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  a = load.v128 notrap aligned v0
  b = load.v128 notrap aligned v1
  r = vfmin.f64x2 a, b
  o = extractlane.i64x2 r, 1
  return o
}
func @vmaxf(i64, i64) -> i32 export {
block0(v0: i64, v1: i64):
  a = load.v128 notrap aligned v0
  b = load.v128 notrap aligned v1
  r = vfmax.f32x4 a, b
  o = extractlane.i32x4 r, 2
  return o
}
func @redmin(i64) -> i32 export {
block0(v0: i64):
  a = load.v128 notrap aligned v0
  r = vreduce_fmin.f32x4 a
  o = bitcast.i32 r
  return o
}
func @redmax(i64) -> i64 export {
block0(v0: i64):
  a = load.v128 notrap aligned v0
  r = vreduce_fmax.f64x2 a
  o = bitcast.i64 r
  return o
}
func @red64(i64) -> i64 export {
block0(v0: i64):
  a = load.v128 notrap aligned v0
  r = vreduce_fmin.f64x2 a
  o = bitcast.i64 r
  return o
}
func @vadd_r(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = load.v128 notrap aligned v0
  v3 = load.v128 notrap aligned v1
  v4 = vfadd.f64x2 v3, v2
  v5 = vfmul.f64x2 v3, v4
  store notrap aligned v3, v0
  v7 = extractlane.i64x2 v5, 1
  return v7
}
func @vaddf_r(i64, i64) -> i32 export {
block0(v0: i64, v1: i64):
  v2 = load.v128 notrap aligned v0
  v3 = load.v128 notrap aligned v1
  v4 = vfmul.f32x4 v3, v2
  v5 = vfadd.f32x4 v3, v4
  store notrap aligned v3, v0
  v6 = extractlane.i32x4 v5, 2
  return v6
}
"#);
    for (name, ty, op, ity, nan) in [("add_r", "f64", "fadd", "i64", "0x7ff8000000000001"), ("mul_r", "f64", "fmul", "i64", "0x7ff8000000000001"), ("addf_r", "f32", "fadd", "i32", "0x7fc00001"), ("mulf_r", "f32", "fmul", "i32", "0x7fc00001")] {
        writeln!(ir, "func @{name}({ty}, i64) -> {ity} export {{\nblock0(v0: {ty}, v9: i64):\n  v1 = fconst.{ty} {nan}\n  v2 = fdiv v1, v0\n  v3 = {op} v0, v2\n  store notrap aligned v0, v9\n  v4 = bitcast.{ity} v3\n  return v4\n}}").unwrap();
    }
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
uint64_t inv(double, double), folded(void), min2(uint64_t, uint64_t), vmin(void *, void *), redmax(void *), red64(void *), add_r(double, void *), mul_r(double, void *), vadd_r(void *, void *);
uint32_t invf(float), max2f(uint32_t, uint32_t), vmaxf(void *, void *), redmin(void *), addf_r(float, void *), mulf_r(float, void *), vaddf_r(void *, void *);
static double d(uint64_t b) { double x; memcpy(&x, &b, 8); return x; }
static float f(uint32_t b) { float x; memcpy(&x, &b, 4); return x; }
#define U(x) (unsigned long long)(x)
int main(void) {
  volatile double inf = INFINITY; volatile float m1 = -1.0f;
  printf("%llx %x %llx\n", U(inv(inf, inf)), invf(m1), U(folded()));
  volatile uint64_t p = 0x7ff8000000000001ull, q = 0xfff8000000000002ull, s = 0x7ff0000000000001ull, one = 0x3ff0000000000000ull, mz = 0x8000000000000000ull;
  volatile uint32_t pf = 0x7fc00001u, qf = 0xffc00002u, sf = 0x7f800001u, onef = 0x3f800000u;
  _Alignas(16) uint64_t vp[2]={p,p}, vq[2]={q,p}, vqq[2]={q,q}, vqq2[2]={q,q}, vs[2]={s,s}, v1[2]={one,one}, vz[2]={mz,mz}, v0[2]={0,0};
  _Alignas(16) uint32_t wp[4]={pf,pf,pf,pf}, wr[4]={qf,pf,qf,pf}, wq[4]={qf,qf,qf,qf}, ws[4]={sf,sf,sf,sf}, w1[4]={onef,onef,onef,onef};
  uint64_t o[1];
  printf("%llx %llx %x %x %llx %llx %x %x %x %llx\n", U(min2(p,q)), U(min2(q,p)), max2f(pf,qf), max2f(qf,pf), U(min2(p,one)), U(min2(one,q)), max2f(pf,onef), max2f(onef,qf), redmin(wr), U(redmax(vq)));
  printf("%llx %llx %llx %llx %x %x %x %x\n", U(min2(s,q)), U(min2(q,s)), U(min2(s,one)), U(min2(one,s)), max2f(sf,qf), max2f(qf,sf), max2f(sf,onef), max2f(onef,sf));
  printf("%llx %llx %llx %llx %x %x %x %x\n", U(vmin(vs,vqq)), U(vmin(vqq,vs)), U(vmin(vs,v1)), U(vmin(v1,vs)), vmaxf(ws,wq), vmaxf(wq,ws), vmaxf(ws,w1), vmaxf(w1,ws));
  vqq[0]=s; v1[1]=s;
  printf("%llx %llx %llx %llx %llx %llx %llx\n", U(vmin(vz,v0)), U(vmin(v0,vz)), U(min2(mz,s)), U(min2(s,mz)), U(red64(vs)), U(red64(vqq)), U(red64(v1)));
  printf("%llx %llx %x %x %llx %x\n", U(add_r(d(q),o)), U(mul_r(d(q),o)), addf_r(f(qf),o), mulf_r(f(qf),o), U(vadd_r(vp,vqq2)), vaddf_r(wp,wq));
  return 0;
}
"#;
    let x86 = common::test_triple().starts_with("x86_64");
    let inv_line = if x86 { "fff0000000000001 bf800000 fff0000000000001" } else { "7ff0000000000000 3f800000 7ff0000000000000" };
    let want = format!(
        "{inv_line}\n\
         7ff8000000000001 fff8000000000002 7fc00001 ffc00002 3ff0000000000000 3ff0000000000000 3f800000 3f800000 ffc00002 fff8000000000002\n\
         7ff8000000000001 fff8000000000002 3ff0000000000000 3ff0000000000000 7fc00001 ffc00002 3f800000 3f800000\n\
         7ff8000000000001 fff8000000000002 3ff0000000000000 3ff0000000000000 7fc00001 ffc00002 3f800000 3f800000\n\
         8000000000000000 8000000000000000 8000000000000000 8000000000000000 7ff8000000000001 7ff8000000000001 3ff0000000000000\n\
         fff8000000000002 fff8000000000002 ffc00002 ffc00002 fff8000000000002 ffc00002\n"
    );
    common::run_opts("nanprop", &ir, c, &[forge::OptLevel::O0, forge::OptLevel::O2], &want);
    forge_interp::eval::set_x86_nans(x86);
    let inf = f64::INFINITY.to_bits() as u128;
    assert_eq!(forge_interp::eval::binary(BinaryOp::Fdiv, Type::F64, inf, inf).unwrap() >> 63 == 1, x86);
    let (p, q, s, one) = (0x7ff8_0000_0000_0001u128, 0xfff8_0000_0000_0002u128, 0x7ff0_0000_0000_0001u128, 0x3ff0_0000_0000_0000u128);
    for op in [BinaryOp::Fmin, BinaryOp::Fmax] {
        let e = |x, y| forge_interp::eval::binary(op, Type::F64, x, y).unwrap();
        assert_eq!([e(p, q), e(q, p), e(s, q), e(q, s), e(s, one), e(one, s)], [p, q, s | 1 << 51, q, one, one], "{op:?}");
    }
    for op in [BinaryOp::Fadd, BinaryOp::Fmul] {
        let e = |x, y| forge_interp::eval::binary(op, Type::F64, x, y).unwrap();
        assert_eq!((e(q, p), e(p, q)), (q, p), "{op:?}");
    }
}

#[test]
fn nan_operands_match_the_reference() {
    require_cc!();
    let (mut ir, mut names) = (String::new(), Vec::new());
    let mut add = |name: String, body: &str| {
        writeln!(ir, "func @{name}(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n{body}}}").unwrap();
        names.push(name);
    };
    for op in ["fadd", "fsub", "fmul", "fdiv", "fmin", "fmax", "fcopysign"] {
        add(format!("s64_{op}"), &format!("  v2 = bitcast.f64 v0\n  v3 = bitcast.f64 v1\n  v4 = {op} v2, v3\n  v5 = bitcast.i64 v4\n  return v5\n"));
        add(format!("l64_{op}"), &format!("  v2 = bitcast.f64 v0\n  v3 = bitcast.f64 v1\n  v6 = fneg.f64 v3\n  v7 = fneg.f64 v6\n  v4 = {op} v2, v7\n  v8 = bitcast.i64 v2\n  v5 = bitcast.i64 v4\n  v9 = bxor v5, v8\n  v10 = bxor v9, v0\n  return v10\n"));
        add(format!("s32_{op}"), &format!("  v6 = trunc.i32 v0\n  v7 = trunc.i32 v1\n  v2 = bitcast.f32 v6\n  v3 = bitcast.f32 v7\n  v4 = {op} v2, v3\n  v5 = bitcast.i32 v4\n  v8 = uext.i64 v5\n  return v8\n"));
        add(format!("v64_{op}"), &format!("  v2 = splat.i64x2 v0\n  v3 = splat.i64x2 v1\n  v4 = v{op}.f64x2 v2, v3\n  v5 = extractlane.i64x2 v4, 1\n  return v5\n"));
        add(format!("w64_{op}"), &format!("  v2 = splat.i64x2 v0\n  v3 = splat.i64x2 v1\n  v4 = v{op}.f64x2 v2, v3\n  v6 = v{op}.f64x2 v2, v4\n  v7 = v{op}.f64x2 v4, v6\n  v5 = extractlane.i64x2 v7, 0\n  return v5\n"));
        add(format!("v32_{op}"), &format!("  v6 = trunc.i32 v0\n  v7 = trunc.i32 v1\n  v2 = splat.i32x4 v6\n  v3 = splat.i32x4 v7\n  v4 = v{op}.f32x4 v2, v3\n  v5 = extractlane.i32x4 v4, 2\n  v8 = uext.i64 v5\n  return v8\n"));
    }
    for op in ["fadd", "fmin", "fmax"] {
        add(format!("r64_{op}"), &format!("  v2 = splat.i64x2 v0\n  v3 = insertlane.i64x2 v2, v1, 1\n  v4 = vreduce_{op}.f64x2 v3\n  v5 = bitcast.i64 v4\n  return v5\n"));
    }
    add("hadd".into(), "  v2 = splat.i64x2 v0\n  v3 = insertlane.i64x2 v2, v1, 1\n  v6 = bnot.i64 v1\n  v7 = splat.i64x2 v6\n  v8 = shuffle v3, v7, [0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23]\n  v9 = shuffle v3, v7, [8,9,10,11,12,13,14,15,24,25,26,27,28,29,30,31]\n  v4 = vfadd.f64x2 v8, v9\n  v5 = extractlane.i64x2 v4, 0\n  return v5\n");
    for (n, op) in [("sqrt64", "sqrt.f64"), ("flo", "floor.f64"), ("near", "nearest.f64"), ("rnd", "round.f64")] {
        add(n.into(), &format!("  v2 = bitcast.f64 v0\n  v3 = {op} v2\n  v4 = bitcast.i64 v3\n  return v4\n"));
    }
    add("dem".into(), "  v2 = bitcast.f64 v0\n  v3 = fdemote.f32 v2\n  v4 = bitcast.i32 v3\n  v5 = uext.i64 v4\n  return v5\n");
    add("pro".into(), "  v6 = trunc.i32 v0\n  v2 = bitcast.f32 v6\n  v3 = fpromote.f64 v2\n  v4 = bitcast.i64 v3\n  return v4\n");
    add("vsqrt".into(), "  v2 = splat.i64x2 v0\n  v3 = vsqrt.f64x2 v2\n  v4 = extractlane.i64x2 v3, 1\n  return v4\n");

    let tab: [u64; 11] = [0x7ff8000000000001, 0xfff8000000000002, 0x7ff0000000000001, 0xfff0000000000003, 0x3ff0000000000000, 0x8000000000000000, 0, 0x7ff0000000000000, 0xfff0000000000000, 0x7fc00001_ffc00002, 0x7f800001_ff800003];
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n");
    for n in &names { writeln!(c, "uint64_t {n}(uint64_t, uint64_t);").unwrap(); }
    writeln!(c, "static volatile uint64_t tab[]={{{}}};\nint main(void){{", tab.map(|x| format!("{x}ull")).join(",")).unwrap();
    for n in &names {
        writeln!(c, "  for(int i=0;i<11;i++)for(int j=0;j<11;j++)printf(\"{n} %d %d %llx\\n\",i,j,(unsigned long long){n}(tab[i],tab[j]));").unwrap();
    }
    c += "  return 0;\n}\n";
    let m = forge::ir::parse::parse_module(&ir).unwrap();
    forge_interp::eval::set_x86_nans(common::test_triple().starts_with("x86_64"));
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        let out = common::run_opt("nanops", &ir, &c, opt);
        assert_eq!(out.lines().count(), names.len() * tab.len() * tab.len());
        let mut bad = Vec::new();
        for line in out.lines() {
            let p: Vec<&str> = line.split(' ').collect();
            let (i, j): (usize, usize) = (p[1].parse().unwrap(), p[2].parse().unwrap());
            let got = u64::from_str_radix(p[3], 16).unwrap();
            let fid = m.decls.func_by_name(p[0]).unwrap();
            let want = forge_interp::run_outcome(&m, fid, &[Val::u64(tab[i]), Val::u64(tab[j])], 100_000).result.unwrap()[0].as_u64();
            if got != want { bad.push(format!("{opt:?} {}({:x},{:x}): {got:x} != {want:x}", p[0], tab[i], tab[j])); }
        }
        assert!(bad.is_empty(), "{} diffs:\n{}", bad.len(), bad[..bad.len().min(40)].join("\n"));
    }
}
